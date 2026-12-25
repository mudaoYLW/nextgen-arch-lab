"""Zero-Padding Sparse-Packed GPU Forward & Backward for `SpireE2EModel` (`base`, `lv6`, `gdn`, `a10`).

Operates directly on ANY existing `SpireE2EModel` instance with ZERO extra parameters and 100%
shared weights — never modifying `model.py`, `ops.py`, or `spire-mentor`:

  - `embed_packed_sparse`: Sparse GPU `index_add` embedding + content-prior pool lookup
    matching `SpireE2EModel.embed` without EVER materializing `[J, VOCAB_ROWS]` dense matrices.
  - `block_forward_packed`: Pad-free `GatedEntityBlock` (`RMSNorm` + QK-Norm + `e2e_net.Varlen`
    attention + G1 sigmoid output gate + SwiGLU FFN) on `[N, D]` packed tokens.
  - `value_forward_packed`: Pad-free asymmetric `PRIV`-isolated `ValueModule` matching
    `e2e_net.ValueModule.forward_packed` (differentiable for PPO updates + zero-init for rollout).
  - `forward_step_packed`: Pad-free streaming rollout/eval using fused single-step Triton
    TriMemory kernels (`triton_step_ops`) and `PolicyHead.forward_packed`.
  - `forward_chunk_packed`: Pad-free Recurrent PPO chunk forward + exact backward across all
    `B * L` decisions, reusing proven Triton `gated_delta_scan` & `episodic_bank_readout`.
  - `compile_packed_trunk`: Safely wraps packed trunk projections/FFN with
    `torch.compile(dynamic=True)` on CUDA without altering `state_dict()` or parameters.
"""

from __future__ import annotations

from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from ppo.e2e import net as e2e_net

try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except Exception:  # pragma: no cover - older PyTorch builds without varlen_attn
    _varlen_attn = None  # type: ignore[assignment]

from .a11_world_model import A11PlanOut
from .a12_lwm_search import A12LwmPlanOut
from .model import (
    AUX_TARGET_DIM,
    FEEDBACK_DIM,
    GatedEntityBlock,
    RunMemoryState,
    SpireE2EModel,
    SpireStepOut,
)
from .packed_types import SparsePackedBatch
from .triton_step_ops import (
    trimem_forward_step_fused,
    trimem_step_read_op,
    trimem_step_read_ref,
    trimem_step_write_inplace_op,
    trimem_step_write_inplace_ref,
)


# =============================================================================
# 1. Sparse-Packed Embedding Lookup (No Dense `[J, VOCAB_ROWS]` Matrix!)
# =============================================================================


def embed_packed_sparse(
    model: SpireE2EModel,
    cat: torch.Tensor,       # [N, N_CAT] int64
    cont: torch.Tensor,      # [N, N_CONT] fp32
    sec: torch.Tensor,       # [N] int64
    pool_tok: torch.Tensor,  # [P] int64 (global packed token index in [0, N))
    pool_vid: torch.Tensor,  # [P] int64 (vocab id in [1, VOCAB_ROWS))
    pool_w: torch.Tensor,    # [P] fp32
    *,
    priv: bool = False,
    use_compiled_submodules: bool = True,
) -> torch.Tensor:
    """Exact sparse GPU embedding lookup matching `SpireE2EModel.embed` (100% differentiable).

    Computes the weighted average of `model.ids.weight` and `model.prior` per pooled token using
    `index_add` and `denom.clamp(min=1.0)` without EVER materializing a `[J, VOCAB_ROWS]` matrix.
    """
    compiling = torch.compiler.is_compiling()
    n = cat.shape[0]
    d = model.cfg.dim
    if not compiling and n == 0:
        return cont.new_zeros((0, d), dtype=torch.float32)

    with torch.autocast(cat.device.type, enabled=False):
        x, prior = model._lookups(cat, sec, priv)
        if compiling or pool_tok.numel() > 0:
            pw = pool_w.float()
            denom = torch.zeros((n,), dtype=torch.float32, device=cat.device)
            denom.index_add_(0, pool_tok, pw)
            inv_denom = (1.0 / denom.clamp(min=1.0)).unsqueeze(-1)  # [N, 1]

            pe_sum = torch.zeros((n, d), dtype=torch.float32, device=cat.device).index_add(
                0, pool_tok, model.ids(pool_vid) * pw.unsqueeze(-1)
            )
            x = x + (pe_sum * inv_denom) * model.pool_gain

            pp_sum = torch.zeros(
                (n, prior.shape[-1]), dtype=torch.float32, device=cat.device
            ).index_add(0, pool_tok, model.prior[pool_vid] * pw.unsqueeze(-1))
            prior = prior + pp_sum * inv_denom

    num_in = torch.cat([cont, prior], dim=-1)
    if use_compiled_submodules and cont.is_cuda and not compiling:
        compiled_num = getattr(model, "_packed_compiled_num", None)
        if compiled_num is not None:
            return x + compiled_num(num_in)
    return x + model.num(num_in)


# =============================================================================
# 2. Pad-Free Entity-Transformer Block & Optional CUDA `torch.compile(dynamic=True)`
# =============================================================================


def _block_pre_attn(
    blk: GatedEntityBlock, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    h1 = blk.n1(x)
    q, k, v = blk.qkv(h1).view(n, 3, blk.heads, blk.head_dim).unbind(1)
    if blk.q_norm is not None:
        q = blk.q_norm(q).to(v.dtype)
        k = blk.k_norm(k).to(v.dtype)
    return h1, q, k, v


def _block_post_attn(
    blk: GatedEntityBlock, x: torch.Tensor, h1: torch.Tensor, a: torch.Tensor
) -> torch.Tensor:
    if blk.gate is not None:
        a = a * torch.sigmoid(blk.gate(h1))
    x = x + blk.out(a)
    h2 = blk.n2(x)
    return x + blk.w2(F.silu(blk.w1(h2)) * blk.v(h2))


def block_forward_packed(
    blk: GatedEntityBlock,
    x: torch.Tensor,
    attn: e2e_net.Varlen,
) -> torch.Tensor:
    """Pad-free `GatedEntityBlock` forward on packed `[N, D]` tokens (QK-Norm + G1 Gate + SwiGLU)."""
    n, d = x.shape
    h1, q, k, v = _block_pre_attn(blk, x)
    a = attn(q, k, v).reshape(n, d)
    return _block_post_attn(blk, x, h1, a)


class _PackedPreAttnModule(nn.Module):
    def __init__(self, blk: GatedEntityBlock) -> None:
        super().__init__()
        self.blk = blk

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _block_pre_attn(self.blk, x)


class _PackedPostAttnModule(nn.Module):
    def __init__(self, blk: GatedEntityBlock) -> None:
        super().__init__()
        self.blk = blk

    def forward(self, x: torch.Tensor, h1: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return _block_post_attn(self.blk, x, h1, a)


class _PackedNumStemModule(nn.Module):
    def __init__(self, num: nn.Module) -> None:
        super().__init__()
        self.num = num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.num(x)


class _PackedPolicyHeadModule(nn.Module):
    def __init__(self, head: e2e_net.PolicyHead) -> None:
        super().__init__()
        self.head = head

    def forward(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, e_kind: torch.Tensor, row: torch.Tensor
    ) -> torch.Tensor:
        return self.head.forward_packed(h_opt, h_state, e_kind, row)


class _PackedWmPlanNoFastModule(nn.Module):
    """Compiled fast-path wrapper for `EntityWorldModelPlanner` when `fast_dyn_state` is None.

    Fuses all ~25+ tiny world-model / imagination / counterfactual-advantage ops into one
    Inductor CUDA kernel graph for both stationary rollout (`wm_rollout_fast_scale=0`) and
    chunked PPO updates, while eval/TTA with active `FastDynamicsMemoryState` stays eager.
    """

    def __init__(self, wm_planner: nn.Module) -> None:
        super().__init__()
        self.wm_planner = wm_planner

    def forward(
        self,
        h_state: torch.Tensor,
        h_opts: torch.Tensor,
        e_kind: torch.Tensor,
        opt_mask: torch.Tensor,
        is_combat: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.wm_planner(
            h_state,
            h_opts,
            e_kind,
            opt_mask,
            is_combat,
            None,
            detach_plan_inputs=True,
        )
        return tuple(out)


class _PackedLwmStep1Module(nn.Module):
    """Compiled fast-path wrapper for `LatentBeamWorldModel` at `search_steps=1`.

    Fuses all 1-step `T_act` + `latent_policy` + `eval_imag_value` + `eval_phys_val` +
    counterfactual advantage ops into one Inductor CUDA kernel graph for full-speed
    on-policy training, while multi-step beam search (`R = 0` or `R >= 2`) runs eagerly.
    """

    def __init__(self, lwm_planner: nn.Module) -> None:
        super().__init__()
        self.lwm_planner = lwm_planner

    def forward(
        self,
        h_state: torch.Tensor,
        h_opts: torch.Tensor,
        e_kind: torch.Tensor,
        opt_mask: torch.Tensor,
        is_combat: torch.Tensor,
        prior_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.lwm_planner(
            h_state,
            h_opts,
            e_kind,
            opt_mask,
            is_combat,
            prior_logits=prior_logits,
            search_steps=1,
            detach_plan_inputs=True,
        )
        return tuple(out)


def compile_packed_trunk(
    model: SpireE2EModel, *, compile_stems_and_heads: bool = True
) -> SpireE2EModel:
    """Safely wrap packed trunk block projections/FFN (and optionally `model.num` & `PolicyHead`s)
    with `torch.compile(dynamic=True)` on CUDA.

    Zero extra parameters; leaves `model.state_dict()`, `model.parameters()`, and
    `model.named_modules()` 100% untouched. Safe no-op on CPU.
    """
    first_param = next(model.parameters(), None)
    if first_param is None or not first_param.is_cuda:
        return model

    if getattr(model, "_packed_compiled_blocks", None) is None:
        compiled_pairs: list[tuple[nn.Module, nn.Module]] = []
        for blk in model.blocks:
            pre_c = torch.compile(_PackedPreAttnModule(blk), dynamic=True)
            post_c = torch.compile(_PackedPostAttnModule(blk), dynamic=True)
            compiled_pairs.append((pre_c, post_c))
        # Bypass nn.Module.__setattr__ so no duplicate submodules or state_dict entries are registered!
        object.__setattr__(model, "_packed_compiled_blocks", compiled_pairs)

    rcot = getattr(model, "rcot_trunk", None)
    if rcot is not None and getattr(rcot, "_packed_compiled_rcot", None) is None:
        for blk in [rcot.prelude, *list(rcot.core), rcot.coda]:
            object.__setattr__(blk, "_packed_compiled_pre", torch.compile(_PackedPreAttnModule(blk), dynamic=True))
            object.__setattr__(blk, "_packed_compiled_post", torch.compile(_PackedPostAttnModule(blk), dynamic=True))
        object.__setattr__(rcot, "_packed_compiled_rcot", True)

    tcr = getattr(model, "tcr_trunk", None)
    if tcr is not None and getattr(tcr, "_packed_compiled_tcr", None) is None:
        for blk in list(tcr.core):
            object.__setattr__(blk, "_packed_compiled_pre", torch.compile(_PackedPreAttnModule(blk), dynamic=True))
            object.__setattr__(blk, "_packed_compiled_post", torch.compile(_PackedPostAttnModule(blk), dynamic=True))
        object.__setattr__(tcr, "_packed_compiled_tcr", True)

    wm_planner = getattr(model, "wm_planner", None)
    if wm_planner is not None and getattr(model, "_packed_compiled_wm", None) is None:
        object.__setattr__(
            model,
            "_packed_compiled_wm",
            torch.compile(_PackedWmPlanNoFastModule(wm_planner), dynamic=True),
        )

    lwm_planner = getattr(model, "lwm_planner", None)
    if lwm_planner is not None and getattr(model, "_packed_compiled_lwm_s1", None) is None:
        object.__setattr__(
            model,
            "_packed_compiled_lwm_s1",
            torch.compile(_PackedLwmStep1Module(lwm_planner), dynamic=True),
        )

    if compile_stems_and_heads:
        if getattr(model, "_packed_compiled_num", None) is None:
            object.__setattr__(
                model, "_packed_compiled_num", torch.compile(_PackedNumStemModule(model.num), dynamic=True)
            )
        if getattr(model, "_packed_compiled_head_combat", None) is None:
            object.__setattr__(
                model,
                "_packed_compiled_head_combat",
                torch.compile(_PackedPolicyHeadModule(model.head_combat), dynamic=True),
            )
        if getattr(model, "_packed_compiled_head_ooc", None) is None:
            object.__setattr__(
                model,
                "_packed_compiled_head_ooc",
                torch.compile(_PackedPolicyHeadModule(model.head_ooc), dynamic=True),
            )

    return model


# =============================================================================
# 3. Pad-Free Value Module & Packed Trunk / Heads Helpers
# =============================================================================


def _bucket_max_len(max_len: int) -> int:
    """Round `max_len` up to a small power-of-2 bucket (`64`, `128`, `256`, ...) for compile stability."""
    m = max(1, int(max_len))
    if m <= 64:
        return 64
    if m <= 128:
        return 128
    if m <= 256:
        return 256
    return 1 << (m - 1).bit_length()


def _resolve_attn_mode(attn_mode: str, device: torch.device, amp_dtype: torch.dtype) -> str:
    if attn_mode == "auto":
        ok = (
            _varlen_attn is not None
            and amp_dtype in (torch.bfloat16, torch.float16)
            and e2e_net.flash_attn_ok(device)
        )
        return "varlen" if ok else "pad"
    if attn_mode not in ("varlen", "pad"):
        raise ValueError(f"attention mode {attn_mode!r}")
    if attn_mode == "varlen" and _varlen_attn is None:
        return "pad"
    return attn_mode


def value_forward_packed(
    value_mod: e2e_net.ValueModule,
    x_val: torch.Tensor,      # [N, D] honest residual stream (RUNCTX already memory-augmented)
    e_priv: torch.Tensor,     # [Np, D] PRIV token embeddings
    pb: SparsePackedBatch,
    attn_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad-free asymmetric `ValueModule` forward matching `e2e_net.ValueModule.forward_packed`.

    Supports both zero-init inference (`no_grad`) and exact autograd backward (PPO chunk updates).
    """
    n_hon = int(x_val.shape[0])
    n_priv = int(e_priv.shape[0])
    d = int(x_val.shape[1])
    nz = n_hon + n_priv

    if torch.is_grad_enabled():
        z = x_val.new_zeros((nz, d))
        z = z.index_copy(0, pb.h_dst, x_val)
        if n_priv > 0:
            z = z.index_copy(0, pb.p_dst, e_priv.to(x_val.dtype))
    else:
        z = x_val.new_empty((nz, d))
        z[pb.h_dst] = x_val
        if n_priv > 0:
            z[pb.p_dst] = e_priv.to(x_val.dtype)

    b = pb.n_real
    at = pb.vcu[:-1].long()
    if len(value_mod.blocks) > 1:
        full = e2e_net.Varlen(pb.vcu, pb.vcu, pb.vmax_len, pb.vmax_len, nz, nz, attn_mode)
        for blk in value_mod.blocks[:-1]:
            z = blk.forward_packed(z, full)
    if len(value_mod.blocks):
        one = torch.arange(b + 1, dtype=torch.int32, device=z.device)
        z0 = value_mod.blocks[-1].forward_query(
            z, at, e2e_net.Varlen(one, pb.vcu, 1, pb.vmax_len, b, nz, attn_mode)
        )
    else:
        z0 = z[at]

    with torch.autocast(z0.device.type, enabled=False):
        hs = value_mod.norm(z0.float())
        vc = F.linear(hs, value_mod.v_combat.weight, value_mod.v_combat.bias).squeeze(-1)
        vr = F.linear(hs, value_mod.v_run.weight, value_mod.v_run.bias).squeeze(-1)
    return vc, vr


def _compute_value_triplet_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    x_res: torch.Tensor,
    h_state_raw: torch.Tensor,
    h_state_aug: torch.Tensor,
    *,
    attn_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(v_combat, v_run, value)` using the asymmetric PRIV-isolated `ValueModule`."""
    if model.run_mem is not None:
        mem_delta = (h_state_aug.float() - h_state_raw.float()).to(x_res.dtype)
        x_val = x_res.index_add(0, pb.cu[: pb.n_real].long(), mem_delta)
    else:
        x_val = x_res
    e_priv = embed_packed_sparse(
        model,
        pb.pcat,
        pb.pcont,
        pb.psec,
        pb.ppool_tok,
        pb.ppool_vid,
        pb.ppool_w,
        priv=True,
    )
    v_combat, v_run = value_forward_packed(model.value, x_val, e_priv, pb, attn_mode=attn_mode)
    value = torch.where(pb.is_combat, v_combat, v_run)
    return v_combat, v_run, value


def compute_value_only_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    x_res: torch.Tensor,
    h_state_raw: torch.Tensor,
    h_state_aug: torch.Tensor,
    *,
    attn_mode: str = "auto",
) -> torch.Tensor:
    """Compute asymmetric PRIV-isolated scalar value `[B]` cleanly factored for deferred value passes."""
    _, _, value = _compute_value_triplet_packed(
        model, pb, x_res, h_state_raw, h_state_aug, attn_mode=attn_mode
    )
    return value.float()


def _scatter_packed_opts(
    src: torch.Tensor,
    cls_dst: torch.Tensor,
    n_rows: int,
    n_opt: int,
    *,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Scatter `[C, ...]` packed per-option tensor into `[n_rows, n_opt, ...]`."""
    tail = src.shape[1:]
    flat_shape = (n_rows * n_opt, *tail)
    if fill_value == 0.0:
        out = src.new_zeros(flat_shape)
    else:
        out = src.new_full(flat_shape, fill_value)
    if torch.is_grad_enabled():
        out = out.index_copy(0, cls_dst, src)
    else:
        out[cls_dst] = src
    return out.view(n_rows, n_opt, *tail)


def _entity_trunk_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    *,
    attn_mode: str = "auto",
    n_steps: int | None = None,
    bptt_steps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run System 1 Entity-Transformer pad-free on honest tokens only (ZERO PRIV access!).

    Returns `(x_res [N, D], h_state [B, D], h_opts_dense [B, A, D], h_opts_packed [C, D])`.
    """
    x = embed_packed_sparse(
        model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
    )
    if getattr(model, "rcot_trunk", None) is not None:
        x_res, h_state, h_opts_packed = model.rcot_trunk.forward_packed(
            x, pb, n_steps=n_steps, bptt_steps=bptt_steps, attn_mode=attn_mode
        )
        h_opts_dense = _scatter_packed_opts(
            h_opts_packed, pb.cls_dst, pb.n_real, pb.n_opt, fill_value=0.0
        )
        return x_res, h_state, h_opts_dense, h_opts_packed
    if getattr(model, "tcr_trunk", None) is not None:
        e_kind = model.kind(pb.cls_kind)
        x_res, h_state, h_opts_dense, _ = model.tcr_trunk.forward_packed(
            x,
            pb,
            e_kind,
            n_steps=n_steps,
            bptt_steps=bptt_steps,
            attn_mode=attn_mode,
            policy_head_fn=model._policy_head_logits,
            return_all_steps=False,
        )
        h_opts_packed = h_opts_dense.reshape(pb.n_real * pb.n_opt, model.cfg.dim)[pb.cls_dst]
        return x_res, h_state, h_opts_dense, h_opts_packed

    n, d = int(x.shape[0]), int(x.shape[1])
    attn = e2e_net.Varlen(pb.cu, pb.cu, pb.max_len, pb.max_len, n, n, attn_mode)

    compiled_pairs = getattr(model, "_packed_compiled_blocks", None)
    if compiled_pairs is not None and x.is_cuda and not torch.compiler.is_compiling():
        for pre_c, post_c in compiled_pairs:
            h1, q, k, v = pre_c(x)
            a = attn(q, k, v).reshape(n, d)
            x = post_c(x, h1, a)
    else:
        for blk in model.blocks:
            x = block_forward_packed(blk, x, attn)

    h = model.norm(x)
    h_state = h[pb.cu[:-1].long()]  # [B, D]
    h_opts_packed = h[pb.cls_tok]   # [C, D]
    h_opts_dense = _scatter_packed_opts(h_opts_packed, pb.cls_dst, pb.n_real, pb.n_opt, fill_value=0.0)
    return x, h_state, h_opts_dense, h_opts_packed


def _entity_trunk_packed_with_tcr(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    *,
    attn_mode: str = "auto",
    n_steps: int | None = None,
    bptt_steps: int | None = None,
    return_all_steps: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Any | None,
    list[Any] | None,
    torch.Tensor | None,
]:
    tcr_trunk = getattr(model, "tcr_trunk", None)
    if tcr_trunk is not None:
        x = embed_packed_sparse(
            model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        e_kind = model.kind(pb.cls_kind)
        res = tcr_trunk.forward_packed(
            x,
            pb,
            e_kind,
            n_steps=n_steps,
            bptt_steps=bptt_steps,
            attn_mode=attn_mode,
            policy_head_fn=model._policy_head_logits,
            return_all_steps=return_all_steps,
        )
        if return_all_steps:
            x_res, h_state, h_opts_dense, crit_out, snapshots = res
        else:
            x_res, h_state, h_opts_dense, crit_out = res
            snapshots = None
        h_opts_packed = h_opts_dense.reshape(pb.n_real * pb.n_opt, model.cfg.dim)[pb.cls_dst]
        return x_res, h_state, h_opts_dense, h_opts_packed, crit_out, snapshots, e_kind
    x_res, h_state, h_opts_dense, h_opts_packed = _entity_trunk_packed(
        model, pb, attn_mode=attn_mode, n_steps=n_steps, bptt_steps=bptt_steps
    )
    return x_res, h_state, h_opts_dense, h_opts_packed, None, None, None


def _heads_and_value_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    x_res: torch.Tensor,              # [N, D]
    h_state_raw: torch.Tensor,        # [B, D]
    h_opts_raw: torch.Tensor,         # [B, A, D]
    h_state_aug: torch.Tensor,        # [B, D]
    h_opts_aug_packed: torch.Tensor,  # [C, D]
    *,
    h_opts_aug_dense: torch.Tensor | None = None,
    compute_value: bool = True,
    compute_aux: bool = True,
    epi_aux_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    fast_dyn_state: Any | None = None,
    fast_scale: float | None = None,
    surprise: torch.Tensor | None = None,
    attn_mode: str = "auto",
    n_steps: int | None = None,
    tcr_crit_out: Any | None = None,
    tcr_snapshots: list[Any] | None = None,
    e_kind_precomputed: torch.Tensor | None = None,
) -> SpireStepOut:
    """Packed PolicyHead (real options only!) + optional World-Model/LWM/TCR Planner + Aux + asymmetric ValueModule."""
    n_rows = pb.n_real
    n_opt = pb.n_opt
    row = pb.cls_row

    # Policy heads strictly on real options (ZERO PRIV access!)
    e_kind = e_kind_precomputed if e_kind_precomputed is not None else model.kind(pb.cls_kind)
    hs_cast = h_state_aug.to(e_kind.dtype)
    ho_cast = h_opts_aug_packed.to(e_kind.dtype)
    ch_c = getattr(model, "_packed_compiled_head_combat", None)
    ch_o = getattr(model, "_packed_compiled_head_ooc", None)
    if (
        ch_c is not None
        and ch_o is not None
        and ho_cast.is_cuda
        and not torch.compiler.is_compiling()
    ):
        zc = ch_c(ho_cast, hs_cast, e_kind, row)
        zo = ch_o(ho_cast, hs_cast, e_kind, row)
    else:
        zc = model.head_combat.forward_packed(ho_cast, hs_cast, e_kind, row)
        zo = model.head_ooc.forward_packed(ho_cast, hs_cast, e_kind, row)
    z = torch.where(pb.is_combat[row], zc, zo)
    logits_raw = _scatter_packed_opts(z, pb.cls_dst, n_rows, n_opt, fill_value=0.0).float()
    logits_base = logits_raw.masked_fill(~pb.opt_mask, float("-inf"))
    logits = logits_base

    # Optional A11/A12 World-Model, Paradigm I LWM Beam Search, or Paradigm II TCR critique bonus
    plan_out: Any | None = None
    wm_planner = getattr(model, "wm_planner", None)
    lwm_planner = getattr(model, "lwm_planner", None)
    if wm_planner is not None:
        if h_opts_aug_dense is None:
            h_opts_aug_dense = _scatter_packed_opts(
                h_opts_aug_packed, pb.cls_dst, n_rows, n_opt, fill_value=0.0
            )
        e_kind_dense = _scatter_packed_opts(e_kind, pb.cls_dst, n_rows, n_opt, fill_value=0.0)
        compiled_wm = getattr(model, "_packed_compiled_wm", None)
        if (
            compiled_wm is not None
            and fast_dyn_state is None
            and fast_scale is None
            and surprise is None
        ):
            plan_out = A11PlanOut(
                *compiled_wm(
                    h_state_aug,
                    h_opts_aug_dense,
                    e_kind_dense,
                    pb.opt_mask,
                    pb.is_combat,
                )
            )
        else:
            plan_out = wm_planner(
                h_state_aug,
                h_opts_aug_dense,
                e_kind_dense,
                pb.opt_mask,
                pb.is_combat,
                fast_dyn_state,
                fast_scale=fast_scale,
                surprise=surprise,
                detach_plan_inputs=True,
            )
        logits = (logits_raw + plan_out.plan_bonus.float()).masked_fill(
            ~pb.opt_mask, float("-inf")
        )
    elif lwm_planner is not None:
        if h_opts_aug_dense is None:
            h_opts_aug_dense = _scatter_packed_opts(
                h_opts_aug_packed, pb.cls_dst, n_rows, n_opt, fill_value=0.0
            )
        e_kind_dense = _scatter_packed_opts(e_kind, pb.cls_dst, n_rows, n_opt, fill_value=0.0)
        eff_r = lwm_planner.eval_steps if n_steps is None else int(n_steps)
        compiled_lwm_s1 = getattr(model, "_packed_compiled_lwm_s1", None)
        if (
            compiled_lwm_s1 is not None
            and eff_r == 1
            and h_state_aug.is_cuda
            and not torch.compiler.is_compiling()
        ):
            plan_out = A12LwmPlanOut(
                *compiled_lwm_s1(
                    h_state_aug,
                    h_opts_aug_dense,
                    e_kind_dense,
                    pb.opt_mask,
                    pb.is_combat,
                    logits_base.detach(),
                )
            )
        else:
            plan_out = lwm_planner(
                h_state_aug,
                h_opts_aug_dense,
                e_kind_dense,
                pb.opt_mask,
                pb.is_combat,
                prior_logits=logits_base.detach(),
                search_steps=n_steps,
                detach_plan_inputs=True,
            )
        logits = (logits_raw + plan_out.plan_bonus.float()).masked_fill(
            ~pb.opt_mask, float("-inf")
        )
    elif tcr_crit_out is not None:
        plan_out = tcr_crit_out
        logits = (logits_raw + tcr_crit_out.plan_bonus.float()).masked_fill(
            ~pb.opt_mask, float("-inf")
        )

    logp = torch.log_softmax(logits.float(), dim=-1)

    # Optional symmetric auxiliary next-step transition predictor (packed on real options!)
    if compute_aux:
        with torch.autocast(logits.device.type, enabled=False):
            aux_h = F.silu(
                model.aux_opt(h_opts_aug_packed.float()) + model.aux_state(h_state_aug.float())[row]
            )
            aux_packed = model.aux_out(aux_h)
            aux_pred = _scatter_packed_opts(aux_packed, pb.cls_dst, n_rows, n_opt, fill_value=0.0)

            aux_epi_pred: torch.Tensor | None = None
            if epi_aux_pair is not None:
                hs_e, ho_e = epi_aux_pair
                ho_e_packed = ho_e.reshape(n_rows * n_opt, -1)[pb.cls_dst]
                aux_eh = F.silu(
                    model.aux_opt(ho_e_packed.float()) + model.aux_state(hs_e.float())[row]
                )
                aux_epi_packed = model.aux_out(aux_eh)
                aux_epi_pred = _scatter_packed_opts(
                    aux_epi_packed, pb.cls_dst, n_rows, n_opt, fill_value=0.0
                )
    else:
        aux_pred = torch.zeros((0,), dtype=torch.float32, device=logits.device)
        aux_epi_pred = None

    if compute_value:
        v_combat, v_run, value = _compute_value_triplet_packed(
            model, pb, x_res, h_state_raw, h_state_aug, attn_mode=attn_mode
        )
    else:
        zeros = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
        v_combat = v_run = value = zeros

    return SpireStepOut(
        logits=logits.float(),
        logp=logp,
        v_combat=v_combat.float(),
        v_run=v_run.float(),
        value=value.float(),
        aux_pred=aux_pred.float(),
        h_state_raw=h_state_raw.float(),
        h_opts_raw=h_opts_raw.float(),
        aux_epi_pred=aux_epi_pred.float() if aux_epi_pred is not None else None,
        plan_out=plan_out,
        h_state_aug=h_state_aug.float(),
        tcr_snapshots=tcr_snapshots,
        logits_base=logits_base,
    )


# =============================================================================
# 4. Top-Level Entry Points: `forward_step_packed` & `forward_chunk_packed`
# =============================================================================


def forward_step_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    prev_fb: torch.Tensor | None = None,
    reset: torch.Tensor | None = None,
    state: RunMemoryState | None = None,
    *,
    compute_value: bool = True,
    compute_aux: bool = True,
    inplace: bool = True,
    use_triton_step: bool = True,
    attn_mode: str = "auto",
    n_steps: int | None = None,
    fast_dyn_state: Any | None = None,
    update_fast_dyn: bool = True,
    reset_fast_dyn: bool = True,
    fast_scale: float | None = None,
    obs_phys: torch.Tensor | None = None,
    return_all_steps: bool = False,
) -> tuple[SpireStepOut, RunMemoryState | None]:
    """Pad-free streaming 1-decision forward over `B` parallel runs.

    Supports all architectures (`base`, `lv6`, `gdn`, `a10`, `rcot`, `gdn_rcot`, `a11`,
    `rcot_a11`, `a12`, `a12_lwm`, `a12_tcr`).
    When `model.wm_planner` is active and `fast_dyn_state` is passed with `update_fast_dyn=True`,
    updates `fast_dyn_state` via surprise-gated closed-form fast dynamics BEFORE imagination.
    """
    (
        x_res,
        h_state,
        h_opts_dense,
        h_opts_packed,
        tcr_crit_out,
        tcr_snapshots,
        e_kind_pre,
    ) = _entity_trunk_packed_with_tcr(
        model, pb, attn_mode=attn_mode, n_steps=n_steps, return_all_steps=return_all_steps
    )
    B = pb.n_real
    A = pb.n_opt
    D = model.cfg.dim

    if model.run_mem is not None:
        if state is None:
            state = model.run_mem.init_state(B, h_state.device)
        if prev_fb is None:
            prev_fb = torch.zeros((B, FEEDBACK_DIM), dtype=torch.float32, device=h_state.device)
        if reset is None:
            reset = torch.zeros((B,), dtype=torch.bool, device=h_state.device)

        if use_triton_step and not torch.is_grad_enabled():
            h_state_aug, h_opts_aug, new_state = trimem_forward_step_fused(
                model.run_mem,
                h_state,
                h_opts_dense,
                prev_fb,
                reset,
                state,
                inplace=inplace,
                use_custom_op=True,
            )
        else:
            h_state_aug, h_opts_aug, new_state = model.run_mem.forward_step(
                h_state,
                h_opts_dense,
                prev_fb,
                reset,
                state,
                inplace=inplace,
            )
        h_opts_aug_packed = h_opts_aug.reshape(B * A, D)[pb.cls_dst]
    else:
        h_state_aug = h_state
        h_opts_aug = h_opts_dense
        h_opts_aug_packed = h_opts_packed
        new_state = None

    surprise: torch.Tensor | None = None
    wm_planner = getattr(model, "wm_planner", None)
    if wm_planner is not None and fast_dyn_state is not None and update_fast_dyn:
        if obs_phys is None:
            from .phys_obs import extract_phys_packed

            obs_phys = extract_phys_packed(pb)
        fast_dyn_state, surprise = wm_planner.update_fast_memory(
            fast_dyn_state,
            obs_phys,
            h_state_aug,
            reset,
            reset_memory=reset_fast_dyn,
            inplace=inplace,
        )

    out = _heads_and_value_packed(
        model,
        pb,
        x_res,
        h_state,
        h_opts_dense,
        h_state_aug,
        h_opts_aug_packed,
        h_opts_aug_dense=h_opts_aug,
        compute_value=compute_value,
        compute_aux=compute_aux,
        epi_aux_pair=None,
        fast_dyn_state=fast_dyn_state,
        fast_scale=fast_scale,
        surprise=surprise,
        attn_mode=attn_mode,
        n_steps=n_steps,
        tcr_crit_out=tcr_crit_out,
        tcr_snapshots=tcr_snapshots,
        e_kind_precomputed=e_kind_pre,
    )
    return out, new_state


def forward_chunk_packed(
    model: SpireE2EModel,
    pb: SparsePackedBatch,
    B: int,
    L: int,
    actions: torch.Tensor,      # [B, L] int64
    prev_fb: torch.Tensor,      # [B, L, FEEDBACK_DIM]
    resets: torch.Tensor,       # [B, L] bool
    init_state: RunMemoryState | None,
    *,
    time_major: bool = True,
    attn_mode: str = "auto",
    n_steps: int | None = None,
    bptt_steps: int | None = None,
    return_all_steps: bool = False,
) -> tuple[SpireStepOut, RunMemoryState | None]:
    """Pad-free Recurrent PPO chunk forward + exact backward over `B` envs x `L` steps.

    When `time_major=True` (default), `pb` rows are ordered `(t * B + env_i)` (matching direct
    concatenation of per-step `CompactPackedHost` rollout frames!). When `time_major=False`,
    `pb` rows are ordered `(env_i * L + t)`. Returned `SpireStepOut` tensors match `pb` row order.
    """
    if pb.n_real != B * L:
        raise ValueError(f"Expected pb.n_real == B * L ({B * L}), got {pb.n_real}")

    (
        x_res,
        h_state_flat,
        h_opts_dense_flat,
        h_opts_packed,
        tcr_crit_out,
        tcr_snapshots,
        e_kind_pre,
    ) = _entity_trunk_packed_with_tcr(
        model,
        pb,
        attn_mode=attn_mode,
        n_steps=n_steps,
        bptt_steps=bptt_steps,
        return_all_steps=return_all_steps,
    )
    A = pb.n_opt
    D = model.cfg.dim
    epi_aux_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    if model.run_mem is not None:
        assert init_state is not None, "init_state is required for memory-equipped models"
        if time_major:
            h_state_seq = h_state_flat.view(L, B, D).transpose(0, 1).contiguous()
            h_opts_seq = h_opts_dense_flat.view(L, B, A, D).transpose(0, 1).contiguous()
        else:
            h_state_seq = h_state_flat.view(B, L, D)
            h_opts_seq = h_opts_dense_flat.view(B, L, A, D)

        hs_aug_seq, ho_aug_seq, final_state = model.run_mem.forward_chunk(
            h_state_seq, h_opts_seq, actions, prev_fb, resets, init_state
        )

        if time_major:
            h_state_aug = hs_aug_seq.transpose(0, 1).reshape(L * B, D)
            h_opts_aug = ho_aug_seq.transpose(0, 1).reshape(L * B, A, D)
        else:
            h_state_aug = hs_aug_seq.reshape(B * L, D)
            h_opts_aug = ho_aug_seq.reshape(B * L, A, D)

        h_opts_aug_packed = h_opts_aug.reshape(B * L * A, D)[pb.cls_dst]

        if model.run_mem._last_epi_aux is not None:
            hs_e, ho_e = model.run_mem._last_epi_aux
            if time_major:
                epi_aux_pair = (
                    hs_e.transpose(0, 1).reshape(L * B, D),
                    ho_e.transpose(0, 1).reshape(L * B, A, D),
                )
            else:
                epi_aux_pair = (
                    hs_e.reshape(B * L, D),
                    ho_e.reshape(B * L, A, D),
                )
    else:
        h_state_aug = h_state_flat
        h_opts_aug = h_opts_dense_flat
        h_opts_aug_packed = h_opts_packed
        final_state = None

    out = _heads_and_value_packed(
        model,
        pb,
        x_res,
        h_state_flat,
        h_opts_dense_flat,
        h_state_aug,
        h_opts_aug_packed,
        h_opts_aug_dense=h_opts_aug,
        compute_value=True,
        compute_aux=True,
        epi_aux_pair=epi_aux_pair,
        attn_mode=attn_mode,
        n_steps=n_steps,
        tcr_crit_out=tcr_crit_out,
        tcr_snapshots=tcr_snapshots,
        e_kind_precomputed=e_kind_pre,
    )
    return out, final_state


# =============================================================================
# 5. Full-Graph Compiled Packed Rollout Step (`CompiledPackedRolloutStep`)
# =============================================================================


def _pad_self_attn_indices(
    cu: torch.Tensor, max_len_b: int, n_tok: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cu_l = cu.long()
    b = cu_l.shape[0] - 1
    lengths = cu_l.diff()
    row = torch.repeat_interleave(torch.arange(b, device=cu.device), lengths, output_size=n_tok)
    col = torch.arange(n_tok, device=cu.device) - cu_l[row]
    keep = torch.arange(max_len_b, device=cu.device)[None, :] < lengths[:, None]
    return row, col, keep


def _pad_self_attn_run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    keep: torch.Tensor,
    b: int,
    max_len_b: int,
) -> torch.Tensor:
    qp = q.new_zeros((b, max_len_b, *q.shape[1:]))
    kp = k.new_zeros((b, max_len_b, *k.shape[1:]))
    vp = v.new_zeros((b, max_len_b, *v.shape[1:]))
    qp[row, col] = q
    kp[row, col] = k
    vp[row, col] = v
    ap = F.scaled_dot_product_attention(
        qp.transpose(1, 2),
        kp.transpose(1, 2),
        vp.transpose(1, 2),
        attn_mask=keep[:, None, None, :],
    )
    return ap.transpose(1, 2)[row, col]


def _run_value_compiled(
    model: SpireE2EModel,
    x_res: torch.Tensor,
    h_state_raw: torch.Tensor,
    h_state_aug: torch.Tensor,
    cu: torch.Tensor,
    is_combat: torch.Tensor,
    pcat: torch.Tensor,
    pcont: torch.Tensor,
    psec: torch.Tensor,
    ppool_tok: torch.Tensor,
    ppool_vid: torch.Tensor,
    ppool_w: torch.Tensor,
    vcu: torch.Tensor,
    h_dst: torch.Tensor,
    p_dst: torch.Tensor,
    vmax_len_b: int,
    resolved_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamo-friendly asymmetric ValueModule forward (no `Varlen` class / no host syncs)."""
    b = is_combat.shape[0]
    if model.run_mem is not None:
        mem_delta = (h_state_aug.float() - h_state_raw.float()).to(x_res.dtype)
        x_val = x_res.index_add(0, cu[:b].long(), mem_delta)
    else:
        x_val = x_res

    d = model.cfg.dim
    n_priv = pcat.shape[0]
    if n_priv > 0:
        e_priv = embed_packed_sparse(
            model, pcat, pcont, psec, ppool_tok, ppool_vid, ppool_w, priv=True
        )
    else:
        e_priv = pcont.new_zeros((0, d), dtype=torch.float32)

    nz = x_val.shape[0] + n_priv
    z = x_val.new_empty((nz, d))
    z[h_dst] = x_val
    if n_priv > 0:
        z[p_dst] = e_priv.to(x_val.dtype)

    value_mod = model.value
    at = vcu[:b].long()
    use_varlen = resolved_mode == "varlen" and _varlen_attn is not None

    if len(value_mod.blocks) > 1:
        pad_idx = None if use_varlen else _pad_self_attn_indices(vcu, vmax_len_b, nz)
        for blk in value_mod.blocks[:-1]:
            q, k, v = blk.qkv(blk.n1(z)).view(nz, 3, blk.heads, d // blk.heads).unbind(1)
            if use_varlen:
                a = _varlen_attn(q, k, v, vcu, vcu, vmax_len_b, vmax_len_b).reshape(nz, d)
            else:
                assert pad_idx is not None
                row, col, keep = pad_idx
                a = _pad_self_attn_run(q, k, v, row, col, keep, b, vmax_len_b).reshape(nz, d)
            z = z + blk.out(a)
            h_v = blk.n2(z)
            z = z + blk.w2(F.silu(blk.w1(h_v)) * blk.v(h_v))

    if len(value_mod.blocks):
        blk = value_mod.blocks[-1]
        q, k, v = blk.qkv(blk.n1(z)).view(nz, 3, blk.heads, d // blk.heads).unbind(1)
        q_at = q[at]
        if use_varlen:
            one = torch.arange(b + 1, dtype=torch.int32, device=z.device)
            a = _varlen_attn(q_at, k, v, one, vcu, 1, vmax_len_b).reshape(b, d)
        else:
            vcu_l = vcu.long()
            n_k = vcu_l.diff()
            rk = torch.repeat_interleave(torch.arange(b, device=z.device), n_k, output_size=nz)
            ck = torch.arange(nz, device=z.device) - vcu_l[rk]
            kp = k.new_zeros((b, vmax_len_b, *k.shape[1:]))
            vp = v.new_zeros((b, vmax_len_b, *v.shape[1:]))
            kp[rk, ck] = k
            vp[rk, ck] = v
            keep = torch.arange(vmax_len_b, device=z.device)[None, :] < n_k[:, None]
            ap = F.scaled_dot_product_attention(
                q_at.unsqueeze(1).transpose(1, 2),
                kp.transpose(1, 2),
                vp.transpose(1, 2),
                attn_mask=keep[:, None, None, :],
            )
            a = ap.transpose(1, 2).reshape(b, d)
        y = z[at] + blk.out(a)
        z0 = blk._mlp_query(y)
    else:
        z0 = z[at]

    with torch.autocast(z0.device.type, enabled=False):
        hs = value_mod.norm(z0.float())
        vc = F.linear(hs, value_mod.v_combat.weight, value_mod.v_combat.bias).squeeze(-1)
        vr = F.linear(hs, value_mod.v_run.weight, value_mod.v_run.bias).squeeze(-1)
    val = torch.where(is_combat, vc, vr)
    return vc.float(), vr.float(), val.float()


def _trimem_step_plain_tensors(
    run_mem: nn.Module,
    h_state: torch.Tensor,
    h_opts_dense: torch.Tensor,
    fb_t: torch.Tensor,
    rst_t: torch.Tensor,
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    epi_ptr: torch.Tensor,
    cur_rid: torch.Tensor,
    prev_act_h: torch.Tensor,
    prev_state_h: torch.Tensor,
    *,
    use_triton_step: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-friendly plain-tensor System 2 + System 3 step (mutates memory state in-place)."""
    B, A, D = h_opts_dense.shape
    H, dh = run_mem.n_heads, run_mem.head_dim

    rst_b = rst_t.bool()
    keep_f = (~rst_b).float()
    pa = prev_act_h.float() * keep_f[:, None]
    ps = prev_state_h.float() * keep_f[:, None]
    fb = fb_t.float() * keep_f[:, None]
    hs = h_state.float()
    ho = h_opts_dense.float()
    delta_s = (hs - ps) * keep_f[:, None]

    with torch.autocast(hs.device.type, enabled=False):
        ev_in = torch.cat([pa, delta_s, run_mem.fb_proj(fb)], dim=-1)
        e_t = run_mem.event_norm(hs + run_mem.event_proj(ev_in))

        k_raw = run_mem.key_proj(
            torch.cat([run_mem.pair_norm(pa), run_mem.pair_norm(ps)], dim=-1)
        )
        k_t = F.normalize(k_raw.view(B, H, dh), dim=-1, eps=1e-6)
        v_t = run_mem.val_proj(e_t).view(B, H, dh)

        w_lin = torch.sigmoid(run_mem.lin_write_proj(e_t)) * keep_f[:, None]
        gamma = torch.sigmoid(run_mem.lin_decay_proj(e_t))
        gamma_eff = 1.0 - w_lin * (1.0 - gamma)

        beta, ridge, ow_scale = run_mem._epi_params()
        if run_mem.enable_episodic:
            w_epi = torch.sigmoid(run_mem.epi_write_proj(e_t)) * keep_f[:, None]
        else:
            w_epi = torch.zeros_like(w_lin)

        if use_triton_step:
            trimem_step_write_inplace_op(
                M_lin,
                epi_k,
                epi_v,
                epi_w,
                epi_haz,
                epi_rid,
                epi_ptr,
                cur_rid,
                k_t,
                v_t,
                w_lin,
                gamma_eff,
                w_epi,
                rst_b,
                beta,
                ow_scale,
                bool(run_mem.enable_episodic),
            )
        else:
            trimem_step_write_inplace_ref(
                M_lin,
                epi_k,
                epi_v,
                epi_w,
                epi_haz,
                epi_rid,
                epi_ptr,
                cur_rid,
                k_t,
                v_t,
                w_lin,
                gamma_eff,
                w_epi,
                rst_b,
                beta,
                ow_scale,
                enable_episodic=bool(run_mem.enable_episodic),
            )

        q_state = F.normalize(run_mem.q_state_proj(hs).view(B, 1, H, dh), dim=-1, eps=1e-6)
        hs_exp = run_mem.pair_norm(hs)[:, None, :].expand(B, A, D)
        q_opt_in = torch.cat([run_mem.pair_norm(ho), hs_exp], dim=-1)
        q_opt = F.normalize(run_mem.q_opt_proj(q_opt_in).view(B, A, H, dh), dim=-1, eps=1e-6)
        Q = torch.cat([q_state, q_opt], dim=1).transpose(1, 2).contiguous()

        s3_t = run_mem.s3_scale.to(dtype=torch.float32).reshape(())
        if use_triton_step:
            y_mem, _ = trimem_step_read_op(
                Q,
                M_lin,
                epi_k,
                epi_v,
                epi_w,
                epi_haz,
                epi_rid,
                cur_rid,
                beta,
                ridge,
                s3_t,
                bool(run_mem.enable_episodic),
            )
        else:
            y_mem, _ = trimem_step_read_ref(
                Q,
                M_lin,
                epi_k,
                epi_v,
                epi_w,
                epi_haz,
                epi_rid,
                cur_rid,
                beta,
                ridge,
                s3_t,
                enable_episodic=bool(run_mem.enable_episodic),
            )

        y_flat = y_mem.transpose(1, 2).reshape(B, 1 + A, D)
        y_out = run_mem.out_norm(run_mem.o_proj(y_flat))
        m_state = y_out[:, 0]
        m_opts = y_out[:, 1:]

        h_state_aug = hs + torch.tanh(run_mem.gate_state)[None, :] * m_state
        h_opts_aug = ho + torch.tanh(run_mem.gate_opt)[None, None, :] * m_opts

    return h_state_aug, h_opts_aug


class CompiledPackedRolloutStep:
    """Full-graph `torch.compile(dynamic=True)` rollout runner wrapping `SpireE2EModel` (ZERO extra params).

    Compiles the entire single-step rollout forward pass — sparse embedding, all `GatedEntityBlock`s
    + `varlen_attn` (with power-of-2 bucketed `max_len` in `64/128/256`), `TriMemory` projections +
    `a10_spire::trimem_step_write_inplace` + `a10_spire::trimem_step_read`, `PolicyHead.forward_packed`,
    optional `ValueModule`, `softmax` + `multinomial` + `gather(logp)` + in-place `record_step_action` —
    as ONE plain-tensor function on CUDA (falling back cleanly to eager on CPU or compile errors).
    """

    def __init__(
        self,
        model: SpireE2EModel,
        *,
        compute_value: bool = False,
        use_triton_step: bool = True,
        attn_mode: str = "auto",
        use_compile: bool = True,
        amp_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.compute_value = bool(compute_value)
        self.use_triton_step = bool(use_triton_step)
        self.attn_mode = str(attn_mode)
        self.use_compile = bool(use_compile)
        self.amp_dtype = amp_dtype

        self._dev_key: tuple[str, int | None] | None = None
        self._resolved_mode: str = "pad"
        self._amp_enabled: bool = False
        self._compile_failed: bool = False
        self._eager_step_fn = None
        self._compiled_step_fn = None
        self._eager_fwd_fn = None
        self._compiled_fwd_fn = None

    def _ensure_fns(self, device: torch.device) -> None:
        key = (device.type, device.index)
        if self._dev_key == key and self._eager_step_fn is not None:
            return

        self._dev_key = key
        self._amp_enabled = (device.type == "cuda") and (
            self.amp_dtype in (torch.bfloat16, torch.float16)
        )
        effective_amp_dtype = self.amp_dtype if self._amp_enabled else torch.float32
        self._resolved_mode = _resolve_attn_mode(self.attn_mode, device, effective_amp_dtype)
        self._compile_failed = False

        model = self.model
        has_mem = model.run_mem is not None
        has_rcot = getattr(model, "rcot_trunk", None) is not None
        has_tcr = getattr(model, "tcr_trunk", None) is not None
        has_wm = getattr(model, "wm_planner", None) is not None
        has_lwm = getattr(model, "lwm_planner", None) is not None
        compute_value = self.compute_value
        use_triton_step = self.use_triton_step
        resolved_mode = self._resolved_mode
        use_varlen = resolved_mode == "varlen" and _varlen_attn is not None
        amp_enabled = self._amp_enabled
        amp_dtype = self.amp_dtype
        dev_type = device.type
        d = model.cfg.dim

        def _trunk_and_policy(
            cat: torch.Tensor,
            cont: torch.Tensor,
            sec: torch.Tensor,
            cu: torch.Tensor,
            pool_tok: torch.Tensor,
            pool_vid: torch.Tensor,
            pool_w: torch.Tensor,
            cls_tok: torch.Tensor,
            cls_kind: torch.Tensor,
            cls_row: torch.Tensor,
            cls_dst: torch.Tensor,
            is_combat: torch.Tensor,
            opt_mask: torch.Tensor,
            max_len_b: int,
            r_steps: int,
            mem_args: tuple[torch.Tensor, ...],
            *,
            need_opts_dense: bool,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor,
        ]:
            b = is_combat.shape[0]
            a_opt = opt_mask.shape[1]
            n = cat.shape[0]

            x = embed_packed_sparse(model, cat, cont, sec, pool_tok, pool_vid, pool_w, priv=False)
            e_kind: torch.Tensor | None = None
            tcr_crit: Any | None = None
            h_opts_dense: torch.Tensor | None = None

            if has_rcot:
                assert model.rcot_trunk is not None
                x, h_state, h_opts_packed = model.rcot_trunk.forward_packed_tensors(
                    x,
                    cu,
                    cls_tok,
                    max_len_b,
                    n_real=b,
                    n_steps=r_steps,
                    attn_mode=resolved_mode,
                )
            elif has_tcr:
                assert model.tcr_trunk is not None
                e_kind = model.kind(cls_kind)
                x, h_state, h_opts_dense, tcr_crit = model.tcr_trunk.forward_packed_tensors(
                    x,
                    cu,
                    cls_tok,
                    cls_dst,
                    e_kind,
                    opt_mask,
                    is_combat,
                    max_len_b,
                    n_real=b,
                    n_steps=r_steps,
                    attn_mode=resolved_mode,
                    policy_head_fn=model._policy_head_logits,
                )
                h_opts_packed = h_opts_dense.reshape(b * a_opt, d)[cls_dst]
            else:
                pad_idx = None if use_varlen else _pad_self_attn_indices(cu, max_len_b, n)
                for blk in model.blocks:
                    h1, q, k, v = _block_pre_attn(blk, x)
                    if use_varlen:
                        a = _varlen_attn(q, k, v, cu, cu, max_len_b, max_len_b).reshape(n, d)
                    else:
                        assert pad_idx is not None
                        row_p, col_p, keep_p = pad_idx
                        a = _pad_self_attn_run(q, k, v, row_p, col_p, keep_p, b, max_len_b).reshape(n, d)
                    x = _block_post_attn(blk, x, h1, a)

                h = model.norm(x)
                h_state = h[cu[:b].long()]
                h_opts_packed = h[cls_tok]

            if h_opts_dense is None and (has_mem or has_wm or has_lwm or need_opts_dense):
                out_opts = h_opts_packed.new_zeros((b * a_opt, d))
                out_opts[cls_dst] = h_opts_packed
                h_opts_dense = out_opts.view(b, a_opt, d)

            h_opts_aug_dense: torch.Tensor | None = h_opts_dense
            if has_mem:
                assert model.run_mem is not None and h_opts_dense is not None
                (
                    fb_t,
                    rst_t,
                    M_lin,
                    epi_k,
                    epi_v,
                    epi_w,
                    epi_haz,
                    epi_rid,
                    epi_ptr,
                    cur_rid,
                    prev_act_h,
                    prev_state_h,
                ) = mem_args
                h_state_aug, h_opts_aug = _trimem_step_plain_tensors(
                    model.run_mem,
                    h_state,
                    h_opts_dense,
                    fb_t,
                    rst_t,
                    M_lin,
                    epi_k,
                    epi_v,
                    epi_w,
                    epi_haz,
                    epi_rid,
                    epi_ptr,
                    cur_rid,
                    prev_act_h,
                    prev_state_h,
                    use_triton_step=use_triton_step,
                )
                h_opts_aug_dense = h_opts_aug
                h_opts_aug_packed = h_opts_aug.reshape(b * a_opt, d)[cls_dst]
            else:
                h_state_aug = h_state
                h_opts_aug_packed = h_opts_packed

            if e_kind is None:
                e_kind = model.kind(cls_kind)
            hs_cast = h_state_aug.to(e_kind.dtype)
            ho_cast = h_opts_aug_packed.to(e_kind.dtype)
            zc = model.head_combat.forward_packed(ho_cast, hs_cast, e_kind, cls_row)
            zo = model.head_ooc.forward_packed(ho_cast, hs_cast, e_kind, cls_row)
            z = torch.where(is_combat[cls_row], zc, zo)
            logits_raw_flat = z.new_zeros((b * a_opt,))
            logits_raw_flat[cls_dst] = z
            logits_raw = logits_raw_flat.view(b, a_opt).float()
            logits_base = logits_raw.masked_fill(~opt_mask, float("-inf"))
            logits = logits_base
            if has_wm:
                assert model.wm_planner is not None and h_opts_aug_dense is not None
                ek_flat = e_kind.new_zeros((b * a_opt, d))
                ek_flat[cls_dst] = e_kind
                e_kind_dense = ek_flat.view(b, a_opt, d)
                plan_out = model.wm_planner(
                    h_state_aug,
                    h_opts_aug_dense,
                    e_kind_dense,
                    opt_mask,
                    is_combat,
                    None,
                    detach_plan_inputs=True,
                )
                logits = (logits_raw + plan_out.plan_bonus.float()).masked_fill(
                    ~opt_mask, float("-inf")
                )
            elif has_lwm:
                assert model.lwm_planner is not None and h_opts_aug_dense is not None
                ek_flat = e_kind.new_zeros((b * a_opt, d))
                ek_flat[cls_dst] = e_kind
                e_kind_dense = ek_flat.view(b, a_opt, d)
                lwm_out = model.lwm_planner(
                    h_state_aug,
                    h_opts_aug_dense,
                    e_kind_dense,
                    opt_mask,
                    is_combat,
                    prior_logits=logits_base.detach(),
                    search_steps=r_steps,
                    detach_plan_inputs=True,
                )
                logits = (logits_raw + lwm_out.plan_bonus.float()).masked_fill(
                    ~opt_mask, float("-inf")
                )
            elif has_tcr:
                assert tcr_crit is not None
                logits = (logits_raw + tcr_crit.plan_bonus.float()).masked_fill(
                    ~opt_mask, float("-inf")
                )
            logp = torch.log_softmax(logits, dim=-1)
            return x, h_state, h_state_aug, logits, logp, h_opts_dense, logits_base

        def _eager_step(
            cat: torch.Tensor,
            cont: torch.Tensor,
            sec: torch.Tensor,
            cu: torch.Tensor,
            pool_tok: torch.Tensor,
            pool_vid: torch.Tensor,
            pool_w: torch.Tensor,
            cls_tok: torch.Tensor,
            cls_kind: torch.Tensor,
            cls_row: torch.Tensor,
            cls_dst: torch.Tensor,
            is_combat: torch.Tensor,
            opt_mask: torch.Tensor,
            max_len_b: int,
            r_steps: int,
            *extra: object,
        ) -> tuple[torch.Tensor, ...]:
            idx = 0
            if has_mem:
                mem_args = extra[idx : idx + 12]
                idx += 12
            else:
                mem_args = ()
            val_args = extra[idx:] if compute_value else ()

            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
                x_res, h_state, h_state_aug, logits, logp, h_opts_dense, _ = _trunk_and_policy(
                    cat,
                    cont,
                    sec,
                    cu,
                    pool_tok,
                    pool_vid,
                    pool_w,
                    cls_tok,
                    cls_kind,
                    cls_row,
                    cls_dst,
                    is_combat,
                    opt_mask,
                    max_len_b,
                    r_steps,
                    mem_args,  # type: ignore[arg-type]
                    need_opts_dense=False,
                )
                if compute_value:
                    (
                        pcat,
                        pcont,
                        psec,
                        ppool_tok,
                        ppool_vid,
                        ppool_w,
                        vcu,
                        h_dst,
                        p_dst,
                        vmax_len_b,
                    ) = val_args
                    _, _, value_t = _run_value_compiled(
                        model,
                        x_res,
                        h_state,
                        h_state_aug,
                        cu,
                        is_combat,
                        pcat,       # type: ignore[arg-type]
                        pcont,      # type: ignore[arg-type]
                        psec,       # type: ignore[arg-type]
                        ppool_tok,  # type: ignore[arg-type]
                        ppool_vid,  # type: ignore[arg-type]
                        ppool_w,    # type: ignore[arg-type]
                        vcu,        # type: ignore[arg-type]
                        h_dst,      # type: ignore[arg-type]
                        p_dst,      # type: ignore[arg-type]
                        vmax_len_b, # type: ignore[arg-type]
                        resolved_mode,
                    )
                else:
                    value_t = None

            probs = torch.softmax(logits, dim=-1)
            act_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
            logp_t = torch.gather(logp, 1, act_t[:, None]).squeeze(-1)

            if has_mem:
                assert h_opts_dense is not None
                b = is_combat.shape[0]
                a_opt = opt_mask.shape[1]
                prev_act_h = mem_args[10]
                prev_state_h = mem_args[11]
                gather_idx = act_t.clamp(min=0, max=a_opt - 1)[:, None, None].expand(b, 1, d)
                chosen_h = torch.gather(h_opts_dense.float(), 1, gather_idx).squeeze(1)
                prev_act_h.copy_(chosen_h)          # type: ignore[attr-defined]
                prev_state_h.copy_(h_state.float()) # type: ignore[attr-defined]

            if compute_value:
                assert value_t is not None
                return act_t, logp_t, value_t
            return act_t, logp_t

        def _eager_fwd(
            cat: torch.Tensor,
            cont: torch.Tensor,
            sec: torch.Tensor,
            cu: torch.Tensor,
            pool_tok: torch.Tensor,
            pool_vid: torch.Tensor,
            pool_w: torch.Tensor,
            cls_tok: torch.Tensor,
            cls_kind: torch.Tensor,
            cls_row: torch.Tensor,
            cls_dst: torch.Tensor,
            is_combat: torch.Tensor,
            opt_mask: torch.Tensor,
            max_len_b: int,
            r_steps: int,
            *extra: object,
        ) -> tuple[torch.Tensor, ...]:
            idx = 0
            if has_mem:
                mem_args = extra[idx : idx + 12]
                idx += 12
            else:
                mem_args = ()
            val_args = extra[idx:] if compute_value else ()

            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
                x_res, h_state, h_state_aug, logits, logp, h_opts_dense, logits_base = _trunk_and_policy(
                    cat,
                    cont,
                    sec,
                    cu,
                    pool_tok,
                    pool_vid,
                    pool_w,
                    cls_tok,
                    cls_kind,
                    cls_row,
                    cls_dst,
                    is_combat,
                    opt_mask,
                    max_len_b,
                    r_steps,
                    mem_args,  # type: ignore[arg-type]
                    need_opts_dense=True,
                )
                if compute_value:
                    (
                        pcat,
                        pcont,
                        psec,
                        ppool_tok,
                        ppool_vid,
                        ppool_w,
                        vcu,
                        h_dst,
                        p_dst,
                        vmax_len_b,
                    ) = val_args
                    vc, vr, val = _run_value_compiled(
                        model,
                        x_res,
                        h_state,
                        h_state_aug,
                        cu,
                        is_combat,
                        pcat,       # type: ignore[arg-type]
                        pcont,      # type: ignore[arg-type]
                        psec,       # type: ignore[arg-type]
                        ppool_tok,  # type: ignore[arg-type]
                        ppool_vid,  # type: ignore[arg-type]
                        ppool_w,    # type: ignore[arg-type]
                        vcu,        # type: ignore[arg-type]
                        h_dst,      # type: ignore[arg-type]
                        p_dst,      # type: ignore[arg-type]
                        vmax_len_b, # type: ignore[arg-type]
                        resolved_mode,
                    )
                else:
                    zeros = torch.zeros(is_combat.shape[0], dtype=torch.float32, device=logits.device)
                    vc = vr = val = zeros

            if has_mem:
                prev_state_h = mem_args[11]
                prev_state_h.copy_(h_state.float())  # type: ignore[attr-defined]

            assert h_opts_dense is not None
            return logits, logp, vc, vr, val, h_state.float(), h_opts_dense.float(), logits_base

        self._eager_step_fn = _eager_step
        self._eager_fwd_fn = _eager_fwd
        if self.use_compile and device.type == "cuda":
            self._compiled_step_fn = torch.compile(_eager_step, dynamic=True)
            self._compiled_fwd_fn = torch.compile(_eager_fwd, dynamic=True)
        else:
            self._compiled_step_fn = None
            self._compiled_fwd_fn = None

    def _pack_args(
        self,
        pb: SparsePackedBatch,
        fb_t: torch.Tensor | None,
        rst_t: torch.Tensor | None,
        state: RunMemoryState | None,
        *,
        clone_state: bool = False,
        n_steps: int | None = None,
    ) -> tuple[list[object], RunMemoryState | None]:
        dev = pb.cat.device
        max_len_b = _bucket_max_len(pb.max_len)
        rcot_trunk = getattr(self.model, "rcot_trunk", None)
        tcr_trunk = getattr(self.model, "tcr_trunk", None)
        lwm_planner = getattr(self.model, "lwm_planner", None)
        if rcot_trunk is not None:
            r_steps = int(n_steps) if n_steps is not None else int(rcot_trunk.eval_steps)
        elif tcr_trunk is not None:
            r_steps = int(n_steps) if n_steps is not None else int(tcr_trunk.eval_steps)
        elif lwm_planner is not None:
            r_steps = int(n_steps) if n_steps is not None else int(lwm_planner.eval_steps)
        else:
            r_steps = 0
        args: list[object] = [
            pb.cat,
            pb.cont,
            pb.sec,
            pb.cu,
            pb.pool_tok,
            pb.pool_vid,
            pb.pool_w,
            pb.cls_tok,
            pb.cls_kind,
            pb.cls_row,
            pb.cls_dst,
            pb.is_combat,
            pb.opt_mask,
            max_len_b,
            r_steps,
        ]
        out_state: RunMemoryState | None = None
        if self.model.run_mem is not None:
            if state is None:
                out_state = self.model.run_mem.init_state(pb.n_real, dev)
            elif clone_state:
                out_state = state.clone()
            else:
                out_state = state
            fb_use = (
                fb_t
                if fb_t is not None
                else torch.zeros((pb.n_real, FEEDBACK_DIM), dtype=torch.float32, device=dev)
            )
            rst_use = (
                rst_t
                if rst_t is not None
                else torch.zeros((pb.n_real,), dtype=torch.bool, device=dev)
            )
            args.extend(
                [
                    fb_use,
                    rst_use,
                    out_state.M_lin,
                    out_state.epi_k,
                    out_state.epi_v,
                    out_state.epi_w,
                    out_state.epi_haz,
                    out_state.epi_rid,
                    out_state.epi_ptr,
                    out_state.cur_rid,
                    out_state.prev_act_h,
                    out_state.prev_state_h,
                ]
            )

        if self.compute_value:
            vmax_len_b = _bucket_max_len(pb.vmax_len)
            args.extend(
                [
                    pb.pcat,
                    pb.pcont,
                    pb.psec,
                    pb.ppool_tok,
                    pb.ppool_vid,
                    pb.ppool_w,
                    pb.vcu,
                    pb.h_dst,
                    pb.p_dst,
                    vmax_len_b,
                ]
            )
        return args, out_state

    @torch.no_grad()
    def step_and_sample(
        self,
        pb: SparsePackedBatch,
        fb_t: torch.Tensor,
        rst_t: torch.Tensor,
        state: RunMemoryState | None,
        *,
        n_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, RunMemoryState | None]:
        """Run one rollout step, sample actions, and update memory state in-place.

        Returns `(act_t [B] int64, logp_t [B] fp32, value_t [B] fp32 or None, new_state)`.
        """
        self._ensure_fns(pb.cat.device)
        args, out_state = self._pack_args(pb, fb_t, rst_t, state, clone_state=False, n_steps=n_steps)

        fn = (
            self._compiled_step_fn
            if (self._compiled_step_fn is not None and not self._compile_failed)
            else self._eager_step_fn
        )
        assert fn is not None
        try:
            res = fn(*args)
        except Exception as exc:
            if fn is self._compiled_step_fn:
                warnings.warn(
                    f"CompiledPackedRolloutStep.step_and_sample falling back to eager after compile error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._compile_failed = True
                assert self._eager_step_fn is not None
                res = self._eager_step_fn(*args)
            else:
                raise

        if self.compute_value:
            act_t, logp_t, value_t = res
            return act_t, logp_t, value_t, out_state
        act_t, logp_t = res
        return act_t, logp_t, None, out_state

    @torch.no_grad()
    def forward_only(
        self,
        pb: SparsePackedBatch,
        fb_t: torch.Tensor | None,
        rst_t: torch.Tensor | None,
        state: RunMemoryState | None,
        *,
        inplace: bool = True,
        n_steps: int | None = None,
    ) -> tuple[SpireStepOut, RunMemoryState | None]:
        """Deterministic forward-only path returning `(SpireStepOut, new_state)` (no sampling / no aux)."""
        self._ensure_fns(pb.cat.device)
        args, out_state = self._pack_args(
            pb, fb_t, rst_t, state, clone_state=(not inplace), n_steps=n_steps
        )

        fn = (
            self._compiled_fwd_fn
            if (self._compiled_fwd_fn is not None and not self._compile_failed)
            else self._eager_fwd_fn
        )
        assert fn is not None
        try:
            logits, logp, vc, vr, val, h_state_raw, h_opts_raw, logits_base = fn(*args)
        except Exception as exc:
            if fn is self._compiled_fwd_fn:
                warnings.warn(
                    f"CompiledPackedRolloutStep.forward_only falling back to eager after compile error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._compile_failed = True
                assert self._eager_fwd_fn is not None
                logits, logp, vc, vr, val, h_state_raw, h_opts_raw, logits_base = self._eager_fwd_fn(*args)
            else:
                raise

        out = SpireStepOut(
            logits=logits,
            logp=logp,
            v_combat=vc,
            v_run=vr,
            value=val,
            aux_pred=torch.zeros((0,), dtype=torch.float32, device=logits.device),
            h_state_raw=h_state_raw,
            h_opts_raw=h_opts_raw,
            aux_epi_pred=None,
            logits_base=logits_base,
        )
        return out, out_state


__all__ = [
    "CompiledPackedRolloutStep",
    "block_forward_packed",
    "compile_packed_trunk",
    "compute_value_only_packed",
    "embed_packed_sparse",
    "forward_chunk_packed",
    "forward_step_packed",
    "value_forward_packed",
]
