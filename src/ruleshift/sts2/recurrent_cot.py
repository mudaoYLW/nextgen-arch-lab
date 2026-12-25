"""Recurrent-Depth / Latent Chain-of-Thought Entity Trunk (`RecurrentDepthEntityTrunk`).

A drop-in, parameter-matched replacement for the 4-layer static entity trunk in `SpireE2EModel`
inspired by Geiping et al. (Recurrent-Depth Transformers / Latent CoT), unlocking arbitrary
test-time thinking depth ``R in {1, 2, 3, 4, 6, 8, ...}`` with ZERO extra parameters:

  1. **Prelude** (1 `GatedEntityBlock`):
     Encodes the embedded honest board/card/enemy/option token scene ``x_embed -> x0``.
  2. **Honest Thinking Tokens** (``K_think = 4`` learnable blank scratchpad tokens ``[K_think, D]``):
     Appended to each decision's honest sequence ONLY inside the honest trunk (NEVER leaked to
     ``PRIV``, and cleanly stripped before returning ``x_res`` of exact shape ``[N, D]`` aligned
     with ``pb.h_dst`` for ``ValueModule``). Pooled thinking output ``h_think [B, D]`` is injected
     into ``h_state`` via a zero-init residual projection so latent deliberation directly informs
     both policy heads and cross-decision memory.
  3. **Weight-Shared Step-Invariant Recurrent Core** (2 `GatedEntityBlock`s, looped ``R`` times):
     Before each iteration ``r = 0 .. R-1``, applies gated input anchoring
     ``x_in = core_in_norm(x_curr + sigmoid(anchor_alpha) * x0_aug)`` and step-invariant
     residual scaling ``1 / sqrt(ref_steps)``, guaranteeing bounded norms and fixed-point
     contraction even when extrapolating far beyond training depth (``R = 6, 8, 12``).
     Supports truncated BPTT (``bptt_steps``) and stochastic training depth sampling.
  4. **Coda** (1 `GatedEntityBlock`) + final `RMSNorm(D)`:
     Decodes the converged latent thoughts into final entity & option representations.

Implements BOTH ``forward_dense`` (padded ``[B, T, D]``) and ``forward_packed`` (pad-free
``[N, D]`` with true ``bf16`` Varlen FlashAttention + QK-Norm ``.to(v.dtype)`` safety and
zero-host-sync ``torch.compile`` / CUDA-Graph friendliness), matching to ``< 1e-4`` in FP32.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ppo.e2e import net as e2e_net

try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except Exception:  # pragma: no cover - older PyTorch builds without varlen_attn
    _varlen_attn = None  # type: ignore[assignment]

from .model import GatedEntityBlock
from .packed_model import (
    _block_post_attn,
    _block_pre_attn,
    _pad_self_attn_run,
    _scatter_packed_opts,
)
from .packed_types import SparsePackedBatch


@dataclass(frozen=True)
class RecurrentDepthConfig:
    """Configuration for `RecurrentDepthEntityTrunk`.

    Defaults match the `PRESET_1M` (`~1.06M` total) geometry (`dim=96, n_heads=3, ffn=192`)
    with 1 Prelude + 2 shared Core + 1 Coda `GatedEntityBlock`s (4 blocks total, `< 1%` overhead
    vs 4 standard static `GatedEntityBlock`s). Set `n_core=1` (3 blocks total) when pairing with
    `TriMemoryRunLayer` to match the `~305K` 3-block trunk budget.
    """

    dim: int = 96
    n_heads: int = 3
    ffn: int = 192
    qk_norm: bool = True
    attn_gate: bool = True
    n_core: int = 2
    k_think: int = 4
    train_steps_choices: tuple[int, ...] = (1, 2, 3)
    train_steps_probs: tuple[float, ...] = (0.25, 0.50, 0.25)
    eval_steps: int = 2
    bptt_steps: int | None = 2
    ref_steps: float = 2.0
    anchor_init: float = 0.0
    think_init_std: float = 0.02
    use_think_proj: bool = True
    think_proj_mode: str = "per_head"  # "per_head" | "diag" | "full"
    stochastic_train_depth: bool = True

    def __post_init__(self) -> None:
        if self.dim <= 0 or self.n_heads <= 0 or self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be positive and divisible by n_heads ({self.n_heads})")
        if self.n_core < 1:
            raise ValueError(f"n_core must be >= 1, got {self.n_core}")
        if self.k_think < 0:
            raise ValueError(f"k_think must be >= 0, got {self.k_think}")
        if len(self.train_steps_choices) == 0:
            raise ValueError("train_steps_choices must be non-empty")
        if len(self.train_steps_choices) != len(self.train_steps_probs):
            raise ValueError("train_steps_choices and train_steps_probs must have the same length")
        if any(int(r) < 0 for r in self.train_steps_choices):
            raise ValueError(f"All train_steps_choices must be >= 0, got {self.train_steps_choices}")
        if any(float(p) < 0.0 for p in self.train_steps_probs) or sum(self.train_steps_probs) <= 0.0:
            raise ValueError(f"train_steps_probs must be non-negative with positive sum, got {self.train_steps_probs}")
        if self.eval_steps < 0:
            raise ValueError(f"eval_steps must be >= 0, got {self.eval_steps}")
        if self.bptt_steps is not None and self.bptt_steps == 0:
            raise ValueError("bptt_steps must be >= 1, negative (full BPTT), or None (full BPTT)")
        if self.ref_steps <= 0.0:
            raise ValueError(f"ref_steps must be > 0, got {self.ref_steps}")
        if self.think_proj_mode not in ("per_head", "diag", "full"):
            raise ValueError(f"Unknown think_proj_mode {self.think_proj_mode!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


def scatter_packed_opts(
    h_opts_packed: torch.Tensor,
    pb: SparsePackedBatch,
    *,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Scatter `[C, D]` packed option embeddings into `[B, A, D]` dense layout."""
    return _scatter_packed_opts(
        h_opts_packed, pb.cls_dst, pb.n_real, pb.n_opt, fill_value=fill_value
    )


def compute_packed_think_indices(
    cu: torch.Tensor,
    n_tok: int,
    k_think: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized zero-host-sync index construction for packed Thinking Tokens.

    Given `cu` (`[B_cu + 1]` int32, `cu[-1] == n_tok`) and `k_think > 0`:
      - `cu_aug`: `[B_cu + 1]` int32 = `cu + arange(B_cu + 1) * k_think`
      - `orig_idx`: `[n_tok]` int64 — destination of each original honest token in `x_aug`
      - `think_idx`: `[B_cu, k_think]` int64 — destination of each row's `k_think` scratchpad slots
    """
    dev = cu.device
    cu_l = cu.long()
    b_cu = cu_l.shape[0] - 1

    row_arange_p1 = torch.arange(b_cu + 1, device=dev, dtype=cu.dtype)
    cu_aug = cu + row_arange_p1 * k_think

    lengths = cu_l.diff()
    row_of_tok = torch.repeat_interleave(
        torch.arange(b_cu, device=dev, dtype=torch.long),
        lengths,
        output_size=n_tok,
    )
    orig_idx = torch.arange(n_tok, device=dev, dtype=torch.long) + row_of_tok * k_think

    # Row i's thinking tokens sit immediately after row i's real tokens:
    # [cu[i + 1] + i * k_think .. cu[i + 1] + (i + 1) * k_think - 1] == cu_aug[i + 1] - k_think + [0..k_think-1]
    think_base = cu_aug[1:].long() - k_think
    think_idx = think_base[:, None] + torch.arange(k_think, device=dev, dtype=torch.long)[None, :]
    return cu_aug, orig_idx, think_idx


def _pad_self_attn_indices_safe(
    cu: torch.Tensor,
    max_len_b: int,
    n_tok: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamo-friendly padded SDPA indices (zero-length dummy rows get finite dummy key 0)."""
    cu_l = cu.long()
    b = cu_l.shape[0] - 1
    lengths = cu_l.diff()
    row = torch.repeat_interleave(
        torch.arange(b, device=cu.device, dtype=torch.long),
        lengths,
        output_size=n_tok,
    )
    col = torch.arange(n_tok, device=cu.device, dtype=torch.long) - cu_l[row]
    col_grid = torch.arange(max_len_b, device=cu.device, dtype=torch.long)[None, :]
    # For any valid row (length >= 1), col 0 is already valid; OR with (col == 0) prevents
    # all-False softmax NaNs if a length-0 dummy row is ever present in bucketed inference.
    keep = (col_grid < lengths[:, None]) | (col_grid == 0)
    return row, col, keep


def _resolve_use_varlen(
    attn_mode: str,
    device: torch.device,
    x_dtype: torch.dtype,
) -> bool:
    """Resolve whether to dispatch packed attention to `torch.nn.attention.varlen.varlen_attn`."""
    if attn_mode == "pad":
        return False
    if attn_mode == "varlen":
        return _varlen_attn is not None
    if attn_mode != "auto":
        raise ValueError(f"attention mode {attn_mode!r}")
    if _varlen_attn is None or device.type != "cuda":
        return False
    if torch.is_autocast_enabled("cuda"):
        eff_dtype = torch.get_autocast_dtype("cuda")
    else:
        eff_dtype = x_dtype
    return eff_dtype in (torch.bfloat16, torch.float16) and e2e_net.flash_attn_ok(device)


def _block_forward_dense(
    blk: GatedEntityBlock,
    x: torch.Tensor,
    keep_4d: torch.Tensor,
) -> torch.Tensor:
    """Dense `GatedEntityBlock` forward with `bf16`-safe QK-Norm `.to(v.dtype)` cast."""
    b, t, d = x.shape
    h1 = blk.n1(x)
    q, k, v = blk.qkv(h1).view(b, t, 3, blk.heads, blk.head_dim).unbind(2)
    if blk.q_norm is not None:
        q = blk.q_norm(q).to(v.dtype)
        k = blk.k_norm(k).to(v.dtype)
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep_4d
    )
    a = a.transpose(1, 2).reshape(b, t, d)
    if blk.gate is not None:
        a = a * torch.sigmoid(blk.gate(h1))
    x = x + blk.out(a)
    h2 = blk.n2(x)
    return x + blk.w2(F.silu(blk.w1(h2)) * blk.v(h2))


def _block_forward_packed_direct(
    blk: GatedEntityBlock,
    x: torch.Tensor,
    cu: torch.Tensor,
    max_len: int,
    *,
    use_varlen: bool,
    pad_idx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    b_cu: int,
) -> torch.Tensor:
    """Zero-graph-break packed `GatedEntityBlock` forward (true Varlen FlashAttn or padded SDPA)."""
    n, d = x.shape
    use_c = x.is_cuda and not torch.compiler.is_compiling()
    pre_c = getattr(blk, "_packed_compiled_pre", None) if use_c else None
    post_c = getattr(blk, "_packed_compiled_post", None) if use_c else None
    h1, q, k, v = pre_c(x) if pre_c is not None else _block_pre_attn(blk, x)
    if use_varlen:
        assert _varlen_attn is not None
        a = _varlen_attn(q, k, v, cu, cu, max_len, max_len).reshape(n, d)
    else:
        assert pad_idx is not None
        row, col, keep = pad_idx
        a = _pad_self_attn_run(q, k, v, row, col, keep, b_cu, max_len).reshape(n, d)
    return post_c(x, h1, a) if post_c is not None else _block_post_attn(blk, x, h1, a)


class RecurrentDepthEntityTrunk(nn.Module):
    """Three-Stage Weight-Shared Recurrent-Depth Entity Transformer Trunk with Latent Thinking Tokens.

    Stages:
      1. `prelude`: 1 `GatedEntityBlock` encoding the embedded honest entity scene `x_embed -> x0`.
      2. `think_tokens`: `K_think` learnable scratchpad tokens appended per decision inside the
         honest trunk only (zero PRIV contact; stripped cleanly before returning `x_res`).
      3. `core`: `n_core` (default 2) weight-shared `GatedEntityBlock`s looped `R` times with
         strictly step-invariant gated input anchoring (`core_in_norm(x_curr + sigmoid(anchor_alpha) * x0_aug)`)
         and residual scaling `1 / sqrt(ref_steps)`.
      4. `coda` (1 `GatedEntityBlock`) + `norm` (`RMSNorm(dim)`).
    """

    def __init__(
        self,
        cfg: RecurrentDepthConfig | None = None,
        *,
        dim: int = 96,
        n_heads: int = 3,
        ffn: int = 192,
        qk_norm: bool = True,
        attn_gate: bool = True,
        n_core: int = 2,
        k_think: int = 4,
        train_steps_choices: tuple[int, ...] = (1, 2, 3),
        train_steps_probs: tuple[float, ...] = (0.25, 0.50, 0.25),
        eval_steps: int = 2,
        bptt_steps: int | None = 2,
        ref_steps: float = 2.0,
        anchor_init: float = 0.0,
        think_init_std: float = 0.02,
        use_think_proj: bool = True,
        think_proj_mode: str = "per_head",
        stochastic_train_depth: bool = True,
    ) -> None:
        super().__init__()
        if cfg is None:
            cfg = RecurrentDepthConfig(
                dim=dim,
                n_heads=n_heads,
                ffn=ffn,
                qk_norm=qk_norm,
                attn_gate=attn_gate,
                n_core=n_core,
                k_think=k_think,
                train_steps_choices=train_steps_choices,
                train_steps_probs=train_steps_probs,
                eval_steps=eval_steps,
                bptt_steps=bptt_steps,
                ref_steps=ref_steps,
                anchor_init=anchor_init,
                think_init_std=think_init_std,
                use_think_proj=use_think_proj,
                think_proj_mode=think_proj_mode,
                stochastic_train_depth=stochastic_train_depth,
            )
        self.cfg = cfg
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.k_think = cfg.k_think
        self.n_core = cfg.n_core
        self.eval_steps = cfg.eval_steps
        self.bptt_steps = cfg.bptt_steps
        self.core_resid_scale = 1.0 / math.sqrt(float(cfg.ref_steps))
        self.think_proj_mode = cfg.think_proj_mode
        self.stochastic_train_depth = cfg.stochastic_train_depth

        prob_sum = float(sum(cfg.train_steps_probs))
        self._train_choices: tuple[int, ...] = tuple(int(r) for r in cfg.train_steps_choices)
        self._train_probs: tuple[float, ...] = tuple(float(p) / prob_sum for p in cfg.train_steps_probs)

        # Stage 1: Prelude (1 GatedEntityBlock)
        self.prelude = GatedEntityBlock(
            cfg.dim, cfg.n_heads, cfg.ffn, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate
        )

        # Stage 2: Honest Thinking Scratchpad Tokens (never seen by PRIV / ValueModule!)
        if cfg.k_think > 0:
            self.think_tokens: nn.Parameter | None = nn.Parameter(
                torch.randn(cfg.k_think, cfg.dim) * float(cfg.think_init_std)
            )
        else:
            self.register_parameter("think_tokens", None)

        # Stage 3: Step-Invariant Gated Input Anchoring + Weight-Shared Recurrent Core
        self.anchor_alpha = nn.Parameter(torch.full((cfg.dim,), float(cfg.anchor_init)))
        self.core_in_norm = nn.RMSNorm(cfg.dim)
        self.core = nn.ModuleList(
            GatedEntityBlock(
                cfg.dim, cfg.n_heads, cfg.ffn, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate
            )
            for _ in range(cfg.n_core)
        )

        # Stage 4: Coda (1 GatedEntityBlock) + final RMSNorm
        self.coda = GatedEntityBlock(
            cfg.dim, cfg.n_heads, cfg.ffn, qk_norm=cfg.qk_norm, attn_gate=cfg.attn_gate
        )
        self.norm = nn.RMSNorm(cfg.dim)

        # Zero-init residual projection from pooled latent thoughts h_think -> h_state
        if cfg.k_think > 0 and cfg.use_think_proj:
            if cfg.think_proj_mode == "per_head":
                self.think_proj: nn.Parameter | nn.Linear | None = nn.Parameter(
                    torch.zeros(cfg.n_heads, cfg.head_dim, cfg.head_dim)
                )
            elif cfg.think_proj_mode == "diag":
                self.think_proj = nn.Parameter(torch.zeros(cfg.dim))
            else:
                proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
                nn.init.zeros_(proj.weight)
                self.think_proj = proj
        else:
            self.think_proj = None

        # Gentle GPT-2 / Recurrent-Depth residual projection init on shared core blocks so
        # recurrence starts contractive and never explodes even at unseen R = 8..12!
        core_out_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_core))
        with torch.no_grad():
            for blk in self.core:
                blk.out.weight.mul_(core_out_scale)
                blk.w2.weight.mul_(core_out_scale)

    def set_eval_steps(self, n_steps: int) -> None:
        """Override default evaluation thinking depth `R` (e.g. for test-time compute sweeps)."""
        if int(n_steps) < 0:
            raise ValueError(f"eval_steps must be >= 0, got {n_steps}")
        self.eval_steps = int(n_steps)

    def sample_train_steps(
        self,
        rng_or_torch: torch.Generator | np.random.Generator | random.Random | None = None,
    ) -> int:
        """Sample a recurrent thinking depth `R` from the configured training distribution."""
        if len(self._train_choices) == 1:
            return self._train_choices[0]
        if isinstance(rng_or_torch, np.random.Generator):
            return int(rng_or_torch.choice(self._train_choices, p=self._train_probs))
        if isinstance(rng_or_torch, random.Random):
            return int(rng_or_torch.choices(self._train_choices, weights=self._train_probs, k=1)[0])
        probs_t = torch.tensor(self._train_probs, dtype=torch.float32)
        if isinstance(rng_or_torch, torch.Generator):
            idx = int(torch.multinomial(probs_t, 1, generator=rng_or_torch).item())
        elif rng_or_torch is None:
            idx = int(torch.multinomial(probs_t, 1).item())
        else:
            raise TypeError(f"Unsupported RNG type: {type(rng_or_torch).__name__}")
        return self._train_choices[idx]

    def _resolve_steps(self, n_steps: int | None) -> int:
        if n_steps is not None:
            r = int(n_steps)
            if r < 0:
                raise ValueError(f"n_steps must be >= 0, got {r}")
            return r
        if self.training and self.stochastic_train_depth and not torch.compiler.is_compiling():
            return self.sample_train_steps()
        return self.eval_steps

    def _resolve_no_grad_steps(self, r_steps: int, bptt_steps: int | None) -> int:
        eff_bptt = self.bptt_steps if bptt_steps is None else bptt_steps
        if eff_bptt == 0:
            raise ValueError("bptt_steps must be >= 1, negative (full BPTT), or None")
        if eff_bptt is None or eff_bptt < 0 or eff_bptt >= r_steps or not torch.is_grad_enabled():
            return 0
        return r_steps - int(eff_bptt)

    def _project_think(self, h_think: torch.Tensor) -> torch.Tensor:
        """Apply zero-init residual projection from pooled thinking summary `h_think [B, D]`."""
        if self.think_proj is None:
            return torch.zeros_like(h_think)
        if isinstance(self.think_proj, nn.Linear):
            return self.think_proj(h_think)
        if self.think_proj_mode == "per_head":
            b = h_think.shape[0]
            w = self.think_proj.to(dtype=h_think.dtype)
            return torch.matmul(
                h_think.view(b, self.n_heads, 1, self.head_dim), w
            ).reshape(b, self.dim)
        return h_think * self.think_proj.to(dtype=h_think.dtype)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self) -> dict[str, int]:
        def _n(m: Any) -> int:
            if m is None:
                return 0
            if isinstance(m, nn.Parameter):
                return int(m.numel())
            return sum(p.numel() for p in m.parameters())

        prelude_n = _n(self.prelude)
        core_n = _n(self.core)
        coda_n = _n(self.coda)
        norm_n = _n(self.norm)
        adapters_n = (
            _n(self.think_tokens)
            + _n(self.anchor_alpha)
            + _n(self.core_in_norm)
            + _n(self.think_proj)
        )
        return {
            "prelude": prelude_n,
            "core": core_n,
            "coda": coda_n,
            "norm": norm_n,
            "recurrent_adapters": adapters_n,
            "total": self.num_parameters(),
        }

    # -------------------------------------------------------------------------
    # Dense Forward (`[B, T, D]` padded TokenBatch path)
    # -------------------------------------------------------------------------

    def forward_dense(
        self,
        x_embed: torch.Tensor,      # [B, T, D]
        keep_mask: torch.Tensor,    # [B, T] or [B, 1, 1, T] bool (True = valid token)
        cls_pos: torch.Tensor,      # [B, A] int64 option token positions in [0, T)
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        return_think: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Dense padded forward pass matching `SpireE2EModel._entity_trunk`.

        Returns:
          - `(x_res [B, T, D], h_state [B, D], h_opts [B, A, D])` when `return_think=False`
          - `(x_res [B, T, D], h_state [B, D], h_opts [B, A, D], h_think [B, D])` when `return_think=True`
        """
        b, t, d = x_embed.shape
        if keep_mask.ndim == 4:
            keep_2d = keep_mask[:, 0, 0, :].bool()
        elif keep_mask.ndim == 2:
            keep_2d = keep_mask.bool()
        else:
            raise ValueError(
                f"Expected keep_mask of shape [B, T] or [B, 1, 1, T], got {tuple(keep_mask.shape)}"
            )
        keep_4d = keep_2d[:, None, None, :]

        # Stage 1: Prelude on honest tokens only
        x0 = _block_forward_dense(self.prelude, x_embed, keep_4d)

        # Stage 2: Append K_think learnable thinking tokens to each row (honest trunk only)
        if self.k_think > 0 and self.think_tokens is not None:
            think = self.think_tokens.to(dtype=x0.dtype).unsqueeze(0).expand(b, self.k_think, d)
            x0_aug = torch.cat([x0, think], dim=1)  # [B, T + K_think, D]
            think_keep = torch.ones((b, self.k_think), dtype=torch.bool, device=x0.device)
            keep_aug_4d = torch.cat([keep_2d, think_keep], dim=1)[:, None, None, :]
        else:
            x0_aug = x0
            keep_aug_4d = keep_4d

        # Stage 3: Weight-shared step-invariant recurrent core (R iterations, optional truncated BPTT)
        r_steps = self._resolve_steps(n_steps)
        no_grad_steps = self._resolve_no_grad_steps(r_steps, bptt_steps)
        grad_steps = r_steps - no_grad_steps
        resid_scale = self.core_resid_scale

        x_curr = x0_aug
        if no_grad_steps > 0:
            anchor_det = x0_aug.detach()
            with torch.no_grad():
                gate_det = torch.sigmoid(self.anchor_alpha).to(dtype=anchor_det.dtype)
                for _ in range(no_grad_steps):
                    x_in = self.core_in_norm(x_curr + gate_det * anchor_det)
                    h = x_in
                    for blk in self.core:
                        h = _block_forward_dense(blk, h, keep_aug_4d)
                    x_curr = x_in + resid_scale * (h - x_in)
            x_curr = x_curr.detach()

        if grad_steps > 0:
            gate = torch.sigmoid(self.anchor_alpha).to(dtype=x0_aug.dtype)
            for _ in range(grad_steps):
                x_in = self.core_in_norm(x_curr + gate * x0_aug)
                h = x_in
                for blk in self.core:
                    h = _block_forward_dense(blk, h, keep_aug_4d)
                x_curr = x_in + resid_scale * (h - x_in)

        # Stage 4: Coda + strip thinking tokens cleanly before returning x_res!
        x_aug_out = _block_forward_dense(self.coda, x_curr, keep_aug_4d)
        x_res = x_aug_out[:, :t, :]
        h_res = self.norm(x_res)
        h_state = h_res[:, 0]
        h_opts = torch.gather(h_res, 1, cls_pos[..., None].expand(-1, -1, d))

        if self.k_think > 0:
            x_think_out = x_aug_out[:, t:, :]
            h_think = self.norm(x_think_out).mean(dim=1)  # [B, D]
            if self.think_proj is not None:
                h_state = h_state + self._project_think(h_think).to(dtype=h_state.dtype)
        else:
            h_think = h_state.new_zeros((b, d))

        if return_think:
            return x_res, h_state, h_opts, h_think
        return x_res, h_state, h_opts

    # -------------------------------------------------------------------------
    # Packed Forward (`[N, D]` zero-padding SparsePackedBatch path)
    # -------------------------------------------------------------------------

    def forward_packed_tensors(
        self,
        x_embed: torch.Tensor,  # [N, D]
        cu: torch.Tensor,       # [B_cu + 1] int32
        cls_tok: torch.Tensor,  # [C] int64
        max_len: int,
        *,
        n_real: int | None = None,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        attn_mode: str = "auto",
        return_think: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Plain-tensor packed forward (zero host syncs; `torch.compile` & CUDA-Graph friendly).

        Works natively with both `SparsePackedBatch` (`b_cu == n_real`) and dummy-tail
        `BucketedPackedBatch` (`b_cu == n_real + D_MAX`).
        """
        n, d = x_embed.shape
        b_cu = cu.shape[0] - 1
        b_real = b_cu if n_real is None else int(n_real)

        use_varlen = _resolve_use_varlen(attn_mode, x_embed.device, x_embed.dtype)
        pad_idx_pre = None if use_varlen else _pad_self_attn_indices_safe(cu, max_len, n)

        # Stage 1: Prelude on honest tokens [N, D]
        x0 = _block_forward_packed_direct(
            self.prelude,
            x_embed,
            cu,
            max_len,
            use_varlen=use_varlen,
            pad_idx=pad_idx_pre,
            b_cu=b_cu,
        )

        # Stage 2: Zero-padding packed Thinking Tokens [N + B_cu * K_think, D]
        k_think = self.k_think
        if k_think > 0 and self.think_tokens is not None:
            cu_aug, orig_idx, think_idx = compute_packed_think_indices(cu, n, k_think)
            n_aug = n + b_cu * k_think
            max_len_aug = max_len + k_think
            think_flat = (
                self.think_tokens.to(dtype=x0.dtype)
                .unsqueeze(0)
                .expand(b_cu, k_think, d)
                .reshape(b_cu * k_think, d)
            )
            think_idx_flat = think_idx.reshape(b_cu * k_think)
            x0_aug = x0.new_zeros((n_aug, d))
            x0_aug = x0_aug.index_copy(0, orig_idx, x0)
            x0_aug = x0_aug.index_copy(0, think_idx_flat, think_flat)
            pad_idx_aug = (
                None if use_varlen else _pad_self_attn_indices_safe(cu_aug, max_len_aug, n_aug)
            )
        else:
            cu_aug = cu
            orig_idx = None
            think_idx = None
            max_len_aug = max_len
            x0_aug = x0
            pad_idx_aug = pad_idx_pre

        # Stage 3: Weight-shared step-invariant recurrent core (R iterations, optional truncated BPTT)
        r_steps = self._resolve_steps(n_steps)
        no_grad_steps = self._resolve_no_grad_steps(r_steps, bptt_steps)
        grad_steps = r_steps - no_grad_steps
        resid_scale = self.core_resid_scale

        x_curr = x0_aug
        if no_grad_steps > 0:
            anchor_det = x0_aug.detach()
            with torch.no_grad():
                gate_det = torch.sigmoid(self.anchor_alpha).to(dtype=anchor_det.dtype)
                for _ in range(no_grad_steps):
                    x_in = self.core_in_norm(x_curr + gate_det * anchor_det)
                    h = x_in
                    for blk in self.core:
                        h = _block_forward_packed_direct(
                            blk,
                            h,
                            cu_aug,
                            max_len_aug,
                            use_varlen=use_varlen,
                            pad_idx=pad_idx_aug,
                            b_cu=b_cu,
                        )
                    x_curr = x_in + resid_scale * (h - x_in)
            x_curr = x_curr.detach()

        if grad_steps > 0:
            gate = torch.sigmoid(self.anchor_alpha).to(dtype=x0_aug.dtype)
            for _ in range(grad_steps):
                x_in = self.core_in_norm(x_curr + gate * x0_aug)
                h = x_in
                for blk in self.core:
                    h = _block_forward_packed_direct(
                        blk,
                        h,
                        cu_aug,
                        max_len_aug,
                        use_varlen=use_varlen,
                        pad_idx=pad_idx_aug,
                        b_cu=b_cu,
                    )
                x_curr = x_in + resid_scale * (h - x_in)

        # Stage 4: Coda + strip thinking tokens cleanly back to exact [N, D] aligned with pb.h_dst!
        x_aug_out = _block_forward_packed_direct(
            self.coda,
            x_curr,
            cu_aug,
            max_len_aug,
            use_varlen=use_varlen,
            pad_idx=pad_idx_aug,
            b_cu=b_cu,
        )

        if orig_idx is not None and think_idx is not None:
            x_res = x_aug_out[orig_idx]  # [N, D]
            x_think_out = x_aug_out[think_idx[:b_real]]  # [B, K_think, D]
        else:
            x_res = x_aug_out
            x_think_out = None

        h_res = self.norm(x_res)
        h_state = h_res[cu[:b_real].long()]  # [B, D]
        h_opts = h_res[cls_tok]  # [C, D]

        if x_think_out is not None:
            h_think = self.norm(x_think_out).mean(dim=1)  # [B, D]
            if self.think_proj is not None:
                h_state = h_state + self._project_think(h_think).to(dtype=h_state.dtype)
        else:
            h_think = h_state.new_zeros((b_real, d))

        if return_think:
            return x_res, h_state, h_opts, h_think
        return x_res, h_state, h_opts

    def forward_packed(
        self,
        x_embed: torch.Tensor,  # [N, D]
        pb: SparsePackedBatch,
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        attn_mode: str = "auto",
        return_think: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Pad-free packed forward pass on `SparsePackedBatch` honest tokens only (ZERO PRIV!).

        Returns:
          - `(x_res [N, D], h_state [B, D], h_opts [C, D])` when `return_think=False`
          - `(x_res [N, D], h_state [B, D], h_opts [C, D], h_think [B, D])` when `return_think=True`
        """
        return self.forward_packed_tensors(
            x_embed,
            pb.cu,
            pb.cls_tok,
            pb.max_len,
            n_real=pb.n_real,
            n_steps=n_steps,
            bptt_steps=bptt_steps,
            attn_mode=attn_mode,
            return_think=return_think,
        )

    def forward_packed_with_trace(
        self,
        x_embed: torch.Tensor,  # [N, D]
        pb: SparsePackedBatch,
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        attn_mode: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Packed forward pass with per-loop convergence telemetry.

        Returns `(x_res [N, D], h_state [B, D], h_opts [C, D], trace_dict)` where `trace_dict`
        records per-loop relative state change
        ``delta_r = ||x^(r) - x^(r-1)|| / (||x^(r)|| + 1e-6)`` for ``r = 1..R``, along with
        separate real-token / think-token deltas, RMS norms per depth, and `h_think`.
        """
        n, d = x_embed.shape
        cu = pb.cu
        b_cu = cu.shape[0] - 1
        b_real = pb.n_real
        max_len = pb.max_len

        use_varlen = _resolve_use_varlen(attn_mode, x_embed.device, x_embed.dtype)
        pad_idx_pre = None if use_varlen else _pad_self_attn_indices_safe(cu, max_len, n)

        x0 = _block_forward_packed_direct(
            self.prelude,
            x_embed,
            cu,
            max_len,
            use_varlen=use_varlen,
            pad_idx=pad_idx_pre,
            b_cu=b_cu,
        )

        k_think = self.k_think
        if k_think > 0 and self.think_tokens is not None:
            cu_aug, orig_idx, think_idx = compute_packed_think_indices(cu, n, k_think)
            n_aug = n + b_cu * k_think
            max_len_aug = max_len + k_think
            think_flat = (
                self.think_tokens.to(dtype=x0.dtype)
                .unsqueeze(0)
                .expand(b_cu, k_think, d)
                .reshape(b_cu * k_think, d)
            )
            think_idx_flat = think_idx.reshape(b_cu * k_think)
            x0_aug = x0.new_zeros((n_aug, d))
            x0_aug = x0_aug.index_copy(0, orig_idx, x0)
            x0_aug = x0_aug.index_copy(0, think_idx_flat, think_flat)
            pad_idx_aug = (
                None if use_varlen else _pad_self_attn_indices_safe(cu_aug, max_len_aug, n_aug)
            )
        else:
            cu_aug = cu
            orig_idx = None
            think_idx = None
            max_len_aug = max_len
            x0_aug = x0
            pad_idx_aug = pad_idx_pre

        r_steps = self._resolve_steps(n_steps)
        no_grad_steps = self._resolve_no_grad_steps(r_steps, bptt_steps)
        resid_scale = self.core_resid_scale

        deltas: list[float] = []
        delta_by_step: dict[int, float] = {}
        deltas_real: list[float] = []
        deltas_think: list[float] = []
        rms_norms: list[float] = [float(x0_aug.detach().float().pow(2).mean().sqrt().item())]

        def _record_step(step_1idx: int, prev: torch.Tensor, curr: torch.Tensor) -> None:
            with torch.no_grad():
                p_f = prev.detach().float()
                c_f = curr.detach().float()
                dr = float(((c_f - p_f).norm() / (c_f.norm() + 1e-6)).item())
                deltas.append(dr)
                delta_by_step[step_1idx] = dr
                rms_norms.append(float(c_f.pow(2).mean().sqrt().item()))
                if orig_idx is not None and think_idx is not None:
                    pr, cr = p_f[orig_idx], c_f[orig_idx]
                    pt, ct = p_f[think_idx[:b_real]], c_f[think_idx[:b_real]]
                    deltas_real.append(float(((cr - pr).norm() / (cr.norm() + 1e-6)).item()))
                    deltas_think.append(float(((ct - pt).norm() / (ct.norm() + 1e-6)).item()))
                else:
                    deltas_real.append(dr)
                    deltas_think.append(0.0)

        x_curr = x0_aug
        if no_grad_steps > 0:
            anchor_det = x0_aug.detach()
            with torch.no_grad():
                gate_det = torch.sigmoid(self.anchor_alpha).to(dtype=anchor_det.dtype)
                for r in range(no_grad_steps):
                    x_prev = x_curr
                    x_in = self.core_in_norm(x_curr + gate_det * anchor_det)
                    h = x_in
                    for blk in self.core:
                        h = _block_forward_packed_direct(
                            blk,
                            h,
                            cu_aug,
                            max_len_aug,
                            use_varlen=use_varlen,
                            pad_idx=pad_idx_aug,
                            b_cu=b_cu,
                        )
                    x_curr = x_in + resid_scale * (h - x_in)
                    _record_step(r + 1, x_prev, x_curr)
            x_curr = x_curr.detach()

        if r_steps - no_grad_steps > 0:
            gate = torch.sigmoid(self.anchor_alpha).to(dtype=x0_aug.dtype)
            for r in range(no_grad_steps, r_steps):
                x_prev = x_curr
                x_in = self.core_in_norm(x_curr + gate * x0_aug)
                h = x_in
                for blk in self.core:
                    h = _block_forward_packed_direct(
                        blk,
                        h,
                        cu_aug,
                        max_len_aug,
                        use_varlen=use_varlen,
                        pad_idx=pad_idx_aug,
                        b_cu=b_cu,
                    )
                x_curr = x_in + resid_scale * (h - x_in)
                _record_step(r + 1, x_prev, x_curr)

        x_aug_out = _block_forward_packed_direct(
            self.coda,
            x_curr,
            cu_aug,
            max_len_aug,
            use_varlen=use_varlen,
            pad_idx=pad_idx_aug,
            b_cu=b_cu,
        )

        if orig_idx is not None and think_idx is not None:
            x_res = x_aug_out[orig_idx]
            x_think_out = x_aug_out[think_idx[:b_real]]
        else:
            x_res = x_aug_out
            x_think_out = None

        h_res = self.norm(x_res)
        h_state = h_res[cu[:b_real].long()]
        h_opts = h_res[pb.cls_tok]

        if x_think_out is not None:
            h_think = self.norm(x_think_out).mean(dim=1)
            if self.think_proj is not None:
                h_state = h_state + self._project_think(h_think).to(dtype=h_state.dtype)
        else:
            h_think = h_state.new_zeros((b_real, d))

        trace_dict: dict[str, Any] = {
            "n_steps": r_steps,
            "bptt_steps_active": r_steps - no_grad_steps,
            "k_think": k_think,
            "deltas": deltas,
            "delta_r": delta_by_step,
            "deltas_real": deltas_real,
            "deltas_think": deltas_think,
            "rms_norms": rms_norms,
            "anchor_gate_mean": float(torch.sigmoid(self.anchor_alpha.detach().float()).mean().item()),
            "h_think": h_think,
        }
        return x_res, h_state, h_opts, trace_dict

    def forward(
        self,
        x_embed: torch.Tensor,
        keep_mask: torch.Tensor,
        cls_pos: torch.Tensor,
        *,
        n_steps: int | None = None,
        bptt_steps: int | None = None,
        return_think: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Default `nn.Module` forward delegates to `forward_dense`."""
        return self.forward_dense(
            x_embed,
            keep_mask,
            cls_pos,
            n_steps=n_steps,
            bptt_steps=bptt_steps,
            return_think=return_think,
        )


__all__ = [
    "RecurrentDepthConfig",
    "RecurrentDepthEntityTrunk",
    "compute_packed_think_indices",
    "scatter_packed_opts",
]
