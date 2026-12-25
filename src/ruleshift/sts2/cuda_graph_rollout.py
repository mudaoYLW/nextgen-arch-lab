"""Bucketed Dummy-Tail CUDA Graph Rollout Runner for `A10-SpireNet` (`CudaGraphRolloutRunner`).

Captures real `torch.cuda.CUDAGraph`s per `(N_b, C_b, P_b, A_b, max_len_b)` bucket for the
policy-only streaming rollout step (`compute_value=False, compute_aux=False`) + `softmax` +
`multinomial` + `gather(logp)` + in-place `record_step_action` on Ampere+ GPUs (`flash_attn_ok`
with `amp_dtype == torch.bfloat16`, e.g., L4 `sm_89`, RTX 3060 `sm_86`, A100 `sm_80`), with
automatic transparent fallback to `CompiledPackedRolloutStep` on CPU, T4 (`sm_75`), irregular
batch sizes, or batches exceeding the max bucket.

Exact mathematical isolation of dummy-tail padding:
  - Total tokens are padded to `N_b >= N_real + 1`, guaranteeing token `N_b - 1` is strictly a
    dummy token outside all real rows `0..B-1`.
  - `cu` has fixed length `B + D_MAX + 1` where `D_MAX = ceil(N_b / max_len_b)`:
      `cu[:B + 1] = pb.cu`, `cu[B + d] = min(N_b, N_real + d * max_len_b)`.
    Every real row `0..B-1` keeps its exact `[cu[i], cu[i+1])` slice, every dummy row has length
    `<= max_len_b` (100% legal for `varlen_attn(..., max_len_b, max_len_b)`), and dummy tokens
    never attend to or leak into any real row.
  - Unused sparse pool entries `[P_real:P_b]` target dummy token `N_b - 1` with `pool_vid = 0`,
    `pool_w = 0.0` (zero effect on real tokens `0..N_real-1`).
  - Unused class entries `[C_real:C_b]` target dummy token `N_b - 1`, `cls_kind = 0`, `cls_row = B`
    (1-extra zero dummy state row), and `cls_dst = B * A_b` (1-extra dummy scatter slot in
    `[B * A_b + 1]` buffers), leaving real rows `[0..B-1]` options, logits, and memory state
    100% untouched (`< 1e-5` parity vs unpadded `forward_step_packed` across all 4 arms!).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
import weakref

import torch
import torch.nn.functional as F

from ppo.e2e import net as e2e_net

try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except Exception:  # pragma: no cover
    _varlen_attn = None  # type: ignore[assignment]

from .model import FEEDBACK_DIM, RunMemoryState, SpireE2EModel, SpireStepOut
from .packed_model import (
    CompiledPackedRolloutStep,
    _block_post_attn,
    _block_pre_attn,
    _pad_self_attn_indices,
    _pad_self_attn_run,
    _resolve_attn_mode,
    _trimem_step_plain_tensors,
    embed_packed_sparse,
)
from .packed_types import N_CAT, N_CONT, SparsePackedBatch


# Geometric rollout bucket ladders (keeps captured graph count small, ~4-10 in steady training)
TOKEN_BUCKETS: tuple[int, ...] = (
    512,
    1024,
    2048,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
)
CLS_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192)
POOL_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
OPT_BUCKETS: tuple[int, ...] = tuple(e2e_net.OPT_BUCKETS)
MAX_LEN_BUCKETS: tuple[int, ...] = (128, 256)


@dataclass
class BucketedPackedBatch:
    """Fixed-shape dummy-tail padded sparse packed batch for CUDA Graph capture & CPU parity testing."""

    n_real: int               # B real rows
    n_tok_bucket: int         # N_b (>= N_real + 1)
    n_cls_bucket: int         # C_b (>= C_real)
    n_pool_bucket: int        # P_b (>= P_real)
    n_opt: int                # A_b (>= pb.n_opt)
    max_len: int              # max_len_b (>= pb.max_len)
    n_dummy_rows: int         # D_MAX = ceil(N_b / max_len_b) >= 1
    cat: torch.Tensor         # [N_b, N_CAT] int64
    cont: torch.Tensor        # [N_b, N_CONT] float32
    sec: torch.Tensor         # [N_b] int64
    cu: torch.Tensor          # [B + D_MAX + 1] int32
    pool_tok: torch.Tensor    # [P_b] int64
    pool_vid: torch.Tensor    # [P_b] int64
    pool_w: torch.Tensor      # [P_b] float32
    cls_tok: torch.Tensor     # [C_b] int64
    cls_kind: torch.Tensor    # [C_b] int64
    cls_row: torch.Tensor     # [C_b] int64 (0..B-1 for real, B for dummy)
    cls_dst: torch.Tensor     # [C_b] int64 (cls_row * A_b + cls_col for real, B * A_b for dummy)
    is_combat_pad: torch.Tensor  # [B + 1] bool (index B is always False)


def _pick_ge(val: int, ladder: tuple[int, ...]) -> int | None:
    for b in ladder:
        if val <= b:
            return b
    return None


def select_rollout_bucket(
    pb: SparsePackedBatch,
    *,
    token_buckets: tuple[int, ...] = TOKEN_BUCKETS,
    cls_buckets: tuple[int, ...] = CLS_BUCKETS,
    pool_buckets: tuple[int, ...] = POOL_BUCKETS,
    opt_buckets: tuple[int, ...] = OPT_BUCKETS,
    max_len_buckets: tuple[int, ...] = MAX_LEN_BUCKETS,
) -> tuple[int, int, int, int, int] | None:
    """Pick smallest `(N_b, C_b, P_b, A_b, max_len_b)` bucket fitting `pb`, or `None` if overflow."""
    n_real_tok = int(pb.cat.shape[0])
    c_real = int(pb.cls_tok.shape[0])
    p_real = int(pb.pool_tok.shape[0])

    # Require N_b >= N_real + 1 so token `N_b - 1` is strictly a dummy token!
    N_b = _pick_ge(n_real_tok + 1, token_buckets)
    C_b = _pick_ge(max(1, c_real), cls_buckets)
    P_b = _pick_ge(max(1, p_real), pool_buckets)
    A_b = _pick_ge(max(1, int(pb.n_opt)), opt_buckets)
    max_len_b = _pick_ge(max(1, int(pb.max_len)), max_len_buckets)
    if None in (N_b, C_b, P_b, A_b, max_len_b):
        return None
    assert (
        N_b is not None
        and C_b is not None
        and P_b is not None
        and A_b is not None
        and max_len_b is not None
    )
    return (N_b, C_b, P_b, A_b, max_len_b)


def _alloc_bucket_buffers(
    batch_size: int,
    N_b: int,
    C_b: int,
    P_b: int,
    A_b: int,
    max_len_b: int,
    device: torch.device,
) -> tuple[BucketedPackedBatch, torch.Tensor]:
    """Allocate fixed-shape static buffers and dummy-row offset vector for one bucket."""
    B = int(batch_size)
    d_max = max(1, math.ceil(int(N_b) / max(1, int(max_len_b))))
    bpb = BucketedPackedBatch(
        n_real=B,
        n_tok_bucket=int(N_b),
        n_cls_bucket=int(C_b),
        n_pool_bucket=int(P_b),
        n_opt=int(A_b),
        max_len=int(max_len_b),
        n_dummy_rows=d_max,
        cat=torch.zeros((N_b, N_CAT), dtype=torch.long, device=device),
        cont=torch.zeros((N_b, N_CONT), dtype=torch.float32, device=device),
        sec=torch.zeros((N_b,), dtype=torch.long, device=device),
        cu=torch.zeros((B + d_max + 1,), dtype=torch.int32, device=device),
        pool_tok=torch.full((P_b,), N_b - 1, dtype=torch.long, device=device),
        pool_vid=torch.zeros((P_b,), dtype=torch.long, device=device),
        pool_w=torch.zeros((P_b,), dtype=torch.float32, device=device),
        cls_tok=torch.full((C_b,), N_b - 1, dtype=torch.long, device=device),
        cls_kind=torch.zeros((C_b,), dtype=torch.long, device=device),
        cls_row=torch.full((C_b,), B, dtype=torch.long, device=device),
        cls_dst=torch.full((C_b,), B * A_b, dtype=torch.long, device=device),
        is_combat_pad=torch.zeros((B + 1,), dtype=torch.bool, device=device),
    )
    dummy_offsets = torch.arange(1, d_max + 1, dtype=torch.int32, device=device) * int(max_len_b)
    return bpb, dummy_offsets


def copy_sparse_packed_into_bucket_buffers(
    pb: SparsePackedBatch,
    dst: BucketedPackedBatch,
    dummy_offsets: torch.Tensor,
) -> None:
    """Copy a live `SparsePackedBatch` into pre-allocated static bucket buffers (ZERO host syncs!)."""
    B = dst.n_real
    N_b = dst.n_tok_bucket
    C_b = dst.n_cls_bucket
    P_b = dst.n_pool_bucket
    A_b = dst.n_opt
    max_len_b = dst.max_len

    n_real_tok = int(pb.cat.shape[0])
    c_real = int(pb.cls_tok.shape[0])
    p_real = int(pb.pool_tok.shape[0])

    if pb.n_real != B:
        raise ValueError(f"Batch size mismatch: pb.n_real={pb.n_real} != bucket B={B}")
    if N_b < n_real_tok + 1:
        raise ValueError(f"N_b ({N_b}) must be >= N_real + 1 ({n_real_tok + 1})")
    if C_b < c_real:
        raise ValueError(f"C_b ({C_b}) must be >= C_real ({c_real})")
    if P_b < p_real:
        raise ValueError(f"P_b ({P_b}) must be >= P_real ({p_real})")
    if A_b < pb.n_opt:
        raise ValueError(f"A_b ({A_b}) must be >= pb.n_opt ({pb.n_opt})")
    if max_len_b < pb.max_len:
        raise ValueError(f"max_len_b ({max_len_b}) must be >= pb.max_len ({pb.max_len})")

    # 1. Honest tokens + zero-filled dummy tail tokens [N_real : N_b)
    if n_real_tok > 0:
        dst.cat[:n_real_tok].copy_(pb.cat)
        dst.cont[:n_real_tok].copy_(pb.cont)
        dst.sec[:n_real_tok].copy_(pb.sec)
    dst.cat[n_real_tok:].zero_()
    dst.cont[n_real_tok:].zero_()
    dst.sec[n_real_tok:].zero_()

    # 2. Cumulative lengths: B real rows + D_MAX dummy rows each of length <= max_len_b
    dst.cu[: B + 1].copy_(pb.cu)
    torch.add(pb.cu[B], dummy_offsets, out=dst.cu[B + 1 :])
    dst.cu[B + 1 :].clamp_(max=N_b)

    # 3. Sparse pools: unused entries point to dummy token (N_b - 1) with vid=0, w=0.0
    if p_real > 0:
        dst.pool_tok[:p_real].copy_(pb.pool_tok)
        dst.pool_vid[:p_real].copy_(pb.pool_vid)
        dst.pool_w[:p_real].copy_(pb.pool_w)
    if p_real < P_b:
        dst.pool_tok[p_real:].fill_(N_b - 1)
        dst.pool_vid[p_real:].zero_()
        dst.pool_w[p_real:].zero_()

    # 4. Action classes: unused entries point to dummy token (N_b - 1), row B, scatter slot B * A_b
    if c_real > 0:
        dst.cls_tok[:c_real].copy_(pb.cls_tok)
        dst.cls_kind[:c_real].copy_(pb.cls_kind)
        dst.cls_row[:c_real].copy_(pb.cls_row)
        if A_b == pb.n_opt:
            dst.cls_dst[:c_real].copy_(pb.cls_dst)
        else:
            dst.cls_dst[:c_real].copy_(pb.cls_row * A_b + pb.cls_col)
    if c_real < C_b:
        dst.cls_tok[c_real:].fill_(N_b - 1)
        dst.cls_kind[c_real:].zero_()
        dst.cls_row[c_real:].fill_(B)
        dst.cls_dst[c_real:].fill_(B * A_b)

    # 5. Combat flag with dummy row B always False
    dst.is_combat_pad[:B].copy_(pb.is_combat)
    dst.is_combat_pad[B] = False


def pad_sparse_packed_to_bucket(
    pb: SparsePackedBatch,
    N_b: int,
    C_b: int,
    P_b: int,
    A_b: int,
    max_len_b: int,
) -> BucketedPackedBatch:
    """Pure-PyTorch helper padding `pb` into a fixed `(N_b, C_b, P_b, A_b, max_len_b)` bucket.

    Works identically on both CPU and CUDA so dummy-tail isolation math can be unit-tested
    directly on CPU without a GPU.
    """
    bpb, dummy_offsets = _alloc_bucket_buffers(
        pb.n_real, N_b, C_b, P_b, A_b, max_len_b, pb.cat.device
    )
    copy_sparse_packed_into_bucket_buffers(pb, bpb, dummy_offsets)
    return bpb


def _pad_self_attn_run_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    keep: torch.Tensor,
    b_total: int,
    max_len_b: int,
) -> torch.Tensor:
    """Padded SDPA helper keeping empty dummy rows NaN-free (index 0 unmasked on length-0 rows)."""
    keep_safe = keep.clone()
    keep_safe[:, 0] = True
    return _pad_self_attn_run(q, k, v, row, col, keep_safe, b_total, max_len_b)


def forward_bucketed_step(
    model: SpireE2EModel,
    bpb: BucketedPackedBatch,
    fb_t: torch.Tensor | None,
    rst_t: torch.Tensor | None,
    state: RunMemoryState | None,
    *,
    inplace: bool = True,
    use_triton_step: bool = True,
    attn_mode: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, RunMemoryState | None]:
    """Policy-only (`compute_value=False, compute_aux=False`) forward on a `BucketedPackedBatch`.

    100% CUDA-Graph-capture safe (zero host-device syncs, fixed tensor shapes, in-place memory
    updates via Triton custom ops). Also runs directly on CPU for deterministic parity verification.

    Returns `(logits [B, A_b], logp [B, A_b], h_state_raw [B, D], h_opts_raw [B, A_b, D] or None, new_state)`.
    """
    B = bpb.n_real
    A_b = bpb.n_opt
    N_b = bpb.n_tok_bucket
    D = model.cfg.dim
    dev = bpb.cat.device

    # Resolve attention mode cleanly based on device and active autocast dtype
    if torch.is_autocast_enabled(dev.type):
        active_amp_dtype = torch.get_autocast_dtype(dev.type)
    else:
        active_amp_dtype = torch.float32
    resolved_mode = _resolve_attn_mode(attn_mode, dev, active_amp_dtype)
    use_varlen = resolved_mode == "varlen" and _varlen_attn is not None

    x = embed_packed_sparse(
        model,
        bpb.cat,
        bpb.cont,
        bpb.sec,
        bpb.pool_tok,
        bpb.pool_vid,
        bpb.pool_w,
        priv=False,
        use_compiled_submodules=False,
    )

    b_total = B + bpb.n_dummy_rows
    pad_idx = None if use_varlen else _pad_self_attn_indices(bpb.cu, bpb.max_len, N_b)
    for blk in model.blocks:
        h1, q, k, v = _block_pre_attn(blk, x)
        if use_varlen:
            a = _varlen_attn(q, k, v, bpb.cu, bpb.cu, bpb.max_len, bpb.max_len).reshape(N_b, D)
        else:
            assert pad_idx is not None
            row_p, col_p, keep_p = pad_idx
            a = _pad_self_attn_run_safe(q, k, v, row_p, col_p, keep_p, b_total, bpb.max_len).reshape(
                N_b, D
            )
        x = _block_post_attn(blk, x, h1, a)

    h = model.norm(x)
    # Strictly select the B real rows' RUNCTX tokens (never dummy tail rows!)
    h_state = h[bpb.cu[:B].long()]  # [B, D]
    h_opts_packed = h[bpb.cls_tok]  # [C_b, D]

    h_opts_dense: torch.Tensor | None = None
    out_state: RunMemoryState | None = None
    if model.run_mem is not None:
        # 1-extra dummy slot at index B * A_b absorbs all unused [C_real : C_b) entries safely!
        opts_flat = h_opts_packed.new_zeros((B * A_b + 1, D))
        opts_flat[bpb.cls_dst] = h_opts_packed
        h_opts_dense = opts_flat[: B * A_b].view(B, A_b, D)

        if state is None:
            out_state = model.run_mem.init_state(B, dev)
        elif inplace:
            out_state = state
        else:
            out_state = state.clone()

        fb_use = (
            fb_t
            if fb_t is not None
            else torch.zeros((B, FEEDBACK_DIM), dtype=torch.float32, device=dev)
        )
        rst_use = (
            rst_t
            if rst_t is not None
            else torch.zeros((B,), dtype=torch.bool, device=dev)
        )

        h_state_aug, h_opts_aug = _trimem_step_plain_tensors(
            model.run_mem,
            h_state,
            h_opts_dense,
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
            use_triton_step=use_triton_step,
        )
        # Pad 1 extra zero slot so dummy cls_dst == B * A_b reads valid zeros!
        ho_aug_pad = F.pad(h_opts_aug.reshape(B * A_b, D), (0, 0, 0, 1))
        h_opts_aug_packed = ho_aug_pad[bpb.cls_dst]
    else:
        h_state_aug = h_state
        h_opts_aug_packed = h_opts_packed

    # Policy head with 1-extra dummy state row (index B) + 1-extra dummy scatter slot (B * A_b)
    e_kind = model.kind(bpb.cls_kind)
    hs_cast_pad = F.pad(h_state_aug.to(e_kind.dtype), (0, 0, 0, 1))  # [B + 1, D]
    ho_cast = h_opts_aug_packed.to(e_kind.dtype)
    zc = model.head_combat.forward_packed(ho_cast, hs_cast_pad, e_kind, bpb.cls_row)
    zo = model.head_ooc.forward_packed(ho_cast, hs_cast_pad, e_kind, bpb.cls_row)
    z = torch.where(bpb.is_combat_pad[bpb.cls_row], zc, zo)

    logits_flat = z.new_full((B * A_b + 1,), float("-inf"))
    logits_flat[bpb.cls_dst] = z
    logits = logits_flat[: B * A_b].view(B, A_b).float()
    logp = torch.log_softmax(logits, dim=-1)

    return logits, logp, h_state.float(), h_opts_dense.float() if h_opts_dense is not None else None, out_state


def _state_ptr_key(state: RunMemoryState) -> tuple[int, ...]:
    return (
        int(state.M_lin.data_ptr()),
        int(state.epi_k.data_ptr()),
        int(state.epi_v.data_ptr()),
        int(state.epi_w.data_ptr()),
        int(state.epi_haz.data_ptr()),
        int(state.epi_rid.data_ptr()),
        int(state.epi_ptr.data_ptr()),
        int(state.cur_rid.data_ptr()),
    )


def _restore_state_inplace(
    dst: RunMemoryState,
    src: RunMemoryState,
    static_prev_act_h: torch.Tensor,
    static_prev_state_h: torch.Tensor,
) -> None:
    dst.M_lin.copy_(src.M_lin)
    dst.epi_k.copy_(src.epi_k)
    dst.epi_v.copy_(src.epi_v)
    dst.epi_w.copy_(src.epi_w)
    dst.epi_haz.copy_(src.epi_haz)
    dst.epi_rid.copy_(src.epi_rid)
    dst.epi_ptr.copy_(src.epi_ptr)
    dst.cur_rid.copy_(src.cur_rid)
    static_prev_act_h.copy_(src.prev_act_h)
    static_prev_state_h.copy_(src.prev_state_h)


@dataclass
class _SharedBucketBuffers:
    bpb: BucketedPackedBatch
    dummy_offsets: torch.Tensor
    static_fb: torch.Tensor
    static_rst: torch.Tensor


@dataclass
class _BoundStateSlot:
    ptr_key: tuple[int, ...]
    ref_m: weakref.ref[torch.Tensor]
    static_prev_act_h: torch.Tensor
    static_prev_state_h: torch.Tensor


@dataclass
class _CapturedGraphEntry:
    graph: torch.cuda.CUDAGraph
    out_act: torch.Tensor
    out_logp: torch.Tensor


def _graph_supported(
    device: torch.device,
    amp_dtype: torch.dtype,
    attn_mode: str,
    enable_graph: bool,
) -> bool:
    if not enable_graph:
        return False
    if device.type != "cuda":
        return False
    if amp_dtype != torch.bfloat16:
        return False
    if attn_mode == "pad":
        return False
    if _varlen_attn is None:
        return False
    return e2e_net.flash_attn_ok(device)


class CudaGraphRolloutRunner:
    """Bucketed `torch.cuda.CUDAGraph` rollout runner with transparent fallback to `CompiledPackedRolloutStep`.

    Captures real CUDA Graphs per `(N_b, C_b, P_b, A_b, max_len_b)` bucket on Ampere+ GPUs when
    `amp_dtype == torch.bfloat16` and `flash_attn_ok(dev)` is True. Automatically binds persistent
    `RunMemoryState` buffers (e.g. `mem_g[0]` and `mem_g[1]` in double-buffered ping-pong rollout)
    in-place with ZERO 52 MB state copies, and shares one CUDA Graph memory pool across all buckets.

    Weights updated in-place by AdamW and `s3_scale` updated in-place by `model.set_s3_scale()`
    are automatically reflected on every graph replay without recapturing.
    """

    def __init__(
        self,
        model: SpireE2EModel,
        batch_size: int,
        *,
        use_triton_step: bool = True,
        attn_mode: str = "auto",
        amp_dtype: torch.dtype = torch.bfloat16,
        enable_graph: bool = True,
        fallback_compile: bool = True,
        max_cached_graphs: int = 64,
        max_bound_states: int = 4,
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.use_triton_step = bool(use_triton_step)
        self.attn_mode = str(attn_mode)
        self.amp_dtype = amp_dtype
        self.enable_graph = bool(enable_graph)
        self.fallback_compile = bool(fallback_compile)
        self.max_cached_graphs = int(max_cached_graphs)
        self.max_bound_states = int(max_bound_states)

        self._fallback = CompiledPackedRolloutStep(
            model,
            compute_value=False,
            use_triton_step=use_triton_step,
            attn_mode=attn_mode,
            use_compile=fallback_compile,
            amp_dtype=amp_dtype,
        )

        self._device: torch.device | None = None
        self._graph_failed: bool = False
        self._graph_pool = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._bucket_bufs: dict[tuple[int, int, int, int, int], _SharedBucketBuffers] = {}
        self._bound_states: dict[tuple[int, ...], _BoundStateSlot] = {}
        self._graphs: dict[
            tuple[tuple[int, ...] | None, tuple[int, int, int, int, int]],
            _CapturedGraphEntry,
        ] = {}

        # Diagnostics counters
        self.graph_hits: int = 0
        self.graph_captures: int = 0
        self.fallback_calls: int = 0

    def clear_graphs(self) -> None:
        """Drop all captured CUDA Graphs and static bucket buffers (safe to call anytime)."""
        self._graphs.clear()
        self._bucket_bufs.clear()
        self._bound_states.clear()
        self._graph_pool = None
        self._capture_stream = None
        self._device = None
        self._graph_failed = False

    def _evict_dead_states(self) -> None:
        dead_keys = [k for k, slot in self._bound_states.items() if slot.ref_m() is None]
        for k in dead_keys:
            self._bound_states.pop(k, None)
            stale = [gk for gk in self._graphs if gk[0] == k]
            for gk in stale:
                self._graphs.pop(gk, None)

    def _get_or_bind_state_slot(
        self, state: RunMemoryState, device: torch.device
    ) -> _BoundStateSlot | None:
        self._evict_dead_states()
        pk = _state_ptr_key(state)
        slot = self._bound_states.get(pk)
        if slot is not None:
            if slot.ref_m() is state.M_lin:
                return slot
            # Same address reused by a brand-new tensor: drop stale slot & graphs!
            self._bound_states.pop(pk, None)
            stale = [gk for gk in self._graphs if gk[0] == pk]
            for gk in stale:
                self._graphs.pop(gk, None)

        if len(self._bound_states) >= self.max_bound_states:
            return None

        slot = _BoundStateSlot(
            ptr_key=pk,
            ref_m=weakref.ref(state.M_lin),
            static_prev_act_h=state.prev_act_h.detach().float().clone().to(device),
            static_prev_state_h=state.prev_state_h.detach().float().clone().to(device),
        )
        self._bound_states[pk] = slot
        return slot

    def _get_or_alloc_bucket(
        self, bucket_key: tuple[int, int, int, int, int], device: torch.device
    ) -> _SharedBucketBuffers:
        shared = self._bucket_bufs.get(bucket_key)
        if shared is not None:
            return shared
        N_b, C_b, P_b, A_b, max_len_b = bucket_key
        bpb, dummy_offsets = _alloc_bucket_buffers(
            self.batch_size, N_b, C_b, P_b, A_b, max_len_b, device
        )
        shared = _SharedBucketBuffers(
            bpb=bpb,
            dummy_offsets=dummy_offsets,
            static_fb=torch.zeros((self.batch_size, FEEDBACK_DIM), dtype=torch.float32, device=device),
            static_rst=torch.zeros((self.batch_size,), dtype=torch.bool, device=device),
        )
        self._bucket_bufs[bucket_key] = shared
        return shared

    @torch.no_grad()
    def step_and_sample(
        self,
        pb: SparsePackedBatch,
        fb_t: torch.Tensor,
        rst_t: torch.Tensor,
        state: RunMemoryState | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, RunMemoryState | None]:
        """Execute one policy-only rollout step via CUDA Graph replay (or transparent fallback).

        Returns `(act_t [B] int64, logp_t [B] fp32, None, new_state)`.
        """
        dev = pb.cat.device
        if self._device is not None and self._device != dev:
            self.clear_graphs()

        can_graph = (
            not self._graph_failed
            and pb.n_real == self.batch_size
            and _graph_supported(dev, self.amp_dtype, self.attn_mode, self.enable_graph)
        )
        bucket_key = select_rollout_bucket(pb) if can_graph else None

        if not can_graph or bucket_key is None:
            self.fallback_calls += 1
            return self._fallback.step_and_sample(pb, fb_t, rst_t, state)

        has_mem = self.model.run_mem is not None
        if has_mem:
            if state is None:
                assert self.model.run_mem is not None
                state = self.model.run_mem.init_state(self.batch_size, dev)
            slot = self._get_or_bind_state_slot(state, dev)
            if slot is None:
                self.fallback_calls += 1
                return self._fallback.step_and_sample(pb, fb_t, rst_t, state)
            state_key: tuple[int, ...] | None = slot.ptr_key
        else:
            slot = None
            state_key = None

        cache_key = (state_key, bucket_key)
        entry = self._graphs.get(cache_key)
        if entry is None and len(self._graphs) >= self.max_cached_graphs:
            self.fallback_calls += 1
            return self._fallback.step_and_sample(pb, fb_t, rst_t, state)

        shared = self._get_or_alloc_bucket(bucket_key, dev)
        copy_sparse_packed_into_bucket_buffers(pb, shared.bpb, shared.dummy_offsets)
        if fb_t is not None:
            shared.static_fb.copy_(fb_t.float())
        else:
            shared.static_fb.zero_()
        if rst_t is not None:
            shared.static_rst.copy_(rst_t.bool())
        else:
            shared.static_rst.zero_()

        synced_prev = False
        if has_mem and state is not None and slot is not None:
            if state.prev_act_h is not slot.static_prev_act_h:
                slot.static_prev_act_h.copy_(state.prev_act_h.float())
                synced_prev = True
            if state.prev_state_h is not slot.static_prev_state_h:
                slot.static_prev_state_h.copy_(state.prev_state_h.float())
                synced_prev = True

        if entry is None:
            entry = self._capture_graph(dev, shared, state, slot)
            if entry is None:
                self.fallback_calls += 1
                return self._fallback.step_and_sample(pb, fb_t, rst_t, state)
            self._graphs[cache_key] = entry
            self.graph_captures += 1

        entry.graph.replay()
        self.graph_hits += 1

        act_out = entry.out_act.clone()
        logp_out = entry.out_logp.clone()

        if has_mem and state is not None and slot is not None:
            if synced_prev:
                # Caller held distinct prev_* tensors: sync updated values back in-place too!
                if state.prev_act_h is not slot.static_prev_act_h:
                    state.prev_act_h.copy_(slot.static_prev_act_h)
                if state.prev_state_h is not slot.static_prev_state_h:
                    state.prev_state_h.copy_(slot.static_prev_state_h)
            ret_state: RunMemoryState | None = RunMemoryState(
                M_lin=state.M_lin,
                epi_k=state.epi_k,
                epi_v=state.epi_v,
                epi_w=state.epi_w,
                epi_haz=state.epi_haz,
                epi_rid=state.epi_rid,
                epi_ptr=state.epi_ptr,
                cur_rid=state.cur_rid,
                prev_act_h=slot.static_prev_act_h,
                prev_state_h=slot.static_prev_state_h,
            )
            return act_out, logp_out, None, ret_state

        return act_out, logp_out, None, None

    def _capture_graph(
        self,
        dev: torch.device,
        shared: _SharedBucketBuffers,
        state: RunMemoryState | None,
        slot: _BoundStateSlot | None,
    ) -> _CapturedGraphEntry | None:
        """Warmup on a dedicated capture stream, restore live state, and capture a CUDA Graph."""
        self._device = dev
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=dev)

        B = self.batch_size
        A_b = shared.bpb.n_opt
        D = self.model.cfg.dim
        out_act = torch.empty((B,), dtype=torch.long, device=dev)
        out_logp = torch.empty((B,), dtype=torch.float32, device=dev)

        bound_mem: RunMemoryState | None = None
        saved_state: RunMemoryState | None = None
        if state is not None and slot is not None:
            bound_mem = RunMemoryState(
                M_lin=state.M_lin,
                epi_k=state.epi_k,
                epi_v=state.epi_v,
                epi_w=state.epi_w,
                epi_haz=state.epi_haz,
                epi_rid=state.epi_rid,
                epi_ptr=state.epi_ptr,
                cur_rid=state.cur_rid,
                prev_act_h=slot.static_prev_act_h,
                prev_state_h=slot.static_prev_state_h,
            )
            # Snapshot live state so warmup NEVER mutates the trajectory before real replay!
            saved_state = bound_mem.clone()

        def _graph_body() -> None:
            with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=True):
                logits, logp, h_state_raw, h_opts_raw, _ = forward_bucketed_step(
                    self.model,
                    shared.bpb,
                    shared.static_fb,
                    shared.static_rst,
                    bound_mem,
                    inplace=True,
                    use_triton_step=self.use_triton_step,
                    attn_mode="varlen",
                )
            probs = torch.softmax(logits, dim=-1)
            act_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
            logp_t = torch.gather(logp, 1, act_t[:, None]).squeeze(-1)
            out_act.copy_(act_t)
            out_logp.copy_(logp_t)
            if bound_mem is not None and h_opts_raw is not None:
                gather_idx = act_t.clamp(min=0, max=A_b - 1)[:, None, None].expand(B, 1, D)
                chosen_h = torch.gather(h_opts_raw, 1, gather_idx).squeeze(1)
                bound_mem.prev_act_h.copy_(chosen_h)
                bound_mem.prev_state_h.copy_(h_state_raw)

        cur_stream = torch.cuda.current_stream(dev)
        cap_stream = self._capture_stream
        try:
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    _graph_body()
                if saved_state is not None and bound_mem is not None and slot is not None:
                    _restore_state_inplace(
                        bound_mem, saved_state, slot.static_prev_act_h, slot.static_prev_state_h
                    )

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g,
                pool=self._graph_pool,
                stream=cap_stream,
                capture_error_mode="thread_local",
            ):
                _graph_body()
            cur_stream.wait_stream(cap_stream)
            return _CapturedGraphEntry(graph=g, out_act=out_act, out_logp=out_logp)
        except Exception as exc:
            if saved_state is not None and state is not None and slot is not None:
                _restore_state_inplace(
                    state, saved_state, slot.static_prev_act_h, slot.static_prev_state_h
                )
            self._graph_failed = True
            warnings.warn(
                f"CudaGraphRolloutRunner capture failed ({exc}); falling back to CompiledPackedRolloutStep.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    @torch.no_grad()
    def forward_only(
        self,
        pb: SparsePackedBatch,
        fb_t: torch.Tensor | None,
        rst_t: torch.Tensor | None,
        state: RunMemoryState | None,
        *,
        bucket: tuple[int, int, int, int, int] | None = None,
        inplace: bool = True,
    ) -> tuple[SpireStepOut, RunMemoryState | None]:
        """Deterministic bucket-padded forward helper (works on BOTH CPU and CUDA for parity tests)."""
        b_spec = bucket if bucket is not None else select_rollout_bucket(pb)
        if b_spec is None:
            return self._fallback.forward_only(pb, fb_t, rst_t, state, inplace=inplace)

        N_b, C_b, P_b, A_b, max_len_b = b_spec
        bpb = pad_sparse_packed_to_bucket(pb, N_b, C_b, P_b, A_b, max_len_b)
        dev = pb.cat.device
        amp_enabled = (dev.type == "cuda") and (self.amp_dtype in (torch.bfloat16, torch.float16))
        with torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=amp_enabled):
            logits, logp, h_state_raw, h_opts_raw, new_state = forward_bucketed_step(
                self.model,
                bpb,
                fb_t,
                rst_t,
                state,
                inplace=inplace,
                use_triton_step=self.use_triton_step,
                attn_mode=self.attn_mode,
            )

        if new_state is not None:
            new_state.prev_state_h.copy_(h_state_raw)

        B = pb.n_real
        D = self.model.cfg.dim
        if h_opts_raw is None:
            h_opts_raw = torch.zeros((B, A_b, D), dtype=torch.float32, device=dev)
        zeros = torch.zeros((B,), dtype=torch.float32, device=dev)
        out = SpireStepOut(
            logits=logits,
            logp=logp,
            v_combat=zeros,
            v_run=zeros,
            value=zeros,
            aux_pred=torch.zeros((0,), dtype=torch.float32, device=dev),
            h_state_raw=h_state_raw,
            h_opts_raw=h_opts_raw,
            aux_epi_pred=None,
        )
        return out, new_state


__all__ = [
    "BucketedPackedBatch",
    "CLS_BUCKETS",
    "CudaGraphRolloutRunner",
    "MAX_LEN_BUCKETS",
    "OPT_BUCKETS",
    "POOL_BUCKETS",
    "TOKEN_BUCKETS",
    "copy_sparse_packed_into_bucket_buffers",
    "forward_bucketed_step",
    "pad_sparse_packed_to_bucket",
    "select_rollout_bucket",
]
