"""Reusable Double-Buffered Pinned Host Staging Pool for `A10-SpireNet`.

Eliminates the ~175 ms/iter `cudaHostAlloc` / `cudaHostFree` overhead caused by calling
`.pin_memory()` on freshly allocated NumPy arrays hundreds of times per iteration:

  1. `PinnedStagingPool` maintains per-slot monotonically growing pinned host buffers
     (`cap = max(req, int(cap * 1.5))`) with per-slot CUDA completion events so async H2D on
     `copy_stream` for slot 0 NEVER races with CPU refill of slot 1 (or PPO slots 2 & 3).
  2. `upload_compact_packed_policy_only` copies ONLY honest policy arrays into the reusable
     pinned buffers and skips ALL PRIV arrays (`pcat`, `pcont`, `psec`, `ppool_*`, `vcu`,
     `h_dst`, `p_dst`), cutting rollout H2D bytes by ~40% while placing 0-length GPU tensors
     in the PRIV fields.
  3. `upload_compact_packed_full` uploads ALL arrays (including PRIV) through the reusable
     pinned pool for deferred batched value and PPO minibatches, producing bit-for-bit
     identical `SparsePackedBatch` tensors to `packed_types.compact_packed_to_gpu`.
  4. `upload_step_scalars` and `upload_numpy` eliminate per-step `.pin_memory()` calls for
     feedback/reset vectors and small PPO rollout tensors.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ppo.e2e import net as e2e_net

from .packed_types import N_CAT, N_CONT, CompactPackedHost, SparsePackedBatch


_NP_TO_TORCH_DTYPE: dict[np.dtype, torch.dtype] = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.bool_): torch.bool,
}


def _grow_cap(cur_cap: int, req: int) -> int:
    if cur_cap <= 0:
        return max(1, req)
    return max(req, int(cur_cap * 1.5))


class _PinnedSlot:
    """One reusable staging slot with monotonically growing pinned CPU tensors and CUDA events."""

    __slots__ = (
        "pin",
        "bufs",
        "misc_bufs",
        "packed_event",
        "scalar_event",
        "misc_events",
        "alloc_count",
    )

    def __init__(self, pin: bool) -> None:
        self.pin = pin
        self.bufs: dict[str, torch.Tensor] = {}
        self.misc_bufs: dict[tuple[str, torch.dtype], torch.Tensor] = {}
        self.packed_event: torch.cuda.Event | None = None
        self.scalar_event: torch.cuda.Event | None = None
        self.misc_events: dict[str, torch.cuda.Event] = {}
        self.alloc_count: int = 0

    def ensure_1d(self, key: str, req: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self.bufs.get(key)
        if buf is None or buf.dtype != dtype or buf.shape[0] < req:
            cur_cap = int(buf.shape[0]) if (buf is not None and buf.dtype == dtype) else 0
            cap = _grow_cap(cur_cap, req)
            buf = torch.empty((cap,), dtype=dtype, pin_memory=self.pin)
            self.bufs[key] = buf
            self.alloc_count += 1
        return buf[:req]

    def ensure_2d(self, key: str, req: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self.bufs.get(key)
        if (
            buf is None
            or buf.dtype != dtype
            or buf.ndim != 2
            or buf.shape[1] != cols
            or buf.shape[0] < req
        ):
            same_layout = (
                buf is not None and buf.dtype == dtype and buf.ndim == 2 and buf.shape[1] == cols
            )
            cur_cap = int(buf.shape[0]) if same_layout else 0
            cap = _grow_cap(cur_cap, req)
            buf = torch.empty((cap, cols), dtype=dtype, pin_memory=self.pin)
            self.bufs[key] = buf
            self.alloc_count += 1
        return buf[:req]

    def ensure_misc(self, key: str, req: int, dtype: torch.dtype) -> torch.Tensor:
        mk = (key, dtype)
        buf = self.misc_bufs.get(mk)
        if buf is None or buf.shape[0] < req:
            cur_cap = int(buf.shape[0]) if buf is not None else 0
            cap = _grow_cap(cur_cap, req)
            buf = torch.empty((cap,), dtype=dtype, pin_memory=self.pin)
            self.misc_bufs[mk] = buf
            self.alloc_count += 1
        return buf[:req]

    def sync_packed(self) -> None:
        if self.packed_event is not None:
            self.packed_event.synchronize()

    def record_packed(self, dev: torch.device) -> None:
        if dev.type == "cuda":
            if self.packed_event is None:
                self.packed_event = torch.cuda.Event()
            self.packed_event.record(torch.cuda.current_stream(dev))

    def sync_scalar(self) -> None:
        if self.scalar_event is not None:
            self.scalar_event.synchronize()

    def record_scalar(self, dev: torch.device) -> None:
        if dev.type == "cuda":
            if self.scalar_event is None:
                self.scalar_event = torch.cuda.Event()
            self.scalar_event.record(torch.cuda.current_stream(dev))

    def sync_misc(self, key: str) -> None:
        ev = self.misc_events.get(key)
        if ev is not None:
            ev.synchronize()

    def record_misc(self, key: str, dev: torch.device) -> None:
        if dev.type == "cuda":
            ev = self.misc_events.get(key)
            if ev is None:
                ev = torch.cuda.Event()
                self.misc_events[key] = ev
            ev.record(torch.cuda.current_stream(dev))


class PinnedStagingPool:
    """Multi-slot reusable pinned host buffer pool with monotonic growth and CUDA stream safety.

    Recommended slot allocation in `fast_trainer`:
      - `slot=0`: rollout half 0 (`policy_only` steps + `t=L` full bootstrap)
      - `slot=1`: rollout half 1 (`policy_only` steps + `t=L` full bootstrap)
      - `slot=2`, `slot=3`: double-buffered PPO / deferred-value full minibatch staging
    """

    def __init__(
        self,
        device: torch.device | str = "cuda",
        *,
        n_slots: int = 4,
        pin: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.pin = bool(pin and self.device.type == "cuda")
        self._slots: list[_PinnedSlot] = [_PinnedSlot(self.pin) for _ in range(max(1, n_slots))]

    def get_slot(self, slot: int) -> _PinnedSlot:
        if slot < 0:
            raise ValueError(f"slot must be >= 0, got {slot}")
        while len(self._slots) <= slot:
            self._slots.append(_PinnedSlot(self.pin))
        return self._slots[slot]

    @property
    def n_slots(self) -> int:
        return len(self._slots)

    @property
    def alloc_count(self) -> int:
        """Total number of underlying buffer allocations across all slots (steady-state = constant)."""
        return sum(s.alloc_count for s in self._slots)

    def synchronize_all(self) -> None:
        """Wait for all in-flight CUDA H2D transfers reading from any slot."""
        for s in self._slots:
            s.sync_packed()
            s.sync_scalar()
            for ev in s.misc_events.values():
                ev.synchronize()


def _copy_same_dtype_to_dev(src: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Copy CPU tensor to `dev`; always clones on CPU so returned tensors never alias the pool."""
    if dev.type == "cuda":
        return src.to(dev, non_blocking=True)
    return src.clone()


def _pack_i32_parts(
    slot_obj: _PinnedSlot,
    parts: Sequence[np.ndarray],
    dev: torch.device,
) -> tuple[torch.Tensor, list[int]]:
    """Copy heterogeneous 1D integer/bool numpy arrays directly into one pinned int32 buffer."""
    sizes = [int(len(p)) for p in parts]
    total = sum(sizes)
    if total == 0:
        return torch.empty((0,), dtype=torch.int32, device=dev), sizes

    buf = slot_obj.ensure_1d("idx", total, torch.int32)
    dst_np = buf.numpy()
    off = 0
    for arr, n in zip(parts, sizes):
        if n > 0:
            # Direct copy/cast (uint8/bool/int32 -> int32) into pinned memory without temp allocs
            dst_np[off : off + n] = arr
            off += n
    return _copy_same_dtype_to_dev(buf, dev), sizes


def upload_compact_packed_policy_only(
    h: CompactPackedHost,
    device: torch.device | str,
    pool: PinnedStagingPool,
    *,
    slot: int = 0,
    opt_buckets: Sequence[int] | None = e2e_net.OPT_BUCKETS,
) -> SparsePackedBatch:
    """Upload ONLY honest policy arrays from `CompactPackedHost` via `pool` (zero PRIV H2D!).

    Skips `pcat`, `pcont`, `psec`, `ppool_*`, `vcu`, `h_dst`, and `p_dst`, placing 0-length GPU
    tensors of matching dtype/shape in those fields. All honest policy fields are bit-for-bit
    identical to `compact_packed_to_gpu`.
    """
    dev = torch.device(device)
    s = pool.get_slot(slot)
    s.sync_packed()

    a = e2e_net.bucket(h.max_opt, opt_buckets) if opt_buckets is not None else max(1, h.max_opt)

    # 1. ONE coalesced int32 H2D transfer for all honest index & metadata vectors
    idx_parts = (
        h.cu,
        h.pool_tok,
        h.pool_vid,
        h.cls_tok,
        h.cls_kind,
        h.cls_row,
        h.cls_col,
        h.n_classes,
        h.dtype,
        h.is_combat,
    )
    idx_blk, sizes = _pack_i32_parts(s, idx_parts, dev)
    (
        cu,
        pool_tok,
        pool_vid,
        cls_tok,
        cls_kind,
        cls_row,
        cls_col,
        n_classes,
        dtype,
        is_combat_i,
    ) = torch.split(idx_blk, sizes)

    # 2. Honest sparse pool weights (float16 -> float32 on GPU)
    n_pw = int(len(h.pool_w))
    if n_pw > 0:
        pw_buf = s.ensure_1d("pw", n_pw, torch.float16)
        np.copyto(pw_buf.numpy(), h.pool_w)
        pool_w = pw_buf.to(dev, non_blocking=True).float() if dev.type == "cuda" else pw_buf.float()
    else:
        pool_w = torch.zeros((0,), dtype=torch.float32, device=dev)

    # 3. Honest token features (int16/f16/int8 -> long/float/long on GPU)
    n_tok = int(len(h.sec))
    if n_tok > 0:
        cat_buf = s.ensure_2d("cat", n_tok, N_CAT, torch.int16)
        cont_buf = s.ensure_2d("cont", n_tok, N_CONT, torch.float16)
        sec_buf = s.ensure_1d("sec", n_tok, torch.int8)
        np.copyto(cat_buf.numpy(), h.cat)
        np.copyto(cont_buf.numpy(), h.cont)
        np.copyto(sec_buf.numpy(), h.sec)
        if dev.type == "cuda":
            cat = cat_buf.to(dev, non_blocking=True).long()
            cont = cont_buf.to(dev, non_blocking=True).float()
            sec = sec_buf.to(dev, non_blocking=True).long()
        else:
            cat = cat_buf.long()
            cont = cont_buf.float()
            sec = sec_buf.long()
    else:
        cat = torch.zeros((0, N_CAT), dtype=torch.long, device=dev)
        cont = torch.zeros((0, N_CONT), dtype=torch.float32, device=dev)
        sec = torch.zeros((0,), dtype=torch.long, device=dev)

    s.record_packed(dev)

    cls_row_l = cls_row.long()
    cls_col_l = cls_col.long()
    cls_dst = cls_row_l * a + cls_col_l
    opt_mask = torch.zeros((h.B * a,), dtype=torch.bool, device=dev)
    if cls_dst.numel() > 0:
        opt_mask[cls_dst] = True
    opt_mask = opt_mask.view(h.B, a)

    return SparsePackedBatch(
        n_real=h.B,
        max_len=h.max_len,
        vmax_len=0,
        n_opt=a,
        cat=cat,
        cont=cont,
        sec=sec,
        cu=cu,
        pool_tok=pool_tok.long(),
        pool_vid=pool_vid.long(),
        pool_w=pool_w,
        cls_tok=cls_tok.long(),
        cls_kind=cls_kind.long(),
        cls_row=cls_row_l,
        cls_col=cls_col_l,
        cls_dst=cls_dst,
        opt_mask=opt_mask,
        n_classes=n_classes.long(),
        dtype=dtype.long(),
        is_combat=is_combat_i.bool(),
        # Empty 0-length GPU tensors for ALL PRIV arrays (zero PRIV H2D!)
        pcat=torch.empty((0, N_CAT), dtype=torch.long, device=dev),
        pcont=torch.empty((0, N_CONT), dtype=torch.float32, device=dev),
        psec=torch.empty((0,), dtype=torch.long, device=dev),
        ppool_tok=torch.empty((0,), dtype=torch.long, device=dev),
        ppool_vid=torch.empty((0,), dtype=torch.long, device=dev),
        ppool_w=torch.empty((0,), dtype=torch.float32, device=dev),
        vcu=torch.empty((0,), dtype=torch.int32, device=dev),
        h_dst=torch.empty((0,), dtype=torch.long, device=dev),
        p_dst=torch.empty((0,), dtype=torch.long, device=dev),
    )


def upload_compact_packed_full(
    h: CompactPackedHost,
    device: torch.device | str,
    pool: PinnedStagingPool,
    *,
    slot: int = 2,
    opt_buckets: Sequence[int] | None = e2e_net.OPT_BUCKETS,
) -> SparsePackedBatch:
    """Upload ALL arrays (honest + PRIV) from `CompactPackedHost` via `pool`.

    Coalesces honest + PRIV transfers through reusable pinned buffers and produces
    bit-for-bit identical `SparsePackedBatch` fields to `compact_packed_to_gpu`.
    """
    dev = torch.device(device)
    s = pool.get_slot(slot)
    s.sync_packed()

    a = e2e_net.bucket(h.max_opt, opt_buckets) if opt_buckets is not None else max(1, h.max_opt)

    # 1. ONE coalesced int32 H2D transfer for ALL 15 index & metadata vectors
    idx_parts = (
        h.cu,
        h.vcu,
        h.pool_tok,
        h.pool_vid,
        h.cls_tok,
        h.cls_kind,
        h.cls_row,
        h.cls_col,
        h.n_classes,
        h.dtype,
        h.is_combat,
        h.ppool_tok,
        h.ppool_vid,
        h.h_dst,
        h.p_dst,
    )
    idx_blk, sizes = _pack_i32_parts(s, idx_parts, dev)
    (
        cu,
        vcu,
        pool_tok,
        pool_vid,
        cls_tok,
        cls_kind,
        cls_row,
        cls_col,
        n_classes,
        dtype,
        is_combat_i,
        ppool_tok,
        ppool_vid,
        h_dst,
        p_dst,
    ) = torch.split(idx_blk, sizes)

    # 2. Coalesced pool_w + ppool_w (float16 -> float32 on GPU)
    n_pw = int(len(h.pool_w))
    n_ppw = int(len(h.ppool_w))
    n_pw_tot = n_pw + n_ppw
    if n_pw_tot > 0:
        pw_buf = s.ensure_1d("pw", n_pw_tot, torch.float16)
        pw_np = pw_buf.numpy()
        if n_pw > 0:
            np.copyto(pw_np[:n_pw], h.pool_w)
        if n_ppw > 0:
            np.copyto(pw_np[n_pw:], h.ppool_w)
        pw_all = pw_buf.to(dev, non_blocking=True).float() if dev.type == "cuda" else pw_buf.float()
        pool_w, ppool_w = pw_all[:n_pw], pw_all[n_pw:]
    else:
        pool_w = torch.zeros((0,), dtype=torch.float32, device=dev)
        ppool_w = torch.zeros((0,), dtype=torch.float32, device=dev)

    # 3. Coalesced honest + PRIV token features (3 transfers instead of 6!)
    n_tok = int(len(h.sec))
    n_priv = int(len(h.psec))
    n_tot = n_tok + n_priv
    if n_tot > 0:
        cat_buf = s.ensure_2d("cat", n_tot, N_CAT, torch.int16)
        cont_buf = s.ensure_2d("cont", n_tot, N_CONT, torch.float16)
        sec_buf = s.ensure_1d("sec", n_tot, torch.int8)
        cat_np = cat_buf.numpy()
        cont_np = cont_buf.numpy()
        sec_np = sec_buf.numpy()
        if n_tok > 0:
            np.copyto(cat_np[:n_tok], h.cat)
            np.copyto(cont_np[:n_tok], h.cont)
            np.copyto(sec_np[:n_tok], h.sec)
        if n_priv > 0:
            np.copyto(cat_np[n_tok:], h.pcat)
            np.copyto(cont_np[n_tok:], h.pcont)
            np.copyto(sec_np[n_tok:], h.psec)
        if dev.type == "cuda":
            cat_all = cat_buf.to(dev, non_blocking=True).long()
            cont_all = cont_buf.to(dev, non_blocking=True).float()
            sec_all = sec_buf.to(dev, non_blocking=True).long()
        else:
            cat_all = cat_buf.long()
            cont_all = cont_buf.float()
            sec_all = sec_buf.long()
        cat, pcat = cat_all[:n_tok], cat_all[n_tok:]
        cont, pcont = cont_all[:n_tok], cont_all[n_tok:]
        sec, psec = sec_all[:n_tok], sec_all[n_tok:]
    else:
        cat = torch.zeros((0, N_CAT), dtype=torch.long, device=dev)
        cont = torch.zeros((0, N_CONT), dtype=torch.float32, device=dev)
        sec = torch.zeros((0,), dtype=torch.long, device=dev)
        pcat = torch.zeros((0, N_CAT), dtype=torch.long, device=dev)
        pcont = torch.zeros((0, N_CONT), dtype=torch.float32, device=dev)
        psec = torch.zeros((0,), dtype=torch.long, device=dev)

    s.record_packed(dev)

    cls_row_l = cls_row.long()
    cls_col_l = cls_col.long()
    cls_dst = cls_row_l * a + cls_col_l
    opt_mask = torch.zeros((h.B * a,), dtype=torch.bool, device=dev)
    if cls_dst.numel() > 0:
        opt_mask[cls_dst] = True
    opt_mask = opt_mask.view(h.B, a)

    return SparsePackedBatch(
        n_real=h.B,
        max_len=h.max_len,
        vmax_len=h.vmax_len,
        n_opt=a,
        cat=cat,
        cont=cont,
        sec=sec,
        cu=cu,
        pool_tok=pool_tok.long(),
        pool_vid=pool_vid.long(),
        pool_w=pool_w,
        cls_tok=cls_tok.long(),
        cls_kind=cls_kind.long(),
        cls_row=cls_row_l,
        cls_col=cls_col_l,
        cls_dst=cls_dst,
        opt_mask=opt_mask,
        n_classes=n_classes.long(),
        dtype=dtype.long(),
        is_combat=is_combat_i.bool(),
        pcat=pcat,
        pcont=pcont,
        psec=psec,
        ppool_tok=ppool_tok.long(),
        ppool_vid=ppool_vid.long(),
        ppool_w=ppool_w,
        vcu=vcu,
        h_dst=h_dst.long(),
        p_dst=p_dst.long(),
    )


def upload_step_scalars(
    fb_np: np.ndarray,
    rst_np: np.ndarray,
    device: torch.device | str,
    pool: PinnedStagingPool,
    *,
    slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upload rollout step feedback (`float32`) and reset (`bool`) vectors via `pool`."""
    dev = torch.device(device)
    s = pool.get_slot(slot)
    s.sync_scalar()

    fb_arr = np.asarray(fb_np, dtype=np.float32)
    rst_arr = np.asarray(rst_np, dtype=np.bool_)

    if fb_arr.size > 0:
        fb_buf = s.ensure_1d("fb", fb_arr.size, torch.float32).view(fb_arr.shape)
        np.copyto(fb_buf.numpy(), fb_arr)
        fb_t = _copy_same_dtype_to_dev(fb_buf, dev)
    else:
        fb_t = torch.empty(fb_arr.shape, dtype=torch.float32, device=dev)

    if rst_arr.size > 0:
        rst_buf = s.ensure_1d("rst", rst_arr.size, torch.bool).view(rst_arr.shape)
        np.copyto(rst_buf.numpy(), rst_arr)
        rst_t = _copy_same_dtype_to_dev(rst_buf, dev)
    else:
        rst_t = torch.empty(rst_arr.shape, dtype=torch.bool, device=dev)

    s.record_scalar(dev)
    return fb_t, rst_t


def upload_numpy(
    arr: np.ndarray,
    device: torch.device | str,
    pool: PinnedStagingPool,
    *,
    slot: int = 0,
    key: str = "misc",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Upload an arbitrary NumPy array via a named reusable pinned buffer in `pool`."""
    dev = torch.device(device)
    np_arr = np.asarray(arr)
    src_dtype = _NP_TO_TORCH_DTYPE.get(np_arr.dtype)
    if src_dtype is None:
        t_cpu = torch.from_numpy(np.ascontiguousarray(np_arr))
        out = t_cpu.to(dev, non_blocking=(dev.type == "cuda"))
        return out.to(dtype) if (dtype is not None and out.dtype != dtype) else out

    if np_arr.size == 0:
        out_dt = dtype if dtype is not None else src_dtype
        return torch.empty(np_arr.shape, dtype=out_dt, device=dev)

    s = pool.get_slot(slot)
    s.sync_misc(key)
    buf = s.ensure_misc(key, np_arr.size, src_dtype).view(np_arr.shape)
    np.copyto(buf.numpy(), np_arr)

    if dev.type == "cuda":
        out = buf.to(dev, non_blocking=True)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
    else:
        if dtype is not None and src_dtype != dtype:
            out = buf.to(dtype)
        else:
            out = buf.clone()

    s.record_misc(key, dev)
    return out


__all__ = [
    "PinnedStagingPool",
    "upload_compact_packed_full",
    "upload_compact_packed_policy_only",
    "upload_numpy",
    "upload_step_scalars",
]
