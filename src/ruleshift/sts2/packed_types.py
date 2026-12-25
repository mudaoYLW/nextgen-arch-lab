"""Zero-Padding Sparse Packed Data Contract shared by L3 Rust VecEnv, GPU Packed Model & Fast Trainer.

Eliminates BOTH major CPU/GPU bottlenecks found in profiling:
  1. Never calls `e2e_net.to_batch` (which padded tokens to 64-128 buckets and capped the main thread
     at ~2,400 dec/s).
  2. Never materializes dense `[J, vocab_rows]` pool count matrices on CPU or GPU — carries sparse
     `(pool_tok, pool_vid, pool_w)` indices directly to GPU `index_add_` embedding lookup!
  3. Supports O(1) contiguous env-slice (`slice_compact_packed`) and time-major chunk stitching
     (`concat_compact_packed`) so rollout steps feed directly into Recurrent PPO minibatches with
     ZERO re-tokenization and ZERO dense padding!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ppo.e2e import contracts as C
from ppo.e2e import net as e2e_net

TF_HIDDEN = int(C.TF_HIDDEN)
N_CAT = int(C.N_CAT)
N_CONT = int(C.N_CONT)


@dataclass
class CompactPackedHost:
    """Host-side zero-padding sparse packed batch of `B` decisions.

    Produced directly by `a10_rs_vec.AsyncPackedVecEnv` (L3 native Rust Rayon) OR by
    `row_batch_to_compact_packed` (L2 pure-Python fallback).
    """

    B: int
    max_len: int
    vmax_len: int
    max_opt: int
    # Honest visible tokens (TF_HIDDEN stripped):
    cat: np.ndarray        # [N, N_CAT] int16
    cont: np.ndarray       # [N, N_CONT] float16
    sec: np.ndarray        # [N] int8
    cu: np.ndarray         # [B + 1] int32
    # Sparse honest pools (global packed honest token index):
    pool_tok: np.ndarray   # [P] int32
    pool_vid: np.ndarray   # [P] int32
    pool_w: np.ndarray     # [P] float16
    # Action classes (global packed honest token index):
    cls_tok: np.ndarray    # [C] int32
    cls_kind: np.ndarray   # [C] uint8
    cls_row: np.ndarray    # [C] int32
    cls_col: np.ndarray    # [C] int32
    n_classes: np.ndarray  # [B] int32
    dtype: np.ndarray      # [B] uint8
    is_combat: np.ndarray  # [B] bool
    # Value-only PRIV tokens (NEVER read by policy path!):
    pcat: np.ndarray       # [Np, N_CAT] int16
    pcont: np.ndarray      # [Np, N_CONT] float16
    psec: np.ndarray       # [Np] int8
    ppool_tok: np.ndarray  # [Pp] int32 (global PRIV token index in [0, Np))
    ppool_vid: np.ndarray  # [Pp] int32
    ppool_w: np.ndarray    # [Pp] float16
    vcu: np.ndarray        # [B + 1] int32
    h_dst: np.ndarray      # [N] int32 (destination in [N + Np] value stream)
    p_dst: np.ndarray      # [Np] int32 (destination in [N + Np] value stream)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CompactPackedHost:
        cu = np.asarray(d["cu"], dtype=np.int32)
        vcu = np.asarray(d["vcu"], dtype=np.int32)
        nc = np.asarray(d["n_classes"], dtype=np.int32)
        B = int(len(nc))
        max_len = int(d["max_len"]) if "max_len" in d else (int(np.diff(cu).max()) if B > 0 else 0)
        vmax_len = int(d["vmax_len"]) if "vmax_len" in d else (int(np.diff(vcu).max()) if B > 0 else 0)
        max_opt = int(d["max_opt"]) if "max_opt" in d else (int(nc.max()) if B > 0 else 1)
        return cls(
            B=B,
            max_len=max_len,
            vmax_len=vmax_len,
            max_opt=max_opt,
            cat=np.asarray(d["cat"], dtype=np.int16),
            cont=np.asarray(d["cont"], dtype=np.float16),
            sec=np.asarray(d["sec"], dtype=np.int8),
            cu=cu,
            pool_tok=np.asarray(d["pool_tok"], dtype=np.int32),
            pool_vid=np.asarray(d["pool_vid"], dtype=np.int32),
            pool_w=np.asarray(d["pool_w"], dtype=np.float16),
            cls_tok=np.asarray(d["cls_tok"], dtype=np.int32),
            cls_kind=np.asarray(d["cls_kind"], dtype=np.uint8),
            cls_row=np.asarray(d["cls_row"], dtype=np.int32),
            cls_col=np.asarray(d["cls_col"], dtype=np.int32),
            n_classes=nc,
            dtype=np.asarray(d["dtype"], dtype=np.uint8),
            is_combat=np.asarray(d["is_combat"], dtype=bool),
            pcat=np.asarray(d["pcat"], dtype=np.int16),
            pcont=np.asarray(d["pcont"], dtype=np.float16),
            psec=np.asarray(d["psec"], dtype=np.int8),
            ppool_tok=np.asarray(d["ppool_tok"], dtype=np.int32),
            ppool_vid=np.asarray(d["ppool_vid"], dtype=np.int32),
            ppool_w=np.asarray(d["ppool_w"], dtype=np.float16),
            vcu=vcu,
            h_dst=np.asarray(d["h_dst"], dtype=np.int32),
            p_dst=np.asarray(d["p_dst"], dtype=np.int32),
        )


@dataclass
class SparsePackedBatch:
    """Device-side zero-padding sparse packed batch consumed by `SpireE2EModel` packed paths.

    Coalesces all index vectors into ONE H2D transfer for minimal PCIe / kernel launch overhead.
    """

    n_real: int
    max_len: int
    vmax_len: int
    n_opt: int              # Actual padded option width A (<= MAX_OPTIONS)
    # Honest visible tokens
    cat: torch.Tensor       # [N, N_CAT] int64
    cont: torch.Tensor      # [N, N_CONT] float32 (cast from f16 on GPU!)
    sec: torch.Tensor       # [N] int64
    cu: torch.Tensor        # [B + 1] int32
    # Sparse honest pools
    pool_tok: torch.Tensor  # [P] int64
    pool_vid: torch.Tensor  # [P] int64
    pool_w: torch.Tensor    # [P] float32
    # Action classes
    cls_tok: torch.Tensor   # [C] int64
    cls_kind: torch.Tensor  # [C] int64
    cls_row: torch.Tensor   # [C] int64
    cls_col: torch.Tensor   # [C] int64
    cls_dst: torch.Tensor   # [C] int64 (= cls_row * n_opt + cls_col)
    opt_mask: torch.Tensor  # [B, n_opt] bool
    n_classes: torch.Tensor # [B] int64
    dtype: torch.Tensor     # [B] int64
    is_combat: torch.Tensor # [B] bool
    # Value-only PRIV tokens
    pcat: torch.Tensor      # [Np, N_CAT] int64
    pcont: torch.Tensor     # [Np, N_CONT] float32
    psec: torch.Tensor      # [Np] int64
    ppool_tok: torch.Tensor # [Pp] int64
    ppool_vid: torch.Tensor # [Pp] int64
    ppool_w: torch.Tensor   # [Pp] float32
    vcu: torch.Tensor       # [B + 1] int32
    h_dst: torch.Tensor     # [N] int64
    p_dst: torch.Tensor     # [Np] int64


def row_batch_to_compact_packed(rb: Mapping[str, np.ndarray]) -> CompactPackedHost:
    """Pure-NumPy converter from a `contracts` row-batch dict to `CompactPackedHost` (no dense pools!)."""
    nt = np.asarray(rb["n_tok"], dtype=np.int32)
    B = int(len(nt))
    t_off = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(nt, out=t_off[1:])

    flags = np.asarray(rb["tok_flags"], dtype=np.uint8)
    vis = (flags & TF_HIDDEN) == 0
    cv = np.cumsum(vis, dtype=np.int32)
    cu = np.zeros(B + 1, dtype=np.int32)
    if B > 0:
        cu[1:] = cv[t_off[1:] - 1]
    n_vis = np.diff(cu)
    N = int(cu[-1])

    # Old global tok -> packed visible tok index (valid where vis==True)
    vis_idx = cv - 1

    if bool(vis.all()):
        cat = np.ascontiguousarray(rb["cat"], dtype=np.int16)
        cont = np.ascontiguousarray(rb["cont"], dtype=np.float16)
        sec = np.ascontiguousarray(rb["sec"], dtype=np.int8)
    else:
        cat = np.ascontiguousarray(rb["cat"][vis], dtype=np.int16)
        cont = np.ascontiguousarray(rb["cont"][vis], dtype=np.float16)
        sec = np.ascontiguousarray(rb["sec"][vis], dtype=np.int8)

    # Options / classes
    nc = np.asarray(rb["n_classes"], dtype=np.int32)
    c_off = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(nc, out=c_off[1:])
    cls_row = np.repeat(np.arange(B, dtype=np.int32), nc)
    cls_col = np.arange(len(cls_row), dtype=np.int32) - np.repeat(c_off[:-1], nc)
    g_cls = t_off[cls_row] + np.asarray(rb["cls_tok"], dtype=np.int32)
    cls_tok = vis_idx[g_cls].astype(np.int32, copy=False)
    cls_kind = np.ascontiguousarray(rb["cls_kind"], dtype=np.uint8)

    # Honest sparse pools
    npool = np.asarray(rb["n_pool"], dtype=np.int32)
    if int(npool.sum()) > 0:
        row_of_pe = np.repeat(np.arange(B, dtype=np.int32), npool)
        g_pt = t_off[row_of_pe] + np.asarray(rb["pool_tok"], dtype=np.int32)
        pool_tok = vis_idx[g_pt].astype(np.int32, copy=False)
        pool_vid = np.ascontiguousarray(rb["pool_vid"], dtype=np.int32)
        pool_w = np.ascontiguousarray(rb["pool_w"], dtype=np.float16)
    else:
        pool_tok = np.zeros(0, dtype=np.int32)
        pool_vid = np.zeros(0, dtype=np.int32)
        pool_w = np.zeros(0, dtype=np.float16)

    # PRIV tokens + PRIV sparse pools + Value stream offsets
    npv = np.asarray(rb["n_priv"], dtype=np.int32)
    pv_off = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(npv, out=pv_off[1:])
    Np = int(pv_off[-1])
    vcu = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(n_vis + npv, out=vcu[1:])

    vis_row = np.repeat(np.arange(B, dtype=np.int32), n_vis)
    local_vis = np.arange(N, dtype=np.int32) - np.repeat(cu[:-1], n_vis)
    h_dst = (vcu[vis_row] + local_vis).astype(np.int32, copy=False)

    if Np > 0:
        pcat = np.ascontiguousarray(rb["pcat"], dtype=np.int16)
        pcont = np.ascontiguousarray(rb["pcont"], dtype=np.float16)
        psec = np.ascontiguousarray(rb["psec"], dtype=np.int8)
        row_of_pv = np.repeat(np.arange(B, dtype=np.int32), npv)
        local_pv = np.arange(Np, dtype=np.int32) - np.repeat(pv_off[:-1], npv)
        p_dst = (vcu[row_of_pv] + n_vis[row_of_pv] + local_pv).astype(np.int32, copy=False)
    else:
        pcat = np.zeros((0, N_CAT), dtype=np.int16)
        pcont = np.zeros((0, N_CONT), dtype=np.float16)
        psec = np.zeros(0, dtype=np.int8)
        p_dst = np.zeros(0, dtype=np.int32)

    nppool = np.asarray(rb["n_ppool"], dtype=np.int32)
    if int(nppool.sum()) > 0:
        row_of_ppe = np.repeat(np.arange(B, dtype=np.int32), nppool)
        ppool_tok = (pv_off[row_of_ppe] + np.asarray(rb["ppool_tok"], dtype=np.int32)).astype(np.int32, copy=False)
        ppool_vid = np.ascontiguousarray(rb["ppool_vid"], dtype=np.int32)
        ppool_w = np.ascontiguousarray(rb["ppool_w"], dtype=np.float16)
    else:
        ppool_tok = np.zeros(0, dtype=np.int32)
        ppool_vid = np.zeros(0, dtype=np.int32)
        ppool_w = np.zeros(0, dtype=np.float16)

    return CompactPackedHost(
        B=B,
        max_len=int(n_vis.max()) if B > 0 else 0,
        vmax_len=int((n_vis + npv).max()) if B > 0 else 0,
        max_opt=int(nc.max()) if B > 0 else 1,
        cat=cat,
        cont=cont,
        sec=sec,
        cu=cu,
        pool_tok=pool_tok,
        pool_vid=pool_vid,
        pool_w=pool_w,
        cls_tok=cls_tok,
        cls_kind=cls_kind,
        cls_row=cls_row,
        cls_col=cls_col,
        n_classes=nc,
        dtype=np.ascontiguousarray(rb["dtype"], dtype=np.uint8),
        is_combat=np.ascontiguousarray(rb["is_combat"], dtype=bool),
        pcat=pcat,
        pcont=pcont,
        psec=psec,
        ppool_tok=ppool_tok,
        ppool_vid=ppool_vid,
        ppool_w=ppool_w,
        vcu=vcu,
        h_dst=h_dst,
        p_dst=p_dst,
    )


def slice_compact_packed(h: CompactPackedHost, start: int, end: int) -> CompactPackedHost:
    """Slice contiguous rows `[start:end]` out of `CompactPackedHost` in O(slice size)."""
    if start == 0 and end == h.B:
        return h
    B_sub = end - start
    t0, t1 = int(h.cu[start]), int(h.cu[end])
    v0, v1 = int(h.vcu[start]), int(h.vcu[end])
    cu = h.cu[start : end + 1] - t0
    vcu = h.vcu[start : end + 1] - v0
    n_vis = np.diff(cu)
    n_tot = np.diff(vcu)
    npv = n_tot - n_vis
    p0 = int(v0 - t0)
    p1 = int(v1 - t1)

    # Options slice via cumulative n_classes
    nc_all = h.n_classes
    c0 = int(nc_all[:start].sum())
    nc = nc_all[start:end]
    c1 = c0 + int(nc.sum())

    # Sparse pool slices via binary search (pool_tok / ppool_tok are sorted by row!)
    if len(h.pool_tok):
        pt_lo = int(np.searchsorted(h.pool_tok, t0, side="left"))
        pt_hi = int(np.searchsorted(h.pool_tok, t1, side="left"))
        pool_tok = h.pool_tok[pt_lo:pt_hi] - t0
        pool_vid = h.pool_vid[pt_lo:pt_hi]
        pool_w = h.pool_w[pt_lo:pt_hi]
    else:
        pool_tok = h.pool_tok
        pool_vid = h.pool_vid
        pool_w = h.pool_w

    if len(h.ppool_tok):
        ppt_lo = int(np.searchsorted(h.ppool_tok, p0, side="left"))
        ppt_hi = int(np.searchsorted(h.ppool_tok, p1, side="left"))
        ppool_tok = h.ppool_tok[ppt_lo:ppt_hi] - p0
        ppool_vid = h.ppool_vid[ppt_lo:ppt_hi]
        ppool_w = h.ppool_w[ppt_lo:ppt_hi]
    else:
        ppool_tok = h.ppool_tok
        ppool_vid = h.ppool_vid
        ppool_w = h.ppool_w

    return CompactPackedHost(
        B=B_sub,
        max_len=int(n_vis.max()) if B_sub > 0 else 0,
        vmax_len=int(n_tot.max()) if B_sub > 0 else 0,
        max_opt=int(nc.max()) if B_sub > 0 else 1,
        cat=h.cat[t0:t1],
        cont=h.cont[t0:t1],
        sec=h.sec[t0:t1],
        cu=cu,
        pool_tok=pool_tok,
        pool_vid=pool_vid,
        pool_w=pool_w,
        cls_tok=h.cls_tok[c0:c1] - t0,
        cls_kind=h.cls_kind[c0:c1],
        cls_row=h.cls_row[c0:c1] - start,
        cls_col=h.cls_col[c0:c1],
        n_classes=nc,
        dtype=h.dtype[start:end],
        is_combat=h.is_combat[start:end],
        pcat=h.pcat[p0:p1],
        pcont=h.pcont[p0:p1],
        psec=h.psec[p0:p1],
        ppool_tok=ppool_tok,
        ppool_vid=ppool_vid,
        ppool_w=ppool_w,
        vcu=vcu,
        h_dst=h.h_dst[t0:t1] - v0,
        p_dst=h.p_dst[p0:p1] - v0,
    )


def concat_compact_packed(parts: Sequence[CompactPackedHost]) -> CompactPackedHost:
    """Concatenate multiple `CompactPackedHost` batches (e.g. `L` rollout steps) with shifted offsets."""
    if len(parts) == 1:
        return parts[0]
    B_tot = sum(p.B for p in parts)
    cu_list = [np.zeros(1, dtype=np.int32)]
    vcu_list = [np.zeros(1, dtype=np.int32)]
    cls_tok_list, cls_row_list = [], []
    pool_tok_list, ppool_tok_list = [], []
    h_dst_list, p_dst_list = [], []

    tok_off = 0
    priv_off = 0
    v_off = 0
    row_off = 0
    for p in parts:
        cu_list.append(p.cu[1:] + tok_off)
        vcu_list.append(p.vcu[1:] + v_off)
        cls_tok_list.append(p.cls_tok + tok_off)
        cls_row_list.append(p.cls_row + row_off)
        if len(p.pool_tok):
            pool_tok_list.append(p.pool_tok + tok_off)
        if len(p.ppool_tok):
            ppool_tok_list.append(p.ppool_tok + priv_off)
        h_dst_list.append(p.h_dst + v_off)
        if len(p.p_dst):
            p_dst_list.append(p.p_dst + v_off)
        tok_off += int(p.cu[-1])
        priv_off += int(len(p.psec))
        v_off += int(p.vcu[-1])
        row_off += p.B

    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f16 = np.zeros(0, dtype=np.float16)
    empty_pcat = np.zeros((0, N_CAT), dtype=np.int16)
    empty_pcont = np.zeros((0, N_CONT), dtype=np.float16)
    empty_psec = np.zeros(0, dtype=np.int8)

    def _cat(arrs: list[np.ndarray], fb: np.ndarray) -> np.ndarray:
        nz = [a for a in arrs if len(a) > 0]
        return np.concatenate(nz, axis=0) if nz else fb

    return CompactPackedHost(
        B=B_tot,
        max_len=max(p.max_len for p in parts),
        vmax_len=max(p.vmax_len for p in parts),
        max_opt=max(p.max_opt for p in parts),
        cat=np.concatenate([p.cat for p in parts], axis=0),
        cont=np.concatenate([p.cont for p in parts], axis=0),
        sec=np.concatenate([p.sec for p in parts], axis=0),
        cu=np.concatenate(cu_list, axis=0),
        pool_tok=_cat(pool_tok_list, empty_i32),
        pool_vid=_cat([p.pool_vid for p in parts], empty_i32),
        pool_w=_cat([p.pool_w for p in parts], empty_f16),
        cls_tok=np.concatenate(cls_tok_list, axis=0),
        cls_kind=np.concatenate([p.cls_kind for p in parts], axis=0),
        cls_row=np.concatenate(cls_row_list, axis=0),
        cls_col=np.concatenate([p.cls_col for p in parts], axis=0),
        n_classes=np.concatenate([p.n_classes for p in parts], axis=0),
        dtype=np.concatenate([p.dtype for p in parts], axis=0),
        is_combat=np.concatenate([p.is_combat for p in parts], axis=0),
        pcat=_cat([p.pcat for p in parts], empty_pcat),
        pcont=_cat([p.pcont for p in parts], empty_pcont),
        psec=_cat([p.psec for p in parts], empty_psec),
        ppool_tok=_cat(ppool_tok_list, empty_i32),
        ppool_vid=_cat([p.ppool_vid for p in parts], empty_i32),
        ppool_w=_cat([p.ppool_w for p in parts], empty_f16),
        vcu=np.concatenate(vcu_list, axis=0),
        h_dst=np.concatenate(h_dst_list, axis=0),
        p_dst=_cat(p_dst_list, empty_i32),
    )


def compact_packed_to_gpu(
    h: CompactPackedHost,
    device: torch.device | str,
    *,
    opt_buckets: Sequence[int] | None = e2e_net.OPT_BUCKETS,
    pin: bool = True,
) -> SparsePackedBatch:
    """Upload `CompactPackedHost` to `device` with coalesced int32/f16 transfers."""
    dev = torch.device(device)
    pinned = pin and dev.type == "cuda"
    a = e2e_net.bucket(h.max_opt, opt_buckets) if opt_buckets is not None else max(1, h.max_opt)

    def up(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        return (t.pin_memory() if pinned else t).to(dev, non_blocking=True)

    # Coalesce ALL 1D int32 index arrays into ONE single H2D transfer!
    idx_parts = [
        h.cu,
        h.vcu,
        h.pool_tok,
        h.pool_vid,
        h.cls_tok,
        h.cls_kind.astype(np.int32, copy=False),
        h.cls_row,
        h.cls_col,
        h.n_classes,
        h.dtype.astype(np.int32, copy=False),
        h.is_combat.astype(np.int32, copy=False),
        h.ppool_tok,
        h.ppool_vid,
        h.h_dst,
        h.p_dst,
    ]
    sizes = [len(p) for p in idx_parts]
    idx_blk = up(np.concatenate(idx_parts, axis=0))
    (
        cu, vcu, pool_tok, pool_vid, cls_tok, cls_kind, cls_row, cls_col,
        n_classes, dtype, is_combat_i, ppool_tok, ppool_vid, h_dst, p_dst,
    ) = torch.split(idx_blk, sizes)

    # Coalesce pool_w and ppool_w (float16 -> float32 on GPU)
    n_pw = len(h.pool_w)
    if n_pw + len(h.ppool_w) > 0:
        pw_all = up(np.concatenate([h.pool_w, h.ppool_w], axis=0)).float()
        pool_w, ppool_w = pw_all[:n_pw], pw_all[n_pw:]
    else:
        pool_w = torch.zeros(0, dtype=torch.float32, device=dev)
        ppool_w = torch.zeros(0, dtype=torch.float32, device=dev)

    cls_row_l = cls_row.long()
    cls_col_l = cls_col.long()
    cls_dst = cls_row_l * a + cls_col_l
    opt_mask = torch.zeros((h.B * a,), dtype=torch.bool, device=dev)
    opt_mask[cls_dst] = True
    opt_mask = opt_mask.view(h.B, a)

    has_priv = len(h.psec) > 0
    return SparsePackedBatch(
        n_real=h.B,
        max_len=h.max_len,
        vmax_len=h.vmax_len,
        n_opt=a,
        cat=up(h.cat).long(),
        cont=up(h.cont).float(),
        sec=up(h.sec).long(),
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
        pcat=up(h.pcat).long() if has_priv else torch.zeros((0, N_CAT), dtype=torch.long, device=dev),
        pcont=up(h.pcont).float() if has_priv else torch.zeros((0, N_CONT), dtype=torch.float32, device=dev),
        psec=up(h.psec).long() if has_priv else torch.zeros(0, dtype=torch.long, device=dev),
        ppool_tok=ppool_tok.long(),
        ppool_vid=ppool_vid.long(),
        ppool_w=ppool_w,
        vcu=vcu,
        h_dst=h_dst.long(),
        p_dst=p_dst.long(),
    )
