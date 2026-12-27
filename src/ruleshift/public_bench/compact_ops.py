"""True O(T * M * D) FLOPs & O(T * D + (T/C) * M) Memory Compact Episodic Memory Kernels.

Eliminates BOTH the O(T^2) FLOPs wall and the O(T^2 / C) metadata memory wall of `TriMemoryV2Layer`
during parallel training by maintaining a pointer-indirected chunk-recurrent compact active bank of
size `M` per head:
  - Keys `K` and values `V` are stored ONCE in `[B, H, T, D]` (never copied across chunks).
  - Across `N_c = T // C` chunks, only integer pointers `bank_idx [B, H, N_c, M]` and scalar alive
    weights `bank_w [B, H, N_c, M]` are tracked.
  - At chunk `c`, overwrite decay is evaluated ONLY against the `M` active slots (`O(C * M * D)`),
    merged with the `C` incoming tokens via exact Top-M (with optional training-time Noisy Top-M
    exploration jitter and per-head tight capacity `m_eff_bh <= M`).
  - Episodic RBF read forward & backward run in ONE parallel Triton pass across all `(B*H, N_c)`
    chunks via pointer gather (`O(T * M * D)`), followed by an exact reverse weight scan and ONE
    parallel overwrite backward pass (`O(T * M * D)`).
  - At eval time (`noise_scores=None`, `m_eff_bh=None`), training `forward()` and O(1) streaming
    `forward_streaming_chunk()` execute the exact same compact-bank recurrence (zero train/infer gap).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _ow_scale_from_tau(tau_ow: torch.Tensor) -> torch.Tensor:
    return 3.0 / (1.0 - tau_ow).clamp_min(0.05)


# ---------------------------------------------------------------------------
# Pure PyTorch Exact Reference (CPU fallback + Autograd Numerical Oracle)
# ---------------------------------------------------------------------------

def ref_compact_episodic_memory(
    q: torch.Tensor,          # [B, H, T, D]
    k: torch.Tensor,          # [B, H, T, D]
    v: torch.Tensor,          # [B, H, T, D]
    w: torch.Tensor,          # [B, H, T] >= 0
    epi_beta: torch.Tensor,   # [1, H, 1, 1]
    eta_ow: torch.Tensor,     # [1, H, 1, 1]
    tau_ow: torch.Tensor,     # [1, H, 1, 1]
    chunk_size: int,
    bank_size: int,
    *,
    m_eff_bh: torch.Tensor | None = None,        # Optional [B, H] int64 capacities in [1, M]
    noise_scores: torch.Tensor | None = None,    # Optional [B, H, N_c - 1, M + C] ranking jitter
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable PyTorch reference for pointer-indirected O(T * M * D) compact episodic memory."""
    B, H, T, D = q.shape
    C = int(chunk_size)
    M = int(bank_size)
    N_c = T // C
    dev = q.device

    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    w_f = w.float()
    beta_f = epi_beta.float()
    eta_f = eta_ow.float()
    tau_f = tau_ow.float()
    ow_scale = _ow_scale_from_tau(tau_f)  # [1, H, 1, 1]

    idx_cur = torch.zeros((B, H, M), dtype=torch.long, device=dev)
    w_cur = torch.zeros((B, H, M), dtype=torch.float32, device=dev)
    rank_m = torch.arange(M, device=dev).view(1, 1, M)

    ys: list[torch.Tensor] = []
    ws_list: list[torch.Tensor] = []

    for ci in range(N_c):
        t0, t1 = ci * C, (ci + 1) * C
        q_c = q_f[:, :, t0:t1, :]  # [B, H, C, D]
        k_c = k_f[:, :, t0:t1, :]
        w_c = w_f[:, :, t0:t1]     # [B, H, C]

        if ci == 0:
            ys.append(torch.zeros((B, H, C, D), dtype=torch.float32, device=dev))
            ws_list.append(torch.zeros((B, H, C, 1), dtype=torch.float32, device=dev))
            w_dec = w_cur
        else:
            idx_exp = idx_cur.unsqueeze(-1).expand(-1, -1, -1, D)
            k_bank = torch.gather(k_f, 2, idx_exp)  # [B, H, M, D]
            v_bank = torch.gather(v_f, 2, idx_exp)

            sim = torch.matmul(q_c, k_bank.transpose(-1, -2))  # [B, H, C, M]
            kern = torch.exp((beta_f * (sim - 1.0)).clamp(min=-30.0, max=0.0))
            att = kern * w_cur[:, :, None, :]
            w_sum_c = att.sum(dim=-1, keepdim=True)
            y_c = torch.matmul(att, v_bank) / (w_sum_c + 1e-6)
            ys.append(y_c)
            ws_list.append(w_sum_c)

            if ci < N_c - 1:
                sim_ow = torch.matmul(k_c, k_bank.transpose(-1, -2))  # [B, H, C, M]
                s_ow = F.relu((sim_ow - tau_f) * ow_scale)
                haz_c = (eta_f * w_c[:, :, :, None] * s_ow).sum(dim=2)  # [B, H, M]
                haz_c = torch.where(w_cur > 0.0, haz_c, torch.zeros_like(haz_c))
                w_dec = w_cur * torch.exp(-haz_c.clamp(max=20.0))

        if ci < N_c - 1:
            in_idx = torch.arange(t0, t1, dtype=torch.long, device=dev).view(1, 1, C).expand(B, H, C)
            cand_w = torch.cat([w_dec, w_c], dim=-1)      # [B, H, M + C]
            cand_idx = torch.cat([idx_cur, in_idx], dim=-1)
            with torch.no_grad():
                if noise_scores is not None:
                    score = torch.where(
                        cand_w > 0.0,
                        cand_w + noise_scores[:, :, ci, :],
                        torch.full_like(cand_w, -1.0),
                    )
                else:
                    score = torch.where(cand_w > 0.0, cand_w, torch.full_like(cand_w, -1.0))
                _, top_src = torch.topk(score, k=M, dim=-1, largest=True, sorted=True)
            next_w = torch.gather(cand_w, -1, top_src)
            next_idx = torch.gather(cand_idx, -1, top_src)
            keep = next_w.detach() > 0.0
            if m_eff_bh is not None:
                keep = keep & (rank_m < m_eff_bh[:, :, None])
            w_cur = torch.where(keep, next_w, torch.zeros_like(next_w))
            idx_cur = torch.where(keep, next_idx, torch.zeros_like(next_idx))

    return torch.cat(ys, dim=2), torch.cat(ws_list, dim=2)


# ---------------------------------------------------------------------------
# Fused O(T * M * D) Triton Kernels (CUDA)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _compact_ow_step_kernel(
        K_ptr, W_ptr, Idx_ptr, Bw_ptr, Eta_ptr, Tau_ptr, Out_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_mb, stride_mm,
        ci,
        H: tl.constexpr,
        M: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        h = bh % H
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        tau_h = tl.load(Tau_ptr + h).to(tl.float32)
        denom = tl.maximum(1.0 - tau_h, 0.05)
        ow_scale = 3.0 / denom

        offs_c = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        k_c = tl.load(K_ptr + bh * stride_kb + offs_c[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        w_c = tl.load(W_ptr + bh * stride_wb + offs_c * stride_wt).to(tl.float32)
        ew_c = eta_h * w_c

        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            bw_m = tl.load(Bw_ptr + bh * stride_mb + offs_m * stride_mm, mask=mask_m, other=0.0).to(tl.float32)
            if tl.max(bw_m, axis=0) > 0.0:
                idx_m = tl.load(Idx_ptr + bh * stride_mb + offs_m * stride_mm, mask=mask_m, other=0).to(tl.int32)
                k_m = tl.load(
                    K_ptr + bh * stride_kb + idx_m[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                sim = tl.dot(k_c, tl.trans(k_m), input_precision=DOT_PREC)
                s_ow = tl.maximum((sim - tau_h) * ow_scale, 0.0)
                haz_m = tl.sum(ew_c[:, None] * s_ow, axis=0)
                haz_m = tl.where(bw_m > 0.0, haz_m, 0.0)
                tl.store(Out_ptr + bh * stride_mb + offs_m * stride_mm, haz_m, mask=mask_m)
            else:
                tl.store(Out_ptr + bh * stride_mb + offs_m * stride_mm, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)

    @triton.jit
    def _compact_rbf_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, BankIdx_ptr, BankW_ptr, Beta_ptr,
        Y_ptr, Wsum_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_bb, stride_bc, stride_bm,
        stride_sb, stride_st,
        H: tl.constexpr,
        M: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        if ci == 0:
            return
        h = bh % H
        beta_h = tl.load(Beta_ptr + h).to(tl.float32)

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        q_i = tl.load(Q_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)

        acc_y = tl.zeros((C, D), dtype=tl.float32)
        acc_ws = tl.zeros((C,), dtype=tl.float32)

        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            w_m = tl.load(
                BankW_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            if tl.max(w_m, axis=0) > 0.0:
                idx_m = tl.load(
                    BankIdx_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                    mask=mask_m,
                    other=0,
                ).to(tl.int32)
                k_m = tl.load(
                    K_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_m = tl.load(
                    V_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                sim = tl.dot(q_i, tl.trans(k_m), input_precision=DOT_PREC)
                z = tl.maximum(tl.minimum(beta_h * (sim - 1.0), 0.0), -30.0)
                att = tl.exp(z) * w_m[None, :]
                acc_ws += tl.sum(att, axis=1)
                acc_y += tl.dot(att, v_m, input_precision=DOT_PREC)

        y_i = acc_y / (acc_ws[:, None] + 1e-6)
        tl.store(Y_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd, y_i)
        tl.store(Wsum_ptr + bh * stride_sb + offs_i * stride_st, acc_ws)

    @triton.jit
    def _compact_rbf_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, BankIdx_ptr, BankW_ptr, Beta_ptr,
        Y_ptr, Wsum_ptr, dY_ptr, dWsum_ptr,
        dQ_ptr, dK_ptr, dV_ptr, dBankW_ptr, dBetaPart_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_bb, stride_bc, stride_bm,
        stride_sb, stride_st,
        H: tl.constexpr,
        N_c: tl.constexpr,
        M: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        if ci == 0:
            return
        h = bh % H
        beta_h = tl.load(Beta_ptr + h).to(tl.float32)

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        q_i = tl.load(Q_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        y_i = tl.load(Y_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        dy_i = tl.load(dY_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        wsum_i = tl.load(Wsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)
        dwsum_i = tl.load(dWsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)

        inv_s = 1.0 / (wsum_i + 1e-6)
        dy_scaled = dy_i * inv_s[:, None]
        D_i = tl.sum(dy_i * y_i, axis=1) * inv_s
        base_i = dwsum_i - D_i

        d_qi = tl.zeros((C, D), dtype=tl.float32)
        d_beta_acc = 0.0

        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            w_m = tl.load(
                BankW_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            if tl.max(w_m, axis=0) > 0.0:
                idx_m = tl.load(
                    BankIdx_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                    mask=mask_m,
                    other=0,
                ).to(tl.int32)
                k_m = tl.load(
                    K_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_m = tl.load(
                    V_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                sim = tl.dot(q_i, tl.trans(k_m), input_precision=DOT_PREC)
                raw_z = beta_h * (sim - 1.0)
                z = tl.maximum(tl.minimum(raw_z, 0.0), -30.0)
                kern = tl.exp(z)
                att = kern * w_m[None, :]

                dA = tl.dot(dy_scaled, tl.trans(v_m), input_precision=DOT_PREC) + base_i[:, None]
                d_wm = tl.sum(dA * kern, axis=0)
                tl.store(
                    dBankW_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                    d_wm,
                    mask=mask_m,
                )

                active = ((raw_z > -30.0) & (raw_z < 0.0)).to(tl.float32)
                dz = dA * att * active
                d_qi += beta_h * tl.dot(dz, k_m, input_precision=DOT_PREC)
                d_beta_acc += tl.sum(dz * (sim - 1.0))

                d_km = beta_h * tl.dot(tl.trans(dz), q_i, input_precision=DOT_PREC)
                d_vm = tl.dot(tl.trans(att), dy_scaled, input_precision=DOT_PREC)
                active_slot = (w_m > 0.0) & mask_m
                tl.atomic_add(
                    dK_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    d_km,
                    mask=active_slot[:, None],
                )
                tl.atomic_add(
                    dV_ptr + bh * stride_qb + idx_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                    d_vm,
                    mask=active_slot[:, None],
                )

        tl.store(dQ_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_qi)
        tl.store(dBetaPart_ptr + bh * N_c + ci, d_beta_acc)

    @triton.jit
    def _compact_ow_bwd_kernel(
        K_ptr, W_ptr, BankIdx_ptr, BankW_ptr, gH_ptr, Eta_ptr, Tau_ptr,
        dKchunk_ptr, dKbank_ptr, dW_ptr, dEtaPart_ptr, dTauPart_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_bb, stride_bc, stride_bm,
        stride_gb, stride_gc, stride_gm,
        H: tl.constexpr,
        N_upd: tl.constexpr,
        M: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        if ci == 0:
            return
        h = bh % H
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        tau_h = tl.load(Tau_ptr + h).to(tl.float32)
        denom = tl.maximum(1.0 - tau_h, 0.05)
        ow_scale = 3.0 / denom

        offs_c = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        k_c = tl.load(K_ptr + bh * stride_kb + offs_c[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        w_c = tl.load(W_ptr + bh * stride_wb + offs_c * stride_wt).to(tl.float32)

        d_kc = tl.zeros((C, D), dtype=tl.float32)
        d_wc = tl.zeros((C,), dtype=tl.float32)
        d_eta_acc = 0.0
        d_tau_acc = 0.0

        for m_start in range(0, M, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            gh_m = tl.load(
                gH_ptr + bh * stride_gb + ci * stride_gc + offs_m * stride_gm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            bw_m = tl.load(
                BankW_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            if tl.max(tl.abs(gh_m), axis=0) > 0.0:
                idx_m = tl.load(
                    BankIdx_ptr + bh * stride_bb + ci * stride_bc + offs_m * stride_bm,
                    mask=mask_m,
                    other=0,
                ).to(tl.int32)
                k_m = tl.load(
                    K_ptr + bh * stride_kb + idx_m[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                sim = tl.dot(k_c, tl.trans(k_m), input_precision=DOT_PREC)
                raw_ow = (sim - tau_h) * ow_scale
                s_ow = tl.maximum(raw_ow, 0.0)
                active_slot = (bw_m > 0.0) & mask_m
                active = ((raw_ow > 0.0) & active_slot[None, :]).to(tl.float32)

                d_eta_acc += tl.sum(w_c[:, None] * s_ow * gh_m[None, :])
                d_wc += eta_h * tl.sum(s_ow * gh_m[None, :], axis=1)

                ds_ow = eta_h * w_c[:, None] * gh_m[None, :] * active
                d_kc += ow_scale * tl.dot(ds_ow, k_m, input_precision=DOT_PREC)
                d_km = ow_scale * tl.dot(tl.trans(ds_ow), k_c, input_precision=DOT_PREC)
                dr_dtau = tl.where(denom > 0.05, ow_scale * (sim - 1.0) / denom, -ow_scale)
                d_tau_acc += tl.sum(ds_ow * dr_dtau)

                tl.atomic_add(
                    dKbank_ptr + bh * stride_kb + idx_m[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                    d_km,
                    mask=active_slot[:, None],
                )

        tl.store(dKchunk_ptr + bh * stride_kb + offs_c[:, None] * stride_kt + offs_d[None, :] * stride_kd, d_kc)
        tl.store(dW_ptr + bh * stride_wb + offs_c * stride_wt, d_wc)
        tl.store(dEtaPart_ptr + bh * N_upd + ci, d_eta_acc)
        tl.store(dTauPart_ptr + bh * N_upd + ci, d_tau_acc)


# ---------------------------------------------------------------------------
# Autograd Wrapper
# ---------------------------------------------------------------------------

def _pick_block_m(M: int) -> int:
    if M <= 32:
        return 32
    return 64


class _FusedCompactEpisodicMemoryFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        epi_beta: torch.Tensor,
        eta_ow: torch.Tensor,
        tau_ow: torch.Tensor,
        chunk_size: int,
        bank_size: int,
        m_eff_bh: torch.Tensor | None,
        noise_scores: torch.Tensor | None,
        dot_prec: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, T, D = q.shape
        C = int(chunk_size)
        M = int(bank_size)
        N_c = T // C
        BH = B * H
        dev = q.device
        block_m = _pick_block_m(M)

        q_c = q.contiguous().float()
        k_c = k.contiguous().float()
        v_c = v.contiguous().float()
        w_c = w.contiguous().float()
        beta_flat = epi_beta.reshape(H).contiguous().float()
        eta_flat = eta_ow.reshape(H).contiguous().float()
        tau_flat = tau_ow.reshape(H).contiguous().float()

        bank_idx = torch.zeros((B, H, N_c, M), dtype=torch.int32, device=dev)
        bank_w = torch.zeros((B, H, N_c, M), dtype=torch.float32, device=dev)
        n_upd = max(1, N_c - 1)
        merge_src = torch.full((B, H, n_upd, M), -1, dtype=torch.int32, device=dev)
        haz_all = torch.zeros((B, H, n_upd, M), dtype=torch.float32, device=dev)

        k_bh = k_c.view(BH, T, D)
        w_bh = w_c.view(BH, T)
        rank_m = torch.arange(M, device=dev).view(1, 1, M)
        all_idx = torch.arange(T, dtype=torch.int32, device=dev).view(1, 1, N_c, C).expand(B, H, N_c, C)

        # Step 1: Build compact pointer-indirected bank (strictly O(T * M * D))
        for ci in range(N_c - 1):
            t0, t1 = ci * C, (ci + 1) * C
            idx_cur = bank_idx[:, :, ci, :]  # [B, H, M]
            w_cur = bank_w[:, :, ci, :]      # [B, H, M]
            if ci == 0:
                w_dec = w_cur
            else:
                haz_c = haz_all[:, :, ci, :]
                _compact_ow_step_kernel[(BH,)](
                    k_bh, w_bh,
                    idx_cur.view(BH, M), w_cur.view(BH, M),
                    eta_flat, tau_flat,
                    haz_c.view(BH, M),
                    k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
                    w_bh.stride(0), w_bh.stride(1),
                    M, 1,
                    ci,
                    H=H, M=M, C=C, D=D, BLOCK_M=block_m, DOT_PREC=dot_prec,
                )
                w_dec = w_cur * torch.exp(-haz_c.clamp(max=20.0))

            w_in_c = w_c[:, :, t0:t1]
            in_idx = all_idx[:, :, ci, :]

            cand_w = torch.cat([w_dec, w_in_c], dim=-1)      # [B, H, M + C]
            cand_idx = torch.cat([idx_cur, in_idx], dim=-1)  # [B, H, M + C]
            if noise_scores is not None:
                score = torch.where(
                    cand_w > 0.0,
                    cand_w + noise_scores[:, :, ci, :],
                    torch.full_like(cand_w, -1.0),
                )
            else:
                score = torch.where(cand_w > 0.0, cand_w, torch.full_like(cand_w, -1.0))
            _, top_src = torch.topk(score, k=M, dim=-1, largest=True, sorted=True)
            next_w = torch.gather(cand_w, -1, top_src)
            next_idx = torch.gather(cand_idx, -1, top_src)
            keep = next_w > 0.0
            if m_eff_bh is not None:
                keep = keep & (rank_m < m_eff_bh[:, :, None])
            bank_w[:, :, ci + 1, :] = torch.where(keep, next_w, torch.zeros_like(next_w))
            bank_idx[:, :, ci + 1, :] = torch.where(keep, next_idx, torch.zeros_like(next_idx))
            merge_src[:, :, ci, :] = torch.where(
                keep,
                top_src.to(torch.int32),
                torch.full_like(top_src, -1, dtype=torch.int32),
            )

        # Step 2: Parallel O(T * M * D) Compact Episodic RBF Read across all (BH, N_c) chunks
        y = torch.zeros_like(q_c)
        w_sum = torch.zeros((B, H, T), dtype=torch.float32, device=dev)

        q_bh = q_c.view(BH, T, D)
        v_bh = v_c.view(BH, T, D)
        bidx_bh = bank_idx.view(BH, N_c, M)
        bw_bh = bank_w.view(BH, N_c, M)
        y_bh = y.view(BH, T, D)
        ws_bh = w_sum.view(BH, T)

        _compact_rbf_fwd_kernel[(BH, N_c)](
            q_bh, k_bh, v_bh, bidx_bh, bw_bh, beta_flat,
            y_bh, ws_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            bidx_bh.stride(0), bidx_bh.stride(1), bidx_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, M=M, C=C, D=D, BLOCK_M=block_m, DOT_PREC=dot_prec,
        )

        ctx.save_for_backward(
            q_c, k_c, v_c, w_c,
            beta_flat, eta_flat, tau_flat,
            bank_idx, bank_w, merge_src, haz_all,
            y, w_sum,
        )
        ctx.chunk_size = C
        ctx.bank_size = M
        ctx.beta_shape = epi_beta.shape
        ctx.eta_shape = eta_ow.shape
        ctx.tau_shape = tau_ow.shape
        ctx.dot_prec = dot_prec
        return y, w_sum.unsqueeze(-1)

    @staticmethod
    def backward(ctx, d_y: torch.Tensor, d_wsum: torch.Tensor):
        (
            q_c, k_c, v_c, w_c,
            beta_flat, eta_flat, tau_flat,
            bank_idx, bank_w, merge_src, haz_all,
            y, w_sum,
        ) = ctx.saved_tensors
        B, H, T, D = q_c.shape
        C = ctx.chunk_size
        M = ctx.bank_size
        N_c = T // C
        BH = B * H
        n_upd = max(1, N_c - 1)
        dev = q_c.device
        block_m = _pick_block_m(M)
        dot_prec = ctx.dot_prec

        dy_c = d_y.contiguous().float()
        dws_c = d_wsum.squeeze(-1).contiguous().float()

        d_q = torch.zeros_like(q_c)
        d_k_atomic = torch.zeros_like(k_c)
        d_k_chunk = torch.zeros_like(k_c)
        d_v = torch.zeros_like(v_c)
        d_bank_w = torch.zeros_like(bank_w)
        d_beta_part = torch.zeros((BH, N_c), dtype=torch.float32, device=dev)

        q_bh = q_c.view(BH, T, D)
        k_bh = k_c.view(BH, T, D)
        v_bh = v_c.view(BH, T, D)
        w_bh = w_c.view(BH, T)
        bidx_bh = bank_idx.view(BH, N_c, M)
        bw_bh = bank_w.view(BH, N_c, M)
        y_bh = y.view(BH, T, D)
        ws_bh = w_sum.view(BH, T)
        dy_bh = dy_c.view(BH, T, D)
        dws_bh = dws_c.view(BH, T)
        dq_bh = d_q.view(BH, T, D)
        dka_bh = d_k_atomic.view(BH, T, D)
        dkc_bh = d_k_chunk.view(BH, T, D)
        dv_bh = d_v.view(BH, T, D)
        dbw_bh = d_bank_w.view(BH, N_c, M)

        # 1. Parallel O(T * M * D) RBF Read Backward
        _compact_rbf_bwd_kernel[(BH, N_c)](
            q_bh, k_bh, v_bh, bidx_bh, bw_bh, beta_flat,
            y_bh, ws_bh, dy_bh, dws_bh,
            dq_bh, dka_bh, dv_bh, dbw_bh, d_beta_part,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            bidx_bh.stride(0), bidx_bh.stride(1), bidx_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, N_c=N_c, M=M, C=C, D=D, BLOCK_M=block_m, DOT_PREC=dot_prec,
        )

        # 2. Exact O(N_c * M) Reverse Weight Scan across chunks c = N_c - 2 .. 0
        g_h = torch.zeros((B, H, n_upd, M), dtype=torch.float32, device=dev)
        d_w_in = torch.zeros_like(w_c)
        g_w = torch.zeros((B, H, M), dtype=torch.float32, device=dev)
        # Extra dummy slot at index (M + C) absorbs dropped/empty `-1` entries safely
        g_cand = torch.zeros((B, H, M + C + 1), dtype=torch.float32, device=dev)
        dummy_idx = M + C

        for ci in range(N_c - 2, -1, -1):
            g_w = g_w + d_bank_w[:, :, ci + 1, :]
            src = merge_src[:, :, ci, :]
            safe_src = torch.where(src >= 0, src, dummy_idx).to(torch.long)
            g_cand.zero_()
            g_cand.scatter_(-1, safe_src, g_w)
            g_w_dec = g_cand[:, :, :M]
            d_w_in[:, :, ci * C : (ci + 1) * C] = g_cand[:, :, M : M + C]
            if ci > 0:
                h_c = haz_all[:, :, ci, :]
                exp_nh = torch.exp(-h_c.clamp(max=20.0))
                active_h = (h_c < 20.0).to(torch.float32)
                g_h[:, :, ci, :] = -g_w_dec * bank_w[:, :, ci, :] * exp_nh * active_h
                g_w = g_w_dec * exp_nh
            else:
                g_w.zero_()

        # 3. Parallel O(T * M * D) Overwrite Hazard Backward
        d_w_ow = torch.zeros_like(w_c)
        d_eta_part = torch.zeros((BH, n_upd), dtype=torch.float32, device=dev)
        d_tau_part = torch.zeros((BH, n_upd), dtype=torch.float32, device=dev)
        gh_bh = g_h.view(BH, n_upd, M)
        dwo_bh = d_w_ow.view(BH, T)

        if N_c > 2:
            _compact_ow_bwd_kernel[(BH, n_upd)](
                k_bh, w_bh, bidx_bh, bw_bh, gh_bh, eta_flat, tau_flat,
                dkc_bh, dka_bh, dwo_bh, d_eta_part, d_tau_part,
                k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
                w_bh.stride(0), w_bh.stride(1),
                bidx_bh.stride(0), bidx_bh.stride(1), bidx_bh.stride(2),
                gh_bh.stride(0), gh_bh.stride(1), gh_bh.stride(2),
                H=H, N_upd=n_upd, M=M, C=C, D=D, BLOCK_M=block_m, DOT_PREC=dot_prec,
            )

        d_k = d_k_atomic + d_k_chunk
        d_w = d_w_in + d_w_ow
        d_beta = d_beta_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.beta_shape)
        d_eta = d_eta_part.view(B, H, n_upd).sum(dim=(0, 2)).view(ctx.eta_shape)
        d_tau = d_tau_part.view(B, H, n_upd).sum(dim=(0, 2)).view(ctx.tau_shape)
        return d_q, d_k, d_v, d_w, d_beta, d_eta, d_tau, None, None, None, None, None


def _is_power_of_two(n: int) -> bool:
    return n >= 16 and (n & (n - 1)) == 0


def fused_compact_episodic_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    epi_beta: torch.Tensor,
    eta_ow: torch.Tensor,
    tau_ow: torch.Tensor,
    chunk_size: int,
    bank_size: int,
    *,
    m_eff_bh: torch.Tensor | None = None,
    noise_scores: torch.Tensor | None = None,
    allow_tf32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(T * M * D) compact episodic memory on CUDA via Triton (exact PyTorch fallback on CPU)."""
    _, _, T, D = q.shape
    C = int(chunk_size)
    M = int(bank_size)
    if HAS_TRITON and q.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and (T % C == 0) and M >= 1:
        major, _ = torch.cuda.get_device_capability(q.device)
        dot_prec = "tf32" if (allow_tf32 and major >= 8) else "ieee"
        return _FusedCompactEpisodicMemoryFn.apply(
            q, k, v, w, epi_beta, eta_ow, tau_ow, C, M, m_eff_bh, noise_scores, dot_prec
        )
    return ref_compact_episodic_memory(
        q, k, v, w, epi_beta, eta_ow, tau_ow, C, M, m_eff_bh=m_eff_bh, noise_scores=noise_scores
    )
