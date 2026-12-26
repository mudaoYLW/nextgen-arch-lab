"""FlashAttention-style Fused Triton Kernels for TriMemory-V2 (System 2 WY Scan + System 3 Overwrite & RBF).

Eliminates ALL `[B, H, T, T]` intermediate HBM allocations (`s_kk`, `ow_tok`, `sim`, `kern`, `att_w`)
during both forward and backward passes, reducing System 3 HBM traffic from `O(T^2)` to `O(T * N_c)`,
and fuses the System 2 chunk-recurrent WY state scan across all `N_c` chunks into a single Triton kernel
(eliminating the Python chunk loop).

Uses dynamic block-max rescaled FP16 Tensor-Core `tl.dot` with FP32 accumulators on CUDA for high
throughput without FP16 gradient underflow/overflow, and automatically falls back to exact FP32 eager
PyTorch on CPU or non-power-of-two shapes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def has_triton_cuda() -> bool:
    return HAS_TRITON and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Eager PyTorch References (also used on CPU and for exact unit-test parity)
# ---------------------------------------------------------------------------

def ref_overwrite_hazard(
    k: torch.Tensor,            # [B, H, T, d] fp32
    w: torch.Tensor,            # [B, H, T] fp32
    eta_ow: torch.Tensor,       # [1, H, 1, 1] or [H] fp32
    tau_ow: torch.Tensor | None,  # [1, H, 1, 1] or [H] fp32 (defaults to 0.72)
    chunk_size: int,
) -> torch.Tensor:
    """Reference chunk-causal content-overwrite hazard `[B, H, N_c, T]` with per-head `tau_ow`."""
    B, H, T, _ = k.shape
    C = int(chunk_size)
    N_c = T // C
    eta = eta_ow.reshape(1, H, 1, 1)
    if tau_ow is None:
        tau = torch.full((1, H, 1, 1), 0.72, dtype=k.dtype, device=k.device)
    else:
        tau = tau_ow.reshape(1, H, 1, 1)
    ow_scale = 3.0 / (1.0 - tau).clamp_min(0.05)
    chunk_id = torch.arange(T, device=k.device) // C
    strictly_later = chunk_id[:, None] > chunk_id[None, :]
    s_kk = torch.matmul(k, k.transpose(-1, -2))
    ow_tok = F.relu((s_kk - tau) * ow_scale) * (eta * w[:, :, :, None]) * strictly_later
    return ow_tok.view(B, H, N_c, C, T).sum(dim=3)


def ref_episodic_rbf_attn(
    q: torch.Tensor,          # [B, H, T, d] fp32
    k: torch.Tensor,          # [B, H, T, d] fp32
    v: torch.Tensor,          # [B, H, T, d] fp32
    w_alive: torch.Tensor,    # [B, H, N_c, T] fp32 (strictly 0 for j >= ci * C)
    epi_beta: torch.Tensor,   # [1, H, 1, 1] or [H] fp32
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference spherical RBF episodic attention returning `(y_epi [B, H, T, d], w_sum [B, H, T, 1])`."""
    B, H, T, _ = q.shape
    C = int(chunk_size)
    N_c = T // C
    beta = epi_beta.reshape(1, H, 1, 1, 1)
    sim = torch.matmul(q, k.transpose(-1, -2)).view(B, H, N_c, C, T)
    kern = torch.exp((beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
    att_w = (kern * w_alive[:, :, :, None, :]).view(B, H, T, T)
    w_sum = att_w.sum(dim=-1, keepdim=True)
    y_epi = torch.matmul(att_w, v) / (w_sum + 1e-6)
    return y_epi, w_sum


def ref_wy_state_scan(
    U_wy: torch.Tensor,       # [B, H, N_c, C, d] fp32
    W_wy: torch.Tensor,       # [B, H, N_c, C, d] fp32
    K_scaled: torch.Tensor,   # [B, H, N_c, C, d] fp32
    decay_end: torch.Tensor,  # [B, H, N_c] fp32
    M0: torch.Tensor,         # [B, H, d, d] fp32 (transposed state M^T format: [B, H, dk, dv])
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference chunk-recurrent WY state scan returning `(U_all, H_states, M_final_T)`.

    Maintains `M_T` (`[B, H, dk, dv]`) across chunks `ci = 0 .. N_c - 1`:
      - `H_states[:, :, ci] = M_T`
      - `U_c = U_wy[:, :, ci] - W_wy[:, :, ci] @ M_T`
      - `M_T = decay_end[:, :, ci, None, None] * M_T + K_scaled[:, :, ci]^T @ U_c`
    """
    N_c = U_wy.shape[2]
    M_T = M0.float()
    h_list: list[torch.Tensor] = []
    u_list: list[torch.Tensor] = []
    for ci in range(N_c):
        h_list.append(M_T)
        U_c = U_wy[:, :, ci] - torch.matmul(W_wy[:, :, ci], M_T)
        u_list.append(U_c)
        M_T = decay_end[:, :, ci, None, None] * M_T + torch.matmul(K_scaled[:, :, ci].transpose(-1, -2), U_c)
    return torch.stack(u_list, dim=2), torch.stack(h_list, dim=2), M_T


# ---------------------------------------------------------------------------
# Triton Kernels (Tensor-Core Accelerated + Atomic-Free Backward)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _tc_dot_scaled(a, b, USE_TC: tl.constexpr):
        """FP16 Tensor-Core matmul with dynamic block-max scaling & FP32 accumulation (zero under/overflow)."""
        if USE_TC:
            sa = tl.maximum(tl.max(tl.abs(a)), 1e-12)
            sb = tl.maximum(tl.max(tl.abs(b)), 1e-12)
            return tl.dot((a / sa).to(tl.float16), (b / sb).to(tl.float16), out_dtype=tl.float32) * (sa * sb)
        return tl.dot(a, b, input_precision="ieee")

    @triton.jit
    def _tc_dot_unit(a, b, USE_TC: tl.constexpr):
        """Fast FP16 Tensor-Core matmul when both operands are unit-norm vectors in [-1, 1]."""
        if USE_TC:
            return tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
        return tl.dot(a, b, input_precision="ieee")

    # ---- System 3A: Overwrite Hazard (with per-head learnable tau_ow) ----

    @triton.jit
    def _ow_hazard_fwd_kernel(
        K_ptr, W_ptr, Eta_ptr, Tau_ptr, Haz_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        T: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        h = bh % H
        if ci == 0:
            return

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)

        k_i = tl.load(K_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        w_i = tl.load(W_ptr + bh * stride_wb + offs_i * stride_wt).to(tl.float32)
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        tau_h = tl.load(Tau_ptr + h).to(tl.float32)
        denom_h = tl.maximum(1.0 - tau_h, 0.05)
        scale_ow = 3.0 / denom_h
        ew_i = eta_h * w_i

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            k_j = tl.load(K_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            s_kk = _tc_dot_unit(k_i, tl.trans(k_j), USE_TC)
            ow = tl.maximum((s_kk - tau_h) * scale_ow, 0.0) * ew_i[:, None]
            haz_j = tl.sum(ow, axis=0)
            tl.store(Haz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht, haz_j)

    @triton.jit
    def _ow_hazard_bwd_i_kernel(
        K_ptr, W_ptr, Eta_ptr, Tau_ptr, dHaz_ptr,
        dKi_ptr, dW_ptr, dEta_part_ptr, dTau_part_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        h = bh % H
        if ci == 0:
            return

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        k_i = tl.load(K_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        w_i = tl.load(W_ptr + bh * stride_wb + offs_i * stride_wt).to(tl.float32)
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        tau_h = tl.load(Tau_ptr + h).to(tl.float32)
        one_minus_tau = 1.0 - tau_h
        unclamped = one_minus_tau > 0.05
        denom_h = tl.maximum(one_minus_tau, 0.05)
        scale_ow = 3.0 / denom_h

        d_ki = tl.zeros((C, D), dtype=tl.float32)
        d_wi = tl.zeros((C,), dtype=tl.float32)
        d_eta = tl.zeros((C,), dtype=tl.float32)
        d_tau = tl.zeros((C,), dtype=tl.float32)

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            k_j = tl.load(K_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            dh_j = tl.load(dHaz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht).to(tl.float32)
            s_kk = _tc_dot_unit(k_i, tl.trans(k_j), USE_TC)
            r = tl.maximum((s_kk - tau_h) * scale_ow, 0.0)
            active = (s_kk > tau_h).to(tl.float32)

            r_dh = tl.sum(r * dh_j[None, :], axis=1)
            d_wi += eta_h * r_dh
            d_eta += w_i * r_dh

            dr_dtau = tl.where(unclamped, scale_ow * (s_kk - 1.0) / denom_h, -scale_ow)
            ew_dh = (eta_h * w_i[:, None]) * dh_j[None, :]
            d_tau += tl.sum(active * dr_dtau * ew_dh, axis=1)

            ds = active * scale_ow * ew_dh
            d_ki += _tc_dot_scaled(ds, k_j, USE_TC)

        tl.store(dKi_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd, d_ki)
        tl.store(dW_ptr + bh * stride_wb + offs_i * stride_wt, d_wi)
        tl.store(dEta_part_ptr + bh * N_c + ci, tl.sum(d_eta, axis=0))
        tl.store(dTau_part_ptr + bh * N_c + ci, tl.sum(d_tau, axis=0))

    @triton.jit
    def _ow_hazard_bwd_j_kernel(
        K_ptr, W_ptr, Eta_ptr, Tau_ptr, dHaz_ptr, dKj_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        cj = tl.program_id(1)
        h = bh % H
        if cj >= N_c - 1:
            return

        offs_j = cj * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        k_j = tl.load(K_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        tau_h = tl.load(Tau_ptr + h).to(tl.float32)
        scale_ow = 3.0 / tl.maximum(1.0 - tau_h, 0.05)

        d_kj = tl.zeros((C, D), dtype=tl.float32)

        for ci in range(cj + 1, N_c):
            offs_i = ci * C + tl.arange(0, C)
            k_i = tl.load(K_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            w_i = tl.load(W_ptr + bh * stride_wb + offs_i * stride_wt).to(tl.float32)
            dh_j = tl.load(dHaz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht).to(tl.float32)
            s_kk = _tc_dot_unit(k_i, tl.trans(k_j), USE_TC)
            active = (s_kk > tau_h).to(tl.float32)
            ds = active * scale_ow * (eta_h * w_i[:, None]) * dh_j[None, :]
            d_kj += _tc_dot_scaled(tl.trans(ds), k_i, USE_TC)

        tl.store(dKj_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd, d_kj)

    # ---- System 3B: Spherical RBF Episodic Attention ----

    @triton.jit
    def _epi_rbf_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Wa_ptr, Beta_ptr,
        Y_ptr, Wsum_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_wb, stride_wc, stride_wt,
        stride_sb, stride_st,
        H: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        h = bh % H
        if ci == 0:
            return

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        q_i = tl.load(Q_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        beta_h = tl.load(Beta_ptr + h).to(tl.float32)

        acc_num = tl.zeros((C, D), dtype=tl.float32)
        acc_w = tl.zeros((C,), dtype=tl.float32)

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            w_j = tl.load(Wa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt).to(tl.float32)
            if tl.max(w_j, axis=0) > 0.0:
                k_j = tl.load(K_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                v_j = tl.load(V_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                sim = _tc_dot_unit(q_i, tl.trans(k_j), USE_TC)
                z = tl.maximum(tl.minimum(beta_h * (sim - 1.0), 0.0), -30.0)
                att = tl.exp(z) * w_j[None, :]
                acc_w += tl.sum(att, axis=1)
                acc_num += _tc_dot_scaled(att, v_j, USE_TC)

        y_i = acc_num / (acc_w[:, None] + 1e-6)
        tl.store(Y_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd, y_i)
        tl.store(Wsum_ptr + bh * stride_sb + offs_i * stride_st, acc_w)

    @triton.jit
    def _epi_rbf_bwd_q_kernel(
        Q_ptr, K_ptr, V_ptr, Wa_ptr, Beta_ptr,
        Y_ptr, Wsum_ptr, dY_ptr, dWsum_ptr,
        dQ_ptr, dWa_ptr, dBeta_part_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_wb, stride_wc, stride_wt,
        stride_sb, stride_st,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        h = bh % H
        if ci == 0:
            return

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        q_i = tl.load(Q_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        y_i = tl.load(Y_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        dy_i = tl.load(dY_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        wsum_i = tl.load(Wsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)
        dwsum_i = tl.load(dWsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)
        beta_h = tl.load(Beta_ptr + h).to(tl.float32)

        inv_s = 1.0 / (wsum_i + 1e-6)
        dy_scaled = dy_i * inv_s[:, None]
        D_i = tl.sum(dy_i * y_i, axis=1) * inv_s
        base_i = dwsum_i - D_i

        d_qi = tl.zeros((C, D), dtype=tl.float32)
        d_beta_acc = tl.zeros((C,), dtype=tl.float32)

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            w_j = tl.load(Wa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt).to(tl.float32)
            k_j = tl.load(K_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
            v_j = tl.load(V_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)

            sim = _tc_dot_unit(q_i, tl.trans(k_j), USE_TC)
            raw_z = beta_h * (sim - 1.0)
            z = tl.maximum(tl.minimum(raw_z, 0.0), -30.0)
            kern = tl.exp(z)
            dA = _tc_dot_scaled(dy_scaled, tl.trans(v_j), USE_TC) + base_i[:, None]
            d_wa_j = tl.sum(dA * kern, axis=0)
            tl.store(dWa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt, d_wa_j)

            active = ((raw_z > -30.0) & (raw_z < 0.0)).to(tl.float32)
            dz = dA * kern * w_j[None, :] * active
            d_qi += beta_h * _tc_dot_scaled(dz, k_j, USE_TC)
            d_beta_acc += tl.sum(dz * (sim - 1.0), axis=1)

        tl.store(dQ_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_qi)
        tl.store(dBeta_part_ptr + bh * N_c + ci, tl.sum(d_beta_acc, axis=0))

    @triton.jit
    def _epi_rbf_bwd_kv_kernel(
        Q_ptr, K_ptr, V_ptr, Wa_ptr, Beta_ptr,
        Y_ptr, Wsum_ptr, dY_ptr, dWsum_ptr,
        dK_ptr, dV_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_wb, stride_wc, stride_wt,
        stride_sb, stride_st,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        cj = tl.program_id(1)
        h = bh % H
        if cj >= N_c - 1:
            return

        offs_j = cj * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)
        k_j = tl.load(K_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        v_j = tl.load(V_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
        beta_h = tl.load(Beta_ptr + h).to(tl.float32)

        d_kj = tl.zeros((C, D), dtype=tl.float32)
        d_vj = tl.zeros((C, D), dtype=tl.float32)

        for ci in range(cj + 1, N_c):
            w_j = tl.load(Wa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt).to(tl.float32)
            if tl.max(w_j, axis=0) > 0.0:
                offs_i = ci * C + tl.arange(0, C)
                q_i = tl.load(Q_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                y_i = tl.load(Y_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                dy_i = tl.load(dY_ptr + bh * stride_qb + offs_i[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                wsum_i = tl.load(Wsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)
                dwsum_i = tl.load(dWsum_ptr + bh * stride_sb + offs_i * stride_st).to(tl.float32)

                inv_s = 1.0 / (wsum_i + 1e-6)
                dy_scaled = dy_i * inv_s[:, None]
                D_i = tl.sum(dy_i * y_i, axis=1) * inv_s
                base_i = dwsum_i - D_i

                sim = _tc_dot_unit(q_i, tl.trans(k_j), USE_TC)
                raw_z = beta_h * (sim - 1.0)
                z = tl.maximum(tl.minimum(raw_z, 0.0), -30.0)
                kern = tl.exp(z)
                att = kern * w_j[None, :]
                d_vj += _tc_dot_scaled(tl.trans(att), dy_scaled, USE_TC)

                dA = _tc_dot_scaled(dy_scaled, tl.trans(v_j), USE_TC) + base_i[:, None]
                active = ((raw_z > -30.0) & (raw_z < 0.0)).to(tl.float32)
                dz = dA * att * active
                d_kj += beta_h * _tc_dot_scaled(tl.trans(dz), q_i, USE_TC)

        tl.store(dK_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_kj)
        tl.store(dV_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_vj)

    # ---- System 2: Fused Chunk-Recurrent WY State Scan ----

    @triton.jit
    def _wy_scan_fwd_kernel(
        U_ptr, W_ptr, K_ptr, Dec_ptr, M0_ptr,
        Uout_ptr, Hout_ptr, Mfin_ptr,
        stride_ub, stride_uc, stride_ut, stride_ud,
        stride_db, stride_dc,
        stride_hb, stride_hc, stride_hd1, stride_hd2,
        stride_mb, stride_md1, stride_md2,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        m_t = tl.load(M0_ptr + bh * stride_mb + offs_d[:, None] * stride_md1 + offs_d[None, :] * stride_md2).to(tl.float32)

        for ci in range(0, N_c):
            tl.store(Hout_ptr + bh * stride_hb + ci * stride_hc + offs_d[:, None] * stride_hd1 + offs_d[None, :] * stride_hd2, m_t)
            u_c = tl.load(U_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            w_c = tl.load(W_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            k_c = tl.load(K_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            dec = tl.load(Dec_ptr + bh * stride_db + ci * stride_dc).to(tl.float32)

            u_corr = u_c - _tc_dot_scaled(w_c, m_t, USE_TC)
            tl.store(Uout_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud, u_corr)
            m_t = dec * m_t + _tc_dot_scaled(tl.trans(k_c), u_corr, USE_TC)

        tl.store(Mfin_ptr + bh * stride_mb + offs_d[:, None] * stride_md1 + offs_d[None, :] * stride_md2, m_t)

    @triton.jit
    def _wy_scan_bwd_kernel(
        W_ptr, K_ptr, Dec_ptr, Uout_ptr, Hout_ptr,
        dUout_ptr, dHout_ptr, dMfin_ptr,
        dU_ptr, dW_ptr, dK_ptr, dDec_ptr, dM0_ptr,
        stride_ub, stride_uc, stride_ut, stride_ud,
        stride_db, stride_dc,
        stride_hb, stride_hc, stride_hd1, stride_hd2,
        stride_mb, stride_md1, stride_md2,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
        USE_TC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)

        dm = tl.load(dMfin_ptr + bh * stride_mb + offs_d[:, None] * stride_md1 + offs_d[None, :] * stride_md2).to(tl.float32)

        for step in range(0, N_c):
            ci = N_c - 1 - step
            w_c = tl.load(W_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            k_c = tl.load(K_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            dec = tl.load(Dec_ptr + bh * stride_db + ci * stride_dc).to(tl.float32)
            u_corr = tl.load(Uout_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            h_c = tl.load(Hout_ptr + bh * stride_hb + ci * stride_hc + offs_d[:, None] * stride_hd1 + offs_d[None, :] * stride_hd2).to(tl.float32)
            du_o = tl.load(dUout_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud).to(tl.float32)
            dh_o = tl.load(dHout_ptr + bh * stride_hb + ci * stride_hc + offs_d[:, None] * stride_hd1 + offs_d[None, :] * stride_hd2).to(tl.float32)

            du_tot = du_o + _tc_dot_scaled(k_c, dm, USE_TC)
            dk_c = _tc_dot_scaled(u_corr, tl.trans(dm), USE_TC)
            d_dec = tl.sum(h_c * dm)
            dw_c = -_tc_dot_scaled(du_tot, tl.trans(h_c), USE_TC)
            dm = dec * dm + dh_o - _tc_dot_scaled(tl.trans(w_c), du_tot, USE_TC)

            tl.store(dU_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud, du_tot)
            tl.store(dW_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud, dw_c)
            tl.store(dK_ptr + bh * stride_ub + ci * stride_uc + offs_c[:, None] * stride_ut + offs_d[None, :] * stride_ud, dk_c)
            tl.store(dDec_ptr + bh * stride_db + ci * stride_dc, d_dec)

        tl.store(dM0_ptr + bh * stride_mb + offs_d[:, None] * stride_md1 + offs_d[None, :] * stride_md2, dm)


# ---------------------------------------------------------------------------
# Autograd Wrappers
# ---------------------------------------------------------------------------

class _FusedOverwriteHazardFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k: torch.Tensor,
        w: torch.Tensor,
        eta_ow: torch.Tensor,
        tau_ow: torch.Tensor,
        chunk_size: int,
        use_tc: bool,
    ) -> torch.Tensor:
        B, H, T, D = k.shape
        C = int(chunk_size)
        N_c = T // C
        k_c = k.contiguous().float()
        w_c = w.contiguous().float()
        eta_flat = eta_ow.reshape(H).contiguous().float()
        tau_flat = tau_ow.reshape(H).contiguous().float()
        haz = torch.zeros((B, H, N_c, T), dtype=torch.float32, device=k.device)

        k_bh = k_c.view(B * H, T, D)
        w_bh = w_c.view(B * H, T)
        haz_bh = haz.view(B * H, N_c, T)
        _ow_hazard_fwd_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, tau_flat, haz_bh,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            haz_bh.stride(0), haz_bh.stride(1), haz_bh.stride(2),
            H=H, N_c=N_c, T=T, C=C, D=D, USE_TC=use_tc,
        )
        ctx.save_for_backward(k_c, w_c, eta_flat, tau_flat)
        ctx.chunk_size = C
        ctx.eta_shape = eta_ow.shape
        ctx.tau_shape = tau_ow.shape
        ctx.use_tc = use_tc
        return haz

    @staticmethod
    def backward(ctx, d_haz: torch.Tensor):
        k_c, w_c, eta_flat, tau_flat = ctx.saved_tensors
        B, H, T, D = k_c.shape
        C = ctx.chunk_size
        N_c = T // C
        use_tc = ctx.use_tc
        dh_c = d_haz.contiguous().float()

        d_ki = torch.zeros_like(k_c)
        d_kj = torch.zeros_like(k_c)
        d_w = torch.zeros_like(w_c)
        d_eta_part = torch.zeros((B * H, N_c), dtype=torch.float32, device=k_c.device)
        d_tau_part = torch.zeros((B * H, N_c), dtype=torch.float32, device=k_c.device)

        k_bh = k_c.view(B * H, T, D)
        w_bh = w_c.view(B * H, T)
        dh_bh = dh_c.view(B * H, N_c, T)
        dki_bh = d_ki.view(B * H, T, D)
        dkj_bh = d_kj.view(B * H, T, D)
        dw_bh = d_w.view(B * H, T)

        _ow_hazard_bwd_i_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, tau_flat, dh_bh,
            dki_bh, dw_bh, d_eta_part, d_tau_part,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            dh_bh.stride(0), dh_bh.stride(1), dh_bh.stride(2),
            H=H, N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        _ow_hazard_bwd_j_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, tau_flat, dh_bh, dkj_bh,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            dh_bh.stride(0), dh_bh.stride(1), dh_bh.stride(2),
            H=H, N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        d_eta = d_eta_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.eta_shape)
        d_tau = d_tau_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.tau_shape)
        return d_ki + d_kj, d_w, d_eta, d_tau, None, None


class _FusedEpisodicRBFAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        w_alive: torch.Tensor,
        epi_beta: torch.Tensor,
        chunk_size: int,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, T, D = q.shape
        C = int(chunk_size)
        N_c = T // C
        q_c = q.contiguous().float()
        k_c = k.contiguous().float()
        v_c = v.contiguous().float()
        wa_c = w_alive.contiguous().float()
        beta_flat = epi_beta.reshape(H).contiguous().float()

        y = torch.zeros_like(q_c)
        w_sum = torch.zeros((B, H, T), dtype=torch.float32, device=q.device)

        q_bh = q_c.view(B * H, T, D)
        k_bh = k_c.view(B * H, T, D)
        v_bh = v_c.view(B * H, T, D)
        wa_bh = wa_c.view(B * H, N_c, T)
        y_bh = y.view(B * H, T, D)
        ws_bh = w_sum.view(B * H, T)

        _epi_rbf_fwd_kernel[(B * H, N_c)](
            q_bh, k_bh, v_bh, wa_bh, beta_flat,
            y_bh, ws_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            wa_bh.stride(0), wa_bh.stride(1), wa_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, C=C, D=D, USE_TC=use_tc,
        )
        ctx.save_for_backward(q_c, k_c, v_c, wa_c, beta_flat, y, w_sum)
        ctx.chunk_size = C
        ctx.beta_shape = epi_beta.shape
        ctx.use_tc = use_tc
        return y, w_sum.unsqueeze(-1)

    @staticmethod
    def backward(ctx, d_y: torch.Tensor, d_wsum: torch.Tensor):
        q_c, k_c, v_c, wa_c, beta_flat, y, w_sum = ctx.saved_tensors
        B, H, T, D = q_c.shape
        C = ctx.chunk_size
        N_c = T // C
        use_tc = ctx.use_tc

        dy_c = d_y.contiguous().float()
        dws_c = d_wsum.squeeze(-1).contiguous().float()

        d_q = torch.zeros_like(q_c)
        d_k = torch.zeros_like(k_c)
        d_v = torch.zeros_like(v_c)
        d_wa = torch.zeros_like(wa_c)
        d_beta_part = torch.zeros((B * H, N_c), dtype=torch.float32, device=q_c.device)

        q_bh = q_c.view(B * H, T, D)
        k_bh = k_c.view(B * H, T, D)
        v_bh = v_c.view(B * H, T, D)
        wa_bh = wa_c.view(B * H, N_c, T)
        y_bh = y.view(B * H, T, D)
        ws_bh = w_sum.view(B * H, T)
        dy_bh = dy_c.view(B * H, T, D)
        dws_bh = dws_c.view(B * H, T)
        dq_bh = d_q.view(B * H, T, D)
        dk_bh = d_k.view(B * H, T, D)
        dv_bh = d_v.view(B * H, T, D)
        dwa_bh = d_wa.view(B * H, N_c, T)

        _epi_rbf_bwd_q_kernel[(B * H, N_c)](
            q_bh, k_bh, v_bh, wa_bh, beta_flat,
            y_bh, ws_bh, dy_bh, dws_bh,
            dq_bh, dwa_bh, d_beta_part,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            wa_bh.stride(0), wa_bh.stride(1), wa_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        _epi_rbf_bwd_kv_kernel[(B * H, N_c)](
            q_bh, k_bh, v_bh, wa_bh, beta_flat,
            y_bh, ws_bh, dy_bh, dws_bh,
            dk_bh, dv_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            wa_bh.stride(0), wa_bh.stride(1), wa_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        d_beta = d_beta_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.beta_shape)
        return d_q, d_k, d_v, d_wa, d_beta, None, None


class _FusedWYStateScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        U_wy: torch.Tensor,
        W_wy: torch.Tensor,
        K_scaled: torch.Tensor,
        decay_end: torch.Tensor,
        M0: torch.Tensor,
        use_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, N_c, C, D = U_wy.shape
        u_c = U_wy.contiguous().float()
        w_c = W_wy.contiguous().float()
        k_c = K_scaled.contiguous().float()
        dec_c = decay_end.contiguous().float()
        m0_c = M0.contiguous().float()

        u_out = torch.empty_like(u_c)
        h_out = torch.empty((B, H, N_c, D, D), dtype=torch.float32, device=U_wy.device)
        m_fin = torch.empty_like(m0_c)

        BH = B * H
        u_bh = u_c.view(BH, N_c, C, D)
        w_bh = w_c.view(BH, N_c, C, D)
        k_bh = k_c.view(BH, N_c, C, D)
        dec_bh = dec_c.view(BH, N_c)
        m0_bh = m0_c.view(BH, D, D)
        uo_bh = u_out.view(BH, N_c, C, D)
        ho_bh = h_out.view(BH, N_c, D, D)
        mf_bh = m_fin.view(BH, D, D)

        _wy_scan_fwd_kernel[(BH,)](
            u_bh, w_bh, k_bh, dec_bh, m0_bh,
            uo_bh, ho_bh, mf_bh,
            u_bh.stride(0), u_bh.stride(1), u_bh.stride(2), u_bh.stride(3),
            dec_bh.stride(0), dec_bh.stride(1),
            ho_bh.stride(0), ho_bh.stride(1), ho_bh.stride(2), ho_bh.stride(3),
            m0_bh.stride(0), m0_bh.stride(1), m0_bh.stride(2),
            N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        ctx.save_for_backward(w_c, k_c, dec_c, u_out, h_out)
        ctx.use_tc = use_tc
        return u_out, h_out, m_fin

    @staticmethod
    def backward(ctx, d_uout: torch.Tensor, d_hout: torch.Tensor, d_mfin: torch.Tensor):
        w_c, k_c, dec_c, u_out, h_out = ctx.saved_tensors
        B, H, N_c, C, D = w_c.shape
        BH = B * H
        use_tc = ctx.use_tc

        duo_c = d_uout.contiguous().float() if d_uout is not None else torch.zeros_like(u_out)
        dho_c = d_hout.contiguous().float() if d_hout is not None else torch.zeros_like(h_out)
        dmf_c = d_mfin.contiguous().float() if d_mfin is not None else torch.zeros((B, H, D, D), dtype=torch.float32, device=w_c.device)

        d_u = torch.empty_like(w_c)
        d_w = torch.empty_like(w_c)
        d_k = torch.empty_like(w_c)
        d_dec = torch.empty_like(dec_c)
        d_m0 = torch.empty((B, H, D, D), dtype=torch.float32, device=w_c.device)

        w_bh = w_c.view(BH, N_c, C, D)
        k_bh = k_c.view(BH, N_c, C, D)
        dec_bh = dec_c.view(BH, N_c)
        uo_bh = u_out.view(BH, N_c, C, D)
        ho_bh = h_out.view(BH, N_c, D, D)
        duo_bh = duo_c.view(BH, N_c, C, D)
        dho_bh = dho_c.view(BH, N_c, D, D)
        dmf_bh = dmf_c.view(BH, D, D)
        du_bh = d_u.view(BH, N_c, C, D)
        dw_bh = d_w.view(BH, N_c, C, D)
        dk_bh = d_k.view(BH, N_c, C, D)
        ddec_bh = d_dec.view(BH, N_c)
        dm0_bh = d_m0.view(BH, D, D)

        _wy_scan_bwd_kernel[(BH,)](
            w_bh, k_bh, dec_bh, uo_bh, ho_bh,
            duo_bh, dho_bh, dmf_bh,
            du_bh, dw_bh, dk_bh, ddec_bh, dm0_bh,
            w_bh.stride(0), w_bh.stride(1), w_bh.stride(2), w_bh.stride(3),
            dec_bh.stride(0), dec_bh.stride(1),
            ho_bh.stride(0), ho_bh.stride(1), ho_bh.stride(2), ho_bh.stride(3),
            dmf_bh.stride(0), dmf_bh.stride(1), dmf_bh.stride(2),
            N_c=N_c, C=C, D=D, USE_TC=use_tc,
        )
        return d_u, d_w, d_k, d_dec, d_m0, None


def _is_power_of_two(n: int) -> bool:
    return n >= 16 and (n & (n - 1)) == 0


def fused_overwrite_hazard(
    k: torch.Tensor,
    w: torch.Tensor,
    eta_ow: torch.Tensor,
    tau_ow: torch.Tensor | None,
    chunk_size: int,
    *,
    use_tensor_cores: bool = False,
) -> torch.Tensor:
    """Fused Triton chunk-causal overwrite hazard with per-head `tau_ow` on CUDA (exact eager CPU fallback)."""
    _, H, T, D = k.shape
    C = int(chunk_size)
    if tau_ow is None:
        tau_ow = torch.full((1, H, 1, 1), 0.72, dtype=k.dtype, device=k.device)
    if HAS_TRITON and k.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and (T % C == 0):
        return _FusedOverwriteHazardFn.apply(k, w, eta_ow, tau_ow, C, bool(use_tensor_cores))
    return ref_overwrite_hazard(k, w, eta_ow, tau_ow, C)


def fused_episodic_rbf_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_alive: torch.Tensor,
    epi_beta: torch.Tensor,
    chunk_size: int,
    *,
    use_tensor_cores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Flash-style Triton spherical RBF episodic attention on CUDA (exact eager CPU fallback)."""
    _, _, T, D = q.shape
    C = int(chunk_size)
    if HAS_TRITON and q.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and (T % C == 0):
        return _FusedEpisodicRBFAttnFn.apply(q, k, v, w_alive, epi_beta, C, bool(use_tensor_cores))
    return ref_episodic_rbf_attn(q, k, v, w_alive, epi_beta, C)


def fused_wy_state_scan(
    U_wy: torch.Tensor,
    W_wy: torch.Tensor,
    K_scaled: torch.Tensor,
    decay_end: torch.Tensor,
    M0: torch.Tensor,
    *,
    use_tensor_cores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton chunk-recurrent WY state scan on CUDA (exact eager fallback on CPU or D > 64)."""
    _, _, _, C, D = U_wy.shape
    if HAS_TRITON and U_wy.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and D <= 64:
        return _FusedWYStateScanFn.apply(U_wy, W_wy, K_scaled, decay_end, M0, bool(use_tensor_cores))
    return ref_wy_state_scan(U_wy, W_wy, K_scaled, decay_end, M0)
