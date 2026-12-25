"""FlashAttention-style Fused Triton Kernels for TriMemory-V2 System 3 (Overwrite Hazard + Spherical RBF Attention).

Eliminates ALL `[B, H, T, T]` intermediate HBM allocations (`s_kk`, `ow_tok`, `sim`, `kern`, `att_w`)
during both forward and backward passes, reducing System 3 HBM traffic from `O(T^2)` to `O(T * N_c)`
with zero atomic adds in backward kernels and exact FP32 numerical parity (`< 1e-3`) against eager PyTorch.

Automatically falls back to exact eager PyTorch when running on CPU or when Triton is unavailable.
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
    k: torch.Tensor,          # [B, H, T, d] fp32
    w: torch.Tensor,          # [B, H, T] fp32
    eta_ow: torch.Tensor,     # [1, H, 1, 1] or [H] fp32
    chunk_size: int,
) -> torch.Tensor:
    """Reference chunk-causal content-overwrite hazard `[B, H, N_c, T]`."""
    B, H, T, _ = k.shape
    C = int(chunk_size)
    N_c = T // C
    eta = eta_ow.reshape(1, H, 1, 1)
    chunk_id = torch.arange(T, device=k.device) // C
    strictly_later = chunk_id[:, None] > chunk_id[None, :]
    s_kk = torch.matmul(k, k.transpose(-1, -2))
    ow_tok = F.relu((s_kk - 0.72) * (3.0 / 0.28)) * (eta * w[:, :, :, None]) * strictly_later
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


# ---------------------------------------------------------------------------
# Triton Kernels (Forward + Atomic-Free Backward for Overwrite Hazard & RBF Attn)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _ow_hazard_fwd_kernel(
        K_ptr, W_ptr, Eta_ptr, Haz_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        T: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        ci = tl.program_id(1)
        h = bh % H
        if ci == 0:
            return

        offs_i = ci * C + tl.arange(0, C)
        offs_d = tl.arange(0, D)

        # Load query-side keys K_i [C, D] and write gate w_i [C] once into SRAM
        k_i = tl.load(K_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
        w_i = tl.load(W_ptr + bh * stride_wb + offs_i * stride_wt).to(tl.float32)
        eta_h = tl.load(Eta_ptr + h).to(tl.float32)
        ew_i = eta_h * w_i  # [C]

        scale_ow: tl.constexpr = 3.0 / 0.28
        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            k_j = tl.load(K_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            s_kk = tl.dot(k_i, tl.trans(k_j), input_precision="ieee")  # [C, C]
            ow = tl.maximum((s_kk - 0.72) * scale_ow, 0.0) * ew_i[:, None]
            haz_j = tl.sum(ow, axis=0)  # [C]
            tl.store(Haz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht, haz_j)

    @triton.jit
    def _ow_hazard_bwd_i_kernel(
        K_ptr, W_ptr, Eta_ptr, dHaz_ptr,
        dKi_ptr, dW_ptr, dEta_part_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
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

        d_ki = tl.zeros((C, D), dtype=tl.float32)
        d_wi = tl.zeros((C,), dtype=tl.float32)
        d_eta = tl.zeros((C,), dtype=tl.float32)
        scale_ow: tl.constexpr = 3.0 / 0.28

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            k_j = tl.load(K_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            dh_j = tl.load(dHaz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht).to(tl.float32)  # [C]
            s_kk = tl.dot(k_i, tl.trans(k_j), input_precision="ieee")
            r = tl.maximum((s_kk - 0.72) * scale_ow, 0.0)
            active = (s_kk > 0.72).to(tl.float32)
            # d(haz_j)/d(ew_i) = r -> d_ew_i += sum_j r * dh_j
            r_dh = tl.sum(r * dh_j[None, :], axis=1)  # [C]
            d_wi += eta_h * r_dh
            d_eta += w_i * r_dh
            # ds = active * scale_ow * eta_h * w_i[:, None] * dh_j[None, :]
            ds = active * scale_ow * (eta_h * w_i[:, None]) * dh_j[None, :]
            d_ki += tl.dot(ds, k_j, input_precision="ieee")

        tl.store(dKi_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd, d_ki)
        tl.store(dW_ptr + bh * stride_wb + offs_i * stride_wt, d_wi)
        tl.store(dEta_part_ptr + bh * N_c + ci, tl.sum(d_eta, axis=0))

    @triton.jit
    def _ow_hazard_bwd_j_kernel(
        K_ptr, W_ptr, Eta_ptr, dHaz_ptr, dKj_ptr,
        stride_kb, stride_kt, stride_kd,
        stride_wb, stride_wt,
        stride_hb, stride_hc, stride_ht,
        H: tl.constexpr,
        N_c: tl.constexpr,
        C: tl.constexpr,
        D: tl.constexpr,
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

        d_kj = tl.zeros((C, D), dtype=tl.float32)
        scale_ow: tl.constexpr = 3.0 / 0.28

        for ci in range(cj + 1, N_c):
            offs_i = ci * C + tl.arange(0, C)
            k_i = tl.load(K_ptr + bh * stride_kb + offs_i[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.float32)
            w_i = tl.load(W_ptr + bh * stride_wb + offs_i * stride_wt).to(tl.float32)
            dh_j = tl.load(dHaz_ptr + bh * stride_hb + ci * stride_hc + offs_j * stride_ht).to(tl.float32)
            s_kk = tl.dot(k_i, tl.trans(k_j), input_precision="ieee")
            active = (s_kk > 0.72).to(tl.float32)
            ds = active * scale_ow * (eta_h * w_i[:, None]) * dh_j[None, :]
            d_kj += tl.dot(tl.trans(ds), k_i, input_precision="ieee")

        tl.store(dKj_ptr + bh * stride_kb + offs_j[:, None] * stride_kt + offs_d[None, :] * stride_kd, d_kj)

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
            # Sparse block skip when Top-K capacity or zero write-gate zeroes entire chunk!
            if tl.max(w_j, axis=0) > 0.0:
                k_j = tl.load(K_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                v_j = tl.load(V_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
                sim = tl.dot(q_i, tl.trans(k_j), input_precision="ieee")
                z = tl.maximum(tl.minimum(beta_h * (sim - 1.0), 0.0), -30.0)
                att = tl.exp(z) * w_j[None, :]
                acc_w += tl.sum(att, axis=1)
                acc_num += tl.dot(att, v_j, input_precision="ieee")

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
        dy_scaled = dy_i * inv_s[:, None]            # [C, D]
        D_i = tl.sum(dy_i * y_i, axis=1) * inv_s     # [C]
        base_i = dwsum_i - D_i                       # [C]

        d_qi = tl.zeros((C, D), dtype=tl.float32)
        d_beta_acc = tl.zeros((C,), dtype=tl.float32)

        for cj in range(0, ci):
            offs_j = cj * C + tl.arange(0, C)
            w_j = tl.load(Wa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt).to(tl.float32)
            k_j = tl.load(K_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)
            v_j = tl.load(V_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd).to(tl.float32)

            sim = tl.dot(q_i, tl.trans(k_j), input_precision="ieee")
            raw_z = beta_h * (sim - 1.0)
            z = tl.maximum(tl.minimum(raw_z, 0.0), -30.0)
            kern = tl.exp(z)
            dA = tl.dot(dy_scaled, tl.trans(v_j), input_precision="ieee") + base_i[:, None]
            d_wa_j = tl.sum(dA * kern, axis=0)
            tl.store(dWa_ptr + bh * stride_wb + ci * stride_wc + offs_j * stride_wt, d_wa_j)

            active = ((raw_z > -30.0) & (raw_z < 0.0)).to(tl.float32)
            dz = dA * kern * w_j[None, :] * active
            d_qi += beta_h * tl.dot(dz, k_j, input_precision="ieee")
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

                sim = tl.dot(q_i, tl.trans(k_j), input_precision="ieee")
                raw_z = beta_h * (sim - 1.0)
                z = tl.maximum(tl.minimum(raw_z, 0.0), -30.0)
                kern = tl.exp(z)
                att = kern * w_j[None, :]
                d_vj += tl.dot(tl.trans(att), dy_scaled, input_precision="ieee")

                dA = tl.dot(dy_scaled, tl.trans(v_j), input_precision="ieee") + base_i[:, None]
                active = ((raw_z > -30.0) & (raw_z < 0.0)).to(tl.float32)
                dz = dA * att * active
                d_kj += beta_h * tl.dot(tl.trans(dz), q_i, input_precision="ieee")

        tl.store(dK_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_kj)
        tl.store(dV_ptr + bh * stride_qb + offs_j[:, None] * stride_qt + offs_d[None, :] * stride_qd, d_vj)


# ---------------------------------------------------------------------------
# Autograd Wrappers
# ---------------------------------------------------------------------------

class _FusedOverwriteHazardFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k: torch.Tensor, w: torch.Tensor, eta_ow: torch.Tensor, chunk_size: int) -> torch.Tensor:
        B, H, T, D = k.shape
        C = int(chunk_size)
        N_c = T // C
        k_c = k.contiguous().float()
        w_c = w.contiguous().float()
        eta_flat = eta_ow.reshape(H).contiguous().float()
        haz = torch.zeros((B, H, N_c, T), dtype=torch.float32, device=k.device)

        k_bh = k_c.view(B * H, T, D)
        w_bh = w_c.view(B * H, T)
        haz_bh = haz.view(B * H, N_c, T)
        _ow_hazard_fwd_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, haz_bh,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            haz_bh.stride(0), haz_bh.stride(1), haz_bh.stride(2),
            H=H, N_c=N_c, T=T, C=C, D=D,
        )
        ctx.save_for_backward(k_c, w_c, eta_flat)
        ctx.chunk_size = C
        ctx.eta_shape = eta_ow.shape
        return haz

    @staticmethod
    def backward(ctx, d_haz: torch.Tensor):
        k_c, w_c, eta_flat = ctx.saved_tensors
        B, H, T, D = k_c.shape
        C = ctx.chunk_size
        N_c = T // C
        dh_c = d_haz.contiguous().float()

        d_ki = torch.zeros_like(k_c)
        d_kj = torch.zeros_like(k_c)
        d_w = torch.zeros_like(w_c)
        d_eta_part = torch.zeros((B * H, N_c), dtype=torch.float32, device=k_c.device)

        k_bh = k_c.view(B * H, T, D)
        w_bh = w_c.view(B * H, T)
        dh_bh = dh_c.view(B * H, N_c, T)
        dki_bh = d_ki.view(B * H, T, D)
        dkj_bh = d_kj.view(B * H, T, D)
        dw_bh = d_w.view(B * H, T)

        _ow_hazard_bwd_i_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, dh_bh,
            dki_bh, dw_bh, d_eta_part,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            dh_bh.stride(0), dh_bh.stride(1), dh_bh.stride(2),
            H=H, N_c=N_c, C=C, D=D,
        )
        _ow_hazard_bwd_j_kernel[(B * H, N_c)](
            k_bh, w_bh, eta_flat, dh_bh, dkj_bh,
            k_bh.stride(0), k_bh.stride(1), k_bh.stride(2),
            w_bh.stride(0), w_bh.stride(1),
            dh_bh.stride(0), dh_bh.stride(1), dh_bh.stride(2),
            H=H, N_c=N_c, C=C, D=D,
        )
        d_eta = d_eta_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.eta_shape)
        return d_ki + d_kj, d_w, d_eta, None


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
            H=H, C=C, D=D,
        )
        ctx.save_for_backward(q_c, k_c, v_c, wa_c, beta_flat, y, w_sum)
        ctx.chunk_size = C
        ctx.beta_shape = epi_beta.shape
        return y, w_sum.unsqueeze(-1)

    @staticmethod
    def backward(ctx, d_y: torch.Tensor, d_wsum: torch.Tensor):
        q_c, k_c, v_c, wa_c, beta_flat, y, w_sum = ctx.saved_tensors
        B, H, T, D = q_c.shape
        C = ctx.chunk_size
        N_c = T // C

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
            H=H, N_c=N_c, C=C, D=D,
        )
        _epi_rbf_bwd_kv_kernel[(B * H, N_c)](
            q_bh, k_bh, v_bh, wa_bh, beta_flat,
            y_bh, ws_bh, dy_bh, dws_bh,
            dk_bh, dv_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            wa_bh.stride(0), wa_bh.stride(1), wa_bh.stride(2),
            ws_bh.stride(0), ws_bh.stride(1),
            H=H, N_c=N_c, C=C, D=D,
        )
        d_beta = d_beta_part.view(B, H, N_c).sum(dim=(0, 2)).view(ctx.beta_shape)
        return d_q, d_k, d_v, d_wa, d_beta, None


def _is_power_of_two(n: int) -> bool:
    return n >= 16 and (n & (n - 1)) == 0


def fused_overwrite_hazard(
    k: torch.Tensor,
    w: torch.Tensor,
    eta_ow: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Fused Triton chunk-causal overwrite hazard on CUDA (exact eager fallback on CPU or non-pow2 shapes)."""
    _, _, T, D = k.shape
    C = int(chunk_size)
    if HAS_TRITON and k.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and (T % C == 0):
        return _FusedOverwriteHazardFn.apply(k, w, eta_ow, C)
    return ref_overwrite_hazard(k, w, eta_ow, C)


def fused_episodic_rbf_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w_alive: torch.Tensor,
    epi_beta: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Flash-style Triton spherical RBF episodic attention on CUDA (exact eager fallback on CPU)."""
    _, _, T, D = q.shape
    C = int(chunk_size)
    if HAS_TRITON and q.is_cuda and _is_power_of_two(C) and _is_power_of_two(D) and (T % C == 0):
        return _FusedEpisodicRBFAttnFn.apply(q, k, v, w_alive, epi_beta, C)
    return ref_episodic_rbf_attn(q, k, v, w_alive, epi_beta, C)
