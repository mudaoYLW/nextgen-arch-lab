"""Fused Single-Step Triton Custom Operators for A10 Tri-Memory Rollout/Eval (`triton_step_ops`).

Registers two first-class `torch.library.custom_op` operators with exact `register_fake`
meta-shapes, fused Triton CUDA kernels (fp32 when `HAS_TRITON`), and exact pure-PyTorch CPU
fallbacks matching `TriMemoryRunLayer.forward_step` in `model.py` to `< 1e-5`:

1. `a10_spire::trimem_step_read`:
   - Fuses System 2 scratchpad readout (`Q @ M_lin^T`) + System 3 tiled episodic cosine attention
     (`BLOCK_M=64`, skipping empty/dead tiles where `epi_rid != cur_rid` or `epi_w == 0`, NEVER
     materializing `[B, H, NQ, M]` or `eff_w` in HBM) + Cycle-Free Bayesian DAG fusion
     `alpha = s3_scale * W_mass / (ridge + W_mass)` into ONE Triton kernel launch!

2. `a10_spire::trimem_step_write_inplace`:
   - Fuses single-step System 2 Gershgorin write-gated delta update (`M_lin`) + System 3
     content-overwrite hazard update (`epi_haz = min(epi_haz + ow_scale * w_epi * exp(clamp(beta * (sim - 1), -30, 0)), 40)`)
     + ring-buffer slot write (`epi_k`, `epi_v`, `epi_w`, `epi_haz`, `epi_rid`, `epi_ptr`) +
     `cur_rid` increment into ONE race-free zero-allocation Triton kernel launch!

Designed for ultra-fast zero-allocation `torch.no_grad()` streaming rollout & evaluation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import RunMemoryState, TriMemoryRunLayer

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _next_pow2(n: int) -> int:
    return 1 << (max(1, int(n)) - 1).bit_length()


def _use_triton_read(q_all: torch.Tensor, max_d: int = 64) -> bool:
    return (
        HAS_TRITON
        and q_all.is_cuda
        and q_all.dtype == torch.float32
        and q_all.shape[-1] <= max_d
    )


def _use_triton_write(
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    epi_ptr: torch.Tensor,
    cur_rid: torch.Tensor,
    max_d: int = 64,
) -> bool:
    return (
        HAS_TRITON
        and M_lin.is_cuda
        and M_lin.dtype == torch.float32
        and M_lin.shape[-1] <= max_d
        and M_lin.is_contiguous()
        and epi_k.is_contiguous()
        and epi_v.is_contiguous()
        and epi_w.is_contiguous()
        and epi_haz.is_contiguous()
        and epi_rid.is_contiguous()
        and epi_ptr.is_contiguous()
        and cur_rid.is_contiguous()
    )


# =============================================================================
# 1. Pure-PyTorch Exact Reference Implementations (CPU / non-fp32 fallback)
# =============================================================================


def trimem_step_read_ref(
    q_all: torch.Tensor,      # [B, H, NQ, D]
    M_lin: torch.Tensor,      # [B, H, D, D]
    epi_k: torch.Tensor,      # [B, H, M, D]
    epi_v: torch.Tensor,      # [B, H, M, D]
    epi_w: torch.Tensor,      # [B, H, M]
    epi_haz: torch.Tensor,    # [B, H, M]
    epi_rid: torch.Tensor,    # [B, M] int64
    cur_rid: torch.Tensor,    # [B] int64
    beta: torch.Tensor,       # [H]
    ridge: torch.Tensor,      # [H]
    s3_scale: torch.Tensor,   # [] scalar fp32
    enable_episodic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching `TriMemoryRunLayer._step_core` readout."""
    y_lin = torch.matmul(q_all, M_lin.transpose(-1, -2))
    if not enable_episodic:
        return y_lin, torch.zeros((), dtype=q_all.dtype, device=q_all.device)

    s3_s = s3_scale.to(dtype=q_all.dtype, device=q_all.device).reshape(())
    alive = (
        torch.exp(-epi_haz)
        * (epi_rid == cur_rid[:, None])[:, None, :].to(q_all.dtype)
        * (epi_w > 0.0).to(q_all.dtype)
    )
    eff_w = alive * epi_w  # [B, H, M]
    sim_q = torch.einsum("bhqd,bhmd->bhqm", q_all, epi_k)
    z = (beta[None, :, None, None] * (sim_q - 1.0)).clamp(min=-30.0, max=0.0)
    kern = eff_w[:, :, None, :] * torch.exp(z)
    W_mass = kern.sum(dim=-1, keepdim=True)  # [B, H, NQ, 1]
    y_epi = torch.einsum("bhqm,bhmd->bhqd", kern, epi_v) / (W_mass + 1e-6)
    alpha = s3_s * (W_mass / (ridge[None, :, None, None] + W_mass))
    y_mem = alpha * y_epi + (1.0 - alpha) * y_lin
    return y_mem, alpha.mean()


def trimem_step_write_inplace_ref(
    M_lin: torch.Tensor,      # [B, H, D, D] (mutated)
    epi_k: torch.Tensor,      # [B, H, M, D] (mutated)
    epi_v: torch.Tensor,      # [B, H, M, D] (mutated)
    epi_w: torch.Tensor,      # [B, H, M] (mutated)
    epi_haz: torch.Tensor,    # [B, H, M] (mutated)
    epi_rid: torch.Tensor,    # [B, M] int64 (mutated)
    epi_ptr: torch.Tensor,    # [B] int64 (mutated)
    cur_rid: torch.Tensor,    # [B] int64 (mutated)
    k_t: torch.Tensor,        # [B, H, D]
    v_t: torch.Tensor,        # [B, H, D]
    w_lin: torch.Tensor,      # [B, H]
    gamma_eff: torch.Tensor,  # [B, H]
    w_epi: torch.Tensor,      # [B, H]
    reset: torch.Tensor,      # [B] bool
    beta: torch.Tensor,       # [H]
    ow_scale: torch.Tensor,   # [H]
    enable_episodic: bool = True,
) -> None:
    """Exact pure-PyTorch in-place reference matching `TriMemoryRunLayer._step_core` write."""
    M = epi_k.shape[2]
    rst = reset.bool()
    keep_f = (~rst).to(M_lin.dtype)
    cur_rid.add_(rst.long())

    # System 2: Write-Gated Gershgorin Delta update
    M_lin.mul_(keep_f[:, None, None, None])
    pred_v = torch.einsum("bhij,bhj->bhi", M_lin, k_t)
    err_v = v_t - pred_v
    w_l = w_lin * keep_f[:, None]
    M_lin.mul_(gamma_eff[:, :, None, None])
    M_lin.add_(w_l[:, :, None, None] * (err_v.unsqueeze(-1) * k_t.unsqueeze(-2)))

    # System 3: Content-Overwrite Hazard update + Ring-Buffer Slot Write
    if enable_episodic:
        w_e = w_epi * keep_f[:, None]
        same_run = (epi_rid == cur_rid[:, None]) & (epi_w.sum(dim=1) > 0.0)
        sim_old = torch.einsum("bhmd,bhd->bhm", epi_k, k_t)
        haz_inc = (
            ow_scale[None, :, None]
            * w_e[:, :, None]
            * torch.exp((beta[None, :, None] * (sim_old - 1.0)).clamp(min=-30.0, max=0.0))
            * same_run[:, None, :].to(epi_haz.dtype)
        )
        epi_haz.add_(haz_inc).clamp_(max=40.0)

        write_rows = torch.nonzero(~rst, as_tuple=False).squeeze(-1)
        if write_rows.numel() > 0:
            ptrs = epi_ptr[write_rows]
            epi_k[write_rows, :, ptrs, :] = k_t[write_rows]
            epi_v[write_rows, :, ptrs, :] = v_t[write_rows]
            epi_w[write_rows, :, ptrs] = w_e[write_rows]
            epi_haz[write_rows, :, ptrs] = 0.0
            epi_rid[write_rows, ptrs] = cur_rid[write_rows]
            epi_ptr[write_rows] = (ptrs + 1) % M


# =============================================================================
# 2. Fused Triton CUDA Kernels (Single Launch Read & Single Launch Write!)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _trimem_step_read_kernel(
        Q_ptr,
        M_lin_ptr,
        Epi_k_ptr,
        Epi_v_ptr,
        Epi_w_ptr,
        Epi_haz_ptr,
        Epi_rid_ptr,
        Cur_rid_ptr,
        Beta_ptr,
        Ridge_ptr,
        S3_scale_ptr,
        Out_ptr,
        Alpha_mean_ptr,
        NQ,
        inv_total_q,
        H: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ENABLE_EPISODIC: tl.constexpr,
    ):
        # pid0 indexes (b, h) in [0, B*H); pid1 indexes query tile in [0, cdiv(NQ, BLOCK_Q))
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_q = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        d_offs = tl.arange(0, BLOCK_D)
        q_mask = q_offs < NQ
        d_mask = d_offs < D

        q_base = pid_bh * NQ * D
        q_blk = tl.load(
            Q_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # System 2 linear scratchpad readout: y_lin = Q @ M_lin^T
        m_base = pid_bh * D * D
        m_mat_mask = d_mask[:, None] & d_mask[None, :]
        m_blk = tl.load(
            M_lin_ptr + m_base + d_offs[:, None] * D + d_offs[None, :],
            mask=m_mat_mask,
            other=0.0,
        ).to(tl.float32)
        y_lin = tl.dot(q_blk, tl.trans(m_blk), input_precision="ieee")
        y_out = y_lin

        if ENABLE_EPISODIC:
            s3_s = tl.load(S3_scale_ptr).to(tl.float32)
            if s3_s > 0.0:
                cur_rid_b = tl.load(Cur_rid_ptr + b).to(tl.int64)
                beta_h = tl.load(Beta_ptr + h).to(tl.float32)
                ridge_h = tl.load(Ridge_ptr + h).to(tl.float32)

                kv_base = pid_bh * M * D
                ew_base = pid_bh * M
                rid_base = b * M

                w_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
                num_acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    m_mask = m_offs < M
                    rid_blk = tl.load(
                        Epi_rid_ptr + rid_base + m_offs, mask=m_mask, other=-1
                    ).to(tl.int64)
                    w_blk = tl.load(
                        Epi_w_ptr + ew_base + m_offs, mask=m_mask, other=0.0
                    ).to(tl.float32)
                    valid_m = m_mask & (rid_blk == cur_rid_b) & (w_blk > 0.0)
                    # Skip empty / other-run tiles completely without loading K/V/haz!
                    if tl.max(valid_m.to(tl.int32), axis=0) > 0:
                        haz_blk = tl.load(
                            Epi_haz_ptr + ew_base + m_offs, mask=m_mask, other=0.0
                        ).to(tl.float32)
                        ew = tl.where(valid_m, tl.exp(-haz_blk) * w_blk, 0.0)
                        if tl.max(ew, axis=0) > 0.0:
                            k_blk = tl.load(
                                Epi_k_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                                mask=m_mask[:, None] & d_mask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            v_blk = tl.load(
                                Epi_v_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                                mask=m_mask[:, None] & d_mask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            sim = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
                            z = tl.minimum(tl.maximum(beta_h * (sim - 1.0), -30.0), 0.0)
                            kern = ew[None, :] * tl.exp(z)
                            kern = tl.where(valid_m[None, :], kern, 0.0)
                            w_acc += tl.sum(kern, axis=1)
                            num_acc += tl.dot(kern, v_blk, input_precision="ieee")

                y_epi = num_acc / (w_acc[:, None] + 1e-6)
                alpha_blk = s3_s * (w_acc / (ridge_h + w_acc))
                y_out = alpha_blk[:, None] * y_epi + (1.0 - alpha_blk[:, None]) * y_lin

                a_sum = tl.sum(tl.where(q_mask, alpha_blk, 0.0), axis=0)
                tl.atomic_add(Alpha_mean_ptr, a_sum * inv_total_q)

        tl.store(
            Out_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            y_out,
            mask=q_mask[:, None] & d_mask[None, :],
        )

    @triton.jit
    def _trimem_step_write_kernel(
        M_lin_ptr,
        Epi_k_ptr,
        Epi_v_ptr,
        Epi_w_ptr,
        Epi_haz_ptr,
        Epi_rid_ptr,
        Epi_ptr_ptr,
        Cur_rid_ptr,
        K_t_ptr,
        V_t_ptr,
        W_lin_ptr,
        Gamma_eff_ptr,
        W_epi_ptr,
        Reset_u8_ptr,
        Beta_ptr,
        Ow_ptr,
        H: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ENABLE_EPISODIC: tl.constexpr,
    ):
        # One threadblock per env row b: 100% race-free in-place update of ALL state tensors!
        b = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        mat_mask = d_mask[:, None] & d_mask[None, :]
        mat_offs = d_offs[:, None] * D + d_offs[None, :]

        rst_u8 = tl.load(Reset_u8_ptr + b).to(tl.int32)
        is_rst = rst_u8 != 0
        keep_f = tl.where(is_rst, 0.0, 1.0).to(tl.float32)

        old_rid = tl.load(Cur_rid_ptr + b).to(tl.int64)
        new_rid = old_rid + tl.where(is_rst, 1, 0).to(tl.int64)

        # 1. System 2: Write-Gated Gershgorin Delta update across all H heads
        for h in range(H):
            bh = b * H + h
            m_base = bh * D * D
            M_mat = tl.load(
                M_lin_ptr + m_base + mat_offs, mask=mat_mask, other=0.0
            ).to(tl.float32)
            M_prev = M_mat * keep_f

            k_h = tl.load(K_t_ptr + bh * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            v_h = tl.load(V_t_ptr + bh * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_l = tl.load(W_lin_ptr + bh).to(tl.float32) * keep_f
            g_eff = tl.load(Gamma_eff_ptr + bh).to(tl.float32)

            pred = tl.sum(M_prev * k_h[None, :], axis=1)
            err = v_h - pred
            M_new = g_eff * M_prev + w_l * (err[:, None] * k_h[None, :])
            tl.store(M_lin_ptr + m_base + mat_offs, M_new, mask=mat_mask)

        # 2. System 3: Content-Overwrite Hazard update + Ring-Buffer Slot Write
        if ENABLE_EPISODIC:
            if rst_u8 == 0:
                old_ptr = tl.load(Epi_ptr_ptr + b).to(tl.int64)
                rid_base = b * M

                # 2a. Content-overwrite hazard on existing slots in the SAME run
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    m_mask = m_offs < M
                    rid_blk = tl.load(
                        Epi_rid_ptr + rid_base + m_offs, mask=m_mask, other=-1
                    ).to(tl.int64)
                    same_rid = m_mask & (rid_blk == new_rid)
                    if tl.max(same_rid.to(tl.int32), axis=0) > 0:
                        w_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
                        for hh in range(H):
                            w_sum += tl.load(
                                Epi_w_ptr + (b * H + hh) * M + m_offs,
                                mask=m_mask,
                                other=0.0,
                            ).to(tl.float32)
                        same_run = same_rid & (w_sum > 0.0)
                        if tl.max(same_run.to(tl.int32), axis=0) > 0:
                            same_run_f = same_run.to(tl.float32)
                            for h in range(H):
                                bh = b * H + h
                                k_h = tl.load(
                                    K_t_ptr + bh * D + d_offs, mask=d_mask, other=0.0
                                ).to(tl.float32)
                                w_e = tl.load(W_epi_ptr + bh).to(tl.float32)
                                beta_h = tl.load(Beta_ptr + h).to(tl.float32)
                                ow_h = tl.load(Ow_ptr + h).to(tl.float32)

                                k_blk = tl.load(
                                    Epi_k_ptr + bh * M * D + m_offs[:, None] * D + d_offs[None, :],
                                    mask=m_mask[:, None] & d_mask[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                haz_blk = tl.load(
                                    Epi_haz_ptr + bh * M + m_offs, mask=m_mask, other=0.0
                                ).to(tl.float32)

                                sim = tl.sum(k_blk * k_h[None, :], axis=1)
                                z = tl.minimum(tl.maximum(beta_h * (sim - 1.0), -30.0), 0.0)
                                haz_inc = ow_h * w_e * tl.exp(z) * same_run_f
                                haz_new = tl.minimum(haz_blk + haz_inc, 40.0)
                                tl.store(Epi_haz_ptr + bh * M + m_offs, haz_new, mask=m_mask)

                # 2b. Ring-buffer slot write at old_ptr (overwrites old slot & resets its hazard to 0)
                zero_f = tl.full((), 0.0, tl.float32)
                for h in range(H):
                    bh = b * H + h
                    k_h = tl.load(
                        K_t_ptr + bh * D + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    v_h = tl.load(
                        V_t_ptr + bh * D + d_offs, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    w_e = tl.load(W_epi_ptr + bh).to(tl.float32)
                    tl.store(Epi_k_ptr + bh * M * D + old_ptr * D + d_offs, k_h, mask=d_mask)
                    tl.store(Epi_v_ptr + bh * M * D + old_ptr * D + d_offs, v_h, mask=d_mask)
                    tl.store(Epi_w_ptr + bh * M + old_ptr, w_e)
                    tl.store(Epi_haz_ptr + bh * M + old_ptr, zero_f)

                tl.store(Epi_rid_ptr + rid_base + old_ptr, new_rid)
                tl.store(Epi_ptr_ptr + b, (old_ptr + 1) % M)

        tl.store(Cur_rid_ptr + b, new_rid)


# =============================================================================
# 3. Registered PyTorch Custom Operators (`torch.library.custom_op`)
# =============================================================================


@torch.library.custom_op("a10_spire::trimem_step_read", mutates_args=())
def trimem_step_read_op(
    q_all: torch.Tensor,
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    cur_rid: torch.Tensor,
    beta: torch.Tensor,
    ridge: torch.Tensor,
    s3_scale: torch.Tensor,
    enable_episodic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Registered PyTorch custom op fusing System 2 + System 3 single-step readout."""
    Qc = q_all.contiguous()
    Mc = M_lin.contiguous()
    Kc = epi_k.contiguous()
    Vc = epi_v.contiguous()
    Wc = epi_w.contiguous()
    Hc = epi_haz.contiguous()
    Ridc = epi_rid.contiguous()
    Cridc = cur_rid.contiguous()
    Bc = beta.contiguous()
    Rg = ridge.contiguous()
    S3 = s3_scale.contiguous()

    if _use_triton_read(Qc, max_d=64):
        B, H, NQ, D = Qc.shape
        M = Kc.shape[2]
        BLOCK_Q = 16 if NQ <= 16 else 32
        BLOCK_M = 64
        BLOCK_D = max(16, _next_pow2(D))
        out_all = torch.empty_like(Qc)
        alpha_mean_buf = torch.zeros((1,), dtype=torch.float32, device=Qc.device)
        inv_total_q = 1.0 / float(max(1, B * H * NQ))
        grid = (B * H, triton.cdiv(NQ, BLOCK_Q))
        _trimem_step_read_kernel[grid](
            Qc,
            Mc,
            Kc,
            Vc,
            Wc,
            Hc,
            Ridc,
            Cridc,
            Bc,
            Rg,
            S3,
            out_all,
            alpha_mean_buf,
            NQ,
            inv_total_q,
            H=H,
            M=M,
            D=D,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
            ENABLE_EPISODIC=bool(enable_episodic),
        )
        return out_all, alpha_mean_buf.squeeze(0)

    return trimem_step_read_ref(
        Qc, Mc, Kc, Vc, Wc, Hc, Ridc, Cridc, Bc, Rg, S3, enable_episodic=bool(enable_episodic)
    )


@trimem_step_read_op.register_fake
def _trimem_step_read_fake(
    q_all: torch.Tensor,
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    cur_rid: torch.Tensor,
    beta: torch.Tensor,
    ridge: torch.Tensor,
    s3_scale: torch.Tensor,
    enable_episodic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q_all),
        torch.empty((), dtype=q_all.dtype, device=q_all.device),
    )


@torch.library.custom_op(
    "a10_spire::trimem_step_write_inplace",
    mutates_args=(
        "M_lin",
        "epi_k",
        "epi_v",
        "epi_w",
        "epi_haz",
        "epi_rid",
        "epi_ptr",
        "cur_rid",
    ),
)
def trimem_step_write_inplace_op(
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    epi_ptr: torch.Tensor,
    cur_rid: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    w_lin: torch.Tensor,
    gamma_eff: torch.Tensor,
    w_epi: torch.Tensor,
    reset: torch.Tensor,
    beta: torch.Tensor,
    ow_scale: torch.Tensor,
    enable_episodic: bool = True,
) -> None:
    """Registered PyTorch custom op fusing System 2 delta + System 3 hazard/ring-buffer write."""
    kc = k_t.contiguous()
    vc = v_t.contiguous()
    wlc = w_lin.contiguous()
    gc = gamma_eff.contiguous()
    wec = w_epi.contiguous()
    bc = beta.contiguous()
    owc = ow_scale.contiguous()

    if _use_triton_write(M_lin, epi_k, epi_v, epi_w, epi_haz, epi_rid, epi_ptr, cur_rid, max_d=64):
        B, H, D, _ = M_lin.shape
        M = epi_k.shape[2]
        BLOCK_D = max(16, _next_pow2(D))
        BLOCK_M = 64 if BLOCK_D <= 32 else 32
        rst_u8 = reset.to(torch.uint8).contiguous()
        _trimem_step_write_kernel[(B,)](
            M_lin,
            epi_k,
            epi_v,
            epi_w,
            epi_haz,
            epi_rid,
            epi_ptr,
            cur_rid,
            kc,
            vc,
            wlc,
            gc,
            wec,
            rst_u8,
            bc,
            owc,
            H=H,
            M=M,
            D=D,
            BLOCK_M=BLOCK_M,
            BLOCK_D=BLOCK_D,
            ENABLE_EPISODIC=bool(enable_episodic),
        )
        return

    trimem_step_write_inplace_ref(
        M_lin,
        epi_k,
        epi_v,
        epi_w,
        epi_haz,
        epi_rid,
        epi_ptr,
        cur_rid,
        kc,
        vc,
        wlc,
        gc,
        wec,
        reset,
        bc,
        owc,
        enable_episodic=bool(enable_episodic),
    )


@trimem_step_write_inplace_op.register_fake
def _trimem_step_write_inplace_fake(
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    epi_ptr: torch.Tensor,
    cur_rid: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    w_lin: torch.Tensor,
    gamma_eff: torch.Tensor,
    w_epi: torch.Tensor,
    reset: torch.Tensor,
    beta: torch.Tensor,
    ow_scale: torch.Tensor,
    enable_episodic: bool = True,
) -> None:
    return None


# =============================================================================
# 4. Clean Python Wrappers & High-Level TriMemory Single-Step Helper
# =============================================================================


def trimem_step_read(
    q_all: torch.Tensor,
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    cur_rid: torch.Tensor,
    beta: torch.Tensor,
    ridge: torch.Tensor,
    s3_scale: float | torch.Tensor,
    enable_episodic: bool = True,
    *,
    use_custom_op: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-step System 2 + System 3 readout (`a10_spire::trimem_step_read`)."""
    if isinstance(s3_scale, torch.Tensor):
        s3_t = s3_scale.to(device=q_all.device, dtype=torch.float32).reshape(())
    else:
        s3_t = torch.tensor(float(s3_scale), dtype=torch.float32, device=q_all.device)
    if use_custom_op:
        return trimem_step_read_op(
            q_all,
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
            bool(enable_episodic),
        )
    return trimem_step_read_ref(
        q_all,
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
        enable_episodic=bool(enable_episodic),
    )


def trimem_step_write_inplace(
    M_lin: torch.Tensor,
    epi_k: torch.Tensor,
    epi_v: torch.Tensor,
    epi_w: torch.Tensor,
    epi_haz: torch.Tensor,
    epi_rid: torch.Tensor,
    epi_ptr: torch.Tensor,
    cur_rid: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    w_lin: torch.Tensor,
    gamma_eff: torch.Tensor,
    w_epi: torch.Tensor,
    reset: torch.Tensor,
    beta: torch.Tensor,
    ow_scale: torch.Tensor,
    enable_episodic: bool = True,
    *,
    use_custom_op: bool = True,
) -> None:
    """Fused single-step in-place System 2 + System 3 write (`a10_spire::trimem_step_write_inplace`)."""
    if use_custom_op:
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
            reset,
            beta,
            ow_scale,
            bool(enable_episodic),
        )
        return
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
        reset,
        beta,
        ow_scale,
        enable_episodic=bool(enable_episodic),
    )


def trimem_step_update_state(
    state: RunMemoryState,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    w_lin: torch.Tensor,
    gamma_eff: torch.Tensor,
    w_epi: torch.Tensor,
    reset: torch.Tensor,
    beta: torch.Tensor,
    ow_scale: torch.Tensor,
    *,
    enable_episodic: bool = True,
    inplace: bool = True,
    use_custom_op: bool = True,
) -> RunMemoryState:
    """Update `RunMemoryState` via `trimem_step_write_inplace` (zero-clone when `inplace=True`)."""
    st = state if (inplace and not torch.is_grad_enabled()) else state.clone()
    trimem_step_write_inplace(
        st.M_lin,
        st.epi_k,
        st.epi_v,
        st.epi_w,
        st.epi_haz,
        st.epi_rid,
        st.epi_ptr,
        st.cur_rid,
        k_t,
        v_t,
        w_lin,
        gamma_eff,
        w_epi,
        reset,
        beta,
        ow_scale,
        enable_episodic=enable_episodic,
        use_custom_op=use_custom_op,
    )
    return st


def trimem_forward_step_fused(
    run_mem: TriMemoryRunLayer,
    h_state: torch.Tensor,     # [B, D]
    h_opts: torch.Tensor,      # [B, A, D]
    prev_fb: torch.Tensor,     # [B, FEEDBACK_DIM]
    reset: torch.Tensor,       # [B] bool
    state: RunMemoryState,
    *,
    inplace: bool = True,
    use_custom_op: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, RunMemoryState]:
    """Fused `TriMemoryRunLayer.forward_step` using single-launch Triton read & write ops.

    Must be called under `torch.no_grad()` (falls back to `run_mem.forward_step` if grad is enabled).
    """
    if torch.is_grad_enabled():
        return run_mem.forward_step(h_state, h_opts, prev_fb, reset, state, inplace=False)

    B, A, D = h_opts.shape
    H, dh = run_mem.n_heads, run_mem.head_dim

    rst = reset.bool()
    keep_f = (~rst).float()
    pa = state.prev_act_h.float() * keep_f[:, None]
    ps = state.prev_state_h.float() * keep_f[:, None]
    fb = prev_fb.float() * keep_f[:, None]
    hs = h_state.float()
    ho = h_opts.float()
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

        upd_state = trimem_step_update_state(
            state,
            k_t,
            v_t,
            w_lin,
            gamma_eff,
            w_epi,
            rst,
            beta,
            ow_scale,
            enable_episodic=run_mem.enable_episodic,
            inplace=inplace,
            use_custom_op=use_custom_op,
        )

        # Batched queries: [B, H, 1 + A, dh]
        q_state = F.normalize(run_mem.q_state_proj(hs).view(B, 1, H, dh), dim=-1, eps=1e-6)
        hs_exp = run_mem.pair_norm(hs)[:, None, :].expand(B, A, D)
        q_opt_in = torch.cat([run_mem.pair_norm(ho), hs_exp], dim=-1)
        q_opt = F.normalize(run_mem.q_opt_proj(q_opt_in).view(B, A, H, dh), dim=-1, eps=1e-6)
        Q = torch.cat([q_state, q_opt], dim=1).transpose(1, 2).contiguous()

        y_mem, _alpha_mean = trimem_step_read(
            Q,
            upd_state.M_lin,
            upd_state.epi_k,
            upd_state.epi_v,
            upd_state.epi_w,
            upd_state.epi_haz,
            upd_state.epi_rid,
            upd_state.cur_rid,
            beta,
            ridge,
            run_mem.s3_scale,
            enable_episodic=run_mem.enable_episodic,
            use_custom_op=use_custom_op,
        )

        y_flat = y_mem.transpose(1, 2).reshape(B, 1 + A, D)
        y_out = run_mem.out_norm(run_mem.o_proj(y_flat))
        m_state = y_out[:, 0]
        m_opts = y_out[:, 1:]

        h_state_aug = hs + torch.tanh(run_mem.gate_state)[None, :] * m_state
        h_opts_aug = ho + torch.tanh(run_mem.gate_opt)[None, None, :] * m_opts

    new_state = RunMemoryState(
        M_lin=upd_state.M_lin,
        epi_k=upd_state.epi_k,
        epi_v=upd_state.epi_v,
        epi_w=upd_state.epi_w,
        epi_haz=upd_state.epi_haz,
        epi_rid=upd_state.epi_rid,
        epi_ptr=upd_state.epi_ptr,
        cur_rid=upd_state.cur_rid,
        prev_act_h=upd_state.prev_act_h,
        prev_state_h=h_state.detach(),
    )
    return h_state_aug, h_opts_aug, new_state


__all__ = [
    "HAS_TRITON",
    "trimem_forward_step_fused",
    "trimem_step_read",
    "trimem_step_read_op",
    "trimem_step_read_ref",
    "trimem_step_update_state",
    "trimem_step_write_inplace",
    "trimem_step_write_inplace_op",
    "trimem_step_write_inplace_ref",
]
