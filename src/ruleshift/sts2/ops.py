"""First-class PyTorch + Triton Custom Operators for A10 Tri-Memory (`a10_spire.ops`).

Registers two `torch.library.custom_op` operators with exact `register_fake` meta-shapes,
exact `register_autograd` backward passes (`torch.compile` + `gradcheck` compatible!),
fused Triton GPU kernels, and bit-exact pure-PyTorch CPU/MPS fallbacks:

1. `a10_spire::gated_delta_scan` (System 2 Gershgorin Write-Gated Delta Scratchpad):
   - Forward Triton kernel holds the `[dh, dh]` state matrix (`4 KB` at `dh=32`) strictly
     in SRAM/registers across all `L` steps (1 kernel launch instead of `~320`), handling
     mid-chunk run resets (`keep[b, t]`) with zero intermediate HBM reads.
   - Backward Triton kernel scans `t = L-1 .. 0` with `dM_carry` strictly in SRAM/registers,
     returning exact `(dM0, dK, dV, dW, dG)` in a single launch.

2. `a10_spire::episodic_bank_readout` (System 3 Flash-Style Tiled Content-Overwrite Attention):
   - Forward Triton kernel tiles over `M` episodic slots in `BLOCK_M=64` SRAM chunks without
     EVER materializing the `[B, H, L, NQ, M]` attention matrix in HBM, skipping empty/dead
     tiles on the fly (`max(eff_w) == 0`).
   - Backward Triton kernels compute exact `(dQ, dEffW, dBeta)` (and `(dK_bank, dV_bank)`
     when requested) in SRAM tiles with zero `[B, H, L, NQ, M]` allocation.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_VALID_EPI_PRECISIONS: tuple[str, ...] = ("auto", "ieee", "tf32", "bf16")


def _next_pow2(n: int) -> int:
    return 1 << (max(1, int(n)) - 1).bit_length()


def _use_triton_for(x: torch.Tensor, max_d: int = 64) -> bool:
    return (
        HAS_TRITON
        and x.is_cuda
        and x.shape[-1] <= max_d
        and x.dtype == torch.float32
    )


def _select_episodic_block_q(nq: int, block_d: int = 32) -> int:
    """Pick power-of-2 `BLOCK_Q >= 16` minimizing wasted query tiles on `OPT_BUCKETS` (`NQ = 1 + A`)."""
    if nq <= 16:
        return 16
    if nq <= 32 or block_d >= 64:
        return 32
    return 64


def resolve_episodic_precision(
    x: torch.Tensor,
    block_q: int,
    block_m: int,
    block_d: int,
    precision: str = "auto",
    *,
    device_capability: tuple[int, int] | None = None,
    allow_tf32: bool | None = None,
    autocast_enabled: bool | None = None,
) -> str:
    """Resolve episodic readout Triton `tl.dot` precision: `'ieee'`, `'tf32'`, or `'bf16'`.

    Automatic policy (`precision='auto'`):
      1. Honors `A10_EPI_PRECISION` env var (`'bf16' | 'tf32' | 'ieee'`) if explicitly set.
      2. Safely falls back to `'ieee'` whenever `dtype != float32`, any tile dim `< 16`,
         non-CUDA tensor, or pre-Ampere GPU (`sm < 80`, e.g. Turing T4 `sm_75`).
      3. On Ampere/Ada+ (`sm_80/86/89+`), dispatches `'bf16'` Tensor-Core `tl.dot` with strict
         FP32 accumulation (`4x` peak TFLOPS vs FP32, `2x` vs TF32) whenever fast-math / AMP is
         active (`torch.backends.cuda.matmul.allow_tf32` — enabled by `trainer.py` and
         `fast_trainer.py` — OR CUDA autocast is enabled).
      4. Preserves exact `'ieee'` FP32 when `allow_tf32=False` and autocast is disabled (e.g.
         `bench_ops_and_longrun.py` `<1e-4` exactness assertions, strict FP32 tests, `gradcheck`).
    """
    req = precision.strip().lower()
    if req not in _VALID_EPI_PRECISIONS:
        raise ValueError(
            f"Unsupported episodic precision {precision!r}; expected one of {_VALID_EPI_PRECISIONS}"
        )
    if req == "auto":
        env_req = os.environ.get("A10_EPI_PRECISION", "").strip().lower()
        if env_req and env_req != "auto":
            if env_req not in _VALID_EPI_PRECISIONS:
                raise ValueError(
                    f"Unsupported A10_EPI_PRECISION={env_req!r}; expected one of {_VALID_EPI_PRECISIONS}"
                )
            req = env_req

    # Tensor-Core mma.sync (m16n8k16 bf16 / m16n8k8 tf32) requires sm_80+, fp32 inputs, tiles >= 16
    if x.dtype != torch.float32 or min(block_q, block_m, block_d) < 16:
        return "ieee"
    if device_capability is None:
        if not x.is_cuda:
            return "ieee"
        cap = torch.cuda.get_device_capability(x.device)
    else:
        cap = device_capability
    if cap[0] < 8:
        return "ieee"

    if req != "auto":
        return req

    tf32_on = bool(torch.backends.cuda.matmul.allow_tf32) if allow_tf32 is None else bool(allow_tf32)
    amp_on = (
        bool(torch.is_autocast_enabled("cuda"))
        if autocast_enabled is None
        else bool(autocast_enabled)
    )
    if tf32_on or amp_on:
        return "bf16"
    return "ieee"


def _episodic_launch_cfg(
    block_q: int,
    block_m: int,
    block_d: int,
    use_bf16_tc: bool,
    *,
    is_bwd: bool = False,
) -> tuple[int, int]:
    """Return `(num_warps, num_stages)` tuned for Ampere/Ada (`sm_80/86/89`) & Turing (`sm_75`)."""
    # Conditional K/V tile loads (`if max(ew) > 0`) limit multi-stage prefetch overlap;
    # 2 stages keeps shared memory compact for high SM occupancy while hiding SRAM latency.
    num_stages = 2
    if block_q >= 64 and (is_bwd or block_d >= 64 or not use_bf16_tc):
        num_warps = 8
    elif block_m >= 64 and block_d >= 64 and is_bwd:
        num_warps = 8
    else:
        num_warps = 4
    return num_warps, num_stages



# =============================================================================
# 1. Pure-PyTorch Exact Reference Implementations (CPU / MPS / float64 gradcheck)
# =============================================================================


def gated_delta_scan_ref(
    M0: torch.Tensor,    # [B, H, D, D]
    K: torch.Tensor,     # [B, H, L, D]
    V: torch.Tensor,     # [B, H, L, D]
    W: torch.Tensor,     # [B, H, L]
    G: torch.Tensor,     # [B, H, L]
    KEEP: torch.Tensor,  # [B, L]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for System 2 Gershgorin write-gated delta scan."""
    L = K.shape[2]
    M = M0
    out_steps: list[torch.Tensor] = []
    for t in range(L):
        M_prev = M * KEEP[:, t][:, None, None, None]
        kt = K[:, :, t, :]  # [B, H, D]
        vt = V[:, :, t, :]  # [B, H, D]
        wt = W[:, :, t]     # [B, H]
        gt = G[:, :, t]     # [B, H]
        pred = torch.einsum("bhij,bhj->bhi", M_prev, kt)
        err = vt - pred
        M = gt[:, :, None, None] * M_prev + wt[:, :, None, None] * (err.unsqueeze(-1) * kt.unsqueeze(-2))
        out_steps.append(M)
    M_all = torch.stack(out_steps, dim=2)  # [B, H, L, D, D]
    return M_all, M


def _gated_delta_scan_bwd_ref(
    M0: torch.Tensor,
    M_all: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
    dM_all: torch.Tensor,
    dM_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytic reverse-mode adjoint for System 2 delta scan (CPU / float64 gradcheck)."""
    B, H, L, D = K.shape
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)
    dW = torch.empty_like(W)
    dG = torch.empty_like(G)

    dM = dM_final.clone()
    for t in range(L - 1, -1, -1):
        dM_tot = dM + dM_all[:, :, t]
        keep_t = KEEP[:, t][:, None, None, None]
        M_raw_prev = M_all[:, :, t - 1] if t > 0 else M0
        M_prev = M_raw_prev * keep_t

        kt = K[:, :, t]  # [B, H, D]
        vt = V[:, :, t]  # [B, H, D]
        wt = W[:, :, t]  # [B, H]
        gt = G[:, :, t]  # [B, H]

        pred = torch.einsum("bhij,bhj->bhi", M_prev, kt)
        err = vt - pred

        dG[:, :, t] = (dM_tot * M_prev).sum(dim=(-2, -1))
        u_t = torch.einsum("bhij,bhj->bhi", dM_tot, kt)
        dW[:, :, t] = (u_t * err).sum(dim=-1)

        d_err = wt.unsqueeze(-1) * u_t
        dV[:, :, t] = d_err

        dk1 = wt.unsqueeze(-1) * torch.einsum("bhij,bhi->bhj", dM_tot, err)
        dk2 = torch.einsum("bhij,bhi->bhj", M_prev, d_err)
        dK[:, :, t] = dk1 - dk2

        dM_prev = gt[:, :, None, None] * dM_tot - d_err.unsqueeze(-1) * kt.unsqueeze(-2)
        dM = dM_prev * keep_t

    return dM, dK, dV, dW, dG


def episodic_bank_readout_ref(
    Q: torch.Tensor,       # [B, H, L, NQ, D]
    K_bank: torch.Tensor,  # [B, H, M, D]
    V_bank: torch.Tensor,  # [B, H, M, D]
    EFF_W: torch.Tensor,   # [B, H, L, M]
    BETA: torch.Tensor,    # [H]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for System 3 episodic bank readout."""
    sim = torch.einsum("bhlqd,bhmd->bhlqm", Q, K_bank)
    z = (BETA[None, :, None, None, None] * (sim - 1.0)).clamp(min=-30.0, max=0.0)
    kern = EFF_W[:, :, :, None, :] * torch.exp(z)
    W_out = kern.sum(dim=-1)                                # [B, H, L, NQ]
    Num_out = torch.einsum("bhlqm,bhmd->bhlqd", kern, V_bank)
    return W_out, Num_out


def _episodic_bank_readout_bwd_ref(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    dW_out: torch.Tensor,
    dNum_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytic reverse-mode adjoint for System 3 episodic bank readout."""
    sim = torch.einsum("bhlqd,bhmd->bhlqm", Q, K_bank)
    raw = BETA[None, :, None, None, None] * (sim - 1.0)
    z = raw.clamp(min=-30.0, max=0.0)
    ez = torch.exp(z)
    kern = EFF_W[:, :, :, None, :] * ez

    # d_kern = dW_out + <dNum_out, V_bank>
    d_kern = dW_out.unsqueeze(-1) + torch.einsum("bhlqd,bhmd->bhlqm", dNum_out, V_bank)
    dEffW = (d_kern * ez).sum(dim=3)                                             # [B, H, L, M]
    dV_bank = torch.einsum("bhlqm,bhlqd->bhmd", kern, dNum_out)                  # [B, H, M, D]

    active = ((raw > -30.0) & (raw < 0.0)).to(Q.dtype)
    d_z = d_kern * kern * active
    dBeta = (d_z * (sim - 1.0)).sum(dim=(0, 2, 3, 4))                            # [H]
    d_sim = d_z * BETA[None, :, None, None, None]

    dQ = torch.einsum("bhlqm,bhmd->bhlqd", d_sim, K_bank)
    dK_bank = torch.einsum("bhlqm,bhlqd->bhmd", d_sim, Q)
    return dQ, dK_bank, dV_bank, dEffW, dBeta


# =============================================================================
# 2. Fused Triton CUDA Kernels (Zero Intermediate HBM Roundtrips!)
# =============================================================================

if HAS_TRITON:

    @triton.jit
    def _gated_delta_scan_fwd_kernel(
        M0_ptr, K_ptr, V_ptr, W_ptr, G_ptr, KEEP_ptr,
        M_all_ptr, M_final_ptr,
        H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs = tl.arange(0, BLOCK_D)
        d_mask = offs < D
        mat_mask = d_mask[:, None] & d_mask[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        # Load initial M0[b, h] once into SRAM/registers
        m_base = pid * D * D
        M = tl.load(M0_ptr + m_base + mat_offs, mask=mat_mask, other=0.0).to(tl.float32)

        kv_base = pid * L * D
        wg_base = pid * L
        keep_base = b * L
        mall_base = pid * L * D * D

        for t in range(L):
            keep_t = tl.load(KEEP_ptr + keep_base + t).to(tl.float32)
            M_prev = M * keep_t

            k_t = tl.load(K_ptr + kv_base + t * D + offs, mask=d_mask, other=0.0).to(tl.float32)
            v_t = tl.load(V_ptr + kv_base + t * D + offs, mask=d_mask, other=0.0).to(tl.float32)
            w_t = tl.load(W_ptr + wg_base + t).to(tl.float32)
            g_t = tl.load(G_ptr + wg_base + t).to(tl.float32)

            pred = tl.sum(M_prev * k_t[None, :], axis=1)
            err = v_t - pred
            M = g_t * M_prev + w_t * (err[:, None] * k_t[None, :])

            tl.store(M_all_ptr + mall_base + t * D * D + mat_offs, M, mask=mat_mask)

        tl.store(M_final_ptr + m_base + mat_offs, M, mask=mat_mask)

    @triton.jit
    def _gated_delta_scan_bwd_kernel(
        M0_ptr, M_all_ptr, K_ptr, V_ptr, W_ptr, G_ptr, KEEP_ptr,
        dM_all_ptr, dM_final_ptr,
        dM0_ptr, dK_ptr, dV_ptr, dW_ptr, dG_ptr,
        H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        offs = tl.arange(0, BLOCK_D)
        d_mask = offs < D
        mat_mask = d_mask[:, None] & d_mask[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        m_base = pid * D * D
        kv_base = pid * L * D
        wg_base = pid * L
        keep_base = b * L
        mall_base = pid * L * D * D

        dM = tl.load(dM_final_ptr + m_base + mat_offs, mask=mat_mask, other=0.0).to(tl.float32)

        for rev in range(L):
            t = L - 1 - rev
            dM_t = tl.load(dM_all_ptr + mall_base + t * D * D + mat_offs, mask=mat_mask, other=0.0).to(tl.float32)
            dM_tot = dM + dM_t

            keep_t = tl.load(KEEP_ptr + keep_base + t).to(tl.float32)
            if t > 0:
                M_raw_prev = tl.load(
                    M_all_ptr + mall_base + (t - 1) * D * D + mat_offs, mask=mat_mask, other=0.0
                ).to(tl.float32)
            else:
                M_raw_prev = tl.load(M0_ptr + m_base + mat_offs, mask=mat_mask, other=0.0).to(tl.float32)
            M_prev = M_raw_prev * keep_t

            k_t = tl.load(K_ptr + kv_base + t * D + offs, mask=d_mask, other=0.0).to(tl.float32)
            v_t = tl.load(V_ptr + kv_base + t * D + offs, mask=d_mask, other=0.0).to(tl.float32)
            w_t = tl.load(W_ptr + wg_base + t).to(tl.float32)
            g_t = tl.load(G_ptr + wg_base + t).to(tl.float32)

            pred = tl.sum(M_prev * k_t[None, :], axis=1)
            err = v_t - pred

            # dG[t] = sum_{i,j} dM_tot * M_prev
            dg_t = tl.sum(dM_tot * M_prev)
            tl.store(dG_ptr + wg_base + t, dg_t)

            # u_t = dM_tot @ k_t
            u_t = tl.sum(dM_tot * k_t[None, :], axis=1)
            dw_t = tl.sum(u_t * err)
            tl.store(dW_ptr + wg_base + t, dw_t)

            d_err = w_t * u_t
            tl.store(dV_ptr + kv_base + t * D + offs, d_err, mask=d_mask)

            dk1 = w_t * tl.sum(dM_tot * err[:, None], axis=0)
            dk2 = tl.sum(M_prev * d_err[:, None], axis=0)
            tl.store(dK_ptr + kv_base + t * D + offs, dk1 - dk2, mask=d_mask)

            dM_prev = g_t * dM_tot - (d_err[:, None] * k_t[None, :])
            dM = dM_prev * keep_t

        tl.store(dM0_ptr + m_base + mat_offs, dM, mask=mat_mask)

    @triton.jit
    def _episodic_readout_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, EW_ptr, BETA_ptr,
        W_out_ptr, Num_out_ptr,
        H: tl.constexpr, L: tl.constexpr, NQ: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_BF16_TC: tl.constexpr = False,
        USE_TF32_TC: tl.constexpr = False,
    ):
        # pid0 indexes (b, h, t) in [0, B*H*L); pid1 indexes query tile in [0, cdiv(NQ, BLOCK_Q))
        pid_bhl = tl.program_id(0)
        pid_q = tl.program_id(1)

        bh = pid_bhl // L
        h = bh % H

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        d_offs = tl.arange(0, BLOCK_D)
        q_mask = q_offs < NQ
        d_mask = d_offs < D

        q_base = pid_bhl * NQ * D
        q_blk = tl.load(
            Q_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_BF16_TC:
            q_dot = q_blk.to(tl.bfloat16)

        beta = tl.load(BETA_ptr + h).to(tl.float32)
        kv_base = bh * M * D
        ew_base = pid_bhl * M

        w_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        num_acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            ew = tl.load(EW_ptr + ew_base + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            # Fast empty-tile skip (huge win early in a run when most of M slots are empty!)
            if tl.max(ew, axis=0) > 0.0:
                k_blk = tl.load(
                    K_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_blk = tl.load(
                    V_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                if USE_BF16_TC:
                    sim = tl.dot(q_dot, tl.trans(k_blk.to(tl.bfloat16)), out_dtype=tl.float32)
                elif USE_TF32_TC:
                    sim = tl.dot(q_blk, tl.trans(k_blk), input_precision="tf32")
                else:
                    sim = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")

                # Strictly FP32 exponentials, weighting, and mass reduction
                z = tl.minimum(tl.maximum(beta * (sim - 1.0), -30.0), 0.0)
                kern = ew[None, :] * tl.exp(z)
                kern = tl.where(m_mask[None, :], kern, 0.0)

                w_acc += tl.sum(kern, axis=1)
                if USE_BF16_TC:
                    num_acc = tl.dot(
                        kern.to(tl.bfloat16), v_blk.to(tl.bfloat16), acc=num_acc, out_dtype=tl.float32
                    )
                elif USE_TF32_TC:
                    num_acc = tl.dot(kern, v_blk, acc=num_acc, input_precision="tf32")
                else:
                    num_acc = tl.dot(kern, v_blk, acc=num_acc, input_precision="ieee")

        tl.store(W_out_ptr + pid_bhl * NQ + q_offs, w_acc, mask=q_mask)
        tl.store(
            Num_out_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            num_acc,
            mask=q_mask[:, None] & d_mask[None, :],
        )

    @triton.jit
    def _episodic_readout_bwd_q_kernel(
        Q_ptr, K_ptr, V_ptr, EW_ptr, BETA_ptr,
        dW_out_ptr, dNum_out_ptr,
        dQ_ptr, dBeta_partial_ptr, dEffW_ptr,
        H: tl.constexpr, L: tl.constexpr, NQ: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
        N_Q_TILES: tl.constexpr = 1,
        COMPUTE_DEW: tl.constexpr = False,
        DEW_ATOMIC: tl.constexpr = False,
        SKIP_ZERO_EW: tl.constexpr = False,
        USE_BF16_TC: tl.constexpr = False,
        USE_TF32_TC: tl.constexpr = False,
    ):
        pid_bhl = tl.program_id(0)
        pid_q = tl.program_id(1)

        bh = pid_bhl // L
        h = bh % H

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        d_offs = tl.arange(0, BLOCK_D)
        q_mask = q_offs < NQ
        d_mask = d_offs < D

        q_base = pid_bhl * NQ * D
        q_blk = tl.load(
            Q_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dw_blk = tl.load(dW_out_ptr + pid_bhl * NQ + q_offs, mask=q_mask, other=0.0).to(tl.float32)
        dnum_blk = tl.load(
            dNum_out_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_BF16_TC:
            q_dot = q_blk.to(tl.bfloat16)
            dnum_dot = dnum_blk.to(tl.bfloat16)

        beta = tl.load(BETA_ptr + h).to(tl.float32)
        kv_base = bh * M * D
        ew_base = pid_bhl * M

        dq_acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
        dbeta_acc = 0.0
        FORCE_ALL_TILES: tl.constexpr = COMPUTE_DEW and (not SKIP_ZERO_EW)

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            m_mask = m_offs < M
            ew = tl.load(EW_ptr + ew_base + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            has_ew = tl.max(ew, axis=0) > 0.0
            if FORCE_ALL_TILES or has_ew:
                k_blk = tl.load(
                    K_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_blk = tl.load(
                    V_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)

                if USE_BF16_TC:
                    k_dot = k_blk.to(tl.bfloat16)
                    v_dot = v_blk.to(tl.bfloat16)
                    sim = tl.dot(q_dot, tl.trans(k_dot), out_dtype=tl.float32)
                    d_kern = dw_blk[:, None] + tl.dot(dnum_dot, tl.trans(v_dot), out_dtype=tl.float32)
                elif USE_TF32_TC:
                    sim = tl.dot(q_blk, tl.trans(k_blk), input_precision="tf32")
                    d_kern = dw_blk[:, None] + tl.dot(dnum_blk, tl.trans(v_blk), input_precision="tf32")
                else:
                    sim = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee")
                    d_kern = dw_blk[:, None] + tl.dot(dnum_blk, tl.trans(v_blk), input_precision="ieee")

                # Strictly FP32 exponentials & gradients
                raw = beta * (sim - 1.0)
                z = tl.minimum(tl.maximum(raw, -30.0), 0.0)
                ez = tl.exp(z)
                valid_qm = q_mask[:, None] & m_mask[None, :]

                # Fused dEffW computation (eliminates _episodic_readout_bwd_m_kernel when need_kv_grad=False!)
                if COMPUTE_DEW:
                    dew_tile = tl.sum(tl.where(valid_qm, d_kern * ez, 0.0), axis=0)
                    if DEW_ATOMIC:
                        tl.atomic_add(dEffW_ptr + ew_base + m_offs, dew_tile, mask=m_mask)
                    else:
                        tl.store(dEffW_ptr + ew_base + m_offs, dew_tile, mask=m_mask)

                if has_ew:
                    kern = ew[None, :] * ez
                    active = (raw > -30.0) & (raw < 0.0)
                    d_z = tl.where(valid_qm & active, d_kern * kern, 0.0)
                    dbeta_acc += tl.sum(d_z * (sim - 1.0))
                    d_sim = d_z * beta
                    if USE_BF16_TC:
                        dq_acc = tl.dot(d_sim.to(tl.bfloat16), k_dot, acc=dq_acc, out_dtype=tl.float32)
                    elif USE_TF32_TC:
                        dq_acc = tl.dot(d_sim, k_blk, acc=dq_acc, input_precision="tf32")
                    else:
                        dq_acc = tl.dot(d_sim, k_blk, acc=dq_acc, input_precision="ieee")
            else:
                if COMPUTE_DEW and (not DEW_ATOMIC):
                    tl.store(dEffW_ptr + ew_base + m_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)

        tl.store(
            dQ_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
            dq_acc,
            mask=q_mask[:, None] & d_mask[None, :],
        )
        # Coalesced per-block store eliminates 2048-way global atomic contention on dBeta[H]
        tl.store(dBeta_partial_ptr + pid_bhl * N_Q_TILES + pid_q, dbeta_acc)

    @triton.jit
    def _episodic_readout_bwd_m_kernel(
        Q_ptr, K_ptr, V_ptr, EW_ptr, BETA_ptr,
        dW_out_ptr, dNum_out_ptr,
        dEffW_ptr, dK_ptr, dV_ptr,
        H: tl.constexpr, L: tl.constexpr, NQ: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_KV_GRAD: tl.constexpr,
        SKIP_ZERO_EW: tl.constexpr,
        USE_BF16_TC: tl.constexpr = False,
        USE_TF32_TC: tl.constexpr = False,
    ):
        pid_bhl = tl.program_id(0)
        pid_m = tl.program_id(1)

        bh = pid_bhl // L
        h = bh % H

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        m_mask = m_offs < M
        d_mask = d_offs < D

        ew_base = pid_bhl * M
        ew = tl.load(EW_ptr + ew_base + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        has_ew = tl.max(ew, axis=0) > 0.0

        # In A10, ew == 0 iff slot is empty / other-run / wrapped (init_w == 0 or alive == 0 -> exact 0 grad!).
        if SKIP_ZERO_EW:
            if not has_ew:
                tl.store(dEffW_ptr + ew_base + m_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
                return

        kv_base = bh * M * D
        k_blk = tl.load(
            K_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            V_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_BF16_TC:
            k_dot = k_blk.to(tl.bfloat16)
            v_dot = v_blk.to(tl.bfloat16)
        beta = tl.load(BETA_ptr + h).to(tl.float32)

        dew_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dk_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        q_base = pid_bhl * NQ * D

        for q0 in range(0, NQ, BLOCK_Q):
            q_offs = q0 + tl.arange(0, BLOCK_Q)
            q_mask = q_offs < NQ
            q_blk = tl.load(
                Q_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dw_blk = tl.load(dW_out_ptr + pid_bhl * NQ + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            dnum_blk = tl.load(
                dNum_out_ptr + q_base + q_offs[:, None] * D + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            if USE_BF16_TC:
                q_dot = q_blk.to(tl.bfloat16)
                dnum_dot = dnum_blk.to(tl.bfloat16)
                sim = tl.dot(k_dot, tl.trans(q_dot), out_dtype=tl.float32)
                d_kern = dw_blk[None, :] + tl.dot(v_dot, tl.trans(dnum_dot), out_dtype=tl.float32)
            elif USE_TF32_TC:
                sim = tl.dot(k_blk, tl.trans(q_blk), input_precision="tf32")
                d_kern = dw_blk[None, :] + tl.dot(v_blk, tl.trans(dnum_blk), input_precision="tf32")
            else:
                sim = tl.dot(k_blk, tl.trans(q_blk), input_precision="ieee")
                d_kern = dw_blk[None, :] + tl.dot(v_blk, tl.trans(dnum_blk), input_precision="ieee")

            raw = beta * (sim - 1.0)
            z = tl.minimum(tl.maximum(raw, -30.0), 0.0)
            ez = tl.exp(z)
            valid_mq = m_mask[:, None] & q_mask[None, :]

            d_kern = tl.where(valid_mq, d_kern, 0.0)
            dew_acc += tl.sum(d_kern * ez, axis=1)

            if NEED_KV_GRAD:
                if has_ew:
                    kern = ew[:, None] * ez
                    kern = tl.where(valid_mq, kern, 0.0)
                    active = (raw > -30.0) & (raw < 0.0)
                    d_sim = tl.where(active, d_kern * kern * beta, 0.0)
                    if USE_BF16_TC:
                        dk_acc = tl.dot(d_sim.to(tl.bfloat16), q_dot, acc=dk_acc, out_dtype=tl.float32)
                        dv_acc = tl.dot(kern.to(tl.bfloat16), dnum_dot, acc=dv_acc, out_dtype=tl.float32)
                    elif USE_TF32_TC:
                        dk_acc = tl.dot(d_sim, q_blk, acc=dk_acc, input_precision="tf32")
                        dv_acc = tl.dot(kern, dnum_blk, acc=dv_acc, input_precision="tf32")
                    else:
                        dk_acc = tl.dot(d_sim, q_blk, acc=dk_acc, input_precision="ieee")
                        dv_acc = tl.dot(kern, dnum_blk, acc=dv_acc, input_precision="ieee")

        tl.store(dEffW_ptr + ew_base + m_offs, dew_acc, mask=m_mask)
        if NEED_KV_GRAD:
            if has_ew:
                tl.atomic_add(
                    dK_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    dk_acc,
                    mask=m_mask[:, None] & d_mask[None, :],
                )
                tl.atomic_add(
                    dV_ptr + kv_base + m_offs[:, None] * D + d_offs[None, :],
                    dv_acc,
                    mask=m_mask[:, None] & d_mask[None, :],
                )


# =============================================================================
# 3. Registered PyTorch Custom Operators (`torch.library.custom_op`)
# =============================================================================


@torch.library.custom_op("a10_spire::gated_delta_scan", mutates_args=())
def gated_delta_scan_op(
    M0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Registered PyTorch custom op for System 2 Gershgorin write-gated delta scan."""
    M0c = M0.contiguous()
    Kc = K.contiguous()
    Vc = V.contiguous()
    Wc = W.contiguous()
    Gc = G.contiguous()
    KEEPc = KEEP.contiguous()

    if _use_triton_for(Kc, max_d=64):
        B, H, L, D = Kc.shape
        BLOCK_D = max(16, _next_pow2(D))
        M_all = torch.empty((B, H, L, D, D), dtype=torch.float32, device=Kc.device)
        M_final = torch.empty((B, H, D, D), dtype=torch.float32, device=Kc.device)
        _gated_delta_scan_fwd_kernel[(B * H,)](
            M0c, Kc, Vc, Wc, Gc, KEEPc, M_all, M_final,
            H=H, L=L, D=D, BLOCK_D=BLOCK_D,
        )
        return M_all, M_final

    return gated_delta_scan_ref(M0c, Kc, Vc, Wc, Gc, KEEPc)


@gated_delta_scan_op.register_fake
def _gated_delta_scan_fake(
    M0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, L, D = K.shape
    return (
        torch.empty((B, H, L, D, D), dtype=M0.dtype, device=M0.device),
        torch.empty((B, H, D, D), dtype=M0.dtype, device=M0.device),
    )


@torch.library.custom_op("a10_spire::gated_delta_scan_bwd", mutates_args=())
def gated_delta_scan_bwd_op(
    M0: torch.Tensor,
    M_all: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
    dM_all: torch.Tensor,
    dM_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M0c = M0.contiguous()
    Mallc = M_all.contiguous()
    Kc = K.contiguous()
    Vc = V.contiguous()
    Wc = W.contiguous()
    Gc = G.contiguous()
    KEEPc = KEEP.contiguous()
    dMallc = dM_all.contiguous()
    dMfc = dM_final.contiguous()

    if _use_triton_for(Kc, max_d=64):
        B, H, L, D = Kc.shape
        BLOCK_D = max(16, _next_pow2(D))
        dM0 = torch.empty_like(M0c)
        dK = torch.empty_like(Kc)
        dV = torch.empty_like(Vc)
        dW = torch.empty_like(Wc)
        dG = torch.empty_like(Gc)
        _gated_delta_scan_bwd_kernel[(B * H,)](
            M0c, Mallc, Kc, Vc, Wc, Gc, KEEPc, dMallc, dMfc,
            dM0, dK, dV, dW, dG,
            H=H, L=L, D=D, BLOCK_D=BLOCK_D,
        )
        return dM0, dK, dV, dW, dG

    return _gated_delta_scan_bwd_ref(M0c, Mallc, Kc, Vc, Wc, Gc, KEEPc, dMallc, dMfc)


@gated_delta_scan_bwd_op.register_fake
def _gated_delta_scan_bwd_fake(
    M0: torch.Tensor,
    M_all: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
    dM_all: torch.Tensor,
    dM_final: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(M0),
        torch.empty_like(K),
        torch.empty_like(V),
        torch.empty_like(W),
        torch.empty_like(G),
    )


def _setup_delta_context(ctx: Any, inputs: tuple[torch.Tensor, ...], output: tuple[torch.Tensor, ...]) -> None:
    M0, K, V, W, G, KEEP = inputs
    M_all, _M_final = output
    ctx.save_for_backward(M0, M_all, K, V, W, G, KEEP)


def _delta_backward(ctx: Any, dM_all: torch.Tensor | None, dM_final: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    M0, M_all, K, V, W, G, KEEP = ctx.saved_tensors
    if dM_all is None:
        dM_all = torch.zeros_like(M_all)
    if dM_final is None:
        dM_final = torch.zeros_like(M0)
    dM0, dK, dV, dW, dG = gated_delta_scan_bwd_op(M0, M_all, K, V, W, G, KEEP, dM_all, dM_final)
    return dM0, dK, dV, dW, dG, None


gated_delta_scan_op.register_autograd(_delta_backward, setup_context=_setup_delta_context)


# --- Operator 2: System 3 Flash-Style Tiled Episodic Bank Readout ---


@torch.library.custom_op("a10_spire::episodic_bank_readout", mutates_args=())
def episodic_bank_readout_op(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    skip_zero_ew: bool = False,
    precision: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Registered PyTorch custom op for System 3 tiled episodic memory readout."""
    Qc = Q.contiguous()
    Kc = K_bank.contiguous()
    Vc = V_bank.contiguous()
    EWc = EFF_W.contiguous()
    Bc = BETA.contiguous()

    if _use_triton_for(Qc, max_d=64):
        B, H, L, NQ, D = Qc.shape
        M = Kc.shape[2]
        BLOCK_D = max(16, _next_pow2(D))
        BLOCK_Q = _select_episodic_block_q(NQ, BLOCK_D)
        BLOCK_M = 64
        prec = resolve_episodic_precision(Qc, BLOCK_Q, BLOCK_M, BLOCK_D, precision)
        use_bf16_tc = prec == "bf16"
        use_tf32_tc = prec == "tf32"
        num_warps, num_stages = _episodic_launch_cfg(
            BLOCK_Q, BLOCK_M, BLOCK_D, use_bf16_tc, is_bwd=False
        )
        W_out = torch.empty((B, H, L, NQ), dtype=torch.float32, device=Qc.device)
        Num_out = torch.empty((B, H, L, NQ, D), dtype=torch.float32, device=Qc.device)
        grid = (B * H * L, triton.cdiv(NQ, BLOCK_Q))
        _episodic_readout_fwd_kernel[grid](
            Qc, Kc, Vc, EWc, Bc, W_out, Num_out,
            H=H, L=L, NQ=NQ, M=M, D=D,
            BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
            USE_BF16_TC=use_bf16_tc,
            USE_TF32_TC=use_tf32_tc,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return W_out, Num_out

    return episodic_bank_readout_ref(Qc, Kc, Vc, EWc, Bc)


@episodic_bank_readout_op.register_fake
def _episodic_bank_readout_fake(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    skip_zero_ew: bool = False,
    precision: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, L, NQ, D = Q.shape
    return (
        torch.empty((B, H, L, NQ), dtype=Q.dtype, device=Q.device),
        torch.empty((B, H, L, NQ, D), dtype=Q.dtype, device=Q.device),
    )


@torch.library.custom_op("a10_spire::episodic_bank_readout_bwd", mutates_args=())
def episodic_bank_readout_bwd_op(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    dW_out: torch.Tensor,
    dNum_out: torch.Tensor,
    need_kv_grad: bool,
    skip_zero_ew: bool = False,
    precision: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Qc = Q.contiguous()
    Kc = K_bank.contiguous()
    Vc = V_bank.contiguous()
    EWc = EFF_W.contiguous()
    Bc = BETA.contiguous()
    dWc = dW_out.contiguous()
    dNc = dNum_out.contiguous()

    if _use_triton_for(Qc, max_d=64):
        B, H, L, NQ, D = Qc.shape
        M = Kc.shape[2]
        BLOCK_D = max(16, _next_pow2(D))
        BLOCK_Q = _select_episodic_block_q(NQ, BLOCK_D)
        BLOCK_M = 64
        n_q_tiles = triton.cdiv(NQ, BLOCK_Q)
        prec = resolve_episodic_precision(Qc, BLOCK_Q, BLOCK_M, BLOCK_D, precision)
        use_bf16_tc = prec == "bf16"
        use_tf32_tc = prec == "tf32"
        num_warps, num_stages = _episodic_launch_cfg(
            BLOCK_Q, BLOCK_M, BLOCK_D, use_bf16_tc, is_bwd=True
        )

        dQ = torch.empty_like(Qc)
        dBeta_partial = torch.empty((B, H, L, n_q_tiles), dtype=torch.float32, device=Qc.device)
        fuse_dew = not need_kv_grad
        dew_atomic = fuse_dew and (n_q_tiles > 1)
        dEffW = torch.zeros_like(EWc) if dew_atomic else torch.empty_like(EWc)
        dK = torch.zeros_like(Kc) if need_kv_grad else torch.empty((1,), dtype=torch.float32, device=Qc.device)
        dV = torch.zeros_like(Vc) if need_kv_grad else torch.empty((1,), dtype=torch.float32, device=Qc.device)

        grid_q = (B * H * L, n_q_tiles)
        _episodic_readout_bwd_q_kernel[grid_q](
            Qc, Kc, Vc, EWc, Bc, dWc, dNc, dQ, dBeta_partial, dEffW,
            H=H, L=L, NQ=NQ, M=M, D=D,
            BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
            N_Q_TILES=n_q_tiles,
            COMPUTE_DEW=fuse_dew,
            DEW_ATOMIC=dew_atomic,
            SKIP_ZERO_EW=skip_zero_ew,
            USE_BF16_TC=use_bf16_tc,
            USE_TF32_TC=use_tf32_tc,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        dBeta = dBeta_partial.sum(dim=(0, 2, 3))

        if need_kv_grad:
            grid_m = (B * H * L, triton.cdiv(M, BLOCK_M))
            _episodic_readout_bwd_m_kernel[grid_m](
                Qc, Kc, Vc, EWc, Bc, dWc, dNc, dEffW, dK, dV,
                H=H, L=L, NQ=NQ, M=M, D=D,
                BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
                NEED_KV_GRAD=True,
                SKIP_ZERO_EW=skip_zero_ew,
                USE_BF16_TC=use_bf16_tc,
                USE_TF32_TC=use_tf32_tc,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return dQ, dK, dV, dEffW, dBeta

    return _episodic_bank_readout_bwd_ref(Qc, Kc, Vc, EWc, Bc, dWc, dNc)


@episodic_bank_readout_bwd_op.register_fake
def _episodic_bank_readout_bwd_fake(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    dW_out: torch.Tensor,
    dNum_out: torch.Tensor,
    need_kv_grad: bool,
    skip_zero_ew: bool = False,
    precision: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(Q),
        torch.empty_like(K_bank) if need_kv_grad else torch.empty((1,), dtype=Q.dtype, device=Q.device),
        torch.empty_like(V_bank) if need_kv_grad else torch.empty((1,), dtype=Q.dtype, device=Q.device),
        torch.empty_like(EFF_W),
        torch.empty_like(BETA),
    )


def _setup_epi_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    Q, K_bank, V_bank, EFF_W, BETA, skip_zero_ew, precision = inputs
    ctx.save_for_backward(Q, K_bank, V_bank, EFF_W, BETA)
    ctx.skip_zero_ew = bool(skip_zero_ew)
    ctx.precision = str(precision)


def _epi_backward(ctx: Any, dW_out: torch.Tensor | None, dNum_out: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    Q, K_bank, V_bank, EFF_W, BETA = ctx.saved_tensors
    if dW_out is None:
        dW_out = torch.zeros(Q.shape[:-1], dtype=Q.dtype, device=Q.device)
    if dNum_out is None:
        dNum_out = torch.zeros_like(Q)
    need_kv = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
    dQ, dK, dV, dEffW, dBeta = episodic_bank_readout_bwd_op(
        Q, K_bank, V_bank, EFF_W, BETA, dW_out, dNum_out, need_kv, ctx.skip_zero_ew, ctx.precision
    )
    return (
        dQ if ctx.needs_input_grad[0] else None,
        dK if ctx.needs_input_grad[1] else None,
        dV if ctx.needs_input_grad[2] else None,
        dEffW if ctx.needs_input_grad[3] else None,
        dBeta if ctx.needs_input_grad[4] else None,
        None,
        None,
    )


episodic_bank_readout_op.register_autograd(_epi_backward, setup_context=_setup_epi_context)


# =============================================================================
# 4. Clean Python Wrappers
# =============================================================================


def gated_delta_scan(
    M0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    W: torch.Tensor,
    G: torch.Tensor,
    KEEP: torch.Tensor,
    *,
    use_custom_op: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """System 2 Write-Gated Gershgorin Delta Recurrence (`a10_spire::gated_delta_scan`)."""
    if use_custom_op:
        return gated_delta_scan_op(M0, K, V, W, G, KEEP)
    return gated_delta_scan_ref(M0, K, V, W, G, KEEP)


def episodic_bank_readout(
    Q: torch.Tensor,
    K_bank: torch.Tensor,
    V_bank: torch.Tensor,
    EFF_W: torch.Tensor,
    BETA: torch.Tensor,
    *,
    use_custom_op: bool = True,
    skip_zero_ew: bool = False,
    precision: str = "auto",
    use_bf16_tc: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """System 3 Flash-Style Tiled Content-Overwrite Episodic Readout (`a10_spire::episodic_bank_readout`)."""
    prec = precision.strip().lower()
    if use_bf16_tc is not None:
        implied = "bf16" if use_bf16_tc else "ieee"
        if prec != "auto" and prec != implied:
            raise ValueError(
                f"Conflicting precision={precision!r} and use_bf16_tc={use_bf16_tc!r}"
            )
        prec = implied
    if prec not in _VALID_EPI_PRECISIONS:
        raise ValueError(
            f"Unsupported episodic precision {precision!r}; expected one of {_VALID_EPI_PRECISIONS}"
        )
    if use_custom_op:
        return episodic_bank_readout_op(Q, K_bank, V_bank, EFF_W, BETA, skip_zero_ew, prec)
    return episodic_bank_readout_ref(Q, K_bank, V_bank, EFF_W, BETA)
