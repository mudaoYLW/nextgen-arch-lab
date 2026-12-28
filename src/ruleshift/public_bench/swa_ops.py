"""True O(T * W * D) FLOPs & O(T * D) Memory Flash Sliding-Window Attention (Triton).

Eliminates the hidden O(T^2) `bool[T, T]` attention mask allocation in `GatedCausalAttention`
during long-sequence training (`T >> W`) while using native FP16/BF16 Tensor Cores on CUDA
(and exact PyTorch masked SDPA fallback on CPU or unsupported head dims).

Window definition (matching `GatedCausalAttention` exactly):
    query position `i` attends to key position `j` iff `0 <= i - j < window_size`.
"""

from __future__ import annotations

import math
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


def ref_sliding_window_attn(
    q: torch.Tensor,  # [B, H, T, D]
    k: torch.Tensor,  # [B, H, T, D]
    v: torch.Tensor,  # [B, H, T, D]
    window_size: int,
) -> torch.Tensor:
    """Exact PyTorch reference for causal sliding-window attention (0 <= i - j < window_size)."""
    T = q.shape[2]
    if T <= window_size:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    idx = torch.arange(T, device=q.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    attn_mask = (diff >= 0) & (diff < int(window_size))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


if HAS_TRITON:

    @triton.jit
    def _swa_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, LSE_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_lb, stride_lt,
        T,
        sm_scale,
        W: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP32: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_m = tl.program_id(1)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < T

        q_i = tl.load(
            Q_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        k_min = q_start - W + 1
        k_min = tl.where(k_min > 0, k_min, 0)
        n_block_start = (k_min // BLOCK_N) * BLOCK_N
        n_block_end = q_start + BLOCK_M
        n_block_end = tl.where(n_block_end < T, n_block_end, T)

        for n_start in range(n_block_start, n_block_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_j = tl.load(
                K_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v_j = tl.load(
                V_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_n[:, None],
                other=0.0,
            )

            if IS_FP32:
                qk = tl.dot(q_i, tl.trans(k_j), input_precision=DOT_PREC) * sm_scale
            else:
                qk = tl.dot(q_i, tl.trans(k_j)) * sm_scale

            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < W) & mask_m[:, None] & mask_n[None, :]
            qk = tl.where(valid, qk, -float("inf"))

            tile_max = tl.max(qk, axis=1)
            has_any = tile_max > -1.0e30
            m_new = tl.where(has_any, tl.maximum(m_i, tile_max), m_i)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            alpha = tl.where((m_i > -1.0e30) & has_any, tl.exp(m_i - m_safe), 1.0)
            p = tl.where(valid, tl.exp(tl.where(valid, qk - m_safe[:, None], -1.0e9)), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            if IS_FP32:
                acc = acc * alpha[:, None] + tl.dot(p, v_j, input_precision=DOT_PREC)
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v_j.dtype), v_j)
            m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / l_safe[:, None]
        lse = tl.where(m_i > -1.0e30, m_i + tl.log(l_safe), 0.0)

        tl.store(
            O_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            out.to(O_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(LSE_ptr + bh * stride_lb + offs_m * stride_lt, lse, mask=mask_m)

    @triton.jit
    def _swa_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, LSE_ptr, Delta_ptr, dQ_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_lb, stride_lt,
        T,
        sm_scale,
        W: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP32: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_m = tl.program_id(1)

        q_start = pid_m * BLOCK_M
        offs_m = q_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < T

        q_i = tl.load(
            Q_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        do_i = tl.load(
            dO_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_i = tl.load(LSE_ptr + bh * stride_lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta_i = tl.load(Delta_ptr + bh * stride_lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        k_min = q_start - W + 1
        k_min = tl.where(k_min > 0, k_min, 0)
        n_block_start = (k_min // BLOCK_N) * BLOCK_N
        n_block_end = q_start + BLOCK_M
        n_block_end = tl.where(n_block_end < T, n_block_end, T)

        for n_start in range(n_block_start, n_block_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_j = tl.load(
                K_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v_j = tl.load(
                V_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_n[:, None],
                other=0.0,
            )

            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < W) & mask_m[:, None] & mask_n[None, :]

            if IS_FP32:
                qk = tl.dot(q_i, tl.trans(k_j), input_precision=DOT_PREC) * sm_scale
                dp = tl.dot(do_i, tl.trans(v_j), input_precision=DOT_PREC)
            else:
                qk = tl.dot(q_i, tl.trans(k_j)) * sm_scale
                dp = tl.dot(do_i, tl.trans(v_j))

            p = tl.where(valid, tl.exp(tl.where(valid, qk - lse_i[:, None], -1.0e9)), 0.0)
            ds = p * (dp - delta_i[:, None]) * sm_scale

            if IS_FP32:
                dq += tl.dot(ds, k_j, input_precision=DOT_PREC)
            else:
                dq += tl.dot(ds.to(k_j.dtype), k_j)

        tl.store(
            dQ_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            dq.to(dQ_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _swa_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, LSE_ptr, Delta_ptr, dK_ptr, dV_ptr,
        stride_qb, stride_qt, stride_qd,
        stride_lb, stride_lt,
        T,
        sm_scale,
        W: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP32: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_n = tl.program_id(1)

        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        mask_n = offs_n < T

        k_j = tl.load(
            K_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_n[:, None],
            other=0.0,
        )
        v_j = tl.load(
            V_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_n[:, None],
            other=0.0,
        )

        dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)

        m_block_start = (n_start // BLOCK_M) * BLOCK_M
        m_block_end = n_start + BLOCK_N + W - 1
        m_block_end = tl.where(m_block_end < T, m_block_end, T)

        for m_start in range(m_block_start, m_block_end, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < T
            q_i = tl.load(
                Q_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None],
                other=0.0,
            )
            do_i = tl.load(
                dO_ptr + bh * stride_qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None],
                other=0.0,
            )
            lse_i = tl.load(LSE_ptr + bh * stride_lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
            delta_i = tl.load(Delta_ptr + bh * stride_lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < W) & mask_m[:, None] & mask_n[None, :]

            if IS_FP32:
                qk = tl.dot(q_i, tl.trans(k_j), input_precision=DOT_PREC) * sm_scale
                dp = tl.dot(do_i, tl.trans(v_j), input_precision=DOT_PREC)
            else:
                qk = tl.dot(q_i, tl.trans(k_j)) * sm_scale
                dp = tl.dot(do_i, tl.trans(v_j))

            p = tl.where(valid, tl.exp(tl.where(valid, qk - lse_i[:, None], -1.0e9)), 0.0)
            ds = p * (dp - delta_i[:, None]) * sm_scale

            if IS_FP32:
                dv += tl.dot(tl.trans(p), do_i, input_precision=DOT_PREC)
                dk += tl.dot(tl.trans(ds), q_i, input_precision=DOT_PREC)
            else:
                dv += tl.dot(tl.trans(p.to(do_i.dtype)), do_i)
                dk += tl.dot(tl.trans(ds.to(q_i.dtype)), q_i)

        tl.store(
            dK_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            dk.to(dK_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dV_ptr + bh * stride_qb + offs_n[:, None] * stride_qt + offs_d[None, :] * stride_qd,
            dv.to(dV_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )


class _FusedSlidingWindowAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window_size: int,
        dot_prec: str,
        block_m: int,
        block_n: int,
    ) -> torch.Tensor:
        B, H, T, D = q.shape
        BH = B * H
        W = int(window_size)
        sm_scale = 1.0 / math.sqrt(float(D))
        is_fp32 = q.dtype == torch.float32

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        out = torch.empty_like(q_c)
        lse = torch.empty((B, H, T), dtype=torch.float32, device=q.device)

        q_bh = q_c.view(BH, T, D)
        k_bh = k_c.view(BH, T, D)
        v_bh = v_c.view(BH, T, D)
        o_bh = out.view(BH, T, D)
        lse_bh = lse.view(BH, T)

        grid = (BH, triton.cdiv(T, block_m))
        _swa_fwd_kernel[grid](
            q_bh, k_bh, v_bh, o_bh, lse_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            lse_bh.stride(0), lse_bh.stride(1),
            T=T, sm_scale=sm_scale, W=W, D=D,
            BLOCK_M=block_m, BLOCK_N=block_n,
            IS_FP32=is_fp32, DOT_PREC=dot_prec,
            num_warps=4,
            num_stages=2,
        )

        ctx.save_for_backward(q_c, k_c, v_c, out, lse)
        ctx.window_size = W
        ctx.sm_scale = sm_scale
        ctx.dot_prec = dot_prec
        ctx.block_m = block_m
        ctx.block_n = block_n
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        q_c, k_c, v_c, out, lse = ctx.saved_tensors
        B, H, T, D = q_c.shape
        BH = B * H
        W = ctx.window_size
        sm_scale = ctx.sm_scale
        dot_prec = ctx.dot_prec
        block_m = ctx.block_m
        block_n = ctx.block_n
        is_fp32 = q_c.dtype == torch.float32

        do_c = d_out.contiguous().to(q_c.dtype)
        delta = (do_c.float() * out.float()).sum(dim=-1).contiguous()
        d_q = torch.empty_like(q_c)
        d_k = torch.empty_like(k_c)
        d_v = torch.empty_like(v_c)

        q_bh = q_c.view(BH, T, D)
        k_bh = k_c.view(BH, T, D)
        v_bh = v_c.view(BH, T, D)
        do_bh = do_c.view(BH, T, D)
        lse_bh = lse.view(BH, T)
        delta_bh = delta.view(BH, T)
        dq_bh = d_q.view(BH, T, D)
        dk_bh = d_k.view(BH, T, D)
        dv_bh = d_v.view(BH, T, D)

        _swa_bwd_dq_kernel[(BH, triton.cdiv(T, block_m))](
            q_bh, k_bh, v_bh, do_bh, lse_bh, delta_bh, dq_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            lse_bh.stride(0), lse_bh.stride(1),
            T=T, sm_scale=sm_scale, W=W, D=D,
            BLOCK_M=block_m, BLOCK_N=block_n,
            IS_FP32=is_fp32, DOT_PREC=dot_prec,
            num_warps=4,
            num_stages=2,
        )
        _swa_bwd_dkv_kernel[(BH, triton.cdiv(T, block_n))](
            q_bh, k_bh, v_bh, do_bh, lse_bh, delta_bh, dk_bh, dv_bh,
            q_bh.stride(0), q_bh.stride(1), q_bh.stride(2),
            lse_bh.stride(0), lse_bh.stride(1),
            T=T, sm_scale=sm_scale, W=W, D=D,
            BLOCK_M=block_m, BLOCK_N=block_n,
            IS_FP32=is_fp32, DOT_PREC=dot_prec,
            num_warps=4,
            num_stages=2,
        )
        return d_q, d_k, d_v, None, None, None, None


def _is_power_of_two(n: int) -> bool:
    return n >= 16 and (n & (n - 1)) == 0


def _select_swa_tiles(major: int, dtype: torch.dtype, head_dim: int, window_size: int) -> tuple[int, int]:
    """Use 64x64 Tensor Core tiles on Ampere/Hopper (`sm_80+`) for FP16/BF16 with `D <= 64, W >= 64`; else 32x32."""
    if major >= 8 and dtype in (torch.float16, torch.bfloat16) and head_dim <= 64 and window_size >= 64:
        return 64, 64
    return 32, 32


@torch.compiler.disable
def fused_sliding_window_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int,
    *,
    allow_tf32: bool | None = None,
) -> torch.Tensor:
    """True O(T * W * D) Flash Sliding-Window Attention on CUDA (zero [T, T] mask; exact PyTorch fallback on CPU)."""
    _, _, T, D = q.shape
    W = int(window_size)
    if q.is_cuda and torch.is_autocast_enabled("cuda"):
        work_dt = torch.get_autocast_dtype("cuda")
    else:
        work_dt = torch.promote_types(torch.promote_types(q.dtype, k.dtype), v.dtype)
    if q.dtype != work_dt:
        q = q.to(work_dt)
    if k.dtype != work_dt:
        k = k.to(work_dt)
    if v.dtype != work_dt:
        v = v.to(work_dt)
    if T <= W:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if (
        HAS_TRITON
        and q.is_cuda
        and _is_power_of_two(D)
        and D <= 128
        and W >= 1
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        major, _ = torch.cuda.get_device_capability(q.device)
        tf32_on = bool(torch.backends.cuda.matmul.allow_tf32) if allow_tf32 is None else bool(allow_tf32)
        dot_prec = "tf32" if (tf32_on and major >= 8) else "ieee"
        block_m, block_n = _select_swa_tiles(major, q.dtype, D, W)
        return _FusedSlidingWindowAttnFn.apply(q, k, v, W, dot_prec, block_m, block_n)
    return ref_sliding_window_attn(q, k, v, W)
