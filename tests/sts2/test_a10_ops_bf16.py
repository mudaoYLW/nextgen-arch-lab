"""Verification & Offline PTX / Interpreter Tests for A10 BF16/TF32 Tensor-Core Episodic Ops.

Verifies:
  1. `resolve_episodic_precision` auto-dispatch policy across `sm_75` (T4), `sm_80` (A100),
     `sm_86` (RTX 3060), `sm_89` (L4), `allow_tf32`, CUDA autocast, `A10_EPI_PRECISION` env var,
     tile-size safety gates (`< 16`), `float64`, and CPU fallback.
  2. `_select_episodic_block_q` & `_episodic_launch_cfg` adaptive `OPT_BUCKETS` tiling (`16/32/64`)
     and Turing `sm_75` 48KB/64KB shared-memory safety cap when `BLOCK_D >= 64`.
  3. `FakeTensorMode` (`register_fake`) and autograd compatibility (`precision` & `use_bf16_tc` args,
     plus exact `float64 gradcheck` safety).
  4. Offline CUDA PTX compilation via `triton.compile(ASTSource(...))` for ALL 3 episodic kernels
     (`_episodic_readout_fwd_kernel`, `_episodic_readout_bwd_q_kernel`, `_episodic_readout_bwd_m_kernel`)
     across `sm_75` (`ieee`), `sm_80`, `sm_86` (RTX 3060), and `sm_89` (L4) for `ieee`, `tf32`, and
     `bf16` modes — asserting real `mma.sync.aligned.m16n8k16...bf16` and `mma.sync...tf32` PTX!
  5. Isolated `TRITON_INTERPRET=1` execution of ALL 3 Triton kernels measuring exact numerical error
     of `ieee`, `tf32`, and `bf16` against `episodic_bank_readout_ref` and
     `_episodic_bank_readout_bwd_ref` (forward + ALL 5 gradients `dQ, dK, dV, dEffW, dBeta`),
     including fused `bwd_q + dEffW` (both single-tile direct store & multi-tile atomic accumulate),
     `skip_zero_ew=True` empty-tile skip, and all-empty bank edge case.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("STS2_GAME_VERSION", "v0.111.0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_ROOT = Path(__file__).resolve().parents[1]
_MENTOR_PY = _ROOT.parent / "spire-mentor" / "sts2-pycli" / "python"
_LV7_DIR = _ROOT / "src"
for _p in (str(_MENTOR_PY), str(_LV7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ruleshift.sts2.ops import (
    HAS_TRITON,
    _episodic_launch_cfg,
    _select_episodic_block_q,
    episodic_bank_readout,
    episodic_bank_readout_bwd_op,
    episodic_bank_readout_op,
    episodic_bank_readout_ref,
    resolve_episodic_precision,
)


# =============================================================================
# 1. Precision Auto-Dispatch & Tile/Launch Config Unit Tests
# =============================================================================


def test_resolve_episodic_precision_dispatch_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("A10_EPI_PRECISION", raising=False)
    x_f32 = torch.empty((1, 3, 2, 18, 32), dtype=torch.float32)
    x_f64 = torch.empty((1, 3, 2, 18, 32), dtype=torch.float64)

    # CPU tensor without explicit capability always stays ieee
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "auto", allow_tf32=True) == "ieee"
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "bf16") == "ieee"

    # Turing T4 (sm_75) NEVER enables bf16/tf32 Tensor Core MMA
    for prec in ("auto", "ieee", "tf32", "bf16"):
        assert (
            resolve_episodic_precision(
                x_f32, 32, 64, 32, prec,
                device_capability=(7, 5), allow_tf32=True, autocast_enabled=True,
            )
            == "ieee"
        )

    # Ampere/Ada (sm_80, sm_86 RTX 3060, sm_89 L4) dispatch rules
    for cap in ((8, 0), (8, 6), (8, 9)):
        # Trainer fast-math (`allow_tf32=True`) with autocast disabled inside TriMemoryRunLayer -> bf16 TC!
        assert (
            resolve_episodic_precision(
                x_f32, 32, 64, 32, "auto",
                device_capability=cap, allow_tf32=True, autocast_enabled=False,
            )
            == "bf16"
        )
        # CUDA autocast active -> bf16 TC!
        assert (
            resolve_episodic_precision(
                x_f32, 32, 64, 32, "auto",
                device_capability=cap, allow_tf32=False, autocast_enabled=True,
            )
            == "bf16"
        )
        # Strict FP32 default (`allow_tf32=False, autocast=False`, e.g. bench_ops exactness check) -> ieee!
        assert (
            resolve_episodic_precision(
                x_f32, 32, 64, 32, "auto",
                device_capability=cap, allow_tf32=False, autocast_enabled=False,
            )
            == "ieee"
        )
        # Explicit precision overrides
        assert resolve_episodic_precision(x_f32, 32, 64, 32, "ieee", device_capability=cap, allow_tf32=True) == "ieee"
        assert resolve_episodic_precision(x_f32, 32, 64, 32, "tf32", device_capability=cap, allow_tf32=False) == "tf32"
        assert resolve_episodic_precision(x_f32, 32, 64, 32, "bf16", device_capability=cap, allow_tf32=False) == "bf16"

    # Safety gates: float64 or any tile dim < 16 MUST fall back to ieee
    assert resolve_episodic_precision(x_f64, 32, 64, 32, "bf16", device_capability=(8, 9), allow_tf32=True) == "ieee"
    assert resolve_episodic_precision(x_f32, 8, 64, 32, "bf16", device_capability=(8, 9), allow_tf32=True) == "ieee"
    assert resolve_episodic_precision(x_f32, 32, 8, 32, "bf16", device_capability=(8, 9), allow_tf32=True) == "ieee"
    assert resolve_episodic_precision(x_f32, 32, 64, 8, "bf16", device_capability=(8, 9), allow_tf32=True) == "ieee"

    # Env var `A10_EPI_PRECISION` controls `"auto"` mode, while explicit `precision` still wins
    monkeypatch.setenv("A10_EPI_PRECISION", "tf32")
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "auto", device_capability=(8, 9), allow_tf32=False) == "tf32"
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "bf16", device_capability=(8, 9), allow_tf32=False) == "bf16"
    monkeypatch.setenv("A10_EPI_PRECISION", "ieee")
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "auto", device_capability=(8, 9), allow_tf32=True) == "ieee"
    monkeypatch.setenv("A10_EPI_PRECISION", "bf16")
    assert resolve_episodic_precision(x_f32, 32, 64, 32, "auto", device_capability=(8, 6), allow_tf32=False) == "bf16"

    # Validation errors
    with pytest.raises(ValueError):
        resolve_episodic_precision(x_f32, 32, 64, 32, "fp8", device_capability=(8, 9))
    monkeypatch.setenv("A10_EPI_PRECISION", "invalid")
    with pytest.raises(ValueError):
        resolve_episodic_precision(x_f32, 32, 64, 32, "auto", device_capability=(8, 9))


def test_select_block_q_and_launch_cfg() -> None:
    # Standard D=32 (`BLOCK_D=32`): covers OPT_BUCKETS (8, 16, 32, 64) -> NQ = (9, 17, 33, 65)
    assert _select_episodic_block_q(9, 32) == 16
    assert _select_episodic_block_q(16, 32) == 16
    assert _select_episodic_block_q(17, 32) == 32
    assert _select_episodic_block_q(32, 32) == 32
    assert _select_episodic_block_q(33, 32) == 64
    assert _select_episodic_block_q(65, 32) == 64

    # Large D=64 (`BLOCK_D=64`): caps BLOCK_Q at 32 so sm_75 stays well under 64KB SRAM
    assert _select_episodic_block_q(9, 64) == 16
    assert _select_episodic_block_q(33, 64) == 32
    assert _select_episodic_block_q(65, 64) == 32

    for bq in (16, 32, 64):
        for bd in (16, 32, 64):
            for ubf16 in (False, True):
                for is_bwd in (False, True):
                    nw, ns = _episodic_launch_cfg(bq, 64, bd, ubf16, is_bwd=is_bwd)
                    assert nw in (4, 8)
                    assert ns >= 2


def test_episodic_custom_op_fake_tensor_and_autograd_precision_arg() -> None:
    B, H, L, NQ, M, D = 2, 2, 3, 5, 8, 4
    with FakeTensorMode():
        fq = torch.empty((B, H, L, NQ, D), dtype=torch.float32)
        fk = torch.empty((B, H, M, D), dtype=torch.float32)
        fv = torch.empty((B, H, M, D), dtype=torch.float32)
        few = torch.empty((B, H, L, M), dtype=torch.float32)
        fb = torch.empty((H,), dtype=torch.float32)
        fdw = torch.empty((B, H, L, NQ), dtype=torch.float32)
        fdn = torch.empty((B, H, L, NQ, D), dtype=torch.float32)

        for args in (
            (fq, fk, fv, few, fb),
            (fq, fk, fv, few, fb, True),
            (fq, fk, fv, few, fb, True, "bf16"),
            (fq, fk, fv, few, fb, False, "tf32"),
        ):
            fw, fn = episodic_bank_readout_op(*args)
            assert fw.shape == (B, H, L, NQ) and fn.shape == (B, H, L, NQ, D)

        for need_kv in (False, True):
            dq, dk, dv, dew, db = episodic_bank_readout_bwd_op(
                fq, fk, fv, few, fb, fdw, fdn, need_kv, True, "bf16"
            )
            assert dq.shape == fq.shape
            assert dew.shape == few.shape
            assert db.shape == fb.shape
            assert dk.shape == (fk.shape if need_kv else (1,))
            assert dv.shape == (fv.shape if need_kv else (1,))

    # Conflicting precision + use_bf16_tc raises ValueError
    q = torch.randn((B, H, L, NQ, D))
    k = torch.randn((B, H, M, D))
    v = torch.randn((B, H, M, D))
    ew = torch.rand((B, H, L, M))
    bt = torch.tensor([2.5, 4.0])
    with pytest.raises(ValueError):
        episodic_bank_readout(q, k, v, ew, bt, precision="tf32", use_bf16_tc=True)

    # Wrapper options (`precision` & `use_bf16_tc`) + float64 gradcheck safety
    torch.manual_seed(11)
    q64 = (torch.nn.functional.normalize(torch.randn((2, 2, 3, 3, 4), dtype=torch.float64), dim=-1) * 0.95).detach().requires_grad_(True)
    k64 = (torch.nn.functional.normalize(torch.randn((2, 2, 6, 4), dtype=torch.float64), dim=-1) * 0.95).detach().requires_grad_(True)
    v64 = torch.randn((2, 2, 6, 4), dtype=torch.float64, requires_grad=True)
    ew64 = torch.rand((2, 2, 3, 6), dtype=torch.float64, requires_grad=True)
    b64 = torch.tensor([2.5, 4.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: episodic_bank_readout(a, b, c, d, e, use_custom_op=True, precision="bf16"),
        (q64, k64, v64, ew64, b64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


# =============================================================================
# 2. Offline CUDA PTX Compilation across sm_75, sm_80, sm_86 (3060), sm_89 (L4)
# =============================================================================


@pytest.mark.skipif(not HAS_TRITON, reason="Triton not installed")
@pytest.mark.parametrize("sm", (75, 80, 86, 89))
def test_triton_episodic_kernels_compile_to_cuda_ptx_all_targets(sm: int) -> None:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from ruleshift.sts2.ops import (
        _episodic_readout_bwd_m_kernel,
        _episodic_readout_bwd_q_kernel,
        _episodic_readout_fwd_kernel,
    )

    fwd_sig = {k: "*fp32" for k in ("Q_ptr", "K_ptr", "V_ptr", "EW_ptr", "BETA_ptr", "W_out_ptr", "Num_out_ptr")}
    bwdq_sig = {
        k: "*fp32"
        for k in (
            "Q_ptr", "K_ptr", "V_ptr", "EW_ptr", "BETA_ptr",
            "dW_out_ptr", "dNum_out_ptr", "dQ_ptr", "dBeta_partial_ptr", "dEffW_ptr",
        )
    }
    bwdm_sig = {
        k: "*fp32"
        for k in (
            "Q_ptr", "K_ptr", "V_ptr", "EW_ptr", "BETA_ptr",
            "dW_out_ptr", "dNum_out_ptr", "dEffW_ptr", "dK_ptr", "dV_ptr",
        )
    }

    modes = (
        [("ieee", False, False)]
        if sm == 75
        else [("ieee", False, False), ("tf32", False, True), ("bf16", True, False)]
    )
    # Test all 3 OPT_BUCKETS query tile sizes (16, 32, 64) on sm_89 L4; standard 32 on all targets
    bq_list = (16, 32, 64) if sm == 89 else (32,)
    max_smem = 49152 if sm == 75 else 65536

    for mode_name, ubf16, utf32 in modes:
        for bq in bq_list:
            nq = 9 if bq == 16 else (18 if bq == 32 else 33)
            base_c = {
                "H": 3,
                "L": 32,
                "NQ": nq,
                "M": 384,
                "D": 32,
                "BLOCK_Q": bq,
                "BLOCK_M": 64,
                "BLOCK_D": 32,
                "USE_BF16_TC": ubf16,
                "USE_TF32_TC": utf32,
            }
            nw_f, ns_f = _episodic_launch_cfg(bq, 64, 32, ubf16, is_bwd=False)
            nw_b, ns_b = _episodic_launch_cfg(bq, 64, 32, ubf16, is_bwd=True)

            # 1. Forward kernel
            res_f = triton.compile(
                ASTSource(_episodic_readout_fwd_kernel, fwd_sig, base_c),
                target=GPUTarget("cuda", sm, 32),
                options={"num_warps": nw_f, "num_stages": ns_f},
            )
            # 2. Backward-Q kernel (both PPO fused single-tile AND multi-tile atomic)
            res_q_fused = triton.compile(
                ASTSource(
                    _episodic_readout_bwd_q_kernel,
                    bwdq_sig,
                    {**base_c, "N_Q_TILES": 1, "COMPUTE_DEW": True, "DEW_ATOMIC": False, "SKIP_ZERO_EW": True},
                ),
                target=GPUTarget("cuda", sm, 32),
                options={"num_warps": nw_b, "num_stages": ns_b},
            )
            # 3. Backward-M kernel (KV grad path)
            res_m = triton.compile(
                ASTSource(
                    _episodic_readout_bwd_m_kernel,
                    bwdm_sig,
                    {**base_c, "NEED_KV_GRAD": True, "SKIP_ZERO_EW": False},
                ),
                target=GPUTarget("cuda", sm, 32),
                options={"num_warps": nw_b, "num_stages": ns_b},
            )

            for kname, res in (("fwd", res_f), ("bwd_q", res_q_fused), ("bwd_m", res_m)):
                ptx = res.asm["ptx"]
                assert len(ptx) > 0, f"Empty PTX for sm_{sm} {mode_name} {kname}"
                assert res.metadata.shared <= max_smem, (
                    f"sm_{sm} {mode_name} {kname} BQ={bq} shared={res.metadata.shared} > {max_smem}"
                )
                mma_bf16 = [ln for ln in ptx.splitlines() if "mma.sync" in ln and ".bf16." in ln]
                mma_tf32 = [ln for ln in ptx.splitlines() if "mma.sync" in ln and ".tf32." in ln]
                mma_any = [ln for ln in ptx.splitlines() if "mma.sync" in ln]
                if mode_name == "ieee":
                    assert len(mma_any) == 0, f"IEEE mode unexpectedly emitted MMA on sm_{sm} {kname}"
                elif mode_name == "tf32":
                    assert len(mma_tf32) > 0, f"TF32 mode emitted NO tf32 MMA on sm_{sm} {kname}"
                    assert len(mma_bf16) == 0, f"TF32 mode unexpectedly emitted bf16 MMA on sm_{sm} {kname}"
                elif mode_name == "bf16":
                    assert len(mma_bf16) > 0, f"BF16 mode emitted NO bf16 MMA on sm_{sm} {kname}"
                    assert len(mma_tf32) == 0, f"BF16 mode unexpectedly emitted tf32 MMA on sm_{sm} {kname}"
                    assert "cvt.rn.bf16" in ptx, f"BF16 mode missing RNE cvt.rn.bf16 on sm_{sm} {kname}"

    # Also verify multi-tile atomic dEffW + large BLOCK_D=64 cap (BLOCK_Q=32) compile cleanly on sm_75 & sm_89
    if sm in (75, 89):
        ubf16 = sm == 89
        nw_b, ns_b = _episodic_launch_cfg(32, 64, 64, ubf16, is_bwd=True)
        res_atomic = triton.compile(
            ASTSource(
                _episodic_readout_bwd_q_kernel,
                bwdq_sig,
                {
                    "H": 3, "L": 32, "NQ": 65, "M": 384, "D": 64,
                    "BLOCK_Q": 32, "BLOCK_M": 64, "BLOCK_D": 64,
                    "N_Q_TILES": 3, "COMPUTE_DEW": True, "DEW_ATOMIC": True, "SKIP_ZERO_EW": True,
                    "USE_BF16_TC": ubf16, "USE_TF32_TC": False,
                },
            ),
            target=GPUTarget("cuda", sm, 32),
            options={"num_warps": nw_b, "num_stages": ns_b},
        )
        assert len(res_atomic.asm["ptx"]) > 0
        assert res_atomic.metadata.shared <= max_smem


# =============================================================================
# 3. Isolated `TRITON_INTERPRET=1` Numerical Verification (ieee / tf32 / bf16)
# =============================================================================

_INTERPRET_WORKER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])

import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime import interpreter as tr_interp

# Hardware-accurate RNE BF16 & RNE TF32 emulation for Triton 3.7.1 interpreter:
# (Triton 3.7.1's interpreter create_dot passes raw uint16 BF16 bits to np.matmul
#  and ignores input_precision='tf32', and cast_impl uses RTZ instead of hardware cvt.rn.bf16.f32.)
_orig_cast_impl = tr_interp.InterpreterBuilder.cast_impl

def _round_tf32_np(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u = f32.view(np.uint32)
    is_special = ((u >> np.uint32(23)) & np.uint32(0xFF)) == np.uint32(0xFF)
    bias = np.uint32(0xFFF) + ((u >> np.uint32(13)) & np.uint32(1))
    u_r = (u + bias) & (~np.uint32(0x1FFF))
    return np.where(is_special, u, u_r).astype(np.uint32).view(np.float32)

def _patched_cast_impl(self, src, dst_type):
    if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
        t_u16 = (
            torch.from_numpy(np.ascontiguousarray(src.data, dtype=np.float32))
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
        return tr_interp.TensorHandle(t_u16, dst_type.scalar)
    return _orig_cast_impl(self, src, dst_type)

def _patched_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    a_data = a.data
    b_data = b.data
    a_sc = a.dtype.scalar
    b_sc = b.dtype.scalar
    if a_sc == tl.bfloat16:
        a_data = (a_data.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if b_sc == tl.bfloat16:
        b_data = (b_data.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if (a_sc.primitive_bitwidth == 8 and a_sc.is_floating()) or (b_sc.primitive_bitwidth == 8 and b_sc.is_floating()):
        a_data = tr_interp._convert_float(a_data, a_sc, tl.float16, None).view(np.float16)
        b_data = tr_interp._convert_float(b_data, b_sc, tl.float16, None).view(np.float16)
    if "tf32" in str(input_precision).lower() and a_sc == tl.float32 and b_sc == tl.float32:
        a_data = _round_tf32_np(a_data)
        b_data = _round_tf32_np(b_data)
    return tr_interp.TensorHandle(np.matmul(a_data, b_data, dtype=d.data.dtype) + d.data, d.dtype.scalar)

tr_interp.InterpreterBuilder.cast_impl = _patched_cast_impl
tr_interp.InterpreterBuilder.create_dot = _patched_create_dot

from ruleshift.sts2.ops import (
    _episodic_bank_readout_bwd_ref,
    _episodic_readout_bwd_m_kernel,
    _episodic_readout_bwd_q_kernel,
    _episodic_readout_fwd_kernel,
    episodic_bank_readout_ref,
)

torch.manual_seed(42)
B, H, L, NQ, M, D = 2, 3, 3, 18, 130, 32
Q = torch.nn.functional.normalize(torch.randn((B, H, L, NQ, D)), dim=-1).contiguous()
Kb = torch.nn.functional.normalize(torch.randn((B, H, M, D)), dim=-1).contiguous()
Vb = torch.randn((B, H, M, D)).contiguous()
mask_fill = (torch.arange(M) < 70).float()[None, None, None, :]
EW = (torch.rand((B, H, L, M)) * mask_fill).contiguous()
BETA = torch.tensor([3.5, 4.2, 5.0]).contiguous()
dW = torch.randn((B, H, L, NQ)).contiguous() / (B * L * NQ)
dNum = torch.randn((B, H, L, NQ, D)).contiguous() / (B * L * NQ)

W_ref, Num_ref = episodic_bank_readout_ref(Q, Kb, Vb, EW, BETA)
dQ_ref, dK_ref, dV_ref, dEW_ref, dBeta_ref = _episodic_bank_readout_bwd_ref(Q, Kb, Vb, EW, BETA, dW, dNum)

def run_kernels(mode, block_q, need_kv, skip_zero, ew_tensor=EW):
    ubf16 = mode == "bf16"
    utf32 = mode == "tf32"
    BLOCK_Q, BLOCK_M, BLOCK_D = block_q, 64, 32
    n_q_tiles = triton.cdiv(NQ, BLOCK_Q)
    W_out = torch.empty_like(W_ref)
    Num_out = torch.empty_like(Num_ref)
    _episodic_readout_fwd_kernel[(B * H * L, n_q_tiles)](
        Q, Kb, Vb, ew_tensor, BETA, W_out, Num_out,
        H=H, L=L, NQ=NQ, M=M, D=D,
        BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        USE_BF16_TC=ubf16, USE_TF32_TC=utf32,
    )
    dQ = torch.empty_like(Q)
    dBeta_partial = torch.empty((B, H, L, n_q_tiles), dtype=torch.float32)
    fuse_dew = not need_kv
    dew_atomic = fuse_dew and (n_q_tiles > 1)
    dEW = torch.zeros_like(ew_tensor) if dew_atomic else torch.empty_like(ew_tensor)
    dK = torch.zeros_like(Kb)
    dV = torch.zeros_like(Vb)
    _episodic_readout_bwd_q_kernel[(B * H * L, n_q_tiles)](
        Q, Kb, Vb, ew_tensor, BETA, dW, dNum, dQ, dBeta_partial, dEW,
        H=H, L=L, NQ=NQ, M=M, D=D,
        BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        N_Q_TILES=n_q_tiles, COMPUTE_DEW=fuse_dew, DEW_ATOMIC=dew_atomic,
        SKIP_ZERO_EW=skip_zero, USE_BF16_TC=ubf16, USE_TF32_TC=utf32,
    )
    dBeta = dBeta_partial.sum(dim=(0, 2, 3))
    if need_kv:
        _episodic_readout_bwd_m_kernel[(B * H * L, triton.cdiv(M, BLOCK_M))](
            Q, Kb, Vb, ew_tensor, BETA, dW, dNum, dEW, dK, dV,
            H=H, L=L, NQ=NQ, M=M, D=D,
            BLOCK_Q=BLOCK_Q, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
            NEED_KV_GRAD=True, SKIP_ZERO_EW=skip_zero,
            USE_BF16_TC=ubf16, USE_TF32_TC=utf32,
        )
    return W_out, Num_out, dQ, dK, dV, dEW, dBeta

def rel_l2(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-12))

report = {}
active_m = mask_fill.bool().expand_as(EW)
empty_tile_m = (torch.arange(M) >= 128)[None, None, None, :].expand_as(EW)

for mode in ("ieee", "tf32", "bf16"):
    W, Num, dQ, dK, dV, dEW, dBeta = run_kernels(mode, block_q=32, need_kv=True, skip_zero=False)
    _, _, dQ_f1, _, _, dEW_f1, dB_f1 = run_kernels(mode, block_q=32, need_kv=False, skip_zero=False)
    _, _, dQ_f2, _, _, dEW_f2, dB_f2 = run_kernels(mode, block_q=16, need_kv=False, skip_zero=False)
    _, _, dQ_ppo, _, _, dEW_ppo, dB_ppo = run_kernels(mode, block_q=32, need_kv=False, skip_zero=True)
    report[mode] = {
        "W_max": float((W - W_ref).abs().max()),
        "Num_max": float((Num - Num_ref).abs().max()),
        "W_rel": rel_l2(W, W_ref),
        "Num_rel": rel_l2(Num, Num_ref),
        "dQ_rel": rel_l2(dQ, dQ_ref),
        "dK_rel": rel_l2(dK, dK_ref),
        "dV_rel": rel_l2(dV, dV_ref),
        "dEW_rel": rel_l2(dEW, dEW_ref),
        "dBeta_rel": rel_l2(dBeta, dBeta_ref),
        "fused1_max": float(max((dQ_f1 - dQ).abs().max(), (dEW_f1 - dEW).abs().max(), (dB_f1 - dBeta).abs().max())),
        "fused2_max": float(max((dQ_f2 - dQ).abs().max(), (dEW_f2 - dEW).abs().max(), (dB_f2 - dBeta).abs().max())),
        "ppo_active_max": float(max((dQ_ppo - dQ).abs().max(), (dEW_ppo[active_m] - dEW[active_m]).abs().max(), (dB_ppo - dBeta).abs().max())),
        "ppo_empty_tile_max": float(dEW_ppo[empty_tile_m].abs().max()),
    }

# Edge case: completely empty episodic bank (EW == 0 everywhere, bf16 + skip_zero=True)
EW_zero = torch.zeros_like(EW)
Wz, Numz, dQz, _, _, dEWz, dBz = run_kernels("bf16", block_q=32, need_kv=False, skip_zero=True, ew_tensor=EW_zero)
report["empty_bank_max"] = float(max(Wz.abs().max(), Numz.abs().max(), dQz.abs().max(), dEWz.abs().max(), dBz.abs().max()))

print(json.dumps(report))
"""


@pytest.mark.skipif(not HAS_TRITON, reason="Triton not installed")
def test_triton_interpret_exact_numerical_accuracy_ieee_tf32_bf16() -> None:
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _INTERPRET_WORKER, str(_MENTOR_PY), str(_LV7_DIR)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    report = json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. Exact IEEE FP32 mode (< 1e-5 everywhere!)
    r_ieee = report["ieee"]
    assert r_ieee["W_max"] < 1e-5 and r_ieee["Num_max"] < 1e-5, f"IEEE fwd err: {r_ieee}"
    for k in ("dQ_rel", "dK_rel", "dV_rel", "dEW_rel", "dBeta_rel"):
        assert r_ieee[k] < 1e-5, f"IEEE {k}={r_ieee[k]} >= 1e-5"

    # 2. TF32 Tensor-Core mode (10-bit mantissa, ~5e-4 rel error!)
    r_tf32 = report["tf32"]
    assert r_tf32["W_rel"] < 5e-4 and r_tf32["Num_rel"] < 1e-3, f"TF32 fwd err: {r_tf32}"
    for k in ("dQ_rel", "dK_rel", "dV_rel", "dEW_rel", "dBeta_rel"):
        assert r_tf32[k] < 2e-3, f"TF32 {k}={r_tf32[k]} >= 2e-3"

    # 3. BF16 Tensor-Core mode with FP32 accumulation (7-bit mantissa, ~3e-3 rel error!)
    r_bf16 = report["bf16"]
    assert r_bf16["W_rel"] < 1e-3 and r_bf16["Num_rel"] < 6e-3, f"BF16 fwd err: {r_bf16}"
    for k in ("dQ_rel", "dK_rel", "dV_rel", "dEW_rel", "dBeta_rel"):
        assert r_bf16[k] < 1e-2, f"BF16 {k}={r_bf16[k]} >= 1e-2"

    # 4. Fused bwd_q + dEffW (single-tile direct store, multi-tile atomic, & PPO skip_zero_ew fast path)
    for mode in ("ieee", "tf32", "bf16"):
        rm = report[mode]
        assert rm["fused1_max"] < 1e-6, f"{mode} fused1 mismatch: {rm['fused1_max']}"
        assert rm["fused2_max"] < 1e-6, f"{mode} fused2 mismatch: {rm['fused2_max']}"
        assert rm["ppo_active_max"] < 1e-6, f"{mode} ppo active mismatch: {rm['ppo_active_max']}"
        assert rm["ppo_empty_tile_max"] == 0.0, f"{mode} ppo empty tile non-zero: {rm['ppo_empty_tile_max']}"

    # 5. All-empty episodic bank produces exact 0.0 outputs & gradients
    assert report["empty_bank_max"] == 0.0, f"Empty bank non-zero: {report['empty_bank_max']}"
