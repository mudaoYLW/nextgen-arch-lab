"""Verification & Throughput Tests for Rust L3 `a10_rs_vec.AsyncPackedVecEnv`.

Verifies:
  1. Bit-for-bit parity between `a10_rs_vec.AsyncPackedVecEnv` and Python
     `SpireVecEnv` + `toks_to_row_batch` + `row_batch_to_compact_packed` on identical
     seeds & actions across OOC decisions, combat decisions (including `TF_HIDDEN`
     duplicate-card stripping & `cls_tok`/`pool_tok` remapping), rewards, dones,
     causal `fb` (8 floats), `aux_tgt` (5 floats), and episode terminal records.
  2. `CompactPackedHost.from_dict(pack_dict)` and `compact_packed_to_gpu(..., "cpu")`
     work cleanly with zero warnings (writable, C-contiguous NumPy arrays).
  3. Double-buffered async Ping-Pong (`reset_grouped` + `submit_step_group` /
     `wait_step_group`) runs cleanly across 64+ steps including real run resets with
     zero crashes/deadlocks and exact parity with synchronous stepping.
  4. Edge cases: `n_envs=1`, odd `n_envs=7`, out-of-range action clamping, diverse
     action container types (`list`, `np.int64`, `np.int32`, `torch.Tensor`), error guards.
  5. Multi-core throughput benchmark (`n_envs=256`, `n_threads=os.cpu_count()`).
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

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

import numpy as np
import pytest
import torch

from ruleshift.sts2 import a10_rs_vec
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.packed_types import (
    CompactPackedHost,
    TF_HIDDEN,
    compact_packed_to_gpu,
    concat_compact_packed,
    row_batch_to_compact_packed,
)


_EXPECTED_DICT_KEYS = {
    "B", "max_len", "vmax_len", "max_opt",
    "cat", "cont", "sec", "cu",
    "pool_tok", "pool_vid", "pool_w",
    "cls_tok", "cls_kind", "cls_row", "cls_col",
    "n_classes", "dtype", "is_combat",
    "pcat", "pcont", "psec",
    "ppool_tok", "ppool_vid", "ppool_w",
    "vcu", "h_dst", "p_dst",
}


def _assert_compact_bit_equal(rs_dict: dict, py_host: CompactPackedHost, ctx: str = "") -> CompactPackedHost:
    """Assert `rs_dict` has every exact key/dtype/shape and matches `py_host` bit-for-bit."""
    assert set(rs_dict.keys()) == _EXPECTED_DICT_KEYS, (
        f"{ctx}: key mismatch: extra={set(rs_dict.keys()) - _EXPECTED_DICT_KEYS}, "
        f"missing={_EXPECTED_DICT_KEYS - set(rs_dict.keys())}"
    )

    rs_host = CompactPackedHost.from_dict(rs_dict)
    assert rs_host.B == py_host.B, f"{ctx}: B mismatch {rs_host.B} vs {py_host.B}"
    assert rs_host.max_len == py_host.max_len, f"{ctx}: max_len mismatch {rs_host.max_len} vs {py_host.max_len}"
    assert rs_host.vmax_len == py_host.vmax_len, f"{ctx}: vmax_len mismatch {rs_host.vmax_len} vs {py_host.vmax_len}"
    assert rs_host.max_opt == py_host.max_opt, f"{ctx}: max_opt mismatch {rs_host.max_opt} vs {py_host.max_opt}"

    # Verify raw arrays directly from rs_dict have exact expected dtypes, contiguity, and writability.
    expected_dtypes = {
        "cat": np.int16,
        "cont": np.float16,
        "sec": np.int8,
        "cu": np.int32,
        "pool_tok": np.int32,
        "pool_vid": np.int32,
        "pool_w": np.float16,
        "cls_tok": np.int32,
        "cls_kind": np.uint8,
        "cls_row": np.int32,
        "cls_col": np.int32,
        "n_classes": np.int32,
        "dtype": np.uint8,
        "is_combat": np.bool_,
        "pcat": np.int16,
        "pcont": np.float16,
        "psec": np.int8,
        "ppool_tok": np.int32,
        "ppool_vid": np.int32,
        "ppool_w": np.float16,
        "vcu": np.int32,
        "h_dst": np.int32,
        "p_dst": np.int32,
    }
    for name, want_dt in expected_dtypes.items():
        a = rs_dict[name]
        b = getattr(py_host, name)
        assert isinstance(a, np.ndarray), f"{ctx}.{name}: not ndarray"
        assert a.dtype == np.dtype(want_dt), f"{ctx}.{name}: dtype {a.dtype} != {np.dtype(want_dt)}"
        assert a.flags.c_contiguous, f"{ctx}.{name}: not C-contiguous"
        assert a.flags.writeable, f"{ctx}.{name}: not writable"
        assert a.shape == b.shape, f"{ctx}.{name}: shape {a.shape} != {b.shape}"

        # Compare float16 by raw uint16 bit pattern (bit-for-bit, catches -0.0/NaN too!).
        if a.dtype == np.float16:
            assert np.array_equal(a.view(np.uint16), b.view(np.uint16)), (
                f"{ctx}.{name}: float16 bit mismatch"
            )
        else:
            assert np.array_equal(a, b), f"{ctx}.{name}: array value mismatch"

    return rs_host


def test_bit_for_bit_parity_with_python_vec_env() -> None:
    """Bit-for-bit parity against Python `SpireVecEnv` across reset, combat, TF_HIDDEN, and steps."""
    n_envs = 8
    seed_base = 1_000_123
    n_steps = 48

    py_vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    rs_vec = a10_rs_vec.AsyncPackedVecEnv(
        n_envs,
        character="Ironclad",
        ascension=0,
        seed_base=seed_base,
        n_threads=2,
        game_version="v0.111.0",
    )

    saw_combat = False
    saw_hidden_tokens = False
    saw_priv_tokens = False
    saw_pools = False

    try:
        assert rs_vec.group_env_ranges == [(0, 4), (4, 8)]
        assert rs_vec.n_envs == n_envs
        assert rs_vec.supports_pingpong is True

        # 1. Reset parity
        py_toks, py_fb = py_vec.reset()
        (d0, fb0), (d1, fb1) = rs_vec.reset_grouped()

        py_host_0 = row_batch_to_compact_packed(toks_to_row_batch(py_toks[:4]))
        py_host_1 = row_batch_to_compact_packed(toks_to_row_batch(py_toks[4:]))
        rs_host_0 = _assert_compact_bit_equal(d0, py_host_0, "reset.g0")
        rs_host_1 = _assert_compact_bit_equal(d1, py_host_1, "reset.g1")

        assert np.array_equal(fb0.view(np.uint32), py_fb[:4].view(np.uint32))
        assert np.array_equal(fb1.view(np.uint32), py_fb[4:].view(np.uint32))

        # Verify GPU/CPU tensor upload succeeds with zero warnings (writable check!)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spb = compact_packed_to_gpu(concat_compact_packed([rs_host_0, rs_host_1]), "cpu", pin=False)
            assert spb.n_real == n_envs

        # 2. Step parity via `step_all` over 48 steps (covers OOC, combat, hidden tokens, pools, PRIV)
        rng = np.random.default_rng(2026)
        cur_n_classes = np.concatenate([rs_host_0.n_classes, rs_host_1.n_classes])

        for step_i in range(n_steps):
            acts = np.asarray(
                [int(rng.integers(0, max(1, int(nc)))) for nc in cur_n_classes],
                dtype=np.int64,
            )

            py_toks, py_rew, py_done, py_fb, py_aux, py_eps = py_vec.step(acts)
            rs_dict, rs_rew, rs_done, rs_fb, rs_aux, rs_eps = rs_vec.step_all(acts)

            rb = toks_to_row_batch(py_toks)
            if bool(((rb["tok_flags"] & TF_HIDDEN) != 0).any()):
                saw_hidden_tokens = True
            if bool(rb["is_combat"].any()):
                saw_combat = True
            if int(rb["n_priv"].sum()) > 0:
                saw_priv_tokens = True
            if int(rb["n_pool"].sum()) > 0:
                saw_pools = True

            py_host = row_batch_to_compact_packed(rb)
            rs_host = _assert_compact_bit_equal(rs_dict, py_host, f"step[{step_i}]")

            assert rs_rew.dtype == np.float32 and np.array_equal(rs_rew.view(np.uint32), py_rew.view(np.uint32)), (
                f"step[{step_i}] reward mismatch: {rs_rew} vs {py_rew}"
            )
            assert rs_done.dtype == np.bool_ and np.array_equal(rs_done, py_done), (
                f"step[{step_i}] done mismatch: {rs_done} vs {py_done}"
            )
            assert rs_fb.dtype == np.float32 and np.array_equal(rs_fb.view(np.uint32), py_fb.view(np.uint32)), (
                f"step[{step_i}] fb mismatch:\nrs={rs_fb}\npy={py_fb}"
            )
            assert rs_aux.dtype == np.float32 and np.array_equal(rs_aux.view(np.uint32), py_aux.view(np.uint32)), (
                f"step[{step_i}] aux mismatch:\nrs={rs_aux}\npy={py_aux}"
            )
            assert rs_eps == py_eps, f"step[{step_i}] episodes mismatch:\nrs={rs_eps}\npy={py_eps}"

            cur_n_classes = rs_host.n_classes

        assert saw_combat, "Expected combat decisions during 48-step parity walk"
        assert saw_hidden_tokens, "Expected TF_HIDDEN duplicate tokens during combat to exercise stripping/remapping"
        assert saw_priv_tokens, "Expected PRIV tokens during parity walk"
        assert saw_pools, "Expected sparse pool entries during parity walk"
    finally:
        py_vec.close()
        rs_vec.close()


def test_async_pingpong_with_run_resets_and_parity() -> None:
    """Async `submit_step_group`/`wait_step_group` across 80 steps including real run resets."""
    n_envs = 16
    seed_base = 2_000_000
    n_steps = 80

    # Use A10 + picking last action (often EndTurn in combat!) so runs finish & reset quickly!
    py_vec = SpireVecEnv(n_envs, character="Ironclad", ascension=10, seed_base=seed_base, n_workers=0)
    rs_vec = a10_rs_vec.AsyncPackedVecEnv(
        n_envs,
        character="Ironclad",
        ascension=10,
        seed_base=seed_base,
        n_threads=4,
        game_version="v0.111.0",
    )

    total_resets = 0
    submit_latencies_us: list[float] = []

    try:
        (g0_s, g0_e), (g1_s, g1_e) = rs_vec.group_env_ranges
        assert (g0_s, g0_e) == (0, 8) and (g1_s, g1_e) == (8, 16)

        py_toks, py_fb = py_vec.reset()
        (d0, fb0), (d1, fb1) = rs_vec.reset_grouped()
        cur_nc = [d0["n_classes"].copy(), d1["n_classes"].copy()]

        # Interleaved Ping-Pong loop matching the real PPO trainer:
        #   submit(0) -> (wait(1) from t-1) -> submit(1) -> wait(0)
        pending_acts_1: np.ndarray | None = None
        for t in range(n_steps):
            # Pick last class on combat steps (typically EndTurn) to trigger fast run deaths & resets!
            a0 = np.asarray([int(nc - 1) for nc in cur_nc[0]], dtype=np.int64)
            t_sub0 = time.perf_counter()
            rs_vec.submit_step_group(0, a0)
            submit_latencies_us.append((time.perf_counter() - t_sub0) * 1e6)

            if t > 0:
                assert pending_acts_1 is not None
                d1_n, r1, dn1, fb1_n, aux1, eps1 = rs_vec.wait_step_group(1)
                cur_nc[1] = d1_n["n_classes"].copy()
                total_resets += int(dn1.sum())
                # Verify group 1 parity against previous step's Python group 1 slice
                _assert_compact_bit_equal(d1_n, py_host_1_prev, f"pingpong.t={t-1}.g1")
                assert np.array_equal(r1.view(np.uint32), py_r1_prev.view(np.uint32))
                assert np.array_equal(dn1, py_dn1_prev)
                assert np.array_equal(fb1_n.view(np.uint32), py_fb1_prev.view(np.uint32))
                assert np.array_equal(aux1.view(np.uint32), py_aux1_prev.view(np.uint32))
                assert eps1 == py_eps1_prev

            a1 = np.asarray([int(nc - 1) for nc in cur_nc[1]], dtype=np.int64)
            t_sub1 = time.perf_counter()
            rs_vec.submit_step_group(1, a1)
            submit_latencies_us.append((time.perf_counter() - t_sub1) * 1e6)
            pending_acts_1 = a1

            # Step Python reference synchronously on [a0, a1]
            py_toks, py_rew, py_done, py_fb, py_aux, py_eps = py_vec.step(np.concatenate([a0, a1]))
            py_host_0 = row_batch_to_compact_packed(toks_to_row_batch(py_toks[g0_s:g0_e]))
            py_host_1_prev = row_batch_to_compact_packed(toks_to_row_batch(py_toks[g1_s:g1_e]))
            py_r1_prev = py_rew[g1_s:g1_e].copy()
            py_dn1_prev = py_done[g1_s:g1_e].copy()
            py_fb1_prev = py_fb[g1_s:g1_e].copy()
            py_aux1_prev = py_aux[g1_s:g1_e].copy()

            d0_n, r0, dn0, fb0_n, aux0, eps0 = rs_vec.wait_step_group(0)
            cur_nc[0] = d0_n["n_classes"].copy()
            total_resets += int(dn0.sum())

            _assert_compact_bit_equal(d0_n, py_host_0, f"pingpong.t={t}.g0")
            assert np.array_equal(r0.view(np.uint32), py_rew[g0_s:g0_e].view(np.uint32))
            assert np.array_equal(dn0, py_done[g0_s:g0_e])
            assert np.array_equal(fb0_n.view(np.uint32), py_fb[g0_s:g0_e].view(np.uint32))
            assert np.array_equal(aux0.view(np.uint32), py_aux[g0_s:g0_e].view(np.uint32))

            # Split Python episodes by slot order: group 0 episodes come first, then group 1
            n_ep0 = int(dn0.sum())
            assert eps0 == py_eps[:n_ep0]
            py_eps1_prev = py_eps[n_ep0:]

            for ep in eps0:
                assert {"won", "floor", "act", "bosses", "total_reward", "rows", "outcome", "seed"} <= set(ep.keys())

        # Collect final in-flight group 1
        d1_n, r1, dn1, fb1_n, aux1, eps1 = rs_vec.wait_step_group(1)
        total_resets += int(dn1.sum())
        _assert_compact_bit_equal(d1_n, py_host_1_prev, "pingpong.final.g1")
        assert np.array_equal(r1.view(np.uint32), py_r1_prev.view(np.uint32))
        assert np.array_equal(dn1, py_dn1_prev)
        assert np.array_equal(fb1_n.view(np.uint32), py_fb1_prev.view(np.uint32))
        assert np.array_equal(aux1.view(np.uint32), py_aux1_prev.view(np.uint32))
        assert eps1 == py_eps1_prev

        assert total_resets > 0, "Expected at least one full episode death/reset during 80 A10 EndTurn steps"
        median_sub_us = float(np.median(submit_latencies_us))
        print(f"\n[PINGPONG] 80 steps x 16 envs OK | resets={total_resets} | median submit={median_sub_us:.1f} us")
        assert median_sub_us < 200.0, f"submit_step_group too slow: {median_sub_us:.1f} us"
    finally:
        py_vec.close()
        rs_vec.close()
        # Idempotent second close must not raise
        rs_vec.close()


def test_edge_cases_and_error_guards() -> None:
    """Test n_envs=1, odd n_envs=7, action containers, clamping, and error guards."""
    with pytest.raises(ValueError):
        a10_rs_vec.AsyncPackedVecEnv(0)

    # n_envs=1: group 0 is empty [0, 0), group 1 has [0, 1)
    v1 = a10_rs_vec.AsyncPackedVecEnv(1, seed_base=777, n_threads=1)
    try:
        assert v1.group_env_ranges == [(0, 0), (0, 1)]
        assert v1.supports_pingpong is False
        (d0, fb0), (d1, fb1) = v1.reset_grouped()
        h0 = CompactPackedHost.from_dict(d0)
        h1 = CompactPackedHost.from_dict(d1)
        assert h0.B == 0 and h0.cat.shape == (0, 32) and fb0.shape == (0, 8)
        assert h1.B == 1 and fb1.shape == (1, 8)

        # Out-of-range action clamping (-5 and 9999 clamp to 0)
        d_all, r, dn, fb, aux, eps = v1.step_all([-5])
        assert CompactPackedHost.from_dict(d_all).B == 1
        d_all, r, dn, fb, aux, eps = v1.step_all(np.asarray([9999], dtype=np.int32))
        assert CompactPackedHost.from_dict(d_all).B == 1
        d_all, r, dn, fb, aux, eps = v1.step_all(torch.tensor([0], dtype=torch.int64))
        assert CompactPackedHost.from_dict(d_all).B == 1

        # Wait without submit raises RuntimeError
        with pytest.raises(RuntimeError):
            v1.wait_step_group(1)
        # Double submit raises RuntimeError
        v1.submit_step_group(1, [0])
        with pytest.raises(RuntimeError):
            v1.submit_step_group(1, [0])
        v1.wait_step_group(1)
    finally:
        v1.close()

    # Step after close raises RuntimeError
    with pytest.raises(RuntimeError):
        v1.step_all([0])

    # Odd n_envs=7 -> [(0, 3), (3, 7)]
    v7 = a10_rs_vec.AsyncPackedVecEnv(7, seed_base=888, n_threads=2)
    try:
        assert v7.group_env_ranges == [(0, 3), (3, 7)]
        (d0, _), (d1, _) = v7.reset_grouped()
        assert d0["B"] == 3 and d1["B"] == 4
        d_all, r, dn, fb, aux, eps = v7.step_all([0] * 7)
        assert d_all["B"] == 7 and r.shape == (7,) and dn.shape == (7,) and fb.shape == (7, 8) and aux.shape == (7, 5)
    finally:
        v7.close()


def test_multicore_throughput_benchmark_256_envs() -> None:
    """Multi-core throughput benchmark (`n_envs=256`, `n_threads=os.cpu_count()`)."""
    n_envs = 256
    n_threads = os.cpu_count() or 4
    warmup_steps = 8
    bench_steps = 40

    vec = a10_rs_vec.AsyncPackedVecEnv(
        n_envs,
        character="Ironclad",
        ascension=0,
        seed_base=5_000_000,
        n_threads=n_threads,
        game_version="v0.111.0",
    )
    try:
        (d0, _), (d1, _) = vec.reset_grouped()
        nc0 = d0["n_classes"]
        nc1 = d1["n_classes"]
        rng = np.random.default_rng(42)

        def _run_steps(steps: int) -> tuple[float, float, int]:
            nonlocal nc0, nc1
            sub_us: list[float] = []
            resets = 0
            t0 = time.perf_counter()
            for t in range(steps):
                a0 = (rng.integers(0, 1024, size=len(nc0), dtype=np.int64) % np.maximum(nc0, 1)).astype(np.int64)
                ts = time.perf_counter()
                vec.submit_step_group(0, a0)
                sub_us.append((time.perf_counter() - ts) * 1e6)

                if t > 0:
                    d1_n, _, dn1, _, _, _ = vec.wait_step_group(1)
                    nc1 = d1_n["n_classes"]
                    resets += int(dn1.sum())

                a1 = (rng.integers(0, 1024, size=len(nc1), dtype=np.int64) % np.maximum(nc1, 1)).astype(np.int64)
                ts = time.perf_counter()
                vec.submit_step_group(1, a1)
                sub_us.append((time.perf_counter() - ts) * 1e6)

                d0_n, _, dn0, _, _, _ = vec.wait_step_group(0)
                nc0 = d0_n["n_classes"]
                resets += int(dn0.sum())

            d1_n, _, dn1, _, _, _ = vec.wait_step_group(1)
            nc1 = d1_n["n_classes"]
            resets += int(dn1.sum())
            elapsed = time.perf_counter() - t0
            return elapsed, float(np.median(sub_us)), resets

        _run_steps(warmup_steps)
        elapsed, med_sub_us, resets = _run_steps(bench_steps)
        total_decs = n_envs * bench_steps
        dec_per_s = total_decs / elapsed
        print(
            f"\n[BENCH Rust AsyncPackedVecEnv] n_envs={n_envs} n_threads={n_threads} "
            f"steps={bench_steps} ({total_decs:,} decs) in {elapsed:.3f}s -> "
            f"{dec_per_s:,.0f} dec/s | median submit={med_sub_us:.1f} us | resets={resets}"
        )
        assert dec_per_s > 1_000.0, f"Unexpectedly slow throughput: {dec_per_s:.0f} dec/s"
    finally:
        vec.close()
