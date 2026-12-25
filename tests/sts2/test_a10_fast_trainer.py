"""Unit & Integration Tests for L2/L3 Fast Trainer, Vectorized Dual-Clock GAE & `/dev/shm` Packed Pool.

Verifies:
  1. `compute_dual_clock_gae_fast` vs `trainer.compute_dual_clock_gae` exact parity (`< 1e-6`)
     across random batches + edge cases + speedup measurement.
  2. `slice_compact_packed` + `concat_compact_packed` + `compact_packed_to_gpu` exact structural
     parity against `row_batch_to_compact_packed` on real `sts2_rs` steps (plus fallback
     `compact_packed_to_row_batch` parity).
  3. `ShmPackedVecEnv` multi-worker async `reset_grouped` / `submit_step_group` / `wait_step_group`,
     ring-buffer non-aliasing across wraps, and zero leaked `/dev/shm` segments after `close()`.
  4. End-to-end `train_spire_arm_l3` smoke run (`n_envs=8, n_workers=2, chunk_len=16,
     total_decisions=256`, save & resume to `512`) verifying training, profiler telemetry,
     GC restoration, `/dev/shm` cleanup, and lossless checkpoint resume.
"""

from __future__ import annotations

import dataclasses
import gc
import os
from pathlib import Path
import sys
import time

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
import torch

from ppo.e2e import net as e2e_net

from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.fast_trainer import (
    PRESET_1M,
    FastTrainConfig,
    compact_packed_to_row_batch,
    compute_dual_clock_gae_fast,
    train_spire_arm_l3,
)
from ruleshift.sts2.packed_types import (
    CompactPackedHost,
    compact_packed_to_gpu,
    concat_compact_packed,
    row_batch_to_compact_packed,
    slice_compact_packed,
)
from ruleshift.sts2.shm_packed_pool import ShmPackedVecEnv
from ruleshift.sts2.trainer import compute_dual_clock_gae


def _list_a10_shm_files() -> set[str]:
    shm_dir = Path("/dev/shm")
    if not shm_dir.exists():
        return set()
    return {p.name for p in shm_dir.iterdir() if p.name.startswith("a10shm_")}


def test_compute_dual_clock_gae_fast_parity_and_speedup() -> None:
    rng = np.random.default_rng(1234)

    # 1. Random realistic batches across gamma / lambda combinations
    for B, L, gamma, lc, lr in (
        (64, 32, 1.0, 0.95, 0.97),
        (128, 32, 0.99, 0.92, 0.96),
        (16, 1, 1.0, 0.95, 0.97),
        (1, 64, 0.98, 0.90, 0.95),
    ):
        rewards = rng.normal(0.0, 0.5, size=(B, L)).astype(np.float32)
        dones = rng.random(size=(B, L)) < 0.08
        is_combat = rng.random(size=(B, L)) < 0.65
        values = rng.normal(0.2, 0.4, size=(B, L)).astype(np.float32)
        next_values = rng.normal(0.2, 0.4, size=(B,)).astype(np.float32)

        adv_ref, ret_ref = compute_dual_clock_gae(
            rewards, dones, is_combat, values, next_values, gamma=gamma, lam_combat=lc, lam_run=lr
        )
        adv_fast, ret_fast = compute_dual_clock_gae_fast(
            rewards, dones, is_combat, values, next_values, gamma=gamma, lam_combat=lc, lam_run=lr
        )
        assert adv_fast.dtype == np.float32 and ret_fast.dtype == np.float32
        err_adv = float(np.max(np.abs(adv_ref - adv_fast)))
        err_ret = float(np.max(np.abs(ret_ref - ret_fast)))
        assert err_adv < 1e-6, f"adv mismatch ({B}x{L}, g={gamma}): {err_adv}"
        assert err_ret < 1e-6, f"ret mismatch ({B}x{L}, g={gamma}): {err_ret}"

    # 2. Targeted edge cases: all-combat, all-OOC, all-done, combat death folding into OOC, OOC terminal
    edge_cases = [
        # All combat, no dones
        (
            np.ones((4, 8), dtype=np.float32) * 0.1,
            np.zeros((4, 8), dtype=bool),
            np.ones((4, 8), dtype=bool),
            np.linspace(-0.5, 0.5, 32, dtype=np.float32).reshape(4, 8),
            np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        ),
        # All OOC, alternating dones
        (
            np.linspace(-1.0, 1.0, 24, dtype=np.float32).reshape(3, 8),
            np.asarray([[False, True, False, False, True, False, False, True]] * 3, dtype=bool),
            np.zeros((3, 8), dtype=bool),
            np.ones((3, 8), dtype=np.float32) * 0.25,
            np.asarray([0.5, -0.5, 0.0], dtype=np.float32),
        ),
        # Death inside combat (done=True, is_combat=True) preceded by OOC -> folds penalty into OOC!
        (
            np.asarray([[0.0, 0.02, -1.0, 0.0, 0.05, 1.0]], dtype=np.float32),
            np.asarray([[False, False, True, False, False, True]], dtype=bool),
            np.asarray([[False, True, True, False, True, False]], dtype=bool),
            np.asarray([[0.3, 0.2, 0.1, 0.4, 0.5, 0.6]], dtype=np.float32),
            np.asarray([0.7], dtype=np.float32),
        ),
        # All done
        (
            np.asarray([[1.0, -1.0, 0.5, 0.2]], dtype=np.float32),
            np.ones((1, 4), dtype=bool),
            np.asarray([[True, False, True, False]], dtype=bool),
            np.asarray([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32),
            np.asarray([0.9], dtype=np.float32),
        ),
    ]
    for rew, dn, cm, val, nxt in edge_cases:
        ar, rr = compute_dual_clock_gae(rew, dn, cm, val, nxt)
        af, rf = compute_dual_clock_gae_fast(rew, dn, cm, val, nxt)
        assert float(np.max(np.abs(ar - af))) < 1e-6
        assert float(np.max(np.abs(rr - rf))) < 1e-6

    # Empty edge case
    ae, re = compute_dual_clock_gae_fast(
        np.zeros((0, 8), dtype=np.float32),
        np.zeros((0, 8), dtype=bool),
        np.zeros((0, 8), dtype=bool),
        np.zeros((0, 8), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )
    assert ae.shape == (0, 8) and re.shape == (0, 8)

    # 3. Timing speedup benchmark at realistic rollout batch (B=128, L=32)
    B, L = 128, 32
    rew_b = rng.normal(0.0, 0.2, size=(B, L)).astype(np.float32)
    dn_b = rng.random(size=(B, L)) < 0.02
    cm_b = rng.random(size=(B, L)) < 0.75
    val_b = rng.normal(0.0, 0.5, size=(B, L)).astype(np.float32)
    nxt_b = rng.normal(0.0, 0.5, size=(B,)).astype(np.float32)

    # Warmup
    compute_dual_clock_gae(rew_b, dn_b, cm_b, val_b, nxt_b)
    compute_dual_clock_gae_fast(rew_b, dn_b, cm_b, val_b, nxt_b)

    reps_ref = 20
    t0 = time.perf_counter()
    for _ in range(reps_ref):
        compute_dual_clock_gae(rew_b, dn_b, cm_b, val_b, nxt_b)
    ms_ref = (time.perf_counter() - t0) * 1000.0 / reps_ref

    reps_fast = 200
    t0 = time.perf_counter()
    for _ in range(reps_fast):
        compute_dual_clock_gae_fast(rew_b, dn_b, cm_b, val_b, nxt_b)
    ms_fast = (time.perf_counter() - t0) * 1000.0 / reps_fast

    speedup = ms_ref / max(1e-9, ms_fast)
    print(
        f"\n[GAE BENCH B={B}, L={L}] ref={ms_ref:.3f}ms | fast={ms_fast:.4f}ms | speedup={speedup:.1f}x",
        flush=True,
    )
    assert speedup >= 10.0, f"Expected >= 10x GAE speedup, got {speedup:.1f}x ({ms_ref:.3f}ms vs {ms_fast:.4f}ms)"


def test_compact_packed_slice_concat_gpu_structural_parity() -> None:
    B, L = 6, 5
    rng = np.random.default_rng(77)
    vec = SpireVecEnv(B, character="Ironclad", ascension=0, seed_base=20260, n_workers=0)
    try:
        toks, _ = vec.reset()
        grid: list[list[object]] = [[] for _ in range(B)]
        step_packs: list[CompactPackedHost] = []
        for _ in range(L):
            for b in range(B):
                grid[b].append(toks[b])
            step_packs.append(row_batch_to_compact_packed(toks_to_row_batch(toks)))
            acts = np.asarray([int(rng.integers(0, toks[b].n_classes)) for b in range(B)], dtype=np.int64)
            toks, _, _, _, _, _ = vec.step(acts)
    finally:
        vec.close()

    # Check multiple slices (beginning, middle, end, full) stitched across time_major t=0..L-1
    for loc_s, loc_e in ((0, 3), (1, 4), (4, 6), (0, 6)):
        sliced_stitched = concat_compact_packed(
            [slice_compact_packed(step_packs[t], loc_s, loc_e) for t in range(L)]
        )
        # Ground truth: directly pack the time-major sequence of Tok objects
        direct_toks = [grid[b][t] for t in range(L) for b in range(loc_s, loc_e)]
        direct_rb = toks_to_row_batch(direct_toks)  # type: ignore[arg-type]
        direct_packed = row_batch_to_compact_packed(direct_rb)

        # 1. Exact host CompactPackedHost structural parity across ALL fields
        for f in dataclasses.fields(CompactPackedHost):
            v_sc = getattr(sliced_stitched, f.name)
            v_dr = getattr(direct_packed, f.name)
            if isinstance(v_sc, np.ndarray):
                assert v_sc.dtype == v_dr.dtype, f"dtype mismatch on {f.name}: {v_sc.dtype} vs {v_dr.dtype}"
                assert v_sc.shape == v_dr.shape, f"shape mismatch on {f.name}: {v_sc.shape} vs {v_dr.shape}"
                assert np.array_equal(v_sc, v_dr), f"value mismatch on {f.name} for slice [{loc_s}:{loc_e}]"
            else:
                assert v_sc == v_dr, f"scalar mismatch on {f.name}: {v_sc} vs {v_dr}"

        # 2. Exact device SparsePackedBatch parity via `compact_packed_to_gpu`
        pb_sc = compact_packed_to_gpu(sliced_stitched, "cpu", pin=False)
        pb_dr = compact_packed_to_gpu(direct_packed, "cpu", pin=False)
        for f in dataclasses.fields(pb_sc):
            t_sc = getattr(pb_sc, f.name)
            t_dr = getattr(pb_dr, f.name)
            if isinstance(t_sc, torch.Tensor):
                assert t_sc.dtype == t_dr.dtype, f"GPU tensor dtype mismatch on {f.name}"
                assert t_sc.shape == t_dr.shape, f"GPU tensor shape mismatch on {f.name}"
                assert torch.equal(t_sc, t_dr), f"GPU tensor value mismatch on {f.name}"
            else:
                assert t_sc == t_dr, f"GPU scalar mismatch on {f.name}"

        # 3. Exact fallback `compact_packed_to_row_batch` -> `e2e_net.to_batch` parity
        tb_from_packed = e2e_net.to_batch(compact_packed_to_row_batch(sliced_stitched), device="cpu")
        tb_direct = e2e_net.to_batch(direct_rb, device="cpu")
        for f in dataclasses.fields(tb_direct):
            a = getattr(tb_from_packed, f.name)
            b = getattr(tb_direct, f.name)
            if isinstance(a, torch.Tensor):
                assert torch.equal(a, b), f"Fallback TokenBatch mismatch on {f.name}"
            else:
                assert a == b


def test_shm_packed_vec_env_async_and_clean_shm_cleanup() -> None:
    before_shm = _list_a10_shm_files()
    rng = np.random.default_rng(99)

    # Test both 2 workers (1 per half, copy_out=True) and 4 workers (2 per half, multi-worker concat)
    for n_workers in (2, 4):
        vec = ShmPackedVecEnv(
            n_envs=8,
            character="Ironclad",
            ascension=0,
            seed_base=55000 + n_workers * 100,
            n_workers=n_workers,
        )
        created_names = list(vec.shm_names)
        try:
            assert len(created_names) == n_workers
            assert vec.group_env_ranges == [(0, 4), (4, 8)]
            for name in created_names:
                assert Path("/dev/shm", name).exists(), f"Expected /dev/shm/{name} to exist while open"

            (p0_dict, fb0), (p1_dict, fb1) = vec.reset_grouped()
            cur = [CompactPackedHost.from_dict(p0_dict), CompactPackedHost.from_dict(p1_dict)]
            assert cur[0].B == 4 and cur[1].B == 4
            assert fb0.shape == (4, 8) and fb1.shape == (4, 8)

            # Snapshot initial step arrays to prove ring-buffer wrap NEVER aliases returned arrays!
            saved_p0 = cur[0]
            saved_cat = saved_p0.cat.copy()
            saved_cont = saved_p0.cont.copy()
            saved_cu = saved_p0.cu.copy()

            # Run 6 ping-pong async steps (wraps 2-slot ring buffer 3x!)
            for _ in range(6):
                a0 = np.asarray([int(rng.integers(0, int(nc))) for nc in cur[0].n_classes], dtype=np.int64)
                vec.submit_step_group(0, a0)
                a1 = np.asarray([int(rng.integers(0, int(nc))) for nc in cur[1].n_classes], dtype=np.int64)
                vec.submit_step_group(1, a1)

                p0_n, r0, d0, f0, aux0, _ = vec.wait_step_group(0)
                p1_n, r1, d1, f1, aux1, _ = vec.wait_step_group(1)

                h0 = CompactPackedHost.from_dict(p0_n)
                h1 = CompactPackedHost.from_dict(p1_n)
                assert h0.B == 4 and h1.B == 4
                assert r0.shape == (4,) and r1.shape == (4,)
                assert d0.shape == (4,) and d0.dtype == np.bool_
                assert f0.shape == (4, 8) and aux0.shape == (4, 5)
                assert d1.shape == (4,) and f1.shape == (4, 8) and aux1.shape == (4, 5)
                cur = [h0, h1]

            # Ring buffer non-aliasing verification
            assert np.array_equal(saved_p0.cat, saved_cat), "Ring buffer corrupted earlier cat array!"
            assert np.array_equal(saved_p0.cont, saved_cont), "Ring buffer corrupted earlier cont array!"
            assert np.array_equal(saved_p0.cu, saved_cu), "Ring buffer corrupted earlier cu array!"
        finally:
            vec.close()

        # Idempotent second close
        vec.close()
        assert vec.shm_names == []
        for name in created_names:
            assert not Path("/dev/shm", name).exists(), f"Leaked /dev/shm/{name} after close()!"

    after_shm = _list_a10_shm_files()
    assert after_shm == before_shm, f"Leaked shm segments in /dev/shm: {after_shm - before_shm}"


def test_train_spire_arm_l3_smoke_save_and_resume(tmp_path: Path) -> None:
    before_shm = _list_a10_shm_files()
    latest_ckpt = tmp_path / "a10_l3_latest.pt"
    best_ckpt = tmp_path / "a10_l3_best.pt"
    prog_json = tmp_path / "a10_l3_progress.json"

    # Phase 1: Train 0 -> 256 decisions and save checkpoint
    cfg1 = FastTrainConfig(
        arch="a10",
        **PRESET_1M,
        total_decisions=256,
        n_envs=8,
        n_workers=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        eval_n_seeds=2,
        eval_every_decisions=256,
        eval_batch_size=2,
        env_backend="shm",
        use_bf16=False,
        use_compile=False,
        manual_gc_every=1,
        seed=42,
        save_latest_path=str(latest_ckpt),
        save_best_path=str(best_ckpt),
        progress_json_path=str(prog_json),
    )
    assert gc.isenabled()
    _, _, s1 = train_spire_arm_l3(cfg1, device="cpu", log_prefix="[TEST-L3-P1] ")
    assert gc.isenabled(), "GC was not re-enabled after train_spire_arm_l3!"
    assert s1["total_decisions"] == 256
    assert s1["env_backend"] == "shm"
    assert s1["final_eval"] is not None and s1["final_eval"]["n_seeds"] == 2
    assert latest_ckpt.exists() and best_ckpt.exists() and prog_json.exists()

    pb1 = s1["perf_breakdown"]
    for key in ("t_rollout_s", "t_h2d_s", "t_gae_s", "t_stitch_s", "t_ppo_s", "dec_per_s"):
        assert key in pb1, f"Missing perf_breakdown key: {key}"
        assert pb1[key] >= 0.0
    assert pb1["iters_run"] == 2
    assert pb1["session_decisions"] == 256
    assert pb1["dec_per_s"] > 0.0

    # Verify exact checkpoint compatibility schema with `trainer.py`
    ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    for key in (
        "arch",
        "iter",
        "decisions",
        "kl_m",
        "elapsed_s",
        "history",
        "eval_history",
        "model_state_dict",
        "ema_state_dict",
        "opt_state_dict",
    ):
        assert key in ck, f"Missing checkpoint key: {key}"
    assert ck["decisions"] == 256 and ck["iter"] == 2

    # Phase 2: Resume 256 -> 512 decisions seamlessly from checkpoint!
    cfg2 = FastTrainConfig(
        arch="a10",
        **PRESET_1M,
        total_decisions=512,
        n_envs=8,
        n_workers=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        eval_n_seeds=2,
        eval_every_decisions=256,
        eval_batch_size=2,
        env_backend="shm",
        use_bf16=False,
        use_compile=False,
        manual_gc_every=2,
        seed=42,
        save_latest_path=str(latest_ckpt),
        save_best_path=str(best_ckpt),
        progress_json_path=str(prog_json),
    )
    _, _, s2 = train_spire_arm_l3(cfg2, device="cpu", resume_ckpt=str(latest_ckpt), log_prefix="[TEST-L3-P2] ")
    assert gc.isenabled(), "GC was not re-enabled after resumed train_spire_arm_l3!"
    assert s2["total_decisions"] == 512
    assert s2["perf_breakdown"]["session_decisions"] == 256
    assert s2["perf_breakdown"]["iters_run"] == 2
    assert len(s2["eval_history"]) >= 2

    print(f"\n[PERF SHM P1] {s1['perf_breakdown']}", flush=True)
    print(f"[PERF SHM P2] {s2['perf_breakdown']}", flush=True)

    after_shm = _list_a10_shm_files()
    assert after_shm == before_shm, f"Leaked shm segments after training: {after_shm - before_shm}"


def test_train_spire_arm_l3_full_rust_packed_stack_and_resume(tmp_path: Path) -> None:
    """Verify full L3 stack (`a10_rs_vec` + `packed_model`) auto-discovery, training, and resume."""
    from ruleshift.sts2.fast_trainer import _try_import_packed_model, _try_import_rust_vec

    if _try_import_rust_vec() is None or _try_import_packed_model() is None:
        return

    latest_ckpt = tmp_path / "a10_rust_latest.pt"
    cfg1 = FastTrainConfig(
        arch="a10",
        **PRESET_1M,
        total_decisions=256,
        n_envs=8,
        n_threads=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        eval_n_seeds=2,
        eval_every_decisions=256,
        eval_batch_size=2,
        env_backend="auto",
        use_packed=True,
        use_triton_step=True,
        use_bf16=False,
        use_compile=False,
        manual_gc_every=1,
        seed=42,
        save_latest_path=str(latest_ckpt),
    )
    _, _, s1 = train_spire_arm_l3(cfg1, device="cpu", log_prefix="[TEST-RUST-P1] ")
    assert s1["env_backend"] == "rust", f"Expected auto backend to pick 'rust', got {s1['env_backend']}"
    assert s1["use_packed_model"] is True
    assert s1["total_decisions"] == 256
    assert s1["final_eval"] is not None and s1["final_eval"]["n_seeds"] == 2
    assert latest_ckpt.exists()

    cfg2 = FastTrainConfig(
        arch="a10",
        **PRESET_1M,
        total_decisions=512,
        n_envs=8,
        n_threads=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        eval_n_seeds=0,
        env_backend="rust",
        use_packed=True,
        use_triton_step=True,
        use_bf16=False,
        use_compile=False,
        manual_gc_every=2,
        seed=42,
        save_latest_path=str(latest_ckpt),
    )
    _, _, s2 = train_spire_arm_l3(
        cfg2, device="cpu", resume_ckpt=str(latest_ckpt), log_prefix="[TEST-RUST-P2] "
    )
    assert s2["env_backend"] == "rust"
    assert s2["use_packed_model"] is True
    assert s2["total_decisions"] == 512
    assert s2["perf_breakdown"]["session_decisions"] == 256
    assert s2["perf_breakdown"]["iters_run"] == 2
    print(f"\n[PERF RUST+PACKED P1] {s1['perf_breakdown']}", flush=True)
    print(f"[PERF RUST+PACKED P2] {s2['perf_breakdown']}", flush=True)

