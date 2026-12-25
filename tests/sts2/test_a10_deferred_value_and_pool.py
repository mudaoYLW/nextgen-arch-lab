"""Unit & Integration Tests for Route A `PinnedStagingPool` & 100% Bit-Identical Deferred Batched Value.

Verifies:
  1. `PinnedStagingPool` (`upload_compact_packed_full`, `upload_compact_packed_policy_only`,
     `upload_step_scalars`, `upload_numpy`) produces BIT-FOR-BIT identical tensors to
     `compact_packed_to_gpu` across varying batch sizes (dynamic growth, shrink, zero-PRIV edge
     case, zero steady-state reallocations, and zero slot aliasing).
  2. Exact Deferred Value Parity on real `sts2_rs` (`n_envs=8, chunk_len=16`, `a10` & `lv6`):
     - Direct rollout + Dual-Clock GAE parity (`max_abs_diff < 1e-4` on `buf_vals`, `next_vals`,
       `adv`, and `ret`, plus exact policy-only `logits`/`logp` parity).
     - End-to-end `train_spire_arm_l3` loss trajectory & final model parameter parity (`< 1e-4`)
       between `deferred_value=True, use_pinned_pool=True` and `deferred_value=False`.
  3. End-to-end `train_spire_arm_l3` smoke run (`deferred_value=True, use_pinned_pool=True,
     use_cuda_graph=True, use_full_compile=True`) with save & lossless resume (`256 -> 512`),
     plus CLI flag verification (`--no-deferred-value`, `--no-cuda-graph`, `--no-full-compile`,
     `--no-pinned-pool`).
"""

from __future__ import annotations

import dataclasses
import gc
import os
from pathlib import Path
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

import numpy as np
import torch

from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.fast_trainer import (
    PRESET_1M,
    FastTrainConfig,
    _build_cli_parser,
    compute_dual_clock_gae_fast,
    train_spire_arm_l3,
)
from ruleshift.sts2.model import FEEDBACK_DIM, build_spire_model
from ruleshift.sts2.packed_model import forward_chunk_packed, forward_step_packed
from ruleshift.sts2.packed_types import (
    N_CAT,
    N_CONT,
    CompactPackedHost,
    SparsePackedBatch,
    compact_packed_to_gpu,
    concat_compact_packed,
    row_batch_to_compact_packed,
    slice_compact_packed,
)
from ruleshift.sts2.pinned_pool import (
    PinnedStagingPool,
    upload_compact_packed_full,
    upload_compact_packed_policy_only,
    upload_numpy,
    upload_step_scalars,
)


_HONEST_TENSOR_FIELDS = (
    "cat",
    "cont",
    "sec",
    "cu",
    "pool_tok",
    "pool_vid",
    "pool_w",
    "cls_tok",
    "cls_kind",
    "cls_row",
    "cls_col",
    "cls_dst",
    "opt_mask",
    "n_classes",
    "dtype",
    "is_combat",
)

_PRIV_FIELD_SPECS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "pcat": ((0, N_CAT), torch.long),
    "pcont": ((0, N_CONT), torch.float32),
    "psec": ((0,), torch.long),
    "ppool_tok": ((0,), torch.long),
    "ppool_vid": ((0,), torch.long),
    "ppool_w": ((0,), torch.float32),
    "vcu": ((0,), torch.int32),
    "h_dst": ((0,), torch.long),
    "p_dst": ((0,), torch.long),
}


def _assert_sparse_batches_bit_equal(a: SparsePackedBatch, b: SparsePackedBatch, ctx: str) -> None:
    for f in dataclasses.fields(SparsePackedBatch):
        va = getattr(a, f.name)
        vb = getattr(b, f.name)
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"{ctx}.{f.name}: expected Tensor"
            assert va.device == vb.device, f"{ctx}.{f.name}: device {va.device} vs {vb.device}"
            assert va.dtype == vb.dtype, f"{ctx}.{f.name}: dtype {va.dtype} vs {vb.dtype}"
            assert va.shape == vb.shape, f"{ctx}.{f.name}: shape {va.shape} vs {vb.shape}"
            assert torch.equal(va, vb), f"{ctx}.{f.name}: values differ"
        else:
            assert va == vb, f"{ctx}.{f.name}: scalar {va} vs {vb}"


def test_pinned_staging_pool_bit_identical_and_dynamic_resize() -> None:
    rng = np.random.default_rng(2026)
    max_b = 12
    vec = SpireVecEnv(max_b, character="Ironclad", ascension=0, seed_base=41000, n_workers=0)
    hosts: list[CompactPackedHost] = []
    try:
        toks, _ = vec.reset()
        # Step a few times so batches include mixed combat/OOC, pools, and PRIV tokens
        for step_i in range(4):
            hosts.append(row_batch_to_compact_packed(toks_to_row_batch(toks)))
            acts = np.asarray(
                [int(rng.integers(0, toks[b].n_classes)) for b in range(max_b)], dtype=np.int64
            )
            toks, _, _, _, _, _ = vec.step(acts)
    finally:
        vec.close()

    # Sequence of varying batch sizes exercising growth, shrink, and steady-state reuse
    size_seq = [
        (0, 2),   # initial small
        (0, 8),   # grow
        (2, 5),   # shrink (3)
        (0, 12),  # grow to max
        (1, 2),   # shrink to 1
        (3, 9),   # medium (6)
        (0, 12),  # back to max (must NOT reallocate!)
        (4, 7),   # shrink again (3, must NOT reallocate!)
    ]
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        pool = PinnedStagingPool(dev, n_slots=4)
        first_full: SparsePackedBatch | None = None
        first_full_cu_snap: torch.Tensor | None = None
        first_fb_t: torch.Tensor | None = None
        first_fb_snap: torch.Tensor | None = None
        allocs_after_peak: int | None = None

        for idx, (s, e) in enumerate(size_seq):
            h = slice_compact_packed(hosts[idx % len(hosts)], s, e)
            ref = compact_packed_to_gpu(h, dev, pin=False)
            full = upload_compact_packed_full(h, dev, pool, slot=2)
            pol = upload_compact_packed_policy_only(h, dev, pool, slot=0)

            _assert_sparse_batches_bit_equal(full, ref, f"dev={dev} full[{s}:{e}]")

            # Policy-only must match ALL honest fields bit-for-bit and zero out ALL PRIV tensors
            assert pol.n_real == ref.n_real
            assert pol.max_len == ref.max_len
            assert pol.n_opt == ref.n_opt
            assert pol.vmax_len == 0
            for name in _HONEST_TENSOR_FIELDS:
                tp = getattr(pol, name)
                tr = getattr(ref, name)
                assert tp.dtype == tr.dtype and tp.shape == tr.shape and tp.device == tr.device
                assert torch.equal(tp, tr), f"dev={dev} policy_only mismatch on {name}"
            for name, (exp_shape, exp_dtype) in _PRIV_FIELD_SPECS.items():
                tp = getattr(pol, name)
                assert tp.device == dev
                assert tp.dtype == exp_dtype, f"{name}: dtype {tp.dtype} vs {exp_dtype}"
                assert tuple(tp.shape) == exp_shape, f"{name}: shape {tuple(tp.shape)} vs {exp_shape}"

            # Step scalars upload + bit-exact check
            B_sub = e - s
            fb_np = rng.normal(0.0, 1.0, size=(B_sub, FEEDBACK_DIM)).astype(np.float32)
            rst_np = rng.random(size=(B_sub,)) < 0.3
            fb_t, rst_t = upload_step_scalars(fb_np, rst_np, dev, pool, slot=idx & 1)
            assert torch.equal(fb_t.cpu(), torch.from_numpy(fb_np))
            assert torch.equal(rst_t.cpu(), torch.from_numpy(rst_np))

            # General upload_numpy with dtype cast
            ncls_np = h.n_classes.astype(np.int64)
            ncls_t = upload_numpy(ncls_np, dev, pool, slot=0, key="ncls_test", dtype=torch.float32)
            assert ncls_t.dtype == torch.float32
            assert torch.equal(ncls_t.cpu(), torch.from_numpy(ncls_np.astype(np.float32)))

            if first_full is None:
                first_full = full
                first_full_cu_snap = full.cu.clone()
                first_fb_t = fb_t
                first_fb_snap = fb_t.clone()

            # Track allocations once max batch size has populated both slots 0 & 2
            if idx == 3:
                # Touch both slot 0 and slot 1 scalars at max_b before freezing peak alloc count
                for sc_slot in (0, 1):
                    upload_step_scalars(
                        np.zeros((max_b, FEEDBACK_DIM), dtype=np.float32),
                        np.zeros((max_b,), dtype=bool),
                        dev,
                        pool,
                        slot=sc_slot,
                    )
                # Touch slot 0 & slot 2 with the largest concatenated host to establish true peak
                big_h = concat_compact_packed(hosts)
                upload_compact_packed_full(big_h, dev, pool, slot=2)
                upload_compact_packed_policy_only(big_h, dev, pool, slot=0)
                upload_numpy(
                    np.zeros((max_b,), dtype=np.int64),
                    dev,
                    pool,
                    slot=0,
                    key="ncls_test",
                    dtype=torch.float32,
                )
                allocs_after_peak = pool.alloc_count
            elif idx > 3:
                assert allocs_after_peak is not None
                assert pool.alloc_count == allocs_after_peak, (
                    f"Unexpected pinned buffer reallocation after peak on dev={dev}: "
                    f"{pool.alloc_count} vs {allocs_after_peak}"
                )

        # Verify earlier returned tensors were NEVER aliased/overwritten by later slot reuses
        assert first_full is not None and first_full_cu_snap is not None
        assert torch.equal(first_full.cu, first_full_cu_snap), "Slot reuse corrupted earlier cu!"
        assert first_fb_t is not None and first_fb_snap is not None
        assert torch.equal(first_fb_t, first_fb_snap), "Slot reuse corrupted earlier fb_t!"

        # Zero-PRIV & zero-pool edge case bit-identity
        h0 = slice_compact_packed(hosts[0], 0, 2)
        h_no_priv = dataclasses.replace(
            h0,
            vmax_len=h0.max_len,
            pool_tok=np.zeros(0, dtype=np.int32),
            pool_vid=np.zeros(0, dtype=np.int32),
            pool_w=np.zeros(0, dtype=np.float16),
            pcat=np.zeros((0, N_CAT), dtype=np.int16),
            pcont=np.zeros((0, N_CONT), dtype=np.float16),
            psec=np.zeros(0, dtype=np.int8),
            ppool_tok=np.zeros(0, dtype=np.int32),
            ppool_vid=np.zeros(0, dtype=np.int32),
            ppool_w=np.zeros(0, dtype=np.float16),
            vcu=h0.cu.copy(),
            h_dst=np.arange(len(h0.sec), dtype=np.int32),
            p_dst=np.zeros(0, dtype=np.int32),
        )
        ref_np = compact_packed_to_gpu(h_no_priv, dev, pin=False)
        full_np = upload_compact_packed_full(h_no_priv, dev, pool, slot=3)
        _assert_sparse_batches_bit_equal(full_np, ref_np, f"dev={dev} zero_priv")
        pool.synchronize_all()


def test_deferred_value_exact_parity_rollout_gae_and_training() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 8
    L = 16
    mb_envs = 4

    # ── Part A: Direct 1-Rollout + Dual-Clock GAE exact parity (`a10` & `lv6`) ──
    for arch in ("a10", "lv6"):
        model = build_spire_model(arch, seed=42, **PRESET_1M).to(dev)
        model.eval()
        pool = PinnedStagingPool(dev, n_slots=4)

        vec = SpireVecEnv(B, character="Ironclad", ascension=0, seed_base=61000, n_workers=0)
        step_hosts: list[CompactPackedHost] = []
        buf_rews = np.zeros((B, L), dtype=np.float32)
        buf_dones = np.zeros((B, L), dtype=bool)
        buf_combat = np.zeros((B, L), dtype=bool)
        buf_fb = np.zeros((B, L, FEEDBACK_DIM), dtype=np.float32)
        buf_rst = np.zeros((B, L), dtype=bool)
        buf_acts = np.zeros((B, L), dtype=np.int64)

        vals_step = np.zeros((B, L), dtype=np.float32)
        max_logits_err = 0.0
        max_logp_err = 0.0

        torch.manual_seed(777)
        try:
            toks, cur_fb = vec.reset()
            cur_rst = np.ones((B,), dtype=bool)
            mem_full = model.init_memory(B, dev)
            mem_pol = mem_full.clone() if mem_full is not None else None
            init_mem = mem_full.clone() if mem_full is not None else None

            with torch.no_grad():
                for t in range(L):
                    h = row_batch_to_compact_packed(toks_to_row_batch(toks))
                    step_hosts.append(h)
                    buf_combat[:, t] = h.is_combat
                    buf_fb[:, t] = cur_fb
                    buf_rst[:, t] = cur_rst

                    pb_full = upload_compact_packed_full(h, dev, pool, slot=2)
                    pb_pol = upload_compact_packed_policy_only(h, dev, pool, slot=0)
                    fb_t, rst_t = upload_step_scalars(cur_fb, cur_rst, dev, pool, slot=0)

                    # Path 1: Immediate streaming step with value=True
                    out_full, new_m_full = forward_step_packed(
                        model, pb_full, fb_t, rst_t, mem_full, compute_value=True, inplace=True
                    )
                    # Path 2: Policy-only rollout step with value=False & zero PRIV
                    out_pol, new_m_pol = forward_step_packed(
                        model, pb_pol, fb_t, rst_t, mem_pol, compute_value=False, inplace=True
                    )

                    valid = pb_full.opt_mask
                    l_err = float((out_full.logits[valid] - out_pol.logits[valid]).abs().max().item())
                    lp_err = float((out_full.logp[valid] - out_pol.logp[valid]).abs().max().item())
                    max_logits_err = max(max_logits_err, l_err)
                    max_logp_err = max(max_logp_err, lp_err)

                    probs = torch.softmax(out_full.logits, dim=-1)
                    act_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    mem_full = model.record_step_action(new_m_full, out_full, act_t)
                    mem_pol = model.record_step_action(new_m_pol, out_pol, act_t)

                    vals_step[:, t] = out_full.value.cpu().numpy()
                    acts_np = act_t.cpu().numpy()
                    buf_acts[:, t] = acts_np

                    toks, rews_n, dones_n, fb_n, _, _ = vec.step(acts_np)
                    buf_rews[:, t] = rews_n
                    buf_dones[:, t] = dones_n
                    cur_fb = np.ascontiguousarray(fb_n, dtype=np.float32)
                    cur_rst = np.ascontiguousarray(dones_n, dtype=bool)

                # Bootstrap t = L (both full single call and 2 half-batch calls)
                h_last = row_batch_to_compact_packed(toks_to_row_batch(toks))
                pb_last = upload_compact_packed_full(h_last, dev, pool, slot=2)
                fb_last, rst_last = upload_step_scalars(cur_fb, cur_rst, dev, pool, slot=0)
                bm_full = mem_full.clone() if mem_full is not None else None
                out_boot_ref, _ = forward_step_packed(
                    model, pb_last, fb_last, rst_last, bm_full, compute_value=True, inplace=True
                )
                next_vals_step = out_boot_ref.value.cpu().numpy()

                # Deferred batched value over stitched minibatches + 2 half-batch bootstraps
                vals_def_gpu = torch.empty((B, L), dtype=torch.float32, device=dev)
                acts_gpu = torch.from_numpy(buf_acts).to(dev)
                fb_gpu = torch.from_numpy(buf_fb).to(dev)
                rst_gpu = torch.from_numpy(buf_rst).to(dev)

                for s_mb in range(0, B, mb_envs):
                    e_mb = min(s_mb + mb_envs, B)
                    B_mb = e_mb - s_mb
                    host_mb = concat_compact_packed(
                        [slice_compact_packed(step_hosts[t], s_mb, e_mb) for t in range(L)]
                    )
                    pb_mb = upload_compact_packed_full(host_mb, dev, pool, slot=2 + ((s_mb // mb_envs) & 1))
                    idx_t = torch.arange(s_mb, e_mb, dtype=torch.long, device=dev)
                    init_mb = init_mem.slice_batch(idx_t) if init_mem is not None else None
                    out_mb, _ = forward_chunk_packed(
                        model,
                        pb_mb,
                        B_mb,
                        L,
                        acts_gpu[s_mb:e_mb],
                        fb_gpu[s_mb:e_mb],
                        rst_gpu[s_mb:e_mb],
                        init_mb,
                        time_major=True,
                    )
                    vals_def_gpu[s_mb:e_mb] = out_mb.value.view(L, B_mb).transpose(0, 1)

                next_vals_def = np.zeros((B,), dtype=np.float32)
                for hs, he in ((0, B // 2), (B // 2, B)):
                    h_half = slice_compact_packed(h_last, hs, he)
                    pb_h = upload_compact_packed_full(h_half, dev, pool, slot=2)
                    fb_h, rst_h = upload_step_scalars(cur_fb[hs:he], cur_rst[hs:he], dev, pool, slot=0)
                    idx_h = torch.arange(hs, he, dtype=torch.long, device=dev)
                    bm_h = mem_pol.slice_batch(idx_h).clone() if mem_pol is not None else None
                    out_bh, _ = forward_step_packed(
                        model, pb_h, fb_h, rst_h, bm_h, compute_value=True, inplace=True
                    )
                    next_vals_def[hs:he] = out_bh.value.cpu().numpy()

                vals_def = vals_def_gpu.cpu().numpy()
        finally:
            pool.synchronize_all()
            vec.close()

        adv_step, ret_step = compute_dual_clock_gae_fast(
            buf_rews, buf_dones, buf_combat, vals_step, next_vals_step
        )
        adv_def, ret_def = compute_dual_clock_gae_fast(
            buf_rews, buf_dones, buf_combat, vals_def, next_vals_def
        )

        err_vals = float(np.max(np.abs(vals_def - vals_step)))
        err_next = float(np.max(np.abs(next_vals_def - next_vals_step)))
        err_adv = float(np.max(np.abs(adv_def - adv_step)))
        err_ret = float(np.max(np.abs(ret_def - ret_step)))
        print(
            f"\n[DEFERRED VALUE PARITY {arch.upper()}] "
            f"logits={max_logits_err:.2e} logp={max_logp_err:.2e} "
            f"vals={err_vals:.2e} next_vals={err_next:.2e} adv={err_adv:.2e} ret={err_ret:.2e}",
            flush=True,
        )
        assert max_logits_err < 1e-5, f"{arch} policy-only logits mismatch: {max_logits_err}"
        assert max_logp_err < 1e-5, f"{arch} policy-only logp mismatch: {max_logp_err}"
        assert err_vals < 1e-4, f"{arch} buf_vals mismatch: {err_vals}"
        assert err_next < 1e-4, f"{arch} next_vals mismatch: {err_next}"
        assert err_adv < 1e-4, f"{arch} adv mismatch: {err_adv}"
        assert err_ret < 1e-4, f"{arch} ret mismatch: {err_ret}"

    # ── Part B: Identical `train_spire_arm_l3` loss & weight trajectory (`a10` & `lv6`) ──
    for arch in ("a10", "lv6"):
        common_kw = dict(
            arch=arch,
            **PRESET_1M,
            total_decisions=256,
            n_envs=8,
            n_workers=2,
            n_threads=2,
            chunk_len=16,
            minibatch_envs=4,
            ppo_epochs=2,
            eval_n_seeds=0,
            env_backend="auto",
            use_packed=True,
            use_triton_step=True,
            use_bf16=False,
            use_compile=False,
            use_cuda_graph=False,
            use_full_compile=False,
            manual_gc_every=0,
            seed=123,
        )
        cfg_ref = FastTrainConfig(**common_kw, deferred_value=False, use_pinned_pool=False)
        cfg_def = FastTrainConfig(**common_kw, deferred_value=True, use_pinned_pool=True)

        m_ref, _, s_ref = train_spire_arm_l3(cfg_ref, device="cpu", log_prefix=f"[PARITY-REF-{arch}] ")
        m_def, _, s_def = train_spire_arm_l3(cfg_def, device="cpu", log_prefix=f"[PARITY-DEF-{arch}] ")

        assert s_ref["perf_breakdown"]["t_val_s"] == 0.0
        assert s_def["perf_breakdown"]["t_val_s"] > 0.0
        assert len(s_ref["history"]) == len(s_def["history"]) and len(s_ref["history"]) >= 2

        max_loss_diff = 0.0
        for r_ref, r_def in zip(s_ref["history"], s_def["history"], strict=True):
            for k in ("v_loss", "aux_loss", "aux_epi_loss", "kl", "ent_c", "ent_o", "alpha_mean"):
                d = abs(float(r_ref[k]) - float(r_def[k]))
                max_loss_diff = max(max_loss_diff, d)
                assert d < 1e-4, f"{arch} iter {r_ref['iter']} {k}: {r_ref[k]} vs {r_def[k]} (diff={d})"

        sd_ref = m_ref.state_dict()
        sd_def = m_def.state_dict()
        max_w_diff = max(
            float((sd_ref[k].float() - sd_def[k].float()).abs().max().item()) for k in sd_ref
        )
        print(
            f"[TRAIN PARITY {arch.upper()}] max_loss_diff={max_loss_diff:.2e} max_weight_diff={max_w_diff:.2e}",
            flush=True,
        )
        assert max_w_diff < 1e-4, f"{arch} trained weight divergence: {max_w_diff}"


def test_train_spire_arm_l3_route_a_smoke_save_and_resume(tmp_path: Path) -> None:
    # Verify Route A CLI flags exist and default to enabled (store_true `--no-*` flags = False)
    ap = _build_cli_parser()
    args_default = ap.parse_args(["--mode", "bench"])
    assert args_default.no_deferred_value is False
    assert args_default.no_cuda_graph is False
    assert args_default.no_full_compile is False
    assert args_default.no_pinned_pool is False
    args_off = ap.parse_args(
        ["--mode", "bench", "--no-deferred-value", "--no-cuda-graph", "--no-full-compile", "--no-pinned-pool"]
    )
    assert args_off.no_deferred_value is True
    assert args_off.no_cuda_graph is True
    assert args_off.no_full_compile is True
    assert args_off.no_pinned_pool is True

    latest_ckpt = tmp_path / "a10_route_a_latest.pt"
    best_ckpt = tmp_path / "a10_route_a_best.pt"
    prog_json = tmp_path / "a10_route_a_progress.json"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

    # Phase 1: Train 0 -> 256 decisions with ALL Route A flags enabled
    cfg1 = FastTrainConfig(
        arch="a10",
        **PRESET_1M,
        total_decisions=256,
        n_envs=8,
        n_workers=2,
        n_threads=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=2,
        eval_n_seeds=2,
        eval_every_decisions=256,
        eval_batch_size=2,
        env_backend="auto",
        use_packed=True,
        use_triton_step=True,
        use_bf16=use_bf16,
        use_compile=False,
        deferred_value=True,
        use_pinned_pool=True,
        use_cuda_graph=True,
        use_full_compile=True,
        manual_gc_every=1,
        seed=42,
        save_latest_path=str(latest_ckpt),
        save_best_path=str(best_ckpt),
        progress_json_path=str(prog_json),
    )
    assert gc.isenabled()
    _, _, s1 = train_spire_arm_l3(cfg1, device=dev, log_prefix="[TEST-ROUTEA-P1] ")
    assert gc.isenabled(), "GC was not re-enabled after train_spire_arm_l3!"
    assert s1["total_decisions"] == 256
    assert s1["deferred_value"] is True
    assert s1["use_pinned_pool"] is True
    assert s1["final_eval"] is not None and s1["final_eval"]["n_seeds"] == 2
    assert latest_ckpt.exists() and best_ckpt.exists() and prog_json.exists()

    pb1 = s1["perf_breakdown"]
    assert pb1["t_val_s"] > 0.0
    assert "val" in pb1["ms_per_iter"] and pb1["ms_per_iter"]["val"] > 0.0
    assert pb1["iters_run"] == 2
    assert pb1["session_decisions"] == 256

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

    # Phase 2: Lossless resume 256 -> 512 decisions
    cfg2 = dataclasses.replace(cfg1, total_decisions=512, manual_gc_every=2)
    _, _, s2 = train_spire_arm_l3(
        cfg2, device=dev, resume_ckpt=str(latest_ckpt), log_prefix="[TEST-ROUTEA-P2] "
    )
    assert gc.isenabled(), "GC was not re-enabled after resumed train_spire_arm_l3!"
    assert s2["total_decisions"] == 512
    assert s2["perf_breakdown"]["session_decisions"] == 256
    assert s2["perf_breakdown"]["iters_run"] == 2
    assert s2["perf_breakdown"]["t_val_s"] > 0.0
    assert len(s2["eval_history"]) >= 2
    print(f"\n[PERF ROUTE-A P1] {s1['perf_breakdown']}", flush=True)
    print(f"[PERF ROUTE-A P2] {s2['perf_breakdown']}", flush=True)


def test_policy_only_pool_with_a1_runners() -> None:
    """Verify A1 `CompiledPackedRolloutStep` & `CudaGraphRolloutRunner` consume policy-only pinned batches."""
    from ruleshift.sts2.fast_trainer import (
        _try_import_compiled_rollout_step,
        _try_import_cuda_graph_runner,
    )

    cs_cls = _try_import_compiled_rollout_step()
    cg_cls = _try_import_cuda_graph_runner()
    if cs_cls is None and cg_cls is None:
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
        else torch.float32
    )
    B = 4
    model = build_spire_model("a10", seed=7, **PRESET_1M).to(dev)
    model.eval()
    pool = PinnedStagingPool(dev, n_slots=2)

    vec = SpireVecEnv(B, character="Ironclad", ascension=0, seed_base=72000, n_workers=0)
    try:
        toks, fb_np = vec.reset()
        h = row_batch_to_compact_packed(toks_to_row_batch(toks))
        rst_np = np.ones((B,), dtype=bool)
        pb_pol = upload_compact_packed_policy_only(h, dev, pool, slot=0)
        fb_t, rst_t = upload_step_scalars(fb_np, rst_np, dev, pool, slot=0)

        with torch.no_grad():
            m_ref = model.init_memory(B, dev)
            torch.manual_seed(99)
            out_ref, m_ref_n = forward_step_packed(
                model, pb_pol, fb_t, rst_t, m_ref, compute_value=False, inplace=True
            )
            act_ref = torch.multinomial(torch.softmax(out_ref.logits, dim=-1), 1).squeeze(-1)
            logp_ref = torch.gather(out_ref.logp, 1, act_ref[:, None]).squeeze(-1)
            m_ref_n = model.record_step_action(m_ref_n, out_ref, act_ref)

            if cs_cls is not None:
                runner_cs = cs_cls(
                    model,
                    compute_value=False,
                    use_triton_step=True,
                    attn_mode="auto",
                    use_compile=False,
                    amp_dtype=amp_dtype,
                )
                m_cs = model.init_memory(B, dev)
                torch.manual_seed(99)
                act_cs, logp_cs, val_cs, m_cs_n = runner_cs.step_and_sample(pb_pol, fb_t, rst_t, m_cs)
                assert val_cs is None
                assert torch.equal(act_cs, act_ref)
                assert float((logp_cs - logp_ref).abs().max().item()) < 1e-4
                assert m_cs_n is not None and m_ref_n is not None
                assert float((m_cs_n.prev_act_h - m_ref_n.prev_act_h).abs().max().item()) < 1e-4

            if cg_cls is not None:
                runner_cg = cg_cls(
                    model,
                    batch_size=B,
                    use_triton_step=True,
                    attn_mode="auto",
                    amp_dtype=amp_dtype,
                    enable_graph=True,
                    fallback_compile=False,
                )
                m_cg = model.init_memory(B, dev)
                torch.manual_seed(99)
                act_cg, logp_cg, val_cg, m_cg_n = runner_cg.step_and_sample(pb_pol, fb_t, rst_t, m_cg)
                assert val_cg is None
                assert torch.equal(act_cg, act_ref)
                assert float((logp_cg - logp_ref).abs().max().item()) < 1e-4
                assert m_cg_n is not None and m_ref_n is not None
                assert float((m_cg_n.prev_act_h - m_ref_n.prev_act_h).abs().max().item()) < 1e-4
                runner_cg.clear_graphs()
    finally:
        pool.synchronize_all()
        vec.close()

