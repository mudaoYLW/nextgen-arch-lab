"""Unit & Verification Tests for Route A Full-Graph Compile & Bucketed CUDA Graph Rollout.

Verifies:
  1. `compute_aux=False` matches `compute_aux=True` with EXACT `0.0` diff on `logits`, `logp`,
     `v_combat`, `v_run`, `value`, `h_state_raw`, `h_opts_raw`, and all memory tensors across
     all 4 arms (`base`, `lv6`, `gdn`, `a10`), plus `compute_value_only_packed` exact parity.
  2. `CompiledPackedRolloutStep` (`forward_only` & `step_and_sample`, with `compute_value=False`
     and `True`) matches `forward_step_packed` to `< 1e-5` across all 4 arms on real `sts2_rs`
     multi-step sequences with mid-run resets & ring-buffer wrap, adds ZERO parameters, and
     traces as a single break-free Dynamo graph with stable `dynamic=True` compilation.
  3. `pad_sparse_packed_to_bucket` + `forward_bucketed_step` + `CudaGraphRolloutRunner` dummy-tail
     padding isolation under extreme padding ratios (e.g. `N_real ~ 180` -> `N_b = 1024` with
     multiple full, partial, and zero-length dummy rows, unused pool & class entries, `A_b > pb.n_opt`,
     and shrink-reuse into the same static bucket buffers!) matches unpadded `forward_step_packed`
     to `< 1e-5` on `logits`, `logp`, `M_lin`, `epi_haz`, `epi_k`, `epi_v` across ALL 4 arms.
  4. `CudaGraphRolloutRunner` transparent fallback on CPU (`step_and_sample`, `clear_graphs`,
     irregular batch sizes, and strict `no-SL` PRIV invariance).
"""

from __future__ import annotations

import os
import sys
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

from ppo.e2e import net as e2e_net

from ruleshift.sts2.cuda_graph_rollout import (
    CudaGraphRolloutRunner,
    _alloc_bucket_buffers,
    copy_sparse_packed_into_bucket_buffers,
    forward_bucketed_step,
    pad_sparse_packed_to_bucket,
    select_rollout_bucket,
)
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.packed_model import (
    CompiledPackedRolloutStep,
    _entity_trunk_packed,
    compile_packed_trunk,
    compute_value_only_packed,
    forward_step_packed,
)
from ruleshift.sts2.packed_types import compact_packed_to_gpu, row_batch_to_compact_packed
from ruleshift.sts2.triton_step_ops import trimem_forward_step_fused


def _collect_real_toks(n_envs: int, steps: int, seed_base: int = 34567):
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, fb = vec.reset()
        rst = np.ones(n_envs, dtype=bool)
        grid = [[] for _ in range(n_envs)]
        fbs, rsts, acts = [], [], []
        rng = np.random.default_rng(29)
        for _ in range(steps):
            for i in range(n_envs):
                grid[i].append(toks[i])
            fbs.append(fb.copy())
            rsts.append(rst.copy())
            a = np.asarray(
                [int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)],
                dtype=np.int64,
            )
            acts.append(a)
            toks, _, dones, fb, _, _ = vec.step(a)
            rst = dones
        return (
            grid,
            np.stack(fbs, axis=1),
            np.stack(rsts, axis=1),
            np.stack(acts, axis=1),
        )
    finally:
        vec.close()


def _toks_to_sparse_packed(toks, device: str = "cpu", opt_buckets=e2e_net.OPT_BUCKETS):
    rb = toks_to_row_batch(toks)
    cph = row_batch_to_compact_packed(rb)
    return compact_packed_to_gpu(cph, device, opt_buckets=opt_buckets, pin=False)


def _small_kw(seed: int = 42, epi_bank_size: int = 8) -> dict:
    return dict(
        seed=seed,
        dim=96,
        n_heads=3,
        n_layers=4,
        ffn=192,
        num_hidden=128,
        head_hidden=80,
        epi_bank_size=epi_bank_size,
    )


# =============================================================================
# Test 1: `compute_aux=False` matches `compute_aux=True` (EXACT `0.0` diff!)
#         + `compute_value_only_packed` exact parity across all 4 arms
# =============================================================================


@pytest.mark.parametrize("arch", ("base", "lv6", "gdn", "a10"))
@pytest.mark.parametrize("compute_value", (True, False))
def test_compute_aux_false_exact_parity_all_arms(arch: str, compute_value: bool) -> None:
    torch.manual_seed(101)
    B, L = 3, 10
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=8100)
    rsts[1, 5] = True  # Mid-run reset after memory warms up

    m = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=8)).eval()
    st_aux = m.init_memory(B, "cpu")
    st_noaux = st_aux.clone() if st_aux is not None else None

    with torch.no_grad():
        for t in range(L):
            step_toks = [grid[b][t] for b in range(B)]
            pb = _toks_to_sparse_packed(step_toks, "cpu")
            fb_t = torch.from_numpy(fbs[:, t])
            rst_t = torch.from_numpy(rsts[:, t])
            act_t = torch.from_numpy(acts[:, t])

            o_aux, st_aux = forward_step_packed(
                m,
                pb,
                fb_t,
                rst_t,
                st_aux,
                compute_value=compute_value,
                compute_aux=True,
                inplace=True,
                use_triton_step=True,
            )
            o_noaux, st_noaux = forward_step_packed(
                m,
                pb,
                fb_t,
                rst_t,
                st_noaux,
                compute_value=compute_value,
                compute_aux=False,
                inplace=True,
                use_triton_step=True,
            )

            assert o_noaux.aux_pred.numel() == 0
            assert o_noaux.aux_epi_pred is None

            valid = pb.opt_mask
            assert float((o_aux.logits[valid] - o_noaux.logits[valid]).abs().max().item()) == 0.0
            assert float((o_aux.logp[valid] - o_noaux.logp[valid]).abs().max().item()) == 0.0
            assert float((o_aux.v_combat - o_noaux.v_combat).abs().max().item()) == 0.0
            assert float((o_aux.v_run - o_noaux.v_run).abs().max().item()) == 0.0
            assert float((o_aux.value - o_noaux.value).abs().max().item()) == 0.0
            assert float((o_aux.h_state_raw - o_noaux.h_state_raw).abs().max().item()) == 0.0
            assert float((o_aux.h_opts_raw - o_noaux.h_opts_raw).abs().max().item()) == 0.0

            if st_aux is not None and st_noaux is not None:
                assert float((st_aux.M_lin - st_noaux.M_lin).abs().max().item()) == 0.0
                assert torch.equal(st_aux.cur_rid, st_noaux.cur_rid)
                if arch == "a10":
                    assert float((st_aux.epi_k - st_noaux.epi_k).abs().max().item()) == 0.0
                    assert float((st_aux.epi_v - st_noaux.epi_v).abs().max().item()) == 0.0
                    assert float((st_aux.epi_w - st_noaux.epi_w).abs().max().item()) == 0.0
                    assert float((st_aux.epi_haz - st_noaux.epi_haz).abs().max().item()) == 0.0
                    assert torch.equal(st_aux.epi_rid, st_noaux.epi_rid)
                    assert torch.equal(st_aux.epi_ptr, st_noaux.epi_ptr)

            # Also verify `compute_value_only_packed` matches `forward_step_packed(..., compute_value=True)`
            if compute_value and t in (0, 6):
                x_res, h_state, h_opts_dense, _ = _entity_trunk_packed(m, pb)
                if m.run_mem is not None:
                    # Use pre-step state? Compare directly with freshly built aug from a clean clone
                    st_val = st_aux.clone() if st_aux is not None else None
                    assert st_val is not None
                    o_vref, _ = forward_step_packed(
                        m, pb, fb_t, rst_t, st_val.clone(), compute_value=True, compute_aux=False, inplace=False
                    )
                    h_state_aug, _, _ = trimem_forward_step_fused(
                        m.run_mem, h_state, h_opts_dense, fb_t, rst_t, st_val.clone(), inplace=False
                    )
                    v_only = compute_value_only_packed(m, pb, x_res, h_state, h_state_aug)
                    assert float((o_vref.value - v_only).abs().max().item()) == 0.0
                else:
                    v_only = compute_value_only_packed(m, pb, x_res, h_state, h_state)
                    assert float((o_aux.value - v_only).abs().max().item()) == 0.0

            st_aux = m.record_step_action(st_aux, o_aux, act_t)
            st_noaux = m.record_step_action(st_noaux, o_noaux, act_t)


# =============================================================================
# Test 2: `CompiledPackedRolloutStep` matches `forward_step_packed` (`< 1e-5`)
#         across all 4 arms on real `sts2_rs` batches + Dynamo single-graph check
# =============================================================================


@pytest.mark.parametrize("arch", ("base", "lv6", "gdn", "a10"))
@pytest.mark.parametrize("compute_value", (False, True))
def test_compiled_packed_rollout_step_matches_forward_step_packed_all_arms(
    arch: str, compute_value: bool
) -> None:
    torch.manual_seed(202)
    B, L = 3, 11
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=8200)
    rsts[2, 5] = True  # Mid-run reset + bank wrap (L=11 > epi_bank_size=8)

    m = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=8)).eval()
    n_params_before = m.num_parameters()
    sd_keys_before = list(m.state_dict().keys())

    # Also verify upgraded `compile_packed_trunk` is safe on CPU and preserves state_dict
    compile_packed_trunk(m, compile_stems_and_heads=True)
    runner = CompiledPackedRolloutStep(
        m,
        compute_value=compute_value,
        use_triton_step=True,
        attn_mode="auto",
        use_compile=True,
        amp_dtype=torch.float32,
    )
    assert m.num_parameters() == n_params_before
    assert list(m.state_dict().keys()) == sd_keys_before

    st_ref = m.init_memory(B, "cpu")
    st_cmp = st_ref.clone() if st_ref is not None else None
    st_samp = st_ref.clone() if st_ref is not None else None

    with torch.no_grad():
        for t in range(L):
            step_toks = [grid[b][t] for b in range(B)]
            pb = _toks_to_sparse_packed(step_toks, "cpu")
            fb_t = torch.from_numpy(fbs[:, t])
            rst_t = torch.from_numpy(rsts[:, t])
            act_t = torch.from_numpy(acts[:, t])

            # 2a. Deterministic forward_only parity vs forward_step_packed
            o_ref, st_ref = forward_step_packed(
                m,
                pb,
                fb_t,
                rst_t,
                st_ref,
                compute_value=compute_value,
                compute_aux=False,
                inplace=True,
                use_triton_step=True,
            )
            o_cmp, st_cmp = runner.forward_only(pb, fb_t, rst_t, st_cmp, inplace=True)

            valid = pb.opt_mask
            logit_err = float((o_ref.logits[valid] - o_cmp.logits[valid]).abs().max().item())
            logp_err = float((o_ref.logp[valid] - o_cmp.logp[valid]).abs().max().item())
            val_err = float((o_ref.value - o_cmp.value).abs().max().item())
            assert logit_err < 1e-5, f"{arch} cv={compute_value} t={t} logit_err={logit_err}"
            assert logp_err < 1e-5, f"{arch} cv={compute_value} t={t} logp_err={logp_err}"
            assert val_err < 1e-5, f"{arch} cv={compute_value} t={t} val_err={val_err}"
            assert float((o_ref.v_combat - o_cmp.v_combat).abs().max().item()) < 1e-5
            assert float((o_ref.v_run - o_cmp.v_run).abs().max().item()) < 1e-5

            if st_ref is not None and st_cmp is not None:
                assert float((st_ref.M_lin - st_cmp.M_lin).abs().max().item()) < 1e-5
                assert torch.equal(st_ref.cur_rid, st_cmp.cur_rid)
                if arch == "a10":
                    assert float((st_ref.epi_haz - st_cmp.epi_haz).abs().max().item()) < 1e-5
                    assert float((st_ref.epi_k - st_cmp.epi_k).abs().max().item()) < 1e-5
                    assert float((st_ref.epi_v - st_cmp.epi_v).abs().max().item()) < 1e-5
                    assert float((st_ref.epi_w - st_cmp.epi_w).abs().max().item()) < 1e-5
                    assert torch.equal(st_ref.epi_rid, st_cmp.epi_rid)
                    assert torch.equal(st_ref.epi_ptr, st_cmp.epi_ptr)

            # 2b. End-to-end step_and_sample check (matching same RNG seed!)
            st_ref_s = st_samp.clone() if st_samp is not None else None
            o_ref_s, st_ref_s = forward_step_packed(
                m,
                pb,
                fb_t,
                rst_t,
                st_ref_s,
                compute_value=compute_value,
                compute_aux=False,
                inplace=True,
                use_triton_step=True,
            )
            torch.manual_seed(9000 + t)
            probs_ref = torch.softmax(o_ref_s.logits, dim=-1)
            act_ref = torch.multinomial(probs_ref, num_samples=1).squeeze(-1)
            lp_ref = torch.gather(o_ref_s.logp, 1, act_ref[:, None]).squeeze(-1)
            st_ref_s = m.record_step_action(st_ref_s, o_ref_s, act_ref)

            torch.manual_seed(9000 + t)
            act_s, lp_s, val_s, st_samp = runner.step_and_sample(pb, fb_t, rst_t, st_samp)
            assert act_s.dtype == torch.int64 and act_s.shape == (B,)
            assert lp_s.dtype == torch.float32 and lp_s.shape == (B,)
            assert (act_s >= 0).all() and (act_s < pb.n_classes).all()
            assert torch.equal(act_s, act_ref), f"{arch} t={t} sampled action mismatch"
            assert float((lp_s - lp_ref).abs().max().item()) < 1e-5
            if compute_value:
                assert val_s is not None and val_s.shape == (B,)
                assert float((val_s - o_ref_s.value).abs().max().item()) < 1e-5
            else:
                assert val_s is None

            if st_ref_s is not None and st_samp is not None:
                assert float((st_ref_s.prev_act_h - st_samp.prev_act_h).abs().max().item()) < 1e-5
                assert float((st_ref_s.prev_state_h - st_samp.prev_state_h).abs().max().item()) < 1e-5
                assert float((st_ref_s.M_lin - st_samp.M_lin).abs().max().item()) < 1e-5

            st_ref = m.record_step_action(st_ref, o_ref, act_t)
            st_cmp = m.record_step_action(st_cmp, o_cmp, act_t)


def test_compiled_packed_rollout_step_dynamo_single_graph_and_stable_dynamic() -> None:
    """Verify ZERO Dynamo graph breaks and bounded dynamic=True compilations across real STS2 steps."""
    B, L = 4, 6
    grid, fbs, rsts, _ = _collect_real_toks(n_envs=B, steps=L, seed_base=8300)
    m = build_spire_model("a10", **_small_kw(seed=42, epi_bank_size=16)).eval()
    runner = CompiledPackedRolloutStep(
        m, compute_value=False, use_triton_step=True, attn_mode="pad", use_compile=False
    )
    runner._ensure_fns(torch.device("cpu"))
    assert runner._eager_step_fn is not None

    # 1. Zero graph breaks on real STS2 step
    pb0 = _toks_to_sparse_packed([grid[b][0] for b in range(B)], "cpu")
    st0 = m.init_memory(B, "cpu")
    args0, _ = runner._pack_args(
        pb0, torch.from_numpy(fbs[:, 0]), torch.from_numpy(rsts[:, 0]), st0, clone_state=True
    )
    expl = torch._dynamo.explain(runner._eager_step_fn)(*args0)
    assert expl.graph_count == 1, f"Expected 1 full graph, got {expl.graph_count}: {expl.break_reasons}"
    assert len(expl.break_reasons) == 0, f"Unexpected Dynamo breaks: {expl.break_reasons}"

    # 2. Verify dynamic=True does NOT recompile per step as N, C, P vary across real STS2 steps
    compile_calls = [0]

    def _counting_backend(gm, example_inputs):
        compile_calls[0] += 1
        return gm.forward

    torch._dynamo.reset()
    cfn = torch.compile(runner._eager_step_fn, dynamic=True, fullgraph=True, backend=_counting_backend)
    st = m.init_memory(B, "cpu")
    with torch.no_grad():
        for t in range(L):
            pb = _toks_to_sparse_packed([grid[b][t] for b in range(B)], "cpu")
            args, st = runner._pack_args(
                pb, torch.from_numpy(fbs[:, t]), torch.from_numpy(rsts[:, t]), st, clone_state=False
            )
            act_t, logp_t = cfn(*args)
            assert act_t.shape == (B,) and logp_t.shape == (B,)
            assert torch.isfinite(logp_t).all()
    # At most 1-2 dynamic compilations (never 1-per-step across 6 distinct shapes!)
    assert compile_calls[0] <= 3, f"Too many recompilations ({compile_calls[0]}) over {L} steps"


# =============================================================================
# Test 3: `pad_sparse_packed_to_bucket` + `CudaGraphRolloutRunner` Dummy-Tail
#         Padding Isolation (`< 1e-5` across ALL 4 arms under extreme padding!)
# =============================================================================


@pytest.mark.parametrize("arch", ("base", "lv6", "gdn", "a10"))
def test_bucket_dummy_tail_isolation_extreme_padding_all_arms(arch: str) -> None:
    torch.manual_seed(303)
    B, L = 4, 11
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=8400)
    rsts[1, 5] = True  # Mid-run reset + bank wrap (L=11 > epi_bank_size=8)

    m = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=8)).eval()
    runner = CudaGraphRolloutRunner(
        m,
        batch_size=B,
        use_triton_step=True,
        attn_mode="auto",
        amp_dtype=torch.bfloat16,
        enable_graph=True,
        fallback_compile=False,
    )

    st_ref = m.init_memory(B, "cpu")
    st_pad_a = st_ref.clone() if st_ref is not None else None
    st_pad_b = st_ref.clone() if st_ref is not None else None

    # Allocate one persistent static bucket buffer to also test reuse across shrinking/growing steps!
    reuse_N_b, reuse_C_b, reuse_P_b, reuse_A_b, reuse_ml_b = 1024, 512, 512, 32, 128
    static_bpb, static_dummy_offsets = _alloc_bucket_buffers(
        B, reuse_N_b, reuse_C_b, reuse_P_b, reuse_A_b, reuse_ml_b, torch.device("cpu")
    )
    st_reuse = st_ref.clone() if st_ref is not None else None

    with torch.no_grad():
        for t in range(L):
            step_toks = [grid[b][t] for b in range(B)]
            pb = _toks_to_sparse_packed(step_toks, "cpu")
            fb_t = torch.from_numpy(fbs[:, t])
            rst_t = torch.from_numpy(rsts[:, t])
            act_t = torch.from_numpy(acts[:, t])

            n_real_tok = int(pb.cat.shape[0])
            c_real = int(pb.cls_tok.shape[0])
            p_real = int(pb.pool_tok.shape[0])
            assert n_real_tok < 1024, f"Expected extreme padding ratio, got n_real_tok={n_real_tok}"

            # Unpadded reference
            o_ref, st_ref = forward_step_packed(
                m,
                pb,
                fb_t,
                rst_t,
                st_ref,
                compute_value=False,
                compute_aux=False,
                inplace=True,
                use_triton_step=True,
            )

            # Case A: Extreme padding via `pad_sparse_packed_to_bucket` + `forward_bucketed_step`
            # (N_real ~ 150-250 padded into N_b=1024, C_b=512, P_b=512, A_b=max(pb.n_opt, 16), max_len_b=128)
            A_a = max(pb.n_opt, 16)
            ml_a = max(128, pb.max_len)
            bpb_a = pad_sparse_packed_to_bucket(pb, 1024, 512, 512, A_a, ml_a)

            # Verify structural dummy-tail invariants!
            assert bpb_a.cu.shape == (B + bpb_a.n_dummy_rows + 1,)
            assert torch.equal(bpb_a.cu[: B + 1], pb.cu)
            assert int(bpb_a.cu[-1].item()) == 1024
            row_lens = bpb_a.cu.diff()
            assert int(row_lens.min().item()) >= 0
            assert int(row_lens.max().item()) <= ml_a
            assert (bpb_a.pool_tok[p_real:] == 1023).all()
            assert (bpb_a.pool_vid[p_real:] == 0).all()
            assert (bpb_a.pool_w[p_real:] == 0.0).all()
            assert (bpb_a.cls_tok[c_real:] == 1023).all()
            assert (bpb_a.cls_row[c_real:] == B).all()
            assert (bpb_a.cls_dst[c_real:] == B * A_a).all()
            assert not bool(bpb_a.is_combat_pad[B].item())

            logits_a, logp_a, hs_a, ho_a, st_pad_a = forward_bucketed_step(
                m, bpb_a, fb_t, rst_t, st_pad_a, inplace=True, use_triton_step=True, attn_mode="auto"
            )
            if st_pad_a is not None:
                st_pad_a.prev_state_h.copy_(hs_a)

            # Case B: `CudaGraphRolloutRunner.forward_only` with forced multi-dummy-row bucket
            # (`max_len_b=64` when possible -> D_MAX=16 dummy rows, `A_b=32 > pb.n_opt`!)
            ml_b = 64 if pb.max_len <= 64 else max(128, pb.max_len)
            o_b, st_pad_b = runner.forward_only(
                pb, fb_t, rst_t, st_pad_b, bucket=(1024, 512, 512, 32, ml_b), inplace=True
            )

            # Case C: Repeated in-place reuse of ONE static bucket buffer across growing/shrinking steps!
            copy_sparse_packed_into_bucket_buffers(pb, static_bpb, static_dummy_offsets)
            logits_r, logp_r, hs_r, ho_r, st_reuse = forward_bucketed_step(
                m,
                static_bpb,
                fb_t,
                rst_t,
                st_reuse,
                inplace=True,
                use_triton_step=True,
                attn_mode="auto",
            )
            if st_reuse is not None:
                st_reuse.prev_state_h.copy_(hs_r)

            valid = pb.opt_mask
            n_opt_ref = pb.n_opt
            for tag, lg, lp, st_p in (
                ("pad_a", logits_a, logp_a, st_pad_a),
                ("runner_b", o_b.logits, o_b.logp, st_pad_b),
                ("reuse_c", logits_r, logp_r, st_reuse),
            ):
                # Slice [:n_opt_ref] to compare against unpadded width, AND verify extra padded cols are -inf!
                lg_real = lg[:, :n_opt_ref]
                lp_real = lp[:, :n_opt_ref]
                if lg.shape[1] > n_opt_ref:
                    assert torch.isneginf(lg[:, n_opt_ref:]).all(), f"{tag} non--inf extra option col!"

                logit_err = float((o_ref.logits[valid] - lg_real[valid]).abs().max().item())
                logp_err = float((o_ref.logp[valid] - lp_real[valid]).abs().max().item())
                assert logit_err < 1e-5, f"{arch}/{tag}/t={t} logit_err={logit_err}"
                assert logp_err < 1e-5, f"{arch}/{tag}/t={t} logp_err={logp_err}"

                if st_ref is not None and st_p is not None:
                    m_err = float((st_ref.M_lin - st_p.M_lin).abs().max().item())
                    assert m_err < 1e-5, f"{arch}/{tag}/t={t} M_lin diff={m_err}"
                    assert torch.equal(st_ref.cur_rid, st_p.cur_rid)
                    if arch == "a10":
                        haz_err = float((st_ref.epi_haz - st_p.epi_haz).abs().max().item())
                        k_err = float((st_ref.epi_k - st_p.epi_k).abs().max().item())
                        v_err = float((st_ref.epi_v - st_p.epi_v).abs().max().item())
                        w_err = float((st_ref.epi_w - st_p.epi_w).abs().max().item())
                        assert haz_err < 1e-5, f"{arch}/{tag}/t={t} epi_haz diff={haz_err}"
                        assert k_err < 1e-5, f"{arch}/{tag}/t={t} epi_k diff={k_err}"
                        assert v_err < 1e-5, f"{arch}/{tag}/t={t} epi_v diff={v_err}"
                        assert w_err < 1e-5, f"{arch}/{tag}/t={t} epi_w diff={w_err}"
                        assert torch.equal(st_ref.epi_rid, st_p.epi_rid)
                        assert torch.equal(st_ref.epi_ptr, st_p.epi_ptr)

            # Advance prev_act_h identically across reference and all padded paths
            st_ref = m.record_step_action(st_ref, o_ref, act_t)
            if st_pad_a is not None and ho_a is not None:
                idx = act_t.clamp(0, ho_a.shape[1] - 1)[:, None, None].expand(B, 1, m.cfg.dim)
                st_pad_a.prev_act_h.copy_(torch.gather(ho_a, 1, idx).squeeze(1))
            st_pad_b = m.record_step_action(st_pad_b, o_b, act_t)
            if st_reuse is not None and ho_r is not None:
                idx = act_t.clamp(0, ho_r.shape[1] - 1)[:, None, None].expand(B, 1, m.cfg.dim)
                st_reuse.prev_act_h.copy_(torch.gather(ho_r, 1, idx).squeeze(1))


def test_cuda_graph_rollout_runner_fallback_bucket_selection_and_priv_invariance() -> None:
    """Verify CPU fallback, irregular batch sizes, clear_graphs, bucket selection, and strict no-SL."""
    B = 4
    grid, fbs, rsts, _ = _collect_real_toks(n_envs=B, steps=3, seed_base=8500)
    step_toks = [grid[b][0] for b in range(B)]
    pb = _toks_to_sparse_packed(step_toks, "cpu")
    fb_t = torch.from_numpy(fbs[:, 0])
    rst_t = torch.from_numpy(rsts[:, 0])

    # 1. Bucket selection
    bk = select_rollout_bucket(pb)
    assert bk is not None
    N_b, C_b, P_b, A_b, max_len_b = bk
    assert N_b >= int(pb.cat.shape[0]) + 1
    assert C_b >= int(pb.cls_tok.shape[0])
    assert P_b >= int(pb.pool_tok.shape[0])
    assert A_b >= pb.n_opt
    assert max_len_b >= pb.max_len

    # 2. CPU fallback in CudaGraphRolloutRunner.step_and_sample (including irregular batch size!)
    m = build_spire_model("a10", **_small_kw(seed=42, epi_bank_size=16)).eval()
    runner = CudaGraphRolloutRunner(
        m,
        batch_size=B,
        use_triton_step=True,
        attn_mode="auto",
        amp_dtype=torch.bfloat16,
        enable_graph=True,
        fallback_compile=True,
    )
    st = m.init_memory(B, "cpu")
    act_t, logp_t, val_t, st = runner.step_and_sample(pb, fb_t, rst_t, st)
    assert act_t.shape == (B,) and act_t.dtype == torch.int64
    assert logp_t.shape == (B,) and logp_t.dtype == torch.float32
    assert val_t is None
    assert st is not None
    assert (act_t >= 0).all() and (act_t < pb.n_classes).all()
    assert torch.isfinite(logp_t).all()
    assert runner.fallback_calls == 1
    assert runner.graph_hits == 0

    # Irregular batch size (B_sub = 2 != batch_size = 4) also falls back cleanly
    pb_sub = _toks_to_sparse_packed(step_toks[:2], "cpu")
    act_sub, lp_sub, val_sub, st_sub = runner.step_and_sample(
        pb_sub, fb_t[:2], rst_t[:2], m.init_memory(2, "cpu")
    )
    assert act_sub.shape == (2,) and lp_sub.shape == (2,) and val_sub is None and st_sub is not None
    assert runner.fallback_calls == 2

    runner.clear_graphs()

    # 3. Strict no-SL PRIV invariance (EXACT 0.0 diff when corrupting all PRIV tensors!)
    pb_corrupt = _toks_to_sparse_packed(step_toks, "cpu")
    pb_corrupt.pcat = torch.zeros_like(pb_corrupt.pcat)
    pb_corrupt.pcont = torch.randn_like(pb_corrupt.pcont) * 99.0
    pb_corrupt.psec = torch.zeros_like(pb_corrupt.psec)
    pb_corrupt.ppool_tok = torch.zeros_like(pb_corrupt.ppool_tok)
    pb_corrupt.ppool_vid = torch.ones_like(pb_corrupt.ppool_vid)
    pb_corrupt.ppool_w = torch.randn_like(pb_corrupt.ppool_w).abs() * 20.0

    cstep = CompiledPackedRolloutStep(m, compute_value=False, use_triton_step=True, use_compile=True)
    with torch.no_grad():
        o1, _ = cstep.forward_only(pb, fb_t, rst_t, m.init_memory(B, "cpu"))
        o2, _ = cstep.forward_only(pb_corrupt, fb_t, rst_t, m.init_memory(B, "cpu"))
        assert float((o1.logits[pb.opt_mask] - o2.logits[pb.opt_mask]).abs().max().item()) == 0.0

        g1, _ = runner.forward_only(pb, fb_t, rst_t, m.init_memory(B, "cpu"))
        g2, _ = runner.forward_only(pb_corrupt, fb_t, rst_t, m.init_memory(B, "cpu"))
        assert float((g1.logits[pb.opt_mask] - g2.logits[pb.opt_mask]).abs().max().item()) == 0.0
