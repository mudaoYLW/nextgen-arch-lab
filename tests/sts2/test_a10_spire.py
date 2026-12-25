"""Unit & Verification Tests for Real Slay the Spire 2 `A10-SpireNet` 4-Arm Benchmark.

Verifies:
  1. Strict parameter parity across `base`, `lv6`, `gdn`, `a10` (< 5% spread).
  2. Strict `no-SL` guarantee: mutating ALL `PRIV` tensors produces EXACT 0.000000 change
     in policy logits across all 4 architectures.
  3. Exact mathematical equivalence (`< 1e-4`) between streaming `forward_step` (used during
     rollout & evaluation) and parallel `forward_chunk` (used during Recurrent PPO update),
     INCLUDING across mid-chunk run resets on REAL `sts2_rs` decisions!
  4. Exact run-boundary isolation: perturbing Run 0 decisions before `reset=True` causes
     EXACT 0.000000 change in Run 1 logits/values.
  5. Non-zero finite gradients into BOTH System 2 (Delta Scratchpad) and System 3 (Content-
     Overwrite Episodic Attention) parameters.
  6. End-to-end smoke PPO training + paired eval on REAL `sts2_rs` Ironclad A0 runs!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("STS2_GAME_VERSION", "v0.111.0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Wire up spire-mentor's real `ppo.e2e` and ruleshift-lab's `a10_spire`
_ROOT = Path(__file__).resolve().parents[1]
_MENTOR_PY = _ROOT.parent / "spire-mentor" / "sts2-pycli" / "python"
_LV7_DIR = _ROOT / "src"
for _p in (str(_MENTOR_PY), str(_LV7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from ruleshift.sts2.env_pool import SpireVecEnv, evaluate_paired_runs, toks_to_batch
from ruleshift.sts2.model import FEEDBACK_DIM, build_spire_model
from ruleshift.sts2.trainer import TrainConfig, compute_dual_clock_gae, train_spire_arm


def _collect_real_toks(n_envs: int, steps: int, seed_base: int = 12345):
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, fb = vec.reset()
        rst = np.ones(n_envs, dtype=bool)
        grid = [[] for _ in range(n_envs)]
        fbs, rsts, acts = [], [], []
        rng = np.random.default_rng(7)
        for _ in range(steps):
            for i in range(n_envs):
                grid[i].append(toks[i])
            fbs.append(fb.copy())
            rsts.append(rst.copy())
            a = np.asarray([int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)], dtype=np.int64)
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


def test_parameter_parity_all_four_arms() -> None:
    counts = {arch: build_spire_model(arch).num_parameters() for arch in ("base", "lv6", "gdn", "a10")}
    lo, hi = min(counts.values()), max(counts.values())
    spread = (hi - lo) / lo
    assert spread < 0.05, f"Param spread too wide ({spread:.2%}): {counts}"
    # Verify A10 has NO parameter advantage over Lv6
    assert counts["a10"] <= counts["lv6"], f"Expected a10 <= lv6 params, got {counts}"


def test_strict_no_sl_priv_invariance() -> None:
    torch.manual_seed(0)
    grid, fbs, rsts, _ = _collect_real_toks(n_envs=4, steps=1, seed_base=500)
    tb1 = toks_to_batch([grid[i][0] for i in range(4)], "cpu")
    # Clone and heavily corrupt ALL PRIV tensors
    tb2 = toks_to_batch([grid[i][0] for i in range(4)], "cpu")
    tb2.pcat = torch.zeros_like(tb2.pcat)
    tb2.pcont = torch.randn_like(tb2.pcont) * 50.0
    tb2.psec = torch.zeros_like(tb2.psec)
    tb2.ppad = torch.ones_like(tb2.ppad)
    tb2.ppool_cnt = torch.zeros_like(tb2.ppool_cnt)

    for arch in ("base", "lv6", "gdn", "a10"):
        m = build_spire_model(arch, seed=42).eval()
        with torch.no_grad():
            o1, _ = m.forward_step(tb1, torch.from_numpy(fbs[:, 0]), torch.from_numpy(rsts[:, 0]), m.init_memory(4, "cpu"))
            o2, _ = m.forward_step(tb2, torch.from_numpy(fbs[:, 0]), torch.from_numpy(rsts[:, 0]), m.init_memory(4, "cpu"))
        valid = tb1.opt_mask
        diff = float((o1.logits[valid] - o2.logits[valid]).abs().max().item())
        assert diff == 0.0, f"{arch} leaked PRIV into policy logits! max diff = {diff}"


def test_streaming_equals_chunk_parallel_with_mid_chunk_resets() -> None:
    torch.manual_seed(11)
    B, L = 3, 12
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=900)
    # Inject an explicit mid-chunk reset on env 1 at step 5 to stress-test reset isolation!
    rsts[1, 5] = True

    flat_toks = [grid[b][t] for b in range(B) for t in range(L)]
    tb_flat = toks_to_batch(flat_toks, "cpu")
    A_pad = tb_flat.opt_mask.shape[1]

    for arch in ("gdn", "a10"):
        # Use small epi_bank_size=16 so a 2-chunk sequence exercises BOTH non-empty init_state AND ring-buffer wrap!
        m = build_spire_model(arch, seed=42, epi_bank_size=16).eval()
        # First warm up init_state with 10 steps so init_bank is non-empty and ptr=10 -> wraps at step 6 of chunk 2!
        st_warm = m.init_memory(B, "cpu")
        with torch.no_grad():
            for t in range(10):
                tb_w = toks_to_batch([grid[b][t] for b in range(B)], "cpu", len_buckets=(tb_flat.cat.shape[1],), opt_buckets=(A_pad,))
                o_w, st_warm = m.forward_step(tb_w, torch.from_numpy(fbs[:, t]), torch.from_numpy(rsts[:, t]), st_warm, compute_value=False)
                st_warm = m.record_step_action(st_warm, o_w, torch.from_numpy(acts[:, t]))
        init_state = st_warm.clone()
        # Keep chunk 2 starting from non-reset state on env 0 & 2 while env 1 resets mid-chunk!
        rsts_c2 = rsts.copy()
        rsts_c2[:, 0] = False

        # 1. Parallel vectorized chunk forward
        with torch.no_grad():
            out_chunk, state_chunk = m.forward_chunk(
                tb_flat,
                B,
                L,
                torch.from_numpy(acts),
                torch.from_numpy(fbs),
                torch.from_numpy(rsts_c2),
                init_state.clone(),
            )

        # 2. Step-by-step streaming forward
        st = init_state.clone()
        step_logits = []
        step_vals = []
        with torch.no_grad():
            for t in range(L):
                tb_t = toks_to_batch(
                    [grid[b][t] for b in range(B)],
                    "cpu",
                    len_buckets=(tb_flat.cat.shape[1],),
                    opt_buckets=(A_pad,),
                )
                o_t, st = m.forward_step(
                    tb_t,
                    torch.from_numpy(fbs[:, t]),
                    torch.from_numpy(rsts_c2[:, t]),
                    st,
                    compute_value=True,
                )
                st = m.record_step_action(st, o_t, torch.from_numpy(acts[:, t]))
                step_logits.append(o_t.logits)
                step_vals.append(o_t.value)

        stream_logits = torch.stack(step_logits, dim=1)               # [B, L, A_pad]
        chunk_logits = out_chunk.logits.view(B, L, A_pad)
        valid = tb_flat.opt_mask.view(B, L, A_pad)
        max_logit_err = float((stream_logits[valid] - chunk_logits[valid]).abs().max().item())
        max_val_err = float((torch.stack(step_vals, dim=1) - out_chunk.value.view(B, L)).abs().max().item())
        max_M_err = float((st.M_lin - state_chunk.M_lin).abs().max().item())
        assert max_logit_err < 1e-4, f"{arch} streaming vs chunk logit diff: {max_logit_err}"
        assert max_val_err < 1e-4, f"{arch} streaming vs chunk value diff: {max_val_err}"
        assert max_M_err < 1e-5, f"{arch} streaming vs chunk M_lin diff: {max_M_err}"
        if arch == "a10":
            max_haz_err = float((st.epi_haz - state_chunk.epi_haz).abs().max().item())
            assert max_haz_err < 1e-5, f"a10 streaming vs chunk epi_haz diff: {max_haz_err}"


def test_run_boundary_isolation_and_system2_system3_gradients() -> None:
    torch.manual_seed(21)
    B, L = 2, 10
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=1500)
    rsts[:, 5] = True  # Hard run reset at t = 5 for both envs

    flat_toks = [grid[b][t] for b in range(B) for t in range(L)]
    tb_flat = toks_to_batch(flat_toks, "cpu")
    A_pad = tb_flat.opt_mask.shape[1]

    m = build_spire_model("a10", seed=42).train()
    # Perturb Run 0 feedback completely and verify Run 1 (t >= 5) is 100% invariant!
    fbs_pert = fbs.copy()
    fbs_pert[:, :5] += 25.0
    with torch.no_grad():
        o1, _ = m.forward_chunk(tb_flat, B, L, torch.from_numpy(acts), torch.from_numpy(fbs), torch.from_numpy(rsts), m.init_memory(B, "cpu"))
        o2, _ = m.forward_chunk(tb_flat, B, L, torch.from_numpy(acts), torch.from_numpy(fbs_pert), torch.from_numpy(rsts), m.init_memory(B, "cpu"))
    mask_run1 = tb_flat.opt_mask.view(B, L, A_pad)[:, 5:]
    leak = float((o1.logits.view(B, L, A_pad)[:, 5:][mask_run1] - o2.logits.view(B, L, A_pad)[:, 5:][mask_run1]).abs().max().item())
    assert leak == 0.0, f"Run 0 leaked across reset boundary into Run 1! diff={leak}"

    # Verify BOTH System 2 and System 3 receive finite non-zero gradients
    o, _ = m.forward_chunk(tb_flat, B, L, torch.from_numpy(acts), torch.from_numpy(fbs), torch.from_numpy(rsts), m.init_memory(B, "cpu"))
    valid = tb_flat.opt_mask
    loss = o.logits[valid].pow(2).mean() + o.value.pow(2).mean() + o.aux_pred[valid].pow(2).mean()
    loss.backward()
    for name in ("key_proj.weight", "val_proj.weight", "lin_write_proj.weight", "epi_write_proj.weight", "epi_beta_raw", "epi_ridge_raw", "epi_ow_logit", "gate_state", "gate_opt"):
        p = dict(m.run_mem.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {name}"


def test_dual_clock_gae_folds_combat_rewards_into_ooc() -> None:
    # Single run: OOC (t=0, r=0) -> Combat (t=1, r=0.002) -> Combat (t=2, r=0.05) -> OOC (t=3, r=1.0, done=True)
    rew = np.asarray([[0.0, 0.002, 0.05, 1.0]], dtype=np.float32)
    done = np.asarray([[False, False, False, True]], dtype=bool)
    cm = np.asarray([[False, True, True, False]], dtype=bool)
    val = np.asarray([[0.10, 0.20, 0.30, 0.40]], dtype=np.float32)
    nxt = np.asarray([0.0], dtype=np.float32)
    adv, ret = compute_dual_clock_gae(rew, done, cm, val, nxt, gamma=1.0, lam_combat=0.95, lam_run=0.97)
    # OOC at t=3: delta_3 = 1.0 + 0 - 0.4 = 0.6 -> ret_3 = 1.0
    assert abs(ret[0, 3] - 1.0) < 1e-5
    # OOC at t=0: folds R(0->3) = 0 + 0.002 + 0.05 = 0.052, delta_0 = 0.052 + 0.4 - 0.1 = 0.352
    # adv_0 = 0.352 + 0.97 * 0.6 = 0.934
    assert abs(adv[0, 0] - (0.352 + 0.97 * 0.6)) < 1e-5


def test_end_to_end_real_sts2_smoke_training_and_tta() -> None:
    for arch in ("base", "a10"):
        cfg = TrainConfig(
            arch=arch,
            total_decisions=256,
            n_envs=4,
            n_workers=0,
            chunk_len=16,
            minibatch_envs=2,
            ppo_epochs=1,
            eval_n_seeds=2,
            eval_every_decisions=256,
            use_bf16=False,
            use_compile=False,
            seed=42,
        )
        _, ema, summary = train_spire_arm(cfg, device="cpu")
        assert summary["total_decisions"] >= 256
        assert summary["final_eval"] is not None
        assert summary["final_eval"]["n_seeds"] == 2
        if arch == "a10":
            tta = evaluate_paired_runs(ema, [160_000_000, 160_000_001], ascension=10, device="cpu", batch_size=2, persistent_attempts=2)
            assert len(tta["attempts"]) == 2


def test_custom_ops_gradcheck_delta_and_episodic() -> None:
    from ruleshift.sts2.ops import episodic_bank_readout, gated_delta_scan

    torch.manual_seed(7)
    # 1. Exact float64 gradcheck on a10_spire::gated_delta_scan with mid-chunk resets!
    B, H, L, D = 2, 2, 5, 4
    M0 = torch.randn((B, H, D, D), dtype=torch.float64, requires_grad=True)
    K = torch.nn.functional.normalize(torch.randn((B, H, L, D), dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    V = torch.randn((B, H, L, D), dtype=torch.float64, requires_grad=True)
    KEEP = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0, 1.0]], dtype=torch.float64)
    W = (torch.sigmoid(torch.randn((B, H, L), dtype=torch.float64)) * KEEP[:, None, :]).detach().requires_grad_(True)
    G = torch.sigmoid(torch.randn((B, H, L), dtype=torch.float64)).detach().requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda m0, k, v, w, g: gated_delta_scan(m0, k, v, w, g, KEEP, use_custom_op=True),
        (M0, K, V, W, G),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. Exact float64 gradcheck on a10_spire::episodic_bank_readout!
    NQ, M = 3, 6
    Q = (torch.nn.functional.normalize(torch.randn((B, H, L, NQ, D), dtype=torch.float64), dim=-1) * 0.95).detach().requires_grad_(True)
    Kb = (torch.nn.functional.normalize(torch.randn((B, H, M, D), dtype=torch.float64), dim=-1) * 0.95).detach().requires_grad_(True)
    Vb = torch.randn((B, H, M, D), dtype=torch.float64, requires_grad=True)
    EW = torch.rand((B, H, L, M), dtype=torch.float64, requires_grad=True)
    BETA = torch.tensor([2.5, 4.0], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda q, kb, vb, ew, bt: episodic_bank_readout(q, kb, vb, ew, bt, use_custom_op=True),
        (Q, Kb, Vb, EW, BETA),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_inplace_streaming_equals_outofplace_and_custom_op_chunk() -> None:
    B, L = 2, 6
    tok_grid, fb_np, reset_np, actions_np = _collect_real_toks(B, L, seed_base=98765)
    reset_np[0, 3] = True

    m = build_spire_model("a10", seed=19, dim=96, n_heads=3, n_layers=4, ffn=192, num_hidden=128, head_hidden=80, epi_bank_size=16, use_custom_ops=True)
    m.eval()

    st_oop = m.init_memory(B, "cpu")
    st_inp = st_oop.clone()
    logits_oop, logits_inp = [], []
    with torch.no_grad():
        for t in range(L):
            tb = toks_to_batch([tok_grid[b][t] for b in range(B)], "cpu")
            fb_t = torch.from_numpy(fb_np[:, t])
            rst_t = torch.from_numpy(reset_np[:, t])
            act_t = torch.from_numpy(actions_np[:, t])

            o1, st_oop = m.forward_step(tb, fb_t, rst_t, st_oop, compute_value=False, inplace=False)
            st_oop = m.record_step_action(st_oop, o1, act_t)
            logits_oop.append(o1.logits)

            o2, st_inp = m.forward_step(tb, fb_t, rst_t, st_inp, compute_value=False, inplace=True)
            st_inp = m.record_step_action(st_inp, o2, act_t)
            logits_inp.append(o2.logits)

        flat = [tok_grid[b][t] for b in range(B) for t in range(L)]
        tb_flat = toks_to_batch(flat, "cpu")
        o_chunk, st_chunk = m.forward_chunk(
            tb_flat, B, L,
            torch.from_numpy(actions_np),
            torch.from_numpy(fb_np),
            torch.from_numpy(reset_np),
            m.init_memory(B, "cpu"),
        )

    A_c = o_chunk.logits.shape[-1]
    c_logits = o_chunk.logits.view(B, L, A_c)
    for t in range(L):
        a_t = logits_oop[t].shape[-1]
        vm = torch.isfinite(logits_oop[t])
        assert float((logits_oop[t][vm] - logits_inp[t][vm]).abs().max().item()) < 1e-5
        assert float((logits_oop[t][vm] - c_logits[:, t, :a_t][vm]).abs().max().item()) < 1e-4
    assert float((st_oop.M_lin - st_chunk.M_lin).abs().max().item()) < 1e-4
    assert float((st_oop.epi_haz - st_chunk.epi_haz).abs().max().item()) < 1e-4


def test_warm_ramp_s3_zero_isolates_policy_but_trains_system3_via_aux_epi() -> None:
    B, L = 2, 5
    tok_grid, fb_np, reset_np, actions_np = _collect_real_toks(B, L, seed_base=54321)
    flat = [tok_grid[b][t] for b in range(B) for t in range(L)]
    tb_flat = toks_to_batch(flat, "cpu")
    kw = dict(seed=11, dim=96, n_heads=3, n_layers=4, ffn=192, num_hidden=128, head_hidden=80, epi_bank_size=32)

    m_a10 = build_spire_model("a10", **kw)
    m_gdn = build_spire_model("gdn", **kw)
    m_a10.set_s3_scale(0.0)
    m_a10.train()
    m_gdn.train()

    o_a10, _ = m_a10.forward_chunk(
        tb_flat, B, L,
        torch.from_numpy(actions_np),
        torch.from_numpy(fb_np),
        torch.from_numpy(reset_np),
        m_a10.init_memory(B, "cpu"),
    )
    o_gdn, _ = m_gdn.forward_chunk(
        tb_flat, B, L,
        torch.from_numpy(actions_np),
        torch.from_numpy(fb_np),
        torch.from_numpy(reset_np),
        m_gdn.init_memory(B, "cpu"),
    )
    valid = torch.isfinite(o_a10.logits)
    assert float((o_a10.logits[valid] - o_gdn.logits[valid]).abs().max().item()) < 1e-5
    assert o_a10.aux_epi_pred is not None

    # Backprop strictly through aux_epi_pred -> System 3 params MUST get clean non-zero gradients!
    loss = o_a10.aux_epi_pred[valid].pow(2).mean()
    loss.backward()
    for name in ("epi_write_proj.weight", "epi_beta_raw", "epi_ridge_raw", "epi_ow_logit"):
        p = dict(m_a10.run_mem.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {name}"


def test_forward_chunk_time_major_equivalence() -> None:
    B, L = 3, 8
    tok_grid, fb_np, reset_np, actions_np = _collect_real_toks(B, L, seed_base=77777)
    reset_np[1, 4] = True
    kw = dict(seed=17, dim=96, n_heads=3, n_layers=4, ffn=192, num_hidden=128, head_hidden=80, epi_bank_size=16)

    for arch in ("lv6", "gdn", "a10"):
        m = build_spire_model(arch, **kw).eval()
        env_major = [tok_grid[b][t] for b in range(B) for t in range(L)]
        time_major = [tok_grid[b][t] for t in range(L) for b in range(B)]
        tb_em = toks_to_batch(env_major, "cpu")
        tb_tm = toks_to_batch(time_major, "cpu")
        A_pad = tb_em.opt_mask.shape[1]

        act_t = torch.from_numpy(actions_np)
        fb_t = torch.from_numpy(fb_np)
        rst_t = torch.from_numpy(reset_np)
        with torch.no_grad():
            o_em, s_em = m.forward_chunk(tb_em, B, L, act_t, fb_t, rst_t, m.init_memory(B, "cpu"), time_major=False)
            o_tm, s_tm = m.forward_chunk(tb_tm, B, L, act_t, fb_t, rst_t, m.init_memory(B, "cpu"), time_major=True)

        logits_em = o_em.logits.view(B, L, A_pad)
        logits_tm = o_tm.logits.view(L, B, A_pad).transpose(0, 1)
        valid = tb_em.opt_mask.view(B, L, A_pad)
        assert float((logits_em[valid] - logits_tm[valid]).abs().max().item()) < 1e-5
        val_em = o_em.value.view(B, L)
        val_tm = o_tm.value.view(L, B).transpose(0, 1)
        assert float((val_em - val_tm).abs().max().item()) < 1e-5
        if s_em is not None and s_tm is not None:
            assert float((s_em.M_lin - s_tm.M_lin).abs().max().item()) < 1e-5
            assert float((s_em.epi_haz - s_tm.epi_haz).abs().max().item()) < 1e-5


def test_pingpong_train_and_resume_smoke(tmp_path: Path) -> None:
    ckpt_latest = tmp_path / "latest.pt"
    ckpt_best = tmp_path / "best.pt"
    prog_json = tmp_path / "progress.json"
    cfg1 = TrainConfig(
        arch="a10",
        total_decisions=256,
        n_envs=8,
        n_workers=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        dim=96,
        n_heads=3,
        n_layers=4,
        ffn=192,
        num_hidden=128,
        head_hidden=80,
        epi_bank_size=32,
        eval_n_seeds=2,
        eval_every_decisions=256,
        use_bf16=False,
        use_compile=False,
        seed=42,
        save_best_path=str(ckpt_best),
        save_latest_path=str(ckpt_latest),
        progress_json_path=str(prog_json),
    )
    _, _, s1 = train_spire_arm(cfg1, device="cpu")
    assert s1["total_decisions"] == 256
    assert ckpt_latest.exists() and ckpt_best.exists() and prog_json.exists()

    cfg2 = TrainConfig(
        **{**cfg1.__dict__, "total_decisions": 512},
    )
    _, _, s2 = train_spire_arm(cfg2, device="cpu", resume_ckpt=str(ckpt_latest))
    assert s2["total_decisions"] == 512
    assert len(s2["eval_history"]) == 2


