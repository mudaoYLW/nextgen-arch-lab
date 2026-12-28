"""Unit tests for Phase 8 Track B (Round 2 B-Pivot): DepthStratifiedMaze, Local 3×3 Equivariance, ContractiveLoopV2, Zero-Parameter Halting, and Parity Audits."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from ruleshift.phase8.track_b import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
    DEFAULT_DEPTH_RANGES,
    SELECTION_MODES,
    TRACK_B_MODELS,
    ContractiveLoopV2MazeModel,
    DepthStratifiedMaze,
    MazeForwardOutput,
    TrackBModelConfig,
    audit_track_b_parity,
    build_track_b_model,
    canonical_grid_hash,
    canonical_wall_hash,
    exact_bfs_shortest_path,
    exact_grid_hash,
    split_weight_decay_params,
    verify_maze_prediction,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts" / "phase8" / "track_b"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import run_b1_probe  # noqa: E402


@pytest.fixture(scope="module")
def small_maze_dataset() -> DepthStratifiedMaze:
    return DepthStratifiedMaze(
        grid_size=9,
        seed=9911,
        split_sizes={"train": 56, "val_id": 21, "ood_med": 20, "ood_deep": 21},
        depth_ranges=DEFAULT_DEPTH_RANGES,
    )


def test_zero_hash_overlap_across_splits(small_maze_dataset: DepthStratifiedMaze) -> None:
    ds = small_maze_dataset
    audit = ds.audit_summary()
    assert audit["zero_leakage_verified"] is True
    assert audit["cross_split_grid_hash_overlap"] == 0
    assert audit["cross_split_wall_hash_overlap"] == 0

    exact_sets: dict[str, set[str]] = {}
    canon_grid_sets: dict[str, set[str]] = {}
    canon_wall_sets: dict[str, set[str]] = {}

    for name, sp in ds.splits.items():
        e_hashes = [exact_grid_hash(sp.grids[i]) for i in range(len(sp))]
        g_hashes = [canonical_grid_hash(sp.grids[i]) for i in range(len(sp))]
        w_hashes = [canonical_wall_hash(sp.grids[i]) for i in range(len(sp))]

        assert len(set(e_hashes)) == len(sp)
        assert len(set(g_hashes)) == len(sp)
        assert len(set(w_hashes)) == len(sp)

        exact_sets[name] = set(e_hashes)
        canon_grid_sets[name] = set(g_hashes)
        canon_wall_sets[name] = set(w_hashes)

    names = list(ds.splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert exact_sets[a].isdisjoint(exact_sets[b])
            assert canon_grid_sets[a].isdisjoint(canon_grid_sets[b])
            assert canon_wall_sets[a].isdisjoint(canon_wall_sets[b])


def test_strict_depth_stratification_and_topology_parity(
    small_maze_dataset: DepthStratifiedMaze,
    tmp_path: Path,
) -> None:
    ds = small_maze_dataset
    for split_name, (lo, hi) in DEFAULT_DEPTH_RANGES.items():
        sp = ds.splits[split_name]
        assert len(sp) > 0
        assert int(sp.opt_lens.min()) >= lo
        assert int(sp.opt_lens.max()) <= hi
        assert np.all((sp.opt_lens >= lo) & (sp.opt_lens <= hi))

    train_wd = ds.splits["train"].wall_density_mean
    for split_name in ("val_id", "ood_med", "ood_deep"):
        assert abs(ds.splits[split_name].wall_density_mean - train_wd) < 0.05

    audit = ds.audit_summary()
    for split_name in DEFAULT_DEPTH_RANGES:
        sp_audit = audit["splits"][split_name]
        assert sp_audit["manhattan_dist_mean"] > 0.0
        assert sp_audit["detour_ratio_mean"] >= 1.0

    # Disk cache save, reload, and exact meta_depth_ranges invalidation
    cache_file = tmp_path / "maze_cache.npz"
    ds1 = DepthStratifiedMaze(
        grid_size=9,
        seed=1234,
        split_sizes={"train": 14, "val_id": 7, "ood_med": 5, "ood_deep": 7},
        cache_path=cache_file,
    )
    assert cache_file.exists()
    ds2 = DepthStratifiedMaze(
        grid_size=9,
        seed=1234,
        split_sizes={"train": 14, "val_id": 7, "ood_med": 5, "ood_deep": 7},
        cache_path=cache_file,
    )
    for name in ds1.splits:
        assert np.array_equal(ds1.splits[name].grids, ds2.splits[name].grids)
        assert np.array_equal(ds1.splits[name].masks, ds2.splits[name].masks)

    alt_ranges = {
        "train": (5, 9),
        "val_id": (5, 9),
        "ood_med": (11, 14),
        "ood_deep": (16, 20),
    }
    ds3 = DepthStratifiedMaze(
        grid_size=9,
        seed=1234,
        split_sizes={"train": 14, "val_id": 7, "ood_med": 5, "ood_deep": 7},
        depth_ranges=alt_ranges,
        min_diameter=22,
        cache_path=cache_file,
    )
    for split_name, (lo, hi) in alt_ranges.items():
        lens = ds3.splits[split_name].opt_lens
        assert int(lens.min()) >= lo and int(lens.max()) <= hi
    assert not np.array_equal(ds1.splits["train"].grids, ds3.splits["train"].grids)


def test_exact_bfs_uniqueness_and_verifier_correctness(small_maze_dataset: DepthStratifiedMaze) -> None:
    for sp in small_maze_dataset.splits.values():
        for i in range(len(sp)):
            grid = sp.grids[i]
            mask = sp.masks[i]
            opt_len, is_unique, bfs_mask = exact_bfs_shortest_path(grid)
            assert is_unique is True
            assert opt_len == int(sp.opt_lens[i])
            assert bfs_mask is not None
            assert np.array_equal(mask, bfs_mask)
            assert int(mask.sum()) == opt_len + 1
            assert verify_maze_prediction(grid, mask, mask) == (True, True, True)

    grid_cycle = np.array(
        [
            [CELL_START, CELL_OPEN, CELL_OPEN, CELL_OPEN, CELL_GOAL],
            [CELL_OPEN, CELL_WALL, CELL_WALL, CELL_WALL, CELL_OPEN],
            [CELL_OPEN, CELL_OPEN, CELL_OPEN, CELL_OPEN, CELL_OPEN],
            [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
            [CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL, CELL_WALL],
        ],
        dtype=np.uint8,
    )
    opt_len, is_unique, true_mask = exact_bfs_shortest_path(grid_cycle)
    assert opt_len == 4 and is_unique is True and true_mask is not None
    assert verify_maze_prediction(grid_cycle, true_mask, true_mask) == (True, True, True)

    broken = true_mask.copy()
    broken[0, 2] = 0
    assert verify_maze_prediction(grid_cycle, broken, true_mask) == (False, False, False)

    wall_hit = true_mask.copy()
    wall_hit[1, 2] = 1
    assert verify_maze_prediction(grid_cycle, wall_hit, true_mask) == (False, False, False)

    missing_goal = true_mask.copy()
    missing_goal[0, 4] = 0
    assert verify_maze_prediction(grid_cycle, missing_goal, true_mask) == (False, False, False)

    stray = true_mask.copy()
    stray[2, 2] = 1
    assert verify_maze_prediction(grid_cycle, stray, true_mask) == (False, False, False)

    spur = true_mask.copy()
    spur[1, 0] = 1
    assert verify_maze_prediction(grid_cycle, spur, true_mask) == (False, False, False)

    all_open = (grid_cycle != CELL_WALL).astype(np.uint8)
    assert verify_maze_prediction(grid_cycle, all_open, true_mask) == (False, False, False)

    detour = np.zeros_like(true_mask)
    for r, c in [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (1, 4), (0, 4)]:
        detour[r, c] = 1
    assert verify_maze_prediction(grid_cycle, detour, true_mask) == (False, True, False)

    grid_tied = np.array(
        [
            [CELL_START, CELL_OPEN, CELL_OPEN],
            [CELL_OPEN, CELL_WALL, CELL_OPEN],
            [CELL_OPEN, CELL_OPEN, CELL_GOAL],
        ],
        dtype=np.uint8,
    )
    opt_tied, unique_tied, mask_tied = exact_bfs_shortest_path(grid_tied)
    assert opt_tied == 4 and unique_tied is False and mask_tied is not None
    alt_mask = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=np.uint8)
    if np.array_equal(alt_mask, mask_tied):
        alt_mask = np.array([[1, 1, 1], [0, 0, 1], [0, 0, 1]], dtype=np.uint8)
    assert verify_maze_prediction(grid_tied, alt_mask, mask_tied) == (False, True, True)


def test_round2_models_retired_energy_tcr_and_zero_oracle() -> None:
    assert TRACK_B_MODELS == (
        "static_iso_param",
        "static_iso_flops",
        "rcot_unconstrained",
        "contractive_loop_v2",
    )
    assert "energy_tcr" not in TRACK_B_MODELS
    with pytest.raises(ValueError):
        build_track_b_model("energy_tcr")

    forbidden_arg_tokens = ("target", "label", "mask", "truth", "oracle", "answer", "y")
    for name in TRACK_B_MODELS:
        model = build_track_b_model(name)
        sig = inspect.signature(model.forward)
        for param_name in sig.parameters:
            low = param_name.lower()
            assert not any(tok == low or tok in low for tok in forbidden_arg_tokens), (
                f"{name}.forward exposes forbidden label-like argument {param_name!r}"
            )


def test_strict_translation_equivariance_and_local_3x3_receptive_radius() -> None:
    forbidden_abs_pos = ("tok_emb_row", "tok_emb_col", "row_emb", "col_emb", "row_ids", "col_ids", "rope_cos", "rope_sin")
    for name in TRACK_B_MODELS:
        model = build_track_b_model(name)
        all_names = [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers()]
        for pname in all_names:
            low = pname.lower()
            assert not any(tok in low for tok in forbidden_abs_pos), (
                f"{name} must not contain absolute coordinate embedding/buffer {pname!r}"
            )

    # Exact interior translation equivariance & strict receptive radius = 2 for 2-layer local 3x3 models
    pattern = torch.tensor(
        [
            [CELL_START, CELL_OPEN, CELL_WALL],
            [CELL_WALL, CELL_OPEN, CELL_OPEN],
            [CELL_OPEN, CELL_WALL, CELL_GOAL],
        ],
        dtype=torch.long,
    )
    grid_a = torch.full((1, 9, 9), CELL_WALL, dtype=torch.long)
    grid_a[0, 2:5, 2:5] = pattern  # centered at (3, 3), radius-2 neighborhood [1..5, 1..5] strictly interior

    grid_b = torch.full((1, 9, 9), CELL_WALL, dtype=torch.long)
    grid_b[0, 3:6, 4:7] = pattern  # shifted by (+1, +2) -> centered at (4, 5), radius-2 [2..6, 3..7] strictly interior

    # Perturb cell (0, 0) which is at L_inf distance >= 4 from (4, 5) (> radius 2!)
    grid_b_far_pert = grid_b.clone()
    grid_b_far_pert[0, 0, 0] = CELL_START

    for name in ("static_iso_param", "rcot_unconstrained", "contractive_loop_v2"):
        torch.manual_seed(17)
        model = build_track_b_model(name)
        model.eval()
        with torch.no_grad():
            la = model(grid_a, num_steps=1, return_trace=False)
            lb = model(grid_b, num_steps=1, return_trace=False)
            lb_pert = model(grid_b_far_pert, num_steps=1, return_trace=False)
        assert isinstance(la, torch.Tensor) and isinstance(lb, torch.Tensor) and isinstance(lb_pert, torch.Tensor)
        # Strict translation equivariance at shifted center
        assert torch.allclose(la[0, 3, 3], lb[0, 4, 5], atol=1e-5), (
            f"{name} broke translation equivariance: {la[0,3,3].item()} vs {lb[0,4,5].item()}"
        )
        # Strict locality: cell at L_inf distance 4 has ZERO influence at R=1 (2 layers => radius 2)
        assert torch.allclose(lb[0, 4, 5], lb_pert[0, 4, 5], atol=1e-6), (
            f"{name} leaked global non-local information beyond radius 2"
        )


def test_norm_bounded_convex_update_and_step_index_invariance(small_maze_dataset: DepthStratifiedMaze) -> None:
    forbidden_step_tokens = ("step_emb", "iter_emb", "depth_emb", "loop_emb", "time_emb", "r_emb")
    grid_t = torch.from_numpy(small_maze_dataset.splits["ood_deep"].grids[:4]).long()

    for name in ("rcot_unconstrained", "contractive_loop_v2"):
        model = build_track_b_model(name)
        all_names = [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers()]
        for pname in all_names:
            assert not any(tok in pname.lower() for tok in forbidden_step_tokens), (
                f"{name} contains forbidden iteration-index embedding {pname!r}"
            )

    # Stress-test norm boundedness of ContractiveLoopV2 across R = 1..32 even with amplified core weights!
    torch.manual_seed(123)
    model = build_track_b_model("contractive_loop_v2")
    assert isinstance(model, ContractiveLoopV2MazeModel)
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.o_proj.weight.mul_(5.0)
            blk.ffn.w_down.weight.mul_(5.0)
    model.eval()

    with torch.no_grad():
        out_32 = model(grid_t, num_steps=32, selection_mode="final", return_trace=True)
    assert isinstance(out_32, MazeForwardOutput)
    assert out_32.h_norms is not None
    assert out_32.all_logits.shape == (4, 32, 9, 9)
    assert torch.isfinite(out_32.all_logits).all()
    assert torch.isfinite(out_32.h_norms).all()
    # Strictly bounded RMS norm across R=1..32 (unit RMSNorm weights => stays <= 1.5, never diverges!)
    assert float(out_32.h_norms.max().item()) <= 1.5, (
        f"contractive_loop_v2 h_norm exploded: max={out_32.h_norms.max().item()}"
    )


def test_min_delta_and_min_kl_zero_oracle_selection_and_causality(small_maze_dataset: DepthStratifiedMaze) -> None:
    grid_t = torch.from_numpy(small_maze_dataset.splits["ood_deep"].grids[:4]).long()
    eval_depths = (1, 2, 4, 8, 12, 16, 24)

    for name in ("rcot_unconstrained", "contractive_loop_v2"):
        torch.manual_seed(77)
        model = build_track_b_model(name)
        model.eval()
        with torch.no_grad():
            trace_24 = model(grid_t, num_steps=24, selection_mode="final", return_trace=True)
        assert isinstance(trace_24, MazeForwardOutput)
        assert trace_24.step_deltas is not None and trace_24.draft_kls is not None
        assert (trace_24.draft_kls >= -1e-7).all()
        assert torch.allclose(trace_24.draft_kls[:, 0], torch.zeros(4), atol=1e-7)

        for r in eval_depths:
            with torch.no_grad():
                out_final = model(grid_t, num_steps=r, selection_mode="final", return_trace=True)
                out_delta = model(grid_t, num_steps=r, selection_mode="min_delta", return_trace=True)
                out_kl = model(grid_t, num_steps=r, selection_mode="min_kl", return_trace=True)
            assert isinstance(out_final, MazeForwardOutput)
            assert isinstance(out_delta, MazeForwardOutput)
            assert isinstance(out_kl, MazeForwardOutput)

            # Prefix causality: step r logits match trace_24[:, r-1] exactly
            assert torch.allclose(out_final.logits, trace_24.all_logits[:, r - 1], atol=1e-5)

            if r == 1:
                assert torch.equal(out_delta.selected_steps, torch.ones(4, dtype=torch.long))
                assert torch.equal(out_kl.selected_steps, torch.ones(4, dtype=torch.long))
                assert torch.allclose(out_delta.logits, trace_24.all_logits[:, 0], atol=1e-5)
                assert torch.allclose(out_kl.logits, trace_24.all_logits[:, 0], atol=1e-5)
            else:
                exp_d = trace_24.step_deltas[:, 1:r].argmin(dim=1) + 1
                exp_k = trace_24.draft_kls[:, 1:r].argmin(dim=1) + 1
                assert torch.equal(out_delta.selected_steps, exp_d + 1)
                assert torch.equal(out_kl.selected_steps, exp_k + 1)
                assert torch.allclose(out_delta.logits, trace_24.all_logits[torch.arange(4), exp_d], atol=1e-5)
                assert torch.allclose(out_kl.logits, trace_24.all_logits[torch.arange(4), exp_k], atol=1e-5)


def test_progressive_random_depth_bounds_and_mean() -> None:
    cfg = TrackBModelConfig()
    model = build_track_b_model("contractive_loop_v2", cfg)
    assert isinstance(model, ContractiveLoopV2MazeModel)
    rng = torch.Generator(device="cpu").manual_seed(2026)
    totals: list[int] = []
    warms: list[int] = []
    for _ in range(500):
        n_warm, k_sup = model._sample_progressive_depth(rng)
        r_total = n_warm + k_sup
        assert 0 <= n_warm <= 4
        assert 2 <= k_sup <= 4
        assert 2 <= r_total <= 6
        totals.append(r_total)
        warms.append(n_warm)

    mean_total = float(np.mean(totals))
    assert 3.75 <= mean_total <= 4.25, f"Expected mean R_train near 4.0, got {mean_total:.3f}"
    assert set(totals) == {2, 3, 4, 5, 6}
    assert 0 in warms


def test_iso_param_and_iso_flops_parity() -> None:
    audit = audit_track_b_parity()

    # Exact parameter parity between static_iso_param and rcot_unconstrained
    assert audit["rcot_unconstrained"]["params"]["total"] == audit["static_iso_param"]["params"]["total"]
    assert audit["rcot_unconstrained"]["params"]["non_emb"] == audit["static_iso_param"]["params"]["non_emb"]

    # Strict < 5% parameter parity across all iso-param models
    for name in ("static_iso_param", "rcot_unconstrained", "contractive_loop_v2"):
        ratio = audit[name]["param_ratio_vs_static_iso_param"]
        non_emb_ratio = audit[name]["non_emb_param_ratio_vs_static_iso_param"]
        assert 0.95 <= ratio <= 1.05, f"{name} total param ratio {ratio} exceeds 5% parity band"
        assert 0.95 <= non_emb_ratio <= 1.05, f"{name} non-emb param ratio {non_emb_ratio} exceeds 5% parity band"

    # Strict < 5% Iso-FLOPs parity at R=4 against static_iso_flops
    assert audit["rcot_unconstrained"]["flops_r4_ratio_vs_static_iso_flops"] == 1.0
    for name in ("rcot_unconstrained", "contractive_loop_v2"):
        fl_ratio = audit[name]["flops_r4_ratio_vs_static_iso_flops"]
        assert 0.95 <= fl_ratio <= 1.05, f"{name} R=4 FLOPs ratio {fl_ratio} exceeds 5% Iso-FLOPs band"

    # Verify split_weight_decay_params excludes tok_emb and all 1D norms/scalars cleanly
    for name in TRACK_B_MODELS:
        model = build_track_b_model(name)
        groups = split_weight_decay_params(model, weight_decay=0.01)
        assert len(groups) == 2
        assert groups[0]["weight_decay"] == pytest.approx(0.01)
        assert groups[1]["weight_decay"] == pytest.approx(0.0)
        assert sum(p.numel() for g in groups for p in g["params"]) == model.count_params()
        nodecay_ids = {id(p) for p in groups[1]["params"]}
        assert id(model.tok_emb.weight) in nodecay_ids


def test_spearman_rank_corr_exactness() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert run_b1_probe.spearman_rank_corr(x, x * 2.0 + 3.0) == pytest.approx(1.0)
    assert run_b1_probe.spearman_rank_corr(x, -x) == pytest.approx(-1.0)
    xt = np.array([1.0, 1.0, 2.0, 3.0])
    yt = np.array([10.0, 10.0, 20.0, 30.0])
    assert run_b1_probe.spearman_rank_corr(xt, yt) == pytest.approx(1.0)
    assert run_b1_probe.spearman_rank_corr(np.ones(5), x) == 0.0

    # Within-maze step Spearman: 2 non-constant rows (+1.0, -1.0 -> mean 0.0) + 1 constant row skipped
    e_2d = np.array([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]])
    err_2d = np.array([[8.0, 6.0, 4.0, 2.0], [8.0, 6.0, 4.0, 2.0], [5.0, 4.0, 3.0, 2.0]])
    mean_rho, nonconst_frac = run_b1_probe._within_maze_step_spearman(e_2d, err_2d)
    assert mean_rho == pytest.approx(0.0)
    assert nonconst_frac == pytest.approx(2.0 / 3.0)


def test_two_step_cpu_smoke_train_and_eval_all_models(small_maze_dataset: DepthStratifiedMaze) -> None:
    cfg = TrackBModelConfig()
    eval_depths = (1, 2, 4, 8, 12)

    grid_b = torch.from_numpy(small_maze_dataset.splits["train"].grids[:8]).long()
    mask_b = torch.from_numpy(small_maze_dataset.splits["train"].masks[:8]).float()
    for name in TRACK_B_MODELS:
        torch.manual_seed(42)
        m = build_track_b_model(name, cfg)
        rng = torch.Generator(device="cpu").manual_seed(7)
        loss, _ = m.compute_loss(grid_b, mask_b, rng=rng)
        assert torch.isfinite(loss)
        loss.backward()
        for pname, p in m.named_parameters():
            assert p.grad is not None, f"{name}: parameter {pname!r} received None gradient"
            assert torch.isfinite(p.grad).all(), f"{name}: non-finite gradient on {pname!r}"

    per_model_runs: dict[str, list[dict]] = {}
    for name in TRACK_B_MODELS:
        rec = run_b1_probe.train_single_model(
            name,
            small_maze_dataset,
            cfg=cfg,
            seed=42,
            steps=2,
            batch_size=8,
            eval_batch_size=16,
            eval_depths=eval_depths,
            quiet=True,
        )
        assert rec["final_train_loss"] is not None and np.isfinite(rec["final_train_loss"])
        is_rec = name in ("rcot_unconstrained", "contractive_loop_v2")
        expected_modes = set(SELECTION_MODES) if is_rec else {"final"}
        for sp in ("val_id", "ood_med", "ood_deep"):
            assert set(rec["eval"][sp]["modes"].keys()) == expected_modes
            assert set(rec["scaling_summary"][sp]["by_mode"].keys()) == expected_modes
            for mode in expected_modes:
                for r in eval_depths:
                    md = rec["eval"][sp]["modes"][mode][str(r)]
                    assert 0.0 <= md["exact_match"] <= 1.0
                    assert 0.0 <= md["valid_path"] <= 1.0
                    assert md["exact_match"] <= md["valid_path"] + 1e-9
                    if is_rec:
                        assert md["mean_h_norm"] > 0.0
                        if mode in ("min_delta", "min_kl"):
                            assert 1.0 <= md["mean_selected_step"] <= float(r)
                        if r >= 2:
                            assert -1.0 <= md["within_maze_delta_spearman_rho"] <= 1.0
                            assert 0.0 <= md["within_maze_delta_nonconst_frac"] <= 1.0
                        if r >= 3:
                            assert -1.0 <= md["within_maze_kl_spearman_rho"] <= 1.0
                            assert 0.0 <= md["within_maze_kl_nonconst_frac"] <= 1.0
        per_model_runs[name] = [rec]

    agg = run_b1_probe.aggregate_probe_results(per_model_runs, eval_depths=eval_depths)
    for name in TRACK_B_MODELS:
        sp_agg = agg[name]["splits"]["ood_deep"]
        assert "one_loop_tax" in sp_agg
        assert "gap_vs_static_iso_param_R12" in sp_agg
        assert "gap_vs_static_iso_flops" in sp_agg
        assert "R4" in sp_agg["gap_vs_static_iso_flops"]
        assert "R12" in sp_agg["gap_vs_static_iso_flops"]
        if name in ("rcot_unconstrained", "contractive_loop_v2"):
            assert set(sp_agg["scaling_summary_by_mode"].keys()) == set(SELECTION_MODES)
            for mode in SELECTION_MODES:
                assert "within_maze_step_spearman_rho" in sp_agg["modes"][mode]["12"]
