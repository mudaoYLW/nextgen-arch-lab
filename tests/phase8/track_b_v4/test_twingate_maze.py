"""Unit tests for Phase 8 Track B v4 (`B2-Identifiable`): TwinGateDetourMaze & Identifiability Audit."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ruleshift.phase8.track_b_v4.twingate_maze import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
    DEFAULT_TWINGATE_SPECS,
    DEFAULT_TWINGATE_SPLIT_SIZES,
    FAST_SMOKE_TWINGATE_SPLIT_SIZES,
    MAZE_VOCAB_SIZE,
    TWIN_TYPE_CYCLE,
    TWIN_TYPE_DEADEND,
    TwinGateDetourMaze,
    TwinGateSplit,
    audit_twingate_dataset,
    bounded_bidirectional_bfs_solver,
    canonical_grid_hash,
    canonical_wall_hash,
    compute_local_oracle_error,
    default_twingate_cache_path,
    exact_bfs_shortest_path,
    exact_grid_hash,
    greedy_manhattan_solver,
    infinite_deadend_peeling_solver,
    verify_maze_prediction,
)


@pytest.fixture(scope="module")
def smoke_twingate_dataset() -> TwinGateDetourMaze:
    return TwinGateDetourMaze(seed=202612, fast_smoke=True)


def test_split_specs_vocab_and_validation(smoke_twingate_dataset: TwinGateDetourMaze) -> None:
    assert MAZE_VOCAB_SIZE == 4
    assert tuple(DEFAULT_TWINGATE_SPECS.keys()) == (
        "train",
        "val_id",
        "ood_med",
        "ood_deep_15",
        "ood_deep_21",
    )
    assert DEFAULT_TWINGATE_SPLIT_SIZES == {
        "train": 6000,
        "val_id": 500,
        "ood_med": 500,
        "ood_deep_15": 500,
        "ood_deep_21": 500,
    }

    expected_specs = {
        "train": (15, 16, 22, 8),
        "val_id": (15, 16, 22, 8),
        "ood_med": (15, 24, 32, 8),
        "ood_deep_15": (15, 34, 42, 8),
        "ood_deep_21": (21, 42, 56, 12),
    }
    for name, (h, lo, hi, r_req) in expected_specs.items():
        spec = DEFAULT_TWINGATE_SPECS[name]
        assert (spec.grid_size, spec.min_len, spec.max_len, spec.r_req) == (h, lo, hi, r_req)
        sp = smoke_twingate_dataset.splits[name]
        assert len(sp) == FAST_SMOKE_TWINGATE_SPLIT_SIZES[name]
        assert sp.grids.shape == (len(sp), h, h)
        assert sp.masks.shape == (len(sp), h, h)
        assert sp.grids.dtype == np.uint8
        assert sp.masks.dtype == np.uint8
        assert int(sp.grids.min()) >= 0
        assert int(sp.grids.max()) < MAZE_VOCAB_SIZE
        assert np.all((sp.masks == 0) | (sp.masks == 1))
        assert int(sp.opt_lens.min()) >= lo
        assert int(sp.opt_lens.max()) <= hi

    # Reject odd split sizes (breaks twin coupling) and unknown split names
    with pytest.raises(ValueError):
        TwinGateDetourMaze(seed=1, split_sizes={"train": 7})
    with pytest.raises(ValueError):
        TwinGateDetourMaze(seed=1, split_sizes={"nonexistent_split": 4})


def test_zero_d4_leakage_and_twin_cohesion(smoke_twingate_dataset: TwinGateDetourMaze) -> None:
    ds = smoke_twingate_dataset
    exact_sets: dict[str, set[str]] = {}
    grid_sets: dict[str, set[str]] = {}
    wall_sets: dict[str, set[str]] = {}
    skel_wall_sets: dict[str, set[str]] = {}
    skel_grid_sets: dict[str, set[str]] = {}

    for name, sp in ds.splits.items():
        e_h = [exact_grid_hash(sp.grids[i]) for i in range(len(sp))]
        g_h = [canonical_grid_hash(sp.grids[i]) for i in range(len(sp))]
        w_h = [canonical_wall_hash(sp.grids[i]) for i in range(len(sp))]

        assert tuple(g_h) == sp.grid_hashes
        assert tuple(w_h) == sp.wall_hashes
        # Zero intra-split D4 duplicates (twins are strictly D4-distinct from each other)
        assert len(set(e_h)) == len(sp)
        assert len(set(g_h)) == len(sp)
        assert len(set(w_h)) == len(sp)
        assert len(set(sp.skel_wall_hashes)) == sp.n_pairs
        assert len(set(sp.skel_grid_hashes)) == sp.n_pairs

        # Twin cohesion: every pair id has exactly 2 mazes sharing one base skeleton
        pairs = list(sp.iter_twin_pairs())
        assert len(pairs) == sp.n_pairs
        for i1, i2 in pairs:
            assert sp.skel_wall_hashes[i1] == sp.skel_wall_hashes[i2]
            assert sp.skel_grid_hashes[i1] == sp.skel_grid_hashes[i2]
            assert sp.wall_hashes[i1] != sp.wall_hashes[i2]

        exact_sets[name] = set(e_h)
        grid_sets[name] = set(g_h)
        wall_sets[name] = set(w_h)
        skel_wall_sets[name] = set(sp.skel_wall_hashes)
        skel_grid_sets[name] = set(sp.skel_grid_hashes)

    names = list(ds.splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert exact_sets[a].isdisjoint(exact_sets[b])
            assert grid_sets[a].isdisjoint(grid_sets[b])
            assert wall_sets[a].isdisjoint(wall_sets[b])
            assert skel_wall_sets[a].isdisjoint(skel_wall_sets[b])
            assert skel_grid_sets[a].isdisjoint(skel_grid_sets[b])


def test_theorem1_chebyshev_twin_indistinguishability_and_label_inversion(
    smoke_twingate_dataset: TwinGateDetourMaze,
) -> None:
    for name, sp in smoke_twingate_dataset.splits.items():
        h = sp.grid_size
        r = sp.r_req
        for i1, i2 in sp.iter_twin_pairs():
            x1, x2 = sp.grids[i1], sp.grids[i2]
            m1, m2 = sp.masks[i1], sp.masks[i2]

            # Exact wall-count parity & identical optimal length
            assert int((x1 == CELL_WALL).sum()) == int((x2 == CELL_WALL).sum())
            assert int(sp.opt_lens[i1]) == int(sp.opt_lens[i2])

            # Identical Start/Goal and fork coordinates
            s1 = tuple(int(z) for z in np.argwhere(x1 == CELL_START)[0])
            s2 = tuple(int(z) for z in np.argwhere(x2 == CELL_START)[0])
            g1 = tuple(int(z) for z in np.argwhere(x1 == CELL_GOAL)[0])
            g2 = tuple(int(z) for z in np.argwhere(x2 == CELL_GOAL)[0])
            assert s1 == s2 and g1 == g2
            va = (int(sp.fork_v_a[i1, 0]), int(sp.fork_v_a[i1, 1]))
            vb = (int(sp.fork_v_b[i1, 0]), int(sp.fork_v_b[i1, 1]))
            assert va == (int(sp.fork_v_a[i2, 0]), int(sp.fork_v_a[i2, 1]))
            assert vb == (int(sp.fork_v_b[i2, 0]), int(sp.fork_v_b[i2, 1]))

            # Bit-for-bit equality of B_inf(v*, r) for S, vA, and vB
            for v_star in (s1, va, vb):
                r0, r1 = max(0, v_star[0] - r), min(h, v_star[0] + r + 1)
                c0, c1 = max(0, v_star[1] - r), min(h, v_star[1] + r + 1)
                assert np.array_equal(x1[r0:r1, c0:c1], x2[r0:r1, c0:c1]), (
                    f"{name}: B_inf({v_star}, {r}) differs between twins ({i1}, {i2})"
                )

            # Every differing cell lies strictly outside B_inf(v*, r)
            diff_coords = np.argwhere(x1 != x2)
            assert len(diff_coords) >= 2
            for v_star in (s1, va, vb):
                cheb = np.maximum(
                    np.abs(diff_coords[:, 0] - v_star[0]),
                    np.abs(diff_coords[:, 1] - v_star[1]),
                )
                assert int(cheb.min()) >= r + 1

            # Exact Y*_{v*} inversion across twins
            assert int(m1[va]) + int(m2[va]) == 1
            assert int(m1[vb]) + int(m2[vb]) == 1
            assert int(m1[va]) + int(m1[vb]) == 1
            assert int(m2[va]) + int(m2[vb]) == 1

        # Omniscient r-local Bayes lookup oracle MUST incur exact 50.0% error on BOTH forks
        err_va, err_vb = compute_local_oracle_error(sp, radius=r)
        assert abs(err_va - 0.50) < 1e-12, f"{name}: oracle vA err={err_va} != 0.50"
        assert abs(err_vb - 0.50) < 1e-12, f"{name}: oracle vB err={err_vb} != 0.50"


def test_type1_deadend_and_type2_zero_stub_competing_cycle_topology(
    smoke_twingate_dataset: TwinGateDetourMaze,
) -> None:
    """Directly verify Type I dead-end blocking and Type II zero-stub L vs L+2 competing cycles."""
    for name, sp in smoke_twingate_dataset.splits.items():
        tcounts = sp.type_counts()
        assert tcounts["type1_deadend"] == tcounts["type2_cycle"] == len(sp) // 2

        for i in range(len(sp)):
            gx = sp.grids[i]
            mx = sp.masks[i]
            opt_len = int(sp.opt_lens[i])
            va = (int(sp.fork_v_a[i, 0]), int(sp.fork_v_a[i, 1]))
            vb = (int(sp.fork_v_b[i, 0]), int(sp.fork_v_b[i, 1]))
            v_win = va if mx[va] == 1 else vb
            v_lose = vb if mx[va] == 1 else va
            assert mx[v_win] == 1 and mx[v_lose] == 0

            # Block winning branch exit to inspect the competing branch directly
            blocked = gx.copy()
            blocked[v_win] = CELL_WALL
            alt_len, alt_uniq, alt_mask = exact_bfs_shortest_path(blocked)

            if int(sp.twin_types[i]) == TWIN_TYPE_DEADEND:
                # Type I: losing branch is a genuine dead-end trap (goal unreachable without winning branch)
                assert alt_len is None and alt_uniq is False and alt_mask is None, (
                    f"{name}[{i}]: Type I losing branch unexpectedly reached goal!"
                )
            else:
                assert int(sp.twin_types[i]) == TWIN_TYPE_CYCLE
                # Type II: losing branch is an exact unique competing path of length L + 2
                assert alt_uniq is True and alt_len == opt_len + 2 and alt_mask is not None, (
                    f"{name}[{i}]: Type II losing branch len={alt_len}, uniq={alt_uniq}, expected {opt_len + 2}"
                )
                assert alt_mask[v_lose] == 1
                # Union of P_win U P_lose has deg >= 2 on EVERY cell (strict zero-stub competing cycle!)
                cycle = (mx > 0) | (alt_mask > 0)
                h, w = cycle.shape
                deg = np.zeros((h, w), dtype=np.int32)
                deg[1:, :] += cycle[:-1, :]
                deg[:-1, :] += cycle[1:, :]
                deg[:, 1:] += cycle[:, :-1]
                deg[:, :-1] += cycle[:, 1:]
                assert np.all(deg[cycle] >= 2), f"{name}[{i}]: Type II cycle contains a degree<2 stub!"


def test_audit_twingate_dataset_full_bounds_and_tamper_detection(
    smoke_twingate_dataset: TwinGateDetourMaze,
) -> None:
    audit = audit_twingate_dataset(smoke_twingate_dataset)
    assert audit["all_passed"] is True
    assert audit["zero_leakage_verified"] is True
    assert audit["hash_integrity_verified"] is True
    assert audit["within_split_unique_verified"] is True
    assert audit["vocab_verified"] is True
    assert audit["twin_wall_parity_verified"] is True
    assert audit["type_balance_verified"] is True
    assert audit["twin_indistinguishability_verified"] is True
    assert audit["solver_bounds_verified"] is True
    assert audit["rho_verified"] is True
    assert audit["cross_split_skel_wall_hash_overlap"] == 0
    assert audit["cross_split_skel_grid_hash_overlap"] == 0
    assert audit["cross_split_wall_hash_overlap"] == 0
    assert audit["cross_split_grid_hash_overlap"] == 0
    assert abs(audit["oracle_r8_err"] - 0.50) < 1e-12
    assert abs(audit["oracle_r12_err"] - 0.50) < 1e-12
    assert abs(audit["train_oracle_r8_err"] - 0.50) < 1e-12
    assert abs(audit["ood_deep_21_oracle_r12_err"] - 0.50) < 1e-12
    assert audit["greedy_err"] >= 0.80
    assert audit["inf_peel_err"] >= 0.45
    assert abs(audit["inf_peel_type2_err"] - 1.0) < 1e-12
    assert audit["exact_bfs_err"] == 0.0
    assert 0.85 <= audit["rho_shift_21_over_train"] <= 1.35

    for name, rec in audit["splits"].items():
        assert abs(rec["oracle_r_err"] - 0.50) < 1e-12
        assert abs(rec["oracle_r_vb_err"] - 0.50) < 1e-12
        assert rec["greedy_err"] >= 0.80, f"{name}: greedy_err={rec['greedy_err']}"
        assert rec["inf_peel_err"] >= 0.45, f"{name}: inf_peel_err={rec['inf_peel_err']}"
        assert abs(rec["inf_peel_type2_err"] - 1.0) < 1e-12
        assert rec["bidir_bfs6_err"] >= 0.95
        assert rec["exact_bfs_err"] == 0.0
        assert rec["zero_excess_frac"] == 0.0
        assert rec["rho_in_range"] is True
        assert 0.50 <= rec["wall_density_mean"] <= 0.68

    # Sanity check direct solver calls on a single Type II maze
    tr = smoke_twingate_dataset.splits["train"]
    t2_idx = int(np.argwhere(tr.twin_types == TWIN_TYPE_CYCLE)[0, 0])
    gx, mx = tr.grids[t2_idx], tr.masks[t2_idx]
    assert verify_maze_prediction(gx, infinite_deadend_peeling_solver(gx), mx)[0] is False
    assert verify_maze_prediction(gx, bounded_bidirectional_bfs_solver(gx, max_half_hops=6), mx)[0] is False
    assert greedy_manhattan_solver(gx).shape == gx.shape

    # Negative tamper test #1: leaking twin pair 0 from train into val_id MUST be caught
    val_sp = smoke_twingate_dataset.splits["val_id"]
    tampered_grids = val_sp.grids.copy()
    tampered_grids[0] = tr.grids[0]
    tampered_grids[1] = tr.grids[1]
    tampered_val = replace(
        val_sp,
        grids=tampered_grids,
        wall_hashes=(tr.wall_hashes[0], tr.wall_hashes[1]) + val_sp.wall_hashes[2:],
        grid_hashes=(tr.grid_hashes[0], tr.grid_hashes[1]) + val_sp.grid_hashes[2:],
        skel_wall_hashes=(tr.skel_wall_hashes[0], tr.skel_wall_hashes[1]) + val_sp.skel_wall_hashes[2:],
        skel_grid_hashes=(tr.skel_grid_hashes[0], tr.skel_grid_hashes[1]) + val_sp.skel_grid_hashes[2:],
    )
    tampered_splits = dict(smoke_twingate_dataset.splits)
    tampered_splits["val_id"] = tampered_val
    tampered_ds = TwinGateDetourMaze(
        seed=smoke_twingate_dataset.seed,
        fast_smoke=True,
        splits=tampered_splits,
    )
    tampered_audit = audit_twingate_dataset(tampered_ds, max_solver_audit_pairs=4)
    assert tampered_audit["zero_leakage_verified"] is False
    assert tampered_audit["cross_split_wall_hash_overlap"] >= 2
    assert tampered_audit["cross_split_skel_wall_hash_overlap"] >= 1
    assert tampered_audit["all_passed"] is False

    # Negative tamper test #2: breaking B_inf(v*, 8) twin patch equality MUST be caught
    patch_grids = tr.grids.copy()
    va0 = (int(tr.fork_v_a[0, 0]), int(tr.fork_v_a[0, 1]))
    # Flip a cell at Chebyshev distance 0 from vA on twin 0 only (breaks both patch identity & oracle=0.50)
    patch_grids[0, va0[0], va0[1]] = CELL_WALL if patch_grids[0, va0[0], va0[1]] != CELL_WALL else CELL_OPEN
    patch_tr = replace(
        tr,
        grids=patch_grids,
        wall_hashes=(canonical_wall_hash(patch_grids[0]),) + tr.wall_hashes[1:],
        grid_hashes=(canonical_grid_hash(patch_grids[0]),) + tr.grid_hashes[1:],
    )
    patch_ds = TwinGateDetourMaze(
        seed=smoke_twingate_dataset.seed,
        fast_smoke=True,
        splits={**smoke_twingate_dataset.splits, "train": patch_tr},
    )
    patch_audit = audit_twingate_dataset(patch_ds, max_solver_audit_pairs=4)
    assert patch_audit["twin_indistinguishability_verified"] is False
    assert patch_audit["splits"]["train"]["oracle_r8_err"] < 0.50
    assert patch_audit["all_passed"] is False


def test_deterministic_reproducibility_and_disk_cache(tmp_path: Path) -> None:
    tiny_sizes = {
        "train": 16,
        "val_id": 8,
        "ood_med": 8,
        "ood_deep_15": 8,
        "ood_deep_21": 8,
    }
    ds_a = TwinGateDetourMaze(seed=777, split_sizes=tiny_sizes)
    ds_b = TwinGateDetourMaze(seed=777, split_sizes=tiny_sizes)
    ds_c = TwinGateDetourMaze(seed=778, split_sizes=tiny_sizes)

    for name in tiny_sizes:
        sa, sb, sc = ds_a.splits[name], ds_b.splits[name], ds_c.splits[name]
        assert np.array_equal(sa.grids, sb.grids)
        assert np.array_equal(sa.masks, sb.masks)
        assert np.array_equal(sa.opt_lens, sb.opt_lens)
        assert np.array_equal(sa.fork_v_a, sb.fork_v_a)
        assert np.array_equal(sa.fork_v_b, sb.fork_v_b)
        assert sa.skel_wall_hashes == sb.skel_wall_hashes
        assert sa.wall_hashes == sb.wall_hashes
        assert not np.array_equal(sa.grids, sc.grids)

    # Explicit disk cache save & bit-exact reload
    cache_file = tmp_path / "twingate_test_cache.npz"
    ds_saved = TwinGateDetourMaze(seed=777, split_sizes=tiny_sizes, cache_path=cache_file)
    assert cache_file.exists()
    ds_loaded = TwinGateDetourMaze(seed=777, split_sizes=tiny_sizes, cache_path=cache_file)
    for name in tiny_sizes:
        s1, s2 = ds_saved.splits[name], ds_loaded.splits[name]
        assert np.array_equal(s1.grids, s2.grids)
        assert np.array_equal(s1.masks, s2.masks)
        assert np.array_equal(s1.twin_types, s2.twin_types)
        assert np.array_equal(s1.twin_pair_ids, s2.twin_pair_ids)
        assert np.array_equal(s1.fork_v_a, s2.fork_v_a)
        assert np.array_equal(s1.fork_v_b, s2.fork_v_b)
        assert s1.skel_wall_hashes == s2.skel_wall_hashes
        assert s1.skel_grid_hashes == s2.skel_grid_hashes
        assert s1.wall_hashes == s2.wall_hashes
        assert s1.grid_hashes == s2.grid_hashes

    # Cache invalidation on different seed at same cache_path
    ds_reseed = TwinGateDetourMaze(seed=778, split_sizes=tiny_sizes, cache_path=cache_file)
    assert np.array_equal(ds_reseed.splits["train"].grids, ds_c.splits["train"].grids)

    # Deterministic cache_dir naming via build_cached
    cache_dir = tmp_path / "twingate_cache"
    expected_path = default_twingate_cache_path(
        seed=42,
        split_sizes=tiny_sizes,
        split_specs=DEFAULT_TWINGATE_SPECS,
        cache_dir=cache_dir,
    )
    ds_cached = TwinGateDetourMaze.build_cached(
        seed=42,
        split_sizes=tiny_sizes,
        cache_dir=cache_dir,
        use_disk_cache=True,
    )
    assert expected_path.exists()
    assert ds_cached.cache_path == expected_path
    ds_cached_2 = TwinGateDetourMaze(
        seed=42,
        split_sizes=tiny_sizes,
        cache_dir=cache_dir,
        use_disk_cache=True,
    )
    assert np.array_equal(ds_cached.splits["ood_deep_21"].grids, ds_cached_2.splits["ood_deep_21"].grids)
