"""Fast CPU Smoke & Integration Tests for Track B v4 (`TwinGateDetourMaze`) Runner & Package Exports.

Covers:
  1. `ruleshift.phase8.track_b_v4` package re-exports from `twingate_maze.py` & `models_v4.py`.
  2. Solver `--smoke` training (`15×15`) + zero-shot evaluation across `val_id`, `ood_med`, `ood_deep_15`,
     and `ood_deep_21` (`21×21`) across all 6 Track B v4 solvers & all `--mspd-backward` modes
     (`t_gmres`, `ckpt_bptt`, `neumann`), under `final`, `min_delta`, and `min_kl`.
  3. Bit-exact segmented `--resume-ckpt` / `--save-resume-ckpt` training continuity.
  4. `--shard-out` + `--merge-shards` + `--allow-partial` + integrity rejection guards.
  5. `--stage verifier_cal` against saved solver `--rollout-ckpts` for `pd_alce_v2`, `sc_bpc_v2`, and
     `local_rel_e_v3` (`15×15` baseline), reporting `rollout_binary_auroc`, `within_maze_hamming_spearman_rho`,
     `pos_energy_mean`, and `disjoint_cycle_sep`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

import ruleshift.phase8.track_b_v4 as track_b_v4
from ruleshift.phase8.track_b_v4 import (
    TRACK_B_V4_SOLVERS,
    TRACK_B_V4_VERIFIERS,
    TwinGateDetourMaze,
    build_v4_solver,
    build_v4_verifier,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_b4_runner() -> Any:
    path = REPO_ROOT / "scripts/phase8/track_b_v4/run_b4_twingate.py"
    spec = importlib.util.spec_from_file_location("run_b4_twingate_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_track_b_v4_package_reexports() -> None:
    """Verify `ruleshift.phase8.track_b_v4.__init__` re-exports public benchmark & model symbols cleanly."""
    for sym in (
        "TwinGateDetourMaze",
        "TwinGateSplit",
        "audit_twingate_dataset",
        "MSPDHGv2MazeModel",
        "AgnosticDualSemiringRecallLoop",
        "AgnosticSoftmaxRecallLoop",
        "AgnosticStaticIsoParam",
        "AgnosticStaticIsoFlops",
        "AgnosticStaticIsoFlopsGlobal",
        "PDALCEv2Verifier",
        "SCBPCv2Verifier",
        "TrackBV4Config",
        "build_v4_solver",
        "build_v4_verifier",
        "split_v4_weight_decay_params",
        "audit_v4_parity",
    ):
        assert hasattr(track_b_v4, sym), f"Missing re-export {sym!r} in ruleshift.phase8.track_b_v4"
    assert len(TRACK_B_V4_SOLVERS) == 6
    assert set(TRACK_B_V4_VERIFIERS) == {"pd_alce_v2", "sc_bpc_v2"}
    assert build_v4_solver("ms_pdhg_v2").model_name == "ms_pdhg_v2"
    assert build_v4_verifier("pd_alce_v2").verifier_name == "pd_alce_v2"
    assert TwinGateDetourMaze is track_b_v4.TwinGateDetourMaze


@pytest.mark.parametrize("bw_flag", ("t_gmres", "ckpt_bptt", "neumann"))
def test_smoke_ms_pdhg_v2_backward_modes_and_15_to_21_eval(tmp_path: Path, bw_flag: str) -> None:
    """Verify `ms_pdhg_v2` runs cleanly across all 3 CLI `--mspd-backward` modes & evaluates zero-shot on `21×21`."""
    mod = _load_b4_runner()
    out_json = tmp_path / f"mspd_{bw_flag}.json"
    res = mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2",
            "--mspd-backward",
            bw_flag,
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--quiet",
            "--out",
            str(out_json),
        ]
    )
    assert out_json.exists()
    expected_bw = "tgmres" if bw_flag == "t_gmres" else bw_flag
    assert res["config"]["mspd_backward"] == expected_bw
    rec = res["per_seed"]["ms_pdhg_v2"][0]
    assert rec["mspd_backward_mode"] == expected_bw
    assert rec["train_gate_g0"] is not None
    assert set(rec["eval"].keys()) == {"val_id", "ood_med", "ood_deep_15", "ood_deep_21"}
    assert rec["eval"]["val_id"]["grid_size"] == 15
    assert rec["eval"]["ood_deep_21"]["grid_size"] == 21
    for mode in ("final", "min_delta", "min_kl"):
        assert mode in rec["eval"]["ood_deep_21"]["modes"]
        for r_key in ("1", "4", "8"):
            m = rec["eval"]["ood_deep_21"]["modes"][mode][r_key]
            assert 0.0 <= m["exact_match"] <= 1.0
            assert 0.0 <= m["exact_match_type1"] <= 1.0
            assert 0.0 <= m["exact_match_type2"] <= 1.0


def test_smoke_all_6_solvers_shards_merge_and_verifier_cal(tmp_path: Path) -> None:
    """End-to-end smoke test covering all 6 solvers, `--save-ckpt-dir`, `--shard-out/--merge-shards`, & `--stage verifier_cal`."""
    mod = _load_b4_runner()
    ckpt_dir = tmp_path / "ckpts"
    shard_dir = tmp_path / "shards"

    # 1. Run two sharded multi-arm invocations covering ALL 6 Track B v4 solvers + saving checkpoints
    s1 = shard_dir / "group1_s42.json"
    s2 = shard_dir / "group2_s42.json"
    s3 = shard_dir / "group1_s123.json"
    mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2,dual_semiring_recall_loop,softmax_recall_loop",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--save-ckpt-dir",
            str(ckpt_dir),
            "--shard-out",
            str(s1),
            "--quiet",
        ]
    )
    mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "static_iso_param,static_iso_flops,static_iso_flops_global",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--save-ckpt-dir",
            str(ckpt_dir),
            "--shard-out",
            str(s2),
            "--quiet",
        ]
    )
    assert s1.exists() and s2.exists()
    for arm in TRACK_B_V4_SOLVERS:
        assert (ckpt_dir / f"{arm}_s42.pt").exists(), f"Missing saved checkpoint for {arm}"

    # 2. Merge shards across all 6 arms (strict seed equality)
    merged_out = tmp_path / "merged_6arms.json"
    merged = mod.main(
        [
            "--merge-shards",
            f"{s1},{s2}",
            "--out",
            str(merged_out),
            "--quiet",
        ]
    )
    assert merged_out.exists()
    loaded = json.loads(merged_out.read_text(encoding="utf-8"))
    assert list(loaded["per_seed"].keys()) == list(TRACK_B_V4_SOLVERS)
    assert loaded["config"]["seeds"] == [42]
    assert set(merged["aggregate"]["static_iso_flops"]["splits"].keys()) == {
        "val_id",
        "ood_med",
        "ood_deep_15",
        "ood_deep_21",
    }

    # 3. Verify partial-seed rejection without `--allow-partial` & clean merge WITH `--allow-partial`
    mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2",
            "--seeds",
            "123",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(s3),
            "--quiet",
        ]
    )
    with pytest.raises(ValueError, match="Incomplete/unequal seed sets"):
        mod.merge_solver_shards([str(s1), str(s2), str(s3)], allow_partial=False)
    partial = mod.merge_solver_shards([str(s1), str(s2), str(s3)], allow_partial=True)
    assert partial["config"]["seeds"] == [42, 123]
    assert len(partial["per_seed"]["ms_pdhg_v2"]) == 2

    # 4. Duplicate (arm, seed) rejection
    s1_dup = shard_dir / "group1_s42_dup.json"
    s1_dup.write_text(s1.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        mod.merge_solver_shards([str(s1), str(s1_dup)], allow_partial=True)

    # 5. Stage `verifier_cal` against saved solver rollouts (`pd_alce_v2`, `sc_bpc_v2`, AND `local_rel_e_v3`)
    v_out = tmp_path / "verifier_cal.json"
    rollout_glob = f"{ckpt_dir / 'ms_pdhg_v2_s42.pt'},{ckpt_dir / 'dual_semiring_recall_loop_s42.pt'}"
    vres = mod.main(
        [
            "--stage",
            "verifier_cal",
            "--verifiers",
            "pd_alce_v2,sc_bpc_v2,local_rel_e_v3",
            "--rollout-ckpts",
            rollout_glob,
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--out",
            str(v_out),
            "--quiet",
        ]
    )
    assert v_out.exists()
    vcal = vres["verifier_cal"]
    assert sorted(vcal["rollout_sources"]) == ["dual_semiring_recall_loop_s42", "ms_pdhg_v2_s42"]

    for vname in ("pd_alce_v2", "sc_bpc_v2"):
        vrec = vcal["per_seed"][vname][0]
        assert vrec["mu"] == 0.0
        assert set(vrec["eval"].keys()) == {"val_id", "ood_med", "ood_deep_15", "ood_deep_21"}
        assert vrec["pos_energy_ratio_deep21_over_val_id"] is not None
        for sp_name in ("val_id", "ood_med", "ood_deep_15", "ood_deep_21"):
            ev = vrec["eval"][sp_name]
            assert "rollout_binary_auroc" in ev
            assert "within_maze_hamming_spearman_rho" in ev
            assert "pos_energy_mean" in ev
            assert "disjoint_cycle_sep" in ev
            assert ev["rollout_binary_auroc"] is not None and 0.0 <= ev["rollout_binary_auroc"] <= 1.0

    # `local_rel_e_v3` baseline evaluates cleanly on all 15x15 splits (skips 21x21 cleanly)
    v3rec = vcal["per_seed"]["local_rel_e_v3"][0]
    assert set(v3rec["eval"].keys()) == {"val_id", "ood_med", "ood_deep_15"}
    assert v3rec["eval"]["ood_deep_15"]["rollout_binary_auroc"] is not None


def test_smoke_segmented_resume_ckpt_exact_continuity(tmp_path: Path) -> None:
    """Verify `--save-resume-ckpt` / `--resume-ckpt` matches uninterrupted training bit-for-bit."""
    mod = _load_b4_runner()
    out_full = tmp_path / "full_4.json"
    out_seg2 = tmp_path / "seg2_4.json"
    res_ckpt = tmp_path / "resume_step2.pt"

    full = mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2",
            "--seeds",
            "42",
            "--smoke",
            "--steps",
            "4",
            "--device",
            "cpu",
            "--out",
            str(out_full),
            "--quiet",
        ]
    )
    mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2",
            "--seeds",
            "42",
            "--smoke",
            "--total-steps",
            "4",
            "--stop-at-step",
            "2",
            "--skip-eval",
            "--save-resume-ckpt",
            str(res_ckpt),
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert res_ckpt.exists()
    resumed = mod.main(
        [
            "--stage",
            "solvers",
            "--arms",
            "ms_pdhg_v2",
            "--seeds",
            "42",
            "--smoke",
            "--total-steps",
            "4",
            "--stop-at-step",
            "4",
            "--resume-ckpt",
            str(res_ckpt),
            "--device",
            "cpu",
            "--out",
            str(out_seg2),
            "--quiet",
        ]
    )
    f_rec = full["per_seed"]["ms_pdhg_v2"][0]
    r_rec = resumed["per_seed"]["ms_pdhg_v2"][0]
    assert abs(float(f_rec["final_train_loss"]) - float(r_rec["final_train_loss"])) < 1e-6
    assert f_rec["eval"]["ood_deep_21"]["modes"]["final"]["8"]["exact_match"] == r_rec["eval"]["ood_deep_21"]["modes"]["final"]["8"]["exact_match"]
