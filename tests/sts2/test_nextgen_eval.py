"""Unit & Real-STS2 Integration Tests for `a10_spire.nextgen_eval`.

Verifies:
  1. Exact two-sided McNemar p-values (`mcnemar_exact_p`) and Wilson 95% CIs (`wilson_ci`)
     against exact closed-form analytical values (plus large-N overflow safety).
  2. `paired_comparison_stats` exact paired floor/win/act1/act2 statistics, seed-order checks,
     and legacy dict fallback.
  3. `model_weights_sha256` cryptographic sensitivity (single-element perturbation, bf16 safety).
  4. `CardIdPerturber` (`"none"`, `"oov_cards"`, `"permute_cards"`) on real `sts2_rs v0.111.0`
     `CompactPackedHost` batches: shape/dtype preservation, ZERO `PRIV` mutation, ZERO non-card
     corruption, starter preservation, strict derangement bijection, and determinism.
  5. `evaluate_zero_backprop_tta` on real `sts2_rs v0.111.0` (`a10` & `lv6`, 4 seeds, 2 rounds)
     verifying strict SHA-256 slow-weight invariance (`0.0` drift), valid paired Round 1 vs
     Round 2 stats, and duck-typed `tta_update_fn` + turn-level `has_prev` reset for A11-style
     `FastDynamicsMemoryState`.
  6. `evaluate_depth_scaling` with `set_eval_depth` & `n_steps` hooks on real `sts2_rs` +
     slow-weight drift guard verification.
  7. `DualEMATracker` exact exponential decay math (`0.996`, `0.999`), `apply_to`, non-aliasing,
     and lossless `state_dict()` / `load_state_dict()` serialization roundtrip.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import sys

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
import pytest
import torch
import torch.nn as nn

from ppo.e2e import net as e2e_net
from ppo.e2e import vocab as e2e_vocab

from ruleshift.sts2 import packed_model
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.fast_trainer import PRESET_1M
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.nextgen_eval import (
    Z_95,
    CardIdPerturber,
    DualEMATracker,
    evaluate_depth_scaling,
    evaluate_zero_backprop_tta,
    mcnemar_exact_p,
    model_weights_sha256,
    paired_comparison_stats,
    reset_turn_level_state,
    wilson_ci,
)
from ruleshift.sts2.packed_types import CompactPackedHost, row_batch_to_compact_packed


# =============================================================================
# 1. Analytical Statistical Tests (McNemar, Wilson CI, Paired Stats, SHA-256)
# =============================================================================


def test_mcnemar_exact_p_analytical_and_overflow_safe() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(1, 0) == 1.0
    assert mcnemar_exact_p(0, 1) == 1.0
    assert mcnemar_exact_p(5, 5) == 1.0

    # Exact closed-form binomial sums: 2 * sum_{i=0}^k C(n, i) / 2^n
    assert math.isclose(mcnemar_exact_p(10, 0), 2.0 / 1024.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mcnemar_exact_p(0, 10), 2.0 / 1024.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mcnemar_exact_p(9, 1), 22.0 / 1024.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mcnemar_exact_p(12, 2), 212.0 / 16384.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mcnemar_exact_p(15, 3), 1976.0 / 262144.0, rel_tol=0.0, abs_tol=1e-15)

    # Large-N overflow safety (n > 1023 would overflow naive float(2**n))
    assert mcnemar_exact_p(2000, 0) == 0.0
    assert mcnemar_exact_p(1000, 1000) == 1.0
    p_large = mcnemar_exact_p(600, 500)
    assert 0.0 < p_large < 0.01

    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 5)


def test_wilson_ci_analytical() -> None:
    assert wilson_ci(0, 0) == (0.0, 1.0)

    # k = 0, n = 100: lo = 0, hi = z^2 / (n + z^2)
    z2 = Z_95 * Z_95
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0
    assert math.isclose(hi0, z2 / (100.0 + z2), rel_tol=1e-12, abs_tol=1e-12)

    # k = 100, n = 100: hi = 1, lo = n / (n + z^2)
    lo1, hi1 = wilson_ci(100, 100)
    assert hi1 == 1.0
    assert math.isclose(lo1, 100.0 / (100.0 + z2), rel_tol=1e-12, abs_tol=1e-12)

    # k = 50, n = 100: exact symmetry around 0.5
    lo50, hi50 = wilson_ci(50, 100)
    assert math.isclose(lo50 + hi50, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    expected_half = (Z_95 * math.sqrt(0.25 / 100.0 + z2 / (4.0 * 10000.0))) / (1.0 + z2 / 100.0)
    assert math.isclose(lo50, 0.5 - expected_half, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(hi50, 0.5 + expected_half, rel_tol=1e-12, abs_tol=1e-12)

    # k = 30, n = 50
    lo30, hi30 = wilson_ci(30, 50)
    assert 0.0 < lo30 < 0.6 < hi30 < 1.0

    with pytest.raises(ValueError):
        wilson_ci(11, 10)
    with pytest.raises(ValueError):
        wilson_ci(-1, 10)


def test_paired_comparison_stats_exact_and_legacy() -> None:
    seeds = list(range(10))
    # Arm B wins 6 more seeds (b_only=7, a_only=1, both_1=1, both_0=1)
    arm_a = {
        "seeds": seeds,
        "n_seeds": 10,
        "per_seed_won": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "per_seed_act1": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        "per_seed_act2": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "per_seed_floor": [50, 50, 18, 10, 12, 14, 8, 9, 11, 13],
        "per_seed_reward": [1.0, 1.0, 0.2, 0.1, 0.1, 0.1, 0.0, 0.0, 0.1, 0.1],
    }
    arm_b = {
        "seeds": seeds,
        "n_seeds": 10,
        "per_seed_won": [1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        "per_seed_act1": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        "per_seed_act2": [1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        "per_seed_floor": [50, 20, 50, 50, 50, 50, 50, 50, 50, 13],
        "per_seed_reward": [1.0, 0.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1],
    }

    st = paired_comparison_stats(arm_a, arm_b)
    assert st["n_seeds"] == 10

    # Win rate: a=2/10, b=8/10, a_only=1, b_only=7 -> exact McNemar(1, 7) = 2*(1+8)/256 = 18/256
    w = st["win_rate"]
    assert math.isclose(w["arm_a"], 0.2)
    assert math.isclose(w["arm_b"], 0.8)
    assert math.isclose(w["delta"], 0.6)
    assert (w["both_1"], w["a_only"], w["b_only"], w["both_0"]) == (1, 1, 7, 1)
    assert math.isclose(w["mcnemar_p"], 18.0 / 256.0, rel_tol=0.0, abs_tol=1e-15)
    assert w["arm_a_ci95"] == wilson_ci(2, 10)
    assert w["arm_b_ci95"] == wilson_ci(8, 10)

    # Act1: a_only=0, b_only=6 -> exact McNemar(0, 6) = 2 / 64 = 0.03125
    assert math.isclose(st["act1_clear"]["mcnemar_p"], 2.0 / 64.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(st["act2_clear"]["mcnemar_p"], 18.0 / 256.0, rel_tol=0.0, abs_tol=1e-15)

    # Floor paired stats
    diffs = np.asarray(arm_b["per_seed_floor"], dtype=np.float64) - np.asarray(
        arm_a["per_seed_floor"], dtype=np.float64
    )
    exp_delta = float(np.mean(diffs))
    exp_se = float(np.std(diffs, ddof=1) / math.sqrt(10))
    fl = st["floor"]
    assert math.isclose(fl["mean_delta"], exp_delta, rel_tol=1e-12)
    assert math.isclose(fl["se"], exp_se, rel_tol=1e-12)
    assert math.isclose(fl["z_score"], exp_delta / exp_se, rel_tol=1e-12)
    assert (fl["better"], fl["worse"], fl["tied"]) == (7, 1, 2)
    assert "reward" in st

    # Mismatched seeds raises ValueError
    arm_bad = dict(arm_b, seeds=list(reversed(seeds)))
    with pytest.raises(ValueError, match="identical seed lists"):
        paired_comparison_stats(arm_a, arm_bad)

    # Legacy eval dict without per_seed_act1/per_seed_act2 gracefully falls back
    legacy_a = {"n_seeds": 4, "act1_clear": 0.25, "act2_clear": 0.0, "per_seed_won": [0, 0, 0, 0], "per_seed_floor": [5, 10, 15, 20]}
    legacy_b = {"n_seeds": 4, "act1_clear": 0.75, "act2_clear": 0.25, "per_seed_won": [0, 0, 0, 1], "per_seed_floor": [8, 12, 15, 50]}
    st_leg = paired_comparison_stats(legacy_a, legacy_b)
    assert st_leg["act1_clear"]["mcnemar_p"] is None
    assert st_leg["act1_clear"]["arm_b_ci95"] == wilson_ci(3, 4)
    assert st_leg["win_rate"]["mcnemar_p"] == 1.0


def test_model_weights_sha256_precision_and_bf16() -> None:
    m1 = build_spire_model("lv6", seed=17, **PRESET_1M)
    m2 = build_spire_model("lv6", seed=17, **PRESET_1M)
    h1 = model_weights_sha256(m1)
    h2 = model_weights_sha256(m2)
    assert len(h1) == 64
    assert h1 == h2

    # Tiny single-element perturbation flips SHA-256
    with torch.no_grad():
        first_p = next(m2.parameters())
        first_p.view(-1)[0] += 1e-6
    assert model_weights_sha256(m2) != h1

    # bfloat16 tensors hash cleanly without numpy conversion errors
    m_bf16 = build_spire_model("lv6", seed=17, **PRESET_1M).to(torch.bfloat16)
    h_bf16 = model_weights_sha256(m_bf16)
    assert len(h_bf16) == 64
    assert h_bf16 != h1


# =============================================================================
# 2. CardIdPerturber Tests on Real `sts2_rs` CompactPackedHost Batches
# =============================================================================


def _collect_real_compact_batches(n_envs: int = 4, steps: int = 35, seed_base: int = 160_000_000) -> list[CompactPackedHost]:
    """Collect real `sts2_rs v0.111.0` `CompactPackedHost` batches spanning cards, relics, pools & PRIV."""
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    rng = np.random.default_rng(2026)
    batches: list[CompactPackedHost] = []
    try:
        toks, _ = vec.reset()
        for _ in range(steps):
            h = row_batch_to_compact_packed(toks_to_row_batch(toks))
            batches.append(h)
            acts = [int(rng.integers(0, t.n_classes)) for t in toks]
            toks, _, _, _, _, _ = vec.step(acts)
    finally:
        vec.close()
    return batches


def _assert_priv_and_non_id_untouched(orig: CompactPackedHost, pert: CompactPackedHost, id_cols: tuple[int, ...]) -> None:
    # Exact shapes & dtypes
    assert pert.B == orig.B
    assert pert.cat.shape == orig.cat.shape and pert.cat.dtype == orig.cat.dtype
    assert pert.pool_vid.shape == orig.pool_vid.shape and pert.pool_vid.dtype == orig.pool_vid.dtype

    # ALL PRIV fields strictly untouched!
    assert np.array_equal(pert.pcat, orig.pcat)
    assert np.array_equal(pert.pcont, orig.pcont)
    assert np.array_equal(pert.psec, orig.psec)
    assert np.array_equal(pert.ppool_tok, orig.ppool_tok)
    assert np.array_equal(pert.ppool_vid, orig.ppool_vid)
    assert np.array_equal(pert.ppool_w, orig.ppool_w)
    assert np.array_equal(pert.vcu, orig.vcu)
    assert np.array_equal(pert.h_dst, orig.h_dst)
    assert np.array_equal(pert.p_dst, orig.p_dst)

    # All non-ID honest fields strictly untouched!
    assert np.array_equal(pert.cont, orig.cont)
    assert np.array_equal(pert.sec, orig.sec)
    assert np.array_equal(pert.cu, orig.cu)
    assert np.array_equal(pert.pool_tok, orig.pool_tok)
    assert np.array_equal(pert.pool_w, orig.pool_w)
    assert np.array_equal(pert.cls_tok, orig.cls_tok)
    assert np.array_equal(pert.cls_kind, orig.cls_kind)
    assert np.array_equal(pert.cls_row, orig.cls_row)
    assert np.array_equal(pert.cls_col, orig.cls_col)
    assert np.array_equal(pert.n_classes, orig.n_classes)
    assert np.array_equal(pert.dtype, orig.dtype)
    assert np.array_equal(pert.is_combat, orig.is_combat)

    non_id_cols = [c for c in range(orig.cat.shape[1]) if c not in id_cols]
    assert np.array_equal(pert.cat[:, non_id_cols], orig.cat[:, non_id_cols])


def test_card_id_perturber_real_sts2_batches() -> None:
    batches = _collect_real_compact_batches(n_envs=4, steps=35, seed_base=160_000_000)
    vocab = e2e_vocab.load()
    layout = e2e_net.layout(("content-prior",))
    card_set = set(vocab.block("card"))
    id_cols = tuple(layout.id_cols)

    # 1. "none" regime is exact pass-through
    p_none = CardIdPerturber("none")
    for h in batches[:5]:
        out = p_none.apply(h)
        assert out is h

    # 2. "oov_cards" regime (frac=1.0 and frac=0.5, preserve_starters=True by default)
    p_oov_full = CardIdPerturber("oov_cards", frac=1.0, seed=42)
    p_oov_half_a = CardIdPerturber("oov_cards", frac=0.5, seed=42)
    p_oov_half_b = CardIdPerturber("oov_cards", frac=0.5, seed=42)
    p_oov_half_c = CardIdPerturber("oov_cards", frac=0.5, seed=99)

    assert p_oov_full.id_cols == id_cols
    assert len(p_oov_full.starter_card_ids) >= 15
    assert np.array_equal(p_oov_half_a.lut, p_oov_half_b.lut)
    assert not np.array_equal(p_oov_half_a.lut, p_oov_half_c.lut)

    # Verify non-card IDs in LUT are strictly identity
    non_card_ids = np.asarray([i for i in range(layout.vocab_rows) if i not in card_set], dtype=np.int32)
    assert np.array_equal(p_oov_full.lut[non_card_ids], non_card_ids)
    # Starters preserved in oov_cards
    starter_arr = np.asarray(p_oov_full.starter_card_ids, dtype=np.int32)
    assert np.array_equal(p_oov_full.lut[starter_arr], starter_arr)

    n_oov_masked_cat = 0
    n_oov_masked_pool = 0
    n_starters_seen = 0
    n_non_cards_seen = 0
    starter_set = set(p_oov_full.starter_card_ids)

    for h in batches:
        cat_snap = h.cat.copy()
        pool_snap = h.pool_vid.copy()
        out = p_oov_full.apply(h)
        # Caller's original batch never mutated
        assert np.array_equal(h.cat, cat_snap)
        assert np.array_equal(h.pool_vid, pool_snap)
        _assert_priv_and_non_id_untouched(h, out, id_cols)

        for col in id_cols:
            orig_v = h.cat[:, col]
            pert_v = out.cat[:, col]
            is_non_starter_card = np.isin(orig_v, list(card_set - starter_set))
            is_starter = np.isin(orig_v, list(starter_set))
            is_non_card = ~np.isin(orig_v, list(card_set))
            if np.any(is_non_starter_card):
                assert np.all(pert_v[is_non_starter_card] == 0)
                n_oov_masked_cat += int(is_non_starter_card.sum())
            if np.any(is_starter):
                assert np.array_equal(pert_v[is_starter], orig_v[is_starter])
                n_starters_seen += int(is_starter.sum())
            if np.any(is_non_card):
                assert np.array_equal(pert_v[is_non_card], orig_v[is_non_card])
                n_non_cards_seen += int(np.sum((orig_v != 0) & is_non_card))

        if h.pool_vid.size > 0:
            is_nsc_p = np.isin(h.pool_vid, list(card_set - starter_set))
            is_nc_p = ~np.isin(h.pool_vid, list(card_set))
            if np.any(is_nsc_p):
                assert np.all(out.pool_vid[is_nsc_p] == 0)
                n_oov_masked_pool += int(is_nsc_p.sum())
            if np.any(is_nc_p):
                assert np.array_equal(out.pool_vid[is_nc_p], h.pool_vid[is_nc_p])

    assert n_oov_masked_cat > 0, "Expected real STS2 batches to contain non-starter card IDs in cat"
    assert n_starters_seen > 0, "Expected real STS2 batches to contain starter card IDs"
    assert n_non_cards_seen > 0, "Expected real STS2 batches to contain non-card IDs (relics/enemies/powers)"

    # 3. "permute_cards" regime (true real-STS2 Card Rule-Swap bijection!)
    p_perm_1 = CardIdPerturber("permute_cards", frac=1.0, seed=77)
    p_perm_2 = CardIdPerturber("permute_cards", frac=1.0, seed=77)
    p_perm_diff = CardIdPerturber("permute_cards", frac=1.0, seed=78)
    assert np.array_equal(p_perm_1.lut, p_perm_2.lut)
    assert not np.array_equal(p_perm_1.lut, p_perm_diff.lut)

    # Strictly identity off card IDs, strict derangement bijection ON card IDs!
    card_arr = np.asarray(p_perm_1.card_ids, dtype=np.int32)
    mapped_cards = p_perm_1.lut[card_arr]
    assert set(mapped_cards.tolist()) == card_set, "Permutation must be a bijection within card vocab!"
    assert np.all(mapped_cards != card_arr), "Derangement must have zero fixed points!"
    assert np.array_equal(p_perm_1.lut[non_card_ids], non_card_ids)

    n_perm_cat_changed = 0
    n_perm_pool_changed = 0
    for h in batches:
        out1 = p_perm_1.apply(h)
        out2 = p_perm_2.apply(h)
        _assert_priv_and_non_id_untouched(h, out1, id_cols)
        assert np.array_equal(out1.cat, out2.cat)
        assert np.array_equal(out1.pool_vid, out2.pool_vid)

        for col in id_cols:
            orig_v = h.cat[:, col]
            pert_v = out1.cat[:, col]
            is_card = np.isin(orig_v, card_arr)
            is_non_card = ~is_card
            if np.any(is_card):
                assert np.all(pert_v[is_card] != orig_v[is_card])
                assert np.all(np.isin(pert_v[is_card], card_arr))
                n_perm_cat_changed += int(is_card.sum())
            if np.any(is_non_card):
                assert np.array_equal(pert_v[is_non_card], orig_v[is_non_card])

        if h.pool_vid.size > 0:
            is_card_p = np.isin(h.pool_vid, card_arr)
            if np.any(is_card_p):
                assert np.all(out1.pool_vid[is_card_p] != h.pool_vid[is_card_p])
                assert np.all(np.isin(out1.pool_vid[is_card_p], card_arr))
                n_perm_pool_changed += int(is_card_p.sum())
            if np.any(~is_card_p):
                assert np.array_equal(out1.pool_vid[~is_card_p], h.pool_vid[~is_card_p])

    assert n_perm_cat_changed > 0, "Expected permute_cards to modify card IDs in cat"
    assert n_perm_pool_changed > 0, "Expected permute_cards to modify card IDs in pool_vid"


# =============================================================================
# 3. Zero-Backprop TTA Evaluator on Real `sts2_rs` (A10, Lv6, & A11-style Hook)
# =============================================================================


def test_evaluate_zero_backprop_tta_real_sts2_a10_and_lv6() -> None:
    seeds = [160_000_000, 160_000_001, 160_000_002, 160_000_003]

    for arch in ("lv6", "a10"):
        model = build_spire_model(arch, seed=42, **PRESET_1M)
        pre_hash = model_weights_sha256(model)

        res = evaluate_zero_backprop_tta(
            model,
            seeds,
            n_rounds=2,
            ascension=0,
            perturbation="permute_cards",
            perturb_seed=7,
            device="cpu",
            batch_size=4,
            use_bf16=False,
            packed_mod=packed_model,
        )

        # Strict 0.0 slow-weight drift proven via SHA-256!
        assert res["weights_sha256_before"] == pre_hash
        assert res["weights_sha256_after"] == pre_hash
        assert res["slow_weights_invariant"] is True
        assert model_weights_sha256(model) == pre_hash

        assert res["n_seeds"] == 4
        assert res["n_rounds"] == 2
        assert len(res["rounds"]) == 2
        assert res["perturbation"]["mode"] == "permute_cards"

        for rnd in res["rounds"]:
            assert rnd["n_seeds"] == 4
            assert rnd["seeds"] == seeds
            assert rnd["decisions"] > 0
            assert rnd["wall_time_s"] > 0.0
            assert rnd["ms_per_decision"] > 0.0
            assert len(rnd["per_seed_won"]) == 4
            assert len(rnd["per_seed_act1"]) == 4
            assert len(rnd["per_seed_act2"]) == 4
            assert len(rnd["per_seed_floor"]) == 4
            assert all(f >= 1 for f in rnd["per_seed_floor"])

        cmp_st = res["round1_vs_last"]
        assert cmp_st is not None
        assert cmp_st["n_seeds"] == 4
        assert 0.0 <= cmp_st["win_rate"]["mcnemar_p"] <= 1.0
        assert 0.0 <= cmp_st["act1_clear"]["mcnemar_p"] <= 1.0
        assert 0.0 <= cmp_st["act2_clear"]["mcnemar_p"] <= 1.0
        fl = cmp_st["floor"]
        assert fl["better"] + fl["worse"] + fl["tied"] == 4

        # Stateless Lv6 must be 100% identical across Round 1 and Round 2!
        if arch == "lv6":
            assert res["rounds"][0]["per_seed_floor"] == res["rounds"][1]["per_seed_floor"]
            assert res["rounds"][0]["per_seed_won"] == res["rounds"][1]["per_seed_won"]
            assert fl["mean_delta"] == 0.0
            assert fl["tied"] == 4
            assert cmp_st["win_rate"]["mcnemar_p"] == 1.0


def test_evaluate_zero_backprop_tta_duck_typed_fast_dynamics_state() -> None:
    """Verify A11-style `FastDynamicsMemoryState` + `tta_update_fn` + turn-level `has_prev` reset."""

    @dataclass
    class MockFastDynamicsState:
        M_dyn: torch.Tensor       # [B, 4] persistent fast-dynamics weights
        prev_act: torch.Tensor    # [B, 4] turn-level buffer (must reset between rounds!)
        has_prev: torch.Tensor    # [B] bool turn-level flag (must reset to False between rounds!)

    model = build_spire_model("lv6", seed=11, **PRESET_1M)
    seen_round_start_state: list[tuple[int, float, bool]] = []
    tta_calls = {"count": 0}

    def init_state_fn(_m: nn.Module, B: int, dev: torch.device) -> MockFastDynamicsState:
        return MockFastDynamicsState(
            M_dyn=torch.zeros((B, 4), dtype=torch.float32, device=dev),
            prev_act=torch.zeros((B, 4), dtype=torch.float32, device=dev),
            has_prev=torch.zeros((B,), dtype=torch.bool, device=dev),
        )

    def custom_step_fn(m: nn.Module, pb, fb, rst, state: MockFastDynamicsState):
        out, _ = packed_model.forward_step_packed(m, pb, fb, rst, None, compute_value=False, compute_aux=True)
        # Record first step of each round (when has_prev is False)
        if not bool(state.has_prev.any().item()):
            seen_round_start_state.append(
                (len(seen_round_start_state), float(state.M_dyn.abs().sum().item()), bool(state.has_prev.any().item()))
            )
        next_state = MockFastDynamicsState(
            M_dyn=state.M_dyn,
            prev_act=state.prev_act + 1.0,
            has_prev=torch.ones_like(state.has_prev),
        )
        return out, next_state

    def custom_tta_update(_m: nn.Module, state: MockFastDynamicsState, info: dict) -> MockFastDynamicsState:
        tta_calls["count"] += 1
        assert "rewards" in info and "dones" in info and "next_fb" in info
        # Accumulate persistent fast-dynamics weight without touching slow model.parameters()!
        return MockFastDynamicsState(
            M_dyn=state.M_dyn + 0.1,
            prev_act=state.prev_act,
            has_prev=state.has_prev,
        )

    res = evaluate_zero_backprop_tta(
        model,
        [160_000_010, 160_000_011],
        n_rounds=2,
        device="cpu",
        batch_size=2,
        use_bf16=False,
        step_fn=custom_step_fn,
        init_state_fn=init_state_fn,
        tta_update_fn=custom_tta_update,
    )
    assert res["slow_weights_invariant"] is True
    assert tta_calls["count"] > 0
    # Round 0 starts with M_dyn == 0, has_prev == False; Round 1 starts with M_dyn > 0 AND has_prev == False!
    assert len(seen_round_start_state) == 2
    assert seen_round_start_state[0][1] == 0.0 and seen_round_start_state[0][2] is False
    assert seen_round_start_state[1][1] > 0.0 and seen_round_start_state[1][2] is False

    # Direct unit test of reset_turn_level_state preserving fast weights while zeroing prev_* & has_prev
    st = MockFastDynamicsState(
        M_dyn=torch.ones((2, 4)),
        prev_act=torch.full((2, 4), 3.0),
        has_prev=torch.ones((2,), dtype=torch.bool),
    )
    nested = {
        "fast_dyn": st,
        "prev_phys": torch.full((2, 6), 2.0),
        "prev_pred_dp": torch.full((2, 6), 5.0),
        "prev_key": torch.full((2, 8), 1.5),
        "W_p": torch.full((2, 8, 6), 7.0),
    }
    reset_turn_level_state(nested)
    assert torch.all(st.M_dyn == 1.0)
    assert torch.all(st.prev_act == 0.0)
    assert not bool(st.has_prev.any().item())
    assert torch.all(nested["prev_phys"] == 0.0)
    assert torch.all(nested["prev_pred_dp"] == 0.0)
    assert torch.all(nested["prev_key"] == 0.0)
    assert torch.all(nested["W_p"] == 7.0)


# =============================================================================
# 4. Compute-Depth Scaling Evaluator Tests
# =============================================================================


def test_evaluate_depth_scaling_hooks_and_drift_guard() -> None:
    model = build_spire_model("lv6", seed=42, **PRESET_1M)
    seeds = [160_000_020, 160_000_021]

    hook_depths: list[int] = []
    step_depths_seen: set[int] = set()

    def set_eval_depth_hook(_m: nn.Module, r: int) -> None:
        hook_depths.append(int(r))

    def depth_step_fn(m: nn.Module, pb, fb, rst, state, *, n_steps: int = 1):
        step_depths_seen.add(int(n_steps))
        out, new_st = packed_model.forward_step_packed(
            m, pb, fb, rst, state, compute_value=False, compute_aux=False
        )
        return out, new_st

    res = evaluate_depth_scaling(
        model,
        seeds,
        depths=(1, 2, 4),
        set_eval_depth=set_eval_depth_hook,
        step_fn=depth_step_fn,
        device="cpu",
        batch_size=2,
        use_bf16=False,
    )

    assert hook_depths == [1, 2, 4]
    assert step_depths_seen == {1, 2, 4}
    assert res["depths"] == [1, 2, 4]
    assert res["base_depth"] == 1
    assert res["slow_weights_invariant"] is True
    assert res["weights_sha256_before"] == res["weights_sha256_after"]

    for r in (1, 2, 4):
        m = res["by_depth"][r]
        for key in (
            "win_rate",
            "act1_clear",
            "act2_clear",
            "mean_floor",
            "mean_reward",
            "wall_time_s",
            "ms_per_decision",
            "decisions",
        ):
            assert key in m
        assert m["decisions"] > 0
        assert m["ms_per_decision"] > 0.0

    assert set(res["vs_base"].keys()) == {2, 4}
    for r in (2, 4):
        cmp = res["vs_base"][r]
        assert cmp["n_seeds"] == 2
        assert 0.0 <= cmp["win_rate"]["mcnemar_p"] <= 1.0
        assert cmp["floor"]["mean_delta"] == 0.0  # identical logits in this mock hook

    # Verify SHA-256 guard catches illegal slow-weight mutation during eval!
    def naughty_hook(m: nn.Module, r: int) -> None:
        if r == 2:
            with torch.no_grad():
                next(m.parameters()).view(-1)[0] += 1e-3

    with pytest.raises(AssertionError, match="Slow-weight drift"):
        evaluate_depth_scaling(
            model,
            [160_000_020],
            depths=(1, 2),
            set_eval_depth=naughty_hook,
            device="cpu",
            batch_size=1,
            use_bf16=False,
            packed_mod=packed_model,
        )


# =============================================================================
# 5. DualEMATracker Exact Decay Math & Checkpoint Roundtrip Tests
# =============================================================================


def test_dual_ema_tracker_exact_decay_and_checkpoint_roundtrip() -> None:
    # 1. Exact closed-form exponential decay verification on a simple module
    live = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        live.weight.fill_(1.0)
        live.bias.fill_(2.0)

    tracker = DualEMATracker(live, decays=(0.996, 0.999), device="cpu")
    assert tracker.decays == (0.996, 0.999)
    assert tracker.num_updates == 0
    assert DualEMATracker.decay_key(0.996) == "ema_0996"
    assert DualEMATracker.decay_key(0.999) == "ema_0999"

    # Analytical recursion across 5 varying updates
    exp_w = {0.996: 1.0, 0.999: 1.0}
    exp_b = {0.996: 2.0, 0.999: 2.0}
    step_values = [(3.0, -1.0), (5.0, 4.0), (-2.0, 0.5), (10.0, 8.0), (0.0, -3.0)]

    for w_val, b_val in step_values:
        with torch.no_grad():
            live.weight.fill_(w_val)
            live.bias.fill_(b_val)
        tracker.update(live)
        for d in (0.996, 0.999):
            exp_w[d] = d * exp_w[d] + (1.0 - d) * w_val
            exp_b[d] = d * exp_b[d] + (1.0 - d) * b_val

    assert tracker.num_updates == 5
    assert torch.allclose(tracker.ema_0996["weight"], torch.full_like(live.weight, exp_w[0.996]), atol=1e-6)
    assert torch.allclose(tracker.ema_0996["bias"], torch.full_like(live.bias, exp_b[0.996]), atol=1e-6)
    assert torch.allclose(tracker.ema_0999["weight"], torch.full_like(live.weight, exp_w[0.999]), atol=1e-6)
    assert torch.allclose(tracker.ema_0999["bias"], torch.full_like(live.bias, exp_b[0.999]), atol=1e-6)

    # 2. apply_to copies cleanly without aliasing
    target = nn.Linear(4, 2, bias=True)
    tracker.apply_to(target, 0.996)
    assert torch.allclose(target.weight, torch.full_like(target.weight, exp_w[0.996]), atol=1e-6)
    with torch.no_grad():
        target.weight.fill_(999.0)
    assert torch.allclose(tracker.ema_0996["weight"], torch.full_like(live.weight, exp_w[0.996]), atol=1e-6)

    tracker.apply_to(target, "ema_0999")
    assert torch.allclose(target.weight, torch.full_like(target.weight, exp_w[0.999]), atol=1e-6)

    # 3. Lossless state_dict() -> torch.save -> torch.load -> load_state_dict() roundtrip on real A10 model!
    a10_live = build_spire_model("a10", seed=7, **PRESET_1M)
    a10_tracker = DualEMATracker(a10_live, decays=(0.996, 0.999), device="cpu")
    with torch.no_grad():
        for p in a10_live.parameters():
            p.add_(0.05)
    a10_tracker.update(a10_live)
    a10_tracker.update(a10_live)

    buf = io.BytesIO()
    torch.save(a10_tracker.state_dict(), buf)
    buf.seek(0)
    loaded_sd = torch.load(buf, map_location="cpu", weights_only=False)

    assert "ema_0996" in loaded_sd["shadows"]
    assert "ema_0999" in loaded_sd["shadows"]

    a10_fresh = build_spire_model("a10", seed=99, **PRESET_1M)
    restored = DualEMATracker(a10_fresh, decays=(0.996, 0.999), device="cpu")
    restored.load_state_dict(loaded_sd)

    assert restored.num_updates == a10_tracker.num_updates == 2
    assert restored.decays == a10_tracker.decays
    for d in (0.996, 0.999):
        s_orig = a10_tracker.get_shadow(d)
        s_rest = restored.get_shadow(d)
        assert set(s_orig.keys()) == set(s_rest.keys())
        for k in s_orig:
            assert torch.equal(s_orig[k], s_rest[k])

    # Apply restored EMA to fresh model & compare SHA-256 with original tracker's applied model
    eval_m1 = a10_tracker.clone_model_with_ema(a10_fresh, 0.999)
    eval_m2 = restored.clone_model_with_ema(a10_fresh, 0.999)
    assert model_weights_sha256(eval_m1) == model_weights_sha256(eval_m2)
