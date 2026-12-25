"""Next-Gen Litmus Benchmark, OOD Perturbation & Statistical Evaluation Suite for Real STS2.

Built for strict `no-SL` evaluation on real Slay the Spire 2 (`sts2_rs v0.111.0`),
designed to verify whether a candidate architecture exhibits genuine Next-Gen capabilities
beyond raw A0 win rate:

  1. **Statistical Rigor (`paired_comparison_stats`, `mcnemar_exact_p`, `wilson_ci`,
     `model_weights_sha256`)**:
       - Exact two-sided McNemar test using `math.comb` + `fractions.Fraction`
         (zero SciPy dependency, zero float64 overflow at any sample size).
       - Wilson 95% confidence intervals for binary rates (`win_rate`, `act1_clear`, `act2_clear`).
       - Paired continuous difference stats (`mean_delta`, `se`, `z_score`, `better/worse/tied`).
       - Cryptographic SHA-256 digest of all slow `model.parameters()` (device- and dtype-agnostic,
         including `bfloat16`) to prove `0.0` slow-weight drift during zero-backprop TTA.
  2. **Real-STS2 OOD Observation Perturbation (`CardIdPerturber`)**:
       - Operates directly on `CompactPackedHost` BEFORE GPU upload — strictly modifying ONLY
         honest visible card IDs in `cat[:, id_cols]` and `pool_vid`, NEVER touching `PRIV`,
         non-card registries (relics, potions, powers, monsters, encounters, events, ...),
         sections, continuous features, or action metadata.
       - Regimes: `"none"`, `"oov_cards"` (mask deterministic fraction of non-starter card IDs
         to `0`), and `"permute_cards"` (deterministic seeded derangement bijection within the
         card vocab range — a real-STS2 "Card Rule-Swap" test).
  3. **Zero-Backprop Online Test-Time Adaptation (`evaluate_zero_backprop_tta`)**:
       - Evaluates ANY model supporting `forward_step_packed` (or a custom `step_fn`),
         supporting `lv6`, `gdn`, `a10`, and upcoming `a11` / `rcot` / `a12` architectures
         via duck-typed `tta_update_fn`, `init_state_fn`, and turn-level boundary resets.
       - Multi-round / multi-episode persistent fast memory (`n_rounds` / `n_episodes_per_slot`),
         asserting strict `before_sha256 == after_sha256` (`0.0pp` forgetting) and reporting
         exact paired Round 1 vs Round K McNemar & floor deltas.
  4. **Test-Time Compute-Depth Scaling (`evaluate_depth_scaling`)**:
       - Sweeps `depths = (1, 2, 3, 4, 6)` on the exact same paired seed list with frozen
         slow weights (SHA-256 verified), reporting per-depth metrics (`win_rate`, `act1_clear`,
         `act2_clear`, `mean_floor`, `mean_reward`, `wall_time_s`, `ms_per_decision`) and
         paired McNemar / z-score of every depth `R > 1` against `R = 1`.
  5. **Dual-EMA Weight Tracker (`DualEMATracker`)**:
       - Lightweight shadow tracker maintaining multiple EMA decays (default `(0.996, 0.999)`)
         on CPU or GPU with `update(model)`, `apply_to(target_model, decay)`, and lossless
         `state_dict()` / `load_state_dict()` checkpointing.
"""

from __future__ import annotations

import copy
import dataclasses
from fractions import Fraction
import hashlib
import inspect
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from ppo.e2e import content_prior as e2e_prior
from ppo.e2e import env as e2e_env
from ppo.e2e import net as e2e_net
from ppo.e2e import rsenv
from ppo.e2e import vocab as e2e_vocab

from .env_pool import _open_rs_env, extract_honest_scalars, toks_to_row_batch
from .model import FEEDBACK_DIM, RunMemoryState, SpireE2EModel
from .packed_types import CompactPackedHost, row_batch_to_compact_packed
from .pinned_pool import PinnedStagingPool, upload_compact_packed_policy_only, upload_step_scalars


__all__ = [
    "Z_95",
    "mcnemar_exact_p",
    "wilson_ci",
    "paired_binary_stats",
    "paired_continuous_stats",
    "paired_comparison_stats",
    "model_weights_sha256",
    "CardIdPerturber",
    "slice_memory_state",
    "scatter_memory_state",
    "reset_turn_level_state",
    "evaluate_zero_backprop_tta",
    "evaluate_depth_scaling",
    "DualEMATracker",
]

# Exact two-sided 95% standard-normal critical value Phi^{-1}(0.975)
Z_95: float = 1.959963984540054

# Turn-level transition fields cleared between persistent-memory episodes while
# keeping episodic / fast-dynamics / linear-scratchpad fast weights intact.
_TURN_LEVEL_STATE_FIELDS: frozenset[str] = frozenset(
    (
        "prev_act_h",
        "prev_state_h",
        "prev_act",
        "prev_state",
        "prev_phys",
        "prev_pred_dp",
        "prev_pred_dz",
        "prev_key",
        "prev_h",
        "prev_obs",
        "has_prev",
    )
)


def _is_turn_level_field(name: str) -> bool:
    return name in _TURN_LEVEL_STATE_FIELDS or name.startswith("prev_")


# =============================================================================
# 1. Statistical Rigor Helpers & Cryptographic Slow-Weight Invariance Check
# =============================================================================


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test p-value via exact binomial sum (`math.comb`).

    Zero SciPy dependency and overflow-safe for arbitrarily large discordant counts
    `n = n10 + n01` using exact arbitrary-precision `fractions.Fraction`.

    Args:
        n10: Count of paired trials where arm A succeeded (1) and arm B failed (0).
        n01: Count of paired trials where arm A failed (0) and arm B succeeded (1).
    """
    b = int(n10)
    c = int(n01)
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n10={b}, n01={c}")
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    p = float(Fraction(2 * tail_num, 1 << n))
    return min(1.0, max(0.0, p))


def wilson_ci(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score confidence interval `(lo, hi)` for a binomial proportion `successes / n`.

    Well-calibrated even at extreme proportions (`0/n` or `n/n`). Returns `(0.0, 1.0)` when `n == 0`.
    """
    k = int(successes)
    total = int(n)
    zf = float(z)
    if total < 0:
        raise ValueError(f"n must be >= 0, got {total}")
    if k < 0 or k > total:
        raise ValueError(f"successes must be in [0, n], got successes={k}, n={total}")
    if zf < 0.0:
        raise ValueError(f"z must be >= 0, got {zf}")
    if total == 0:
        return (0.0, 1.0)
    z2 = zf * zf
    if k == 0:
        return (0.0, min(1.0, z2 / (total + z2)))
    if k == total:
        return (max(0.0, total / (total + z2)), 1.0)
    p = k / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (zf * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_binary_stats(
    arm_a: Sequence[int | bool],
    arm_b: Sequence[int | bool],
    *,
    z: float = Z_95,
) -> dict[str, Any]:
    """Exact paired comparison for a binary outcome (`delta = arm_b - arm_a`)."""
    a = np.asarray(arm_a, dtype=np.int64).reshape(-1)
    b = np.asarray(arm_b, dtype=np.int64).reshape(-1)
    if len(a) != len(b):
        raise ValueError(f"Paired binary arrays must have equal length, got {len(a)} vs {len(b)}")
    a_bin = (a != 0).astype(np.int64)
    b_bin = (b != 0).astype(np.int64)
    n = int(len(a_bin))
    k_a = int(a_bin.sum())
    k_b = int(b_bin.sum())
    n11 = int(np.sum((a_bin == 1) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))  # arm A only
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))  # arm B only
    n00 = int(np.sum((a_bin == 0) & (b_bin == 0)))
    rate_a = (k_a / n) if n > 0 else 0.0
    rate_b = (k_b / n) if n > 0 else 0.0
    return {
        "n": n,
        "arm_a": float(rate_a),
        "arm_b": float(rate_b),
        "delta": float(rate_b - rate_a),
        "arm_a_count": k_a,
        "arm_b_count": k_b,
        "arm_a_ci95": wilson_ci(k_a, n, z=z),
        "arm_b_ci95": wilson_ci(k_b, n, z=z),
        "both_1": n11,
        "a_only": n10,
        "b_only": n01,
        "both_0": n00,
        "discordant": n10 + n01,
        "mcnemar_p": mcnemar_exact_p(n10, n01),
    }


def paired_continuous_stats(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    *,
    z: float = Z_95,
) -> dict[str, Any]:
    """Paired continuous difference statistics (`delta = arm_b - arm_a`)."""
    a = np.asarray(arm_a, dtype=np.float64).reshape(-1)
    b = np.asarray(arm_b, dtype=np.float64).reshape(-1)
    if len(a) != len(b):
        raise ValueError(f"Paired continuous arrays must have equal length, got {len(a)} vs {len(b)}")
    n = int(len(a))
    if n == 0:
        return {
            "n": 0,
            "arm_a_mean": 0.0,
            "arm_b_mean": 0.0,
            "mean_delta": 0.0,
            "se": 0.0,
            "z_score": 0.0,
            "p_value_approx": 1.0,
            "ci95": (0.0, 0.0),
            "better": 0,
            "worse": 0,
            "tied": 0,
        }
    diffs = b - a
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_delta = float(np.mean(diffs))
    if n > 1:
        std_diff = float(np.std(diffs, ddof=1))
        se = std_diff / math.sqrt(n)
    else:
        se = 0.0
    if se > 0.0:
        z_score = mean_delta / se
    elif n > 1 and mean_delta != 0.0:
        z_score = math.copysign(float("inf"), mean_delta)
    else:
        z_score = 0.0
    p_approx = float(math.erfc(abs(z_score) / math.sqrt(2.0))) if n > 1 else 1.0
    half_ci = float(z) * se
    return {
        "n": n,
        "arm_a_mean": mean_a,
        "arm_b_mean": mean_b,
        "mean_delta": mean_delta,
        "se": float(se),
        "z_score": float(z_score),
        "p_value_approx": p_approx,
        "ci95": (mean_delta - half_ci, mean_delta + half_ci),
        "better": int(np.sum(diffs > 0.0)),
        "worse": int(np.sum(diffs < 0.0)),
        "tied": int(np.sum(diffs == 0.0)),
    }


def _rate_fallback_stats(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    rate_key: str,
    n: int,
    *,
    z: float = Z_95,
) -> dict[str, Any]:
    """Unpaired Wilson-CI fallback when a legacy eval dict lacks `per_seed_act1/act2`."""
    ra = float(arm_a.get(rate_key, 0.0))
    rb = float(arm_b.get(rate_key, 0.0))
    ka = int(round(ra * n)) if n > 0 else 0
    kb = int(round(rb * n)) if n > 0 else 0
    ka = max(0, min(n, ka))
    kb = max(0, min(n, kb))
    return {
        "n": n,
        "arm_a": ra,
        "arm_b": rb,
        "delta": rb - ra,
        "arm_a_count": ka,
        "arm_b_count": kb,
        "arm_a_ci95": wilson_ci(ka, n, z=z),
        "arm_b_ci95": wilson_ci(kb, n, z=z),
        "both_1": None,
        "a_only": None,
        "b_only": None,
        "both_0": None,
        "discordant": None,
        "mcnemar_p": None,
    }


def paired_comparison_stats(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    *,
    check_seeds: bool = True,
    z: float = Z_95,
) -> dict[str, Any]:
    """Compute publication-grade paired statistical comparison (`arm_b` vs baseline `arm_a`).

    All deltas are oriented as `arm_b - arm_a` (positive = `arm_b` outperforms `arm_a`).
    Expects paired evaluation dicts containing `per_seed_floor`, `per_seed_won`, and
    optionally `per_seed_act1`, `per_seed_act2`, `per_seed_reward`, and `seeds`.
    """
    if check_seeds and "seeds" in arm_a and "seeds" in arm_b:
        sa = [int(s) for s in arm_a["seeds"]]
        sb = [int(s) for s in arm_b["seeds"]]
        if sa != sb:
            raise ValueError(
                f"Paired comparison requires identical seed lists (got len {len(sa)} vs {len(sb)}, "
                f"first mismatch at {next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))})"
            )

    if "per_seed_floor" not in arm_a or "per_seed_floor" not in arm_b:
        raise KeyError("Both arm_a and arm_b must contain 'per_seed_floor'")
    if "per_seed_won" not in arm_a or "per_seed_won" not in arm_b:
        raise KeyError("Both arm_a and arm_b must contain 'per_seed_won'")

    floor_stats = paired_continuous_stats(arm_a["per_seed_floor"], arm_b["per_seed_floor"], z=z)
    win_stats = paired_binary_stats(arm_a["per_seed_won"], arm_b["per_seed_won"], z=z)
    n = floor_stats["n"]
    if win_stats["n"] != n:
        raise ValueError(f"per_seed_won length ({win_stats['n']}) != per_seed_floor length ({n})")

    if "per_seed_act1" in arm_a and "per_seed_act1" in arm_b:
        act1_stats = paired_binary_stats(arm_a["per_seed_act1"], arm_b["per_seed_act1"], z=z)
    else:
        act1_stats = _rate_fallback_stats(arm_a, arm_b, "act1_clear", n, z=z)

    if "per_seed_act2" in arm_a and "per_seed_act2" in arm_b:
        act2_stats = paired_binary_stats(arm_a["per_seed_act2"], arm_b["per_seed_act2"], z=z)
    else:
        act2_stats = _rate_fallback_stats(arm_a, arm_b, "act2_clear", n, z=z)

    out: dict[str, Any] = {
        "n_seeds": n,
        "win_rate": win_stats,
        "act1_clear": act1_stats,
        "act2_clear": act2_stats,
        "floor": floor_stats,
    }
    if "per_seed_reward" in arm_a and "per_seed_reward" in arm_b:
        out["reward"] = paired_continuous_stats(arm_a["per_seed_reward"], arm_b["per_seed_reward"], z=z)
    return out


def model_weights_sha256(model: nn.Module) -> str:
    """Cryptographic SHA-256 checksum over ALL slow `model.parameters()`.

    Device-agnostic and dtype-safe (including `bfloat16`, `float16`, `float32`, `float64`)
    via raw byte view (`view(torch.uint8)`). Used to prove strictly `0.0` slow-weight drift
    during zero-backprop test-time adaptation and compute-depth scaling sweeps.
    """
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        t = param.detach().cpu().contiguous()
        header = f"{name}|{t.dtype}|{tuple(t.shape)}|".encode("utf-8")
        h.update(header)
        if t.numel() > 0:
            raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
            h.update(raw)
    return h.hexdigest()


# =============================================================================
# 2. Real-STS2 OOD Observation Perturbation Wrapper (`CardIdPerturber`)
# =============================================================================


class CardIdPerturber:
    """Deterministic real-STS2 OOD card-ID perturber operating on `CompactPackedHost`.

    Strictly modifies ONLY honest visible card IDs in `cat[:, id_cols]` and `pool_vid`
    BEFORE GPU upload — NEVER touching `PRIV` (`pcat`, `pcont`, `psec`, `ppool_*`),
    non-card content registries (relics, potions, powers, monsters, encounters, events,
    enchantments, orbs, rest options, monster moves), sections (`sec`), continuous
    columns (`cont`), or action metadata.

    Regimes:
      - `"none"`: unmodified real game (zero-copy pass-through).
      - `"oov_cards"`: masks a deterministic fraction `frac` of non-starter card IDs
        (or all cards if `preserve_starters=False`) to `0` (`NONE` / OOV, zero ID embedding
        and zero content-prior vector), forcing reliance on numerical features + fast dynamics.
      - `"permute_cards"`: applies a deterministic seeded cyclic derangement bijection
        within the card vocab range (every perturbed card maps to a different valid card ID,
        creating a true real-STS2 "Card Rule-Swap" test where memorized `id_table` lookups
        are systematically wrong while physical transitions stay 100% real!).
    """

    VALID_MODES: tuple[str, ...] = ("none", "oov_cards", "permute_cards")

    def __init__(
        self,
        mode: str = "none",
        *,
        frac: float = 1.0,
        seed: int = 0,
        preserve_starters: bool | None = None,
        filled: Sequence[str] = ("content-prior",),
    ) -> None:
        m = str(mode).strip().lower()
        if m not in self.VALID_MODES:
            raise ValueError(f"Unknown CardIdPerturber mode={mode!r}; expected one of {self.VALID_MODES}")
        f = float(frac)
        if not (0.0 <= f <= 1.0):
            raise ValueError(f"frac must be in [0.0, 1.0], got {frac}")

        layout = e2e_net.layout(tuple(filled))
        vocab = e2e_vocab.load()
        prior_tbl = e2e_prior.table()
        rar_basic_col = e2e_prior.C["RAR_BASIC"]

        card_ids = tuple(sorted(int(cid) for cid in vocab.block("card")))
        starter_ids = tuple(
            cid for cid in card_ids if float(prior_tbl[cid, rar_basic_col]) > 0.5
        )
        starter_set = frozenset(starter_ids)

        if preserve_starters is None:
            # Default: OOV masks non-starter cards; Card Rule-Swap permutes ALL cards (incl. starters)
            eff_preserve = m == "oov_cards"
        else:
            eff_preserve = bool(preserve_starters)

        self.mode: str = m
        self.frac: float = f
        self.seed: int = int(seed)
        self.preserve_starters: bool = eff_preserve
        self._id_cols: tuple[int, ...] = tuple(int(c) for c in layout.id_cols)
        self._vocab_rows: int = int(layout.vocab_rows)
        self._card_ids: tuple[int, ...] = card_ids
        self._starter_card_ids: tuple[int, ...] = starter_ids

        lut = np.arange(self._vocab_rows, dtype=np.int32)
        perturbed_ids: tuple[int, ...] = ()

        if m != "none" and f > 0.0 and len(card_ids) > 0:
            eligible = [cid for cid in card_ids if (not eff_preserve or cid not in starter_set)]
            k = int(round(f * len(eligible)))
            rng = np.random.default_rng(self.seed)

            if m == "oov_cards" and k > 0:
                if k >= len(eligible):
                    chosen = np.asarray(eligible, dtype=np.int32)
                else:
                    chosen = np.sort(rng.choice(eligible, size=k, replace=False).astype(np.int32))
                lut[chosen] = 0
                perturbed_ids = tuple(int(x) for x in chosen.tolist())

            elif m == "permute_cards" and k >= 2:
                if k >= len(eligible):
                    chosen = np.asarray(eligible, dtype=np.int32)
                else:
                    chosen = np.sort(rng.choice(eligible, size=k, replace=False).astype(np.int32))
                # Sattolo's algorithm: uniform random single-cycle derangement (bijection, 0 fixed points)
                perm = chosen.copy()
                for i in range(len(perm) - 1, 0, -1):
                    j = int(rng.integers(0, i))
                    perm[i], perm[j] = perm[j], perm[i]
                lut[chosen] = perm
                perturbed_ids = tuple(int(x) for x in chosen.tolist())

        self._lut: np.ndarray = lut
        self._lut.setflags(write=False)
        self._perturbed_card_ids: tuple[int, ...] = perturbed_ids
        self._is_identity: bool = len(perturbed_ids) == 0

    @property
    def id_cols(self) -> tuple[int, ...]:
        return self._id_cols

    @property
    def vocab_rows(self) -> int:
        return self._vocab_rows

    @property
    def card_ids(self) -> tuple[int, ...]:
        return self._card_ids

    @property
    def starter_card_ids(self) -> tuple[int, ...]:
        return self._starter_card_ids

    @property
    def perturbed_card_ids(self) -> tuple[int, ...]:
        return self._perturbed_card_ids

    @property
    def lut(self) -> np.ndarray:
        """Read-only `[vocab_rows]` int32 ID lookup table (strictly identity off card IDs)."""
        return self._lut

    def apply(self, h: CompactPackedHost) -> CompactPackedHost:
        """Return a new `CompactPackedHost` with ONLY honest `cat[:, id_cols]` and `pool_vid` perturbed."""
        if self._is_identity:
            return h

        cat = h.cat.copy()
        if cat.shape[0] > 0:
            for col in self._id_cols:
                vals = cat[:, col]
                valid = (vals >= 0) & (vals < self._vocab_rows)
                if np.any(valid):
                    cat[valid, col] = self._lut[vals[valid]].astype(cat.dtype, copy=False)

        pool_vid = h.pool_vid.copy()
        if pool_vid.size > 0:
            valid = (pool_vid >= 0) & (pool_vid < self._vocab_rows)
            if np.any(valid):
                pool_vid[valid] = self._lut[pool_vid[valid]].astype(pool_vid.dtype, copy=False)

        return dataclasses.replace(h, cat=cat, pool_vid=pool_vid)

    def __call__(self, h: CompactPackedHost) -> CompactPackedHost:
        return self.apply(h)

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "frac": self.frac,
            "seed": self.seed,
            "preserve_starters": self.preserve_starters,
            "id_cols": list(self._id_cols),
            "vocab_rows": self._vocab_rows,
            "card_id_min": self._card_ids[0] if self._card_ids else None,
            "card_id_max": self._card_ids[-1] if self._card_ids else None,
            "n_card_ids": len(self._card_ids),
            "n_starter_ids": len(self._starter_card_ids),
            "n_perturbed_ids": len(self._perturbed_card_ids),
        }


def _resolve_perturber(
    perturbation: str | CardIdPerturber | None,
    *,
    frac: float = 1.0,
    seed: int = 0,
    preserve_starters: bool | None = None,
) -> CardIdPerturber:
    if isinstance(perturbation, CardIdPerturber):
        return perturbation
    if perturbation is None:
        return CardIdPerturber("none")
    return CardIdPerturber(
        mode=str(perturbation),
        frac=frac,
        seed=seed,
        preserve_starters=preserve_starters,
    )


# =============================================================================
# 3. Duck-Typed Memory State & Step Helpers (Supports lv6/gdn/a10/a11/rcot/a12)
# =============================================================================


def slice_memory_state(state: Any, idx: torch.Tensor) -> Any:
    """Slice active batch slots `idx` from any model memory state (`RunMemoryState`, `FastDynamicsMemoryState`, nested dataclass/dict/tuple, None)."""
    if state is None:
        return None
    if hasattr(state, "slice_batch") and callable(state.slice_batch):
        return state.slice_batch(idx)
    if isinstance(state, torch.Tensor):
        return state[idx]
    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        updates: dict[str, Any] = {}
        for f in dataclasses.fields(state):
            v = getattr(state, f.name)
            if isinstance(v, torch.Tensor):
                updates[f.name] = v[idx]
            elif v is not None and (dataclasses.is_dataclass(v) or isinstance(v, (dict, tuple)) or hasattr(v, "slice_batch")):
                updates[f.name] = slice_memory_state(v, idx)
        return dataclasses.replace(state, **updates)
    if isinstance(state, dict):
        return {
            k: (
                v[idx]
                if isinstance(v, torch.Tensor)
                else (
                    slice_memory_state(v, idx)
                    if v is not None and (dataclasses.is_dataclass(v) or isinstance(v, (dict, tuple)) or hasattr(v, "slice_batch"))
                    else v
                )
            )
            for k, v in state.items()
        }
    if isinstance(state, tuple):
        return tuple(slice_memory_state(v, idx) for v in state)
    raise TypeError(f"Unsupported memory state type for batch slicing: {type(state)!r}")


def scatter_memory_state(full_state: Any, idx: torch.Tensor, sub_state: Any) -> Any:
    """Scatter updated active-slot tensors `sub_state` back into `full_state` at `idx`."""
    if sub_state is None:
        return full_state
    if full_state is None:
        return sub_state
    if hasattr(full_state, "scatter_batch") and callable(full_state.scatter_batch):
        ret = full_state.scatter_batch(idx, sub_state)
        return full_state if ret is None else ret
    if isinstance(full_state, torch.Tensor):
        full_state[idx] = sub_state
        return full_state
    if dataclasses.is_dataclass(full_state) and not isinstance(full_state, type):
        for f in dataclasses.fields(full_state):
            dst = getattr(full_state, f.name)
            src = getattr(sub_state, f.name)
            if isinstance(dst, torch.Tensor):
                dst[idx] = src
            elif dst is not None and src is not None and (
                dataclasses.is_dataclass(dst) or isinstance(dst, (dict, tuple)) or hasattr(dst, "scatter_batch")
            ):
                scatter_memory_state(dst, idx, src)
        return full_state
    if isinstance(full_state, dict):
        for k, dst in full_state.items():
            src = sub_state[k]
            if isinstance(dst, torch.Tensor):
                dst[idx] = src
            elif dst is not None and src is not None and (
                dataclasses.is_dataclass(dst) or isinstance(dst, (dict, tuple)) or hasattr(dst, "scatter_batch")
            ):
                full_state[k] = scatter_memory_state(dst, idx, src)
        return full_state
    if isinstance(full_state, tuple):
        return tuple(
            scatter_memory_state(d, idx, s) for d, s in zip(full_state, sub_state, strict=True)
        )
    raise TypeError(f"Unsupported memory state type for batch scatter: {type(full_state)!r}")


def reset_turn_level_state(state: Any, model: nn.Module | None = None) -> Any:
    """Reset ONLY turn-level transition buffers (`prev_*`, `has_prev`) at an episode
    boundary while preserving persistent fast weights / episodic / fast-dynamics memory!
    """
    if state is None:
        return None
    if model is not None and hasattr(model, "reset_episode_boundary") and callable(model.reset_episode_boundary):
        ret = model.reset_episode_boundary(state)
        return state if ret is None else ret
    for method_name in ("reset_turn_state", "reset_episode_boundary", "soft_reset"):
        fn = getattr(state, method_name, None)
        if callable(fn):
            ret = fn()
            return state if ret is None else ret

    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        for f in dataclasses.fields(state):
            val = getattr(state, f.name)
            if _is_turn_level_field(f.name) and isinstance(val, torch.Tensor):
                val.zero_()
            elif val is not None and (dataclasses.is_dataclass(val) or isinstance(val, (dict, tuple))):
                reset_turn_level_state(val, None)
        return state

    if isinstance(state, dict):
        for name, val in state.items():
            if _is_turn_level_field(str(name)) and isinstance(val, torch.Tensor):
                val.zero_()
            elif val is not None and (dataclasses.is_dataclass(val) or isinstance(val, (dict, tuple))):
                reset_turn_level_state(val, None)
        return state

    if isinstance(state, tuple):
        return tuple(reset_turn_level_state(v, None) for v in state)

    return state


def _accepted_kwargs(fn: Callable[..., Any]) -> tuple[set[str], bool]:
    try:
        sig = inspect.signature(fn)
    except Exception:
        return set(), False
    names: set[str] = set()
    has_varkw = False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(p.name)
    return names, has_varkw


def _filter_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    names, has_varkw = _accepted_kwargs(fn)
    if has_varkw:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in names}


def _resolve_packed_module(packed_mod: Any | None) -> Any:
    if packed_mod is not None:
        return packed_mod
    from . import packed_model as _pm

    return _pm


def _build_step_callable(
    model: nn.Module,
    *,
    step_fn: Callable[..., tuple[Any, Any]] | None,
    packed_mod: Any | None,
    compute_aux: bool,
    use_triton_step: bool,
    attn_mode: str,
    n_steps: int | None = None,
) -> Callable[..., tuple[Any, Any]]:
    """Build a uniform `(model, pb, prev_fb, reset, state, **dyn_kw) -> (out, new_state)` callable."""
    if step_fn is not None:
        names, has_varkw = _accepted_kwargs(step_fn)
        extra: dict[str, Any] = {}
        if n_steps is not None and (has_varkw or "n_steps" in names):
            extra["n_steps"] = int(n_steps)

        def _wrapped_custom(
            m: nn.Module, pb: Any, fb: torch.Tensor, rst: torch.Tensor, st: Any, **dyn_kw: Any
        ) -> tuple[Any, Any]:
            kw = dict(extra)
            if dyn_kw:
                for k, v in dyn_kw.items():
                    if has_varkw or k in names:
                        kw[k] = v
            return step_fn(m, pb, fb, rst, st, **kw)

        return _wrapped_custom

    base_kwargs: dict[str, Any] = {
        "compute_value": False,
        "compute_aux": bool(compute_aux),
        "inplace": True,
        "use_triton_step": bool(use_triton_step),
        "attn_mode": attn_mode,
    }
    if n_steps is not None:
        base_kwargs["n_steps"] = int(n_steps)

    if hasattr(model, "forward_step_packed") and callable(model.forward_step_packed):
        m_names, m_varkw = _accepted_kwargs(model.forward_step_packed)
        kw_m = _filter_kwargs(model.forward_step_packed, base_kwargs)

        def _model_packed(
            m: nn.Module, pb: Any, fb: torch.Tensor, rst: torch.Tensor, st: Any, **dyn_kw: Any
        ) -> tuple[Any, Any]:
            call_kw = dict(kw_m)
            for k, v in dyn_kw.items():
                if m_varkw or k in m_names:
                    call_kw[k] = v
            return m.forward_step_packed(pb, fb, rst, st, **call_kw)  # type: ignore[operator]

        return _model_packed

    pm = _resolve_packed_module(packed_mod)
    p_names, p_varkw = _accepted_kwargs(pm.forward_step_packed)
    kw_p = _filter_kwargs(pm.forward_step_packed, base_kwargs)

    def _pm_packed(
        m: nn.Module, pb: Any, fb: torch.Tensor, rst: torch.Tensor, st: Any, **dyn_kw: Any
    ) -> tuple[Any, Any]:
        call_kw = dict(kw_p)
        for k, v in dyn_kw.items():
            if p_varkw or k in p_names:
                call_kw[k] = v
        return pm.forward_step_packed(m, pb, fb, rst, st, **call_kw)

    return _pm_packed


def _extract_logits(out: Any) -> torch.Tensor:
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, Mapping) and "logits" in out:
        return out["logits"]
    raise TypeError(f"Step output must expose `.logits` or `['logits']`, got {type(out)!r}")


def _summarize_round_records(
    records: Sequence[dict[str, Any]],
    *,
    decisions: int,
    wall_time_s: float,
) -> dict[str, Any]:
    n = len(records)
    wins = [1 if r["won"] else 0 for r in records]
    a1 = [1 if r["bosses"] >= 1 else 0 for r in records]
    a2 = [1 if r["bosses"] >= 2 else 0 for r in records]
    floors = [int(r["floor"]) for r in records]
    rews = [float(r["total_reward"]) for r in records]
    seeds = [int(r["seed"]) for r in records]
    return {
        "n_seeds": n,
        "seeds": seeds,
        "win_rate": float(np.mean(wins)) if n else 0.0,
        "act1_clear": float(np.mean(a1)) if n else 0.0,
        "act2_clear": float(np.mean(a2)) if n else 0.0,
        "mean_floor": float(np.mean(floors)) if n else 0.0,
        "mean_reward": float(np.mean(rews)) if n else 0.0,
        "decisions": int(decisions),
        "wall_time_s": float(wall_time_s),
        "ms_per_decision": float((wall_time_s * 1000.0) / max(1, decisions)),
        "per_seed_won": wins,
        "per_seed_act1": a1,
        "per_seed_act2": a2,
        "per_seed_floor": floors,
        "per_seed_reward": rews,
    }


def _run_packed_eval_rounds(
    model: nn.Module,
    round_seed_lists: Sequence[Sequence[int]],
    *,
    step_call: Callable[..., tuple[Any, Any]],
    init_state_fn: Callable[[nn.Module, int, torch.device], Any] | None,
    record_action_fn: Callable[[Any, Any, torch.Tensor], Any] | None,
    tta_update_fn: Callable[[nn.Module, Any, dict[str, Any]], Any] | None,
    tta_reset_round_fn: Callable[[Any, nn.Module], Any] | None,
    perturber: CardIdPerturber,
    character: str,
    ascension: int,
    dev: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> list[dict[str, Any]]:
    """Core packed multi-round evaluator shared by TTA and depth-scaling benchmarks."""
    n_rounds = len(round_seed_lists)
    if n_rounds == 0:
        return []
    n_seeds = len(round_seed_lists[0])
    for r_i, sl in enumerate(round_seed_lists):
        if len(sl) != n_seeds:
            raise ValueError(f"Round {r_i} seed count ({len(sl)}) != Round 0 seed count ({n_seeds})")

    if n_seeds == 0:
        return [_summarize_round_records([], decisions=0, wall_time_s=0.0) for _ in range(n_rounds)]

    amp_ok = bool(use_bf16 and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if amp_ok else torch.float32
    eval_pool = PinnedStagingPool(dev, n_slots=1)

    per_round_records: list[list[dict[str, Any]]] = [[] for _ in range(n_rounds)]
    per_round_decisions: list[int] = [0 for _ in range(n_rounds)]
    per_round_wall_s: list[float] = [0.0 for _ in range(n_rounds)]

    has_record_action = hasattr(model, "record_step_action") and callable(model.record_step_action)
    uses_base_spire_record = (
        getattr(type(model), "record_step_action", None) is SpireE2EModel.record_step_action
    )
    has_wm = (
        getattr(model, "wm_planner", None) is not None
        and hasattr(model, "init_fast_dyn")
        and callable(model.init_fast_dyn)
        and hasattr(model, "record_step_fast_dyn")
        and callable(model.record_step_fast_dyn)
    )
    if has_wm:
        from .phys_obs import extract_phys_packed
    else:
        extract_phys_packed = None  # type: ignore[assignment]

    try:
        for start in range(0, n_seeds, max(1, int(batch_size))):
            end = min(n_seeds, start + max(1, int(batch_size)))
            B = end - start

            if init_state_fn is not None:
                mem_state = init_state_fn(model, B, dev)
            elif hasattr(model, "init_memory") and callable(model.init_memory):
                mem_state = model.init_memory(B, dev)
            else:
                mem_state = None

            fast_dyn = model.init_fast_dyn(B, dev) if has_wm else None  # type: ignore[operator]

            for round_idx in range(n_rounds):
                chunk_seeds = [int(round_seed_lists[round_idx][i]) for i in range(start, end)]

                if round_idx > 0 and mem_state is not None:
                    if tta_reset_round_fn is not None:
                        mem_state = tta_reset_round_fn(mem_state, model)
                    else:
                        mem_state = reset_turn_level_state(mem_state, model)

                if round_idx > 0 and fast_dyn is not None:
                    # Clear turn-level prev_* / has_prev while PRESERVING W_p, W_z, epi_* across TTA rounds!
                    fast_dyn = reset_turn_level_state(fast_dyn, model)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()

                envs: list[rsenv.RsE2EEnv] = []
                decs: list[rsenv.RsDecision] = []
                active = [True] * B
                prev_hp = np.ones(B, dtype=np.float32)
                prev_fl = np.zeros(B, dtype=np.float32)
                prev_cm = np.zeros(B, dtype=np.float32)
                fb_np = np.zeros((B, FEEDBACK_DIM), dtype=np.float32)
                # Full reset on Round 0 only; Round >= 1 keeps fast memory alive with reset=False!
                step_reset = np.full(B, round_idx == 0, dtype=bool)
                results_chunk: list[dict[str, Any] | None] = [None] * B
                round_decs = 0

                for i, s in enumerate(chunk_seeds):
                    env, d = _open_rs_env(s, character, ascension)
                    envs.append(env)
                    decs.append(d)
                    hp, fl, _, cm = extract_honest_scalars(d.tok)
                    prev_hp[i], prev_fl[i], prev_cm[i] = hp, fl, cm

                while any(active):
                    act_idx = [i for i, ok in enumerate(active) if ok]
                    round_decs += len(act_idx)
                    toks_act = [decs[i].tok for i in act_idx]
                    h_pack = row_batch_to_compact_packed(toks_to_row_batch(toks_act))
                    h_pack = perturber.apply(h_pack)
                    pb = upload_compact_packed_policy_only(h_pack, dev, eval_pool, slot=0)

                    idx_t = torch.tensor(act_idx, dtype=torch.long, device=dev)
                    sub_state = slice_memory_state(mem_state, idx_t)
                    sub_fast = slice_memory_state(fast_dyn, idx_t) if fast_dyn is not None else None
                    cur_phys = (
                        extract_phys_packed(pb)
                        if (has_wm and extract_phys_packed is not None)
                        else None
                    )
                    fb_t, rst_t = upload_step_scalars(fb_np[act_idx], step_reset[act_idx], dev, eval_pool, slot=0)

                    dyn_kw: dict[str, Any] = {}
                    if has_wm and sub_fast is not None:
                        dyn_kw = {
                            "fast_dyn_state": sub_fast,
                            "update_fast_dyn": True,
                            "reset_fast_dyn": (round_idx == 0),
                            "obs_phys": cur_phys,
                        }

                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
                        out, new_sub = step_call(model, pb, fb_t, rst_t, sub_state, **dyn_kw)
                        logits = _extract_logits(out)
                        chosen = logits.argmax(dim=-1)
                        if record_action_fn is not None:
                            new_sub = record_action_fn(new_sub, out, chosen)
                        elif new_sub is not None and has_record_action:
                            if (not uses_base_spire_record) or isinstance(new_sub, RunMemoryState):
                                new_sub = model.record_step_action(new_sub, out, chosen)
                        if has_wm and sub_fast is not None and cur_phys is not None:
                            sub_fast = model.record_step_fast_dyn(  # type: ignore[operator]
                                sub_fast, cur_phys, out, chosen, inplace=True
                            )

                    step_reset[act_idx] = False
                    acts_cpu = chosen.tolist()
                    step_rews = np.zeros(len(act_idx), dtype=np.float32)
                    step_dones = np.zeros(len(act_idx), dtype=bool)

                    for local_k, slot_i in enumerate(act_idx):
                        act = int(acts_cpu[local_k])
                        if act < 0 or act >= decs[slot_i].n_classes:
                            act = 0
                        res = envs[slot_i].step(act)
                        if isinstance(res, rsenv.RsDecision):
                            decs[slot_i] = res
                            rew = float(res.reward)
                            step_rews[local_k] = rew
                            hp, fl, act_n, cm = extract_honest_scalars(res.tok)
                            entered = 1.0 if (prev_cm[slot_i] < 0.5 and cm > 0.5) else 0.0
                            exited = 1.0 if (prev_cm[slot_i] > 0.5 and cm < 0.5) else 0.0
                            fb_np[slot_i] = np.asarray(
                                [
                                    rew * 10.0,
                                    prev_cm[slot_i],
                                    cm,
                                    entered,
                                    exited,
                                    (hp - prev_hp[slot_i]) * 4.0,
                                    (fl - prev_fl[slot_i]) * 20.0,
                                    act_n,
                                ],
                                dtype=np.float32,
                            )
                            prev_hp[slot_i], prev_fl[slot_i], prev_cm[slot_i] = hp, fl, cm
                        else:
                            term: e2e_env.E2ETerminal = res
                            rew = float(term.reward)
                            step_rews[local_k] = rew
                            step_dones[local_k] = True
                            active[slot_i] = False
                            fb_np[slot_i] = np.asarray(
                                [
                                    rew * 10.0,
                                    prev_cm[slot_i],
                                    0.0,
                                    0.0,
                                    1.0 if term.won else 0.0,
                                    0.0 if term.won else (-prev_hp[slot_i] * 4.0),
                                    0.0,
                                    float(term.act) / 3.0,
                                ],
                                dtype=np.float32,
                            )
                            results_chunk[slot_i] = {
                                "seed": chunk_seeds[slot_i],
                                "won": bool(term.won),
                                "floor": int(term.floor),
                                "act": int(term.act),
                                "bosses": int(term.bosses),
                                "total_reward": float(term.total_reward),
                                "rows": int(term.rows),
                                "outcome": str(term.outcome),
                            }

                    if tta_update_fn is not None:
                        step_info = {
                            "pb": pb,
                            "out": out,
                            "actions": chosen,
                            "rewards": torch.from_numpy(step_rews).to(dev),
                            "dones": torch.from_numpy(step_dones).to(dev),
                            "prev_fb": fb_t,
                            "next_fb": torch.from_numpy(fb_np[act_idx].copy()).to(dev),
                            "reset": rst_t,
                            "round_idx": round_idx,
                            "act_idx": act_idx,
                        }
                        new_sub = tta_update_fn(model, new_sub, step_info)

                    mem_state = scatter_memory_state(mem_state, idx_t, new_sub)
                    if fast_dyn is not None and sub_fast is not None:
                        fast_dyn = scatter_memory_state(fast_dyn, idx_t, sub_fast)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                per_round_wall_s[round_idx] += time.perf_counter() - t0
                per_round_decisions[round_idx] += round_decs
                per_round_records[round_idx].extend(r for r in results_chunk if r is not None)
    finally:
        eval_pool.synchronize_all()

    return [
        _summarize_round_records(
            per_round_records[r],
            decisions=per_round_decisions[r],
            wall_time_s=per_round_wall_s[r],
        )
        for r in range(n_rounds)
    ]


# =============================================================================
# 4. Zero-Backprop Online Test-Time Adaptation Evaluator
# =============================================================================


@torch.no_grad()
def evaluate_zero_backprop_tta(
    model: nn.Module,
    seeds: Sequence[int],
    *,
    n_rounds: int = 3,
    n_episodes_per_slot: int | None = None,
    round_seed_stride: int = 0,
    character: str = "Ironclad",
    ascension: int = 0,
    perturbation: str | CardIdPerturber | None = "none",
    perturb_frac: float = 1.0,
    perturb_seed: int = 0,
    perturb_preserve_starters: bool | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    use_bf16: bool = True,
    use_triton_step: bool = True,
    attn_mode: str = "auto",
    compute_aux: bool | None = None,
    packed_mod: Any | None = None,
    step_fn: Callable[..., tuple[Any, Any]] | None = None,
    init_state_fn: Callable[[nn.Module, int, torch.device], Any] | None = None,
    record_action_fn: Callable[[Any, Any, torch.Tensor], Any] | None = None,
    tta_update_fn: Callable[[nn.Module, Any, dict[str, Any]], Any] | None = None,
    tta_reset_round_fn: Callable[[Any, nn.Module], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Zero-Backprop Online Test-Time Adaptation with strictly frozen slow weights.

    Runs `K` sequential rounds per slot (`K = n_episodes_per_slot` if set, else `n_rounds`):
      - Round 1 starts with fresh fast memory on `seeds`.
      - Rounds 2..K carry over fast memory across rounds, resetting ONLY turn-level
        `prev_act` / `prev_state` / `has_prev` buffers while preserving episodic and
        fast-dynamics weights.
      - Cryptographically asserts `before_sha256 == after_sha256` over all slow
        `model.parameters()`, proving `0.0` slow-weight drift (`0.0pp` forgetting).
      - Reports exact paired Round 1 vs Round K McNemar p-values, Wilson 95% CIs,
        and paired floor deltas!

    Supports:
      - Standard `SpireE2EModel` arms (`base`, `lv6`, `gdn`, `a10`) via `packed_model`.
      - Upcoming next-gen models (`a11` `FastDynamicsMemoryState`, `rcot`, `a12`) via
        either `model.forward_step_packed`, pluggable `step_fn(model, pb, prev_fb, reset, state)`,
        and/or duck-typed `tta_update_fn(model, sub_state, step_info)` / `model.tta_update`.
      - Same-seed multi-round adaptation (`round_seed_stride == 0`, strictly paired) OR
        cross-seed multi-episode transfer per slot (`round_seed_stride != 0`).
    """
    total_rounds = int(n_episodes_per_slot) if n_episodes_per_slot is not None else int(n_rounds)
    if total_rounds < 1:
        raise ValueError(f"n_rounds / n_episodes_per_slot must be >= 1, got {total_rounds}")

    dev = torch.device(device)
    seed_list = [int(s) for s in seeds]
    perturber = _resolve_perturber(
        perturbation,
        frac=perturb_frac,
        seed=perturb_seed,
        preserve_starters=perturb_preserve_starters,
    )

    eff_tta_fn = tta_update_fn if tta_update_fn is not None else getattr(model, "tta_update", None)
    eff_compute_aux = (eff_tta_fn is not None) if compute_aux is None else bool(compute_aux)

    step_call = _build_step_callable(
        model,
        step_fn=step_fn,
        packed_mod=packed_mod,
        compute_aux=eff_compute_aux,
        use_triton_step=use_triton_step,
        attn_mode=attn_mode,
    )

    round_seed_lists = [
        [s + r * int(round_seed_stride) for s in seed_list] for r in range(total_rounds)
    ]

    before_sha256 = model_weights_sha256(model)
    was_training = model.training
    model.eval()
    t_total_0 = time.perf_counter()
    try:
        rounds = _run_packed_eval_rounds(
            model,
            round_seed_lists,
            step_call=step_call,
            init_state_fn=init_state_fn,
            record_action_fn=record_action_fn,
            tta_update_fn=eff_tta_fn,
            tta_reset_round_fn=tta_reset_round_fn,
            perturber=perturber,
            character=character,
            ascension=ascension,
            dev=dev,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
    finally:
        if was_training:
            model.train()
    total_wall_s = time.perf_counter() - t_total_0

    after_sha256 = model_weights_sha256(model)
    assert before_sha256 == after_sha256, (
        "Slow-weight drift detected during zero-backprop TTA! "
        f"before={before_sha256} != after={after_sha256}"
    )

    same_seeds_across_rounds = int(round_seed_stride) == 0
    round1_vs_each = [
        paired_comparison_stats(rounds[0], rounds[r], check_seeds=same_seeds_across_rounds)
        for r in range(1, total_rounds)
    ]
    round1_vs_last = round1_vs_each[-1] if round1_vs_each else None

    return {
        "n_seeds": len(seed_list),
        "n_rounds": total_rounds,
        "round_seed_stride": int(round_seed_stride),
        "paired_same_seeds": same_seeds_across_rounds,
        "character": character,
        "ascension": int(ascension),
        "perturbation": perturber.describe(),
        "weights_sha256_before": before_sha256,
        "weights_sha256_after": after_sha256,
        "slow_weights_invariant": True,
        "weight_sha256_unchanged": True,
        "rounds": rounds,
        "round1": rounds[0],
        "round_last": rounds[-1],
        "round1_vs_last": round1_vs_last,
        "round1_vs_each": round1_vs_each,
        "wall_time_s": float(total_wall_s),
    }


# =============================================================================
# 5. Test-Time Compute-Depth Scaling Evaluator
# =============================================================================


@torch.no_grad()
def evaluate_depth_scaling(
    model: nn.Module,
    seeds: Sequence[int],
    *,
    depths: Sequence[int] | None = None,
    set_eval_depth: Callable[[nn.Module, int], Any] | None = None,
    step_fn: Callable[..., tuple[Any, Any]] | None = None,
    init_state_fn: Callable[[nn.Module, int, torch.device], Any] | None = None,
    record_action_fn: Callable[[Any, Any, torch.Tensor], Any] | None = None,
    packed_mod: Any | None = None,
    character: str = "Ironclad",
    ascension: int = 0,
    perturbation: str | CardIdPerturber | None = "none",
    perturb_frac: float = 1.0,
    perturb_seed: int = 0,
    perturb_preserve_starters: bool | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    use_bf16: bool = True,
    use_triton_step: bool = True,
    attn_mode: str = "auto",
) -> dict[str, Any]:
    """Sweep test-time compute depths `depths` on strictly paired seeds with frozen weights.

    Default `depths`:
      - `(0, 1, 2, 3, 4, 6)` for `a12_lwm` (`model.lwm_planner is not None`)
      - `(1, 2, 3, 4, 6)` for `a12_tcr`, `rcot`, and all other models

    Applies depth `r` via (in priority order):
      1. Explicit `set_eval_depth(model, r)` hook (and/or `n_steps=r` if accepted by `step_fn`).
      2. Model method `model.set_eval_depth(r)` / `model.set_eval_steps(r)`.
      3. `n_steps=r` keyword argument on `step_fn` / `model.forward_step_packed` / `packed_mod.forward_step_packed`.
      4. Direct integer attribute (`eval_depth`, `eval_steps`, `n_steps`, or `recur_steps`) on `model`.

    Asserts `before_sha256 == after_sha256` across the entire sweep and computes paired
    deltas, exact McNemar p-values, and floor z-scores against `base_depth` (`0` when present,
    else `1` when present, else `depths[0]`), plus explicit `vs_r0` (when `0` in `depths`)
    and `vs_r1` (when `1` in `depths`) dictionaries!
    """
    if depths is None:
        has_lwm = getattr(model, "lwm_planner", None) is not None
        depths = (0, 1, 2, 3, 4, 6) if has_lwm else (1, 2, 3, 4, 6)

    depth_list: list[int] = []
    seen_d: set[int] = set()
    for d in depths:
        di = int(d)
        if di < 0:
            raise ValueError(f"Compute depth must be >= 0, got {di}")
        if di not in seen_d:
            seen_d.add(di)
            depth_list.append(di)
    if not depth_list:
        raise ValueError("depths must be non-empty")

    dev = torch.device(device)
    seed_list = [int(s) for s in seeds]
    perturber = _resolve_perturber(
        perturbation,
        frac=perturb_frac,
        seed=perturb_seed,
        preserve_starters=perturb_preserve_starters,
    )

    # Detect available depth-control mechanism cleanly (supports RCOT, LWM, and TCR!)
    model_set_depth = getattr(model, "set_eval_depth", None)
    model_set_depth_label = "model.set_eval_depth"
    if not callable(model_set_depth):
        model_set_depth = getattr(model, "set_eval_steps", None)
        model_set_depth_label = "model.set_eval_steps"
    if not callable(model_set_depth):
        for sub_name in ("recurrent_trunk", "rcot_trunk", "tcr_trunk", "lwm_planner", "trunk"):
            sub = getattr(model, sub_name, None)
            if sub is not None:
                for m_name in ("set_eval_depth", "set_eval_steps"):
                    fn = getattr(sub, m_name, None)
                    if callable(fn):
                        model_set_depth = fn
                        model_set_depth_label = f"model.{sub_name}.{m_name}"
                        break
            if callable(model_set_depth):
                break

    # Snapshot original submodule eval_steps so we restore cleanly after the sweep
    orig_sub_eval_steps: list[tuple[Any, int]] = []
    for sub_name in ("rcot_trunk", "tcr_trunk", "lwm_planner", "recurrent_trunk", "trunk"):
        sub = getattr(model, sub_name, None)
        if sub is not None and isinstance(getattr(sub, "eval_steps", None), int):
            orig_sub_eval_steps.append((sub, int(sub.eval_steps)))

    depth_attr_name: str | None = None
    orig_attr_val: Any = None
    for cand in ("eval_depth", "eval_steps", "n_steps", "recur_steps"):
        if hasattr(model, cand) and isinstance(getattr(model, cand), int):
            depth_attr_name = cand
            orig_attr_val = getattr(model, cand)
            break

    # Check whether step target accepts `n_steps` kwarg
    step_target: Callable[..., Any]
    if step_fn is not None:
        step_target = step_fn
    elif hasattr(model, "forward_step_packed") and callable(model.forward_step_packed):
        step_target = model.forward_step_packed
    else:
        step_target = _resolve_packed_module(packed_mod).forward_step_packed
    t_names, t_varkw = _accepted_kwargs(step_target)
    accepts_n_steps = bool(t_varkw or ("n_steps" in t_names))

    hooks_used: list[str] = []
    if set_eval_depth is not None:
        hooks_used.append("set_eval_depth")
    elif callable(model_set_depth):
        hooks_used.append(model_set_depth_label)
    if accepts_n_steps:
        hooks_used.append("n_steps_kwarg")
    if not hooks_used and depth_attr_name is not None:
        hooks_used.append(f"attr:{depth_attr_name}")
    depth_hook_label = "+".join(hooks_used) if hooks_used else "none"

    before_sha256 = model_weights_sha256(model)
    was_training = model.training
    model.eval()
    by_depth: dict[int, dict[str, Any]] = {}
    t_total_0 = time.perf_counter()

    try:
        for r in depth_list:
            if set_eval_depth is not None:
                set_eval_depth(model, r)
            elif callable(model_set_depth):
                model_set_depth(r)
            elif not accepts_n_steps and depth_attr_name is not None:
                setattr(model, depth_attr_name, r)

            step_call = _build_step_callable(
                model,
                step_fn=step_fn,
                packed_mod=packed_mod,
                compute_aux=False,
                use_triton_step=use_triton_step,
                attn_mode=attn_mode,
                n_steps=(r if accepts_n_steps else None),
            )
            res_r = _run_packed_eval_rounds(
                model,
                [seed_list],
                step_call=step_call,
                init_state_fn=init_state_fn,
                record_action_fn=record_action_fn,
                tta_update_fn=None,
                tta_reset_round_fn=None,
                perturber=perturber,
                character=character,
                ascension=ascension,
                dev=dev,
                batch_size=batch_size,
                use_bf16=use_bf16,
            )[0]
            res_r["depth"] = r
            by_depth[r] = res_r
    finally:
        for sub, orig_r in orig_sub_eval_steps:
            if hasattr(sub, "set_eval_steps") and callable(sub.set_eval_steps):
                sub.set_eval_steps(orig_r)
            else:
                sub.eval_steps = orig_r
        if depth_attr_name is not None:
            setattr(model, depth_attr_name, orig_attr_val)
        if was_training:
            model.train()

    total_wall_s = time.perf_counter() - t_total_0
    after_sha256 = model_weights_sha256(model)
    assert before_sha256 == after_sha256, (
        "Slow-weight drift detected during compute-depth scaling sweep! "
        f"before={before_sha256} != after={after_sha256}"
    )

    base_depth = 0 if 0 in by_depth else (1 if 1 in by_depth else depth_list[0])
    vs_base: dict[int, dict[str, Any]] = {
        r: paired_comparison_stats(by_depth[base_depth], by_depth[r], check_seeds=True)
        for r in depth_list
        if r != base_depth
    }
    vs_r0: dict[int, dict[str, Any]] = (
        {
            r: paired_comparison_stats(by_depth[0], by_depth[r], check_seeds=True)
            for r in depth_list
            if r != 0
        }
        if 0 in by_depth
        else {}
    )
    vs_r1: dict[int, dict[str, Any]] = (
        {
            r: paired_comparison_stats(by_depth[1], by_depth[r], check_seeds=True)
            for r in depth_list
            if r != 1
        }
        if 1 in by_depth
        else {}
    )

    best_depth = max(
        depth_list,
        key=lambda r: (
            by_depth[r]["win_rate"],
            by_depth[r]["act2_clear"],
            by_depth[r]["act1_clear"],
            by_depth[r]["mean_floor"],
        ),
    )

    return {
        "n_seeds": len(seed_list),
        "seeds": seed_list,
        "depths": depth_list,
        "base_depth": base_depth,
        "best_depth": best_depth,
        "depth_hook": depth_hook_label,
        "character": character,
        "ascension": int(ascension),
        "perturbation": perturber.describe(),
        "weights_sha256_before": before_sha256,
        "weights_sha256_after": after_sha256,
        "slow_weights_invariant": True,
        "weight_sha256_unchanged": True,
        "by_depth": by_depth,
        "vs_base": vs_base,
        "vs_r0": vs_r0,
        "vs_r1": vs_r1,
        "wall_time_s": float(total_wall_s),
    }


# =============================================================================
# 6. Dual-EMA Shadow Weight Tracker (`DualEMATracker`)
# =============================================================================


def _clean_param_name(name: str) -> str:
    return name.replace("._orig_mod.", ".")


class DualEMATracker:
    """Lightweight multi-decay EMA weight tracker (default `ema_0996` & `ema_0999`).

    Maintains detached shadow parameter dicts on CPU or GPU for seamless checkpointing
    and evaluation inside `fast_trainer.py`, with exact exponential decay math:
        `shadow = decay * shadow + (1.0 - decay) * live`
    """

    @staticmethod
    def decay_key(decay: float) -> str:
        """Canonical checkpoint key for a decay value (e.g., `0.996` -> `'ema_0996'`)."""
        s = f"{float(decay):.10f}".rstrip("0").rstrip(".")
        if "." in s:
            whole, frac = s.split(".", 1)
            return f"ema_{whole}{frac}"
        return f"ema_{s}"

    def __init__(
        self,
        model: nn.Module,
        decays: Sequence[float] = (0.996, 0.999),
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        include_buffers: bool = False,
    ) -> None:
        decay_list = tuple(float(d) for d in decays)
        if not decay_list:
            raise ValueError("decays must be non-empty")
        for d in decay_list:
            if not (0.0 <= d <= 1.0):
                raise ValueError(f"Each EMA decay must be in [0.0, 1.0], got {d}")
        if len(set(self.decay_key(d) for d in decay_list)) != len(decay_list):
            raise ValueError(f"Duplicate decay values in decays={decay_list}")

        self.decays: tuple[float, ...] = decay_list
        self.device: torch.device | None = torch.device(device) if device is not None else None
        self.dtype: torch.dtype | None = dtype
        self.include_buffers: bool = bool(include_buffers)
        self.num_updates: int = 0

        self._shadows: dict[float, dict[str, torch.Tensor]] = {}
        self._buffers: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            base_params: dict[str, torch.Tensor] = {}
            for name, p in model.named_parameters():
                clean = _clean_param_name(name)
                tgt_dev = self.device if self.device is not None else p.device
                tgt_dtype = self.dtype if (self.dtype is not None and p.is_floating_point()) else p.dtype
                base_params[clean] = p.detach().to(device=tgt_dev, dtype=tgt_dtype, copy=True)

            for d in self.decays:
                self._shadows[d] = {k: v.clone() for k, v in base_params.items()}

            if self.include_buffers:
                for name, b in model.named_buffers():
                    clean = _clean_param_name(name)
                    tgt_dev = self.device if self.device is not None else b.device
                    self._buffers[clean] = b.detach().to(device=tgt_dev, copy=True)

    def _resolve_decay(self, decay: float | str) -> float:
        if isinstance(decay, str):
            for d in self.decays:
                if self.decay_key(d) == decay:
                    return d
            raise KeyError(f"Unknown EMA key {decay!r}; tracked keys: {[self.decay_key(d) for d in self.decays]}")
        df = float(decay)
        for d in self.decays:
            if math.isclose(d, df, rel_tol=0.0, abs_tol=1e-9):
                return d
        raise KeyError(f"Decay {decay} not tracked; tracked decays: {self.decays}")

    @property
    def shadows(self) -> dict[float, dict[str, torch.Tensor]]:
        return self._shadows

    @property
    def ema_0996(self) -> dict[str, torch.Tensor]:
        return self.get_shadow(0.996)

    @property
    def ema_0999(self) -> dict[str, torch.Tensor]:
        return self.get_shadow(0.999)

    def get_shadow(self, decay: float | str) -> dict[str, torch.Tensor]:
        return self._shadows[self._resolve_decay(decay)]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Advance all tracked EMA shadows by one step from `model`'s current parameters."""
        live_params = {_clean_param_name(k): p.detach() for k, p in model.named_parameters()}
        for d, shadow in self._shadows.items():
            alpha = 1.0 - d
            for name, s_tensor in shadow.items():
                if name not in live_params:
                    raise KeyError(f"Parameter {name!r} missing from model during EMA update")
                src = live_params[name]
                if src.device != s_tensor.device or src.dtype != s_tensor.dtype:
                    src = src.to(device=s_tensor.device, dtype=s_tensor.dtype)
                if s_tensor.is_floating_point():
                    s_tensor.lerp_(src, alpha)
                else:
                    s_tensor.copy_(src)

        if self.include_buffers:
            live_bufs = {_clean_param_name(k): b.detach() for k, b in model.named_buffers()}
            for name, b_tensor in self._buffers.items():
                if name in live_bufs:
                    src_b = live_bufs[name]
                    b_tensor.copy_(src_b.to(device=b_tensor.device, dtype=b_tensor.dtype))

        self.num_updates += 1

    @torch.no_grad()
    def apply_to(self, target_model: nn.Module, decay: float | str) -> nn.Module:
        """Copy the shadow weights for `decay` into `target_model` in-place and return it."""
        shadow = self.get_shadow(decay)
        matched = 0
        for name, p in target_model.named_parameters():
            clean = _clean_param_name(name)
            if clean not in shadow:
                raise KeyError(f"Target model parameter {clean!r} not present in EMA shadow")
            src = shadow[clean]
            p.copy_(src.to(device=p.device, dtype=p.dtype))
            matched += 1
        if matched != len(shadow):
            target_names = {_clean_param_name(n) for n, _ in target_model.named_parameters()}
            missing = sorted(set(shadow.keys()) - target_names)
            raise KeyError(f"Target model missing tracked EMA parameters: {missing[:5]}")

        if self.include_buffers:
            for name, b in target_model.named_buffers():
                clean = _clean_param_name(name)
                if clean in self._buffers:
                    b.copy_(self._buffers[clean].to(device=b.device, dtype=b.dtype))
        return target_model

    @torch.no_grad()
    def clone_model_with_ema(
        self,
        template_model: nn.Module,
        decay: float | str,
        *,
        device: torch.device | str | None = None,
    ) -> nn.Module:
        """Deep-copy `template_model`, load `decay` shadow weights, freeze grads, and move to `device`."""
        cloned = copy.deepcopy(template_model)
        if device is not None:
            cloned = cloned.to(device)
        self.apply_to(cloned, decay)
        for p in cloned.parameters():
            p.requires_grad_(False)
        return cloned

    def state_dict(self) -> dict[str, Any]:
        """Serialize tracker metadata and all shadow dicts for checkpointing."""
        return {
            "decays": list(self.decays),
            "num_updates": int(self.num_updates),
            "include_buffers": bool(self.include_buffers),
            "decay_by_key": {self.decay_key(d): float(d) for d in self.decays},
            "shadows": {
                self.decay_key(d): {k: v.detach().clone() for k, v in sd.items()}
                for d, sd in self._shadows.items()
            },
            "buffers": {k: v.detach().clone() for k, v in self._buffers.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore tracker metadata and all shadow dicts from a checkpoint `state_dict()`."""
        decays = tuple(float(d) for d in state["decays"])
        if not decays:
            raise ValueError("Checkpoint EMA state has empty decays")
        shadows_raw = state["shadows"]
        decay_by_key = state.get("decay_by_key")

        new_shadows: dict[float, dict[str, torch.Tensor]] = {}
        for d in decays:
            key = self.decay_key(d)
            if key not in shadows_raw:
                # Fallback lookup via decay_by_key if formatted differently
                alt = (
                    next((k for k, v in decay_by_key.items() if math.isclose(float(v), d, abs_tol=1e-9)), None)
                    if isinstance(decay_by_key, Mapping)
                    else None
                )
                if alt is None or alt not in shadows_raw:
                    raise KeyError(f"EMA shadow for decay={d} (key={key!r}) missing in state_dict")
                key = alt
            existing_sd = self._shadows.get(d, {})
            restored_sd: dict[str, torch.Tensor] = {}
            for name, tensor in shadows_raw[key].items():
                clean = _clean_param_name(name)
                if self.device is not None:
                    tgt_dev = self.device
                elif clean in existing_sd:
                    tgt_dev = existing_sd[clean].device
                else:
                    tgt_dev = tensor.device
                if self.dtype is not None and tensor.is_floating_point():
                    tgt_dtype = self.dtype
                elif clean in existing_sd:
                    tgt_dtype = existing_sd[clean].dtype
                else:
                    tgt_dtype = tensor.dtype
                restored_sd[clean] = tensor.detach().to(device=tgt_dev, dtype=tgt_dtype, copy=True)
            new_shadows[d] = restored_sd

        self.decays = decays
        self._shadows = new_shadows
        self.num_updates = int(state.get("num_updates", 0))
        self.include_buffers = bool(state.get("include_buffers", False))

        bufs_raw = state.get("buffers", {})
        new_bufs: dict[str, torch.Tensor] = {}
        for name, b in bufs_raw.items():
            clean = _clean_param_name(name)
            tgt_dev = self.device if self.device is not None else (
                self._buffers[clean].device if clean in self._buffers else b.device
            )
            new_bufs[clean] = b.detach().to(device=tgt_dev, copy=True)
        self._buffers = new_bufs
