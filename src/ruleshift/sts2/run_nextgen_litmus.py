"""Comprehensive Real-STS2 Next-Gen Litmus Evaluation Runner (`run_nextgen_litmus.py`).

Evaluates any set of trained `1.06M` real-STS2 checkpoints (`lv6`, `gdn`, `a10`, `rcot`,
`gdn_rcot`, `a11`, `a12`, `rcot_a11`) on 4 rigorous, strictly `no-SL`, cryptographically
weight-invariance-verified benchmarks:

  1. **Head-to-Head A0 Paired Matrix** (`200` unseen DEV seeds `160M..160M+199`),
     evaluating BOTH `ema_state_dict` (0.996) and `ema_0999_state_dict` (0.999, if saved),
     with exact two-sided McNemar p-values, Wilson 95% CIs, and paired floor z-scores.
  2. **Test-Time Compute-Depth Scaling (`R = 1, 2, 3, 4, 6`)** on every `rcot`-equipped arm
     with FROZEN slow weights (SHA-256 asserted).
  3. **Zero-Backprop Online TTA — `A0 -> A10` Ascension Shift** (`3` persistent rounds,
     SHA-256 asserted) across ALL arms + causal fast-dynamics / imagination ablations.
  4. **Zero-Backprop Online TTA — Real-STS2 Card-ID Rule-Swap (`permute_cards` & `oov_cards`)**
     (`3` persistent rounds, SHA-256 asserted) across ALL arms + causal ablations.

Usage:
  python -m ruleshift.sts2.run_nextgen_litmus \
    --arm lv6=/path/to/lv6_1m_best.pt \
    --arm gdn=/path/to/gdn_1m_best.pt \
    --arm a10=/path/to/a10_1m_best.pt \
    --arm rcot=/path/to/rcot_1m_best.pt \
    --arm a11=/path/to/a11_1m_best.pt \
    --arm rcot_a11=/path/to/rcot_a11_1m_best.pt \
    --out /path/to/results_nextgen_litmus.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from .fast_trainer import PRESET_1M, _strip_orig_mod
from .model import SpireE2EModel, build_spire_model
from .nextgen_eval import (
    evaluate_depth_scaling,
    evaluate_zero_backprop_tta,
    model_weights_sha256,
    paired_comparison_stats,
    wilson_ci,
)


def _load_ckpt_model(
    arch: str,
    ckpt_path: str | Path,
    *,
    weight_key: str = "ema_state_dict",
    device: torch.device,
) -> tuple[SpireE2EModel, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_spire_model(arch, **PRESET_1M).to(device)
    if weight_key in ck and ck[weight_key] is not None:
        sd = _strip_orig_mod(ck[weight_key])
    elif "ema_state_dict" in ck and ck["ema_state_dict"] is not None:
        sd = _strip_orig_mod(ck["ema_state_dict"])
    else:
        sd = _strip_orig_mod(ck["model_state_dict"])
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, ck


def _enrich_eval_stats(res: dict[str, Any]) -> dict[str, Any]:
    """Add median/p90/max/floor>=45 and Wilson 95% CIs cleanly."""
    floors = np.asarray(res.get("per_seed_floor", []), dtype=np.float64)
    n = int(res.get("n_seeds", len(floors)))
    wins = int(sum(res.get("per_seed_won", [])))
    a1 = int(sum(res.get("per_seed_act1", [])))
    a2 = int(sum(res.get("per_seed_act2", [])))
    out = dict(res)
    out["win_ci95"] = list(wilson_ci(wins, n))
    out["act1_ci95"] = list(wilson_ci(a1, n))
    out["act2_ci95"] = list(wilson_ci(a2, n))
    if len(floors) > 0:
        out["median_floor"] = float(np.median(floors))
        out["p90_floor"] = float(np.percentile(floors, 90))
        out["max_floor"] = int(np.max(floors))
        out["floor_ge_45"] = int(np.sum(floors >= 45))
    return out


def _compact_round(res: dict[str, Any]) -> dict[str, Any]:
    """Keep rich summary stats while dropping giant per-seed lists for clean JSON archiving."""
    keep_keys = (
        "n_seeds",
        "win_rate",
        "act1_clear",
        "act2_clear",
        "mean_floor",
        "median_floor",
        "p90_floor",
        "max_floor",
        "floor_ge_45",
        "mean_reward",
        "win_ci95",
        "act1_ci95",
        "act2_ci95",
        "decisions",
        "wall_time_s",
        "ms_per_decision",
        "depth",
    )
    return {k: res[k] for k in keep_keys if k in res}


def _compact_tta(tta: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_seeds": tta["n_seeds"],
        "n_rounds": tta["n_rounds"],
        "ascension": tta["ascension"],
        "perturbation": tta["perturbation"],
        "weights_sha256_before": tta["weights_sha256_before"],
        "weights_sha256_after": tta["weights_sha256_after"],
        "slow_weights_invariant": tta["slow_weights_invariant"],
        "wall_time_s": tta["wall_time_s"],
        "rounds": [_compact_round(_enrich_eval_stats(r)) for r in tta["rounds"]],
        "round1_vs_last": tta["round1_vs_last"],
        "round1_vs_each": tta["round1_vs_each"],
    }


def _eval_single_round_a0(
    model: SpireE2EModel,
    seeds: Sequence[int],
    *,
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> dict[str, Any]:
    res = evaluate_zero_backprop_tta(
        model,
        seeds,
        n_rounds=1,
        ascension=0,
        perturbation="none",
        device=device,
        batch_size=batch_size,
        use_bf16=use_bf16,
    )
    return _enrich_eval_stats(res["round1"])


def run_litmus_suite(
    arms: list[tuple[str, str, str]],  # list of (label, arch, ckpt_path)
    *,
    device: torch.device,
    a0_n_seeds: int = 200,
    tta_n_seeds: int = 100,
    tta_rounds: int = 3,
    seed_start: int = 160_000_000,
    batch_size: int = 64,
    depths: tuple[int, ...] = (1, 2, 3, 4, 6),
    use_bf16: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    a0_seeds = list(range(seed_start, seed_start + a0_n_seeds))
    tta_seeds = list(range(seed_start, seed_start + tta_n_seeds))

    report: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "a0_n_seeds": a0_n_seeds,
            "tta_n_seeds": tta_n_seeds,
            "tta_rounds": tta_rounds,
            "seed_start": seed_start,
            "depths": list(depths),
            "arms": [{"label": lbl, "arch": arch, "ckpt": ckpt} for lbl, arch, ckpt in arms],
        },
        "litmus1_a0_paired": {},
        "litmus1_a0_ema0999": {},
        "litmus1_pairwise_vs_lv6": {},
        "litmus1_pairwise_vs_a10": {},
        "litmus2_depth_scaling": {},
        "litmus3a_a10_tta": {},
        "litmus3b_permute_cards_tta": {},
        "litmus3c_oov_cards_tta": {},
        "litmus4_causal_ablations": {},
    }

    a0_full: dict[str, dict[str, Any]] = {}
    loaded_models: dict[str, tuple[str, SpireE2EModel, dict[str, Any]]] = {}

    print("\n================ [LITMUS 1] A0 HEAD-TO-HEAD PAIRED MATRIX ================", flush=True)
    for label, arch, ckpt_path in arms:
        model, ck = _load_ckpt_model(arch, ckpt_path, weight_key="ema_state_dict", device=device)
        loaded_models[label] = (arch, model, ck)
        res = _eval_single_round_a0(model, a0_seeds, device=device, batch_size=batch_size, use_bf16=use_bf16)
        a0_full[label] = res
        comp = _compact_round(res)
        comp["params"] = model.num_parameters()
        comp["decisions_trained"] = int(ck.get("decisions", 0))
        comp["weights_sha256"] = model_weights_sha256(model)
        report["litmus1_a0_paired"][label] = comp
        print(
            f"  [{label:<10} | {arch:<8} | {model.num_parameters():>9,}p | {comp['decisions_trained']/1e6:5.2f}M] "
            f"WR={res['win_rate']*100:5.1f}% | A1={res['act1_clear']*100:5.1f}% | "
            f"A2={res['act2_clear']*100:5.1f}% | Fl={res['mean_floor']:5.2f} "
            f"(med={res['median_floor']:.1f}, p90={res['p90_floor']:.1f}, >=45:{res['floor_ge_45']}) | "
            f"Rew={res['mean_reward']:.4f}",
            flush=True,
        )

        # Evaluate EMA0.999 shadow weights whenever saved in checkpoint!
        if "ema_0999_state_dict" in ck and ck["ema_0999_state_dict"] is not None:
            m999, _ = _load_ckpt_model(arch, ckpt_path, weight_key="ema_0999_state_dict", device=device)
            res999 = _eval_single_round_a0(
                m999, a0_seeds, device=device, batch_size=batch_size, use_bf16=use_bf16
            )
            diff_999 = paired_comparison_stats(res, res999, check_seeds=True)
            report["litmus1_a0_ema0999"][label] = {
                "metrics": _compact_round(res999),
                "vs_ema0996": diff_999,
            }
            print(
                f"    -> EMA0.999: WR={res999['win_rate']*100:5.1f}% | A1={res999['act1_clear']*100:5.1f}% "
                f"(Δ={diff_999['act1_clear']['delta']*100:+5.1f}pp, p={diff_999['act1_clear']['mcnemar_p']:.4f}) | "
                f"A2={res999['act2_clear']*100:5.1f}% | Fl={res999['mean_floor']:5.2f} "
                f"(Δ={diff_999['floor']['mean_delta']:+.2f}, z={diff_999['floor']['z_score']:+.2f})",
                flush=True,
            )
            del m999

    # Pairwise exact McNemar & floor z-score matrices vs lv6 and vs a10
    for ref_key, target_dict in (
        ("lv6", report["litmus1_pairwise_vs_lv6"]),
        ("a10", report["litmus1_pairwise_vs_a10"]),
    ):
        if ref_key in a0_full:
            print(f"\n  --- Pairwise Paired Stats vs {ref_key.upper()} ({a0_n_seeds} seeds) ---", flush=True)
            for label, res in a0_full.items():
                if label == ref_key:
                    continue
                st = paired_comparison_stats(a0_full[ref_key], res, check_seeds=True)
                target_dict[label] = st
                print(
                    f"    {label:<10} vs {ref_key:<4}: "
                    f"ΔA1={st['act1_clear']['delta']*100:+5.1f}pp (p={st['act1_clear']['mcnemar_p']:.4f}) | "
                    f"ΔA2={st['act2_clear']['delta']*100:+5.1f}pp (p={st['act2_clear']['mcnemar_p']:.4f}) | "
                    f"ΔWR={st['win_rate']['delta']*100:+5.1f}pp (p={st['win_rate']['mcnemar_p']:.4f}) | "
                    f"ΔFl={st['floor']['mean_delta']:+5.2f}±{st['floor']['se']:.2f} (z={st['floor']['z_score']:+.2f})",
                    flush=True,
                )

    print("\n================ [LITMUS 2] TEST-TIME COMPUTE-DEPTH SCALING ================", flush=True)
    for label, (arch, model, _) in loaded_models.items():
        if not model.cfg.use_rcot:
            continue
        ds = evaluate_depth_scaling(
            model,
            a0_seeds,
            depths=depths,
            device=device,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        # Restore default eval steps
        model.set_eval_steps(2)
        comp_ds = {
            "n_seeds": ds["n_seeds"],
            "depths": ds["depths"],
            "base_depth": ds["base_depth"],
            "best_depth": ds["best_depth"],
            "depth_hook": ds["depth_hook"],
            "slow_weights_invariant": ds["slow_weights_invariant"],
            "weights_sha256": ds["weights_sha256_after"],
            "by_depth": {str(r): _compact_round(_enrich_eval_stats(v)) for r, v in ds["by_depth"].items()},
            "vs_base": {str(r): v for r, v in ds["vs_base"].items()},
            "wall_time_s": ds["wall_time_s"],
        }
        report["litmus2_depth_scaling"][label] = comp_ds
        print(f"  [{label:<10} | hook={ds['depth_hook']} | best_R={ds['best_depth']} | sha_ok={ds['slow_weights_invariant']}]", flush=True)
        for r in ds["depths"]:
            rv = ds["by_depth"][r]
            delta_s = ""
            if r in ds["vs_base"]:
                vb = ds["vs_base"][r]
                delta_s = (
                    f" | vs R=1: ΔA1={vb['act1_clear']['delta']*100:+5.1f}pp (p={vb['act1_clear']['mcnemar_p']:.4f}), "
                    f"ΔFl={vb['floor']['mean_delta']:+.2f} (z={vb['floor']['z_score']:+.2f})"
                )
            print(
                f"    R={r}: WR={rv['win_rate']*100:4.1f}% | A1={rv['act1_clear']*100:5.1f}% | "
                f"A2={rv['act2_clear']*100:5.1f}% | Fl={rv['mean_floor']:5.2f} | "
                f"{rv['ms_per_decision']:.3f}ms/dec{delta_s}",
                flush=True,
            )

    print("\n================ [LITMUS 3A] ZERO-BACKPROP TTA: A0 -> A10 ================", flush=True)
    for label, (arch, model, _) in loaded_models.items():
        tta = evaluate_zero_backprop_tta(
            model,
            tta_seeds,
            n_rounds=tta_rounds,
            ascension=10,
            perturbation="none",
            device=device,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        report["litmus3a_a10_tta"][label] = _compact_tta(tta)
        r1, rl, cmp = tta["round1"], tta["round_last"], tta["round1_vs_last"]
        print(
            f"  [{label:<10} | A10 TTA | sha_ok={tta['slow_weights_invariant']}] "
            f"R1: A1={r1['act1_clear']*100:5.1f}% Fl={r1['mean_floor']:5.2f} -> "
            f"R{tta_rounds}: A1={rl['act1_clear']*100:5.1f}% Fl={rl['mean_floor']:5.2f} | "
            f"ΔA1={cmp['act1_clear']['delta']*100:+5.1f}pp (p={cmp['act1_clear']['mcnemar_p']:.4f}) "
            f"ΔFl={cmp['floor']['mean_delta']:+.2f} (z={cmp['floor']['z_score']:+.2f})",
            flush=True,
        )

    print("\n================ [LITMUS 3B] ZERO-BACKPROP TTA: CARD-ID PERMUTATION ================", flush=True)
    for label, (arch, model, _) in loaded_models.items():
        tta = evaluate_zero_backprop_tta(
            model,
            tta_seeds,
            n_rounds=tta_rounds,
            ascension=0,
            perturbation="permute_cards",
            perturb_frac=1.0,
            perturb_seed=2026,
            device=device,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        report["litmus3b_permute_cards_tta"][label] = _compact_tta(tta)
        r1, rl, cmp = tta["round1"], tta["round_last"], tta["round1_vs_last"]
        print(
            f"  [{label:<10} | PERMUTE | sha_ok={tta['slow_weights_invariant']}] "
            f"R1: A1={r1['act1_clear']*100:5.1f}% Fl={r1['mean_floor']:5.2f} -> "
            f"R{tta_rounds}: A1={rl['act1_clear']*100:5.1f}% Fl={rl['mean_floor']:5.2f} | "
            f"ΔA1={cmp['act1_clear']['delta']*100:+5.1f}pp (p={cmp['act1_clear']['mcnemar_p']:.4f}) "
            f"ΔFl={cmp['floor']['mean_delta']:+.2f} (z={cmp['floor']['z_score']:+.2f})",
            flush=True,
        )

    print("\n================ [LITMUS 3C] ZERO-BACKPROP TTA: OOV CARDS (50% MASKED) ================", flush=True)
    for label, (arch, model, _) in loaded_models.items():
        tta = evaluate_zero_backprop_tta(
            model,
            tta_seeds,
            n_rounds=tta_rounds,
            ascension=0,
            perturbation="oov_cards",
            perturb_frac=0.5,
            perturb_seed=2026,
            device=device,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
        report["litmus3c_oov_cards_tta"][label] = _compact_tta(tta)
        r1, rl, cmp = tta["round1"], tta["round_last"], tta["round1_vs_last"]
        print(
            f"  [{label:<10} | OOV 50% | sha_ok={tta['slow_weights_invariant']}] "
            f"R1: A1={r1['act1_clear']*100:5.1f}% Fl={r1['mean_floor']:5.2f} -> "
            f"R{tta_rounds}: A1={rl['act1_clear']*100:5.1f}% Fl={rl['mean_floor']:5.2f} | "
            f"ΔA1={cmp['act1_clear']['delta']*100:+5.1f}pp (p={cmp['act1_clear']['mcnemar_p']:.4f}) "
            f"ΔFl={cmp['floor']['mean_delta']:+.2f} (z={cmp['floor']['z_score']:+.2f})",
            flush=True,
        )

    print("\n================ [LITMUS 4] CAUSAL COMPONENT ABLATIONS ================", flush=True)
    for label, (arch, model, _) in loaded_models.items():
        if model.cfg.use_world_model and model.wm_planner is not None:
            abl: dict[str, Any] = {}
            base_a0 = a0_full[label]
            # 1) Plan bonus ON vs OFF on A0 (200 seeds)
            model.set_plan_scale(0.0)
            res_no_plan = _eval_single_round_a0(model, a0_seeds, device=device, batch_size=batch_size, use_bf16=use_bf16)
            model.set_plan_scale(1.0)
            abl["a0_plan_on_vs_off"] = {
                "plan_off": _compact_round(res_no_plan),
                "plan_on_vs_off": paired_comparison_stats(res_no_plan, base_a0, check_seeds=True),
            }
            # 2) Fast dynamics ON vs OFF on A0 (200 seeds)
            model.set_fast_scale(0.0)
            res_no_fast = _eval_single_round_a0(model, a0_seeds, device=device, batch_size=batch_size, use_bf16=use_bf16)
            model.set_fast_scale(1.0)
            abl["a0_fast_on_vs_off"] = {
                "fast_off": _compact_round(res_no_fast),
                "fast_on_vs_off": paired_comparison_stats(res_no_fast, base_a0, check_seeds=True),
            }
            # 3) Fast dynamics ON vs OFF under Card-ID Permutation (100 seeds, 3 rounds)
            model.set_fast_scale(0.0)
            tta_perm_off = evaluate_zero_backprop_tta(
                model, tta_seeds, n_rounds=tta_rounds, ascension=0,
                perturbation="permute_cards", perturb_frac=1.0, perturb_seed=2026,
                device=device, batch_size=batch_size, use_bf16=use_bf16,
            )
            model.set_fast_scale(1.0)
            abl["permute_fast_off"] = _compact_tta(tta_perm_off)
            abl["learned_plan_scale"] = float(2.0 * torch.tanh(0.5 * model.wm_planner.plan_scale.detach()).item())
            abl["learned_fast_gain"] = float(model.wm_planner.fast_gain.detach().item())

            # 4) Forced Test-Time Imagination (`plan_override = 0.5, 1.0`) — isolates whether
            #    the learned world model (`dp_r2`, `dz_cos`) and closed-form fast dynamics
            #    help on stationary A0 or OOD Card-ID Permutation even if PPO annealed `plan_scale -> 0`.
            #    Zero parameter modification (`plan_override` is non-persistent buffer, SHA-256 unchanged!).
            forced_a0: dict[str, Any] = {}
            forced_permute: dict[str, Any] = {}
            for ps_val in (0.5, 1.0):
                ps_key = f"{ps_val:.1f}"
                model.set_plan_override(ps_val)
                model.set_fast_scale(1.0)
                res_ps_a0 = _eval_single_round_a0(
                    model, a0_seeds, device=device, batch_size=batch_size, use_bf16=use_bf16
                )
                forced_a0[ps_key] = {
                    "metrics": _compact_round(res_ps_a0),
                    "vs_default": paired_comparison_stats(base_a0, res_ps_a0, check_seeds=True),
                }
                tta_perm_fast_on = evaluate_zero_backprop_tta(
                    model, tta_seeds, n_rounds=tta_rounds, ascension=0,
                    perturbation="permute_cards", perturb_frac=1.0, perturb_seed=2026,
                    device=device, batch_size=batch_size, use_bf16=use_bf16,
                )
                model.set_fast_scale(0.0)
                tta_perm_fast_off = evaluate_zero_backprop_tta(
                    model, tta_seeds, n_rounds=tta_rounds, ascension=0,
                    perturbation="permute_cards", perturb_frac=1.0, perturb_seed=2026,
                    device=device, batch_size=batch_size, use_bf16=use_bf16,
                )
                model.set_fast_scale(1.0)
                forced_permute[ps_key] = {
                    "fast_on": _compact_tta(tta_perm_fast_on),
                    "fast_off": _compact_tta(tta_perm_fast_off),
                    "round_last_fast_on_vs_off": paired_comparison_stats(
                        tta_perm_fast_off["round_last"], tta_perm_fast_on["round_last"], check_seeds=True
                    ),
                }
                p_on_r1 = tta_perm_fast_on["round1"]
                p_on_rl = tta_perm_fast_on["round_last"]
                p_off_rl = tta_perm_fast_off["round_last"]
                c_fast = forced_permute[ps_key]["round_last_fast_on_vs_off"]
                print(
                    f"    [plan_override={ps_key}] A0: A1={res_ps_a0['act1_clear']*100:5.1f}% Fl={res_ps_a0['mean_floor']:5.2f} | "
                    f"PERMUTE fast=ON: R1 Fl={p_on_r1['mean_floor']:5.2f} -> R{tta_rounds} Fl={p_on_rl['mean_floor']:5.2f} "
                    f"(vs fast=OFF R{tta_rounds} Fl={p_off_rl['mean_floor']:5.2f}, "
                    f"ΔFl={c_fast['floor']['mean_delta']:+.2f}, z={c_fast['floor']['z_score']:+.2f})",
                    flush=True,
                )
            model.set_plan_override(None)
            model.set_fast_scale(1.0)
            abl["forced_imag_a0"] = forced_a0
            abl["forced_imag_permute"] = forced_permute

            report["litmus4_causal_ablations"][label] = abl
            dp = abl["a0_plan_on_vs_off"]["plan_on_vs_off"]
            df = abl["a0_fast_on_vs_off"]["fast_on_vs_off"]
            print(
                f"  [{label:<10} ABLATION] learned_plan_scale={abl['learned_plan_scale']:+.4f} "
                f"fast_gain={abl['learned_fast_gain']:.4f} | "
                f"Plan ON-OFF: ΔA1={dp['act1_clear']['delta']*100:+5.1f}pp ΔFl={dp['floor']['mean_delta']:+.2f} (z={dp['floor']['z_score']:+.2f}) | "
                f"Fast ON-OFF: ΔA1={df['act1_clear']['delta']*100:+5.1f}pp ΔFl={df['floor']['mean_delta']:+.2f} (z={df['floor']['z_score']:+.2f})",
                flush=True,
            )

    report["meta"]["total_wall_time_s"] = round(time.perf_counter() - t_all, 1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Full Next-Gen Litmus Suite report -> {out_path} ({report['meta']['total_wall_time_s']}s)", flush=True)
    return report


def _parse_arm_spec(spec: str) -> tuple[str, str, str]:
    """Parse `label:arch=/path` or `arch=/path`."""
    lhs, path = spec.split("=", 1)
    if ":" in lhs:
        label, arch = lhs.split(":", 1)
    else:
        label = arch = lhs
    return label.strip(), arch.strip(), path.strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Real-STS2 Next-Gen Architecture Litmus Evaluation Suite")
    p.add_argument("--arm", action="append", required=True, help="Arm spec `arch=/path/to/best.pt` or `label:arch=/path`")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--a0-seeds", type=int, default=200)
    p.add_argument("--tta-seeds", type=int, default=100)
    p.add_argument("--tta-rounds", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=160_000_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--depths", type=str, default="1,2,3,4,6")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    arms = [_parse_arm_spec(s) for s in args.arm]
    depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
    run_litmus_suite(
        arms,
        device=torch.device(args.device),
        a0_n_seeds=args.a0_seeds,
        tta_n_seeds=args.tta_seeds,
        tta_rounds=args.tta_rounds,
        seed_start=args.seed_start,
        batch_size=args.batch_size,
        depths=depths,
        use_bf16=not args.no_bf16,
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
