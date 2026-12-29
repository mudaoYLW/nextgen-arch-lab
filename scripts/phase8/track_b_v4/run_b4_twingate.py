"""Phase 8 Track B v4 (`B2-Identifiable` `TwinGateDetourMaze`) Solver & Open-Loop Verifier Runner.

Strictly adheres to `docs/phase8_math_research/dir3_identifiable_benchmark_design.md` §§4–5:
  1. `--stage solvers`:
     - Trains grid-size-agnostic Track B v4 solvers on `TwinGateDetourMaze` `train` (`15×15`) with
       `AdamW(betas=(0.9, 0.95))`, cosine LR with warmup, and `split_v4_weight_decay_params`:
         * `ms_pdhg_v2` (Flagship #4, with `--mspd-backward t_gmres|ckpt_bptt|bptt|neumann`)
         * `dual_semiring_recall_loop`
         * `softmax_recall_loop`
         * `static_iso_param`
         * `static_iso_flops` (Theorem 1 Gate G0 `<= 52%` empirical sanity check)
         * `static_iso_flops_global` (Corollary 1.3 `15×15 -> 21×21` diagnostic)
     - Evaluates zero-shot across `val_id` (`15×15`), `ood_med` (`15×15`), `ood_deep_15` (`15×15`),
       AND `ood_deep_21` (`21×21`!) at `R in {1, 4, 8, 12, 16, 24, 32, 48, 64}` under zero-parameter
       modes (`final`, `min_delta`, `min_kl`), plus optional Gate G0 `train` check.
     - Supports `--shard-out`, `--merge-shards`, `--allow-partial`, `--resume-ckpt`,
       `--save-resume-ckpt`, `--save-ckpt-dir`, `--bf16`, `--device auto|cpu|cuda`, and `--smoke`.
  2. `--stage verifier_cal`:
     - Trains and calibrates strictly Open-Loop verifiers (`pd_alce_v2`, `sc_bpc_v2`, plus optional
       `local_rel_e_v3` baseline comparison on `15×15` splits) strictly on `train` (`15×15`) with
       disjoint parameters and zero solver feedback.
     - Evaluates against saved solver rollouts (`--rollout-ckpts`) across `val_id`, `ood_med`,
       `ood_deep_15`, and `ood_deep_21`, reporting `rollout_binary_auroc` (overall + Type I / Type II),
       `within_maze_hamming_spearman_rho`, `pos_energy_mean` (+ length-blowup ratio `21×21 / val_id`),
       and `disjoint_cycle_sep`.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import glob
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_b.models import SELECTION_MODES
from ruleshift.phase8.track_b.models_v3 import (
    LocalRelationalEnergyVerifier,
    TrackBV3Config,
    generate_crisp_negatives,
)
from ruleshift.phase8.track_b_v4.models_v4 import (
    MSPD_BACKWARD_MODES,
    TRACK_B_V4_ISO_PARAM_SOLVERS,
    TRACK_B_V4_SOLVERS,
    TRACK_B_V4_VERIFIERS,
    BaseV4MazeSolver,
    PDALCEv2Verifier,
    SCBPCv2Verifier,
    TrackBV4Config,
    V4ForwardOutput,
    audit_v4_parity,
    build_v4_solver,
    build_v4_verifier,
    generate_pdalce_negatives,
    split_v4_weight_decay_params,
)
from ruleshift.phase8.track_b_v4.twingate_maze import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
    DEFAULT_TWINGATE_CACHE_DIR,
    DEFAULT_TWINGATE_SPLIT_SIZES,
    TWIN_TYPE_CYCLE,
    TWIN_TYPE_DEADEND,
    TwinGateDetourMaze,
    TwinGateSplit,
    audit_twingate_dataset,
    verify_maze_prediction,
)


EVAL_SPLIT_ORDER: tuple[str, ...] = ("val_id", "ood_med", "ood_deep_15", "ood_deep_21")
ALL_VERIFIER_CHOICES: tuple[str, ...] = TRACK_B_V4_VERIFIERS + ("local_rel_e_v3",)
DEFAULT_EVAL_DEPTHS: tuple[int, ...] = (1, 4, 8, 12, 16, 24, 32, 48, 64)

_MSPD_BACKWARD_ALIASES: dict[str, str] = {
    "t_gmres": "tgmres",
    "tgmres": "tgmres",
    "ckpt_bptt": "ckpt_bptt",
    "bptt": "bptt",
    "neumann": "neumann",
}


def normalize_mspd_backward(mode: str) -> str:
    key = mode.strip().lower()
    if key not in _MSPD_BACKWARD_ALIASES:
        raise ValueError(
            f"Unknown --mspd-backward {mode!r}; valid: t_gmres, tgmres, ckpt_bptt, bptt, neumann"
        )
    out = _MSPD_BACKWARD_ALIASES[key]
    assert out in MSPD_BACKWARD_MODES
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Rank Correlation, AUROC & Schedule Helpers
# ---------------------------------------------------------------------------


def _average_ranks(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size or x_arr.size < 2:
        return 0.0
    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(rx * ry) / denom, -1.0, 1.0))


def compute_energy_auroc(pos_energies: np.ndarray, neg_energies: np.ndarray) -> float:
    """Exact pure-NumPy AUROC where LOWER energy corresponds to positive (`y*`) and HIGHER to wrong drafts."""
    pos = np.asarray(pos_energies, dtype=np.float64).ravel()
    neg = np.asarray(neg_energies, dtype=np.float64).ravel()
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return 0.5
    scores = np.concatenate([-pos, -neg], axis=0)
    ranks = _average_ranks(scores)
    sum_pos_ranks = float(ranks[:n_pos].sum())
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(np.clip(u_stat / float(n_pos * n_neg), 0.0, 1.0))


def _within_maze_step_spearman(signals_2d: np.ndarray, errors_2d: np.ndarray) -> tuple[float, float]:
    n_mazes, n_steps = signals_2d.shape
    if n_mazes == 0 or n_steps < 2:
        return 0.0, 0.0
    rhos: list[float] = []
    for i in range(n_mazes):
        s_seq = signals_2d[i]
        e_seq = errors_2d[i]
        if float(np.ptp(s_seq)) > 1e-12 and float(np.ptp(e_seq)) > 1e-12:
            rhos.append(spearman_rank_corr(s_seq, e_seq))
    return (float(np.mean(rhos)) if rhos else 0.0), (len(rhos) / float(n_mazes))


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.05) -> float:
    warmup = max(1, min(100, int(total_steps) // 10))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _agg_mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size > 0 else None,
        "std": float(arr.std(ddof=0)) if arr.size > 0 else None,
        "values": [float(v) for v in vals],
    }


def _autocast_ctx(device: torch.device, use_bf16: bool) -> Any:
    if not use_bf16:
        return nullcontext()
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# Solver Evaluation Across Arbitrary Grid Sizes (`15×15` & `21×21`) & Depths R
# ---------------------------------------------------------------------------


def _evaluate_predictions_batch(
    grids_np: np.ndarray,
    logits_t: torch.Tensor,
    masks_np: np.ndarray,
    twin_types_np: np.ndarray | None = None,
) -> tuple[int, int, int, int, int, int, int, np.ndarray]:
    with torch.no_grad():
        masks_t = torch.from_numpy(masks_np).to(device=logits_t.device, dtype=logits_t.dtype)
        cell_bce = F.binary_cross_entropy_with_logits(logits_t, masks_t, reduction="none")
        maze_bce_mean = cell_bce.mean(dim=(1, 2)).cpu().numpy()
        pred_masks = (logits_t > 0.0).cpu().numpy()
    exact = valid = opt = 0
    ex_t1 = n_t1 = ex_t2 = n_t2 = 0
    for i in range(len(grids_np)):
        em, vp, ol = verify_maze_prediction(grids_np[i], pred_masks[i], masks_np[i])
        em_i = int(em)
        exact += em_i
        valid += int(vp)
        opt += int(ol)
        if twin_types_np is not None:
            if int(twin_types_np[i]) == TWIN_TYPE_DEADEND:
                n_t1 += 1
                ex_t1 += em_i
            elif int(twin_types_np[i]) == TWIN_TYPE_CYCLE:
                n_t2 += 1
                ex_t2 += em_i
    return exact, valid, opt, ex_t1, n_t1, ex_t2, n_t2, maze_bce_mean


@torch.no_grad()
def evaluate_v4_solver_on_split(
    model: BaseV4MazeSolver,
    split: TwinGateSplit,
    *,
    eval_depths: tuple[int, ...],
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
    use_bf16: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate any grid-size-agnostic v4 solver across `eval_depths` under `final`, `min_delta`, and `min_kl`."""
    model.eval()
    n_total = len(split) if max_samples is None else min(len(split), int(max_samples))
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    max_r = max(sorted_depths)
    modes = SELECTION_MODES

    accum: dict[str, dict[int, dict[str, Any]]] = {
        mode: {
            r: {
                "exact": 0,
                "valid": 0,
                "opt": 0,
                "ex_t1": 0,
                "n_t1": 0,
                "ex_t2": 0,
                "n_t2": 0,
                "bce": [],
                "deltas": [],
                "kls": [],
                "h_norms": [],
                "selected_steps": [],
                "prefix_deltas_2d": [],
                "prefix_kls_2d": [],
                "prefix_bce_2d": [],
            }
            for r in sorted_depths
        }
        for mode in modes
    }

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        grids_np = split.grids[start:end]
        masks_np = split.masks[start:end]
        ttypes_np = split.twin_types[start:end]
        grid_t = torch.from_numpy(grids_np).to(device=device, dtype=torch.long)
        masks_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.float32)

        with _autocast_ctx(device, use_bf16):
            out = model(grid_t, num_steps=max_r, selection_mode="final", return_trace=True)
        assert isinstance(out, V4ForwardOutput)
        all_logits = out.all_logits.float()  # [B, R_avail, H, W]
        step_deltas = out.step_deltas.float()
        draft_kls = out.draft_kls.float()
        h_norms = out.h_norms.float()
        r_avail = int(all_logits.shape[1])

        masks_exp = masks_t.unsqueeze(1).expand_as(all_logits)
        step_bce_np = (
            F.binary_cross_entropy_with_logits(all_logits, masks_exp, reduction="none")
            .mean(dim=(2, 3))
            .cpu()
            .numpy()
        )
        deltas_np = step_deltas.cpu().numpy()
        kls_np = draft_kls.cpu().numpy()
        h_norms_np = h_norms.cpu().numpy()

        bsz = len(grids_np)
        batch_idx = torch.arange(bsz, device=device)
        row_np = np.arange(bsz)

        if r_avail == 1:
            # Non-recurrent static baseline: identical prediction across all R in eval_depths
            em, vp, ol, ex_t1, n_t1, ex_t2, n_t2, bce_m = _evaluate_predictions_batch(
                grids_np, all_logits[:, 0], masks_np, ttypes_np
            )
            ones_step = np.ones((bsz,), dtype=np.float64)
            for mode in modes:
                for r in sorted_depths:
                    rec = accum[mode][r]
                    rec["exact"] += em
                    rec["valid"] += vp
                    rec["opt"] += ol
                    rec["ex_t1"] += ex_t1
                    rec["n_t1"] += n_t1
                    rec["ex_t2"] += ex_t2
                    rec["n_t2"] += n_t2
                    rec["bce"].append(bce_m)
                    rec["deltas"].append(deltas_np[:, 0])
                    rec["h_norms"].append(h_norms_np[:, 0])
                    if mode != "final":
                        rec["selected_steps"].append(ones_step)
            continue

        for r in sorted_depths:
            r_eff = min(r, r_avail)
            # 1) final
            em, vp, ol, ex_t1, n_t1, ex_t2, n_t2, bce_m = _evaluate_predictions_batch(
                grids_np, all_logits[:, r_eff - 1], masks_np, ttypes_np
            )
            rec_f = accum["final"][r]
            rec_f["exact"] += em
            rec_f["valid"] += vp
            rec_f["opt"] += ol
            rec_f["ex_t1"] += ex_t1
            rec_f["n_t1"] += n_t1
            rec_f["ex_t2"] += ex_t2
            rec_f["n_t2"] += n_t2
            rec_f["bce"].append(bce_m)
            rec_f["deltas"].append(deltas_np[:, r_eff - 1])
            rec_f["h_norms"].append(h_norms_np[:, r_eff - 1])
            if r_eff >= 2:
                rec_f["kls"].append(kls_np[:, r_eff - 1])
                rec_f["prefix_deltas_2d"].append(deltas_np[:, :r_eff])
                rec_f["prefix_bce_2d"].append(step_bce_np[:, :r_eff])
            if r_eff >= 3:
                rec_f["prefix_kls_2d"].append(kls_np[:, 1:r_eff])

            # 2) min_delta
            idx_d = (
                torch.zeros((bsz,), device=device, dtype=torch.long)
                if r_eff == 1
                else step_deltas[:, 1:r_eff].argmin(dim=1) + 1
            )
            em_d, vp_d, ol_d, ex1_d, n1_d, ex2_d, n2_d, bce_d = _evaluate_predictions_batch(
                grids_np, all_logits[batch_idx, idx_d], masks_np, ttypes_np
            )
            rec_d = accum["min_delta"][r]
            idx_d_np = idx_d.cpu().numpy()
            rec_d["exact"] += em_d
            rec_d["valid"] += vp_d
            rec_d["opt"] += ol_d
            rec_d["ex_t1"] += ex1_d
            rec_d["n_t1"] += n1_d
            rec_d["ex_t2"] += ex2_d
            rec_d["n_t2"] += n2_d
            rec_d["bce"].append(bce_d)
            rec_d["deltas"].append(deltas_np[row_np, idx_d_np])
            rec_d["h_norms"].append(h_norms_np[row_np, idx_d_np])
            rec_d["selected_steps"].append((idx_d_np + 1).astype(np.float64))
            if r_eff >= 2:
                rec_d["kls"].append(kls_np[row_np, idx_d_np])
                rec_d["prefix_deltas_2d"].append(deltas_np[:, :r_eff])
                rec_d["prefix_bce_2d"].append(step_bce_np[:, :r_eff])
            if r_eff >= 3:
                rec_d["prefix_kls_2d"].append(kls_np[:, 1:r_eff])

            # 3) min_kl
            idx_k = (
                torch.zeros((bsz,), device=device, dtype=torch.long)
                if r_eff == 1
                else draft_kls[:, 1:r_eff].argmin(dim=1) + 1
            )
            em_k, vp_k, ol_k, ex1_k, n1_k, ex2_k, n2_k, bce_k = _evaluate_predictions_batch(
                grids_np, all_logits[batch_idx, idx_k], masks_np, ttypes_np
            )
            rec_k = accum["min_kl"][r]
            idx_k_np = idx_k.cpu().numpy()
            rec_k["exact"] += em_k
            rec_k["valid"] += vp_k
            rec_k["opt"] += ol_k
            rec_k["ex_t1"] += ex1_k
            rec_k["n_t1"] += n1_k
            rec_k["ex_t2"] += ex2_k
            rec_k["n_t2"] += n2_k
            rec_k["bce"].append(bce_k)
            rec_k["deltas"].append(deltas_np[row_np, idx_k_np])
            rec_k["h_norms"].append(h_norms_np[row_np, idx_k_np])
            rec_k["selected_steps"].append((idx_k_np + 1).astype(np.float64))
            if r_eff >= 2:
                rec_k["kls"].append(kls_np[row_np, idx_k_np])
                rec_k["prefix_deltas_2d"].append(deltas_np[:, :r_eff])
                rec_k["prefix_bce_2d"].append(step_bce_np[:, :r_eff])
            if r_eff >= 3:
                rec_k["prefix_kls_2d"].append(kls_np[:, 1:r_eff])

    out_modes: dict[str, dict[str, dict[str, float]]] = {}
    for mode in modes:
        out_modes[mode] = {}
        for r in sorted_depths:
            rec = accum[mode][r]
            entry: dict[str, float] = {
                "exact_match": rec["exact"] / float(max(1, n_total)),
                "exact_match_type1": rec["ex_t1"] / float(max(1, rec["n_t1"])),
                "exact_match_type2": rec["ex_t2"] / float(max(1, rec["n_t2"])),
                "valid_path": rec["valid"] / float(max(1, n_total)),
                "optimal_length_match": rec["opt"] / float(max(1, n_total)),
                "cell_bce": float(np.concatenate(rec["bce"]).mean()) if rec["bce"] else 0.0,
                "mean_delta_norm": float(np.concatenate(rec["deltas"]).mean()) if rec["deltas"] else 0.0,
                "mean_h_norm": float(np.concatenate(rec["h_norms"]).mean()) if rec["h_norms"] else 0.0,
            }
            if rec["kls"]:
                entry["mean_draft_kl"] = float(np.concatenate(rec["kls"]).mean())
            if rec["selected_steps"]:
                entry["mean_selected_step"] = float(np.concatenate(rec["selected_steps"]).mean())
            if r >= 2 and rec["prefix_deltas_2d"]:
                d_2d = np.concatenate(rec["prefix_deltas_2d"], axis=0)
                bce_2d = np.concatenate(rec["prefix_bce_2d"], axis=0)
                d_rho, d_frac = _within_maze_step_spearman(d_2d, bce_2d)
                entry["within_maze_delta_spearman_rho"] = d_rho
                entry["within_maze_delta_nonconst_frac"] = d_frac
            if r >= 3 and rec["prefix_kls_2d"]:
                kl_2d = np.concatenate(rec["prefix_kls_2d"], axis=0)
                bce_2d_kl = np.concatenate(rec["prefix_bce_2d"], axis=0)[:, 1:]
                k_rho, k_frac = _within_maze_step_spearman(kl_2d, bce_2d_kl)
                entry["within_maze_kl_spearman_rho"] = k_rho
                entry["within_maze_kl_nonconst_frac"] = k_frac
            out_modes[mode][str(r)] = entry
    return {"grid_size": int(split.grid_size), "evaluated_mazes": int(n_total), "modes": out_modes}


@torch.no_grad()
def _quick_eval_final_exact_match(
    model: BaseV4MazeSolver,
    split: TwinGateSplit,
    *,
    num_steps: int,
    max_samples: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    n_tot = min(len(split), int(max_samples))
    ex = vp = ol = ex1 = n1 = ex2 = n2 = 0
    for start in range(0, n_tot, batch_size):
        end = min(n_tot, start + batch_size)
        grids_np = split.grids[start:end]
        masks_np = split.masks[start:end]
        ttypes_np = split.twin_types[start:end]
        grid_t = torch.from_numpy(grids_np).to(device=device, dtype=torch.long)
        with _autocast_ctx(device, use_bf16):
            logits = model(grid_t, num_steps=num_steps, selection_mode="final", return_trace=False)
        assert isinstance(logits, torch.Tensor)
        e, v, o, e1, c1, e2, c2, _ = _evaluate_predictions_batch(grids_np, logits.float(), masks_np, ttypes_np)
        ex += e
        vp += v
        ol += o
        ex1 += e1
        n1 += c1
        ex2 += e2
        n2 += c2
    return {
        "evaluated_mazes": float(n_tot),
        "num_steps": float(num_steps),
        "exact_match": ex / float(max(1, n_tot)),
        "exact_match_type1": ex1 / float(max(1, n1)),
        "exact_match_type2": ex2 / float(max(1, n2)),
        "valid_path": vp / float(max(1, n_tot)),
        "optimal_length_match": ol / float(max(1, n_tot)),
    }


def _compute_v4_scaling_summary(
    mode_map: dict[str, dict[str, float]],
    sorted_depths: tuple[int, ...],
) -> dict[str, float | None]:
    min_r = sorted_depths[0]
    max_r = sorted_depths[-1]
    em_seq = [float(mode_map[str(r)]["exact_match"]) for r in sorted_depths]
    max_drop = 0.0
    for i in range(len(em_seq)):
        for j in range(i + 1, len(em_seq)):
            max_drop = max(max_drop, em_seq[i] - em_seq[j])
    summary: dict[str, float | None] = {
        f"exact_match_R{min_r}": em_seq[0],
        f"exact_match_R{max_r}": em_seq[-1],
        f"scaling_gain_R{min_r}_to_R{max_r}": em_seq[-1] - em_seq[0],
        "monotonicity_max_drop": max_drop,
    }
    for landmark in (16, 32, 48, 64, 96, 128):
        if landmark in sorted_depths:
            summary[f"exact_match_R{landmark}"] = float(mode_map[str(landmark)]["exact_match"])
    if 16 in sorted_depths:
        summary[f"extrapolation_delta_R16_to_R{max_r}"] = em_seq[-1] - float(mode_map["16"]["exact_match"])
    return summary


# ---------------------------------------------------------------------------
# Solver Training with Segmented Bit-Exact Resume Support
# ---------------------------------------------------------------------------


def train_single_v4_solver(
    arm_name: str,
    dataset: TwinGateDetourMaze,
    *,
    cfg: TrackBV4Config,
    seed: int,
    steps: int,
    total_steps: int | None = None,
    stop_at_step: int | None = None,
    resume_ckpt: str | Path | None = None,
    save_resume_ckpt: str | Path | None = None,
    skip_eval: bool = False,
    batch_size: int = 64,
    eval_batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    eval_depths: tuple[int, ...] = DEFAULT_EVAL_DEPTHS,
    eval_train_max: int = 200,
    save_ckpt_dir: str | Path | None = None,
    use_bf16: bool = False,
    device: torch.device = torch.device("cpu"),
    quiet: bool = False,
    return_model: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], BaseV4MazeSolver]:
    """Train one grid-size-agnostic Track B v4 solver on `TwinGateDetourMaze` `train` (`15×15`)."""
    t_max = int(steps) if total_steps is None else int(total_steps)
    target_step = t_max if stop_at_step is None else int(stop_at_step)
    if t_max < 1:
        raise ValueError(f"total_steps must be >= 1, got {t_max}")
    if target_step < 0 or target_step > t_max:
        raise ValueError(f"stop_at_step={target_step} must lie in [0, total_steps={t_max}]")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = build_v4_solver(arm_name, cfg).to(device)
    param_groups = split_v4_weight_decay_params(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))

    train_split = dataset.splits["train"]
    n_train = len(train_split)
    batch_rng = np.random.default_rng(seed * 10007 + 13)
    depth_rng = torch.Generator(device="cpu").manual_seed(seed * 31337 + 7)
    model_cfg_dict = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}

    start_step = 0
    prev_train_sec = 0.0
    last_stats: dict[str, float] = {}
    loss_history: list[float] = []

    if resume_ckpt is not None:
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        if str(ckpt["arm"]) != arm_name:
            raise ValueError(f"Resume arm mismatch: ckpt={ckpt['arm']!r} != requested={arm_name!r}")
        if int(ckpt["seed"]) != int(seed):
            raise ValueError(f"Resume seed mismatch: ckpt={ckpt['seed']} != requested={seed}")
        if int(ckpt["total_steps"]) != t_max:
            raise ValueError(f"Resume total_steps mismatch: ckpt={ckpt['total_steps']} != requested={t_max}")
        ck_cfg = ckpt["config"]
        for key, expected in (
            ("batch_size", int(batch_size)),
            ("lr", float(lr)),
            ("weight_decay", float(weight_decay)),
            ("grad_clip", float(grad_clip)),
            ("model_config", model_cfg_dict),
        ):
            if ck_cfg.get(key) != expected:
                raise ValueError(f"Resume config mismatch on {key!r}: ckpt={ck_cfg.get(key)!r} != requested={expected!r}")

        start_step = int(ckpt["step"])
        if target_step < start_step:
            raise ValueError(f"stop_at_step={target_step} < resumed step={start_step}")

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"], device=device)
        np.random.set_state(ckpt["np_rng_state"])
        batch_rng.bit_generator.state = ckpt["batch_rng_state"]
        depth_rng.set_state(ckpt["depth_rng_state"])
        loss_history = [float(x) for x in ckpt["train_losses"]]
        prev_train_sec = float(ckpt["elapsed_train_sec"])
        last_stats = dict(ckpt.get("last_stats", {}))

    model.train()
    t0 = time.perf_counter()

    for step in range(start_step, target_step):
        cur_lr = _cosine_lr(step, t_max, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = batch_rng.integers(0, n_train, size=batch_size)
        grid_t = torch.from_numpy(train_split.grids[idx]).to(device=device, dtype=torch.long)
        mask_t = torch.from_numpy(train_split.masks[idx]).to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_bf16):
            loss, stats = model.compute_loss(grid_t, mask_t, rng=depth_rng)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        last_stats = stats
        loss_history.append(float(loss.detach().item()))

    seg_train_sec = time.perf_counter() - t0
    train_sec = prev_train_sec + seg_train_sec
    completed_step = target_step

    if save_resume_ckpt is not None:
        rpath = Path(save_resume_ckpt)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        resume_payload = {
            "arm": arm_name,
            "seed": int(seed),
            "step": int(completed_step),
            "total_steps": int(t_max),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
            "np_rng_state": np.random.get_state(),
            "batch_rng_state": batch_rng.bit_generator.state,
            "depth_rng_state": depth_rng.get_state(),
            "train_losses": list(loss_history),
            "last_stats": dict(last_stats),
            "elapsed_train_sec": float(train_sec),
            "config": {
                "batch_size": int(batch_size),
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "grad_clip": float(grad_clip),
                "model_config": model_cfg_dict,
            },
        }
        torch.save(resume_payload, rpath)

    ckpt_path: str | None = None
    if save_ckpt_dir is not None and completed_step == t_max:
        cdir = Path(save_ckpt_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{cfg.mspd_backward_mode}" if (arm_name == "ms_pdhg_v2" and cfg.mspd_backward_mode != "tgmres") else ""
        cfile = cdir / f"{arm_name}{suffix}_s{seed}.pt"
        torch.save(
            {
                "arm": arm_name,
                "seed": int(seed),
                "step": int(completed_step),
                "model_config": model_cfg_dict,
                "state_dict": model.state_dict(),
            },
            cfile,
        )
        ckpt_path = str(cfile)

    eval_results: dict[str, Any] = {}
    scaling_summary: dict[str, Any] = {}
    train_gate_g0: dict[str, float] | None = None
    eval_sec = 0.0
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))

    if not skip_eval:
        eval_t0 = time.perf_counter()
        for split_name in EVAL_SPLIT_ORDER:
            if split_name in dataset.splits:
                eval_results[split_name] = evaluate_v4_solver_on_split(
                    model,
                    dataset.splits[split_name],
                    eval_depths=sorted_depths,
                    batch_size=eval_batch_size,
                    device=device,
                    use_bf16=use_bf16,
                )
        if eval_train_max > 0 and "train" in dataset.splits:
            train_gate_g0 = _quick_eval_final_exact_match(
                model,
                dataset.splits["train"],
                num_steps=sorted_depths[-1],
                max_samples=eval_train_max,
                batch_size=eval_batch_size,
                device=device,
                use_bf16=use_bf16,
            )
        eval_sec = time.perf_counter() - eval_t0

        for split_name, res in eval_results.items():
            by_mode = {
                mode: _compute_v4_scaling_summary(mode_map, sorted_depths)
                for mode, mode_map in res["modes"].items()
            }
            scaling_summary[split_name] = {
                "primary_mode": "final",
                **by_mode["final"],
                "by_mode": by_mode,
            }

    if not quiet:
        if eval_results:
            r_hi = sorted_depths[-1]
            vi = eval_results.get("val_id", {}).get("modes", {}).get("final", {}).get(str(r_hi), {}).get("exact_match", 0.0)
            om = eval_results.get("ood_med", {}).get("modes", {}).get("final", {}).get(str(r_hi), {}).get("exact_match", 0.0)
            d15 = eval_results.get("ood_deep_15", {}).get("modes", {}).get("final", {}).get(str(r_hi), {}).get("exact_match", 0.0)
            d21 = eval_results.get("ood_deep_21", {}).get("modes", {}).get("final", {}).get(str(r_hi), {}).get("exact_match", 0.0)
            tr_str = f" tr15={train_gate_g0['exact_match']:.3f}" if train_gate_g0 is not None else ""
            print(
                f"[seed={seed}] {arm_name:26s} | step={completed_step}/{t_max} | "
                f"train={train_sec:.1f}s eval={eval_sec:.1f}s | loss={loss_history[-1] if loss_history else 0.0:.4f} |"
                f"{tr_str} val={vi:.3f} med={om:.3f} d15={d15:.3f} d21@R{r_hi}={d21:.3f}",
                flush=True,
            )
        else:
            print(
                f"[seed={seed}] {arm_name:26s} | step={completed_step}/{t_max} | "
                f"train={train_sec:.1f}s [skip_eval] | loss={loss_history[-1] if loss_history else 0.0:.4f}",
                flush=True,
            )

    rec: dict[str, Any] = {
        "arm": arm_name,
        "seed": int(seed),
        "step": int(completed_step),
        "total_steps": int(t_max),
        "mspd_backward_mode": cfg.mspd_backward_mode if arm_name == "ms_pdhg_v2" else None,
        "params": model.param_summary(),
        "state_floats_15x15": model.state_floats(15, 15, batch_size=1),
        "state_floats_21x21": model.state_floats(21, 21, batch_size=1),
        "train_seconds": round(train_sec, 3),
        "eval_seconds": round(eval_sec, 3),
        "final_train_loss": loss_history[-1] if loss_history else None,
        "final_train_stats": last_stats,
        "train_gate_g0": train_gate_g0,
        "checkpoint_path": ckpt_path,
        "eval": eval_results,
        "scaling_summary": scaling_summary,
    }
    if return_model:
        return rec, model
    return rec


def aggregate_v4_results(
    per_arm_runs: dict[str, list[dict[str, Any]]],
    *,
    eval_depths: tuple[int, ...],
) -> dict[str, Any]:
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    agg: dict[str, Any] = {}

    for arm_name, runs in per_arm_runs.items():
        if not runs:
            continue
        first_eval = runs[0].get("eval", {})
        present_splits = [sp for sp in EVAL_SPLIT_ORDER if sp in first_eval]
        modes = (
            tuple(first_eval[present_splits[0]]["modes"].keys())
            if present_splits
            else SELECTION_MODES
        )
        arm_agg: dict[str, Any] = {
            "num_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
            "params": runs[0]["params"],
            "state_floats_15x15": runs[0]["state_floats_15x15"],
            "state_floats_21x21": runs[0]["state_floats_21x21"],
            "train_seconds": _agg_mean_std([float(r["train_seconds"]) for r in runs]),
            "eval_seconds": _agg_mean_std([float(r["eval_seconds"]) for r in runs]),
            "splits": {},
        }
        g0_vals = [float(r["train_gate_g0"]["exact_match"]) for r in runs if r.get("train_gate_g0") is not None]
        if g0_vals:
            arm_agg["train_gate_g0_exact_match"] = _agg_mean_std(g0_vals)

        for sp in present_splits:
            sp_agg: dict[str, Any] = {"modes": {}, "scaling_summary_by_mode": {}}
            for mode in modes:
                sp_agg["modes"][mode] = {}
                for r in sorted_depths:
                    rk = str(r)
                    mkeys = list(runs[0]["eval"][sp]["modes"][mode][rk].keys())
                    sp_agg["modes"][mode][rk] = {
                        mk: _agg_mean_std([float(run["eval"][sp]["modes"][mode][rk][mk]) for run in runs])
                        for mk in mkeys
                    }
                skeys = [
                    k for k, v in runs[0]["scaling_summary"][sp]["by_mode"][mode].items() if v is not None
                ]
                sp_agg["scaling_summary_by_mode"][mode] = {
                    sk: _agg_mean_std([float(run["scaling_summary"][sp]["by_mode"][mode][sk]) for run in runs])
                    for sk in skeys
                }
            arm_agg["splits"][sp] = sp_agg
        agg[arm_name] = arm_agg
    return agg


# ---------------------------------------------------------------------------
# Stage `verifier_cal`: Strictly Open-Loop `PD-ALCE v2`, `SC-BPC v2`, & `LocalRelE`
# ---------------------------------------------------------------------------


def _has_filled_2x2(mask: np.ndarray) -> bool:
    h, w = mask.shape
    if h < 2 or w < 2:
        return False
    sub = mask[:-1, :-1] + mask[:-1, 1:] + mask[1:, :-1] + mask[1:, 1:]
    return bool(np.any(sub == 4))


def _find_disjoint_open_cycle(grid: np.ndarray, true_mask: np.ndarray) -> np.ndarray | None:
    """Find a locally valid chordless 4-neighbor cycle in `open_cells \\ dilate_3x3(true_mask)`."""
    h, w = grid.shape
    dilated = np.zeros((h, w), dtype=bool)
    tm_bool = true_mask > 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            src_r = slice(max(0, -dr), h - max(0, dr))
            dst_r = slice(max(0, dr), h - max(0, -dr))
            src_c = slice(max(0, -dc), w - max(0, dc))
            dst_c = slice(max(0, dc), w - max(0, -dc))
            dilated[dst_r, dst_c] |= tm_bool[src_r, src_c]

    avail = (grid == CELL_OPEN) & (~dilated)
    coords = np.argwhere(avail)
    if len(coords) < 4:
        return None
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in coords:
        ri, ci = int(r), int(c)
        adj[(ri, ci)] = [
            (ri + dr, ci + dc)
            for dr, dc in dirs
            if 0 <= ri + dr < h and 0 <= ci + dc < w and avail[ri + dr, ci + dc]
        ]

    best_cycle: list[tuple[int, int]] | None = None
    for src in adj:
        dist: dict[tuple[int, int], int] = {src: 0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {src: None}
        q: deque[tuple[int, int]] = deque([src])
        while q:
            u = q.popleft()
            du = dist[u]
            if best_cycle is not None and 2 * du + 1 >= len(best_cycle):
                break
            for v in adj[u]:
                if v not in dist:
                    dist[v] = du + 1
                    parent[v] = u
                    q.append(v)
                elif parent[u] != v:
                    path_u: list[tuple[int, int]] = []
                    cur: tuple[int, int] | None = u
                    while cur is not None:
                        path_u.append(cur)
                        cur = parent[cur]
                    path_v: list[tuple[int, int]] = []
                    cur = v
                    while cur is not None:
                        path_v.append(cur)
                        cur = parent[cur]
                    set_u = {node: idx for idx, node in enumerate(path_u)}
                    lca_idx_v = next(i for i, node in enumerate(path_v) if node in set_u)
                    lca = path_v[lca_idx_v]
                    lca_idx_u = set_u[lca]
                    cyc = path_u[: lca_idx_u + 1] + list(reversed(path_v[:lca_idx_v]))
                    if len(cyc) >= 4 and (best_cycle is None or len(cyc) < len(best_cycle)):
                        cand_mask = np.zeros((h, w), dtype=np.uint8)
                        for cr, cc in cyc:
                            cand_mask[cr, cc] = 1
                        if not _has_filled_2x2(cand_mask):
                            best_cycle = cyc
    if best_cycle is None:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    for r, c in best_cycle:
        mask[r, c] = 1
    return mask


def _synthetic_disjoint_cycle_probe(grid_size: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a clean `grid_size x grid_size` maze with a shortest path AND a disjoint 8-cell hollow cycle."""
    g = np.full((grid_size, grid_size), CELL_WALL, dtype=np.uint8)
    end_c = min(grid_size - 2, 7)
    g[1, 1 : end_c + 1] = CELL_OPEN
    g[1, 1] = CELL_START
    g[1, end_c] = CELL_GOAL
    y_star = np.zeros((grid_size, grid_size), dtype=np.uint8)
    y_star[1, 1 : end_c + 1] = 1

    cyc = np.zeros((grid_size, grid_size), dtype=np.uint8)
    r0 = min(grid_size - 4, 5)
    c0 = min(grid_size - 4, 3)
    for r in range(r0, r0 + 3):
        for c in range(c0, c0 + 3):
            if not (r == r0 + 1 and c == c0 + 1):
                g[r, c] = CELL_OPEN
                cyc[r, c] = 1
    return g, y_star, cyc


def _score_verifier(
    verifier: nn.Module,
    grid_t: torch.Tensor,
    draft_t: torch.Tensor,
    *,
    from_logits: bool,
) -> torch.Tensor:
    """Unified energy scoring across `PDALCEv2Verifier`, `SCBPCv2Verifier`, and `LocalRelationalEnergyVerifier`."""
    if isinstance(verifier, (PDALCEv2Verifier, SCBPCv2Verifier)):
        return verifier(grid_t, draft_t, from_logits=from_logits).energy
    if isinstance(verifier, LocalRelationalEnergyVerifier):
        draft_in = (draft_t > 0.0).to(dtype=torch.float32) if from_logits else draft_t.to(dtype=torch.float32)
        return verifier(draft_in, grid_t).energy
    raise TypeError(f"Unsupported verifier type {type(verifier)!r}")


@torch.no_grad()
def evaluate_v4_verifier_calibration(
    verifier: nn.Module,
    split: TwinGateSplit,
    *,
    seed: int,
    batch_size: int = 64,
    rollout_models: list[tuple[str, BaseV4MazeSolver]] | None = None,
    rollout_steps: int = 32,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Evaluate strictly open-loop verifier on `split` across synthetic defects, disjoint cycles, & solver rollouts."""
    verifier.eval()
    n_total = len(split)
    eval_rng = torch.Generator(device="cpu").manual_seed(seed * 997 + 19)

    pos_energies_all: list[np.ndarray] = []
    syn_neg_energies_all: list[np.ndarray] = []
    traj_energies_all: list[np.ndarray] = []
    traj_hammings_all: list[np.ndarray] = []
    cycle_deltas: list[float] = []

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        grids_np = split.grids[start:end]
        masks_np = split.masks[start:end]
        grid_t = torch.from_numpy(grids_np).to(device=device, dtype=torch.long)
        y_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.float32)

        e_pos = _score_verifier(verifier, grid_t, y_t, from_logits=False).cpu().numpy()
        pos_energies_all.append(e_pos)

        # Evaluate across both Lock L6 4-type negatives and crisp multi-k Hamming flips
        gen_l6 = generate_pdalce_negatives(grid_t, y_t, rng=eval_rng)
        gen_crisp = generate_crisp_negatives(y_t, rng=eval_rng, flip_ks=(1, 2, 4, 8), use_crisp_flips=True)
        step_e: list[np.ndarray] = [e_pos]
        step_h: list[np.ndarray] = [np.zeros_like(e_pos)]
        for y_neg in gen_crisp["negatives"]:
            e_neg = _score_verifier(verifier, grid_t, y_neg, from_logits=False).cpu().numpy()
            ham = torch.abs(y_neg - y_t).sum(dim=(1, 2)).cpu().numpy()
            step_e.append(e_neg)
            step_h.append(ham)
            valid_mask = ham > 0.5
            if np.any(valid_mask):
                syn_neg_energies_all.append(e_neg[valid_mask])
        for y_neg in gen_l6["negatives"]:
            e_neg = _score_verifier(verifier, grid_t, y_neg, from_logits=False).cpu().numpy()
            ham = torch.abs(y_neg - y_t).sum(dim=(1, 2)).cpu().numpy()
            valid_mask = ham > 0.5
            if np.any(valid_mask):
                syn_neg_energies_all.append(e_neg[valid_mask])
        traj_energies_all.append(np.stack(step_e, axis=1))
        traj_hammings_all.append(np.stack(step_h, axis=1))

        # Natural disjoint-cycle search (cap at first 64 mazes for speed on large 21×21 splits)
        if start < 64:
            for i in range(min(len(grids_np), 64 - start)):
                cyc = _find_disjoint_open_cycle(grids_np[i], masks_np[i])
                if cyc is not None:
                    y_union = np.clip(masks_np[i] + cyc, 0, 1).astype(np.float32)
                    g_one = torch.from_numpy(grids_np[i : i + 1]).to(device=device, dtype=torch.long)
                    e_u = float(
                        _score_verifier(
                            verifier,
                            g_one,
                            torch.from_numpy(y_union[None]).to(device=device),
                            from_logits=False,
                        ).item()
                    )
                    cycle_deltas.append(float(e_u - e_pos[i]))

    pos_arr = np.concatenate(pos_energies_all)
    syn_neg_arr = np.concatenate(syn_neg_energies_all) if syn_neg_energies_all else np.empty(0, dtype=np.float64)
    syn_auroc = compute_energy_auroc(pos_arr, syn_neg_arr) if syn_neg_arr.size > 0 else None

    traj_e = np.concatenate(traj_energies_all, axis=0)
    traj_h = np.concatenate(traj_hammings_all, axis=0)
    syn_ham_rho, syn_ham_frac = _within_maze_step_spearman(traj_e, traj_h)

    g_syn, y_syn, cyc_syn = _synthetic_disjoint_cycle_probe(int(split.grid_size))
    g_syn_t = torch.from_numpy(g_syn[None]).to(device=device, dtype=torch.long)
    e_syn_pos = float(
        _score_verifier(
            verifier,
            g_syn_t,
            torch.from_numpy(y_syn[None].astype(np.float32)).to(device=device),
            from_logits=False,
        ).item()
    )
    e_syn_cyc = float(
        _score_verifier(
            verifier,
            g_syn_t,
            torch.from_numpy((y_syn + cyc_syn)[None].astype(np.float32)).to(device=device),
            from_logits=False,
        ).item()
    )
    syn_cyc_sep = float(e_syn_cyc - e_syn_pos)

    result: dict[str, Any] = {
        "grid_size": int(split.grid_size),
        "evaluated_mazes": int(n_total),
        "pos_energy_mean": float(pos_arr.mean()),
        "synthetic_crisp_auroc": syn_auroc,
        "synthetic_within_maze_hamming_spearman_rho": syn_ham_rho,
        "synthetic_within_maze_hamming_nonconst_frac": syn_ham_frac,
        "synthetic_neg_energy_mean": float(syn_neg_arr.mean()) if syn_neg_arr.size > 0 else None,
        "disjoint_cycle_sep": syn_cyc_sep,
        "synthetic_disjoint_cycle_delta": syn_cyc_sep,
        "natural_disjoint_cycle_count": len(cycle_deltas),
        "natural_disjoint_cycle_delta_mean": float(np.mean(cycle_deltas)) if cycle_deltas else None,
        "rollout_binary_auroc": None,
        "within_maze_hamming_spearman_rho": syn_ham_rho,
    }

    if rollout_models:
        r_steps = max(2, int(rollout_steps))
        all_bin_neg_e: list[np.ndarray] = []
        all_t1_pos_e: list[np.ndarray] = []
        all_t1_neg_e: list[np.ndarray] = []
        all_t2_pos_e: list[np.ndarray] = []
        all_t2_neg_e: list[np.ndarray] = []
        all_bin_e_trajs: list[np.ndarray] = []
        all_ham_trajs: list[np.ndarray] = []
        per_solver_metrics: dict[str, Any] = {}

        t1_mask_split = split.twin_types[:n_total] == TWIN_TYPE_DEADEND
        t2_mask_split = split.twin_types[:n_total] == TWIN_TYPE_CYCLE
        pos_t1 = pos_arr[t1_mask_split]
        pos_t2 = pos_arr[t2_mask_split]

        for solver_key, sm in rollout_models:
            sm.eval()
            s_bin_neg: list[np.ndarray] = []
            s_t1_neg: list[np.ndarray] = []
            s_t2_neg: list[np.ndarray] = []
            s_bin_trajs: list[np.ndarray] = []
            s_ham_trajs: list[np.ndarray] = []

            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                grid_t = torch.from_numpy(split.grids[start:end]).to(device=device, dtype=torch.long)
                y_t = torch.from_numpy(split.masks[start:end]).to(device=device, dtype=torch.float32)
                tt_batch = split.twin_types[start:end]
                out = sm(grid_t, num_steps=r_steps, selection_mode="final", return_trace=True)
                assert isinstance(out, V4ForwardOutput)
                bsz = end - start
                n_r = int(out.all_logits.shape[1])
                eb_seq = np.empty((bsz, n_r), dtype=np.float64)
                h_seq = np.empty((bsz, n_r), dtype=np.float64)

                for step_i in range(n_r):
                    logits_i = out.all_logits[:, step_i]
                    bin_i = (logits_i > 0.0).to(dtype=torch.float32)
                    e_bin = _score_verifier(verifier, grid_t, logits_i, from_logits=True).cpu().numpy()
                    ham_i = torch.abs(bin_i - y_t).sum(dim=(1, 2)).cpu().numpy()
                    eb_seq[:, step_i] = e_bin
                    h_seq[:, step_i] = ham_i
                    wrong = ham_i > 0.5
                    if np.any(wrong):
                        s_bin_neg.append(e_bin[wrong])
                        w_t1 = wrong & (tt_batch == TWIN_TYPE_DEADEND)
                        w_t2 = wrong & (tt_batch == TWIN_TYPE_CYCLE)
                        if np.any(w_t1):
                            s_t1_neg.append(e_bin[w_t1])
                        if np.any(w_t2):
                            s_t2_neg.append(e_bin[w_t2])

                s_bin_trajs.append(eb_seq)
                s_ham_trajs.append(h_seq)

            sb_arr = np.concatenate(s_bin_trajs, axis=0)
            sh_arr = np.concatenate(s_ham_trajs, axis=0)
            sb_neg = np.concatenate(s_bin_neg) if s_bin_neg else np.empty(0, dtype=np.float64)
            st1_neg = np.concatenate(s_t1_neg) if s_t1_neg else np.empty(0, dtype=np.float64)
            st2_neg = np.concatenate(s_t2_neg) if s_t2_neg else np.empty(0, dtype=np.float64)

            s_ham_rho, s_ham_frac = _within_maze_step_spearman(sb_arr, sh_arr)
            per_solver_metrics[solver_key] = {
                "evaluated_mazes": int(n_total),
                "wrong_draft_count": int(sb_neg.size),
                "rollout_binary_auroc": compute_energy_auroc(pos_arr, sb_neg) if sb_neg.size > 0 else None,
                "rollout_binary_auroc_type1": compute_energy_auroc(pos_t1, st1_neg) if (pos_t1.size > 0 and st1_neg.size > 0) else None,
                "rollout_binary_auroc_type2": compute_energy_auroc(pos_t2, st2_neg) if (pos_t2.size > 0 and st2_neg.size > 0) else None,
                "within_maze_hamming_spearman_rho": s_ham_rho,
                "rollout_within_maze_hamming_nonconst_frac": s_ham_frac,
            }

            if sb_neg.size > 0:
                all_bin_neg_e.append(sb_neg)
            if st1_neg.size > 0:
                all_t1_neg_e.append(st1_neg)
                all_t1_pos_e.append(pos_t1)
            if st2_neg.size > 0:
                all_t2_neg_e.append(st2_neg)
                all_t2_pos_e.append(pos_t2)
            if sb_arr.shape[1] >= 2:
                all_bin_e_trajs.append(sb_arr)
                all_ham_trajs.append(sh_arr)

        pooled_bin_neg = np.concatenate(all_bin_neg_e) if all_bin_neg_e else np.empty(0, dtype=np.float64)
        pooled_t1_neg = np.concatenate(all_t1_neg_e) if all_t1_neg_e else np.empty(0, dtype=np.float64)
        pooled_t2_neg = np.concatenate(all_t2_neg_e) if all_t2_neg_e else np.empty(0, dtype=np.float64)

        if all_bin_e_trajs:
            re_bin = np.concatenate(all_bin_e_trajs, axis=0)
            rh_arr = np.concatenate(all_ham_trajs, axis=0)
            r_ham_rho, r_ham_frac = _within_maze_step_spearman(re_bin, rh_arr)
        else:
            r_ham_rho, r_ham_frac = 0.0, 0.0

        result["rollout_evaluated_mazes_per_solver"] = int(n_total)
        result["rollout_binary_auroc"] = (
            compute_energy_auroc(pos_arr, pooled_bin_neg) if pooled_bin_neg.size > 0 else None
        )
        result["rollout_binary_auroc_type1"] = (
            compute_energy_auroc(pos_t1, pooled_t1_neg) if (pos_t1.size > 0 and pooled_t1_neg.size > 0) else None
        )
        result["rollout_binary_auroc_type2"] = (
            compute_energy_auroc(pos_t2, pooled_t2_neg) if (pos_t2.size > 0 and pooled_t2_neg.size > 0) else None
        )
        result["within_maze_hamming_spearman_rho"] = r_ham_rho
        result["rollout_within_maze_hamming_spearman_rho"] = r_ham_rho
        result["rollout_within_maze_hamming_nonconst_frac"] = r_ham_frac
        result["rollout_by_solver"] = per_solver_metrics

    return result


def _load_rollout_models(
    rollout_ckpts: list[str] | None,
    cfg: TrackBV4Config,
    device: torch.device,
) -> list[tuple[str, BaseV4MazeSolver]]:
    models: list[tuple[str, BaseV4MazeSolver]] = []
    if not rollout_ckpts:
        return models
    resolved: list[Path] = []
    for spec in rollout_ckpts:
        expanded = sorted(glob.glob(spec))
        if expanded:
            resolved.extend(Path(p) for p in expanded)
        else:
            resolved.append(Path(spec))
    for p in resolved:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        arm = str(ckpt["arm"])
        s_id = int(ckpt.get("seed", 0))
        m_cfg_dict = ckpt.get("model_config")
        m_cfg = TrackBV4Config(**m_cfg_dict) if isinstance(m_cfg_dict, dict) else cfg
        sm = build_v4_solver(arm, m_cfg).to(device)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model_state_dict"]
        sm.load_state_dict(sd)
        sm.eval()
        models.append((f"{arm}_s{s_id}", sm))
    return models


def train_and_eval_v4_verifiers(
    dataset: TwinGateDetourMaze,
    *,
    cfg: TrackBV4Config,
    verifiers: tuple[str, ...] = TRACK_B_V4_VERIFIERS,
    seeds: tuple[int, ...] = (42,),
    steps: int = 1500,
    batch_size: int = 64,
    eval_batch_size: int = 64,
    lr: float = 2.0e-3,
    weight_decay: float = 0.01,
    rollout_ckpts: list[str] | None = None,
    in_memory_rollout_models: list[tuple[str, BaseV4MazeSolver]] | None = None,
    rollout_steps: int = 32,
    use_bf16: bool = False,
    device: torch.device = torch.device("cpu"),
    quiet: bool = False,
) -> dict[str, Any]:
    """Train & calibrate strictly Open-Loop verifiers (`pd_alce_v2`, `sc_bpc_v2`, optional `local_rel_e_v3`)."""
    rollout_models: list[tuple[str, BaseV4MazeSolver]] = []
    if in_memory_rollout_models:
        rollout_models.extend(in_memory_rollout_models)
    rollout_models.extend(_load_rollout_models(rollout_ckpts, cfg, device))

    train_split = dataset.splits["train"]
    n_train = len(train_split)
    train_grid_size = int(train_split.grid_size)
    per_verifier: dict[str, list[dict[str, Any]]] = {v: [] for v in verifiers}

    for seed in seeds:
        for v_name in verifiers:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            if v_name in TRACK_B_V4_VERIFIERS:
                verifier: nn.Module = build_v4_verifier(v_name, cfg).to(device)
                is_grid_agnostic = True
            elif v_name == "local_rel_e_v3":
                v3_cfg = TrackBV3Config(grid_size=train_grid_size)
                verifier = LocalRelationalEnergyVerifier(v3_cfg, mu=v3_cfg.verifier_mu).to(device)
                is_grid_agnostic = False
            else:
                raise ValueError(f"Unknown verifier {v_name!r}; choose from {ALL_VERIFIER_CHOICES}")

            opt = torch.optim.AdamW(
                split_v4_weight_decay_params(verifier, weight_decay=weight_decay),
                lr=lr,
                betas=(0.9, 0.95),
            )
            batch_rng = np.random.default_rng(seed * 10007 + 17)
            neg_rng = torch.Generator(device="cpu").manual_seed(seed * 41117 + 3)

            t0 = time.perf_counter()
            verifier.train()
            last_stats: dict[str, float] = {}
            for step in range(steps):
                cur_lr = _cosine_lr(step, steps, lr)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                idx = batch_rng.integers(0, n_train, size=batch_size)
                grid_t = torch.from_numpy(train_split.grids[idx]).to(device=device, dtype=torch.long)
                mask_t = torch.from_numpy(train_split.masks[idx]).to(device=device, dtype=torch.float32)

                # Strictly open-loop detached on-policy draft (optional, zero solver grad!)
                online_drafts: torch.Tensor | None = None
                if isinstance(verifier, PDALCEv2Verifier) and rollout_models:
                    _, sm_ref = rollout_models[step % len(rollout_models)]
                    with torch.no_grad():
                        online_drafts = sm_ref(
                            grid_t, num_steps=min(16, rollout_steps), selection_mode="final", return_trace=False
                        )
                        assert isinstance(online_drafts, torch.Tensor)

                opt.zero_grad(set_to_none=True)
                with _autocast_ctx(device, use_bf16):
                    if isinstance(verifier, PDALCEv2Verifier):
                        loss, stats = verifier.compute_verifier_loss(
                            grid_t, mask_t, online_drafts=online_drafts, rng=neg_rng
                        )
                    elif isinstance(verifier, SCBPCv2Verifier):
                        loss, stats = verifier.compute_verifier_loss(grid_t, mask_t, rng=neg_rng)
                    else:
                        assert isinstance(verifier, LocalRelationalEnergyVerifier)
                        loss, stats = verifier.compute_verifier_loss(mask_t, grid_t, rng=neg_rng, use_crisp_flips=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                opt.step()
                last_stats = stats
            train_sec = time.perf_counter() - t0

            eval_splits: dict[str, Any] = {}
            for sp_name in EVAL_SPLIT_ORDER:
                if sp_name not in dataset.splits:
                    continue
                sp = dataset.splits[sp_name]
                if not is_grid_agnostic and int(sp.grid_size) != train_grid_size:
                    continue
                eval_splits[sp_name] = evaluate_v4_verifier_calibration(
                    verifier,
                    sp,
                    seed=seed,
                    batch_size=eval_batch_size,
                    rollout_models=rollout_models if rollout_models else None,
                    rollout_steps=rollout_steps,
                    device=device,
                )

            # Length-blowup immunity ratios (`pos_E(ood_deep_21) / pos_E(val_id)`)
            val_pos = eval_splits.get("val_id", {}).get("pos_energy_mean")
            d15_pos = eval_splits.get("ood_deep_15", {}).get("pos_energy_mean")
            d21_pos = eval_splits.get("ood_deep_21", {}).get("pos_energy_mean")
            pos_ratio_15 = (float(d15_pos) / max(1e-8, float(val_pos))) if (val_pos is not None and d15_pos is not None) else None
            pos_ratio_21 = (float(d21_pos) / max(1e-8, float(val_pos))) if (val_pos is not None and d21_pos is not None) else None

            if not quiet:
                ref_sp = "ood_deep_21" if "ood_deep_21" in eval_splits else "ood_deep_15"
                od = eval_splits.get(ref_sp, {})
                rb_auroc = od.get("rollout_binary_auroc")
                rb_str = f"{rb_auroc:.4f}" if isinstance(rb_auroc, float) else "N/A"
                r21_str = f"{pos_ratio_21:.2f}x" if isinstance(pos_ratio_21, float) else "N/A"
                print(
                    f"[seed={seed}] {v_name:16s} | train={train_sec:.1f}s | {ref_sp}: "
                    f"syn_AUROC={od.get('synthetic_crisp_auroc', 0.0):.4f} roll_bin_AUROC={rb_str} "
                    f"ham_rho={od.get('within_maze_hamming_spearman_rho', 0.0):+.3f} "
                    f"pos_E={od.get('pos_energy_mean', 0.0):.4f} (21/val={r21_str}) "
                    f"cyc_sep={od.get('disjoint_cycle_sep', 0.0):+.4f}",
                    flush=True,
                )

            per_verifier[v_name].append(
                {
                    "verifier": v_name,
                    "seed": int(seed),
                    "grid_agnostic": is_grid_agnostic,
                    "mu": float(getattr(verifier, "mu", 0.0)),
                    "params": int(verifier.count_params()),  # type: ignore[operator]
                    "train_seconds": round(train_sec, 3),
                    "final_train_stats": last_stats,
                    "pos_energy_ratio_deep15_over_val_id": pos_ratio_15,
                    "pos_energy_ratio_deep21_over_val_id": pos_ratio_21,
                    "eval": eval_splits,
                }
            )

    aggregate: dict[str, Any] = {}
    for v_name, runs in per_verifier.items():
        if not runs:
            continue
        v_agg: dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "mu": runs[0]["mu"],
            "splits": {},
        }
        r15_vals = [float(r["pos_energy_ratio_deep15_over_val_id"]) for r in runs if r["pos_energy_ratio_deep15_over_val_id"] is not None]
        r21_vals = [float(r["pos_energy_ratio_deep21_over_val_id"]) for r in runs if r["pos_energy_ratio_deep21_over_val_id"] is not None]
        if r15_vals:
            v_agg["pos_energy_ratio_deep15_over_val_id"] = _agg_mean_std(r15_vals)
        if r21_vals:
            v_agg["pos_energy_ratio_deep21_over_val_id"] = _agg_mean_std(r21_vals)

        for sp_name in EVAL_SPLIT_ORDER:
            if sp_name not in runs[0]["eval"]:
                continue
            sp_agg: dict[str, Any] = {}
            for k in runs[0]["eval"][sp_name]:
                if k == "rollout_by_solver":
                    continue
                vals = [r["eval"][sp_name][k] for r in runs if isinstance(r["eval"][sp_name][k], (int, float))]
                sp_agg[k] = _agg_mean_std([float(x) for x in vals]) if vals else None
            if "rollout_by_solver" in runs[0]["eval"][sp_name]:
                by_s_agg: dict[str, Any] = {}
                for skey in runs[0]["eval"][sp_name]["rollout_by_solver"]:
                    by_s_agg[skey] = {}
                    for mk in runs[0]["eval"][sp_name]["rollout_by_solver"][skey]:
                        vals = [
                            r["eval"][sp_name]["rollout_by_solver"][skey][mk]
                            for r in runs
                            if isinstance(r["eval"][sp_name]["rollout_by_solver"][skey][mk], (int, float))
                        ]
                        by_s_agg[skey][mk] = _agg_mean_std([float(x) for x in vals]) if vals else None
                sp_agg["rollout_by_solver"] = by_s_agg
            v_agg["splits"][sp_name] = sp_agg
        aggregate[v_name] = v_agg

    return {
        "stage": "verifier_cal",
        "rollout_sources": [k for k, _ in rollout_models],
        "per_seed": per_verifier,
        "aggregate": aggregate,
    }


# ---------------------------------------------------------------------------
# Hardened Shard Merging (Config Parity, Duplicate & Partial-Seed Guards)
# ---------------------------------------------------------------------------


STRICT_MERGE_CONFIG_KEYS: tuple[str, ...] = (
    "steps",
    "total_steps",
    "batch_size",
    "lr",
    "weight_decay",
    "grad_clip",
    "eval_depths",
    "data_seed",
    "split_sizes",
    "smoke",
)


def merge_solver_shards(
    shard_specs: list[str],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Merge per-(arm, seed) Track B v4 shard JSONs with strict integrity guards."""
    paths: list[Path] = list(
        dict.fromkeys(
            Path(p).resolve()
            for spec in shard_specs
            for p in (sorted(glob.glob(spec)) or [spec])
        )
    )
    if not paths:
        raise FileNotFoundError(f"No shard files matched --merge-shards: {shard_specs}")

    ref: dict[str, Any] | None = None
    per_arm: dict[str, list[dict[str, Any]]] = {}
    all_seeds: set[int] = set()
    seen_pairs: set[tuple[str, int]] = set()

    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        if ref is None:
            ref = d
        else:
            for ck in STRICT_MERGE_CONFIG_KEYS:
                if d["config"].get(ck) != ref["config"].get(ck):
                    raise ValueError(
                        f"Shard config mismatch on {ck!r} in {p}: "
                        f"{d['config'].get(ck)!r} != {ref['config'].get(ck)!r}"
                    )

        for arm, runs in d.get("per_seed", {}).items():
            for r in runs:
                if not r.get("eval"):
                    raise ValueError(f"Shard {p} contains unevaluated (--skip-eval) run for {(arm, r['seed'])}")
                if "step" in r and "total_steps" in r and int(r["step"]) != int(r["total_steps"]):
                    raise ValueError(
                        f"Shard {p} is incomplete ({r['step']}/{r['total_steps']} steps) for {(arm, r['seed'])}"
                    )
                pair = (str(arm), int(r["seed"]))
                if pair in seen_pairs:
                    raise ValueError(f"Duplicate (arm, seed) pair {pair} encountered while merging {p}")
                seen_pairs.add(pair)
                per_arm.setdefault(str(arm), []).append(r)
                all_seeds.add(int(r["seed"]))

    assert ref is not None
    if not per_arm:
        raise ValueError("No per_seed solver records found across matched shard files")

    seed_sets: dict[str, tuple[int, ...]] = {}
    for arm in per_arm:
        per_arm[arm].sort(key=lambda r: int(r["seed"]))
        seed_sets[arm] = tuple(int(r["seed"]) for r in per_arm[arm])

    if not allow_partial and len(set(seed_sets.values())) != 1:
        raise ValueError(
            f"Incomplete/unequal seed sets across arms (pass --allow-partial to override): {seed_sets}"
        )

    ordered_arms = [a for a in TRACK_B_V4_SOLVERS if a in per_arm] + [a for a in per_arm if a not in TRACK_B_V4_SOLVERS]
    per_arm_ordered = {a: per_arm[a] for a in ordered_arms}
    eval_depths = tuple(int(r) for r in ref["config"]["eval_depths"])
    aggregate = aggregate_v4_results(per_arm_ordered, eval_depths=eval_depths)

    cfg = dict(ref["config"])
    cfg["arms"] = ordered_arms
    cfg["seeds"] = sorted(all_seeds)

    return {
        "experiment": "phase8_track_b_v4_twingate",
        "stage": "solvers",
        "config": cfg,
        "merged_from": [str(f) for f in paths],
        "dataset_audit": ref.get("dataset_audit"),
        "parity_audit": ref.get("parity_audit"),
        "per_seed": per_arm_ordered,
        "aggregate": aggregate,
    }


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 Track B v4 (TwinGateDetourMaze) Solver & Verifier Runner")
    p.add_argument("--stage", type=str, default="solvers", choices=("solvers", "verifier_cal", "both"))
    p.add_argument(
        "--arms",
        type=str,
        default="all",
        help=f"Comma-separated subset of {list(TRACK_B_V4_SOLVERS)}, 'all', or 'iso_param'",
    )
    p.add_argument(
        "--mspd-backward",
        type=str,
        default="t_gmres",
        choices=("t_gmres", "tgmres", "ckpt_bptt", "bptt", "neumann"),
        help="MS-PDHG v2 backward engine (default: t_gmres -> Lock L5 T-GMRES(m=8, mu=2e-3) + R=1 Proj)",
    )
    p.add_argument(
        "--verifiers",
        type=str,
        default="all",
        help=f"Comma-separated subset of {list(ALL_VERIFIER_CHOICES)} or 'all' (pd_alce_v2,sc_bpc_v2)",
    )
    p.add_argument("--seeds", type=str, default="42,123,777")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--stop-at-step", type=int, default=None)
    p.add_argument("--resume-ckpt", type=str, default=None)
    p.add_argument("--save-resume-ckpt", type=str, default=None)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--verifier-steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--verifier-lr", type=float, default=2.0e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-depths", type=str, default=",".join(str(r) for r in DEFAULT_EVAL_DEPTHS))
    p.add_argument("--eval-train-max", type=int, default=200, help="Max train mazes for Gate G0 sanity check (0 disables)")
    p.add_argument("--rollout-steps", type=int, default=32, help="Solver rollout depth for verifier calibration")
    p.add_argument("--data-seed", type=int, default=202612)
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_TWINGATE_CACHE_DIR))
    p.add_argument("--no-disk-cache", action="store_true")
    p.add_argument("--save-ckpt-dir", type=str, default=None)
    p.add_argument("--rollout-ckpts", type=str, default=None, help="Comma-separated solver .pt paths/globs for verifier_cal")
    p.add_argument("--shard-out", type=str, default=None)
    p.add_argument("--merge-shards", type=str, default=None)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--bf16", action="store_true", help="Enable BF16 autocast")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=str, default="results/phase8/track_b_v4/b4_twingate_results.json")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode (tiny splits, 2 solver / 4 verifier steps)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))

    if args.merge_shards is not None and args.merge_shards.strip():
        specs = [s.strip() for s in args.merge_shards.split(",") if s.strip()]
        merged = merge_solver_shards(specs, allow_partial=bool(args.allow_partial))
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Merged Track B v4 shards -> {out_p}", flush=True)
        return merged

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    bw_mode = normalize_mspd_backward(args.mspd_backward)

    arms_arg = args.arms.strip().lower()
    if arms_arg == "all":
        arms = TRACK_B_V4_SOLVERS
    elif arms_arg == "iso_param":
        arms = TRACK_B_V4_ISO_PARAM_SOLVERS
    else:
        arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for a in arms:
        if a not in TRACK_B_V4_SOLVERS:
            raise ValueError(f"Unknown solver arm {a!r}; choices: {TRACK_B_V4_SOLVERS}")

    verif_arg = args.verifiers.strip().lower()
    if verif_arg == "all":
        verifiers = TRACK_B_V4_VERIFIERS
    else:
        verifiers = tuple(v.strip() for v in args.verifiers.split(",") if v.strip())
    for v in verifiers:
        if v not in ALL_VERIFIER_CHOICES:
            raise ValueError(f"Unknown verifier {v!r}; choices: {ALL_VERIFIER_CHOICES}")

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    raw_depths = tuple(int(r.strip()) for r in args.eval_depths.split(",") if r.strip())

    if args.smoke:
        stage = args.stage
        total_steps = 2 if args.total_steps is None and args.steps == 3000 else int(args.total_steps or args.steps)
        stop_at_step = total_steps if args.stop_at_step is None else int(args.stop_at_step)
        v_steps = 4 if args.verifier_steps == 1500 else int(args.verifier_steps)
        eval_depths = (1, 4, 8) if raw_depths == DEFAULT_EVAL_DEPTHS else raw_depths
        split_sizes = {"train": 16, "val_id": 8, "ood_med": 8, "ood_deep_15": 8, "ood_deep_21": 8}
        batch_size = 4 if args.batch_size == 64 else int(args.batch_size)
        eval_batch_size = 8 if args.eval_batch_size == 64 else int(args.eval_batch_size)
        eval_train_max = min(8, int(args.eval_train_max))
        rollout_steps = min(4, max(eval_depths))
        use_disk_cache = False
        cfg = TrackBV4Config(
            mspd_backward_mode=bw_mode,
            mspd_train_r_min=2,
            mspd_train_r_max=4,
            recall_train_min=2,
            recall_train_max=4,
        )
    else:
        stage = args.stage
        total_steps = int(args.steps) if args.total_steps is None else int(args.total_steps)
        stop_at_step = total_steps if args.stop_at_step is None else int(args.stop_at_step)
        v_steps = int(args.verifier_steps)
        eval_depths = raw_depths
        split_sizes = dict(DEFAULT_TWINGATE_SPLIT_SIZES)
        batch_size = int(args.batch_size)
        eval_batch_size = int(args.eval_batch_size)
        eval_train_max = int(args.eval_train_max)
        rollout_steps = int(args.rollout_steps)
        use_disk_cache = not bool(args.no_disk_cache)
        cfg = TrackBV4Config(mspd_backward_mode=bw_mode)

    if (args.resume_ckpt is not None or args.save_resume_ckpt is not None) and (len(arms) * len(seeds) != 1):
        raise ValueError("--resume-ckpt / --save-resume-ckpt requires a single (arm, seed) invocation")

    dataset = TwinGateDetourMaze.build_cached(
        seed=int(args.data_seed),
        split_sizes=split_sizes,
        cache_dir=args.cache_dir if use_disk_cache else None,
        use_disk_cache=use_disk_cache,
    )
    dataset_audit = audit_twingate_dataset(
        dataset,
        max_solver_audit_pairs=8 if args.smoke else 100,
    )
    parity_audit = audit_v4_parity(cfg, eval_grid_sizes=(15, 21), eval_depths=eval_depths)

    payload: dict[str, Any] = {
        "experiment": "phase8_track_b_v4_twingate",
        "stage": stage,
        "config": {
            "arms": list(arms),
            "verifiers": list(verifiers),
            "mspd_backward": bw_mode,
            "seeds": [int(s) for s in seeds],
            "steps": stop_at_step,
            "total_steps": total_steps,
            "verifier_steps": v_steps,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "lr": float(args.lr),
            "verifier_lr": float(args.verifier_lr),
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "eval_depths": list(eval_depths),
            "eval_train_max": eval_train_max,
            "rollout_steps": rollout_steps,
            "data_seed": int(args.data_seed),
            "split_sizes": split_sizes,
            "smoke": bool(args.smoke),
            "bf16": bool(args.bf16),
            "device": str(device),
            "model_config": {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()},
        },
        "dataset_audit": dataset_audit,
        "parity_audit": parity_audit,
    }

    trained_rollout_models: list[tuple[str, BaseV4MazeSolver]] = []
    if stage in ("solvers", "both"):
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        want_models = stage == "both"
        for seed in seeds:
            for arm in arms:
                out_train = train_single_v4_solver(
                    arm,
                    dataset,
                    cfg=cfg,
                    seed=seed,
                    steps=total_steps,
                    total_steps=total_steps,
                    stop_at_step=stop_at_step,
                    resume_ckpt=args.resume_ckpt,
                    save_resume_ckpt=args.save_resume_ckpt,
                    skip_eval=bool(args.skip_eval),
                    batch_size=batch_size,
                    eval_batch_size=eval_batch_size,
                    lr=float(args.lr),
                    weight_decay=float(args.weight_decay),
                    grad_clip=float(args.grad_clip),
                    eval_depths=eval_depths,
                    eval_train_max=eval_train_max,
                    save_ckpt_dir=args.save_ckpt_dir,
                    use_bf16=bool(args.bf16),
                    device=device,
                    quiet=bool(args.quiet),
                    return_model=want_models,
                )
                if want_models:
                    rec, trained_m = out_train  # type: ignore[misc]
                    trained_rollout_models.append((f"{arm}_s{seed}", trained_m))
                else:
                    rec = out_train  # type: ignore[assignment]
                per_arm[arm].append(rec)
        payload["per_seed"] = per_arm
        if not args.skip_eval:
            payload["aggregate"] = aggregate_v4_results(per_arm, eval_depths=eval_depths)

    if stage in ("verifier_cal", "both"):
        ckpts = [p.strip() for p in args.rollout_ckpts.split(",") if p.strip()] if args.rollout_ckpts else None
        payload["verifier_cal"] = train_and_eval_v4_verifiers(
            dataset,
            cfg=cfg,
            verifiers=verifiers,
            seeds=seeds,
            steps=v_steps,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            lr=float(args.verifier_lr),
            weight_decay=float(args.weight_decay),
            rollout_ckpts=ckpts,
            in_memory_rollout_models=trained_rollout_models if trained_rollout_models else None,
            rollout_steps=rollout_steps,
            use_bf16=bool(args.bf16),
            device=device,
            quiet=bool(args.quiet),
        )

    is_intermediate_skip = (
        bool(args.skip_eval)
        and args.shard_out is None
        and args.save_resume_ckpt is not None
        and args.out == "results/phase8/track_b_v4/b4_twingate_results.json"
    )
    if not is_intermediate_skip:
        out_target = args.shard_out if args.shard_out is not None else args.out
        out_p = Path(out_target)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Saved Track B v4 JSON -> {out_p}", flush=True)
    return payload


if __name__ == "__main__":
    main()
