"""Track B (Round 2 B-Pivot) Probe Runner: Depth-Stratified 2D Maze Scaling & Intrinsic Convergence Halting.

Trains and evaluates the 4 Round 2 Track B models under strictly matched translation-equivariant
local 3×3 2D attention backbones, uniform N(0, 0.02) init, weight decay splitting, optimizer/schedule,
and identical per-seed training batch streams:
  1. `static_iso_param`   (2L local 3×3)
  2. `static_iso_flops`   (8L local 3×3, matching R=4 FLOPs)
  3. `rcot_unconstrained` (2L shared, R_train=4 terminal loss)
  4. `contractive_loop_v2`(2L shared, norm-bounded convex update, progressive random depth R_train in [2..6])

Evaluates recurrent models across `R in {1, 2, 4, 8, 12, 16, 24}` under three strictly zero-parameter,
zero-oracle modes:
  - `final`    : step-R readout
  - `min_delta`: argmin_{2 <= r <= R} ||h^(r) - h^(r-1)||_rms
  - `min_kl`   : argmin_{2 <= r <= R} KL(p^(r) || p^(r-1))

Saves complete per-seed raw metrics and multi-seed `mean ± std` aggregates to JSON under
`results/phase8/track_b/`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_b.benchmarks import (
    DEFAULT_DEPTH_RANGES,
    DepthStratifiedMaze,
    MazeSplit,
    verify_maze_prediction,
)
from ruleshift.phase8.track_b.models import (
    SELECTION_MODES,
    TRACK_B_MODELS,
    BaseMazeSolver,
    MazeForwardOutput,
    TrackBModelConfig,
    audit_track_b_parity,
    build_track_b_model,
    split_weight_decay_params,
)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks (handling ties) in pure NumPy."""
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
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact Spearman rank correlation coefficient in pure NumPy (returns 0.0 if constant)."""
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


def _within_maze_step_spearman(
    signals_2d: np.ndarray,
    errors_2d: np.ndarray,
) -> tuple[float, float]:
    """Compute mean within-maze Spearman rank correlation across steps (`signals_2d`, `errors_2d`: `[N, S]`, `S >= 2`).

    Computes per-maze correlation strictly over mazes where both signal and error trajectories are
    non-constant across steps. Returns `(mean_rho, nonconst_fraction)`.
    """
    n_mazes, n_steps = signals_2d.shape
    if n_mazes == 0 or n_steps < 2:
        return 0.0, 0.0
    rhos: list[float] = []
    for i in range(n_mazes):
        s_seq = signals_2d[i]
        err_seq = errors_2d[i]
        if float(np.ptp(s_seq)) > 1e-12 and float(np.ptp(err_seq)) > 1e-12:
            rhos.append(spearman_rank_corr(s_seq, err_seq))
    nonconst_frac = len(rhos) / float(n_mazes)
    mean_rho = float(np.mean(rhos)) if rhos else 0.0
    return mean_rho, nonconst_frac


def _compute_mode_scaling_summary(
    mode_map: dict[str, dict[str, float]],
    sorted_depths: tuple[int, ...],
) -> dict[str, float | None]:
    min_r = sorted_depths[0]
    max_r = sorted_depths[-1]
    em_min = float(mode_map[str(min_r)]["exact_match"])
    em_max = float(mode_map[str(max_r)]["exact_match"])
    em_seq = [float(mode_map[str(r)]["exact_match"]) for r in sorted_depths]
    max_drop = 0.0
    for i in range(len(em_seq)):
        for j in range(i + 1, len(em_seq)):
            max_drop = max(max_drop, em_seq[i] - em_seq[j])
    entry: dict[str, float | None] = {
        f"exact_match_R{min_r}": em_min,
        f"exact_match_R{max_r}": em_max,
        f"scaling_gain_R{min_r}_to_R{max_r}": em_max - em_min,
        "monotonicity_max_drop": max_drop,
        f"extrapolation_delta_R4_to_R{max_r}": (
            em_max - float(mode_map["4"]["exact_match"]) if 4 in sorted_depths else None
        ),
        f"extrapolation_delta_R8_to_R{max_r}": (
            em_max - float(mode_map["8"]["exact_match"]) if 8 in sorted_depths else None
        ),
    }
    return entry


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.05, min_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return base_lr
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _evaluate_predictions_batch(
    grids_np: np.ndarray,
    logits_t: torch.Tensor,
    masks_np: np.ndarray,
) -> tuple[int, int, int, np.ndarray]:
    """Verify a batch of predicted logits against ground-truth mazes strictly post-hoc."""
    with torch.no_grad():
        masks_t = torch.from_numpy(masks_np).to(device=logits_t.device, dtype=logits_t.dtype)
        cell_bce = F.binary_cross_entropy_with_logits(logits_t, masks_t, reduction="none")  # [B, H, W]
        maze_bce_mean = cell_bce.mean(dim=(1, 2)).cpu().numpy()
        pred_masks = (logits_t > 0.0).cpu().numpy()

    exact = 0
    valid = 0
    opt = 0
    for i in range(len(grids_np)):
        em, vp, ol = verify_maze_prediction(grids_np[i], pred_masks[i], masks_np[i])
        exact += int(em)
        valid += int(vp)
        opt += int(ol)
    return exact, valid, opt, maze_bce_mean


@torch.no_grad()
def evaluate_model_on_split(
    model: BaseMazeSolver,
    split: MazeSplit,
    *,
    eval_depths: tuple[int, ...],
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Evaluate a frozen model on one split across all `eval_depths` in a single pass per batch.

    Strictly ZERO oracle leakage: `model.forward()` receives ONLY `grid_t` tokens; ground-truth
    masks are inspected purely post-hoc inside the deterministic verifier and calibration logger.
    """
    model.eval()
    n_total = len(split)
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    max_r = max(sorted_depths)

    if not model.is_recurrent:
        exact_cnt = 0
        valid_cnt = 0
        opt_cnt = 0
        bce_vals: list[np.ndarray] = []
        h_norms_vals: list[np.ndarray] = []
        for start in range(0, n_total, batch_size):
            end = min(n_total, start + batch_size)
            grids_np = split.grids[start:end]
            masks_np = split.masks[start:end]
            grid_t = torch.from_numpy(grids_np).to(device=device, dtype=torch.long)
            out = model(grid_t, num_steps=1, return_trace=True)
            assert isinstance(out, MazeForwardOutput)
            em, vp, ol, bce_m = _evaluate_predictions_batch(grids_np, out.logits, masks_np)
            exact_cnt += em
            valid_cnt += vp
            opt_cnt += ol
            bce_vals.append(bce_m)
            if out.h_norms is not None:
                h_norms_vals.append(out.h_norms[:, 0].cpu().numpy())
        mean_bce = float(np.concatenate(bce_vals).mean()) if bce_vals else 0.0
        static_metrics: dict[str, float] = {
            "exact_match": exact_cnt / float(max(1, n_total)),
            "valid_path": valid_cnt / float(max(1, n_total)),
            "optimal_length_match": opt_cnt / float(max(1, n_total)),
            "cell_bce": mean_bce,
        }
        if h_norms_vals:
            static_metrics["mean_h_norm"] = float(np.concatenate(h_norms_vals).mean())
        return {
            "static": static_metrics,
            "modes": {
                "final": {str(r): dict(static_metrics) for r in sorted_depths},
            },
        }

    # Recurrent models: single forward rollout to `max_r`, evaluating all 3 zero-parameter modes
    modes = SELECTION_MODES  # ("final", "min_delta", "min_kl")
    accum: dict[str, dict[int, dict[str, Any]]] = {
        mode: {
            r: {
                "exact": 0,
                "valid": 0,
                "opt": 0,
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
        grid_t = torch.from_numpy(grids_np).to(device=device, dtype=torch.long)
        masks_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.float32)

        # Strictly ZERO labels passed to model!
        out = model(grid_t, num_steps=max_r, selection_mode="final", return_trace=True)
        assert isinstance(out, MazeForwardOutput)
        all_logits = out.all_logits  # [B, max_r, H, W]
        step_deltas = out.step_deltas  # [B, max_r]
        draft_kls = out.draft_kls      # [B, max_r]
        h_norms = out.h_norms          # [B, max_r]
        assert step_deltas is not None and draft_kls is not None and h_norms is not None

        # Post-hoc true per-step BCE error [B, max_r] for intrinsic convergence correlation audit
        masks_exp = masks_t.unsqueeze(1).expand_as(all_logits)
        step_bce_2d = F.binary_cross_entropy_with_logits(all_logits, masks_exp, reduction="none").mean(dim=(2, 3))
        step_bce_np = step_bce_2d.cpu().numpy()
        deltas_np = step_deltas.cpu().numpy()
        kls_np = draft_kls.cpu().numpy()
        h_norms_np = h_norms.cpu().numpy()

        bsz = len(grids_np)
        batch_idx = torch.arange(bsz, device=device)
        row_np = np.arange(bsz)

        for r in sorted_depths:
            # 1) mode="final": step r directly
            logits_f = all_logits[:, r - 1]
            em, vp, ol, bce_m = _evaluate_predictions_batch(grids_np, logits_f, masks_np)
            rec_f = accum["final"][r]
            rec_f["exact"] += em
            rec_f["valid"] += vp
            rec_f["opt"] += ol
            rec_f["bce"].append(bce_m)
            rec_f["deltas"].append(deltas_np[:, r - 1])
            rec_f["h_norms"].append(h_norms_np[:, r - 1])
            if r >= 2:
                rec_f["kls"].append(kls_np[:, r - 1])
                rec_f["prefix_deltas_2d"].append(deltas_np[:, :r])
                rec_f["prefix_bce_2d"].append(step_bce_np[:, :r])
            if r >= 3:
                rec_f["prefix_kls_2d"].append(kls_np[:, 1:r])

            # 2) mode="min_delta": r* = argmin_{2 <= j <= r} delta_rms^(j) (or 1 when r == 1)
            if r == 1:
                idx_d = torch.zeros((bsz,), device=device, dtype=torch.long)
            else:
                idx_d = step_deltas[:, 1:r].argmin(dim=1) + 1
            logits_d = all_logits[batch_idx, idx_d]
            em_d, vp_d, ol_d, bce_d = _evaluate_predictions_batch(grids_np, logits_d, masks_np)
            rec_d = accum["min_delta"][r]
            idx_d_np = idx_d.cpu().numpy()
            rec_d["exact"] += em_d
            rec_d["valid"] += vp_d
            rec_d["opt"] += ol_d
            rec_d["bce"].append(bce_d)
            rec_d["deltas"].append(deltas_np[row_np, idx_d_np])
            rec_d["h_norms"].append(h_norms_np[row_np, idx_d_np])
            rec_d["selected_steps"].append((idx_d_np + 1).astype(np.float64))
            if r >= 2:
                rec_d["kls"].append(kls_np[row_np, idx_d_np])
                rec_d["prefix_deltas_2d"].append(deltas_np[:, :r])
                rec_d["prefix_bce_2d"].append(step_bce_np[:, :r])
            if r >= 3:
                rec_d["prefix_kls_2d"].append(kls_np[:, 1:r])

            # 3) mode="min_kl": r* = argmin_{2 <= j <= r} KL(p^(j) || p^(j-1)) (or 1 when r == 1)
            if r == 1:
                idx_k = torch.zeros((bsz,), device=device, dtype=torch.long)
            else:
                idx_k = draft_kls[:, 1:r].argmin(dim=1) + 1
            logits_k = all_logits[batch_idx, idx_k]
            em_k, vp_k, ol_k, bce_k = _evaluate_predictions_batch(grids_np, logits_k, masks_np)
            rec_k = accum["min_kl"][r]
            idx_k_np = idx_k.cpu().numpy()
            rec_k["exact"] += em_k
            rec_k["valid"] += vp_k
            rec_k["opt"] += ol_k
            rec_k["bce"].append(bce_k)
            rec_k["deltas"].append(deltas_np[row_np, idx_k_np])
            rec_k["h_norms"].append(h_norms_np[row_np, idx_k_np])
            rec_k["selected_steps"].append((idx_k_np + 1).astype(np.float64))
            if r >= 2:
                rec_k["kls"].append(kls_np[row_np, idx_k_np])
                rec_k["prefix_deltas_2d"].append(deltas_np[:, :r])
                rec_k["prefix_bce_2d"].append(step_bce_np[:, :r])
            if r >= 3:
                rec_k["prefix_kls_2d"].append(kls_np[:, 1:r])

    out_modes: dict[str, dict[str, dict[str, float]]] = {}
    for mode in modes:
        out_modes[mode] = {}
        for r in sorted_depths:
            rec = accum[mode][r]
            entry: dict[str, float] = {
                "exact_match": rec["exact"] / float(max(1, n_total)),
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
                if mode in ("final", "min_delta"):
                    entry["within_maze_step_spearman_rho"] = d_rho
                    entry["within_maze_nonconst_frac"] = d_frac
            if r >= 3 and rec["prefix_kls_2d"]:
                kl_2d = np.concatenate(rec["prefix_kls_2d"], axis=0)
                bce_2d_kl = np.concatenate(rec["prefix_bce_2d"], axis=0)[:, 1:]
                k_rho, k_frac = _within_maze_step_spearman(kl_2d, bce_2d_kl)
                entry["within_maze_kl_spearman_rho"] = k_rho
                entry["within_maze_kl_nonconst_frac"] = k_frac
                if mode == "min_kl":
                    entry["within_maze_step_spearman_rho"] = k_rho
                    entry["within_maze_nonconst_frac"] = k_frac
            out_modes[mode][str(r)] = entry

    return {"modes": out_modes}


def train_single_model(
    model_name: str,
    dataset: DepthStratifiedMaze,
    *,
    cfg: TrackBModelConfig,
    seed: int,
    steps: int,
    batch_size: int = 32,
    eval_batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    eval_depths: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24),
    device: torch.device = torch.device("cpu"),
    quiet: bool = False,
) -> dict[str, Any]:
    """Train one Track B Round 2 model for `steps` updates on `seed` with identical batch stream across models."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_track_b_model(model_name, cfg).to(device)
    param_groups = split_weight_decay_params(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))

    train_split = dataset.splits["train"]
    n_train = len(train_split)
    # Dedicated deterministic batch RNG so ALL 4 models see the exact same batch sequence on a given seed
    batch_rng = np.random.default_rng(seed * 10007 + 13)
    # Separate RNG for internal stochastic depth sampling (decoupled from batch selection!)
    depth_rng = torch.Generator(device="cpu")
    depth_rng.manual_seed(seed * 31337 + 7)

    model.train()
    t0 = time.perf_counter()
    last_stats: dict[str, float] = {}
    loss_history: list[float] = []

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = batch_rng.integers(0, n_train, size=batch_size)
        grid_t = torch.from_numpy(train_split.grids[idx]).to(device=device, dtype=torch.long)
        mask_t = torch.from_numpy(train_split.masks[idx]).to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        loss, stats = model.compute_loss(grid_t, mask_t, rng=depth_rng)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        last_stats = stats
        loss_history.append(float(loss.detach().item()))

    train_sec = time.perf_counter() - t0

    eval_t0 = time.perf_counter()
    eval_results: dict[str, Any] = {}
    for split_name in ("val_id", "ood_med", "ood_deep"):
        if split_name in dataset.splits:
            eval_results[split_name] = evaluate_model_on_split(
                model,
                dataset.splits[split_name],
                eval_depths=eval_depths,
                batch_size=eval_batch_size,
                device=device,
            )
    eval_sec = time.perf_counter() - eval_t0

    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    max_r = sorted_depths[-1]
    primary_mode = "final"

    scaling_summary: dict[str, Any] = {}
    for split_name, res in eval_results.items():
        by_mode = {
            mode: _compute_mode_scaling_summary(mode_map, sorted_depths)
            for mode, mode_map in res["modes"].items()
        }
        scaling_summary[split_name] = {
            "primary_mode": primary_mode,
            **by_mode[primary_mode],
            "by_mode": by_mode,
        }

    if not quiet:
        ood_deep_em = (
            eval_results["ood_deep"]["modes"][primary_mode][str(max_r)]["exact_match"]
            if "ood_deep" in eval_results
            else 0.0
        )
        val_id_em = (
            eval_results["val_id"]["modes"][primary_mode][str(max_r)]["exact_match"]
            if "val_id" in eval_results
            else 0.0
        )
        print(
            f"[seed={seed}] {model_name:19s} | steps={steps} | train={train_sec:.1f}s eval={eval_sec:.1f}s | "
            f"final_loss={loss_history[-1] if loss_history else 0.0:.4f} | "
            f"val_id@R{max_r}={val_id_em:.3f} ood_deep@R{max_r}={ood_deep_em:.3f}",
            flush=True,
        )

    return {
        "model": model_name,
        "seed": int(seed),
        "params": model.param_summary(),
        "flops_r4": model.estimate_forward_flops(num_steps=4),
        "train_seconds": round(train_sec, 3),
        "eval_seconds": round(eval_sec, 3),
        "final_train_loss": loss_history[-1] if loss_history else None,
        "final_train_stats": last_stats,
        "eval": eval_results,
        "scaling_summary": scaling_summary,
    }


def _agg_mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()) if arr.size > 0 else None,
        "std": float(arr.std(ddof=0)) if arr.size > 0 else None,
        "values": [float(v) for v in vals],
    }


def aggregate_probe_results(
    per_model_runs: dict[str, list[dict[str, Any]]],
    *,
    eval_depths: tuple[int, ...],
) -> dict[str, Any]:
    """Aggregate per-seed runs into `mean ± std` summaries including `one_loop_tax`, `gap_vs_static_iso_param`, and `gap_vs_static_iso_flops`."""
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    min_r, max_r = sorted_depths[0], sorted_depths[-1]
    splits = ("val_id", "ood_med", "ood_deep")

    static_param_ref_by_seed: dict[int, dict[str, float]] = {}
    if "static_iso_param" in per_model_runs:
        for run in per_model_runs["static_iso_param"]:
            s = int(run["seed"])
            static_param_ref_by_seed[s] = {}
            for sp in splits:
                if sp in run["eval"]:
                    static_param_ref_by_seed[s][sp] = float(run["eval"][sp]["static"]["exact_match"])

    static_flops_ref_by_seed: dict[int, dict[str, float]] = {}
    if "static_iso_flops" in per_model_runs:
        for run in per_model_runs["static_iso_flops"]:
            s = int(run["seed"])
            static_flops_ref_by_seed[s] = {}
            for sp in splits:
                if sp in run["eval"]:
                    static_flops_ref_by_seed[s][sp] = float(run["eval"][sp]["static"]["exact_match"])

    agg: dict[str, Any] = {}
    gain_key = f"scaling_gain_R{min_r}_to_R{max_r}"
    ext4_key = f"extrapolation_delta_R4_to_R{max_r}"
    ext8_key = f"extrapolation_delta_R8_to_R{max_r}"

    for model_name, runs in per_model_runs.items():
        if not runs:
            continue
        modes = tuple(runs[0]["eval"][splits[0]]["modes"].keys()) if splits[0] in runs[0]["eval"] else ("final",)
        primary_mode = "final"
        model_agg: dict[str, Any] = {
            "num_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
            "params": runs[0]["params"],
            "flops_r4": runs[0]["flops_r4"],
            "train_seconds": _agg_mean_std([float(r["train_seconds"]) for r in runs]),
            "splits": {},
        }

        for sp in splits:
            if sp not in runs[0]["eval"]:
                continue
            sp_agg: dict[str, Any] = {"modes": {}, "scaling_summary_by_mode": {}}
            for mode in modes:
                sp_agg["modes"][mode] = {}
                for r in sorted_depths:
                    r_key = str(r)
                    metric_keys = list(runs[0]["eval"][sp]["modes"][mode][r_key].keys())
                    sp_agg["modes"][mode][r_key] = {
                        mk: _agg_mean_std([float(run["eval"][sp]["modes"][mode][r_key][mk]) for run in runs])
                        for mk in metric_keys
                    }

                mode_scaling: dict[str, Any] = {
                    gain_key: _agg_mean_std([float(run["scaling_summary"][sp]["by_mode"][mode][gain_key]) for run in runs]),
                    "monotonicity_max_drop": _agg_mean_std(
                        [float(run["scaling_summary"][sp]["by_mode"][mode]["monotonicity_max_drop"]) for run in runs]
                    ),
                }
                if 4 in sorted_depths:
                    mode_scaling[ext4_key] = _agg_mean_std(
                        [float(run["scaling_summary"][sp]["by_mode"][mode][ext4_key]) for run in runs]
                    )
                if 8 in sorted_depths:
                    mode_scaling[ext8_key] = _agg_mean_std(
                        [float(run["scaling_summary"][sp]["by_mode"][mode][ext8_key]) for run in runs]
                    )

                if static_param_ref_by_seed:
                    gaps_p: list[float] = []
                    for run in runs:
                        s = int(run["seed"])
                        if s in static_param_ref_by_seed and sp in static_param_ref_by_seed[s]:
                            m_em = float(run["eval"][sp]["modes"][mode][str(max_r)]["exact_match"])
                            gaps_p.append(m_em - static_param_ref_by_seed[s][sp])
                    if gaps_p:
                        mode_scaling[f"gap_vs_static_iso_param_R{max_r}"] = _agg_mean_std(gaps_p)

                if static_flops_ref_by_seed:
                    gap_entry: dict[str, Any] = {}
                    gap_depths = tuple(dict.fromkeys(([4] if 4 in sorted_depths else []) + [max_r]))
                    for r_gap in gap_depths:
                        gaps_f: list[float] = []
                        for run in runs:
                            s = int(run["seed"])
                            if s in static_flops_ref_by_seed and sp in static_flops_ref_by_seed[s]:
                                m_em = float(run["eval"][sp]["modes"][mode][str(r_gap)]["exact_match"])
                                gaps_f.append(m_em - static_flops_ref_by_seed[s][sp])
                        if gaps_f:
                            gap_entry[f"R{r_gap}"] = _agg_mean_std(gaps_f)
                    if gap_entry:
                        mode_scaling["gap_vs_static_iso_flops"] = gap_entry

                sp_agg["scaling_summary_by_mode"][mode] = mode_scaling

            # Explicit one-loop tax: R=1 exact_match minus static_iso_param exact_match
            if 1 in sorted_depths and static_param_ref_by_seed:
                taxes: list[float] = []
                for run in runs:
                    s = int(run["seed"])
                    if s in static_param_ref_by_seed and sp in static_param_ref_by_seed[s]:
                        r1_em = float(run["eval"][sp]["modes"][primary_mode]["1"]["exact_match"])
                        taxes.append(r1_em - static_param_ref_by_seed[s][sp])
                if taxes:
                    sp_agg["one_loop_tax"] = _agg_mean_std(taxes)

            prim_s = sp_agg["scaling_summary_by_mode"][primary_mode]
            sp_agg[gain_key] = prim_s[gain_key]
            sp_agg["monotonicity_max_drop"] = prim_s["monotonicity_max_drop"]
            if 4 in sorted_depths:
                sp_agg[ext4_key] = prim_s[ext4_key]
            if 8 in sorted_depths:
                sp_agg[ext8_key] = prim_s[ext8_key]
            if f"gap_vs_static_iso_param_R{max_r}" in prim_s:
                sp_agg[f"gap_vs_static_iso_param_R{max_r}"] = prim_s[f"gap_vs_static_iso_param_R{max_r}"]
            if "gap_vs_static_iso_flops" in prim_s:
                sp_agg["gap_vs_static_iso_flops"] = prim_s["gap_vs_static_iso_flops"]

            model_agg["splits"][sp] = sp_agg
        agg[model_name] = model_agg

    return agg


def run_probe(
    *,
    models: tuple[str, ...],
    seeds: tuple[int, ...],
    steps: int,
    eval_depths: tuple[int, ...],
    cfg: TrackBModelConfig,
    split_sizes: dict[str, int],
    data_seed: int,
    batch_size: int = 32,
    eval_batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    threads: int = 3,
    cache_dataset: str | Path | None = None,
    out_path: str | Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the complete Track B Round 2 probe across requested models and seeds and save JSON output."""
    torch.set_num_threads(max(1, int(threads)))
    device = torch.device("cpu")

    t_data = time.perf_counter()
    dataset = DepthStratifiedMaze.build_cached(
        grid_size=cfg.grid_size,
        seed=data_seed,
        split_sizes=split_sizes,
        depth_ranges=DEFAULT_DEPTH_RANGES,
        cache_path=cache_dataset,
    )
    data_sec = time.perf_counter() - t_data
    if not quiet:
        print(
            f"Loaded DepthStratifiedMaze(grid={cfg.grid_size}, seed={data_seed}) in {data_sec:.2f}s | "
            f"zero_leakage={dataset.audit_summary()['zero_leakage_verified']}",
            flush=True,
        )

    parity_audit = audit_track_b_parity(cfg, eval_depths=eval_depths)
    per_model_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in models}

    for seed in seeds:
        for model_name in models:
            run_rec = train_single_model(
                model_name,
                dataset,
                cfg=cfg,
                seed=seed,
                steps=steps,
                batch_size=batch_size,
                eval_batch_size=eval_batch_size,
                lr=lr,
                weight_decay=weight_decay,
                grad_clip=grad_clip,
                eval_depths=eval_depths,
                device=device,
                quiet=quiet,
            )
            per_model_runs[model_name].append(run_rec)

    aggregate = aggregate_probe_results(per_model_runs, eval_depths=eval_depths)

    payload: dict[str, Any] = {
        "experiment": "phase8_track_b_round2_b_pivot",
        "config": {
            "models": list(models),
            "seeds": [int(s) for s in seeds],
            "steps": int(steps),
            "batch_size": int(batch_size),
            "eval_batch_size": int(eval_batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "eval_depths": [int(r) for r in eval_depths],
            "threads": int(threads),
            "data_seed": int(data_seed),
            "split_sizes": dict(split_sizes),
            "model_config": {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()},
        },
        "dataset_audit": dataset.audit_summary(),
        "parity_audit": parity_audit,
        "per_seed": per_model_runs,
        "aggregate": aggregate,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not quiet:
            print(f"Saved Track B Round 2 probe JSON -> {out_p}", flush=True)

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 8 Track B Round 2 (B-Pivot) Depth-Stratified Maze Probe")
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help=f"Comma-separated model names or 'all'. Choices: {','.join(TRACK_B_MODELS)}",
    )
    parser.add_argument("--seeds", type=str, default="42,123,777", help="Comma-separated random seeds")
    parser.add_argument("--steps", type=int, default=1500, help="Training optimizer steps per model per seed")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=128, help="Evaluation batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate (AdamW + cosine schedule)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW matrix weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 clip norm")
    parser.add_argument(
        "--eval-depths",
        type=str,
        default="1,2,4,8,12,16,24",
        help="Comma-separated test-time depths R",
    )
    parser.add_argument("--grid-size", type=int, default=9, help="Maze grid side length H=W")
    parser.add_argument("--d-model", type=int, default=96, help="Transformer hidden width")
    parser.add_argument("--n-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--core-layers", type=int, default=2, help="Recurrent core Transformer layers")
    parser.add_argument("--n-train", type=int, default=4000, help="Number of train mazes (opt_len in [4, 10])")
    parser.add_argument("--n-val-id", type=int, default=500, help="Number of ID validation mazes (opt_len in [4, 10])")
    parser.add_argument("--n-ood-med", type=int, default=500, help="Number of OOD-Medium mazes (opt_len in [11, 15])")
    parser.add_argument("--n-ood-deep", type=int, default=500, help="Number of OOD-Deep mazes (opt_len in [16, 22])")
    parser.add_argument("--data-seed", type=int, default=202608, help="Deterministic maze dataset seed")
    parser.add_argument("--cache-dataset", type=str, default=None, help="Optional .npz cache path for dataset")
    parser.add_argument("--threads", type=int, default=3, help="CPU intra-op PyTorch thread count")
    parser.add_argument(
        "--out",
        type=str,
        default="results/phase8/track_b/b2_probe_3seed.json",
        help="Output JSON path (under results/phase8/track_b/)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.models.strip().lower() == "all":
        models = TRACK_B_MODELS
    else:
        models = tuple(m.strip() for m in args.models.split(",") if m.strip())
        for m in models:
            if m not in TRACK_B_MODELS:
                raise ValueError(f"Unknown model {m!r}; valid choices: {TRACK_B_MODELS}")

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    eval_depths = tuple(int(r.strip()) for r in args.eval_depths.split(",") if r.strip())
    cfg = TrackBModelConfig(
        grid_size=args.grid_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        core_layers=args.core_layers,
    )
    split_sizes = {
        "train": int(args.n_train),
        "val_id": int(args.n_val_id),
        "ood_med": int(args.n_ood_med),
        "ood_deep": int(args.n_ood_deep),
    }

    run_probe(
        models=models,
        seeds=seeds,
        steps=args.steps,
        eval_depths=eval_depths,
        cfg=cfg,
        split_sizes=split_sizes,
        data_seed=args.data_seed,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        threads=args.threads,
        cache_dataset=args.cache_dataset,
        out_path=args.out,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
