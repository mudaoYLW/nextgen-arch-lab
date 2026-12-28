"""Track B Math v3 (`B3-MathShowdown`) Probe Runner: 3 Surgical Solvers + Stage 3a Verifier Calibration.

Supports two pre-registered stages (`docs/22_phase8_preregistration.md` §7.1):
  1. `--stage solvers`:
     Trains & evaluates the 3 parameter-matched (`~222K` non-emb) surgical solver arms on the exact
     cached `DepthStratifiedMaze` (`9×9`, 5,500 D4-disjoint mazes):
       - `softmax_recall_loop`
       - `dual_semiring_recall_loop`
       - `ascpf_potential_flow`
     across `R in {1, 2, 4, 8, 12, 16, 24, 32, 64}` under zero-parameter modes (`final`, `min_delta`, `min_kl`),
     with built-in per-`(arm, seed)` sharding (`--shard-out`) and merging (`--merge-shards`).
  2. `--stage verifier_cal`:
     Trains `LocalRelationalEnergyVerifier` strictly on `train` (`L <= 10`) in three configurations:
       - `full_crisp_mu005` (`use_crisp_flips=True`, `mu=0.005`)
       - `ablation_no_crisp_flips` (`use_crisp_flips=False`, `mu=0.005`)
       - `ablation_mu_zero` (`use_crisp_flips=True`, `mu=0.0`)
     and audits on `ood_deep`: binary-draft `AUROC`, `within_maze_hamming_spearman_rho`,
     `within_maze_bce_spearman_rho` (including optional real solver rollout checkpoints via `--rollout-ckpts`),
     and disjoint-cycle parsimony separation `E(y* U C) - E(y*)`.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_b.benchmarks import (
    CELL_OPEN,
    CELL_WALL,
    DEFAULT_DEPTH_RANGES,
    DepthStratifiedMaze,
    MazeSplit,
    verify_maze_prediction,
)
from ruleshift.phase8.track_b.models import SELECTION_MODES
from ruleshift.phase8.track_b.models_v3 import (
    TRACK_B_V3_SOLVERS,
    BaseV3MazeSolver,
    LocalRelationalEnergyVerifier,
    TrackBV3Config,
    V3ForwardOutput,
    audit_v3_parity,
    build_v3_solver,
    generate_crisp_negatives,
    split_weight_decay_params,
)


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
    # Higher score = more likely positive => score = -energy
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


def _evaluate_predictions_batch(
    grids_np: np.ndarray,
    logits_t: torch.Tensor,
    masks_np: np.ndarray,
) -> tuple[int, int, int, np.ndarray]:
    with torch.no_grad():
        masks_t = torch.from_numpy(masks_np).to(device=logits_t.device, dtype=logits_t.dtype)
        cell_bce = F.binary_cross_entropy_with_logits(logits_t, masks_t, reduction="none")
        maze_bce_mean = cell_bce.mean(dim=(1, 2)).cpu().numpy()
        pred_masks = (logits_t > 0.0).cpu().numpy()
    exact = valid = opt = 0
    for i in range(len(grids_np)):
        em, vp, ol = verify_maze_prediction(grids_np[i], pred_masks[i], masks_np[i])
        exact += int(em)
        valid += int(vp)
        opt += int(ol)
    return exact, valid, opt, maze_bce_mean


@torch.no_grad()
def evaluate_v3_solver_on_split(
    model: BaseV3MazeSolver,
    split: MazeSplit,
    *,
    eval_depths: tuple[int, ...],
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Evaluate a v3 solver across all `eval_depths` under `final`, `min_delta`, and `min_kl` modes."""
    model.eval()
    n_total = len(split)
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    max_r = max(sorted_depths)
    modes = SELECTION_MODES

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
                "pot_energies": [],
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

        out = model(grid_t, num_steps=max_r, selection_mode="final", return_trace=True)
        assert isinstance(out, V3ForwardOutput)
        all_logits = out.all_logits
        step_deltas = out.step_deltas
        draft_kls = out.draft_kls
        h_norms = out.h_norms
        pot_e = out.potential_energies

        masks_exp = masks_t.unsqueeze(1).expand_as(all_logits)
        step_bce_np = F.binary_cross_entropy_with_logits(all_logits, masks_exp, reduction="none").mean(dim=(2, 3)).cpu().numpy()
        deltas_np = step_deltas.cpu().numpy()
        kls_np = draft_kls.cpu().numpy()
        h_norms_np = h_norms.cpu().numpy()
        pot_e_np = pot_e.cpu().numpy() if pot_e is not None else None

        bsz = len(grids_np)
        batch_idx = torch.arange(bsz, device=device)
        row_np = np.arange(bsz)

        for r in sorted_depths:
            # 1) final
            em, vp, ol, bce_m = _evaluate_predictions_batch(grids_np, all_logits[:, r - 1], masks_np)
            rec_f = accum["final"][r]
            rec_f["exact"] += em
            rec_f["valid"] += vp
            rec_f["opt"] += ol
            rec_f["bce"].append(bce_m)
            rec_f["deltas"].append(deltas_np[:, r - 1])
            rec_f["h_norms"].append(h_norms_np[:, r - 1])
            if pot_e_np is not None:
                rec_f["pot_energies"].append(pot_e_np[:, r - 1])
            if r >= 2:
                rec_f["kls"].append(kls_np[:, r - 1])
                rec_f["prefix_deltas_2d"].append(deltas_np[:, :r])
                rec_f["prefix_bce_2d"].append(step_bce_np[:, :r])
            if r >= 3:
                rec_f["prefix_kls_2d"].append(kls_np[:, 1:r])

            # 2) min_delta
            idx_d = torch.zeros((bsz,), device=device, dtype=torch.long) if r == 1 else step_deltas[:, 1:r].argmin(dim=1) + 1
            em_d, vp_d, ol_d, bce_d = _evaluate_predictions_batch(grids_np, all_logits[batch_idx, idx_d], masks_np)
            rec_d = accum["min_delta"][r]
            idx_d_np = idx_d.cpu().numpy()
            rec_d["exact"] += em_d
            rec_d["valid"] += vp_d
            rec_d["opt"] += ol_d
            rec_d["bce"].append(bce_d)
            rec_d["deltas"].append(deltas_np[row_np, idx_d_np])
            rec_d["h_norms"].append(h_norms_np[row_np, idx_d_np])
            rec_d["selected_steps"].append((idx_d_np + 1).astype(np.float64))
            if pot_e_np is not None:
                rec_d["pot_energies"].append(pot_e_np[row_np, idx_d_np])
            if r >= 2:
                rec_d["kls"].append(kls_np[row_np, idx_d_np])
                rec_d["prefix_deltas_2d"].append(deltas_np[:, :r])
                rec_d["prefix_bce_2d"].append(step_bce_np[:, :r])
            if r >= 3:
                rec_d["prefix_kls_2d"].append(kls_np[:, 1:r])

            # 3) min_kl
            idx_k = torch.zeros((bsz,), device=device, dtype=torch.long) if r == 1 else draft_kls[:, 1:r].argmin(dim=1) + 1
            em_k, vp_k, ol_k, bce_k = _evaluate_predictions_batch(grids_np, all_logits[batch_idx, idx_k], masks_np)
            rec_k = accum["min_kl"][r]
            idx_k_np = idx_k.cpu().numpy()
            rec_k["exact"] += em_k
            rec_k["valid"] += vp_k
            rec_k["opt"] += ol_k
            rec_k["bce"].append(bce_k)
            rec_k["deltas"].append(deltas_np[row_np, idx_k_np])
            rec_k["h_norms"].append(h_norms_np[row_np, idx_k_np])
            rec_k["selected_steps"].append((idx_k_np + 1).astype(np.float64))
            if pot_e_np is not None:
                rec_k["pot_energies"].append(pot_e_np[row_np, idx_k_np])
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
            if rec["pot_energies"]:
                entry["mean_potential_energy"] = float(np.concatenate(rec["pot_energies"]).mean())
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
    return {"modes": out_modes}


def _compute_v3_scaling_summary(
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
    if 32 in sorted_depths:
        em_32 = float(mode_map["32"]["exact_match"])
        summary["exact_match_R32"] = em_32
        summary[f"scaling_gain_R{min_r}_to_R32"] = em_32 - em_seq[0]
        if 8 in sorted_depths:
            summary["extrapolation_delta_R8_to_R32"] = em_32 - float(mode_map["8"]["exact_match"])
    if 8 in sorted_depths:
        summary[f"extrapolation_delta_R8_to_R{max_r}"] = em_seq[-1] - float(mode_map["8"]["exact_match"])
    return summary


def train_single_v3_solver(
    arm_name: str,
    dataset: DepthStratifiedMaze,
    *,
    cfg: TrackBV3Config,
    seed: int,
    steps: int,
    total_steps: int | None = None,
    stop_at_step: int | None = None,
    resume_ckpt: str | Path | None = None,
    save_resume_ckpt: str | Path | None = None,
    skip_eval: bool = False,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    eval_depths: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 64),
    save_ckpt_dir: str | Path | None = None,
    device: torch.device = torch.device("cpu"),
    quiet: bool = False,
    return_model: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], BaseV3MazeSolver]:
    """Train one Track B Math v3 solver with bit-exact segmented checkpoint resume support."""
    t_max = int(steps) if total_steps is None else int(total_steps)
    target_step = t_max if stop_at_step is None else int(stop_at_step)
    if t_max < 1:
        raise ValueError(f"total_steps must be >= 1, got {t_max}")
    if target_step < 0 or target_step > t_max:
        raise ValueError(f"stop_at_step={target_step} must lie in [0, total_steps={t_max}]")

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_v3_solver(arm_name, cfg).to(device)
    param_groups = split_weight_decay_params(model, weight_decay=weight_decay)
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
        warmup = max(1, min(100, t_max // 10))
        resume_payload = {
            "arm": arm_name,
            "seed": int(seed),
            "step": int(completed_step),
            "total_steps": int(t_max),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": {
                "step": int(completed_step),
                "total_steps": int(t_max),
                "base_lr": float(lr),
                "warmup": int(warmup),
                "min_ratio": 0.05,
            },
            "torch_rng_state": torch.get_rng_state(),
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
        cfile = cdir / f"{arm_name}_s{seed}.pt"
        torch.save({"arm": arm_name, "seed": seed, "step": completed_step, "state_dict": model.state_dict()}, cfile)
        ckpt_path = str(cfile)

    eval_results: dict[str, Any] = {}
    scaling_summary: dict[str, Any] = {}
    eval_sec = 0.0
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))

    if not skip_eval:
        eval_t0 = time.perf_counter()
        for split_name in ("val_id", "ood_med", "ood_deep"):
            if split_name in dataset.splits:
                eval_results[split_name] = evaluate_v3_solver_on_split(
                    model,
                    dataset.splits[split_name],
                    eval_depths=eval_depths,
                    batch_size=eval_batch_size,
                    device=device,
                )
        eval_sec = time.perf_counter() - eval_t0

        for split_name, res in eval_results.items():
            by_mode = {
                mode: _compute_v3_scaling_summary(mode_map, sorted_depths)
                for mode, mode_map in res["modes"].items()
            }
            scaling_summary[split_name] = {
                "primary_mode": "final",
                **by_mode["final"],
                "by_mode": by_mode,
            }

    if not quiet:
        if eval_results:
            r_hi = 32 if 32 in sorted_depths else sorted_depths[-1]
            vi = eval_results["val_id"]["modes"]["final"][str(r_hi)]["exact_match"] if "val_id" in eval_results else 0.0
            od = eval_results["ood_deep"]["modes"]["final"][str(r_hi)]["exact_match"] if "ood_deep" in eval_results else 0.0
            print(
                f"[seed={seed}] {arm_name:25s} | step={completed_step}/{t_max} | "
                f"train={train_sec:.1f}s (seg={seg_train_sec:.1f}s) eval={eval_sec:.1f}s | "
                f"loss={loss_history[-1] if loss_history else 0.0:.4f} | val_id@R{r_hi}={vi:.3f} ood_deep@R{r_hi}={od:.3f}",
                flush=True,
            )
        else:
            print(
                f"[seed={seed}] {arm_name:25s} | step={completed_step}/{t_max} | "
                f"train={train_sec:.1f}s (seg={seg_train_sec:.1f}s) [skip_eval] | "
                f"loss={loss_history[-1] if loss_history else 0.0:.4f}",
                flush=True,
            )

    rec = {
        "arm": arm_name,
        "seed": int(seed),
        "step": int(completed_step),
        "total_steps": int(t_max),
        "params": model.param_summary(),
        "train_seconds": round(train_sec, 3),
        "eval_seconds": round(eval_sec, 3),
        "final_train_loss": loss_history[-1] if loss_history else None,
        "final_train_stats": last_stats,
        "checkpoint_path": ckpt_path,
        "eval": eval_results,
        "scaling_summary": scaling_summary,
    }
    if return_model:
        return rec, model
    return rec


def aggregate_v3_results(
    per_arm_runs: dict[str, list[dict[str, Any]]],
    *,
    eval_depths: tuple[int, ...],
) -> dict[str, Any]:
    sorted_depths = tuple(sorted(set(int(r) for r in eval_depths)))
    splits = ("val_id", "ood_med", "ood_deep")
    agg: dict[str, Any] = {}

    for arm_name, runs in per_arm_runs.items():
        if not runs:
            continue
        modes = tuple(runs[0]["eval"][splits[0]]["modes"].keys()) if splits[0] in runs[0]["eval"] else SELECTION_MODES
        arm_agg: dict[str, Any] = {
            "num_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
            "params": runs[0]["params"],
            "train_seconds": _agg_mean_std([float(r["train_seconds"]) for r in runs]),
            "eval_seconds": _agg_mean_std([float(r["eval_seconds"]) for r in runs]),
            "splits": {},
        }
        for sp in splits:
            if sp not in runs[0]["eval"]:
                continue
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
# Stage 3a: LocalRelationalEnergyVerifier Calibration & Disjoint-Cycle Audit
# ---------------------------------------------------------------------------


def _has_filled_2x2(mask: np.ndarray) -> bool:
    """Return True iff binary mask `(H, W)` contains any filled 2×2 square of 1s."""
    h, w = mask.shape
    if h < 2 or w < 2:
        return False
    sub = mask[:-1, :-1] + mask[:-1, 1:] + mask[1:, :-1] + mask[1:, 1:]
    return bool(np.any(sub == 4))


def _find_disjoint_open_cycle(grid: np.ndarray, true_mask: np.ndarray) -> np.ndarray | None:
    """Find a locally valid chordless 4-neighbor cycle in `open_cells \\ dilate_3x3(true_mask)`.

    Excludes the full 3×3 dilation of `true_mask` (so the cycle never touches `true_mask`
    orthogonally or diagonally) and rejects any cycle containing a filled 2×2 open square
    (which would be locally detectable even at `mu = 0`).
    """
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
        nbrs = [(ri + dr, ci + dc) for dr, dc in dirs if 0 <= ri + dr < h and 0 <= ci + dc < w and avail[ri + dr, ci + dc]]
        adj[(ri, ci)] = nbrs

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


def _synthetic_disjoint_cycle_probe(grid_size: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a clean `grid_size x grid_size` maze containing BOTH a valid shortest path AND a disjoint 8-cell hollow cycle."""
    g = np.full((grid_size, grid_size), CELL_WALL, dtype=np.uint8)
    g[1, 1:6] = CELL_OPEN
    g[1, 1] = 2  # CELL_START
    g[1, 5] = 3  # CELL_GOAL
    y_star = np.zeros((grid_size, grid_size), dtype=np.uint8)
    y_star[1, 1:6] = 1

    # Rows 4..6, cols 2..4: disjoint 8-cell hollow cycle strictly separated from y_star (>= 2 rows away)
    cyc = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for r in range(4, 7):
        for c in range(2, 5):
            if not (r == 5 and c == 3):
                g[r, c] = CELL_OPEN
                cyc[r, c] = 1
    return g, y_star, cyc


@torch.no_grad()
def evaluate_verifier_calibration(
    verifier: LocalRelationalEnergyVerifier,
    split: MazeSplit,
    *,
    seed: int,
    batch_size: int = 128,
    rollout_models: list[tuple[str, BaseV3MazeSolver]] | None = None,
    rollout_steps: int = 16,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Evaluate Stage 3a verifier on `split` across BOTH synthetic crisp defects AND full-split solver rollouts."""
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

        e_pos = verifier(y_t, grid_t).energy.cpu().numpy()  # [B]
        pos_energies_all.append(e_pos)

        gen = generate_crisp_negatives(y_t, rng=eval_rng, flip_ks=(1, 2, 4, 8), use_crisp_flips=True)
        step_e: list[np.ndarray] = [e_pos]
        step_h: list[np.ndarray] = [np.zeros_like(e_pos)]
        for y_neg in gen["negatives"]:
            e_neg = verifier(y_neg, grid_t).energy.cpu().numpy()
            ham = torch.abs(y_neg - y_t).sum(dim=(1, 2)).cpu().numpy()
            step_e.append(e_neg)
            step_h.append(ham)
            valid_mask = ham > 0.5
            if np.any(valid_mask):
                syn_neg_energies_all.append(e_neg[valid_mask])
        traj_energies_all.append(np.stack(step_e, axis=1))
        traj_hammings_all.append(np.stack(step_h, axis=1))

        for i in range(len(grids_np)):
            cyc = _find_disjoint_open_cycle(grids_np[i], masks_np[i])
            if cyc is not None:
                y_union = np.clip(masks_np[i] + cyc, 0, 1).astype(np.float32)
                g_one = torch.from_numpy(grids_np[i : i + 1]).to(device=device, dtype=torch.long)
                e_u = verifier(torch.from_numpy(y_union[None]).to(device=device), g_one).energy.item()
                cycle_deltas.append(float(e_u - e_pos[i]))

    pos_arr = np.concatenate(pos_energies_all)
    syn_neg_arr = np.concatenate(syn_neg_energies_all) if syn_neg_energies_all else np.empty(0, dtype=np.float64)
    syn_auroc = compute_energy_auroc(pos_arr, syn_neg_arr) if syn_neg_arr.size > 0 else None

    traj_e = np.concatenate(traj_energies_all, axis=0)
    traj_h = np.concatenate(traj_hammings_all, axis=0)
    syn_ham_rho, syn_ham_frac = _within_maze_step_spearman(traj_e, traj_h)

    g_syn, y_syn, cyc_syn = _synthetic_disjoint_cycle_probe(verifier.cfg.grid_size)
    g_syn_t = torch.from_numpy(g_syn[None]).to(device=device, dtype=torch.long)
    e_syn_pos = float(verifier(torch.from_numpy(y_syn[None].astype(np.float32)).to(device=device), g_syn_t).energy.item())
    e_syn_cyc = float(
        verifier(torch.from_numpy((y_syn + cyc_syn)[None].astype(np.float32)).to(device=device), g_syn_t).energy.item()
    )

    result: dict[str, Any] = {
        "synthetic_crisp_auroc": syn_auroc,
        "synthetic_within_maze_hamming_spearman_rho": syn_ham_rho,
        "synthetic_within_maze_hamming_nonconst_frac": syn_ham_frac,
        "pos_energy_mean": float(pos_arr.mean()),
        "synthetic_neg_energy_mean": float(syn_neg_arr.mean()) if syn_neg_arr.size > 0 else None,
        "parsimony_expected_8cell": float(8.0 * verifier.mu),
        "synthetic_disjoint_cycle_delta": float(e_syn_cyc - e_syn_pos),
        "natural_disjoint_cycle_count": len(cycle_deltas),
        "natural_disjoint_cycle_delta_mean": float(np.mean(cycle_deltas)) if cycle_deltas else None,
    }

    # Full-split solver rollout calibration (ALL n_total mazes, matching pos_arr index-for-index!)
    if rollout_models:
        r_steps = max(2, int(rollout_steps))
        all_bin_neg_e: list[np.ndarray] = []
        all_soft_neg_e: list[np.ndarray] = []
        all_bin_e_trajs: list[np.ndarray] = []
        all_soft_e_trajs: list[np.ndarray] = []
        all_ham_trajs: list[np.ndarray] = []
        all_bce_trajs: list[np.ndarray] = []
        per_solver_metrics: dict[str, Any] = {}

        for solver_key, sm in rollout_models:
            sm.eval()
            s_bin_neg: list[np.ndarray] = []
            s_soft_neg: list[np.ndarray] = []
            s_bin_trajs: list[np.ndarray] = []
            s_soft_trajs: list[np.ndarray] = []
            s_ham_trajs: list[np.ndarray] = []
            s_bce_trajs: list[np.ndarray] = []

            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                grid_t = torch.from_numpy(split.grids[start:end]).to(device=device, dtype=torch.long)
                y_t = torch.from_numpy(split.masks[start:end]).to(device=device, dtype=torch.float32)
                out = sm(grid_t, num_steps=r_steps, selection_mode="final", return_trace=True)
                assert isinstance(out, V3ForwardOutput)
                bsz = end - start
                eb_seq = np.empty((bsz, r_steps), dtype=np.float64)
                es_seq = np.empty((bsz, r_steps), dtype=np.float64)
                h_seq = np.empty((bsz, r_steps), dtype=np.float64)
                b_seq = np.empty((bsz, r_steps), dtype=np.float64)
                for step_i in range(r_steps):
                    logits_i = out.all_logits[:, step_i]
                    probs_i = torch.sigmoid(logits_i)
                    bin_i = (logits_i > 0.0).to(dtype=torch.float32)
                    e_bin = verifier(bin_i, grid_t).energy.cpu().numpy()
                    e_soft = verifier(probs_i, grid_t).energy.cpu().numpy()
                    ham_i = torch.abs(bin_i - y_t).sum(dim=(1, 2)).cpu().numpy()
                    bce_i = F.binary_cross_entropy_with_logits(logits_i, y_t, reduction="none").mean(dim=(1, 2)).cpu().numpy()
                    eb_seq[:, step_i] = e_bin
                    es_seq[:, step_i] = e_soft
                    h_seq[:, step_i] = ham_i
                    b_seq[:, step_i] = bce_i
                    wrong = ham_i > 0.5
                    if np.any(wrong):
                        s_bin_neg.append(e_bin[wrong])
                        s_soft_neg.append(e_soft[wrong])

                s_bin_trajs.append(eb_seq)
                s_soft_trajs.append(es_seq)
                s_ham_trajs.append(h_seq)
                s_bce_trajs.append(b_seq)

            sb_arr = np.concatenate(s_bin_trajs, axis=0)
            ss_arr = np.concatenate(s_soft_trajs, axis=0)
            sh_arr = np.concatenate(s_ham_trajs, axis=0)
            sbce_arr = np.concatenate(s_bce_trajs, axis=0)
            sb_neg = np.concatenate(s_bin_neg) if s_bin_neg else np.empty(0, dtype=np.float64)
            ss_neg = np.concatenate(s_soft_neg) if s_soft_neg else np.empty(0, dtype=np.float64)

            s_ham_rho, s_ham_frac = _within_maze_step_spearman(sb_arr, sh_arr)
            s_bce_rho, s_bce_frac = _within_maze_step_spearman(ss_arr, sbce_arr)
            per_solver_metrics[solver_key] = {
                "evaluated_mazes": n_total,
                "wrong_draft_count": int(sb_neg.size),
                "rollout_binary_auroc": compute_energy_auroc(pos_arr, sb_neg) if sb_neg.size > 0 else None,
                "rollout_within_maze_hamming_spearman_rho": s_ham_rho,
                "rollout_within_maze_hamming_nonconst_frac": s_ham_frac,
                "rollout_soft_auroc": compute_energy_auroc(pos_arr, ss_neg) if ss_neg.size > 0 else None,
                "rollout_soft_within_maze_bce_spearman_rho": s_bce_rho,
                "rollout_soft_within_maze_bce_nonconst_frac": s_bce_frac,
            }

            if sb_neg.size > 0:
                all_bin_neg_e.append(sb_neg)
            if ss_neg.size > 0:
                all_soft_neg_e.append(ss_neg)
            all_bin_e_trajs.append(sb_arr)
            all_soft_e_trajs.append(ss_arr)
            all_ham_trajs.append(sh_arr)
            all_bce_trajs.append(sbce_arr)

        re_bin = np.concatenate(all_bin_e_trajs, axis=0)
        re_soft = np.concatenate(all_soft_e_trajs, axis=0)
        rh_arr = np.concatenate(all_ham_trajs, axis=0)
        rb_arr = np.concatenate(all_bce_trajs, axis=0)
        r_ham_rho, r_ham_frac = _within_maze_step_spearman(re_bin, rh_arr)
        r_bce_rho, r_bce_frac = _within_maze_step_spearman(re_soft, rb_arr)

        pooled_bin_neg = np.concatenate(all_bin_neg_e) if all_bin_neg_e else np.empty(0, dtype=np.float64)
        pooled_soft_neg = np.concatenate(all_soft_neg_e) if all_soft_neg_e else np.empty(0, dtype=np.float64)

        result["rollout_evaluated_mazes_per_solver"] = n_total
        result["rollout_binary_auroc"] = (
            compute_energy_auroc(pos_arr, pooled_bin_neg) if pooled_bin_neg.size > 0 else None
        )
        result["rollout_within_maze_hamming_spearman_rho"] = r_ham_rho
        result["rollout_within_maze_hamming_nonconst_frac"] = r_ham_frac
        result["rollout_soft_auroc"] = (
            compute_energy_auroc(pos_arr, pooled_soft_neg) if pooled_soft_neg.size > 0 else None
        )
        result["rollout_soft_within_maze_bce_spearman_rho"] = r_bce_rho
        result["rollout_soft_within_maze_bce_nonconst_frac"] = r_bce_frac
        result["rollout_by_solver"] = per_solver_metrics

    return result


def train_and_eval_verifier_stage3a(
    dataset: DepthStratifiedMaze,
    *,
    cfg: TrackBV3Config,
    seeds: tuple[int, ...],
    steps: int = 800,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 0.01,
    rollout_ckpts: list[str] | None = None,
    in_memory_rollout_models: list[tuple[str, BaseV3MazeSolver]] | None = None,
    rollout_steps: int = 16,
    device: torch.device = torch.device("cpu"),
    quiet: bool = False,
) -> dict[str, Any]:
    """Run Stage 3a verifier calibration (full crisp vs no-crisp-flips ablation vs mu=0 parsimony ablation)."""
    rollout_models: list[tuple[str, BaseV3MazeSolver]] = []
    if in_memory_rollout_models:
        rollout_models.extend(in_memory_rollout_models)
    if rollout_ckpts:
        for p_str in rollout_ckpts:
            ckpt = torch.load(p_str, map_location=device, weights_only=True)
            arm = str(ckpt["arm"])
            s_id = int(ckpt.get("seed", 0))
            sm = build_v3_solver(arm, cfg).to(device)
            sm.load_state_dict(ckpt["state_dict"])
            sm.eval()
            rollout_models.append((f"{arm}_s{s_id}", sm))

    variants = (
        ("full_crisp_mu005", True, cfg.verifier_mu),
        ("ablation_no_crisp_flips", False, cfg.verifier_mu),
        ("ablation_mu_zero", True, 0.0),
    )
    train_split = dataset.splits["train"]
    n_train = len(train_split)
    per_variant: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variants}

    for seed in seeds:
        for v_name, use_crisp, mu_val in variants:
            torch.manual_seed(seed)
            np.random.seed(seed)
            verifier = LocalRelationalEnergyVerifier(cfg, mu=mu_val).to(device)
            opt = torch.optim.AdamW(split_weight_decay_params(verifier, weight_decay=weight_decay), lr=lr, betas=(0.9, 0.95))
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

                opt.zero_grad(set_to_none=True)
                loss, stats = verifier.compute_verifier_loss(
                    mask_t, grid_t, rng=neg_rng, use_crisp_flips=use_crisp
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                opt.step()
                last_stats = stats
            train_sec = time.perf_counter() - t0

            eval_splits = {}
            for sp_name in ("val_id", "ood_med", "ood_deep"):
                if sp_name in dataset.splits:
                    eval_splits[sp_name] = evaluate_verifier_calibration(
                        verifier,
                        dataset.splits[sp_name],
                        seed=seed,
                        rollout_models=rollout_models if rollout_models else None,
                        rollout_steps=rollout_steps,
                        device=device,
                    )

            if not quiet:
                od = eval_splits.get("ood_deep", {})
                rb_auroc = od.get("rollout_binary_auroc")
                rb_str = f"{rb_auroc:.4f}" if isinstance(rb_auroc, float) else "N/A"
                print(
                    f"[seed={seed}] {v_name:24s} | train={train_sec:.1f}s | "
                    f"ood_deep syn_AUROC={od.get('synthetic_crisp_auroc', 0.0):.4f} "
                    f"roll_bin_AUROC={rb_str} "
                    f"pos_E={od.get('pos_energy_mean', 0.0):.4f} "
                    f"cyc_delta={od.get('synthetic_disjoint_cycle_delta', 0.0):+.4f} "
                    f"(mu*8={8.0 * mu_val:.4f})",
                    flush=True,
                )

            per_variant[v_name].append(
                {
                    "variant": v_name,
                    "seed": int(seed),
                    "use_crisp_flips": bool(use_crisp),
                    "mu": float(mu_val),
                    "params": verifier.count_params(),
                    "train_seconds": round(train_sec, 3),
                    "final_train_stats": last_stats,
                    "eval": eval_splits,
                }
            )

    aggregate: dict[str, Any] = {}
    for v_name, runs in per_variant.items():
        v_agg: dict[str, Any] = {
            "num_seeds": len(runs),
            "params": runs[0]["params"],
            "splits": {},
        }
        for sp_name in ("val_id", "ood_med", "ood_deep"):
            if sp_name not in runs[0]["eval"]:
                continue
            sp_agg: dict[str, Any] = {}
            all_keys = list(runs[0]["eval"][sp_name].keys())
            for k in all_keys:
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
        "per_seed": per_variant,
        "aggregate": aggregate,
    }


def merge_solver_shards(shard_specs: list[str], *, eval_depths: tuple[int, ...]) -> dict[str, Any]:
    """Merge per-(arm, seed) shard JSON files cleanly with strict duplicate & hyperparam parity guards."""
    paths: list[Path] = []
    for spec in shard_specs:
        expanded = sorted(glob.glob(spec))
        if expanded:
            paths.extend(Path(p) for p in expanded)
        else:
            paths.append(Path(spec))
    if not paths:
        raise ValueError("No shard files matched --merge-shards")

    parity_config_keys = ("steps", "total_steps", "batch_size", "lr", "weight_decay", "grad_clip", "eval_depths")
    ref: dict[str, Any] | None = None
    per_arm: dict[str, list[dict[str, Any]]] = {}
    all_seeds: set[int] = set()
    seen_pairs: set[tuple[str, int]] = set()

    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        if ref is None:
            ref = d
        else:
            if d["dataset_audit"] != ref["dataset_audit"]:
                raise ValueError(f"dataset_audit mismatch in {p}")
            if d["parity_audit"] != ref["parity_audit"]:
                raise ValueError(f"parity_audit mismatch in {p}")
            if d["config"]["model_config"] != ref["config"]["model_config"]:
                raise ValueError(f"model_config mismatch in {p}")
            for ck in parity_config_keys:
                if d["config"].get(ck) != ref["config"].get(ck):
                    raise ValueError(
                        f"Hyperparameter mismatch on {ck!r} in {p}: "
                        f"{d['config'].get(ck)!r} != {ref['config'].get(ck)!r}"
                    )

        for arm, runs in d["per_seed"].items():
            for r in runs:
                if not r.get("eval"):
                    raise ValueError(f"Shard {p} contains an unevaluated (--skip-eval) run for {(arm, r['seed'])}")
                if "step" in r and "total_steps" in r and int(r["step"]) != int(r["total_steps"]):
                    raise ValueError(
                        f"Shard {p} is incomplete ({r['step']}/{r['total_steps']} steps) for {(arm, r['seed'])}"
                    )
                pair = (str(arm), int(r["seed"]))
                if pair in seen_pairs:
                    raise ValueError(f"Duplicate (arm, seed) pair {pair} encountered while merging {p}")
                seen_pairs.add(pair)
                per_arm.setdefault(arm, []).append(r)
                all_seeds.add(int(r["seed"]))

    assert ref is not None
    if list(eval_depths) != list(ref["config"]["eval_depths"]):
        raise ValueError(
            f"Requested eval_depths={list(eval_depths)} does not match shard eval_depths={ref['config']['eval_depths']}"
        )

    for arm in per_arm:
        per_arm[arm].sort(key=lambda r: int(r["seed"]))

    ordered_arms = [a for a in TRACK_B_V3_SOLVERS if a in per_arm] + [a for a in per_arm if a not in TRACK_B_V3_SOLVERS]
    per_arm_ordered = {a: per_arm[a] for a in ordered_arms}
    aggregate = aggregate_v3_results(per_arm_ordered, eval_depths=eval_depths)
    cfg = dict(ref["config"])
    cfg["arms"] = ordered_arms
    cfg["seeds"] = sorted(all_seeds)
    cfg["eval_depths"] = list(eval_depths)

    return {
        "experiment": "phase8_track_b_math_v3_showdown",
        "stage": "solvers",
        "config": cfg,
        "dataset_audit": ref["dataset_audit"],
        "parity_audit": ref["parity_audit"],
        "per_seed": per_arm_ordered,
        "aggregate": aggregate,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 8 Track B Math v3 (B3-MathShowdown) Probe Runner")
    parser.add_argument(
        "--stage",
        type=str,
        default="solvers",
        choices=("solvers", "verifier_cal", "both"),
        help="Execution stage: 'solvers', 'verifier_cal', or 'both'",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="all",
        help=f"Comma-separated v3 solver arms or 'all'. Choices: {','.join(TRACK_B_V3_SOLVERS)}",
    )
    parser.add_argument("--seeds", type=str, default="42,123,777", help="Comma-separated random seeds")
    parser.add_argument("--steps", type=int, default=1200, help="Default solver training steps per arm per seed")
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Total cosine-schedule horizon T_max (defaults to --steps)",
    )
    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
        help="Stop cleanly after reaching this optimizer step (defaults to --total-steps)",
    )
    parser.add_argument("--resume-ckpt", type=str, default=None, help="Bit-exact segmented resume checkpoint path")
    parser.add_argument("--save-resume-ckpt", type=str, default=None, help="Path to write full resume checkpoint")
    parser.add_argument("--skip-eval", action="store_true", help="Skip eval_depths evaluation on intermediate segments")
    parser.add_argument("--verifier-steps", type=int, default=800, help="Verifier training steps (Stage 3a)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Evaluation batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Solver peak learning rate")
    parser.add_argument("--verifier-lr", type=float, default=2.0e-3, help="Verifier peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW matrix weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 clip norm")
    parser.add_argument("--eval-depths", type=str, default="1,2,4,8,12,16,24,32,64", help="Test-time depths R")
    parser.add_argument("--grid-size", type=int, default=9, help="Maze grid side length")
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-val-id", type=int, default=500)
    parser.add_argument("--n-ood-med", type=int, default=500)
    parser.add_argument("--n-ood-deep", type=int, default=500)
    parser.add_argument("--data-seed", type=int, default=202608)
    parser.add_argument("--cache-dataset", type=str, default="/tmp/phase8_maze_9x9_cache.npz")
    parser.add_argument("--save-ckpt-dir", type=str, default=None, help="Optional dir for final solver checkpoints")
    parser.add_argument("--rollout-ckpts", type=str, default=None, help="Comma-separated solver .pt paths for Stage 3a")
    parser.add_argument("--shard-out", type=str, default=None, help="Optional shard output JSON path")
    parser.add_argument("--merge-shards", type=str, default=None, help="Comma-separated shard paths/globs to merge")
    parser.add_argument("--threads", type=int, default=3, help="PyTorch CPU intra-op threads")
    parser.add_argument("--out", type=str, default="results/phase8/track_b/b3_probe_3seed.json")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test (all 3 solvers + Stage 3a verifier)")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(max(1, int(args.threads)))
    device = torch.device("cpu")

    eval_depths = tuple(int(r.strip()) for r in args.eval_depths.split(",") if r.strip())

    # Merge-only path
    if args.merge_shards is not None:
        specs = [s.strip() for s in args.merge_shards.split(",") if s.strip()]
        merged = merge_solver_shards(specs, eval_depths=eval_depths)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Merged v3 shards -> {out_p}", flush=True)
        return

    cfg = TrackBV3Config(grid_size=args.grid_size)

    if args.smoke:
        stage = "both"
        arms = TRACK_B_V3_SOLVERS
        seeds = (42,)
        total_steps = 2
        stop_at_step = 2
        v_steps = 4
        eval_depths = (1, 2, 4, 8)
        split_sizes = {"train": 35, "val_id": 14, "ood_med": 10, "ood_deep": 14}
        cache_path = None
        batch_size = 8
        eval_batch_size = 16
        skip_eval = False
    else:
        stage = args.stage
        arms = (
            TRACK_B_V3_SOLVERS
            if args.arms.strip().lower() == "all"
            else tuple(a.strip() for a in args.arms.split(",") if a.strip())
        )
        for a in arms:
            if a not in TRACK_B_V3_SOLVERS:
                raise ValueError(f"Unknown arm {a!r}; choices: {TRACK_B_V3_SOLVERS}")
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        total_steps = int(args.steps) if args.total_steps is None else int(args.total_steps)
        stop_at_step = total_steps if args.stop_at_step is None else int(args.stop_at_step)
        v_steps = int(args.verifier_steps)
        split_sizes = {
            "train": int(args.n_train),
            "val_id": int(args.n_val_id),
            "ood_med": int(args.n_ood_med),
            "ood_deep": int(args.n_ood_deep),
        }
        cache_path = args.cache_dataset
        batch_size = int(args.batch_size)
        eval_batch_size = int(args.eval_batch_size)
        skip_eval = bool(args.skip_eval)

    if (args.resume_ckpt is not None or args.save_resume_ckpt is not None) and (len(arms) * len(seeds) != 1):
        raise ValueError("--resume-ckpt / --save-resume-ckpt requires a single (arm, seed) invocation")

    dataset = DepthStratifiedMaze.build_cached(
        grid_size=cfg.grid_size,
        seed=args.data_seed,
        split_sizes=split_sizes,
        depth_ranges=DEFAULT_DEPTH_RANGES,
        cache_path=cache_path,
    )
    parity_audit = audit_v3_parity(cfg, eval_depths=eval_depths)

    payload: dict[str, Any] = {
        "experiment": "phase8_track_b_math_v3_showdown",
        "stage": stage,
        "config": {
            "arms": list(arms),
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
            "threads": int(args.threads),
            "data_seed": int(args.data_seed),
            "split_sizes": split_sizes,
            "model_config": {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()},
        },
        "dataset_audit": dataset.audit_summary(),
        "parity_audit": parity_audit,
    }

    trained_rollout_models: list[tuple[str, BaseV3MazeSolver]] = []
    if stage in ("solvers", "both"):
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        want_models = stage == "both"
        for seed in seeds:
            for arm in arms:
                out_train = train_single_v3_solver(
                    arm,
                    dataset,
                    cfg=cfg,
                    seed=seed,
                    steps=total_steps,
                    total_steps=total_steps,
                    stop_at_step=stop_at_step,
                    resume_ckpt=args.resume_ckpt,
                    save_resume_ckpt=args.save_resume_ckpt,
                    skip_eval=skip_eval,
                    batch_size=batch_size,
                    eval_batch_size=eval_batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    grad_clip=args.grad_clip,
                    eval_depths=eval_depths,
                    save_ckpt_dir=args.save_ckpt_dir,
                    device=device,
                    quiet=args.quiet,
                    return_model=want_models,
                )
                if want_models:
                    rec, trained_m = out_train  # type: ignore[misc]
                    trained_rollout_models.append((f"{arm}_s{seed}", trained_m))
                else:
                    rec = out_train  # type: ignore[assignment]
                per_arm[arm].append(rec)
        payload["per_seed"] = per_arm
        if not skip_eval:
            payload["aggregate"] = aggregate_v3_results(per_arm, eval_depths=eval_depths)

    if stage in ("verifier_cal", "both"):
        ckpts = [p.strip() for p in args.rollout_ckpts.split(",") if p.strip()] if args.rollout_ckpts else None
        r_steps = min(16, max(eval_depths)) if args.smoke else 16
        payload["verifier_cal"] = train_and_eval_verifier_stage3a(
            dataset,
            cfg=cfg,
            seeds=seeds,
            steps=v_steps,
            batch_size=batch_size,
            lr=args.verifier_lr,
            weight_decay=args.weight_decay,
            rollout_ckpts=ckpts,
            in_memory_rollout_models=trained_rollout_models if trained_rollout_models else None,
            rollout_steps=r_steps,
            device=device,
            quiet=args.quiet,
        )

    # Avoid writing unevaluated intermediate segment JSON to default final --out unless explicitly requested
    is_intermediate_skip = (
        skip_eval
        and args.shard_out is None
        and args.save_resume_ckpt is not None
        and args.out == "results/phase8/track_b/b3_probe_3seed.json"
    )
    if not is_intermediate_skip:
        out_target = args.shard_out if args.shard_out is not None else args.out
        out_p = Path(out_target)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"Saved Track B Math v3 JSON -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
