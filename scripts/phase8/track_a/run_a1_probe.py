"""Phase 8 Track A Stage A1 Benchmark Runner (`A1.1 NonPrefixStructuredOverwrite` & `A1.2 ContinualRuleShift v2`).

Strictly adheres to `docs/22_phase8_preregistration.md` (including Section 5 Amendment v1.1):
  - Identical architecture parity (`d_model=64, n_layers=4, n_heads=4`, `< 5%` non-emb param spread).
  - Identical `N(0, 0.02)` init + `1/sqrt(2L)` residual scaling + `split_track_a_weight_decay_params`.
  - Independent backbone vs detached probe gradient clipping (`clip_track_a_gradients`).
  - Identical optimizer, LR schedule, and bit-identical per-seed training batch stream across all 6 arms.
  - Strict `streaming=True` evaluation on every metric and strictly ZERO `reset_fast_state()` on Exam 2/3.
  - Saves full raw per-seed AND aggregate `mean ± std` JSON to `results/phase8/track_a/`.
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

from ruleshift.phase8.track_a.benchmarks import (
    CONTINUAL_VOCAB_SIZE,
    IGNORE_INDEX,
    OVERWRITE_VOCAB_SIZE,
    ContinualRuleShift,
    evaluate_nonprefix_overwrite,
    generate_continual_train_batch,
    generate_nonprefix_overwrite_batch,
)
from ruleshift.phase8.track_a.models import (
    TRACK_A_ARCHS,
    TrackAModelConfig,
    build_track_a_model,
    clip_track_a_gradients,
    split_track_a_weight_decay_params,
)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _aggregate_nested(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Recursively compute `mean` and `std` across per-seed metric dicts."""
    if not records:
        return {}
    out: dict[str, Any] = {}
    keys = list(records[0].keys())
    for k in keys:
        vals = [r[k] for r in records if k in r]
        if not vals:
            continue
        if isinstance(vals[0], dict):
            out[k] = _aggregate_nested(vals)
        elif isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            arr = np.asarray(vals, dtype=np.float64)
            mean_v = float(arr.mean())
            std_v = float(arr.std(ddof=0))
            out[k] = {
                "mean": mean_v,
                "std": std_v,
                "formatted": f"{mean_v:.4f} ± {std_v:.4f}",
            }
    return out


def run_single_arm(
    task: str,
    arch: str,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    eval_batches: int,
    lr: float,
    weight_decay: float,
    bg_loss_weight: float,
    d_model: int,
    n_layers: int,
    n_heads: int,
    epi_bank_size: int,
    iso_state: bool,
    window_size: int,
    chunk_size: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    vocab_size = OVERWRITE_VOCAB_SIZE if task == "a1_overwrite" else CONTINUAL_VOCAB_SIZE
    cfg = TrackAModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=chunk_size,
        epi_bank_size=epi_bank_size,
        iso_state=iso_state,
    )
    model = build_track_a_model(arch, cfg).to(device)
    params_total = model.num_parameters(exclude_embeddings=False)
    params_non_emb = model.num_parameters(exclude_embeddings=True)
    sf_id = model.state_floats_breakdown(batch_size=1, seq_len=128)
    sf_ood = model.state_floats_breakdown(batch_size=1, seq_len=256)

    opt = torch.optim.AdamW(
        split_track_a_weight_decay_params(model, weight_decay=weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
    )
    warmup_steps = max(1, min(100, steps // 10))
    # Identical deterministic batch stream across all architectures for this (task, seed)!
    data_rng = np.random.default_rng(seed + (100000 if task == "a1_overwrite" else 200000))

    t0 = time.perf_counter()
    model.train()
    last_main_loss = 0.0
    last_probe_loss = 0.0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        if task == "a1_overwrite":
            batch = generate_nonprefix_overwrite_batch(
                batch_size,
                seq_len=128,
                num_kv_pairs=10,
                cue_split="train",
                rng=data_rng,
                device=device,
            )
            logits = model(batch.inputs)
            q_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch.labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            if bg_loss_weight > 0.0 and bool((batch.bg_labels != IGNORE_INDEX).any()):
                bg_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    batch.bg_labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
                main_loss = q_loss + float(bg_loss_weight) * bg_loss
            else:
                main_loss = q_loss
        else:
            batch_c = generate_continual_train_batch(
                batch_size,
                num_transitions=48,
                rng=data_rng,
                device=device,
            )
            logits = model(batch_c.inputs)
            main_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch_c.labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )

        # Strictly detached internal predictor probe loss (exact ZERO gradient into shared trunk!)
        probe_loss = model.aux_probe_loss()
        total_loss = main_loss + probe_loss if probe_loss.requires_grad else main_loss
        total_loss.backward()
        # Independent norm clipping on backbone vs probe params so probe grad norm NEVER scales trunk grads!
        clip_track_a_gradients(model, max_norm=1.0)
        opt.step()

        last_main_loss = float(main_loss.detach().item())
        last_probe_loss = float(probe_loss.detach().item())

    elapsed_train = time.perf_counter() - t0

    # Strict streaming=True evaluation (fixed deterministic eval seeds identical across all models!)
    eval_seed_base = 90000 + seed * 100
    t_eval = time.perf_counter()
    if task == "a1_overwrite":
        metrics: dict[str, Any] = {
            "id": evaluate_nonprefix_overwrite(
                model,
                seq_len=128,
                num_kv_pairs=10,
                cue_split="train",
                eval_batches=eval_batches,
                batch_size=batch_size,
                seed=eval_seed_base + 1,
                streaming=True,
                device=device,
            ),
            "ood_2x": evaluate_nonprefix_overwrite(
                model,
                seq_len=256,
                num_kv_pairs=18,
                cue_split="train",
                eval_batches=eval_batches,
                batch_size=batch_size,
                seed=eval_seed_base + 2,
                streaming=True,
                device=device,
            ),
            "heldout_cues": evaluate_nonprefix_overwrite(
                model,
                seq_len=128,
                num_kv_pairs=10,
                cue_split="heldout",
                eval_batches=eval_batches,
                batch_size=batch_size,
                seed=eval_seed_base + 3,
                streaming=True,
                device=device,
            ),
        }
    else:
        metrics = ContinualRuleShift.evaluate_all_exams(
            model,
            eval_batches=eval_batches,
            batch_size=batch_size,
            seed=eval_seed_base,
            device=device,
        )
    elapsed_eval = time.perf_counter() - t_eval

    return {
        "task": task,
        "arch": arch,
        "seed": int(seed),
        "steps": int(steps),
        "iso_state": bool(iso_state),
        "epi_bank_size": int(cfg.effective_epi_bank_size),
        "params_total": int(params_total),
        "params_non_emb": int(params_non_emb),
        "state_floats_t128_batch1": sf_id,
        "state_floats_t256_batch1": sf_ood,
        "train_loss_final": last_main_loss,
        "probe_loss_final": last_probe_loss,
        "train_elapsed_s": round(elapsed_train, 3),
        "eval_elapsed_s": round(elapsed_eval, 3),
        "metrics": metrics,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 Track A Stage A1 Probe Runner (Amendment v1.1)")
    p.add_argument("--task", choices=["a1_overwrite", "a1_continual", "both"], default="both")
    p.add_argument("--models", type=str, default="all", help=f"Comma-separated subset of {list(TRACK_A_ARCHS)} or 'all'")
    p.add_argument("--seeds", type=str, default="42,123,777", help="Comma-separated integer seeds")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--bg-loss-weight", type=float, default=0.25)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--epi-bank-size", type=int, default=32)
    p.add_argument("--window-size", type=int, default=12)
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--iso-state", action="store_true", help="Enforce exact Iso-State M=d_head//2 (=8 for d_head=16)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default="results/phase8/track_a/a1_probe_results.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    device = torch.device(args.device)

    models = list(TRACK_A_ARCHS) if args.models.strip().lower() == "all" else [
        m.strip() for m in args.models.split(",") if m.strip()
    ]
    for m in models:
        if m not in TRACK_A_ARCHS:
            raise ValueError(f"Unknown model {m!r}; valid: {TRACK_A_ARCHS}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tasks = ["a1_overwrite", "a1_continual"] if args.task == "both" else [args.task]
    eff_epi = max(4, (args.d_model // args.n_heads) // 2) if args.iso_state else int(args.epi_bank_size)

    results: dict[str, Any] = {
        "config": {
            "tasks": tasks,
            "models": models,
            "seeds": seeds,
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "eval_batches": int(args.eval_batches),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "bg_loss_weight": float(args.bg_loss_weight),
            "d_model": int(args.d_model),
            "n_layers": int(args.n_layers),
            "n_heads": int(args.n_heads),
            "epi_bank_size": eff_epi,
            "iso_state": bool(args.iso_state),
            "window_size": int(args.window_size),
            "chunk_size": int(args.chunk_size),
            "threads": int(args.threads),
            "device": str(device),
        },
        "tasks": {},
    }

    for task in tasks:
        task_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in models}
        task_agg: dict[str, Any] = {}
        print(f"\n=== Task: {task} (steps={args.steps}, B={args.batch_size}, lr={args.lr}, seeds={seeds}, iso={args.iso_state}) ===")
        for arch in models:
            for seed in seeds:
                rec = run_single_arm(
                    task,
                    arch,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    eval_batches=args.eval_batches,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    bg_loss_weight=args.bg_loss_weight,
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    epi_bank_size=args.epi_bank_size,
                    iso_state=args.iso_state,
                    window_size=args.window_size,
                    chunk_size=args.chunk_size,
                    device=device,
                )
                task_runs[arch].append(rec)
                if task == "a1_overwrite":
                    m_id = rec["metrics"]["id"]
                    m_ood = rec["metrics"]["ood_2x"]
                    m_hc = rec["metrics"]["heldout_cues"]
                    print(
                        f"  [{arch:<26s} s={seed}] params_ne={rec['params_non_emb']} "
                        f"sf128={rec['state_floats_t128_batch1']['total']} "
                        f"ID_acc={m_id['acc']:.3f} ID_ow={m_id['overwrite_acc']:.3f} stale={m_id['stale_err']:.3f} "
                        f"bg={m_id['bg_nll']:.2f} 2x_ow={m_ood['overwrite_acc']:.3f} hc_ow={m_hc['overwrite_acc']:.3f} "
                        f"t={rec['train_elapsed_s']:.1f}s"
                    )
                else:
                    e_id = rec["metrics"]["id_eval"]
                    e1 = rec["metrics"]["exam1_ood_flip"]
                    e23 = rec["metrics"]["exam2_3_bwt_fwt"]
                    e4 = rec["metrics"]["exam4_noise"]
                    print(
                        f"  [{arch:<26s} s={seed}] params_ne={rec['params_non_emb']} "
                        f"sf128={rec['state_floats_t128_batch1']['total']} "
                        f"ID_10s={e_id['id_10shot']:.3f} ID_10_15={e_id['id_10_15_acc']:.3f} "
                        f"E1_10s={e1['ood_10shot']:.3f} flip5s={e1['post_flip_5shot']:.3f} "
                        f"BWT={e23['BWT']:+.3f} (W0:{e23['W0_before']:.3f}->{e23['W0_after']:.3f}) "
                        f"FWT={e23['FWT']:+.3f} E4_10s={e4['noise_10shot']:.3f} t={rec['train_elapsed_s']:.1f}s"
                    )

            task_agg[arch] = {
                "params_total": task_runs[arch][0]["params_total"],
                "params_non_emb": task_runs[arch][0]["params_non_emb"],
                "epi_bank_size": task_runs[arch][0]["epi_bank_size"],
                "state_floats_t128_batch1": task_runs[arch][0]["state_floats_t128_batch1"],
                "state_floats_t256_batch1": task_runs[arch][0]["state_floats_t256_batch1"],
                "metrics": _aggregate_nested([r["metrics"] for r in task_runs[arch]]),
            }

        results["tasks"][task] = {
            "per_seed": task_runs,
            "aggregate": task_agg,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved raw results to {out_path}")
    return results


if __name__ == "__main__":
    main()
