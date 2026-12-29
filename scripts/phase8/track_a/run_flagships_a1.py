"""Phase 8 Track A Stage A1 Flagship Benchmark Runner (`A1.1 NonPrefixStructuredOverwrite` & `A1.2 ContinualRuleShift v2`).

Mirrors `scripts/phase8/track_a/run_a1_probe.py` bit-for-bit on optimizer (`AdamW`, `betas=(0.9, 0.95)`,
`split_track_a_weight_decay_params`), cosine LR schedule with warmup, per-seed deterministic training
batch stream (`data_rng = np.random.default_rng(seed + (100000 if task == 'a1_overwrite' else 200000))`),
`clip_track_a_gradients(model, max_norm=1.0)`, `eval_seed_base = 90000 + seed * 100`, strict streaming
evaluation, and JSON output schema — plus `--smoke`, `--use-rb-cusum` (default `False` for Stage A1),
`--shard-out`, and hardened `--merge-shards` for safe sharded GPU sweeps.
"""

from __future__ import annotations

import argparse
import glob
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
from ruleshift.phase8.track_a.flagships.lm import (
    FLAGSHIP_ARCHS,
    FlagshipModelConfig,
    build_flagship_model,
    clip_track_a_gradients,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.models import (
    TRACK_A_ARCHS,
    build_track_a_model,
)


ALL_A1_ARCHS: tuple[str, ...] = FLAGSHIP_ARCHS + TRACK_A_ARCHS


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


def _build_a1_model(arch: str, cfg: FlagshipModelConfig) -> torch.nn.Module:
    if arch in FLAGSHIP_ARCHS:
        return build_flagship_model(arch, cfg)
    if arch in TRACK_A_ARCHS:
        return build_track_a_model(arch, cfg.to_track_a_config())
    raise ValueError(f"Unknown Stage A1 arch {arch!r}; choose from {ALL_A1_ARCHS}")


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
    use_rb_cusum: bool,
    window_size: int,
    chunk_size: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    vocab_size = OVERWRITE_VOCAB_SIZE if task == "a1_overwrite" else CONTINUAL_VOCAB_SIZE
    cfg = FlagshipModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=chunk_size,
        epi_bank_size=epi_bank_size,
        iso_state=iso_state,
        use_rb_cusum=use_rb_cusum,
    )
    model = _build_a1_model(arch, cfg).to(device)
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
    # BIT-IDENTICAL deterministic training batch stream as Stage A1 baselines (`run_a1_probe.py`)!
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

        probe_loss = model.aux_probe_loss()
        total_loss = main_loss + probe_loss if probe_loss.requires_grad else main_loss
        total_loss.backward()
        clip_track_a_gradients(model, max_norm=1.0)
        opt.step()

        last_main_loss = float(main_loss.detach().item())
        last_probe_loss = float(probe_loss.detach().item())

    elapsed_train = time.perf_counter() - t0

    # Strict streaming=True evaluation with bit-identical eval seeds as `run_a1_probe.py`!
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
        "use_rb_cusum": bool(use_rb_cusum),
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


STRICT_A1_MERGE_CONFIG_KEYS: tuple[str, ...] = (
    "steps",
    "batch_size",
    "eval_batches",
    "lr",
    "weight_decay",
    "bg_loss_weight",
    "d_model",
    "n_layers",
    "n_heads",
    "epi_bank_size",
    "iso_state",
    "window_size",
    "chunk_size",
)


def merge_a1_shard_files(
    patterns: list[str],
    out_path: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Merge sharded Stage A1 JSONs (flagship and/or baseline) into a canonical multi-seed JSON."""
    resolved_files: list[Path] = list(
        dict.fromkeys(Path(m).resolve() for pat in patterns for m in sorted(glob.glob(pat)))
    )
    if not resolved_files:
        raise FileNotFoundError(f"No shard JSON files matched: {patterns}")

    tasks_per_seed: dict[str, dict[str, list[dict[str, Any]]]] = {}
    seen_triples: set[tuple[str, str, int]] = set()
    base_config: dict[str, Any] = {}

    for fp in resolved_files:
        data = json.loads(fp.read_text())
        cfg = dict(data.get("config", {}))
        if not base_config:
            base_config = cfg
        else:
            for k in STRICT_A1_MERGE_CONFIG_KEYS:
                if base_config.get(k) != cfg.get(k):
                    raise ValueError(
                        f"Shard config mismatch on {k!r}: {base_config.get(k)!r} vs {cfg.get(k)!r} in {fp}"
                    )

        for task_name, task_block in data.get("tasks", {}).items():
            for arch, recs in task_block.get("per_seed", {}).items():
                for rec in recs:
                    key = (task_name, arch, int(rec["seed"]))
                    if key in seen_triples:
                        raise ValueError(f"Duplicate (task, arch, seed) record while merging shards: {key} in {fp}")
                    seen_triples.add(key)
                    tasks_per_seed.setdefault(task_name, {}).setdefault(arch, []).append(rec)

    if not tasks_per_seed:
        raise ValueError("No task per_seed records found across matched shard files")

    merged_tasks: dict[str, Any] = {}
    all_models: list[str] = []
    all_seeds: set[int] = set()

    for task_name, arch_map in tasks_per_seed.items():
        seed_sets: dict[str, tuple[int, ...]] = {}
        task_agg: dict[str, Any] = {}
        for arch in list(arch_map.keys()):
            if arch not in all_models:
                all_models.append(arch)
            ordered = sorted(arch_map[arch], key=lambda r: int(r["seed"]))
            arch_map[arch] = ordered
            seed_sets[arch] = tuple(int(r["seed"]) for r in ordered)
            all_seeds.update(seed_sets[arch])
            task_agg[arch] = {
                "params_total": ordered[0]["params_total"],
                "params_non_emb": ordered[0]["params_non_emb"],
                "epi_bank_size": ordered[0]["epi_bank_size"],
                "state_floats_t128_batch1": ordered[0]["state_floats_t128_batch1"],
                "state_floats_t256_batch1": ordered[0]["state_floats_t256_batch1"],
                "metrics": _aggregate_nested([r["metrics"] for r in ordered]),
            }
        if not allow_partial and len(set(seed_sets.values())) != 1:
            raise ValueError(
                f"Incomplete/unequal seed sets for task {task_name!r} (pass --allow-partial to override): {seed_sets}"
            )
        merged_tasks[task_name] = {
            "per_seed": arch_map,
            "aggregate": task_agg,
        }

    base_config["tasks"] = list(merged_tasks.keys())
    base_config["models"] = all_models
    base_config["seeds"] = sorted(all_seeds)

    merged: dict[str, Any] = {
        "config": base_config,
        "merged_from": [str(f) for f in resolved_files],
        "tasks": merged_tasks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"Merged {len(resolved_files)} Stage A1 shard files -> {out_path}")
    return merged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 Track A Stage A1 Flagship Benchmark Runner")
    p.add_argument("--task", choices=["a1_overwrite", "a1_continual", "both"], default="both")
    p.add_argument(
        "--models",
        type=str,
        default="all",
        help=f"Comma-separated subset of {list(ALL_A1_ARCHS)} or 'all' (all 5 flagships)",
    )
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
    p.add_argument("--iso-state", action="store_true", help="Enforce Iso-State <= gdn_hybrid")
    p.add_argument(
        "--use-rb-cusum",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Theorem 2 RB-CUSUM (default: False for Stage A1)",
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode (2 steps, B=2, eval_batches=1)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--shard-out", type=str, default="")
    p.add_argument("--merge-shards", type=str, default="", help="Comma-separated glob patterns of shard JSONs to merge")
    p.add_argument("--allow-partial", action="store_true", help="Allow unequal seed sets when merging shards")
    p.add_argument("--out", type=str, default="results/phase8/track_a/flagships_a1_results.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.merge_shards.strip():
        pats = [s.strip() for s in args.merge_shards.split(",") if s.strip()]
        return merge_a1_shard_files(pats, Path(args.out), allow_partial=bool(args.allow_partial))

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)

    models_arg = args.models.strip().lower()
    if models_arg == "all":
        models = list(FLAGSHIP_ARCHS)
    elif models_arg == "all_with_baselines":
        models = list(ALL_A1_ARCHS)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in ALL_A1_ARCHS:
            raise ValueError(f"Unknown model {m!r}; valid: {ALL_A1_ARCHS}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tasks = ["a1_overwrite", "a1_continual"] if args.task == "both" else [args.task]

    steps = 2 if args.smoke else int(args.steps)
    batch_size = 2 if args.smoke else int(args.batch_size)
    eval_batches = 1 if args.smoke else int(args.eval_batches)
    eff_epi = max(4, (args.d_model // args.n_heads) // 2) if args.iso_state else int(args.epi_bank_size)

    results: dict[str, Any] = {
        "config": {
            "tasks": tasks,
            "models": models,
            "seeds": seeds,
            "steps": steps,
            "batch_size": batch_size,
            "eval_batches": eval_batches,
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "bg_loss_weight": float(args.bg_loss_weight),
            "d_model": int(args.d_model),
            "n_layers": int(args.n_layers),
            "n_heads": int(args.n_heads),
            "epi_bank_size": eff_epi,
            "iso_state": bool(args.iso_state),
            "use_rb_cusum": bool(args.use_rb_cusum),
            "window_size": int(args.window_size),
            "chunk_size": int(args.chunk_size),
            "smoke": bool(args.smoke),
            "threads": int(args.threads),
            "device": str(device),
        },
        "tasks": {},
    }

    for task in tasks:
        task_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in models}
        task_agg: dict[str, Any] = {}
        print(
            f"\n=== Flagships Stage A1 | Task: {task} (steps={steps}, B={batch_size}, lr={args.lr}, "
            f"seeds={seeds}, iso={args.iso_state}, rb={args.use_rb_cusum}, device={device}) ===",
            flush=True,
        )
        for arch in models:
            for seed in seeds:
                rec = run_single_arm(
                    task,
                    arch,
                    seed=seed,
                    steps=steps,
                    batch_size=batch_size,
                    eval_batches=eval_batches,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    bg_loss_weight=args.bg_loss_weight,
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    epi_bank_size=args.epi_bank_size,
                    iso_state=args.iso_state,
                    use_rb_cusum=bool(args.use_rb_cusum),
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
                        f"t={rec['train_elapsed_s']:.1f}s",
                        flush=True,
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
                        f"FWT={e23['FWT']:+.3f} E4_10s={e4['noise_10shot']:.3f} t={rec['train_elapsed_s']:.1f}s",
                        flush=True,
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

    target_path = Path(args.shard_out) if args.shard_out.strip() else Path(args.out)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved raw Stage A1 flagship results to {target_path}", flush=True)
    return results


if __name__ == "__main__":
    main()
