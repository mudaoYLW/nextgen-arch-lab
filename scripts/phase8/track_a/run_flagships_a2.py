"""Phase 8 Track A Stage A2 (`1D-ARC` Continual Concept-Stream) Flagship Benchmark Runner.

Mirrors `scripts/phase8/track_a/run_a2_arc1d.py` bit-for-bit on optimizer (`AdamW`, `betas=(0.9, 0.95)`,
`split_track_a_weight_decay_params`), cosine LR schedule (`warmup_steps = max(1, min(150, steps // 10))`),
per-seed deterministic training batch stream (`data_rng = np.random.default_rng(seed + 300000)`),
`clip_track_a_gradients(model, max_norm=1.0)`, `eval_seed = 95000 + seed * 100`, `--smoke`, `--shard-out`,
`--merge-shards`, and exact shard JSON schema (`STRICT_MERGE_CONFIG_KEYS` 100% merge-compatible with
`run_a2_arc1d.py --merge-shards`!).

Defaults `--use-rb-cusum` to `True` per Theorem 2 (`docs/phase8_math_research/dir3_identifiable_benchmark_design.md`)
for multi-chunk `1D-ARC` Exam 4 false-flush immunity and Exam 1 2-shot detection.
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

from ruleshift.phase8.track_a.flagships.lm import (
    FLAGSHIP_ARCHS,
    FlagshipModelConfig,
    build_flagship_model,
    clip_track_a_gradients,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.stage2.arc1d_data import (
    DEFAULT_OFFICIAL_1D_ARC_DIR,
    evaluate_official_solver_fidelity,
    load_official_1d_arc,
)
from ruleshift.phase8.track_a.stage2.continual_stream import (
    ARC_VOCAB_SIZE,
    IGNORE_INDEX,
    STAGE2_WINDOW_SIZE,
    evaluate_all_stage2_exams,
    generate_stage2_train_batch,
)
from ruleshift.phase8.track_a.stage2.models import (
    STAGE2_ARCHS,
    build_stage2_model,
)


ALL_A2_ARCHS: tuple[str, ...] = FLAGSHIP_ARCHS + STAGE2_ARCHS


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _aggregate_nested(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    out: dict[str, Any] = {}
    for k in records[0].keys():
        vals = [r[k] for r in records if k in r]
        if not vals:
            continue
        if isinstance(vals[0], dict):
            out[k] = _aggregate_nested(vals)
        elif isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            arr = np.asarray(vals, dtype=np.float64)
            mean_v = float(arr.mean())
            std_v = float(arr.std(ddof=0))
            out[k] = {"mean": mean_v, "std": std_v, "formatted": f"{mean_v:.4f} ± {std_v:.4f}"}
    return out


def _build_a2_model(arch: str, cfg: FlagshipModelConfig) -> torch.nn.Module:
    if arch in FLAGSHIP_ARCHS:
        return build_flagship_model(arch, cfg)
    if arch in STAGE2_ARCHS:
        return build_stage2_model(arch, cfg.to_stage2_config())
    raise ValueError(f"Unknown Stage A2 arch {arch!r}; choose from {ALL_A2_ARCHS}")


def run_single_arm(
    arch: str,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    max_seq_len: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    window_size: int,
    chunk_size: int,
    epi_bank_size: int,
    iso_state: bool,
    use_rb_cusum: bool,
    smoke: bool,
    data_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    corpus = load_official_1d_arc(data_dir)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=chunk_size,
        epi_bank_size=epi_bank_size,
        iso_state=iso_state,
        use_rb_cusum=use_rb_cusum,
    )
    model = _build_a2_model(arch, cfg).to(device)
    params_total = model.num_parameters(exclude_embeddings=False)
    params_non_emb = model.num_parameters(exclude_embeddings=True)
    sf_256 = model.state_floats_breakdown(batch_size=1, seq_len=256)
    sf_850 = model.state_floats_breakdown(batch_size=1, seq_len=850)

    opt = torch.optim.AdamW(
        split_track_a_weight_decay_params(model, weight_decay=weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
    )
    warmup_steps = max(1, min(150, steps // 10))
    # BIT-IDENTICAL deterministic training batch stream as Stage A2 baselines (`run_a2_arc1d.py`)!
    data_rng = np.random.default_rng(seed + 300000)

    t0 = time.perf_counter()
    model.train()
    last_main_loss = 0.0
    last_probe_loss = 0.0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        batch = generate_stage2_train_batch(
            batch_size,
            corpus=corpus,
            max_seq_len=max_seq_len,
            rng=data_rng,
            device=device,
        )
        assert batch.corrupted_demos == 0
        logits = model(batch.inputs)
        main_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            batch.labels.reshape(-1),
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

    t_eval = time.perf_counter()
    eval_seed = 95000 + seed * 100
    if smoke:
        metrics = evaluate_all_stage2_exams(
            model,
            corpus=corpus,
            clean_tasks_per_split=4,
            exam1_episodes=2,
            exam2_episodes=2,
            exam3_quads=1,
            exam3_comp_episodes=2,
            exam4_episodes=4,
            seed=eval_seed,
            device=device,
        )
    else:
        metrics = evaluate_all_stage2_exams(
            model,
            corpus=corpus,
            clean_tasks_per_split=60,
            exam1_episodes=24,
            exam2_episodes=24,
            exam3_quads=6,
            exam3_comp_episodes=16,
            exam4_episodes=30,
            seed=eval_seed,
            device=device,
        )
    elapsed_eval = time.perf_counter() - t_eval

    return {
        "arch": arch,
        "seed": int(seed),
        "steps": int(steps),
        "d_model": int(d_model),
        "window_size": int(window_size),
        "iso_state": bool(iso_state),
        "use_rb_cusum": bool(use_rb_cusum),
        "epi_bank_size": int(cfg.effective_epi_bank_size),
        "params_total": int(params_total),
        "params_non_emb": int(params_non_emb),
        "state_floats_t256_batch1": sf_256,
        "state_floats_t850_batch1": sf_850,
        "state_floats_per_token_batch1_t256": round(sf_256["total"] / 256.0, 3),
        "state_floats_per_token_batch1_t850": round(sf_850["total"] / 850.0, 3),
        "train_loss_final": last_main_loss,
        "probe_loss_final": last_probe_loss,
        "train_elapsed_s": round(elapsed_train, 3),
        "eval_elapsed_s": round(elapsed_eval, 3),
        "metrics": metrics,
    }


# Exact parity with `scripts/phase8/track_a/run_a2_arc1d.py` for 100% cross-runner shard merging!
STRICT_MERGE_CONFIG_KEYS: tuple[str, ...] = (
    "steps",
    "batch_size",
    "lr",
    "weight_decay",
    "max_seq_len",
    "d_model",
    "n_layers",
    "n_heads",
    "window_size",
    "chunk_size",
    "epi_bank_size",
    "iso_state",
    "smoke",
)


def merge_shard_files(
    patterns: list[str],
    out_path: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Merge sharded Stage A2 JSONs (flagships + baselines) into a canonical multi-seed summary JSON."""
    resolved_files: list[Path] = list(
        dict.fromkeys(Path(m).resolve() for pat in patterns for m in sorted(glob.glob(pat)))
    )
    if not resolved_files:
        raise FileNotFoundError(f"No shard JSON files matched: {patterns}")

    per_seed: dict[str, list[dict[str, Any]]] = {}
    seen_pairs: set[tuple[str, int]] = set()
    base_config: dict[str, Any] = {}
    solver_fidelity: dict[str, Any] | None = None

    for fp in resolved_files:
        data = json.loads(fp.read_text())
        cfg = dict(data.get("config", {}))
        if not base_config:
            base_config = cfg
        else:
            for k in STRICT_MERGE_CONFIG_KEYS:
                if base_config.get(k) != cfg.get(k):
                    raise ValueError(
                        f"Shard config mismatch on {k!r}: {base_config.get(k)!r} vs {cfg.get(k)!r} in {fp}"
                    )

        if "solver_fidelity" in data:
            if solver_fidelity is None:
                solver_fidelity = data["solver_fidelity"]
            elif solver_fidelity != data["solver_fidelity"]:
                raise ValueError(f"Shard solver_fidelity mismatch in {fp}")

        for arch, recs in data.get("per_seed", {}).items():
            for rec in recs:
                key = (arch, int(rec["seed"]))
                if key in seen_pairs:
                    raise ValueError(f"Duplicate (arch, seed) record found while merging shards: {key} in {fp}")
                seen_pairs.add(key)
                per_seed.setdefault(arch, []).append(rec)

    if not per_seed:
        raise ValueError("No per_seed records found across matched shard files")

    seed_sets: dict[str, tuple[int, ...]] = {}
    aggregate: dict[str, Any] = {}
    for arch in list(per_seed.keys()):
        ordered = sorted(per_seed[arch], key=lambda r: int(r["seed"]))
        per_seed[arch] = ordered
        seed_sets[arch] = tuple(int(r["seed"]) for r in ordered)
        aggregate[arch] = {
            "params_total": ordered[0]["params_total"],
            "params_non_emb": ordered[0]["params_non_emb"],
            "epi_bank_size": ordered[0]["epi_bank_size"],
            "state_floats_t256_batch1": ordered[0]["state_floats_t256_batch1"],
            "state_floats_t850_batch1": ordered[0]["state_floats_t850_batch1"],
            "state_floats_per_token_batch1_t850": ordered[0]["state_floats_per_token_batch1_t850"],
            "metrics": _aggregate_nested([r["metrics"] for r in ordered]),
        }

    if not allow_partial and len(set(seed_sets.values())) != 1:
        raise ValueError(
            f"Incomplete/unequal seed sets across arms (pass --allow-partial to override): {seed_sets}"
        )

    all_seeds = sorted({s for ss in seed_sets.values() for s in ss})
    base_config["arms"] = list(per_seed.keys())
    base_config["seeds"] = all_seeds

    merged: dict[str, Any] = {
        "config": base_config,
        "merged_from": [str(f) for f in resolved_files],
        "per_seed": per_seed,
        "aggregate": aggregate,
    }
    if solver_fidelity is not None:
        merged["solver_fidelity"] = solver_fidelity

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"Merged {len(resolved_files)} shard files -> {out_path}")
    return merged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 Track A Stage A2 (1D-ARC) Flagship Runner")
    p.add_argument(
        "--arms",
        type=str,
        default="all",
        help=f"Comma-separated subset of {list(ALL_A2_ARCHS)}, 'all' (5 flagships), or 'all_stage2'",
    )
    p.add_argument("--seeds", type=str, default="42,123,777")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--window-size", type=int, default=STAGE2_WINDOW_SIZE)
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--epi-bank-size", type=int, default=64)
    p.add_argument("--iso-state", action="store_true")
    p.add_argument(
        "--use-rb-cusum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Theorem 2 Asymmetric Refractory-Budget CUSUM (default: True for Stage A2 1D-ARC)",
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode (2 steps, B=2, d_model=64, tiny eval)")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_OFFICIAL_1D_ARC_DIR))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--shard-out", type=str, default="")
    p.add_argument("--merge-shards", type=str, default="", help="Comma-separated glob patterns of shard JSONs to merge")
    p.add_argument("--allow-partial", action="store_true", help="Allow unequal seed sets across arms when merging shards")
    p.add_argument("--out", type=str, default="results/phase8/track_a/stage2/flagships_a2_results.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.merge_shards.strip():
        pats = [s.strip() for s in args.merge_shards.split(",") if s.strip()]
        return merge_shard_files(pats, Path(args.out), allow_partial=bool(args.allow_partial))

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)

    arms_arg = args.arms.strip().lower()
    if arms_arg == "all":
        arms = list(FLAGSHIP_ARCHS)
    elif arms_arg == "all_stage2":
        arms = list(ALL_A2_ARCHS)
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_A2_ARCHS:
            raise ValueError(f"Unknown arm {a!r}; valid: {ALL_A2_ARCHS}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    steps = 2 if args.smoke else int(args.steps)
    batch_size = 2 if args.smoke else int(args.batch_size)
    d_model = 64 if (args.smoke and args.d_model == 128) else int(args.d_model)
    max_seq_len = 256 if args.smoke else int(args.max_seq_len)
    epi_bank = 32 if (args.smoke and args.epi_bank_size == 64) else int(args.epi_bank_size)

    corpus = load_official_1d_arc(args.data_dir)
    fidelity = evaluate_official_solver_fidelity(corpus)

    per_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    aggregate: dict[str, Any] = {}

    print(
        f"\n=== Phase 8 Track A Stage A2 Flagships (1D-ARC) | device={device} d={d_model} L={args.n_layers} "
        f"H={args.n_heads} W={args.window_size} C={args.chunk_size} M={epi_bank} iso={args.iso_state} "
        f"rb={args.use_rb_cusum} steps={steps} B={batch_size} smoke={args.smoke} ===",
        flush=True,
    )
    for arch in arms:
        for seed in seeds:
            rec = run_single_arm(
                arch,
                seed=seed,
                steps=steps,
                batch_size=batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                max_seq_len=max_seq_len,
                d_model=d_model,
                n_layers=args.n_layers,
                n_heads=args.n_heads,
                window_size=args.window_size,
                chunk_size=args.chunk_size,
                epi_bank_size=epi_bank,
                iso_state=args.iso_state,
                use_rb_cusum=bool(args.use_rb_cusum),
                smoke=args.smoke,
                data_dir=args.data_dir,
                device=device,
            )
            per_seed[arch].append(rec)
            m = rec["metrics"]
            print(
                f"  [{arch:<26s} s={seed}] p_ne={rec['params_non_emb']:>7d} "
                f"sf850={rec['state_floats_t850_batch1']['total']:>6d} "
                f"ID={m['clean_id_official']['exact_grid_acc']:.3f} "
                f"COMP={m['clean_ood_comp']['exact_grid_acc']:.3f} "
                f"E1_p2={m['exam1_id_official']['post_flip_2shot']:.3f} "
                f"BWT={m['exam2_nonreset_bwt']['BWT']:+.3f}(gap={int(m['exam2_nonreset_bwt']['min_token_gap'])}) "
                f"E4_last={m['exam4_noise']['corrupt_at_last_demo']:.3f} "
                f"t={rec['train_elapsed_s']:.1f}s+{rec['eval_elapsed_s']:.1f}s",
                flush=True,
            )

        aggregate[arch] = {
            "params_total": per_seed[arch][0]["params_total"],
            "params_non_emb": per_seed[arch][0]["params_non_emb"],
            "epi_bank_size": per_seed[arch][0]["epi_bank_size"],
            "state_floats_t256_batch1": per_seed[arch][0]["state_floats_t256_batch1"],
            "state_floats_t850_batch1": per_seed[arch][0]["state_floats_t850_batch1"],
            "state_floats_per_token_batch1_t850": per_seed[arch][0]["state_floats_per_token_batch1_t850"],
            "metrics": _aggregate_nested([r["metrics"] for r in per_seed[arch]]),
        }

    out_obj: dict[str, Any] = {
        "config": {
            "arms": arms,
            "seeds": seeds,
            "steps": steps,
            "batch_size": batch_size,
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "max_seq_len": max_seq_len,
            "d_model": d_model,
            "n_layers": int(args.n_layers),
            "n_heads": int(args.n_heads),
            "window_size": int(args.window_size),
            "chunk_size": int(args.chunk_size),
            "epi_bank_size": epi_bank,
            "iso_state": bool(args.iso_state),
            "use_rb_cusum": bool(args.use_rb_cusum),
            "smoke": bool(args.smoke),
            "device": str(device),
            "official_tasks_loaded": corpus.total_tasks,
            "official_max_pair_len_ex_padded_fill": corpus.max_pair_len_ex_padded_fill,
            "official_max_pair_len_all": corpus.max_pair_len_all,
        },
        "solver_fidelity": fidelity,
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    target_path = Path(args.shard_out) if args.shard_out.strip() else Path(args.out)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved raw Stage A2 flagship results to {target_path}", flush=True)
    return out_obj


if __name__ == "__main__":
    main()
