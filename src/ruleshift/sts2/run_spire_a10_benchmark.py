"""CLI Runner: Real Slay the Spire 2 (`sts2_rs`) 4-Arm Architecture Showdown (`base` vs `lv6` vs `gdn` vs `a10`).

Runs strictly parameter-matched (~1.85M), strictly paired-seed evaluations on the REAL
Rust Slay the Spire 2 engine (`Ironclad A0` from Neow -> Act 3 Boss), plus:
  - Zero-Shot Transfer (`A0 -> A10`, 200 paired seeds)
  - Zero-Backprop Persistent-Memory Multi-Attempt TTA (`3` attempts on hard A10/A0 seeds)
  - Optional Fast Online Adaptation (`A0 -> A10`, fixed budget) + `A0` Zero-Forgetting Check

Example (NVIDIA L4 GPU, 4-arm A0 showdown + A10 transfer):
  PYTHONPATH=../spire-mentor/sts2-pycli/python:lv7_fast_slow_weights STS2_GAME_VERSION=v0.111.0 \
    python src/ruleshift/sts2/run_spire_a10_benchmark.py \
      --arms base,lv6,gdn,a10 --decisions 4000000 --n-envs 64 --n-workers 8 \
      --eval-seeds 200 --eval-every 1000000 --a10-transfer --a10-adapt-decisions 1000000 \
      --device cuda --out /content/spire_a10/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ruleshift.sts2.env_pool import evaluate_paired_runs
from ruleshift.sts2.trainer import TrainConfig, train_spire_arm


def paired_delta_report(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compute exact paired win/loss (+W/-L) and floor delta on identical seeds."""
    w_ref = np.asarray(ref["per_seed_won"], dtype=np.int64)
    w_cand = np.asarray(cand["per_seed_won"], dtype=np.int64)
    f_ref = np.asarray(ref["per_seed_floor"], dtype=np.float32)
    f_cand = np.asarray(cand["per_seed_floor"], dtype=np.float32)
    gained = int(((w_cand == 1) & (w_ref == 0)).sum())
    lost = int(((w_cand == 0) & (w_ref == 1)).sum())
    return {
        "wr_delta_pp": round(float((w_cand.mean() - w_ref.mean()) * 100.0), 2),
        "paired_plus_w": gained,
        "paired_minus_l": lost,
        "floor_delta": round(float((f_cand - f_ref).mean()), 2),
    }


def _strip_per_seed(d: dict[str, Any] | None) -> dict[str, Any] | None:
    if d is None:
        return None
    out = {k: v for k, v in d.items() if not k.startswith("per_seed_")}
    if "attempts" in out:
        out["attempts"] = [_strip_per_seed(a) for a in out["attempts"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,lv6,gdn,a10")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--decisions", type=int, default=4_000_000)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--chunk-len", type=int, default=32)
    ap.add_argument("--minibatch-envs", type=int, default=16)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--aux-weight", type=float, default=0.15)
    ap.add_argument("--lr-trunk", type=float, default=3e-4)
    ap.add_argument("--lr-value", type=float, default=6e-4)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--a10-transfer", action="store_true")
    ap.add_argument("--a10-adapt-decisions", type=int, default=0)
    ap.add_argument("--tta-seeds", type=int, default=64)
    ap.add_argument("--tta-attempts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-dir", default="spire_a10_runs")
    ap.add_argument("--out", default="spire_a10_results.json")
    args = ap.parse_args()

    arms = [a.strip().lower() for a in args.arms.split(",") if a.strip()]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(
        f"=== REAL SLAY THE SPIRE 2 (`sts2_rs`) 4-ARM SHOWDOWN | arms={arms} | "
        f"{args.character} A{args.ascension} | decs={args.decisions:,} | eval={args.eval_seeds} paired seeds | dev={dev} ===",
        flush=True,
    )
    if dev.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    eval_seeds = list(range(160_000_000, 160_000_000 + args.eval_seeds))
    tta_seeds = list(range(160_000_000, 160_000_000 + args.tta_seeds))

    all_results: list[dict[str, Any]] = []
    full_evals: dict[str, dict[str, Any]] = {}

    for arch in arms:
        t_arm0 = time.perf_counter()
        cfg = TrainConfig(
            arch=arch,
            character=args.character,
            ascension=args.ascension,
            total_decisions=args.decisions,
            n_envs=args.n_envs,
            n_workers=args.n_workers,
            chunk_len=args.chunk_len,
            minibatch_envs=args.minibatch_envs,
            ppo_epochs=args.ppo_epochs,
            aux_weight=args.aux_weight,
            lr_trunk=args.lr_trunk,
            lr_value=args.lr_value,
            seed=args.seed,
            eval_n_seeds=args.eval_seeds,
            eval_every_decisions=args.eval_every,
            use_bf16=(not args.no_bf16),
            use_compile=(not args.no_compile),
        )
        raw_model, ema_model, summary = train_spire_arm(cfg, device=dev)

        # Save clean checkpoints (both raw and EMA!)
        ckpt_path = save_dir / f"{arch}_a{args.ascension}_ema.pt"
        torch.save({"arch": arch, "cfg": cfg.__dict__, "state_dict": ema_model.state_dict()}, ckpt_path)

        final_ev = summary["final_eval"]
        full_evals[arch] = final_ev

        # Optional A0 -> A10 zero-shot transfer, zero-backprop multi-attempt TTA, and fast adaptation!
        transfer_block: dict[str, Any] = {}
        if args.a10_transfer and args.ascension == 0:
            ev_a10_zs = evaluate_paired_runs(
                ema_model,
                eval_seeds,
                character=args.character,
                ascension=10,
                device=dev,
                batch_size=min(32, len(eval_seeds)),
                use_bf16=(not args.no_bf16),
            )
            transfer_block["a10_zero_shot"] = ev_a10_zs
            print(
                f"  >>> [A0->A10 ZERO-SHOT {arch.upper():<4} | {len(eval_seeds)} seeds] "
                f"WR={ev_a10_zs['win_rate']*100:5.1f}% | Act1={ev_a10_zs['act1_clear']*100:5.1f}% | "
                f"Act2={ev_a10_zs['act2_clear']*100:5.1f}% | Floor={ev_a10_zs['mean_floor']:5.2f}",
                flush=True,
            )

            if args.tta_attempts > 1 and args.tta_seeds > 0:
                ev_tta = evaluate_paired_runs(
                    ema_model,
                    tta_seeds,
                    character=args.character,
                    ascension=10,
                    device=dev,
                    batch_size=min(32, len(tta_seeds)),
                    use_bf16=(not args.no_bf16),
                    persistent_attempts=args.tta_attempts,
                )
                transfer_block["a10_zero_backprop_tta"] = ev_tta
                att_str = " -> ".join(
                    f"Att{k+1}: WR={a['win_rate']*100:4.1f}% Fl={a['mean_floor']:4.1f}"
                    for k, a in enumerate(ev_tta["attempts"])
                )
                print(
                    f"  >>> [ZERO-BACKPROP TTA {arch.upper():<4} | {len(tta_seeds)} A10 seeds] {att_str}",
                    flush=True,
                )

            if args.a10_adapt_decisions > 0:
                adapt_cfg = TrainConfig(
                    arch=arch,
                    character=args.character,
                    ascension=10,
                    total_decisions=args.a10_adapt_decisions,
                    n_envs=args.n_envs,
                    n_workers=args.n_workers,
                    chunk_len=args.chunk_len,
                    minibatch_envs=args.minibatch_envs,
                    ppo_epochs=args.ppo_epochs,
                    aux_weight=args.aux_weight,
                    lr_trunk=args.lr_trunk * 0.5,
                    lr_value=args.lr_value * 0.75,
                    seed=args.seed + 777,
                    train_seed_base=1_100_000_000,
                    eval_n_seeds=args.eval_seeds,
                    eval_every_decisions=args.a10_adapt_decisions,
                    use_bf16=(not args.no_bf16),
                    use_compile=(not args.no_compile),
                )
                _, adapt_ema, adapt_summary = train_spire_arm(
                    adapt_cfg,
                    device=dev,
                    init_state_dict=ema_model.state_dict(),
                    log_prefix="[A10-ADAPT] ",
                )
                # Re-check A0 zero-forgetting on the exact same paired A0 seeds!
                ev_a0_ret = evaluate_paired_runs(
                    adapt_ema,
                    eval_seeds,
                    character=args.character,
                    ascension=0,
                    device=dev,
                    batch_size=min(32, len(eval_seeds)),
                    use_bf16=(not args.no_bf16),
                )
                transfer_block["a10_adapted"] = adapt_summary["final_eval"]
                transfer_block["a0_retention_after_a10"] = ev_a0_ret
                print(
                    f"  >>> [A0 RETENTION AFTER A10 ADAPT {arch.upper():<4}] "
                    f"A0 WR={final_ev['win_rate']*100:5.1f}% -> {ev_a0_ret['win_rate']*100:5.1f}% "
                    f"(Fl {final_ev['mean_floor']:.2f} -> {ev_a0_ret['mean_floor']:.2f})",
                    flush=True,
                )

        # Strip per-seed arrays for compact incremental JSON while keeping paired deltas vs `base`
        rec = {
            **summary,
            "eval_history": [_strip_per_seed(e) for e in summary["eval_history"]],
            "final_eval": _strip_per_seed(final_ev),
            "transfer": {k: _strip_per_seed(v) for k, v in transfer_block.items()},
            "wall_total_s": round(time.perf_counter() - t_arm0, 1),
        }
        if "base" in full_evals and arch != "base" and final_ev is not None:
            rec["paired_vs_base"] = paired_delta_report(full_evals["base"], final_ev)
        all_results.append(rec)

        payload = {
            "args": vars(args),
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "results": all_results,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== ALL ARMS FINISHED — saved results to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
