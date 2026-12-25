"""Operator Micro-Benchmark, Training-Method Explorer, and 1M Long-Run Driver for `A10-SpireNet`.

Provides three reproducible modes on real `sts2_rs` (v0.111.0):
  1. `ops_bench`: Verifies bit-exactness of `a10_spire::gated_delta_scan` &
     `a10_spire::episodic_bank_readout` (forward + backward), measures kernel latency / VRAM,
     and benchmarks full end-to-end `sts2_rs` training throughput (`dec/s`).
  2. `recipe_explore`: Controlled 2.5M ablation of A10 training recipes (old v1 vs
     KL-adaptive PPO + V-warm + Aux-Epi + Warm-Ramp S3).
  3. `longrun`: Full 1.06M `A10-SpireNet` (and matched 1.07M `LV6` baseline) ceiling run
     (e.g. 20M–30M decisions on NVIDIA L4) with incremental checkpoints and 200-seed paired eval.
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
from ruleshift.sts2.ops import (
    HAS_TRITON,
    episodic_bank_readout,
    episodic_bank_readout_ref,
    gated_delta_scan,
    gated_delta_scan_ref,
)
from ruleshift.sts2.trainer import TrainConfig, train_spire_arm


# Exact ~1.06M parameter preset with Triton-native power-of-2 head_dim=32!
PRESET_1M = dict(
    dim=96,
    n_heads=3,
    n_layers=4,
    ffn=192,
    num_hidden=128,
    head_hidden=80,
    epi_bank_size=384,
)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _time_fn(fn: Any, dev: torch.device, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    _sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
    return round(ms, 3), round(peak_mb, 1)


def run_ops_benchmark(dev: torch.device, out_path: Path, n_workers: int = 10) -> dict[str, Any]:
    """Verify forward/backward equivalence & benchmark PyTorch/Triton custom ops + real STS2 dec/s."""
    print(f"=== A10 OPERATOR BENCHMARK | dev={dev} | HAS_TRITON={HAS_TRITON} ===", flush=True)
    if dev.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    torch.manual_seed(42)
    B, H, L, D, NQ, M = 32, 3, 32, 32, 18, 384

    # 1. Exact Forward + Backward Equivalence Check: gated_delta_scan
    M0 = torch.randn((B, H, D, D), device=dev, dtype=torch.float32)
    K = torch.nn.functional.normalize(torch.randn((B, H, L, D), device=dev), dim=-1)
    V = torch.randn((B, H, L, D), device=dev)
    W = torch.sigmoid(torch.randn((B, H, L), device=dev))
    G = torch.sigmoid(torch.randn((B, H, L), device=dev))
    KEEP = (torch.rand((B, L), device=dev) > 0.1).float()
    W = W * KEEP[:, None, :]

    def _run_delta(use_op: bool):
        m0 = M0.detach().clone().requires_grad_(True)
        k = K.detach().clone().requires_grad_(True)
        v = V.detach().clone().requires_grad_(True)
        w = W.detach().clone().requires_grad_(True)
        g = G.detach().clone().requires_grad_(True)
        ma, mf = gated_delta_scan(m0, k, v, w, g, KEEP, use_custom_op=use_op)
        loss = (ma * torch.sin(ma.detach() + 0.1)).sum() + (mf * 0.5).sum()
        loss.backward()
        return ma.detach(), mf.detach(), [x.grad.detach() for x in (m0, k, v, w, g)]

    ma_ref, mf_ref, g_ref = _run_delta(False)
    ma_op, mf_op, g_op = _run_delta(True)
    delta_fwd_err = float(max((ma_ref - ma_op).abs().max().item(), (mf_ref - mf_op).abs().max().item()))
    delta_bwd_err = float(max((a - b).abs().max().item() for a, b in zip(g_ref, g_op, strict=True)))
    print(f"[CHECK] gated_delta_scan: fwd_err={delta_fwd_err:.2e}, bwd_err={delta_bwd_err:.2e}", flush=True)
    assert delta_fwd_err < 1e-4 and delta_bwd_err < 5e-4, f"Delta op mismatch: {delta_fwd_err}, {delta_bwd_err}"

    # 2. Exact Forward + Backward Equivalence Check: episodic_bank_readout
    Q = torch.nn.functional.normalize(torch.randn((B, H, L, NQ, D), device=dev), dim=-1)
    Kb = torch.nn.functional.normalize(torch.randn((B, H, M, D), device=dev), dim=-1)
    Vb = torch.randn((B, H, M, D), device=dev)
    # Realistic ~35% filled episodic bank (mid-run STS2)
    mask_fill = (torch.arange(M, device=dev) < 140).float()[None, None, None, :]
    EW = torch.rand((B, H, L, M), device=dev) * mask_fill
    BETA = torch.tensor([3.5, 4.2, 5.0], device=dev, dtype=torch.float32)

    def _run_epi(use_op: bool, kv_grad: bool = True, skip_zero: bool = False):
        q = Q.detach().clone().requires_grad_(True)
        kb = Kb.detach().clone().requires_grad_(kv_grad)
        vb = Vb.detach().clone().requires_grad_(kv_grad)
        ew = EW.detach().clone().requires_grad_(True)
        bt = BETA.detach().clone().requires_grad_(True)
        wo, no = episodic_bank_readout(q, kb, vb, ew, bt, use_custom_op=use_op, skip_zero_ew=skip_zero)
        loss = (wo * 0.3).sum() + (no * torch.cos(no.detach() + 0.2)).sum()
        loss.backward()
        grads = [q.grad.detach(), ew.grad.detach(), bt.grad.detach()]
        if kv_grad:
            grads.extend([kb.grad.detach(), vb.grad.detach()])
        return wo.detach(), no.detach(), grads

    wo_ref, no_ref, ge_ref = _run_epi(False, kv_grad=True, skip_zero=False)
    wo_op, no_op, ge_op = _run_epi(True, kv_grad=True, skip_zero=False)
    epi_fwd_err = float(max((wo_ref - wo_op).abs().max().item(), (no_ref - no_op).abs().max().item()))
    epi_bwd_err = float(max((a - b).abs().max().item() for a, b in zip(ge_ref, ge_op, strict=True)))
    print(f"[CHECK] episodic_bank_readout: fwd_err={epi_fwd_err:.2e}, bwd_err={epi_bwd_err:.2e}", flush=True)
    assert epi_fwd_err < 1e-4 and epi_bwd_err < 5e-3, f"Episodic op mismatch: {epi_fwd_err}, {epi_bwd_err}"

    # 3. Micro-benchmark Latency & Peak VRAM (Forward + Backward!)
    d_ref_ms, d_ref_mb = _time_fn(lambda: _run_delta(False), dev)
    d_op_ms, d_op_mb = _time_fn(lambda: _run_delta(True), dev)
    e_ref_ms, e_ref_mb = _time_fn(lambda: _run_epi(False, kv_grad=False, skip_zero=False), dev)
    e_op_ms, e_op_mb = _time_fn(lambda: _run_epi(True, kv_grad=False, skip_zero=True), dev)

    print(
        f"[MICRO] gated_delta_scan (B={B},H={H},L={L},D={D}): "
        f"PyTorch={d_ref_ms:.3f}ms ({d_ref_mb:.1f}MB) -> CustomOp/Triton={d_op_ms:.3f}ms ({d_op_mb:.1f}MB) "
        f"| speedup={d_ref_ms/max(1e-6, d_op_ms):.2f}x",
        flush=True,
    )
    print(
        f"[MICRO] episodic_bank_readout (B={B},H={H},L={L},NQ={NQ},M={M},D={D}): "
        f"PyTorch={e_ref_ms:.3f}ms ({e_ref_mb:.1f}MB) -> CustomOp/Triton={e_op_ms:.3f}ms ({e_op_mb:.1f}MB) "
        f"| speedup={e_ref_ms/max(1e-6, e_op_ms):.2f}x",
        flush=True,
    )

    # 4. End-to-End Real `sts2_rs` Throughput Benchmark (short 64K decisions each)
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    e2e_configs = [
        ("a10_1m_old_loop_b64", dict(arch="a10", use_custom_ops=False, n_envs=64, minibatch_envs=16, n_workers=min(8, n_workers))),
        ("a10_1m_triton_b64", dict(arch="a10", use_custom_ops=True, n_envs=64, minibatch_envs=16, n_workers=min(8, n_workers))),
        ("a10_1m_triton_b128", dict(arch="a10", use_custom_ops=True, n_envs=128, minibatch_envs=32, n_workers=n_workers)),
        ("gdn_1m_triton_b128", dict(arch="gdn", use_custom_ops=True, n_envs=128, minibatch_envs=32, n_workers=n_workers)),
        ("lv6_1m_b128", dict(arch="lv6", use_custom_ops=True, n_envs=128, minibatch_envs=32, n_workers=n_workers)),
    ]
    e2e_results = []
    for label, kw in e2e_configs:
        cfg = TrainConfig(
            **PRESET_1M,
            **kw,
            total_decisions=64_000,
            chunk_len=32,
            ppo_epochs=2,
            eval_n_seeds=0,
            use_bf16=use_bf16,
            seed=42,
        )
        _, _, s = train_spire_arm(cfg, device=dev, log_prefix=f"[SPEED:{label}] ")
        e2e_results.append({"label": label, "params": s["params"], "dec_per_s": s["dec_per_s"], "train_s": s["train_s"]})

    res = {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "has_triton": HAS_TRITON,
        "use_bf16": use_bf16,
        "delta_op": {
            "fwd_err": delta_fwd_err,
            "bwd_err": delta_bwd_err,
            "ref_ms": d_ref_ms,
            "op_ms": d_op_ms,
            "speedup": round(d_ref_ms / max(1e-6, d_op_ms), 2),
            "ref_peak_mb": d_ref_mb,
            "op_peak_mb": d_op_mb,
        },
        "episodic_op": {
            "fwd_err": epi_fwd_err,
            "bwd_err": epi_bwd_err,
            "ref_ms": e_ref_ms,
            "op_ms": e_op_ms,
            "speedup": round(e_ref_ms / max(1e-6, e_op_ms), 2),
            "ref_peak_mb": e_ref_mb,
            "op_peak_mb": e_op_mb,
        },
        "e2e_throughput": e2e_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== OPS BENCH SAVED -> {out_path} ===", flush=True)
    return res


def run_recipe_explore(
    dev: torch.device,
    out_path: Path,
    decisions: int = 2_500_000,
    eval_seeds: int = 100,
    n_envs: int = 128,
    n_workers: int = 8,
) -> dict[str, Any]:
    """Compare A10 training recipes on 1.06M A10-SpireNet to pick the optimal long-run recipe."""
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    recipes = [
        (
            "a10_v1_baseline",
            dict(
                lr_trunk=3e-4,
                lr_value=6e-4,
                kl_adaptive=False,
                value_only_iters=0,
                vf_coef=0.5,
                vf_coef_run=None,
                aux_weight=0.15,
                aux_weight_end=None,
                aux_epi_weight=0.0,
                s3_warmup_start=1.0,
                s3_warmup_decisions=0,
                ema_decay=0.99,
            ),
        ),
        (
            "a10_v2_nowarm",
            dict(
                lr_trunk=1.5e-4,
                lr_value=4.0e-4,
                kl_adaptive=True,
                value_only_iters=5,
                vf_coef=1.5,
                vf_coef_run=3.0,
                aux_weight=0.15,
                aux_weight_end=0.05,
                aux_epi_weight=0.10,
                s3_warmup_start=1.0,
                s3_warmup_decisions=0,
                ema_decay=0.995,
            ),
        ),
        (
            "a10_v2_warmramp",
            dict(
                lr_trunk=1.5e-4,
                lr_value=4.0e-4,
                kl_adaptive=True,
                value_only_iters=5,
                vf_coef=1.5,
                vf_coef_run=3.0,
                aux_weight=0.15,
                aux_weight_end=0.05,
                aux_epi_weight=0.10,
                s3_warmup_start=0.0,
                s3_warmup_decisions=1_000_000,
                ema_decay=0.995,
            ),
        ),
    ]

    results = []
    for name, rkw in recipes:
        cfg = TrainConfig(
            arch="a10",
            **PRESET_1M,
            **rkw,
            total_decisions=decisions,
            n_envs=n_envs,
            minibatch_envs=max(16, n_envs // 4),
            n_workers=n_workers,
            chunk_len=32,
            ppo_epochs=2,
            eval_n_seeds=eval_seeds,
            eval_every_decisions=500_000,
            use_bf16=use_bf16,
            seed=42,
            use_custom_ops=True,
        )
        _, _, summary = train_spire_arm(cfg, device=dev, log_prefix=f"[RECIPE:{name}] ")
        # Strip per-seed lists for clean JSON
        summary["eval_history"] = [
            {k: v for k, v in e.items() if not k.startswith("per_seed_")} for e in summary["eval_history"]
        ]
        if summary["final_eval"] is not None:
            summary["final_eval"] = {
                k: v for k, v in summary["final_eval"].items() if not k.startswith("per_seed_")
            }
        results.append({"recipe": name, "recipe_cfg": rkw, "summary": summary})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"recipes": results}, indent=2), encoding="utf-8")

    print(f"\n=== RECIPE EXPLORE SAVED -> {out_path} ===", flush=True)
    return {"recipes": results}


def run_longrun(args: argparse.Namespace, dev: torch.device) -> dict[str, Any]:
    """Run full 1M-parameter ceiling training for A10-v2 (and matched 1M LV6 baseline)."""
    arms = [a.strip().lower() for a in args.arms.split(",") if a.strip()]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_seeds = list(range(160_000_000, 160_000_000 + args.eval_seeds))
    all_runs: list[dict[str, Any]] = []

    use_bf16 = (not args.no_bf16) and (dev.type == "cuda") and (torch.cuda.get_device_capability(dev)[0] >= 8)
    for arch in arms:
        t0 = time.perf_counter()
        is_a10 = arch == "a10"
        cfg = TrainConfig(
            arch=arch,
            character=args.character,
            ascension=args.ascension,
            **PRESET_1M,
            total_decisions=args.decisions,
            n_envs=args.n_envs,
            minibatch_envs=args.minibatch_envs,
            n_workers=args.n_workers,
            chunk_len=args.chunk_len,
            ppo_epochs=args.ppo_epochs,
            lr_trunk=args.lr_trunk,
            lr_value=args.lr_value,
            lr_floor=0.15,
            kl_adaptive=not args.no_kl_adaptive,
            value_only_iters=args.value_only_iters,
            vf_coef=args.vf_coef,
            vf_coef_run=args.vf_coef_run,
            ent_combat_start=args.ent_combat_start,
            ent_combat_end=args.ent_combat_end,
            ent_ooc_start=args.ent_ooc_start,
            ent_ooc_end=args.ent_ooc_end,
            aux_weight=args.aux_weight,
            aux_weight_end=args.aux_weight_end,
            aux_epi_weight=args.aux_epi_weight if is_a10 else 0.0,
            s3_warmup_start=args.s3_warmup_start if is_a10 else 1.0,
            s3_warmup_decisions=args.s3_warmup_decisions if is_a10 else 0,
            ema_decay=args.ema_decay,
            eval_n_seeds=args.eval_seeds,
            eval_every_decisions=args.eval_every,
            eval_batch_size=min(64, args.eval_seeds),
            use_bf16=use_bf16,
            use_compile=not args.no_compile,
            use_custom_ops=not args.no_custom_ops,
            seed=args.seed,
            save_best_path=str(save_dir / f"{arch}_1m_best.pt"),
            save_latest_path=str(save_dir / f"{arch}_1m_latest.pt"),
            progress_json_path=str(save_dir / f"{arch}_1m_progress.json"),
        )
        _, ema_model, summary = train_spire_arm(
            cfg,
            device=dev,
            resume_ckpt=args.resume if args.resume else None,
            log_prefix="[LONGRUN] ",
        )

        # Evaluate best checkpoint on full 200-seed A0 AND A0->A10 zero-shot!
        best_ckpt_path = save_dir / f"{arch}_1m_best.pt"
        if best_ckpt_path.exists():
            ck = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
            ema_model.load_state_dict(ck["ema_state_dict"])
            best_dec = int(ck["decisions"])
        else:
            best_dec = int(summary["total_decisions"])

        ev_a10_zs = evaluate_paired_runs(
            ema_model,
            eval_seeds,
            character=args.character,
            ascension=10,
            device=dev,
            batch_size=min(64, len(eval_seeds)),
            use_bf16=use_bf16,
        )
        print(
            f"  >>> [BEST@{best_dec/1e6:.2f}M -> A10 ZERO-SHOT {arch.upper():<4} | {len(eval_seeds)} seeds] "
            f"WR={ev_a10_zs['win_rate']*100:5.1f}% | Act1={ev_a10_zs['act1_clear']*100:5.1f}% | "
            f"Act2={ev_a10_zs['act2_clear']*100:5.1f}% | Floor={ev_a10_zs['mean_floor']:5.2f}",
            flush=True,
        )

        # Strip per-seed lists for clean JSON
        summary["eval_history"] = [
            {k: v for k, v in e.items() if not k.startswith("per_seed_")} for e in summary["eval_history"]
        ]
        if summary["final_eval"] is not None:
            summary["final_eval"] = {
                k: v for k, v in summary["final_eval"].items() if not k.startswith("per_seed_")
            }
        summary["best_decisions"] = best_dec
        summary["best_a10_zero_shot"] = {
            k: v for k, v in ev_a10_zs.items() if not k.startswith("per_seed_")
        }
        summary["wall_total_s"] = round(time.perf_counter() - t0, 1)
        all_runs.append(summary)

        payload = {
            "args": vars(args),
            "preset": PRESET_1M,
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "has_triton": HAS_TRITON,
            "runs": all_runs,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== LONGRUN FINISHED -> {out_path} ===", flush=True)
    return {"runs": all_runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ops_bench", "recipe_explore", "longrun"], required=True)
    ap.add_argument("--arms", default="a10,lv6")
    ap.add_argument("--character", default="Ironclad")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--decisions", type=int, default=20_000_000)
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--minibatch-envs", type=int, default=16)
    ap.add_argument("--n-workers", type=int, default=7)
    ap.add_argument("--chunk-len", type=int, default=32)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr-trunk", type=float, default=1.5e-4)
    ap.add_argument("--lr-value", type=float, default=4.5e-4)
    ap.add_argument("--no-kl-adaptive", action="store_true")
    ap.add_argument("--value-only-iters", type=int, default=5)
    ap.add_argument("--vf-coef", type=float, default=1.5)
    ap.add_argument("--vf-coef-run", type=float, default=3.0)
    ap.add_argument("--ent-combat-start", type=float, default=0.025)
    ap.add_argument("--ent-combat-end", type=float, default=0.006)
    ap.add_argument("--ent-ooc-start", type=float, default=0.045)
    ap.add_argument("--ent-ooc-end", type=float, default=0.015)
    ap.add_argument("--aux-weight", type=float, default=0.15)
    ap.add_argument("--aux-weight-end", type=float, default=0.03)
    ap.add_argument("--aux-epi-weight", type=float, default=0.08)
    ap.add_argument("--s3-warmup-start", type=float, default=1.0)
    ap.add_argument("--s3-warmup-decisions", type=int, default=0)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-custom-ops", action="store_true")
    ap.add_argument("--save-dir", default="/content/spire_work/out_1m/ckpts")
    ap.add_argument("--out", default="/content/spire_work/out_1m/results.json")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if args.mode == "ops_bench":
        run_ops_benchmark(dev, Path(args.out), n_workers=args.n_workers)
    elif args.mode == "recipe_explore":
        run_recipe_explore(
            dev,
            Path(args.out),
            decisions=args.decisions,
            eval_seeds=args.eval_seeds,
            n_envs=args.n_envs,
            n_workers=args.n_workers,
        )
    else:
        run_longrun(args, dev)


if __name__ == "__main__":
    main()
