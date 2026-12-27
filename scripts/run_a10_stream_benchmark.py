"""A10 (`TriMemoryTransformer`) vs Frontier Sequence Models (`M0-Full`, `M0-Window`, `M1-GDN`, `M2-Titans`) Runner.

Trains and evaluates pure-token sequence models (`1m -> 10m -> 45m` scales) on Domain 5 (`RuleShift-Stream`):
  - **S1**: Zero-Shot Compositional Affine Induction (over distractor gap > 4*W_loc = 128)
  - **S2**: High-Rank F_23 Nonlinear 1-Shot + Silent Mid-Stream Rule-Shift Overwrite (`pre` & `post`)
  - **S3**: Continual Zero-Forgetting across intervening worlds at `T=512`, **`T=2048` (`4x`)**, **`T=4096` (`8x`)**!
  - **S4**: Hybrid Regular (zero-shot) + Cursed Exceptions (1-shot override) Synergy (`reg`, `exc`, `harmonic`)
  - **S5**: 30% Corrupted Label Noise Resilience

Example (NVIDIA L4 / A100 1M 7-way showdown):
  python scripts/run_a10_stream_benchmark.py --scale 1m --models M0-Full,M0-Window,M1-GDN,M2-Titans,A10-Full,A10-NoEpi,A10-NoScratch --steps 3000 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.stream import (
    VOCAB_SIZE,
    StreamLanguageModel,
    build_stream_model,
    sample_stream_batch,
)


def _masked_ce_and_acc(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    """Compute exact token accuracy and cross-entropy over `mask > 0` positions."""
    m = mask > 0.0
    if not bool(m.any()):
        return 0.0, 0.0
    sel_logits = logits[m]
    sel_tgt = targets[m]
    loss = float(F.cross_entropy(sel_logits.float(), sel_tgt).item())
    acc = float((sel_logits.argmax(dim=-1) == sel_tgt).float().mean().item())
    return loss, acc


def _select_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype:
    if not use_amp or device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


@torch.no_grad()
def evaluate_stream_model(
    model: StreamLanguageModel,
    *,
    device: torch.device,
    eval_batches: int = 8,
    eval_bs: int = 32,
    use_bf16: bool = True,
    seed: int = 99_000,
    extrap_lengths: tuple[int, ...] = (2048, 4096),
) -> dict:
    """Run all 5 strictly held-out RuleShift-Stream exams + 4x/8x length-extrapolation streaming exams."""
    model.eval()
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    metrics: dict[str, float] = {}

    for ti, task in enumerate(("S1", "S2", "S3", "S4", "S5")):
        rng = np.random.default_rng(seed + ti * 1000)
        tot_acc, tot_a, tot_b, n_tot, n_a, n_b = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for _ in range(eval_batches):
            b = sample_stream_batch(eval_bs, seq_len=512, task=task, split="eval", rng=rng, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model(b.tokens[:, :-1])
            preds = logits.argmax(dim=-1)
            tgt = b.tokens[:, 1:]
            correct = (preds == tgt).float()
            m_all = (b.loss_mask[:, 1:] > 0.0).float()
            m_a = (b.sub_mask_a[:, 1:] > 0.0).float()
            m_b = (b.sub_mask_b[:, 1:] > 0.0).float()
            tot_acc += float((correct * m_all).sum().item())
            n_tot += float(m_all.sum().item())
            tot_a += float((correct * m_a).sum().item())
            n_a += float(m_a.sum().item())
            tot_b += float((correct * m_b).sum().item())
            n_b += float(m_b.sum().item())

        acc_all = tot_acc / max(1.0, n_tot)
        acc_a = tot_a / max(1.0, n_a) if n_a > 0 else 0.0
        acc_b = tot_b / max(1.0, n_b) if n_b > 0 else 0.0
        metrics[f"{task}_acc"] = acc_all
        if task == "S2":
            metrics["S2_pre"] = acc_a
            metrics["S2_post_shift"] = acc_b
        elif task == "S3":
            metrics["S3_512_inter"] = acc_a
            metrics["S3_512_w0_ret"] = acc_b
        elif task == "S4":
            metrics["S4_reg_zs"] = acc_a
            metrics["S4_exc_1s"] = acc_b
            metrics["S4_harm"] = (2.0 * acc_a * acc_b / (acc_a + acc_b)) if (acc_a + acc_b) > 1e-6 else 0.0

    for ext_len in extrap_lengths:
        rng = np.random.default_rng(seed + 50_000 + ext_len)
        ext_bs = max(4, min(16, eval_bs // 2))
        ext_batches = max(2, eval_batches // 2)
        tot_a, tot_b, n_a, n_b = 0.0, 0.0, 0.0, 0.0
        t0 = time.perf_counter()
        for _ in range(ext_batches):
            b = sample_stream_batch(ext_bs, seq_len=ext_len, task="S3", split="eval", rng=rng, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model.forward_streaming(b.tokens[:, :-1])
            preds = logits.argmax(dim=-1)
            tgt = b.tokens[:, 1:]
            correct = (preds == tgt).float()
            m_a = (b.sub_mask_a[:, 1:] > 0.0).float()
            m_b = (b.sub_mask_b[:, 1:] > 0.0).float()
            tot_a += float((correct * m_a).sum().item())
            n_a += float(m_a.sum().item())
            tot_b += float((correct * m_b).sum().item())
            n_b += float(m_b.sum().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        metrics[f"S3_{ext_len}_inter"] = tot_a / max(1.0, n_a)
        metrics[f"S3_{ext_len}_w0_ret"] = tot_b / max(1.0, n_b)
        metrics[f"S3_{ext_len}_tok_per_s"] = float(ext_batches * ext_bs * ext_len) / max(1e-6, dt_s)

    ext_key = f"S3_{extrap_lengths[0]}_w0_ret" if extrap_lengths else "S3_512_w0_ret"
    metrics["composite"] = float(
        np.mean(
            [
                metrics["S1_acc"],
                metrics["S2_post_shift"],
                metrics[ext_key],
                metrics["S4_harm"],
                metrics["S5_acc"],
            ]
        )
    )
    model.train()
    return metrics


def train_and_eval_one(
    arch: str,
    *,
    scale: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float | None,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    eval_batches: int,
    extrap_lengths: tuple[int, ...],
    use_compile: bool = True,
    aux_lm_weight: float = 0.1,
    epi_bank_size: int | None = None,
) -> dict:
    from ruleshift.stream.benchmark import PAD_TOK

    torch.manual_seed(seed)
    np.random.seed(seed)
    use_ckpt = scale in ("45m", "50m")
    overrides: dict = {}
    if epi_bank_size is not None:
        overrides["epi_bank_size"] = int(epi_bank_size)
    model = build_stream_model(arch, scale=scale, grad_checkpoint=use_ckpt, **overrides).to(device)
    n_params = model.num_parameters()

    # Keep an eager handle for exact chunk-streaming evaluation (`forward_streaming`).
    train_model = model
    if use_compile and device.type == "cuda":
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i])

    # Identical muP-scaled AdamW applied to ALL architectures:
    base_lr = 1.5e-3 if lr is None else lr
    d = model.cfg.d_model
    hidden_lr = base_lr / ((d / 128.0) ** 0.35)
    hidden_params, scalar_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if sum(s > 1 for s in p.shape) >= 2 and "tok_emb" not in name and "lm_head" not in name:
            hidden_params.append(p)
        else:
            scalar_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": hidden_params, "lr": hidden_lr, "base_lr": hidden_lr, "weight_decay": 0.02},
            {"params": scalar_params, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    warmup = max(50, steps // 15)
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    train_rng = np.random.default_rng(seed * 1000 + 7)

    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    log_every = max(100, steps // 6)
    ema_loss = 0.0
    ema_acc = 0.0
    model.train()

    def _make_batch_cpu():
        return sample_stream_batch(batch_size, seq_len=seq_len, task="mixed", split="train", rng=train_rng, device="cpu")

    with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
        fut = prefetch_ex.submit(_make_batch_cpu)
        for step in range(1, steps + 1):
            if step <= warmup:
                mult = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, steps - warmup))
                mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * mult
            cur_lr = opt.param_groups[0]["lr"]

            b_cpu = fut.result()
            if step < steps:
                fut = prefetch_ex.submit(_make_batch_cpu)

            tokens_d = b_cpu.tokens.to(device, non_blocking=True)
            mask_d = b_cpu.loss_mask.to(device, non_blocking=True)
            inp = tokens_d[:, :-1]
            tgt = tokens_d[:, 1:]
            mask = mask_d[:, 1:]
            if aux_lm_weight > 0.0:
                w_eff = mask + aux_lm_weight * ((tgt != PAD_TOK) & (mask == 0.0)).float()
            else:
                w_eff = mask

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = train_model(inp)
                ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view_as(tgt)
                loss = (ce * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            with torch.no_grad():
                m_pos = mask > 0.0
                if bool(m_pos.any()):
                    acc_val = float((logits.argmax(dim=-1)[m_pos] == tgt[m_pos]).float().mean().item())
                    ans_loss_val = float(ce[m_pos].mean().item())
                else:
                    acc_val = 0.0
                    ans_loss_val = float(loss.item())
                ema_loss = ans_loss_val if step == 1 else (0.95 * ema_loss + 0.05 * ans_loss_val)
                ema_acc = acc_val if step == 1 else (0.95 * ema_acc + 0.05 * acc_val)

            if step % log_every == 0 or step == steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                tok_s = (step * batch_size * seq_len) / max(1e-6, dt)
                print(
                    f"  [{arch:<20} {scale} s={seed}] step {step:5d}/{steps} | ans_loss={ema_loss:.3f} | "
                    f"train_acc={ema_acc*100:5.1f}% | lr={cur_lr:.2e} | {tok_s/1e3:5.1f}k tok/s | {dt:5.1f}s",
                    flush=True,
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    if use_compile and device.type == "cuda":
        for i in range(len(model.blocks)):
            if hasattr(model.blocks[i], "_orig_mod"):
                model.blocks[i] = model.blocks[i]._orig_mod

    metrics = evaluate_stream_model(
        model, device=device, eval_batches=eval_batches, eval_bs=min(32, batch_size),
        use_bf16=use_bf16, seed=99_000 + seed, extrap_lengths=extrap_lengths,
    )
    res = {
        "arch": arch,
        "scale": scale,
        "params": n_params,
        "epi_bank_size": model.cfg.epi_bank_size,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "seed": seed,
        "aux_lm_weight": aux_lm_weight,
        "train_s": round(train_s, 1),
        "train_tok_per_s": round((steps * batch_size * seq_len) / max(1e-6, train_s), 1),
        "final_train_loss": round(ema_loss, 4),
        "metrics": metrics,
    }
    ext_str = " | ".join(
        f"S3@{L}={metrics[f'S3_{L}_w0_ret']*100:4.1f}% (int={metrics[f'S3_{L}_inter']*100:4.1f}%)"
        for L in extrap_lengths
    )
    print(
        f"\n>>> [{arch:<20} | {scale} | s={seed} | params={n_params:10,d} | {train_s:5.1f}s | {res['train_tok_per_s']/1e3:5.1f}k tok/s]\n"
        f"    S1={metrics['S1_acc']*100:5.1f}% | S2 pre={metrics['S2_pre']*100:5.1f}% post={metrics['S2_post_shift']*100:5.1f}%\n"
        f"    S3@512 W0={metrics['S3_512_w0_ret']*100:5.1f}% | {ext_str}\n"
        f"    S4 reg={metrics['S4_reg_zs']*100:5.1f}% exc={metrics['S4_exc_1s']*100:5.1f}% HM={metrics['S4_harm']*100:5.1f}% | S5(Noise30%)={metrics['S5_acc']*100:5.1f}%\n"
        f"    COMPOSITE = {metrics['composite']*100:5.1f}%",
        flush=True,
    )
    return res


def _aggregate_by_arch(results: list[dict]) -> dict[str, dict]:
    by_arch: dict[str, list[dict]] = {}
    for r in results:
        by_arch.setdefault(r["arch"], []).append(r)
    agg: dict[str, dict] = {}
    for arch, runs in by_arch.items():
        metric_keys = list(runs[0]["metrics"].keys())
        mean_m: dict[str, float] = {}
        std_m: dict[str, float] = {}
        for k in metric_keys:
            vals = [float(r["metrics"][k]) for r in runs]
            mean_m[k] = float(np.mean(vals))
            std_m[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg[arch] = {
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "params": runs[0]["params"],
            "mean": mean_m,
            "std": std_m,
        }
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="1m", choices=("debug", "1m", "10m", "45m"))
    ap.add_argument("--models", default="M0-Full,M0-Full-NoPE-Matched,M0-Window,M1-GDN,M2-Titans,A10-Full")
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--aux-lm-weight", type=float, default=0.1)
    ap.add_argument("--epi-bank-size", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--extrap", default="2048,4096")
    ap.add_argument("--seed", type=int, default=42, help="Single seed (ignored if --seeds is set)")
    ap.add_argument("--seeds", default="", help="Comma-separated multi-seed list, e.g. 42,123,777")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", default="a10_stream_results.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    elif device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    extrap = tuple(int(x.strip()) for x in args.extrap.split(",") if x.strip())
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds.strip() else [args.seed]

    print(
        f"=== FAIR RULESHIFT-STREAM AUDIT | scale={args.scale} | device={device} | steps={args.steps} "
        f"| bs={args.batch_size} | T={args.seq_len} | aux_lm={args.aux_lm_weight} | seeds={seeds} | epi_bank={args.epi_bank_size} ===",
        flush=True,
    )
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    results = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arch in models:
            results.append(
                train_and_eval_one(
                    arch,
                    scale=args.scale,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    lr=args.lr,
                    seed=seed,
                    device=device,
                    use_bf16=(not args.no_bf16),
                    eval_batches=args.eval_batches,
                    extrap_lengths=extrap,
                    use_compile=(not args.no_compile),
                    aux_lm_weight=args.aux_lm_weight,
                    epi_bank_size=args.epi_bank_size,
                )
            )
            agg = _aggregate_by_arch(results)
            payload = {
                "scale": args.scale,
                "device": str(device),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "seeds": seeds,
                "aux_lm_weight": args.aux_lm_weight,
                "epi_bank_size": args.epi_bank_size,
                "results": results,
                "summary_by_arch": agg,
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== MULTI-SEED SUMMARY (mean +/- std) ===", flush=True)
    for arch, s in _aggregate_by_arch(results).items():
        m, sd = s["mean"], s["std"]
        ext_k = f"S3_{extrap[0]}_w0_ret" if extrap else "S3_512_w0_ret"
        print(
            f"  {arch:<22} ({s['params']:9,d}) | Comp={m['composite']*100:5.1f}+/-{sd['composite']*100:4.1f}% "
            f"| S1={m['S1_acc']*100:4.1f}+/-{sd['S1_acc']*100:3.1f} "
            f"| S2p={m['S2_post_shift']*100:4.1f}+/-{sd['S2_post_shift']*100:3.1f} "
            f"| {ext_k}={m[ext_k]*100:4.1f}+/-{sd[ext_k]*100:3.1f} "
            f"| S4H={m['S4_harm']*100:4.1f}+/-{sd['S4_harm']*100:3.1f} "
            f"| S5={m['S5_acc']*100:4.1f}+/-{sd['S5_acc']*100:3.1f}",
            flush=True,
        )
    print(f"\nSaved fair audit results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
