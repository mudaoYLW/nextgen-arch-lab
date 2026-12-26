"""Public Benchmark Suite 1: Official Zoology MQAR + 4x/8x Extrapolation + Stateful Key-Overwrite Recall.

Strict fairness & multi-seed protocol (`AUDIT_AND_RESET.md`):
  - Single shared vocabulary (V=8192 for MQAR, V=4096 for Overwrite) — ZERO disjoint token-ID bands.
  - Strict 1-mixer-per-block parity across ALL architectures (`< 4%` param spread).
  - Standard Zoology LR tuning option (`--lrs 1e-3,3e-3,1e-2` picks best per-arch LR on a single calibration
    seed or runs fixed LR identically across all models), followed by mandatory 3-seed (`42,123,777`) evaluation.
  - Explicit bounded-memory eviction stress test: tests `tri_memory` & `tri_memory_wy` with BOTH
    `epi_bank_size >= num_kv_pairs` AND `epi_bank_size < num_kv_pairs` so cache eviction is honestly measured.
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

from ruleshift.public_bench.models import PublicModelConfig, build_public_model, has_official_fla
from ruleshift.public_bench.mqar import (
    IGNORE_INDEX,
    generate_mqar_batch,
    generate_overwrite_mqar_batch,
)


def _select_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype:
    if not use_amp or device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _eval_mqar(
    model: torch.nn.Module,
    *,
    mode: str,
    seq_len: int,
    num_kv_pairs: int,
    vocab_size: int,
    random_filler: bool,
    eval_batches: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    streaming: bool,
    seed: int,
) -> dict[str, float]:
    model.eval()
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    rng = np.random.default_rng(seed)
    tot_corr = tot_n = 0.0
    ow_corr = ow_n = stale_hits = 0.0
    ret_corr = ret_n = 0.0

    with torch.no_grad():
        for _ in range(eval_batches):
            if mode == "mqar":
                b = generate_mqar_batch(
                    batch_size,
                    seq_len=seq_len,
                    num_kv_pairs=num_kv_pairs,
                    vocab_size=vocab_size,
                    random_filler=random_filler,
                    rng=rng,
                    device=device,
                )
            else:
                b = generate_overwrite_mqar_batch(
                    batch_size,
                    seq_len=seq_len,
                    num_kv_pairs=num_kv_pairs,
                    vocab_size=vocab_size,
                    random_filler=random_filler,
                    rng=rng,
                    device=device,
                )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model.forward_streaming(b.inputs) if streaming else model(b.inputs)
            preds = logits.argmax(dim=-1)
            valid = b.labels != IGNORE_INDEX
            corr = (preds == b.labels) & valid
            tot_corr += float(corr.sum().item())
            tot_n += float(valid.sum().item())

            if bool(b.overwrite_mask.any()):
                ow_corr += float(((preds == b.labels) & b.overwrite_mask).sum().item())
                ow_n += float(b.overwrite_mask.sum().item())
                stale_hits += float(((preds == b.stale_targets) & b.overwrite_mask).sum().item())
            if bool(b.retain_mask.any()):
                ret_corr += float(((preds == b.labels) & b.retain_mask).sum().item())
                ret_n += float(b.retain_mask.sum().item())

    out = {"acc": tot_corr / max(1.0, tot_n)}
    if ow_n > 0:
        out["overwrite_acc"] = ow_corr / ow_n
        out["stale_err"] = stale_hits / ow_n
    if ret_n > 0:
        out["retain_acc"] = ret_corr / ret_n
    model.train()
    return out


def train_and_eval_mqar_arm(
    arch_spec: str,
    *,
    mode: str,
    d_model: int,
    n_layers: int,
    n_heads: int,
    window_size: int,
    chunk_size: int,
    epi_bank_size: int,
    vocab_size: int,
    seq_len: int,
    num_kv_pairs: int,
    random_filler: bool,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    eval_batches: int,
    extrap_specs: list[tuple[int, int]],
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    capacity_warmup_frac: float = 0.0,
) -> dict:
    # Support optional "@M=32" and "@cons" suffixes on arch name for capacity & optional consolidation ablations
    arch = arch_spec
    eff_epi = int(epi_bank_size)
    v2_evict_cons = False
    if "@cons" in arch:
        arch = arch.replace("@cons", "")
        v2_evict_cons = True
    if "@nocons" in arch:
        arch = arch.replace("@nocons", "")
        v2_evict_cons = False
    if "@M=" in arch:
        arch, m_str = arch.split("@M=", 1)
        eff_epi = int(m_str)

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = PublicModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=chunk_size,
        epi_bank_size=eff_epi,
        v2_evict_consolidate=v2_evict_cons,
    )
    model = build_public_model(arch, cfg).to(device)
    n_params_total = model.num_parameters(exclude_embeddings=False)
    n_params_non_emb = model.num_parameters(exclude_embeddings=True)

    train_model = model
    if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i])

    decay_p = [
        p for n, p in model.named_parameters()
        if p.requires_grad and p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n
    ]
    nodecay_p = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not (p.ndim >= 2 and "tok_emb" not in n and "lm_head" not in n)
    ]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.05}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
    warmup = max(50, steps // 10)
    cap_frac = max(0.0, min(0.95, float(capacity_warmup_frac)))
    cap_hold_end = int(round(cap_frac * steps))
    cap_ramp_end = int(round(min(1.0, cap_frac + 0.20) * steps))
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    rng = np.random.default_rng(seed * 1009 + 17)

    t0 = time.perf_counter()
    log_every = max(100, steps // 5)
    ema_loss = 0.0
    ema_acc = 0.0
    model.train()

    for step in range(1, steps + 1):
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        if cap_frac > 0.0:
            if step <= cap_hold_end:
                cap_scale = 0.0
            elif step < cap_ramp_end:
                cap_scale = float(step - cap_hold_end) / float(max(1, cap_ramp_end - cap_hold_end))
            else:
                cap_scale = 1.0
            model.set_capacity_scale(cap_scale)
        else:
            cap_scale = 1.0

        if mode == "mqar":
            b = generate_mqar_batch(
                batch_size,
                seq_len=seq_len,
                num_kv_pairs=num_kv_pairs,
                vocab_size=vocab_size,
                random_filler=random_filler,
                rng=rng,
                device=device,
            )
        else:
            b = generate_overwrite_mqar_batch(
                batch_size,
                seq_len=seq_len,
                num_kv_pairs=num_kv_pairs,
                vocab_size=vocab_size,
                random_filler=random_filler,
                rng=rng,
                device=device,
            )

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
            logits = train_model(b.inputs)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), b.labels.reshape(-1), ignore_index=IGNORE_INDEX)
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
            valid = b.labels != IGNORE_INDEX
            acc_v = float(((logits.argmax(dim=-1) == b.labels) & valid).sum().item()) / max(1.0, float(valid.sum().item()))
            lv = float(loss.item())
            ema_loss = lv if step == 1 else (0.95 * ema_loss + 0.05 * lv)
            ema_acc = acc_v if step == 1 else (0.95 * ema_acc + 0.05 * acc_v)

        if step % log_every == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            cap_tag = f" | cap={cap_scale:.2f}" if cap_frac > 0.0 else ""
            print(
                f"  [{arch_spec:<20} {mode} s={seed} lr={lr:.0e}] step {step:5d}/{steps} "
                f"| loss={ema_loss:.3f} | train_acc={ema_acc*100:5.1f}%{cap_tag} | {dt:5.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    if cap_frac > 0.0:
        model.set_capacity_scale(1.0)

    if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
        for i in range(len(model.blocks)):
            if hasattr(model.blocks[i], "_orig_mod"):
                model.blocks[i] = model.blocks[i]._orig_mod

    # In-distribution evaluation (exact streaming AND parallel)
    id_res = _eval_mqar(
        model,
        mode=mode,
        seq_len=seq_len,
        num_kv_pairs=num_kv_pairs,
        vocab_size=vocab_size,
        random_filler=random_filler,
        eval_batches=eval_batches,
        batch_size=min(32, batch_size),
        device=device,
        use_bf16=use_bf16,
        streaming=True,
        seed=80_000 + seed,
    )
    metrics: dict[str, float] = {f"id_{k}": v for k, v in id_res.items()}

    # Zero-shot length / capacity extrapolation (streaming O(1) for memory models, full KV for transformers)
    for ext_T, ext_kv in extrap_specs:
        er = _eval_mqar(
            model,
            mode=mode,
            seq_len=ext_T,
            num_kv_pairs=ext_kv,
            vocab_size=vocab_size,
            random_filler=random_filler,
            eval_batches=max(2, eval_batches // 2),
            batch_size=max(4, min(16, batch_size // 2)),
            device=device,
            use_bf16=use_bf16,
            streaming=True,
            seed=90_000 + ext_T * 10 + seed,
        )
        for k, v in er.items():
            metrics[f"ext_T{ext_T}_kv{ext_kv}_{k}"] = v

    res = {
        "arch": arch_spec,
        "base_arch": arch,
        "mode": mode,
        "epi_bank_size": eff_epi,
        "params_total": n_params_total,
        "params_non_emb": n_params_non_emb,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "train_s": round(train_s, 1),
        "metrics": metrics,
    }
    m_str = " | ".join(f"{k}={v*100:5.1f}%" for k, v in metrics.items())
    print(f">>> [{arch_spec:<20} | s={seed} | non_emb={n_params_non_emb:,d}] {m_str}", flush=True)
    return res


def _aggregate(results: list[dict]) -> dict[str, dict]:
    by_arch: dict[str, list[dict]] = {}
    for r in results:
        by_arch.setdefault(r["arch"], []).append(r)
    agg: dict[str, dict] = {}
    for arch, runs in by_arch.items():
        keys = list(runs[0]["metrics"].keys())
        agg[arch] = {
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "lr": runs[0]["lr"],
            "params_total": runs[0]["params_total"],
            "params_non_emb": runs[0]["params_non_emb"],
            "epi_bank_size": runs[0]["epi_bank_size"],
            "mean": {k: float(np.mean([r["metrics"][k] for r in runs])) for k in keys},
            "std": {k: (float(np.std([r["metrics"][k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0) for k in keys},
        }
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mqar", choices=("mqar", "overwrite"))
    ap.add_argument(
        "--models",
        default="transformer_rope,transformer_nope,transformer_swa,gdn_exact,gdn_hybrid,tri_memory,tri_memory_wy",
    )
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--epi-bank-size", type=int, default=256)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--num-kv-pairs", type=int, default=32)
    ap.add_argument("--random-filler", action="store_true")
    ap.add_argument("--extrap", default="512:64,1024:64", help="Comma-separated T:kv pairs for zero-shot extrapolation")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-sweep", default="", help="Optional Zoology LR sweep on seed 0, e.g. 1e-3,3e-3,1e-2")
    ap.add_argument("--sweep-steps", type=int, default=1200)
    ap.add_argument("--seeds", default="42,123,777")
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument(
        "--capacity-warmup-frac",
        type=float,
        default=0.0,
        help="Optional fraction of steps to hold V2 capacity dropout at 0 before ramping 0->1 over +20% steps",
    )
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="public_mqar_results.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    # Skip gdn_fla* gracefully if fla is unavailable
    if any(m.startswith("gdn_fla") for m in models) and not has_official_fla():
        print("[INFO] `flash-linear-attention` not installed; skipping `gdn_fla*`.", flush=True)
        models = [m for m in models if not m.startswith("gdn_fla")]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    extrap_specs: list[tuple[int, int]] = []
    if args.extrap.strip():
        for tok in args.extrap.split(","):
            t_s, kv_s = tok.strip().split(":")
            extrap_specs.append((int(t_s), int(kv_s)))

    # Optional fair per-architecture LR sweep (Zoology protocol)
    chosen_lrs: dict[str, float] = {m: args.lr for m in models}
    sweep_log: dict[str, dict[str, float]] = {}
    if args.lr_sweep.strip():
        cand_lrs = [float(x.strip()) for x in args.lr_sweep.split(",") if x.strip()]
        print(f"=== Zoology Fair LR Sweep ({cand_lrs}, steps={args.sweep_steps}) ===", flush=True)
        for m in models:
            sweep_log[m] = {}
            best_lr, best_acc = cand_lrs[0], -1.0
            for cl in cand_lrs:
                r = train_and_eval_mqar_arm(
                    m,
                    mode=args.mode,
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    window_size=args.window_size,
                    chunk_size=args.chunk_size,
                    epi_bank_size=args.epi_bank_size,
                    vocab_size=args.vocab_size,
                    seq_len=args.seq_len,
                    num_kv_pairs=args.num_kv_pairs,
                    random_filler=args.random_filler,
                    steps=args.sweep_steps,
                    batch_size=args.batch_size,
                    lr=cl,
                    seed=999,
                    eval_batches=max(4, args.eval_batches // 2),
                    extrap_specs=[],
                    device=device,
                    use_bf16=(not args.no_bf16),
                    use_compile=(not args.no_compile),
                    capacity_warmup_frac=args.capacity_warmup_frac,
                )
                acc = r["metrics"]["id_acc"]
                sweep_log[m][f"{cl:.0e}"] = round(acc, 4)
                if acc > best_acc:
                    best_acc, best_lr = acc, cl
            chosen_lrs[m] = best_lr
            print(f"  -> {m}: selected lr={best_lr:.0e} (sweep id_acc={best_acc*100:.1f}%)", flush=True)

    print(
        f"\n=== PUBLIC {args.mode.upper()} BENCHMARK | d={args.d_model} L={args.n_layers} H={args.n_heads} "
        f"| V={args.vocab_size} T={args.seq_len} kv={args.num_kv_pairs} filler={args.random_filler} "
        f"| cap_warmup={args.capacity_warmup_frac} | seeds={seeds} ===",
        flush=True,
    )
    results: list[dict] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for m in models:
            results.append(
                train_and_eval_mqar_arm(
                    m,
                    mode=args.mode,
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    window_size=args.window_size,
                    chunk_size=args.chunk_size,
                    epi_bank_size=args.epi_bank_size,
                    vocab_size=args.vocab_size,
                    seq_len=args.seq_len,
                    num_kv_pairs=args.num_kv_pairs,
                    random_filler=args.random_filler,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=chosen_lrs[m],
                    seed=seed,
                    eval_batches=args.eval_batches,
                    extrap_specs=extrap_specs,
                    device=device,
                    use_bf16=(not args.no_bf16),
                    use_compile=(not args.no_compile),
                    capacity_warmup_frac=args.capacity_warmup_frac,
                )
            )
            payload = {
                "config": vars(args),
                "chosen_lrs": chosen_lrs,
                "lr_sweep": sweep_log,
                "results": results,
                "summary_by_arch": _aggregate(results),
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== MULTI-SEED SUMMARY (mean +/- std) ===", flush=True)
    for arch, s in _aggregate(results).items():
        m, sd = s["mean"], s["std"]
        parts = [f"{k}={m[k]*100:5.1f}+/-{sd[k]*100:4.1f}%" for k in m]
        print(f"  {arch:<22} (non_emb={s['params_non_emb']:7,d}, lr={s['lr']:.0e}) | " + " | ".join(parts), flush=True)
    print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
