"""Public Benchmark Suite 2: Real English Causal LM (WikiText-103, GPT-2 BPE) + Passkey Retrieval (512..4096).

Strict apples-to-apples real-language evaluation:
  - Identical WikiText-103 GPT-2 BPE token budget, identical AdamW + cosine schedule, identical 1-mixer-per-block
    depth/width (`< 3%` non-embedding parameter spread), 3 training seeds (`42, 123, 777`).
  - Optional mixed-in Passkey Retrieval training (e.g., 10% passkey batches during last 25% of steps, applied
    identically to ALL models!) to test genuine long-context Needle-in-a-Haystack retrieval at `512 / 1024 / 2048 / 4096`.
  - Profiles exact streaming inference peak VRAM (MiB) and throughput (tok/s) across `512..8192`.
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

from ruleshift.public_bench.models import (
    PublicModelConfig,
    build_public_model,
    has_official_fla,
    split_weight_decay_params,
)
from ruleshift.public_bench.text_lm import (
    GPT2_VOCAB_PADDED,
    generate_passkey_batch,
    get_gpt2_encoder,
    prepare_wikitext103_tokens,
    profile_streaming_memory_and_speed,
    sample_lm_batch,
)


def _select_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype:
    if not use_amp or device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


@torch.no_grad()
def evaluate_val_ppl(
    model: torch.nn.Module,
    val_tokens: np.ndarray,
    *,
    seq_len: int,
    eval_batches: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    streaming: bool,
) -> float:
    model.eval()
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    stride = batch_size * seq_len
    n_loss = 0.0
    n_tok = 0
    for bi in range(eval_batches):
        base = bi * stride
        if base + stride + 1 > len(val_tokens):
            break
        chunks = np.stack(
            [val_tokens[base + i * seq_len : base + (i + 1) * seq_len + 1] for i in range(batch_size)],
            axis=0,
        ).astype(np.int64)
        t = torch.from_numpy(chunks).to(device)
        inp, tgt = t[:, :-1], t[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
            logits = model.forward_streaming(inp) if streaming else model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        n_loss += float(loss.item())
        n_tok += int(tgt.numel())
    model.train()
    mean_nll = n_loss / max(1, n_tok)
    return float(math.exp(min(20.0, mean_nll)))


@torch.no_grad()
def evaluate_passkey(
    model: torch.nn.Module,
    val_tokens: np.ndarray,
    encode_fn,
    *,
    lengths: tuple[int, ...],
    eval_batches: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
    multi_template: bool = False,
    template_split: str = "all",
    prefix: str = "passkey",
) -> dict[str, float]:
    model.eval()
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    out: dict[str, float] = {}
    for L in lengths:
        rng = np.random.default_rng(seed + L)
        bs = max(2, min(batch_size, 8 if L >= 2048 else 16))
        exact_hits = 0
        tok_corr = 0
        tok_tot = 0
        n_seq = 0
        for _ in range(eval_batches):
            pb = generate_passkey_batch(
                val_tokens,
                encode_fn,
                batch_size=bs,
                seq_len=L,
                rng=rng,
                multi_template=multi_template,
                template_split=template_split,
                device=device,
            )
            n_tail = int(pb.answer_mask[0].sum().item())
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                tail_logits = model.forward_streaming(pb.inputs, return_last_n=n_tail)
            tail_preds = tail_logits.argmax(dim=-1)
            for b in range(bs):
                m = pb.answer_mask[b]
                c = tail_preds[b] == pb.targets[b][m]
                tok_corr += int(c.sum().item())
                tok_tot += int(m.sum().item())
                if bool(c.all()):
                    exact_hits += 1
                n_seq += 1
        out[f"{prefix}_{L}_exact"] = exact_hits / max(1, n_seq)
        out[f"{prefix}_{L}_digit"] = tok_corr / max(1, tok_tot)
    model.train()
    return out


def train_and_eval_text_lm_arm(
    arch: str,
    *,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    encode_fn,
    d_model: int,
    n_layers: int,
    n_heads: int,
    window_size: int,
    chunk_size: int,
    epi_bank_size: int,
    seq_len: int,
    steps: int,
    passkey_sft_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    eval_batches: int,
    passkey_lengths: tuple[int, ...],
    profile_lengths: tuple[int, ...],
    device: torch.device,
    use_bf16: bool,
    use_compile: bool,
    multi_template_passkey: bool = False,
    grad_accum: int = 1,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    grad_accum = max(1, int(grad_accum))
    cfg = PublicModelConfig(
        vocab_size=GPT2_VOCAB_PADDED,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        window_size=window_size,
        chunk_size=chunk_size,
        epi_bank_size=epi_bank_size,
    )
    model = build_public_model(arch, cfg).to(device)
    n_params_total = model.num_parameters(exclude_embeddings=False)
    n_params_non_emb = model.num_parameters(exclude_embeddings=True)

    train_model = model
    if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
        for i in range(len(model.blocks)):
            model.blocks[i] = torch.compile(model.blocks[i])

    opt = torch.optim.AdamW(
        split_weight_decay_params(model, weight_decay=0.1),
        lr=lr,
        betas=(0.9, 0.95),
    )
    warmup = max(50, steps // 15)
    amp_dtype = _select_amp_dtype(device, use_bf16)
    amp_on = amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    rng = np.random.default_rng(seed * 7919 + 3)

    t0 = time.perf_counter()
    log_every = max(100, steps // 6)
    ema_loss = 0.0
    model.train()

    for step in range(1, steps + 1):
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            inp, tgt = sample_lm_batch(train_tokens, batch_size, seq_len, rng, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = train_model(inp)
                loss = F.cross_entropy(logits.reshape(-1, GPT2_VOCAB_PADDED), tgt.reshape(-1))
                scaled_loss = loss / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += float(loss.item()) / float(grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        lv = step_loss
        ema_loss = lv if step == 1 else (0.95 * ema_loss + 0.05 * lv)
        if step % log_every == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tok_s = (step * batch_size * grad_accum * seq_len) / max(1e-6, dt)
            print(
                f"  [{arch:<20} WT103 s={seed}] step {step:5d}/{steps} "
                f"| train_ppl={math.exp(min(20.0, ema_loss)):6.2f} | {tok_s/1e3:5.1f}k tok/s | {dt:5.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    pretrain_s = time.perf_counter() - t0

    if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
        for i in range(len(model.blocks)):
            if hasattr(model.blocks[i], "_orig_mod"):
                model.blocks[i] = model.blocks[i]._orig_mod

    def _snapshot_chunk_decay() -> dict[str, list[float]]:
        snap: dict[str, list[float]] = {}
        for li, blk in enumerate(model.blocks):
            raw_blk = getattr(blk, "_orig_mod", blk)
            mixer = raw_blk.mixer
            if hasattr(mixer, "effective_chunk_decay"):
                g_eff = mixer.effective_chunk_decay()
                if g_eff is not None:
                    snap[f"layer_{li}"] = [round(float(x), 5) for x in g_eff.detach().reshape(-1).cpu().tolist()]
            elif hasattr(mixer, "epi_decay_logit") and mixer.epi_decay_logit is not None:
                g_vals = torch.sigmoid(mixer.epi_decay_logit.detach()).reshape(-1).cpu().tolist()
                snap[f"layer_{li}"] = [round(float(x), 5) for x in g_vals]
        return snap

    learned_decay_pretrain = _snapshot_chunk_decay()

    metrics: dict[str, float] = {}
    # Strictly evaluate BOTH seq_len and 2*seq_len via O(1) streaming so bounded epi_bank_size M is enforced everywhere!
    metrics[f"val_ppl_{seq_len}"] = evaluate_val_ppl(
        model, val_tokens, seq_len=seq_len, eval_batches=eval_batches, batch_size=min(16, batch_size),
        device=device, use_bf16=use_bf16, streaming=True,
    )
    metrics[f"val_ppl_{seq_len*2}_stream"] = evaluate_val_ppl(
        model, val_tokens, seq_len=seq_len * 2, eval_batches=max(4, eval_batches // 2),
        batch_size=max(2, min(8, batch_size // 2)), device=device, use_bf16=use_bf16, streaming=True,
    )

    if passkey_sft_steps > 0:
        if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
            for i in range(len(model.blocks)):
                model.blocks[i] = torch.compile(model.blocks[i])
        sft_lr = lr * 0.5
        for pg in opt.param_groups:
            pg["lr"] = sft_lr
        model.train()
        for step in range(1, passkey_sft_steps + 1):
            prog = float(step) / float(max(1, passkey_sft_steps))
            for pg in opt.param_groups:
                pg["lr"] = sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            pb = generate_passkey_batch(
                train_tokens,
                encode_fn,
                batch_size=batch_size,
                seq_len=seq_len,
                rng=rng,
                multi_template=multi_template_passkey,
                template_split=("train" if multi_template_passkey else "all"),
                device=device,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = train_model(pb.inputs)
                ce_all = F.cross_entropy(
                    logits.reshape(-1, GPT2_VOCAB_PADDED), pb.targets.reshape(-1), reduction="none"
                ).view_as(pb.targets)
                w = torch.where(pb.answer_mask, torch.full_like(ce_all, 10.0), torch.full_like(ce_all, 0.1))
                loss = (ce_all * w).sum() / w.sum().clamp_min(1.0)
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

        if use_compile and device.type == "cuda" and not arch.startswith("gdn_fla"):
            for i in range(len(model.blocks)):
                if hasattr(model.blocks[i], "_orig_mod"):
                    model.blocks[i] = model.blocks[i]._orig_mod

        pk_metrics = evaluate_passkey(
            model, val_tokens, encode_fn, lengths=passkey_lengths, eval_batches=4,
            batch_size=min(16, batch_size), device=device, use_bf16=use_bf16, seed=70_000 + seed,
            multi_template=multi_template_passkey,
            template_split=("train" if multi_template_passkey else "all"),
            prefix="passkey",
        )
        metrics.update(pk_metrics)
        if multi_template_passkey:
            ho_metrics = evaluate_passkey(
                model, val_tokens, encode_fn, lengths=passkey_lengths, eval_batches=4,
                batch_size=min(16, batch_size), device=device, use_bf16=use_bf16, seed=75_000 + seed,
                multi_template=True,
                template_split="heldout",
                prefix="passkey_unseen",
            )
            metrics.update(ho_metrics)

    # Profile inference memory & throughput once (seed 0)
    profile = {}
    if profile_lengths:
        profile = profile_streaming_memory_and_speed(
            model, lengths=profile_lengths, batch_size=2, device=device, use_bf16=use_bf16
        )

    learned_decay_post_sft = _snapshot_chunk_decay() if passkey_sft_steps > 0 else learned_decay_pretrain

    res = {
        "arch": arch,
        "params_total": n_params_total,
        "params_non_emb": n_params_non_emb,
        "seed": seed,
        "steps": steps,
        "grad_accum": grad_accum,
        "passkey_sft_steps": passkey_sft_steps,
        "tokens_seen": steps * batch_size * grad_accum * seq_len,
        "pretrain_s": round(pretrain_s, 1),
        "pretrain_tok_per_s": round((steps * batch_size * grad_accum * seq_len) / max(1e-6, pretrain_s), 1),
        "metrics": metrics,
        "profile": profile,
        "learned_chunk_decay_pretrain": learned_decay_pretrain,
        "learned_chunk_decay_post_sft": learned_decay_post_sft,
        "learned_chunk_decay": learned_decay_post_sft,
    }
    pk_str = " | ".join(f"{k}={v*100:4.1f}%" for k, v in metrics.items() if k.startswith("passkey_") and k.endswith("_exact"))
    print(
        f">>> [{arch:<20} | s={seed} | non_emb={n_params_non_emb:,d} | {res['pretrain_tok_per_s']/1e3:4.1f}k tok/s] "
        f"PPL@{seq_len}={metrics[f'val_ppl_{seq_len}']:.2f} | PPL@{seq_len*2}={metrics[f'val_ppl_{seq_len*2}_stream']:.2f} | {pk_str}",
        flush=True,
    )
    del model, train_model, opt
    if device.type == "cuda":
        import gc

        gc.collect()
        torch.cuda.empty_cache()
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
            "params_total": runs[0]["params_total"],
            "params_non_emb": runs[0]["params_non_emb"],
            "mean": {k: float(np.mean([r["metrics"][k] for r in runs])) for k in keys},
            "std": {k: (float(np.std([r["metrics"][k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0) for k in keys},
            "profile": runs[0].get("profile", {}),
        }
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        default="transformer_rope,transformer_nope,transformer_swa,gdn_exact,gdn_hybrid,tri_memory,tri_memory_wy",
    )
    ap.add_argument("--cache-dir", default="/tmp/wt103_cache")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--epi-bank-size", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--passkey-sft-steps", type=int, default=300)
    ap.add_argument("--multi-template-passkey", action="store_true", help="Train on 4 passkey phrasings and also test 2 unseen phrasings.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1, help="Micro-batch gradient accumulation steps per optimizer step.")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seeds", default="42,123,777")
    ap.add_argument("--eval-batches", type=int, default=24)
    ap.add_argument("--passkey-lengths", default="512,1024,2048,4096")
    ap.add_argument("--profile-lengths", default="512,1024,2048,4096,8192")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out JSON, skipping completed (arch, seed) runs.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="public_text_lm_results.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if any(m.startswith("gdn_fla") for m in models) and not has_official_fla():
        print("[INFO] `flash-linear-attention` not installed; skipping `gdn_fla*`.", flush=True)
        models = [m for m in models if not m.startswith("gdn_fla")]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    pk_lens = tuple(int(x.strip()) for x in args.passkey_lengths.split(",") if x.strip())
    prof_lens = tuple(int(x.strip()) for x in args.profile_lengths.split(",") if x.strip())

    print("Preparing WikiText-103 GPT-2 BPE token streams...", flush=True)
    train_tokens, val_tokens = prepare_wikitext103_tokens(args.cache_dir)
    encode_fn, _, _ = get_gpt2_encoder()
    print(f"Loaded WikiText-103: train={len(train_tokens):,} tokens, val={len(val_tokens):,} tokens", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    done_keys: set[tuple[str, int]] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        results = list(prev.get("results", []))
        done_keys = {(str(r["arch"]), int(r["seed"])) for r in results}
        print(f"[RESUME] Loaded {len(results)} completed runs from {out_path}", flush=True)

    for si, seed in enumerate(seeds):
        for arch in models:
            if (arch, seed) in done_keys:
                print(f"[RESUME] Skipping already completed ({arch}, s={seed})", flush=True)
                continue
            results.append(
                train_and_eval_text_lm_arm(
                    arch,
                    train_tokens=train_tokens,
                    val_tokens=val_tokens,
                    encode_fn=encode_fn,
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    window_size=args.window_size,
                    chunk_size=args.chunk_size,
                    epi_bank_size=args.epi_bank_size,
                    seq_len=args.seq_len,
                    steps=args.steps,
                    passkey_sft_steps=args.passkey_sft_steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=seed,
                    eval_batches=args.eval_batches,
                    passkey_lengths=pk_lens,
                    profile_lengths=(prof_lens if si == 0 else ()),
                    device=device,
                    use_bf16=(not args.no_bf16),
                    use_compile=(not args.no_compile),
                    multi_template_passkey=args.multi_template_passkey,
                    grad_accum=args.grad_accum,
                )
            )
            payload = {
                "config": vars(args),
                "results": results,
                "summary_by_arch": _aggregate(results),
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== REAL ENGLISH WIKITEXT-103 SUMMARY (mean +/- std) ===", flush=True)
    for arch, s in _aggregate(results).items():
        m, sd = s["mean"], s["std"]
        ppl_k = f"val_ppl_{args.seq_len}"
        ppl2_k = f"val_ppl_{args.seq_len*2}_stream"
        pk_parts = [f"PK@{L}={m[f'passkey_{L}_exact']*100:4.1f}+/-{sd[f'passkey_{L}_exact']*100:3.1f}%" for L in pk_lens if f"passkey_{L}_exact" in m]
        print(
            f"  {arch:<18} (non_emb={s['params_non_emb']:8,d}) | PPL@{args.seq_len}={m[ppl_k]:5.2f}+/-{sd[ppl_k]:4.2f} "
            f"| PPL@{args.seq_len*2}={m[ppl2_k]:6.2f}+/-{sd[ppl2_k]:5.2f} | " + " | ".join(pk_parts),
            flush=True,
        )
    print(f"\nSaved WikiText-103 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
