"""125M FineWeb-Edu (`sample-10BT`) + RULER Long-Context Showdown (Iso-Token & Iso-Wall-Clock).

Designed for formal-paper-grade apples-to-apples comparison on A100 across 3 matched ~124M architectures:
  - `transformer_rope`        : Full Causal FlashAttention (evaluated BOTH Native RoPE & YaRN-RoPE at 4K-16K)
  - `gdn_fla_hybrid`          : Official 1:1 `[SWA, fla.layers.GatedDeltaNet]` (GDN-H2 style O(1) frontier baseline)
  - `dual_memory_otm_anchored`: 1:1 `[Flash-SWA, O(T*M*D) CompactEpisodicV3]` (25% archive heads gamma=1 + 75% decay)

Key scientific & engineering guarantees:
  1. Exact same deterministic FineWeb-Edu uint16 token stream (`SequentialMemmapLoader`, zero repeated tokens).
  2. Logs BOTH `tokens_seen` AND cumulative pure `train_wall_clock_s` at every milestone for Iso-Token &
     Iso-Wall-Clock scaling curves.
  3. Atomic checkpoint save/resume (`ckpt_latest.pt` + `pretrain_final.pt`) so long A100 runs survive restarts.
  4. Strict O(1) streaming evaluation of held-out FineWeb-Edu PPL (`2K, 4K, 8K, 16K`), 32K memory/speed profile,
     and 4-task natural-English RULER long-context suite (`s_niah`, `mk_niah`, `mv_niah`, `vt`) at `2K..16K`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.public_bench.fineweb import SequentialMemmapLoader, prepare_fineweb_edu_shards
from ruleshift.public_bench.models import (
    PublicModelConfig,
    build_public_model,
    has_official_fla,
    split_weight_decay_params,
)
from ruleshift.public_bench.ruler import (
    RULER_TASKS,
    RulerVocabPools,
    evaluate_ruler_suite,
    evaluate_streaming_ppl_multi_length,
    generate_ruler_batch,
)
from ruleshift.public_bench.text_lm import (
    GPT2_VOCAB_PADDED,
    get_gpt2_encoder,
    profile_streaming_memory_and_speed,
)


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _extract_chunk_decay(model: torch.nn.Module) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for li, blk in enumerate(model.blocks):
        mx = getattr(blk, "mixer", None)
        if mx is not None and hasattr(mx, "effective_chunk_decay"):
            g = mx.effective_chunk_decay()
            if g is not None:
                out[f"layer_{li}"] = [round(float(x), 5) for x in g.detach().reshape(-1).cpu().tolist()]
    return out


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _save_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _write_json_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_ruler_format_sft(
    model: torch.nn.Module,
    train_tokens: np.ndarray,
    pools: RulerVocabPools,
    *,
    steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    lm_mix_weight: float = 0.25,
) -> dict[str, float]:
    """Short, identical format-alignment SFT at `seq_len` using ONLY `split='train'` templates & entities.

    Mixes all 4 RULER tasks (equal weight, supervised on exact 2-token answers) with `lm_mix_weight`
    standard FineWeb-Edu LM loss to preserve general language modeling quality.
    """
    if steps <= 0:
        return {"sft_steps": 0, "sft_sec": 0.0}

    model.train()
    model.set_capacity_scale(1.0)
    amp_on = (device.type == "cuda") and (amp_dtype != torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))
    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(
        split_weight_decay_params(model, weight_decay=0.05),
        lr=lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    rng = np.random.default_rng(seed + 888_001)
    # Use a disjoint slice at the tail of train_tokens for SFT haystacks
    sft_pool_len = min(len(train_tokens), 100_000_000)
    hay_slice = train_tokens[-sft_pool_len:]

    t0 = time.perf_counter()
    warmup = max(1, steps // 10)
    ema_ans = 0.0
    ema_lm = 0.0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, lr * 0.1, warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        step_ans = 0.0
        step_lm = 0.0
        for micro in range(grad_accum):
            task = RULER_TASKS[(step * grad_accum + micro) % len(RULER_TASKS)]
            rb = generate_ruler_batch(
                task,
                hay_slice,
                pools,
                batch_size=batch_size,
                seq_len=seq_len,
                rng=rng,
                split="train",
                device=device,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model(rb.inputs)
                ans_logits = logits[rb.answer_mask]
                ans_targets = rb.targets[rb.answer_mask]
                ans_loss = F.cross_entropy(ans_logits, ans_targets)
                # Regularize on full sequence LM loss (excluding answer tokens) to prevent LM drift
                lm_mask = ~rb.answer_mask
                lm_loss = F.cross_entropy(logits[lm_mask], rb.targets[lm_mask])
                loss = (ans_loss + lm_mix_weight * lm_loss) / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_ans += float(ans_loss.item()) / float(grad_accum)
            step_lm += float(lm_loss.item()) / float(grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        ema_ans = step_ans if step == 0 else 0.9 * ema_ans + 0.1 * step_ans
        ema_lm = step_lm if step == 0 else 0.9 * ema_lm + 0.1 * step_lm
        if (step + 1) % max(1, steps // 4) == 0 or step == steps - 1:
            print(
                f"    [RULER SFT step {step+1:4d}/{steps}] ans_loss={ema_ans:.4f} lm_loss={ema_lm:.4f} "
                f"lr={cur_lr:.2e} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {
        "sft_steps": steps,
        "sft_sec": round(dt, 1),
        "final_ans_loss_ema": round(ema_ans, 4),
        "final_lm_loss_ema": round(ema_lm, 4),
    }


def train_and_eval_arm(
    arch: str,
    cfg: PublicModelConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    pools: RulerVocabPools,
    *,
    seed: int,
    seq_len: int,
    total_tokens: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    min_lr: float,
    warmup_frac: float,
    weight_decay: float,
    capacity_warmup_frac: float,
    eval_every: int,
    ckpt_every: int,
    ckpt_dir: Path,
    eval_lengths: tuple[int, ...],
    ruler_lengths: tuple[int, ...],
    ruler_sft_steps: int,
    ruler_sft_lr: float,
    ruler_samples: int,
    profile_mem: bool,
    grad_checkpoint: bool,
    device: torch.device,
) -> dict:
    amp_dtype = _select_amp_dtype(device)
    amp_on = (device.type == "cuda") and (amp_dtype != torch.float32)
    tokens_per_step = batch_size * grad_accum * seq_len
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    cap_warmup_steps = int(round(total_steps * capacity_warmup_frac))

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_public_model(arch, cfg, grad_checkpoint=grad_checkpoint).to(device)
    n_total = model.num_parameters(exclude_embeddings=False)
    n_non_emb = model.num_parameters(exclude_embeddings=True)
    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(
        split_weight_decay_params(model, weight_decay=weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_fused,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))
    loader = SequentialMemmapLoader(
        train_tokens, micro_batch=batch_size, grad_accum=grad_accum, seq_len=seq_len
    )

    latest_ckpt = ckpt_dir / f"{arch}_seed{seed}_latest.pt"
    pretrain_final_ckpt = ckpt_dir / f"{arch}_seed{seed}_pretrain_final.pt"
    post_sft_ckpt = ckpt_dir / f"{arch}_seed{seed}_post_sft.pt"
    arm_result_path = ckpt_dir / f"{arch}_seed{seed}_result.json"

    if arm_result_path.exists():
        print(f"  [{arch} s={seed}] Reusing completed arm result {arm_result_path}", flush=True)
        return json.loads(arm_result_path.read_text(encoding="utf-8"))

    start_step = 0
    tokens_seen = 0
    train_wall_clock_s = 0.0
    history: list[dict] = []
    train_loss_ema = 0.0
    peak_vram_mib = 0.0

    if pretrain_final_ckpt.exists():
        print(f"  [{arch} s={seed}] Loading completed pretrain checkpoint {pretrain_final_ckpt}", flush=True)
        ck = torch.load(pretrain_final_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = int(ck["step"])
        tokens_seen = int(ck["tokens_seen"])
        train_wall_clock_s = float(ck["train_wall_clock_s"])
        history = list(ck.get("history", []))
        train_loss_ema = float(ck.get("train_loss_ema", 0.0))
        peak_vram_mib = float(ck.get("peak_vram_mib", 0.0))
    elif latest_ckpt.exists():
        print(f"  [{arch} s={seed}] Resuming from {latest_ckpt}", flush=True)
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        tokens_seen = int(ck["tokens_seen"])
        train_wall_clock_s = float(ck["train_wall_clock_s"])
        history = list(ck.get("history", []))
        train_loss_ema = float(ck.get("train_loss_ema", 0.0))
        peak_vram_mib = float(ck.get("peak_vram_mib", 0.0))
        print(
            f"    resumed at step={start_step}/{total_steps}, tokens={tokens_seen/1e6:.1f}M, "
            f"wall={train_wall_clock_s/60:.1f}m",
            flush=True,
        )

    print(
        f"\n=== [{arch}] seed={seed} | total={n_total/1e6:.2f}M (non-emb={n_non_emb/1e6:.2f}M) | "
        f"steps={total_steps} x {tokens_per_step:,} tok/step = {total_steps*tokens_per_step/1e6:.1f}M tok | "
        f"amp={amp_dtype} ===",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    milestone_lengths = tuple(L for L in (seq_len, min(4096, max(eval_lengths))) if L <= max(eval_lengths))
    milestone_lengths = tuple(dict.fromkeys(milestone_lengths))

    for step in range(start_step, total_steps):
        if cap_warmup_steps > 0:
            model.set_capacity_scale(min(1.0, float(step + 1) / float(cap_warmup_steps)))
        else:
            model.set_capacity_scale(1.0)

        cur_lr = _cosine_lr(step, total_steps, lr, min_lr, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_step0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            inp, tgt = loader.get_micro_batch(step, micro, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)) / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
            cur_peak = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if cur_peak > peak_vram_mib:
                peak_vram_mib = cur_peak
        train_wall_clock_s += time.perf_counter() - t_step0
        tokens_seen += tokens_per_step
        train_loss_ema = step_loss if step == 0 else (0.95 * train_loss_ema + 0.05 * step_loss)

        is_last = (step + 1) == total_steps
        do_eval = ((step + 1) % eval_every == 0) or is_last or (step == 0 and total_steps >= 20)
        do_ckpt = ((step + 1) % ckpt_every == 0) or is_last

        if do_eval:
            val_res = evaluate_streaming_ppl_multi_length(
                model,
                val_tokens,
                lengths=milestone_lengths,
                n_seqs_by_len={seq_len: 16, 4096: 8},
                device=device,
                amp_dtype=amp_dtype,
            )
            avg_tok_s = tokens_seen / max(1e-6, train_wall_clock_s)
            rec = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "train_wall_clock_s": round(train_wall_clock_s, 2),
                "avg_tok_per_s": round(avg_tok_s, 1),
                "lr": round(cur_lr, 8),
                "train_loss_ema": round(train_loss_ema, 4),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "val_ppl": val_res,
            }
            dec = _extract_chunk_decay(model)
            if dec:
                rec["learned_chunk_decay"] = dec
            history.append(rec)
            ppl_str = " | ".join(
                f"PPL@{k}={v['ppl_all']:.2f} (2nd={v['ppl_second_half']:.2f})" for k, v in val_res.items()
            )
            print(
                f"  [{arch:<24} step {step+1:5d}/{total_steps}] tok={tokens_seen/1e6:7.1f}M | "
                f"wall={train_wall_clock_s/60:6.1f}m | {avg_tok_s/1e3:5.1f}k tok/s | "
                f"tr_loss={train_loss_ema:.3f} | {ppl_str} | peak={peak_vram_mib:.0f}MiB",
                flush=True,
            )
            model.train()

        if do_ckpt:
            ck_payload = {
                "arch": arch,
                "seed": seed,
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "train_wall_clock_s": train_wall_clock_s,
                "train_loss_ema": train_loss_ema,
                "peak_vram_mib": peak_vram_mib,
                "history": history,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
            }
            _save_atomic(ck_payload, latest_ckpt)
            if is_last:
                _save_atomic(
                    {k: v for k, v in ck_payload.items() if k != "opt"},
                    pretrain_final_ckpt,
                )

    # 1. Full Multi-Length Pretrain Streaming PPL (Native + YaRN for full_rope)
    pretrain_decay = _extract_chunk_decay(model)
    print(f"  [{arch}] Evaluating held-out FineWeb-Edu streaming PPL across {eval_lengths}...", flush=True)
    ppl_native = evaluate_streaming_ppl_multi_length(
        model, val_tokens, lengths=eval_lengths, device=device, amp_dtype=amp_dtype
    )
    print(f"    Native PPL: {json.dumps(ppl_native)}", flush=True)
    ppl_yarn: dict | None = None
    if arch == "transformer_rope":
        ppl_yarn = evaluate_streaming_ppl_multi_length(
            model,
            val_tokens,
            lengths=eval_lengths,
            device=device,
            amp_dtype=amp_dtype,
            yarn_orig_max_len=seq_len,
        )
        print(f"    YaRN   PPL: {json.dumps(ppl_yarn)}", flush=True)

    # 2. Optional 32K Streaming Memory & Speed Profile
    mem_profile: dict | None = None
    if profile_mem:
        print(f"  [{arch}] Profiling streaming memory & speed up to 32K...", flush=True)
        mem_profile = profile_streaming_memory_and_speed(
            model,
            lengths=(2048, 4096, 8192, 16384, 32768),
            batch_size=1,
            vocab_size=cfg.vocab_size,
            device=device,
            use_bf16=True,
        )
        print(f"    Profile: {json.dumps(mem_profile)}", flush=True)

    # 3. Short Identical RULER Format SFT + Held-Out RULER Long-Context Suite (2K..16K)
    sft_info = run_ruler_format_sft(
        model,
        train_tokens,
        pools,
        steps=ruler_sft_steps,
        batch_size=min(batch_size, 8),
        grad_accum=max(1, (batch_size * grad_accum) // max(1, min(batch_size, 8)) // 4),
        seq_len=seq_len,
        lr=ruler_sft_lr,
        seed=seed,
        device=device,
        amp_dtype=amp_dtype,
    )
    post_sft_decay = _extract_chunk_decay(model)
    if ruler_sft_steps > 0:
        _save_atomic({"arch": arch, "seed": seed, "model": model.state_dict(), "sft_info": sft_info}, post_sft_ckpt)
    post_sft_ppl_2k = evaluate_streaming_ppl_multi_length(
        model, val_tokens, lengths=(seq_len,), n_seqs_by_len={seq_len: 16}, device=device, amp_dtype=amp_dtype
    )

    print(f"  [{arch}] Evaluating held-out RULER suite across {ruler_lengths}...", flush=True)
    ruler_native = evaluate_ruler_suite(
        model,
        val_tokens,
        pools,
        lengths=ruler_lengths,
        n_samples_per_task=ruler_samples,
        device=device,
        amp_dtype=amp_dtype,
    )
    print(f"    RULER Native: {json.dumps({k: v['macro_avg_exact']['exact_match'] for k, v in ruler_native.items()})}", flush=True)

    ruler_yarn: dict | None = None
    if arch == "transformer_rope":
        ruler_yarn = evaluate_ruler_suite(
            model,
            val_tokens,
            pools,
            lengths=ruler_lengths,
            n_samples_per_task=ruler_samples,
            device=device,
            amp_dtype=amp_dtype,
            yarn_orig_max_len=seq_len,
        )
        print(f"    RULER YaRN  : {json.dumps({k: v['macro_avg_exact']['exact_match'] for k, v in ruler_yarn.items()})}", flush=True)

    result = {
        "arch": arch,
        "seed": seed,
        "params_total": n_total,
        "params_non_emb": n_non_emb,
        "steps_completed": total_steps,
        "tokens_seen": tokens_seen,
        "train_wall_clock_s": round(train_wall_clock_s, 2),
        "avg_pretrain_tok_per_s": round(tokens_seen / max(1e-6, train_wall_clock_s), 1),
        "peak_train_vram_mib": round(peak_vram_mib, 1),
        "history": history,
        "learned_chunk_decay_pretrain": pretrain_decay,
        "learned_chunk_decay_post_sft": post_sft_decay,
        "pretrain_streaming_ppl": ppl_native,
        "pretrain_streaming_ppl_yarn": ppl_yarn,
        "streaming_memory_profile": mem_profile,
        "ruler_sft": sft_info,
        "post_sft_val_ppl": post_sft_ppl_2k,
        "ruler_eval": ruler_native,
        "ruler_eval_yarn": ruler_yarn,
    }
    _write_json_atomic(result, arm_result_path)
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--archs", default="transformer_rope,gdn_fla_hybrid,dual_memory_otm_anchored")
    ap.add_argument("--seed", type=int, default=42)
    # 125M architecture defaults
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--window-size", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--epi-bank-size", type=int, default=512)
    ap.add_argument("--v2-p-tight", type=float, default=0.15)
    ap.add_argument("--v3-m-lo-frac", type=float, default=0.50)
    ap.add_argument("--v3-noise-std", type=float, default=0.05)
    ap.add_argument("--grad-checkpoint", action="store_true")
    # Training recipe defaults (2.0B tokens, 262,144 tok/step)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--total-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--capacity-warmup-frac", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=500)
    # Data & evaluation defaults
    ap.add_argument("--cache-dir", default="/content/data_cache/fineweb_edu")
    ap.add_argument("--ckpt-dir", default="/content/ckpts_125m")
    ap.add_argument("--shard-train-tokens", type=int, default=2_050_000_000)
    ap.add_argument("--shard-val-tokens", type=int, default=4_000_000)
    ap.add_argument("--eval-lengths", default="2048,4096,8192,16384")
    ap.add_argument("--ruler-lengths", default="2048,4096,8192,16384")
    ap.add_argument("--ruler-sft-steps", type=int, default=400)
    ap.add_argument("--ruler-sft-lr", type=float, default=1.5e-4)
    ap.add_argument("--ruler-samples", type=int, default=32)
    ap.add_argument("--skip-mem-profile", action="store_true")
    ap.add_argument("--out", default="results/public_bench/public_125m_fineweb_ruler.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    if any("gdn_fla" in a for a in archs) and not has_official_fla():
        raise RuntimeError("gdn_fla* requested but `flash-linear-attention` (`fla`) is not installed.")

    eval_lengths = tuple(int(x) for x in args.eval_lengths.split(",") if x.strip())
    ruler_lengths = tuple(int(x) for x in args.ruler_lengths.split(",") if x.strip())

    shards = prepare_fineweb_edu_shards(
        args.cache_dir,
        target_train_tokens=max(args.shard_train_tokens, args.total_tokens + 10_000_000),
        target_val_tokens=args.shard_val_tokens,
    )
    train_tokens, val_tokens = shards.open_memmaps()
    encode_fn, _, _ = get_gpt2_encoder()
    pools = RulerVocabPools(encode_fn)

    cfg = PublicModelConfig(
        vocab_size=GPT2_VOCAB_PADDED,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        window_size=args.window_size,
        chunk_size=args.chunk_size,
        epi_bank_size=args.epi_bank_size,
        v2_p_tight=args.v2_p_tight,
        v3_m_lo_frac=args.v3_m_lo_frac,
        v3_noise_std=args.v3_noise_std,
    )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    runs: list[dict] = []
    for arch in archs:
        res = train_and_eval_arm(
            arch,
            cfg,
            train_tokens,
            val_tokens,
            pools,
            seed=args.seed,
            seq_len=args.seq_len,
            total_tokens=args.total_tokens,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_frac=args.warmup_frac,
            weight_decay=args.weight_decay,
            capacity_warmup_frac=args.capacity_warmup_frac,
            eval_every=args.eval_every,
            ckpt_every=args.ckpt_every,
            ckpt_dir=ckpt_dir,
            eval_lengths=eval_lengths,
            ruler_lengths=ruler_lengths,
            ruler_sft_steps=args.ruler_sft_steps,
            ruler_sft_lr=args.ruler_sft_lr,
            ruler_samples=args.ruler_samples,
            profile_mem=(not args.skip_mem_profile),
            grad_checkpoint=args.grad_checkpoint,
            device=device,
        )
        runs.append(res)
        # Write incremental combined output after every finished arm!
        payload = {
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "dataset": f"{shards.dataset} ({shards.config})",
            "config": {
                "archs": archs,
                "seed": args.seed,
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "window_size": cfg.window_size,
                "chunk_size": cfg.chunk_size,
                "epi_bank_size": cfg.epi_bank_size,
                "v2_p_tight": cfg.v2_p_tight,
                "v3_m_lo_frac": cfg.v3_m_lo_frac,
                "v3_noise_std": cfg.v3_noise_std,
                "seq_len": args.seq_len,
                "total_tokens": args.total_tokens,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "tokens_per_step": args.batch_size * args.grad_accum * args.seq_len,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_frac": args.warmup_frac,
                "weight_decay": args.weight_decay,
                "capacity_warmup_frac": args.capacity_warmup_frac,
                "ruler_sft_steps": args.ruler_sft_steps,
                "ruler_sft_lr": args.ruler_sft_lr,
                "ruler_samples": args.ruler_samples,
                "eval_lengths": list(eval_lengths),
                "ruler_lengths": list(ruler_lengths),
            },
            "runs": runs,
        }
        _write_json_atomic(payload, out_path)
        print(f"Saved incremental 125M results ({len(runs)}/{len(archs)} arms) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
