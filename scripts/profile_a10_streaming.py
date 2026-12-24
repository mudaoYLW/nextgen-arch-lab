"""Streaming Latency, Throughput, and Memory Footprint Profiler (`T = 512 .. 8192`).

Compares `M0-Full` (unbounded O(T) KV cache + O(T^2) prefill/stream cost) against bounded-state
architectures (`M0-Window`, `M1-GDN`, `M2-Titans`, `A10-Full`) on real GPU hardware.
Measures:
  1. End-to-end streaming latency (`ms`) and throughput (`tok/s`)
  2. Peak CUDA allocated memory (`MiB`)
  3. Exact persistent recurrent/KV state bytes held after streaming `T` tokens (`state_mib`)
"""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any
import torch

from ruleshift.stream import VOCAB_SIZE, build_stream_model


def _tensor_bytes(obj: Any) -> int:
    """Recursively sum `.numel() * .element_size()` for tensors inside nested tuples/lists/dataclasses."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_bytes(x) for x in obj)
    if is_dataclass(obj):
        return sum(_tensor_bytes(getattr(obj, f.name)) for f in fields(obj))
    return 0


@torch.no_grad()
def _stream_and_measure_state(model: torch.nn.Module, tokens: torch.Tensor, amp_dtype: torch.dtype) -> int:
    """Run exact `forward_streaming` chunk loop and return persistent state bytes at end of stream."""
    B, T = tokens.shape
    C = model.cfg.chunk_size
    dev = tokens.device
    kv_caches: list[Any] = [None] * len(model.blocks)
    mem_states: list[Any] = [
        blk.fast_mem.init_state(B, dev) if blk.has_fast else None for blk in model.blocks
    ]
    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
        for start in range(0, T, C):
            end = min(T, start + C)
            x = model.tok_emb(tokens[:, start:end])
            for li, blk in enumerate(model.blocks):
                x, kv_caches[li], mem_states[li] = blk.forward_streaming_chunk(x, kv_caches[li], mem_states[li])
            _ = model.lm_head(model.final_norm(x))
    return _tensor_bytes(kv_caches) + _tensor_bytes(mem_states)


def profile_one(
    arch: str,
    *,
    scale: str,
    lengths: tuple[int, ...],
    batch_size: int,
    repeats: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    model = build_stream_model(arch, scale=scale).to(device)
    model.eval()
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    rows: list[dict[str, Any]] = []

    for T in lengths:
        tokens = torch.randint(16, VOCAB_SIZE, (batch_size, T), device=device, dtype=torch.long)
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        # Warmup + measure exact persistent state footprint
        state_bytes = _stream_and_measure_state(model, tokens, amp_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = _stream_and_measure_state(model, tokens, amp_dtype)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_s = (time.perf_counter() - t0) / float(repeats)
        peak_mib = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        state_mib = float(state_bytes) / (1024.0 * 1024.0)
        tok_s = float(batch_size * T) / max(1e-6, dt_s)
        row = {
            "seq_len": T,
            "latency_ms": round(dt_s * 1000.0, 2),
            "tok_per_s": round(tok_s, 1),
            "peak_vram_mib": round(peak_mib, 2),
            "state_mib": round(state_mib, 3),
        }
        rows.append(row)
        print(
            f"  [{arch:<10} {scale} T={T:5d}] {row['latency_ms']:7.1f} ms | "
            f"{row['tok_per_s']/1e3:6.1f}k tok/s | state={row['state_mib']:7.3f} MiB | peak_vram={row['peak_vram_mib']:7.1f} MiB",
            flush=True,
        )

    del model
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return {"arch": arch, "scale": scale, "batch_size": batch_size, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="10m", choices=("debug", "1m", "10m", "45m"))
    ap.add_argument("--models", default="M0-Full,M0-Window,M1-GDN,M2-Titans,A10-Full")
    ap.add_argument("--lengths", default="512,2048,4096,8192")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", default="a10_streaming_profile.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    lengths = tuple(int(x.strip()) for x in args.lengths.split(",") if x.strip())

    print(
        f"=== A10 STREAMING PROFILE | scale={args.scale} | bs={args.batch_size} | lengths={lengths} | device={device} ===",
        flush=True,
    )
    results = [
        profile_one(
            arch,
            scale=args.scale,
            lengths=lengths,
            batch_size=args.batch_size,
            repeats=args.repeats,
            device=device,
            use_bf16=(not args.no_bf16),
        )
        for arch in models
    ]
    payload = {
        "scale": args.scale,
        "batch_size": args.batch_size,
        "lengths": list(lengths),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved streaming profile to {args.out}", flush=True)


if __name__ == "__main__":
    main()
