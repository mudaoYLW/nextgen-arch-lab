"""Clean state-only streaming VRAM & throughput profiler (`O(T)` KV-cache vs `O(1)` recurrent/episodic state).

Uses `model.forward_streaming(..., return_last_only=True)` so `[B, T, V]` output logits are never
materialized across the full sequence, isolating true persistent memory footprint and streaming speed
across `T in {512, 1024, 2048, 4096, 8192, 16384, 32768}`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import torch

from ruleshift.public_bench.models import PublicModelConfig, build_public_model, has_official_fla
from ruleshift.public_bench.text_lm import GPT2_VOCAB_PADDED, profile_streaming_memory_and_speed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        default="transformer_rope,transformer_swa,gdn_fla,gdn_hybrid,tri_memory,tri_memory_wy",
    )
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--window-size", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--epi-bank-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lengths", default="512,1024,2048,4096,8192,16384,32768")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", default="public_vram_speed_profile.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if "gdn_fla" in models and not has_official_fla():
        models = [m for m in models if m != "gdn_fla"]
    lengths = tuple(int(x.strip()) for x in args.lengths.split(",") if x.strip())

    cfg = PublicModelConfig(
        vocab_size=GPT2_VOCAB_PADDED,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        window_size=args.window_size,
        chunk_size=args.chunk_size,
        epi_bank_size=args.epi_bank_size,
    )

    profiles: dict[str, dict] = {}
    for arch in models:
        torch.manual_seed(42)
        model = build_public_model(arch, cfg).to(device)
        prof = profile_streaming_memory_and_speed(
            model,
            lengths=lengths,
            batch_size=args.batch_size,
            vocab_size=GPT2_VOCAB_PADDED,
            chunk_size=args.chunk_size,
            return_last_only=True,
            device=device,
            use_bf16=(not args.no_bf16),
        )
        profiles[arch] = {
            "params_total": model.num_parameters(exclude_embeddings=False),
            "params_non_emb": model.num_parameters(exclude_embeddings=True),
            "lengths": prof,
        }
        line = " | ".join(
            f"T={L}: {prof[str(L)]['peak_delta_mib']:.1f}MiB ({prof[str(L)]['tok_per_s']/1e3:.1f}k/s)"
            if "peak_delta_mib" in prof[str(L)]
            else f"T={L}: ERR"
            for L in lengths
        )
        print(f"  [{arch:<18}] {line}", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "profiles": profiles,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved state-only VRAM/speed profile to {args.out}", flush=True)


if __name__ == "__main__":
    main()
