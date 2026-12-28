"""CUDA Numerical Parity & Sequence-Length Scaling Benchmark (T=512..8192) for O(T*M*D) `dual_memory_otm`.

Verifies on GPU and writes EVERY single number to JSON (zero unlogged console-only metrics):
  1. Exact forward & backward parity of `fused_compact_episodic_memory` (Triton) vs `ref_compact_episodic_memory`
     across ALL 7 gradients (`dQ, dK, dV, dW, dBeta, dEta, dTau`) under active overwrite + heavy eviction (`M=48 < T=128`)
     and with Noisy Top-M + `m_eff_bh`.
  2. Exact CUDA parallel `forward()` vs O(1) streaming `forward_streaming()` parity for `dual_memory_otm` under
     heavy eviction (`T=256, C=32, M=48, epi_write_thresh=0.05`).
  3. Sequence-length scaling (`T in {512, 1024, 2048, 4096, 8192}`, fixed `B * T = 8192` tokens/step):
     - Single-layer fwd+bwd (`D=256, H=4, C=32, M=256`): `tri_v2_no_scratch` (O(T^2)) vs `compact_epi_v3` (O(T*M)).
     - Full 6-layer 18M model training step (`d=256, L=6, H=4, W=64, C=32, M=256`): `transformer_rope`,
       `gdn_fla_hybrid`, `tri_memory_v2_no_scratch` (O(T^2)), and `dual_memory_otm` (O(T*M)).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from ruleshift.public_bench.compact_ops import (
    HAS_TRITON,
    fused_compact_episodic_memory,
    ref_compact_episodic_memory,
)
from ruleshift.public_bench.models import (
    CompactEpisodicV3Layer,
    PublicModelConfig,
    TriMemoryV2Layer,
    build_public_model,
    has_official_fla,
)
from ruleshift.public_bench.text_lm import GPT2_VOCAB_PADDED


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def check_swa_cuda_parity(device: torch.device) -> dict:
    """Compare Triton `fused_sliding_window_attn` vs masked PyTorch SDPA on FP32 & AMP (out, dQ, dK, dV)."""
    from ruleshift.public_bench.swa_ops import HAS_TRITON as SWA_TRITON, fused_sliding_window_attn, ref_sliding_window_attn

    out: dict = {"has_triton": SWA_TRITON}
    amp_dtype = _select_amp_dtype(device)
    cases = [
        ("fp32_T197_W64", 2, 4, 197, 64, 64, torch.float32),
        ("fp32_T128_W17", 2, 4, 128, 32, 17, torch.float32),
    ]
    if amp_dtype != torch.float32:
        cases.append((f"{str(amp_dtype).split('.')[-1]}_T512_W64", 2, 4, 512, 64, 64, amp_dtype))

    for name, B, H, T, D, W, dt in cases:
        torch.manual_seed(17)
        q = torch.randn(B, H, T, D, device=device, dtype=dt)
        k = torch.randn(B, H, T, D, device=device, dtype=dt)
        v = torch.randn(B, H, T, D, device=device, dtype=dt)
        do = torch.randn(B, H, T, D, device=device, dtype=dt)

        qr, kr, vr = [t.clone().requires_grad_(True) for t in (q, k, v)]
        qf, kf, vf = [t.clone().requires_grad_(True) for t in (q, k, v)]
        or_ = ref_sliding_window_attn(qr, kr, vr, W)
        of_ = fused_sliding_window_attn(qf, kf, vf, W, allow_tf32=(dt != torch.float32))
        (or_ * do).sum().backward()
        (of_ * do).sum().backward()
        out[name] = {
            "out": float((or_ - of_).detach().float().abs().max()),
            "dQ": float((qr.grad - qf.grad).float().abs().max()),
            "dK": float((kr.grad - kf.grad).float().abs().max()),
            "dV": float((vr.grad - vf.grad).float().abs().max()),
        }
    return out


def check_compact_cuda_parity(device: torch.device) -> dict:
    """Compare Triton `fused_compact_episodic_memory` vs PyTorch reference on all 8 grads (+chunk_decay) + streaming parity."""
    B, H, T, D, C, M = 4, 4, 128, 64, 32, 48  # non-power-of-two M < T forcing heavy eviction + overwrite
    N_c = T // C
    torch.manual_seed(42)
    q = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
    k = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
    k[:, :, 32:48] = k[:, :, 0:16]
    k[:, :, 64:80] = k[:, :, 16:32]
    v = torch.randn(B, H, T, D, device=device)
    w = torch.rand(B, H, T, device=device) * 0.75 + 0.15
    beta = torch.tensor([8.0, 12.0, 16.0, 20.0], device=device).view(1, H, 1, 1)
    eta = torch.tensor([0.5, 0.7, 0.85, 0.95], device=device).view(1, H, 1, 1)
    tau = torch.tensor([0.55, 0.65, 0.72, 0.80], device=device).view(1, H, 1, 1)
    gamma = torch.tensor([0.92, 0.96, 0.985, 0.997], device=device).view(1, H, 1, 1)
    m_eff = torch.tensor([[48, 24, 32, 48]] * B, dtype=torch.long, device=device)
    noise = 0.05 * torch.rand(B, H, N_c - 1, M + C, device=device)

    out: dict = {"has_triton": HAS_TRITON, "shape": {"B": B, "H": H, "T": T, "D": D, "C": C, "M": M}}
    modes: list[tuple[str, bool, bool]] = [("ieee_fp32", False, False)]
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        modes.append(("tf32_tc", True, False))
        modes.append(("bf16_tc", False, True))

    for mode_name, allow_tf32, use_bf16_tc in modes:
        tr = [t.clone().requires_grad_(True) for t in (q, k, v, w, beta, eta, tau, gamma)]
        tf = [t.clone().requires_grad_(True) for t in (q, k, v, w, beta, eta, tau, gamma)]
        yr, wsr = ref_compact_episodic_memory(*tr[:7], C, M, chunk_decay=tr[7], m_eff_bh=m_eff, noise_scores=noise)
        yf, wsf = fused_compact_episodic_memory(
            *tf[:7],
            C,
            M,
            chunk_decay=tf[7],
            m_eff_bh=m_eff,
            noise_scores=noise,
            allow_tf32=allow_tf32,
            use_bf16_tc=use_bf16_tc,
        )
        gy, gws = torch.randn_like(yr), torch.randn_like(wsr)
        ((yr * gy).sum() + (wsr * gws).sum()).backward()
        ((yf * gy).sum() + (wsf * gws).sum()).backward()
        out[mode_name] = {
            "y": float((yr - yf).detach().abs().max()),
            "w_sum": float((wsr - wsf).detach().abs().max()),
            "dQ": float((tr[0].grad - tf[0].grad).abs().max()),
            "dK": float((tr[1].grad - tf[1].grad).abs().max()),
            "dV": float((tr[2].grad - tf[2].grad).abs().max()),
            "dW": float((tr[3].grad - tf[3].grad).abs().max()),
            "dBeta": float((tr[4].grad - tf[4].grad).abs().max()),
            "dEta": float((tr[5].grad - tf[5].grad).abs().max()),
            "dTau": float((tr[6].grad - tf[6].grad).abs().max()),
            "dGamma": float((tr[7].grad - tf[7].grad).abs().max()),
        }

    # Exact CUDA parallel vs streaming parity under heavy eviction (T=256, M=48, epi_write_thresh=0.05)
    torch.manual_seed(9)
    x = torch.randint(1, 256, (2, 256), device=device)
    cfg = PublicModelConfig(
        vocab_size=256, d_model=256, n_layers=4, n_heads=4,
        window_size=64, chunk_size=32, epi_bank_size=48, epi_write_thresh=0.05,
    )
    for arch_name in ("dual_memory_otm", "dual_memory_otm_decay", "dual_memory_otm_anchored"):
        m = build_public_model(arch_name, cfg).to(device).eval()
        with torch.no_grad():
            yp = m(x)
            ys = m.forward_streaming(x)
        out[f"cuda_heavy_eviction_streaming_max_diff_{arch_name}"] = float((yp - ys).abs().max())
        del m
    del x
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def bench_layer_scaling(
    device: torch.device,
    *,
    lengths: tuple[int, ...],
    total_tokens: int = 8192,
    D: int = 256,
    H: int = 4,
    C: int = 32,
    M: int = 256,
    iters: int = 12,
) -> dict:
    """Compare single-layer fwd+bwd latency & activation VRAM across T=512..8192: O(T^2) vs O(T*M)."""
    amp_dtype = _select_amp_dtype(device)
    amp_on = amp_dtype != torch.float32
    results: dict = {"total_tokens": total_tokens, "D": D, "H": H, "C": C, "M": M, "by_T": {}}

    for T in lengths:
        B = max(1, total_tokens // T)
        row: dict = {"B": B, "T": T}
        for name, make_fn in (
            ("tri_v2_no_scratch_O_T2", lambda: TriMemoryV2Layer(D, H, chunk_size=C, epi_bank_size=M, enable_scratchpad=False)),
            ("compact_epi_v3_O_TM", lambda: CompactEpisodicV3Layer(D, H, chunk_size=C, epi_bank_size=M)),
        ):
            try:
                layer = make_fn().to(device).train()
                u = torch.randn(B, T, D, device=device, requires_grad=True)
                for _ in range(3):
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        loss = layer(u).square().mean()
                    loss.backward()
                    layer.zero_grad(set_to_none=True)
                    u.grad = None
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                    base_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
                t0 = time.perf_counter()
                for _ in range(iters):
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        loss = layer(u).square().mean()
                    loss.backward()
                    layer.zero_grad(set_to_none=True)
                    u.grad = None
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - base_mib
                else:
                    peak_mib = 0.0
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                row[name] = {
                    "ms_per_step": round(ms, 2),
                    "tok_per_s": round((B * T) / (ms / 1000.0), 1),
                    "peak_act_mib": round(peak_mib, 1),
                }
                del layer, u
            except RuntimeError as exc:
                row[name] = {"error": str(exc)[:160]}
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results["by_T"][str(T)] = row
        print(f"  [Layer T={T:4d} B={B:2d}] {json.dumps(row)}", flush=True)
    return results


def bench_swa_scaling(
    device: torch.device,
    *,
    lengths: tuple[int, ...],
    total_tokens: int = 8192,
    H: int = 4,
    D: int = 64,
    W: int = 64,
    iters: int = 12,
) -> dict:
    """Compare SWA old bool[T, T] masked SDPA vs new Triton O(T * W * D) Flash SWA across T=512..16384."""
    from ruleshift.public_bench.swa_ops import fused_sliding_window_attn, ref_sliding_window_attn

    amp_dtype = _select_amp_dtype(device)
    dt = amp_dtype if amp_dtype != torch.float32 else torch.float32
    results: dict = {"total_tokens": total_tokens, "H": H, "D": D, "W": W, "dtype": str(dt), "by_T": {}}

    for T in lengths:
        B = max(1, total_tokens // T)
        row: dict = {"B": B, "T": T}
        for name, fn in (
            ("swa_masked_sdpa_O_T2", ref_sliding_window_attn),
            ("swa_triton_flash_O_TW", fused_sliding_window_attn),
        ):
            try:
                q = torch.randn(B, H, T, D, device=device, dtype=dt, requires_grad=True)
                k = torch.randn(B, H, T, D, device=device, dtype=dt, requires_grad=True)
                v = torch.randn(B, H, T, D, device=device, dtype=dt, requires_grad=True)
                for _ in range(3):
                    fn(q, k, v, W).float().square().mean().backward()
                    q.grad = k.grad = v.grad = None
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                    base_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn(q, k, v, W).float().square().mean().backward()
                    q.grad = k.grad = v.grad = None
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - base_mib
                else:
                    peak_mib = 0.0
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                row[name] = {
                    "ms_per_step": round(ms, 2),
                    "tok_per_s": round((B * T) / (ms / 1000.0), 1),
                    "peak_act_mib": round(peak_mib, 1),
                }
                del q, k, v
            except RuntimeError as exc:
                row[name] = {"error": str(exc)[:160]}
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results["by_T"][str(T)] = row
        print(f"  [SWA   T={T:5d} B={B:2d}] {json.dumps(row)}", flush=True)
    return results


def bench_full_model_scaling(
    device: torch.device,
    *,
    lengths: tuple[int, ...],
    total_tokens: int = 8192,
    scale: str = "18m",
    C: int = 32,
    M: int | None = None,
    iters: int = 12,
) -> dict:
    """Compare full 18M or 125M model training throughput & peak VRAM across sequence lengths (fixed B*T)."""
    amp_dtype = _select_amp_dtype(device)
    amp_on = amp_dtype != torch.float32
    if scale == "125m":
        M_eff = 512 if M is None else int(M)
        cfg = PublicModelConfig(
            vocab_size=GPT2_VOCAB_PADDED,
            d_model=768,
            n_layers=12,
            n_heads=12,
            window_size=128,
            chunk_size=C,
            epi_bank_size=M_eff,
            v2_p_tight=0.15,
            v3_m_lo_frac=0.50,
        )
        archs = ["transformer_rope", "dual_memory_otm_anchored"]
        if has_official_fla():
            archs.insert(1, "gdn_fla_hybrid")
    else:
        M_eff = 256 if M is None else int(M)
        cfg = PublicModelConfig(
            vocab_size=GPT2_VOCAB_PADDED,
            d_model=256,
            n_layers=6,
            n_heads=4,
            window_size=64,
            chunk_size=C,
            epi_bank_size=M_eff,
        )
        archs = [
            "transformer_rope",
            "tri_memory_v2_no_scratch",
            "dual_memory_otm",
            "dual_memory_otm_decay",
            "dual_memory_otm_anchored",
        ]
        if has_official_fla():
            archs.insert(1, "gdn_fla_hybrid")

    results: dict = {
        "scale": scale,
        "total_tokens": total_tokens,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "window_size": cfg.window_size,
        "C": C,
        "M": M_eff,
        "amp_dtype": str(amp_dtype),
        "by_T": {},
    }

    for T in lengths:
        B = max(1, total_tokens // T)
        row: dict = {"B": B, "T": T}
        for arch in archs:
            try:
                torch.manual_seed(42)
                model = build_public_model(arch, cfg).to(device).train()
                opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3)
                scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
                inp = torch.randint(0, GPT2_VOCAB_PADDED, (B, T), device=device)
                tgt = torch.randint(0, GPT2_VOCAB_PADDED, (B, T), device=device)

                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        loss = F.cross_entropy(model(inp).reshape(-1, GPT2_VOCAB_PADDED), tgt.reshape(-1))
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        loss = F.cross_entropy(model(inp).reshape(-1, GPT2_VOCAB_PADDED), tgt.reshape(-1))
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                else:
                    peak_mib = 0.0
                dt = time.perf_counter() - t0
                tok_s = (iters * B * T) / max(1e-6, dt)
                row[arch] = {
                    "params_total": model.num_parameters(exclude_embeddings=False),
                    "params_non_emb": model.num_parameters(exclude_embeddings=True),
                    "ms_per_step": round(dt * 1000.0 / iters, 2),
                    "tok_per_s": round(tok_s, 1),
                    "peak_vram_mib": round(peak_mib, 1),
                }
                print(
                    f"  [{scale.upper()} T={T:4d} B={B:2d} {arch:<24}] {tok_s/1e3:6.1f}k tok/s | {dt*1000/iters:6.1f} ms | peak={peak_mib:7.1f} MiB",
                    flush=True,
                )
                del model, opt, inp, tgt
            except RuntimeError as exc:
                row[arch] = {"error": str(exc)[:160]}
                print(f"  [{scale.upper()} T={T:4d} B={B:2d} {arch:<24}] ERR: {str(exc)[:100]}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results["by_T"][str(T)] = row
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scale", choices=("18m", "125m"), default="18m")
    ap.add_argument("--swa-lengths", default="512,1024,2048,4096,8192,16384")
    ap.add_argument("--layer-lengths", default="512,1024,2048,4096,8192")
    ap.add_argument("--model-lengths", default="512,1024,2048,4096,8192")
    ap.add_argument("--total-tokens", type=int, default=8192)
    ap.add_argument("--bank-size", type=int, default=None)
    ap.add_argument("--out", default="results/public_bench/public_otm_scaling_bench.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    swa_lens = tuple(int(x) for x in args.swa_lengths.split(",") if x.strip())
    layer_lens = tuple(int(x) for x in args.layer_lengths.split(",") if x.strip())
    model_lens = tuple(int(x) for x in args.model_lengths.split(",") if x.strip())

    print(f"=== O(T*M*D) Compact Episodic + O(T*W*D) Flash SWA Parity & Scaling ({device}, scale={args.scale}) ===", flush=True)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    swa_parity = check_swa_cuda_parity(device)
    print("SWA Parity:", json.dumps(swa_parity, indent=2), flush=True)
    parity = check_compact_cuda_parity(device)
    print("Compact Parity:", json.dumps(parity, indent=2), flush=True)
    swa_H = 12 if args.scale == "125m" else 4
    swa_W = 128 if args.scale == "125m" else 64
    layer_D = 768 if args.scale == "125m" else 256
    layer_H = 12 if args.scale == "125m" else 4
    layer_M = (512 if args.scale == "125m" else 256) if args.bank_size is None else int(args.bank_size)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        swa_res = bench_swa_scaling(device, lengths=swa_lens, total_tokens=args.total_tokens, H=swa_H, D=64, W=swa_W)
        layer_res = bench_layer_scaling(
            device, lengths=layer_lens, total_tokens=args.total_tokens, D=layer_D, H=layer_H, M=layer_M
        )
        model_res = bench_full_model_scaling(
            device, lengths=model_lens, total_tokens=args.total_tokens, scale=args.scale, M=args.bank_size
        )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    payload = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "scale": args.scale,
        "swa_parity": swa_parity,
        "parity": parity,
        "swa_scaling": swa_res,
        "single_layer_scaling": layer_res,
        f"full_{args.scale}_scaling": model_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved O(T*M) + Flash SWA scaling benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
