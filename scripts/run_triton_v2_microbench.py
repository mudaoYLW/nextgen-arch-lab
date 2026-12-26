"""CUDA Numerical Parity & End-to-End Training Speed/VRAM Microbenchmark for TriMemory-V2 Triton Kernels.

Verifies on GPU:
  1. Exact forward & backward numerical accuracy of all 3 Triton kernels (`fused_overwrite_hazard` with per-head
     `tau_ow`, `fused_episodic_rbf_attn`, and `fused_wy_state_scan`) for BOTH `use_tensor_cores=False` (IEEE FP32)
     and `use_tensor_cores=True` (dynamic block-max FP16 Tensor Core `tl.dot`) against PyTorch eager FP32 references.
  2. Real end-to-end `TriMemoryV2Layer` (zero `[B, H, T, T]` alloc!) forward+backward latency and peak VRAM vs
     eager `TriMemoryFastLayer` (V1).
  3. Full 6-layer `18M` (`d=256, L=6, H=4, W=64, C=32, M=256, B=24, T=512`) training step throughput (tok/s) and
     peak VRAM across `transformer_rope`, `transformer_swa`, `gdn_fla_hybrid`, `tri_memory` (V1), `tri_memory_v2`,
     and `tri_memory_v2_no_scratch` — matching the exact WikiText-103 training workload.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from ruleshift.public_bench.models import PublicModelConfig, TriMemoryV2Layer, build_public_model, has_official_fla
from ruleshift.public_bench.text_lm import GPT2_VOCAB_PADDED
from ruleshift.public_bench.triton_ops import (
    HAS_TRITON,
    fused_episodic_rbf_attn,
    fused_overwrite_hazard,
    fused_wy_state_scan,
    ref_episodic_rbf_attn,
    ref_overwrite_hazard,
    ref_wy_state_scan,
)
from ruleshift.stream.models import TriMemoryFastLayer


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def check_triton_numerical_parity(device: torch.device) -> dict:
    """Measure max abs errors of all 3 Triton kernels (IEEE FP32 and FP16 TC) vs eager FP32 references."""
    B, H, T, D, C = 4, 4, 128, 64, 32
    N_c = T // C
    out: dict = {"has_triton": HAS_TRITON, "shape": {"B": B, "H": H, "T": T, "D": D, "C": C}}

    for mode_name, use_tc in (("ieee_fp32", False), ("tensor_core_fp16", True)):
        torch.manual_seed(42)
        q = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
        k = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
        k[:, :, 64:80] = k[:, :, 0:16]  # guarantee active overwrite hazard > 0
        v = torch.randn(B, H, T, D, device=device)
        w = torch.sigmoid(torch.randn(B, H, T, device=device))
        eta = torch.tensor([0.5, 0.7, 0.85, 0.95], device=device).view(1, H, 1, 1)
        tau = torch.tensor([0.55, 0.65, 0.72, 0.80], device=device).view(1, H, 1, 1)
        beta = torch.tensor([8.0, 12.0, 16.0, 20.0], device=device).view(1, H, 1, 1)

        # 1. Overwrite hazard
        kr, wr, er, tr = [t.clone().requires_grad_(True) for t in (k, w, eta, tau)]
        kf, wf, ef, tf = [t.clone().requires_grad_(True) for t in (k, w, eta, tau)]
        hr = ref_overwrite_hazard(kr, wr, er, tr, C)
        hf = fused_overwrite_hazard(kf, wf, ef, tf, C, use_tensor_cores=use_tc)
        go = torch.randn_like(hr)
        (hr * go).sum().backward()
        (hf * go).sum().backward()
        ow_err = {
            "fwd": float((hr - hf).detach().abs().max()),
            "dK": float((kr.grad - kf.grad).abs().max()),
            "dW": float((wr.grad - wf.grad).abs().max()),
            "dEta": float((er.grad - ef.grad).abs().max()),
            "dTau": float((tr.grad - tf.grad).abs().max()),
        }

        # 2. Episodic RBF attention (causal entries only for dWa; non-causal entries are multiplied by 0 upstream)
        chunk_id = torch.arange(T, device=device) // C
        causal = (torch.arange(N_c, device=device)[:, None] > chunk_id[None, :]).float()
        wa0 = w.detach()[:, :, None, :] * causal[None, None, :, :]
        qr, kr2, vr, war, br = [t.clone().requires_grad_(True) for t in (q, k, v, wa0, beta)]
        qf, kf2, vf, waf, bf = [t.clone().requires_grad_(True) for t in (q, k, v, wa0, beta)]
        yr, wsr = ref_episodic_rbf_attn(qr, kr2, vr, war, br, C)
        yf, wsf = fused_episodic_rbf_attn(qf, kf2, vf, waf, bf, C, use_tensor_cores=use_tc)
        gy, gws = torch.randn_like(yr), torch.randn_like(wsr)
        ((yr * gy).sum() + (wsr * gws).sum()).backward()
        ((yf * gy).sum() + (wsf * gws).sum()).backward()
        epi_err = {
            "y": float((yr - yf).detach().abs().max()),
            "w_sum": float((wsr - wsf).detach().abs().max()),
            "dQ": float((qr.grad - qf.grad).abs().max()),
            "dK": float((kr2.grad - kf2.grad).abs().max()),
            "dV": float((vr.grad - vf.grad).abs().max()),
            "causal_dWa": float(((war.grad - waf.grad) * causal[None, None, :, :]).abs().max()),
            "dBeta": float((br.grad - bf.grad).abs().max()),
        }

        # 3. WY State Scan
        U0 = torch.randn(B, H, N_c, C, D, device=device) * 0.5
        W0 = torch.randn(B, H, N_c, C, D, device=device) * 0.2
        K0 = torch.randn(B, H, N_c, C, D, device=device) * 0.2
        dec0 = torch.rand(B, H, N_c, device=device) * 0.5 + 0.45
        M0 = torch.randn(B, H, D, D, device=device) * 0.1
        ur, wwr, ksr, dr, mr = [t.clone().requires_grad_(True) for t in (U0, W0, K0, dec0, M0)]
        uf, wwf, ksf, df, mf = [t.clone().requires_grad_(True) for t in (U0, W0, K0, dec0, M0)]
        uor, hor, mfr = ref_wy_state_scan(ur, wwr, ksr, dr, mr)
        uof, hof, mff = fused_wy_state_scan(uf, wwf, ksf, df, mf, use_tensor_cores=use_tc)
        gu, gh, gm = torch.randn_like(uor), torch.randn_like(hor), torch.randn_like(mfr)
        ((uor * gu).sum() + (hor * gh).sum() + (mfr * gm).sum()).backward()
        ((uof * gu).sum() + (hof * gh).sum() + (mff * gm).sum()).backward()
        wy_err = {
            "U_out": float((uor - uof).detach().abs().max()),
            "H_out": float((hor - hof).detach().abs().max()),
            "M_fin": float((mfr - mff).detach().abs().max()),
            "dU": float((ur.grad - uf.grad).abs().max()),
            "dW": float((wwr.grad - wwf.grad).abs().max()),
            "dK": float((ksr.grad - ksf.grad).abs().max()),
            "dDec": float((dr.grad - df.grad).abs().max()),
            "dM0": float((mr.grad - mf.grad).abs().max()),
        }

        out[mode_name] = {"overwrite_hazard": ow_err, "episodic_rbf": epi_err, "wy_state_scan": wy_err}
    return out


def bench_single_layer(device: torch.device, *, B: int = 24, T: int = 512, D: int = 256, H: int = 4, C: int = 32) -> dict:
    """Measure end-to-end single-layer fwd+bwd latency & peak activation VRAM (zero [B,H,T,T] verification!)."""
    amp_dtype = _select_amp_dtype(device)
    amp_on = amp_dtype != torch.float32
    res: dict = {"B": B, "T": T, "D": D, "H": H, "C": C}

    layers = {
        "tri_v1_eager": TriMemoryFastLayer(D, H, chunk_size=C, epi_bank_size=256).to(device),
        "tri_v2_fused_tc": TriMemoryV2Layer(D, H, chunk_size=C, epi_bank_size=256, enable_scratchpad=True).to(device),
        "tri_v2_no_scratch": TriMemoryV2Layer(D, H, chunk_size=C, epi_bank_size=256, enable_scratchpad=False).to(device),
    }
    for name, layer in layers.items():
        layer.train()
        u = torch.randn(B, T, D, device=device, requires_grad=True)
        for _ in range(5):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                y = layer(u)
                loss = y.square().mean()
            loss.backward()
            layer.zero_grad(set_to_none=True)
            u.grad = None
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            base_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                y = layer(u)
                loss = y.square().mean()
            loss.backward()
            layer.zero_grad(set_to_none=True)
            u.grad = None
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - base_mib
        else:
            peak_delta = 0.0
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        res[name] = {"ms_per_step": round(ms, 2), "peak_act_mib": round(peak_delta, 1)}
        del layer, u
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def bench_full_18m_train_step(device: torch.device, *, B: int = 24, T: int = 512, iters: int = 25) -> dict:
    """Measure full 6-layer 18M WikiText-103 training step throughput (tok/s) and peak VRAM across all architectures."""
    amp_dtype = _select_amp_dtype(device)
    amp_on = amp_dtype != torch.float32
    cfg = PublicModelConfig(
        vocab_size=GPT2_VOCAB_PADDED, d_model=256, n_layers=6, n_heads=4, window_size=64, chunk_size=32, epi_bank_size=256
    )
    archs = ["transformer_rope", "transformer_swa", "tri_memory", "tri_memory_v2", "tri_memory_v2_no_scratch"]
    if has_official_fla():
        archs.insert(2, "gdn_fla_hybrid")

    res: dict = {"B": B, "T": T, "iters": iters, "amp_dtype": str(amp_dtype)}
    for arch in archs:
        torch.manual_seed(42)
        model = build_public_model(arch, cfg).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        inp = torch.randint(0, GPT2_VOCAB_PADDED, (B, T), device=device)
        tgt = torch.randint(0, GPT2_VOCAB_PADDED, (B, T), device=device)

        # Warmup (includes any Triton JIT / fla autotune)
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, GPT2_VOCAB_PADDED), tgt.reshape(-1))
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
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, GPT2_VOCAB_PADDED), tgt.reshape(-1))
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
        res[arch] = {
            "params_non_emb": model.num_parameters(exclude_embeddings=True),
            "ms_per_step": round(dt * 1000.0 / iters, 2),
            "tok_per_s": round(tok_s, 1),
            "peak_vram_mib": round(peak_mib, 1),
        }
        print(
            f"  [18M train {arch:<24}] {tok_s/1e3:5.1f}k tok/s | {dt*1000/iters:6.1f} ms/step | peak={peak_mib:6.1f} MiB",
            flush=True,
        )
        del model, opt, inp, tgt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/public_bench/public_triton_v2_microbench.json")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"=== TriMemory-V2 Triton Parity & End-to-End Microbenchmark ({device}) ===", flush=True)
    parity = check_triton_numerical_parity(device)
    print("Numerical parity:", json.dumps(parity, indent=2), flush=True)
    single_layer = bench_single_layer(device)
    print("Single-layer fwd+bwd:", json.dumps(single_layer, indent=2), flush=True)
    full_18m = bench_full_18m_train_step(device)

    payload = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "numerical_parity": parity,
        "single_layer_B24_T512": single_layer,
        "full_18m_train_B24_T512": full_18m,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved microbenchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
