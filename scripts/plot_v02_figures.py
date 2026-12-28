"""Generate publication-grade v0.2.0 figures directly from committed Phase 6 JSONs.

Usage:
    uv run --with matplotlib python scripts/plot_v02_figures.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "public_bench"
ASSETS = ROOT / "assets"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def _load_runs_by_arch(filename: str) -> dict[str, list[dict]]:
    data = json.loads((RESULTS / filename).read_text(encoding="utf-8"))
    runs = data.get("runs", data.get("results", []))
    by_arch: dict[str, list[dict]] = {}
    for r in runs:
        by_arch.setdefault(r["arch"], []).append(r)
    return by_arch


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.6,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def make_fig1_e2e_scaling() -> Path:
    data = json.loads((RESULTS / "public_phase6_swa_otm_scaling.json").read_text(encoding="utf-8"))
    swa_by_t = data["swa_scaling"]["by_T"]
    lay_by_t = data["single_layer_scaling"]["by_T"]
    mod_by_t = data["full_18m_scaling"]["by_T"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=220)
    fig.suptitle(
        "Phase 6 End-to-End O(T) Scaling (Tesla T4 FP16, Fixed B·T = 8,192 Tokens/Step; T=16K at B=1)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )

    # ---- Left panel: Single-layer Activation VRAM (log y) ----
    swa_ts = sorted(int(k) for k in swa_by_t.keys())
    swa_old_mem = [swa_by_t[str(t)]["swa_masked_sdpa_O_T2"]["peak_act_mib"] for t in swa_ts]
    swa_new_mem = [swa_by_t[str(t)]["swa_triton_flash_O_TW"]["peak_act_mib"] for t in swa_ts]
    swa_sp_16k = swa_by_t["16384"]["swa_masked_sdpa_O_T2"]["ms_per_step"] / swa_by_t["16384"]["swa_triton_flash_O_TW"]["ms_per_step"]
    swa_mem_16k = swa_old_mem[-1] / swa_new_mem[-1]

    lay_ts = sorted(int(k) for k in lay_by_t.keys())
    epi_old_mem = [lay_by_t[str(t)]["tri_v2_no_scratch_O_T2"]["peak_act_mib"] for t in lay_ts]
    epi_new_mem = [lay_by_t[str(t)]["compact_epi_v3_O_TM"]["peak_act_mib"] for t in lay_ts]
    epi_sp_8k = lay_by_t["8192"]["tri_v2_no_scratch_O_T2"]["ms_per_step"] / lay_by_t["8192"]["compact_epi_v3_O_TM"]["ms_per_step"]

    x_swa = np.arange(len(swa_ts))
    x_lay = np.arange(len(lay_ts))

    ax1.plot(x_swa, swa_old_mem, "--o", color="#94A3B8", lw=2.0, ms=5.5, label="Old SWA Masked SDPA O(T²)")
    ax1.plot(x_swa, swa_new_mem, "-s", color="#0EA5E9", lw=2.5, ms=6.2, label="New Flash SWA O(T·W) [swa_ops.py]")
    ax1.plot(x_lay, epi_old_mem, "--^", color="#F97316", lw=2.0, ms=5.8, label="Old Episodic V2 O(T²)")
    ax1.plot(x_lay, epi_new_mem, "-D", color="#10B981", lw=2.5, ms=6.2, label="New Compact OTM O(T·M) [compact_ops.py]")

    ax1.set_yscale("log")
    ax1.set_ylim(28, 5200)
    ax1.set_xticks(x_swa)
    ax1.set_xticklabels([f"{t // 1024}K" if t >= 1024 else str(t) for t in swa_ts])
    ax1.set_xlabel("Sequence Length T")
    ax1.set_ylabel("Single-Layer Peak Activation VRAM (MiB, log)")
    ax1.set_title("A. Single-Layer Activation Memory: O(T²) → Flat O(T)")
    ax1.grid(True, which="major", alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", framealpha=0.95)

    ax1.annotate(
        f"SWA @16K:\n{swa_mem_16k:.1f}× less VRAM\n({swa_sp_16k:.1f}× faster)",
        xy=(x_swa[-1], swa_new_mem[-1]),
        xytext=(3.95, 185.0),
        fontsize=8.3,
        fontweight="bold",
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F9FF", edgecolor="#38BDF8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.annotate(
        f"OTM @8K: 137.0 MiB flat\n(3.02× less VRAM, {epi_sp_8k:.2f}× faster)",
        xy=(x_lay[-1], epi_new_mem[-1]),
        xytext=(1.35, 680.0),
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#34D399", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=-0.16"),
    )

    # ---- Right panel: Full 6-layer 18M Throughput + VRAM delta ----
    mod_ts = sorted(int(k) for k in mod_by_t.keys())
    xm = np.arange(len(mod_ts))

    series = [
        ("transformer_rope", "Full RoPE (O(T²) attn)", "#64748B", "--o"),
        ("gdn_fla_hybrid", "gdn_fla_hybrid (O(T) + Flash SWA)", "#2563EB", "-^"),
        ("tri_memory_v2_no_scratch", "Old tri_v2_no_scratch (O(T²))", "#EF4444", "--v"),
        ("dual_memory_otm_anchored", "dual_memory_otm_anchored (Ours, O(T))", "#059669", "-D"),
    ]
    for arch, label, color, fmt in series:
        ys = [mod_by_t[str(t)][arch]["tok_per_s"] / 1e3 for t in mod_ts]
        dv = mod_by_t[str(mod_ts[-1])][arch]["peak_vram_mib"] - mod_by_t[str(mod_ts[0])][arch]["peak_vram_mib"]
        lw = 2.7 if arch == "dual_memory_otm_anchored" else 2.0
        ms = 6.5 if arch == "dual_memory_otm_anchored" else 5.5
        ax2.plot(xm, ys, fmt, color=color, lw=lw, ms=ms, label=f"{label}  [ΔVRAM {dv:+.1f} MiB]")

    ax2.set_xticks(xm)
    ax2.set_xticklabels([f"{t // 1024}K" if t >= 1024 else str(t) for t in mod_ts])
    ax2.set_ylim(0, 69)
    ax2.set_xlabel("Sequence Length T  (fixed B·T = 8,192)")
    ax2.set_ylabel("Full 18M Training Throughput (k tok/s)")
    ax2.set_title("B. Whole-Model 18M Training Step (6L, FP16 + AdamW)")
    ax2.grid(True, alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", framealpha=0.96, fontsize=8.0)

    otm_8k = mod_by_t["8192"]["dual_memory_otm_anchored"]["tok_per_s"] / 1e3
    old_8k = mod_by_t["8192"]["tri_memory_v2_no_scratch"]["tok_per_s"] / 1e3
    saved_mib = mod_by_t["8192"]["tri_memory_v2_no_scratch"]["peak_vram_mib"] - mod_by_t["8192"]["dual_memory_otm_anchored"]["peak_vram_mib"]
    ax2.annotate(
        f"Ours @8K: {otm_8k:.1f}k tok/s\n{otm_8k / old_8k:.2f}× faster, -{saved_mib:.0f} MiB vs old O(T²)\nTotal 16× ΔVRAM: only +6.0 MiB",
        xy=(xm[-1], otm_8k),
        xytext=(1.62, 55.2),
        fontsize=8.2,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#34D399", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=0.18"),
    )

    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    out_path = ASSETS / "fig1_v02_e2e_scaling.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_fig2_wt103_and_passkey() -> Path:
    v2_base = _load_runs_by_arch("public_wikitext103_v2_converged_3seed.json")
    otm_base = _load_runs_by_arch("public_wikitext103_otm_t512_3seed.json")
    p6_pre = _load_runs_by_arch("public_wikitext103_p6_decay_t512_3seed.json")
    p6_fix = _load_runs_by_arch("public_wikitext103_p6_fixed_t512_3seed.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=220)
    fig.suptitle(
        "Converged WikiText-103 (18M, 29.5M tok, 3 Seeds, Strict streaming=True, M=256) & Passkey Extrapolation",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )

    # ---- Left panel: Val PPL@512 and Val PPL@1024 ----
    bars_spec = [
        ("SWA\n(O(1))", v2_base["transformer_swa"], "#94A3B8"),
        ("GDN-FLA\nHybrid (O(1))", v2_base["gdn_fla_hybrid"], "#2563EB"),
        ("Full RoPE\n(O(T) KV)", v2_base["transformer_rope"], "#475569"),
        ("OTM\n(all γ=1)", otm_base["dual_memory_otm"], "#14B8A6"),
        ("OTM Decay\n(WD-fixed)", p6_fix["dual_memory_otm_decay"], "#0EA5E9"),
        ("OTM Anchored\n(Ours, 25% γ=1)", p6_fix["dual_memory_otm_anchored"], "#059669"),
    ]
    labels = [b[0] for b in bars_spec]
    ppl512_m, ppl512_s = zip(*[_mean_std([r["metrics"]["val_ppl_512"] for r in b[1]]) for b in bars_spec])
    ppl1024_m, ppl1024_s = zip(*[_mean_std([r["metrics"]["val_ppl_1024_stream"] for r in b[1]]) for b in bars_spec])
    colors = [b[2] for b in bars_spec]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ppl512_m, w, yerr=ppl512_s, capsize=3.5, color=colors, alpha=0.55, edgecolor=colors, lw=1.1, label="Val PPL @512 ↓")
    b2 = ax1.bar(x + w / 2, ppl1024_m, w, yerr=ppl1024_s, capsize=3.5, color=colors, alpha=0.95, edgecolor="#0F172A", lw=0.7, label="Val PPL @1024 Stream ↓")

    for rect, m, s in zip(b1, ppl512_m, ppl512_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, m + s + 0.35, f"{m:.1f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
    for rect, m, s in zip(b2, ppl1024_m, ppl1024_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, m + s + 0.35, f"{m:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")

    ax1.set_ylim(50.0, 71.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylabel("Validation Perplexity (Lower is Better)")
    ax1.set_title("A. Real-Text LM Quality (mean ± std, 3 seeds)")
    ax1.grid(True, axis="y", alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", ncol=2, framealpha=0.95, fontsize=8.1)

    gdn_1024 = round(ppl1024_m[1], 2)
    anch_1024 = round(ppl1024_m[-1], 2)
    rope_1024 = round(ppl1024_m[2], 2)
    ax1.annotate(
        f"Anchored @1024: {anch_1024:.2f} ± {ppl1024_s[-1]:.2f}\n({anch_1024 - gdn_1024:+.2f} vs GDN, {anch_1024 - rope_1024:+.2f} vs RoPE)",
        xy=(x[-1] + w / 2, ppl1024_m[-1] + ppl1024_s[-1] + 1.35),
        xytext=(2.32, 65.8),
        fontsize=8.1,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#34D399", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    # ---- Right panel: Passkey Extrapolation (512..4096 = 16x M) ----
    lens = [512, 1024, 2048, 4096]
    xl = np.arange(len(lens))

    pk_curves = [
        ("OTM (all γ=1.0)", otm_base["dual_memory_otm"], "#14B8A6", "--o", 1.9),
        ("OTM Anchored (Ours, 25% γ=1.0)", p6_fix["dual_memory_otm_anchored"], "#059669", "-D", 2.8),
        ("OTM Decay (WD fixed)", p6_fix["dual_memory_otm_decay"], "#0EA5E9", "-s", 2.2),
        ("OTM Decay (pre-WD bug)", p6_pre["dual_memory_otm_decay"], "#F59E0B", ":^", 2.1),
        ("Full RoPE (O(T) KV)", v2_base["transformer_rope"], "#475569", "--v", 2.0),
        ("GDN-FLA / SWA (O(1))", v2_base["gdn_fla_hybrid"], "#EF4444", "-x", 2.0),
    ]
    for lbl, runs, color, fmt, lw in pk_curves:
        ys = [_mean_std([r["metrics"][f"passkey_{L}_exact"] * 100.0 for r in runs])[0] for L in lens]
        ax2.plot(xl, ys, fmt, color=color, lw=lw, ms=6.0, label=lbl)

    ax2.set_xticks(xl)
    ax2.set_xticklabels(["512\n(2×M)", "1024\n(4×M)", "2048\n(8×M)", "4096\n(16×M)"])
    ax2.set_ylim(-5, 118)
    ax2.set_xlabel("Evaluation Context Length (trained at T=512, M=256)")
    ax2.set_ylabel("Passkey Exact-Match Accuracy (%)")
    ax2.set_title("B. Zero-Shot Extrapolation & Causal Decay Ablation")
    ax2.grid(True, alpha=0.65)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", framealpha=0.95, fontsize=8.0)

    ax2.annotate(
        "95.8% (+35.4pp from 25% γ=1 anchor)",
        xy=(3.0, 95.8),
        xytext=(0.75, 107.8),
        fontsize=8.0,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ECFDF5", edgecolor="#34D399", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0, connectionstyle="arc3,rad=-0.10"),
    )
    ax2.annotate(
        "60.4% (+35.4pp\nfrom WD bug fix)",
        xy=(3.0, 60.4),
        xytext=(1.75, 44.0),
        fontsize=8.0,
        fontweight="bold",
        color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor="#38BDF8", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.0),
    )
    ax2.annotate(
        "25.0% (pre-WD bug)",
        xy=(3.0, 25.0),
        xytext=(1.68, 25.5),
        fontsize=7.9,
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#FBBF24", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9),
    )

    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    out_path = ASSETS / "fig2_v02_wt103_passkey.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    _setup_style()
    p1 = make_fig1_e2e_scaling()
    p2 = make_fig2_wt103_and_passkey()
    print(f"Generated:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
