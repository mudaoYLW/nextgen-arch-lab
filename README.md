# nextgen-arch-lab

[![CI](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tech Report](https://img.shields.io/badge/Tech_Report-v1.0.0-10B981.svg)](docs/TECHNICAL_REPORT_V1.0.md)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](pyproject.toml)

**English** | [简体中文](README_zh.md) · [**Technical Report `v1.0.0`**](docs/TECHNICAL_REPORT_V1.0.md) · [Docs Index](docs/README.md) · [Architecture Lineage](LINEAGE.md) · [Audit & Reset](AUDIT_AND_RESET.md)

---

**An open research lab testing sub-quadratic ($O(T)$ train / $O(1)$ state) memory & reasoning architectures under strict controlled benchmarks, reusable Triton kernels, and radical scientific honesty.**

---

## Project Map at a Glance (What We Did · What We Found · What's Next)

Every line of code and experiment in this repository belongs to **one of three clearly separated stages**:

| Stage | Status & Location | Research Question | Verdict / Deliverable |
|---|---|---|---|
| **Stage 0 · Phase 1** *(Early Prototypes)* | **Archived & Audited** ([`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md), `docs/01..14`) | Synthetic rule-shift sandboxes & STS2 RL prototypes (`A1–A12`) | Audited line-by-line & frozen for transparency. **Do not cite as SOTA.** |
| **Stage 1 · Phase A** *(Bounded Episodic KV)* | **Completed & Published — `v1.0.0` on `main`** ([`TECHNICAL_REPORT_V1.0.md`](docs/TECHNICAL_REPORT_V1.0.md)) | Can end-to-end $O(T)$ **bounded content-overwrite episodic KV** (`dual_memory_otm_anchored`) match or beat `RoPE + YaRN` and official `fla` Gated DeltaNet (`gdn_fla_hybrid`) at `18M → 130.7M × 2.0B`? | **Published `v1.0.0`:** Reusable A100 Triton kernels (`40.1×` Flash SWA, `16.1×` OTM); **both $O(1)$ hybrids beat `RoPE + YaRN` on FineWeb-Edu PPL (`2K..16K`, `5.0–5.5×` less VRAM)**; **decisive `18M → 130.7M` scale reversal** where closed-loop `gdn_fla_hybrid` crushes open-loop episodic KV on true-AR RULER (`67.2%` vs `9.4%@16K`). |
| **Stage 2 · Phase B / Phase 8** *(Active Research)* | **In Progress on [`feat/phase8-explore`](https://github.com/mudaoYLW/nextgen-arch-lab/tree/feat/phase8-explore)** | Pivoting from Phase A's falsification: **closed-loop surprise/prediction-error fast-slow memory (Track A)** & **contractive test-time reasoning (Track B)** | Active exploration (`src/ruleshift/phase8/`), gated by theory-first falsification before GPU scale-up. |

```mermaid
flowchart LR
    S0["Stage 0 · Phase 1<br/>Early RL & Sandboxes<br/>(Audited & Archived)"]
    S1["Stage 1 · Phase A (v1.0.0 on main)<br/>End-to-End O(T) Episodic KV vs GDN vs RoPE<br/>18M (3-seed) → 130.7M × 2.0B A100<br/>✅ Triton O(T) + FineWeb PPL Win<br/>🔄 18M→130.7M RULER Scale Reversal"]
    S2["Stage 2 · Phase B / Phase 8<br/>(Active: feat/phase8-explore)<br/>Closed-Loop Surprise Fast-Slow Memory<br/>& Test-Time Reasoning Depth"]
    S0 --> S1 --> S2
```

---

## `v1.0.0` Headline Results (Phase A Capstone)

> **100% Raw-JSON Provenance:** Every number and plot below is extracted programmatically from committed raw JSONs in [`results/public_bench/`](results/public_bench/) via [`scripts/plot_v10_figures.py`](scripts/plot_v10_figures.py). Read the full self-contained paper-style writeup in [**`docs/TECHNICAL_REPORT_V1.0.md`**](docs/TECHNICAL_REPORT_V1.0.md).

### 1. Reusable End-to-End $O(T)$ Triton Operators on A100 (`40.14×` SWA · `16.10×` Episodic OTM)

![A100 End-to-End O(T) Triton Kernel Scaling](assets/fig1_v10_a100_scaling.png)

- **[`swa_ops.py`](src/ruleshift/public_bench/swa_ops.py)** — Standalone zero-`[T, T]`, zero-atomic 3-kernel Triton Flash Sliding-Window Attention (`64×64` Ampere tiles): **`40.14×` faster** (`1.47` vs `59.00 ms`) and **`10.73×` less activation VRAM** (flat `264.8 MiB` vs `2,840.9 MiB`) than PyTorch masked SDPA at `T=16384`.
- **[`compact_ops.py`](src/ruleshift/public_bench/compact_ops.py)** — Zero-Python-loop 5-kernel pointer-indirected $O(T \cdot M \cdot D)$ content-overwrite episodic engine (`opt_v3`): **`16.10×` faster** at `T=8192` (`15.23` vs `245.19 ms`), strictly flat **`722.9 MiB`** activation VRAM, 8-gradient IEEE FP32 error `<= 3.24e-5`, and **`1.19e-6`** parallel-vs-$O(1)$-streaming parity under heavy eviction. On full `130.7M` eager training, `dual_memory_otm_anchored` crosses over and beats `transformer_rope` at `T=8192` (`75.0k` vs `74.7k tok/s`, `2K→8K ΔVRAM = +18.3 MiB`).

### 2. Controlled `130.7M × 2.0B` FineWeb-Edu & The `18M → 130.7M` Scale Reversal

![The Decisive 18M to 130.7M Scale Reversal](assets/fig3_v10_scale_reversal_ruler.png)

All three arms are parameter-matched within `0.18%` (`~130.7M` total / `~92.1M` non-embedding, `d_model=768, L=12, H=12, W=128, M=512`), trained on `2.0B` zero-wraparound FineWeb-Edu tokens (`7,630 × 262,144`, `seed=42`, `NVIDIA A100-SXM4-40GB`) with identical `torch.compile` + compiled chunked CE and evaluated with true 2-step autoregressive decoding on unseen RULER entities & templates ([`public_125m_fineweb_ruler.json`](results/public_bench/public_125m_fineweb_ruler.json)):

| Model (`~130.7M`, `seed=42`) | A100 Train Speed | FineWeb Streaming PPL `2K / 4K / 8K / 16K` ↓ | `32K` Delta VRAM (`B=1`) | True 2-Step AR RULER Macro `2K / 4K / 8K / 16K` ↑ | Post-SFT `PPL@2K` ↓ |
|---|---:|---|---:|---|---:|
| **`gdn_fla_hybrid`** *($O(1)$)* | `138.83k tok/s` | **`22.92 / 22.65 / 22.51 / 22.45`** | **`258.2 MiB`** | **`65.6% / 72.7% / 67.2% / 67.2%`** | `25.78` (`+2.87`) |
| `dual_memory_otm_anchored` *($O(1)$)* | `121.85k tok/s` | `23.17 / 22.76 / 22.65 / 22.70` | `282.6 MiB` | `38.3% / 43.8% / 29.7% / 9.4%` | **`24.64`** (`+1.47`) |
| `transformer_rope` *(Native, $O(T)$)* | **`143.98k tok/s`** | `23.30 / 24.17 / 27.70 / 45.44` | `1,412.8 MiB` | `44.5% / 41.4% / 10.2% / 0.0%` | `24.96` (`+1.65`) |
| `transformer_rope` *(+ YaRN, $O(T)$)* | `143.98k tok/s` | `23.30 / 22.91 / 23.36 / 24.38` | `1,412.8 MiB` | `44.5% / 51.6% / 50.8% / 42.2%` | `24.96` |

**Core Scientific Takeaways:**
1. **Language Modeling Win:** Both $O(1)$ hybrids strictly outperform `transformer_rope` **and `transformer_rope + YaRN`** on FineWeb-Edu PPL at every context length (`2K..16K`), while cutting `32K` streaming state VRAM by **`5.0×–5.5×`**.
2. **Scale Reversal Falsifies Open-Loop KV as a Standalone GDN Replacement:** At `18M × 29.5M` WT103 (3 seeds), undertrained `gdn_fla_hybrid` scored `0.0%` while `dual_memory_otm_anchored` hit `95.8%@4K`. At `130.7M × 2.0B`, closed-loop `gdn_fla_hybrid` (`ShortConv1d` + Delta Rule $S_t = g_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)$) completely reverses the ranking (`67.2%@16K`, `mv_niah = 87.5%`, `0.0%` stale error) because `N_facts (1–6) << d_head (64)`, whereas open-loop single-token `write_proj(u)` + hard Top-$M$ eviction saturates `M=512` at `8K–16K`.
3. **Causal Iso-State Utility & Lower Forgetting:** Zero-retrain bank sweeps (`M = 32 → 512`) monotonically lift `dual_memory_otm_anchored` `RULER@4K` (`14.1% → 48.4%`) and lower `PPL@4K` (`25.56 → 23.54`), while episodic storage cuts Post-SFT LM forgetting nearly in half (`+1.47` vs `+2.87` PPL) and streams `+11.8%` faster than GDN (`1,390` vs `1,243 tok/s`). See [`TECHNICAL_REPORT_V1.0.md`](docs/TECHNICAL_REPORT_V1.0.md) for full learning curves (`fig2`), Iso-State & multi-timescale decay diagnostics (`fig4`), and disclosed limitations.

<details>
<summary><strong>Phase 6 Foundation Summary (`18M` 3-Seed WikiText-103 & T4 Scaling — click to expand)</strong></summary>

At `18M` (`~5.15M` non-embedding, `29.5M` WikiText-103 tokens, 3 seeds `42, 123, 777`, strict `streaming=True, M=256`):
- **`dual_memory_otm_anchored`**: `Val PPL@512 = 61.63 ± 0.70`, `Val PPL@1024 = 55.32 ± 0.52`, Passkey Seen `512..4K = 100 / 100 / 100 / 95.8%`, `T=32K` state `38.55 MiB`, T4 whole-model `T=512→8192` peak VRAM delta `+6.0 MiB`.
- **`gdn_fla_hybrid`**: `Val PPL@512 = 65.05 ± 0.42`, `Val PPL@1024 = 59.57 ± 0.71`, Passkey `0.0%`.
- **`transformer_rope`**: `Val PPL@512 = 60.64 ± 1.47`, `Val PPL@1024 = 56.43 ± 1.83`, Passkey `100 / 85.4 / 19.8 / 0.0%`, `T=32K` state `608.9 MiB`.
- Full `18M` tables (`T=512`, native `T=2048`, MQAR/Overwrite, and `weight_decay` causal fix) live in [`docs/TECHNICAL_REPORT_V0.2.md`](docs/TECHNICAL_REPORT_V0.2.md) and [`docs/20_flash_swa_and_anchored_decay.md`](docs/20_flash_swa_and_anchored_decay.md).

</details>

---

## Quickstart & Minimal Usage

### Install & Verify (`70/70` Unit Tests)

```bash
uv sync
uv run pytest -q
# Optional extras for FineWeb-Edu / WikiText-103 benchmarks or figure regeneration:
uv sync --extra bench --extra viz
```

### Use the Standalone $O(T)$ Triton Operators & Hybrid Model

```python
import torch
from ruleshift.public_bench import PublicModelConfig, build_public_model
from ruleshift.public_bench.swa_ops import fused_sliding_window_attn

# 1. Standalone O(T * W * D) Flash Sliding-Window Attention (Triton on CUDA, exact CPU fallback)
q = k = v = torch.randn(1, 4, 1024, 64)
out = fused_sliding_window_attn(q, k, v, window_size=64)

# 2. Full End-to-End O(T) dual_memory_otm_anchored LM with bit-exact O(1) streaming parity
cfg = PublicModelConfig(
    vocab_size=1024, d_model=256, n_layers=4, n_heads=4,
    window_size=64, chunk_size=32, epi_bank_size=64,
)
model = build_public_model("dual_memory_otm_anchored", cfg).eval()
tokens = torch.randint(0, 1024, (1, 128))
with torch.no_grad():
    diff = float((model(tokens) - model.forward_streaming(tokens)).abs().max())
    print("max parallel-vs-streaming diff:", diff)
```

### Reproduce `v1.0.0` Benchmarks & Figures

```bash
# Regenerate all 4 v1.0.0 publication figures directly from committed JSONs
uv run --extra viz python scripts/plot_v10_figures.py

# Run A100 O(T) parity & scaling benchmark (swa_ops + compact_ops opt_v3 + full 130.7M)
uv run python scripts/run_otm_scaling_bench.py --scale 125m \
  --out results/public_bench/public_a100_125m_scaling.json

# Run full 130.7M x 2.0B FineWeb-Edu + True-AR RULER (2K..16K) + Iso-State sweep
uv run --extra bench python scripts/run_125m_fineweb.py \
  --models dual_memory_otm_anchored,gdn_fla_hybrid,transformer_rope \
  --steps 7630 --batch-size 16 --grad-accum 8 --seq-len 2048 \
  --out results/public_bench/public_125m_fineweb_ruler.json
```

---

## Clean Directory Guide (Organized by Lifecycle)

```text
├── docs/TECHNICAL_REPORT_V1.0.md   ★ START HERE: Unified Phase A (v1.0.0) Technical Report
├── docs/README.md                  # Full index (v1.0.0 Capstone -> Phase 2-7 Log -> Phase 1 Archive)
├── LINEAGE.md                      # Chronological architecture & falsification ledger (Gen 0 -> Phase 7)
├── AUDIT_AND_RESET.md              # Forensic audit of Phase 1 & experimental methodology reset
│
├── [Published · Phase A v1.0.0]
│   ├── src/ruleshift/public_bench/ # Core Triton ops (swa_ops.py, compact_ops.py), models, FineWeb, RULER
│   ├── src/ruleshift/stream/       # Pure-token streaming layers, StaticKVCache, repaired baselines
│   ├── scripts/                    # See scripts/README.md (Active v1.0 runners vs Phase 1 archive)
│   ├── tests/                      # 70 unit tests (8-grad FD, causality, streaming parity, AR RULER, WD)
│   ├── results/public_bench/       # Raw committed JSON logs backing every v1.0.0 table & figure
│   └── assets/                     # Publication figures (fig1..4_v10_*.png & v0.2.0 snapshots)
│
├── [Active · Phase B / Phase 8]
│   └── branch: feat/phase8-explore # Closed-loop surprise fast-slow memory & test-time reasoning
│
└── [Archived · Phase 1 Historical Exploration (Audited — Do Not Cite as SOTA)]
    ├── src/ruleshift/{models,domains,baselines,sts2}/
    ├── rust/a10_rs_vec/            # Optional Phase 1 STS2 Rust VecEnv
    └── results/domain6_sts2/       # Single-seed archival STS2 logs
```

<details>
<summary><strong>Phase 1 Historical Archive Notice (Domains 1–6 — click to expand)</strong></summary>

Early exploratory code (`src/ruleshift/{models,domains,baselines,sts2}/`, `rust/a10_rs_vec/`, `docs/01..14`, `results/domain6_sts2/`) is preserved in place so every historical link in [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md) remains verifiable, and **must not** be cited as rigorous evidence of outperforming Transformer/PPO/GDN/Titans. Optional local STS2 integration tests run only when an external `spire-mentor/sts2-pycli` checkout is supplied:
```bash
STS2_GAME_VERSION=v0.111.0 PYTHONPATH=/path/to/spire-mentor/sts2-pycli/python:src \
  uv run --no-sync pytest tests/sts2 -q
```

</details>

---

## License, Notices & Citation

- **License:** Apache License 2.0 ([`LICENSE`](LICENSE)). Third-party attributions, dataset licenses (`FineWeb-Edu ODC-By 1.0`, `WikiText-103 CC BY-SA 3.0`, `Zoology MQAR Apache-2.0`), and game IP non-affiliation disclaimers are documented in [`NOTICE`](NOTICE).
- **Game IP Disclaimer:** Optional Phase 1 archival interfaces under `src/ruleshift/sts2/` interact only with external runtimes. *Slay the Spire* and *Slay the Spire 2* are trademarks of Mega Crit Games, LLC; this independent research repository has no affiliation with Mega Crit Games and contains no game assets, binaries, or decompiled code.
- **AI-Assisted Research Disclosure:** Code implementation, Triton kernel engineering, multi-round code/JSON audits, and experiment orchestration were developed with AI coding agents under author direction and review; every reported figure and metric is extracted programmatically from raw committed JSON logs in [`results/`](results/).
- **Citation:** Configured via GitHub's native [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {When Bounded Episodic KV Reverses Against Delta-Rule Fast Weights: End-to-End O(T) Triton Systems and Scaling Dynamics from 18M to 130.7M},
  author       = {mudaoYLW},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```
