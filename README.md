# nextgen-arch-lab

[![CI](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tech Note](https://img.shields.io/badge/Tech_Note-v0.2.0-10B981.svg)](docs/TECHNICAL_REPORT_V0.2.md)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](pyproject.toml)

**English** | [简体中文](README_zh.md) · [**Phase 7 Capstone (130.7M)**](docs/21_125m_fineweb_and_ruler.md) · [Technical Note v0.2.0](docs/TECHNICAL_REPORT_V0.2.md) · [Docs Index](docs/README.md) · [Audit & Reset Log](AUDIT_AND_RESET.md)

---

**End-to-End $O(T)$ Bounded Content-Overwrite Episodic Memory & Hybrid Sequence Architectures.**  
An open research laboratory investigating whether pairing local sliding-window attention with a **capacity-bounded, content-overwrite episodic KV memory** (`CompactEpisodicV3Layer`) achieves both $O(T)$ training / $O(1)$ streaming state and exact long-horizon retrieval—benchmarked strictly under controlled parameter budgets, raw committed JSON logs, and explicit failure boundaries against full-attention RoPE (+ YaRN) and official `fla` Gated DeltaNet (`gdn_fla_hybrid`).

> **Research Integrity Notice:** Every Phase 2–7 number below is extracted programmatically from committed raw JSONs in [`results/public_bench/`](results/public_bench/) (`streaming=True`; 3 seeds `42, 123, 777` at `18M`, single-seed `seed=42` at `130.7M × 2.0B` A100). Early Phase 1 exploratory experiments (`docs/01..14`) underwent a line-by-line forensic audit documented transparently in [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md) and are archived separately below.

---

## Phase 7 / Phase A Capstone (`v1.0`): `130.7M × 2.0B` FineWeb-Edu & True-AR RULER (`2K..16K`)

Full JSON-verified report: [**`docs/21_125m_fineweb_and_ruler.md`**](docs/21_125m_fineweb_and_ruler.md) · Raw JSONs: [`public_125m_fineweb_ruler.json`](results/public_bench/public_125m_fineweb_ruler.json), [`public_a100_125m_scaling.json`](results/public_bench/public_a100_125m_scaling.json) (`NVIDIA A100-SXM4-40GB`, `d_model=768, L=12, H=12, W=128, M=512`, `7,630` steps = `2.0B` disjoint FineWeb-Edu tokens, `seed=42`).

| Model (`~130.7M` / `~92.1M` non-emb) | A100 Train Speed | Held-Out FineWeb PPL `2K / 4K / 8K / 16K` ↓ | `32K` Delta VRAM (`B=1`) | True 2-Step AR RULER Macro `2K / 4K / 8K / 16K` ↑ | Post-SFT `PPL@2K` ↓ |
|---|---:|---|---:|---|---:|
| **`gdn_fla_hybrid`** *($O(1)$)* | `138.83k tok/s` | **`22.92 / 22.65 / 22.51 / 22.45`** | **`258.2 MiB`** | **`65.6% / 72.7% / 67.2% / 67.2%`** | `25.78` (`+2.87`) |
| `dual_memory_otm_anchored` *($O(1)$)* | `121.85k tok/s` | `23.17 / 22.76 / 22.65 / 22.70` | `282.6 MiB` | `38.3% / 43.8% / 29.7% / 9.4%` | **`24.64`** (`+1.47`) |
| `transformer_rope` *(Native, $O(T)$)* | **`143.98k tok/s`** | `23.30 / 24.17 / 27.70 / 45.44` | `1,412.8 MiB` | `44.5% / 41.4% / 10.2% / 0.0%` | `24.96` (`+1.65`) |
| `transformer_rope` *(+ YaRN, $O(T)$)* | `143.98k tok/s` | `23.30 / 22.91 / 23.36 / 24.38` | `1,412.8 MiB` | `44.5% / 51.6% / 50.8% / 42.2%` | `24.96` |

**Four Decisive Phase A Conclusions (Zero-Hype Verdict):**
1. **A100 Triton Scaling Verified:** Ampere `64×64` Flash SWA (`swa_ops.py`) reaches **`40.14×` speedup** and **`10.73×` lower VRAM** at `T=16384` (`1.47` vs `59.00 ms`), while zero-spill `opt_v3` `compact_ops.py` reaches **`16.10×` speedup** at `T=8192` (`15.23` vs `245.19 ms`) with flat **`722.9 MiB`** activation VRAM and **`1.19e-6`** heavy-eviction streaming parity.
2. **Both $O(1)$ Hybrids Beat Full-Attention `RoPE` & `RoPE + YaRN` on FineWeb-Edu PPL (`2K..16K`):** At `2.0B` tokens, both `gdn_fla_hybrid` (`22.45@16K`) and `dual_memory_otm_anchored` (`22.70@16K`) strictly beat `transformer_rope + YaRN` (`24.38@16K`) at every length while cutting `32K` state VRAM by **`5.0×–5.5×`** (`258–283 MiB` vs `1,413 MiB`).
3. **Decisive `18M → 130.7M` Scale Reversal on True-AR RULER (`2K..16K`):** Unlike undertrained `18M` WT103 (`gdn_fla_hybrid = 0%` Passkey), at `130.7M × 2.0B` **`gdn_fla_hybrid` decisively defeats both `RoPE + YaRN` and `dual_memory_otm_anchored`** (`67.2%` vs `42.2%` vs `9.4%` at `16K`, including `mv_niah@16K = 87.5%` with `0.0%` stale error). Open-loop single-token `write_proj(u)` + hard Top-$M$ eviction saturates `M=512` at `8K–16K` (`3.1%` budget), whereas GDN's 4-tap `ShortConv1d` + closed-loop Delta Rule excels when `N_facts (1–6) << d_head (64)`. Zero-retrain Iso-State (`M=32..512`) monotonically scales `dual_memory_otm_anchored` `RULER@4K` (`14.1% → 48.4%`), confirming causal slot utility, but trails GDN sharply at `1.01×` float parity (`M=32`). `dual_memory_otm_anchored` retains lower Post-SFT LM forgetting (`+1.47` vs `+2.87` PPL) and faster chunked streaming than GDN (`1,390` vs `1,243 tok/s`).
4. **Phase A (`v1.0`) Formally Closed → Phase 8 Pivot:** Open-loop static-write-gate episodic KV should **not** replace closed-loop delta-rule fast weights as the core sequence memory primitive. Phase A stops here; **Phase 8 (Return to North Star)** pivots to **closed-loop surprise/prediction-error fast-slow memory (built atop Delta-Rule/GDN dynamics) + contractive test-time reasoning depth**.

---

## Key Contributions (`v0.2.0` / Phase 6 — `18M` 3-Seed Foundation)

1. **Whole-Model End-to-End $O(T)$ Training ([`swa_ops.py`](src/ruleshift/public_bench/swa_ops.py) + [`compact_ops.py`](src/ruleshift/public_bench/compact_ops.py))**
   - **Zero-`[T, T]` 3-Kernel Triton Flash SWA (`swa_ops.py`)**: Exact causal sliding window ($0 \le i - j < W$), zero atomics, FP16/BF16 Tensor Core autocast alignment (`64×64` tiles on `sm_80+`), delivering **`17.72×` faster** execution and **`31.99×` less activation VRAM** than PyTorch masked SDPA at `T=16384`.
   - **Zero-Python-Loop 5-Kernel $O(T \cdot M \cdot D)$ Episodic Engine (`compact_ops.py`)**: Pointer-indirected Top-$M$ slot maintenance with deterministic `uint64` bit-packed `tl.sort`, exact 8-gradient backward pass (max error `2.57e-5` IEEE FP32; automatic TF32 Tensor Core dispatch on `sm_80+`), and bit-exact $O(1)$ streaming parity even under heavy eviction (`1.91e-6`).
   - Combined, a full 6-layer 18M **`dual_memory_otm_anchored`** model holds peak training VRAM within **`+6.0 MiB`** across a **`16×`** sequence stretch (`T=512 → 8192`, `4954.0 → 4960.0 MiB`).

2. **Anchored Multi-Timescale Chunk Decay (`dual_memory_otm_anchored`)**
   - Fuses learnable per-head chunk decay $\gamma_h \in (0, 1)$ directly into `compact_ops.py` (exact 8th gradient `dGamma`, zero extra matmuls), while **hard-anchoring 25% of heads at $\gamma_h \equiv 1.0$** as infinite-horizon archival channels and allowing 75% of heads to learn cross-document forgetting rates ($\gamma_h \in [0.90, 0.99]$).
   - Paired with [`split_weight_decay_params`](src/ruleshift/public_bench/models.py) (which fixed a subtle `AdamW weight_decay=0.1` bug affecting `(1, H, 1, 1)` reshaped per-head scalars), anchoring boosts `Passkey@4096` (`16× M`) by **`+70.8pp`** total (`25.0% → 60.4% → 95.8 ± 7.2%`) while delivering the best and lowest-variance $O(1)$-state perplexity on converged WikiText-103.

---

## Verified 3-Seed Results (`v0.2.0`)

### 1. Whole-Model End-to-End $O(T)$ Scaling (`T=512..16384`, Tesla T4 FP16)

![Phase 6 End-to-End O(T) Scaling](assets/fig1_v02_e2e_scaling.png)

Source: [`results/public_bench/public_phase6_swa_otm_scaling.json`](results/public_bench/public_phase6_swa_otm_scaling.json) (fixed `B·T = 8,192`, `W=64, C=32, M=256`; `T=16384` at `B=1`).

| `T` (`B`) | Flash SWA vs Old Masked SDPA *(1L, `W=64`)* | Compact OTM vs Old $O(T^2)$ *(1L, `M=256`)* | Full 18M `RoPE` | Full 18M `gdn_fla_hybrid` | Full 18M Old $O(T^2)$ `v2` | **Full 18M `dual_memory_otm_anchored`** |
|---|---:|---:|---:|---:|---:|---:|
| `512` (`16`) | `8.02 vs 4.44 ms` · `44.1 MiB` | `15.00 vs 20.20 ms` · `136.9 MiB` | `55.4k` / `4920.2 MiB` | `44.0k` / `4906.2 MiB` | `40.0k` / `5010.2 MiB` | **`35.0k` / `4954.0 MiB`** |
| `1024` (`8`) | `4.72 vs 5.00 ms` (`1.06×`) | `17.02 vs 34.64 ms` (`2.04×`) | `50.4k` / `4918.3 MiB` | `42.5k` / `4906.4 MiB` | `31.1k` / `5052.0 MiB` | **`32.1k` / `4955.0 MiB`** |
| `2048` (`4`) | `3.98 vs 8.52 ms` (`2.14×`) | `18.21 vs 62.37 ms` (`3.43×`) | `48.9k` / `4919.4 MiB` | `43.2k` / `4906.7 MiB` | `23.8k` / `5137.6 MiB` | **`31.3k` / `4956.5 MiB`** |
| `4096` (`2`) | `4.03 vs 17.76 ms` (`4.41×`) | `20.27 vs 114.90 ms` (`5.67×`) | `44.6k` / `4921.9 MiB` | `42.9k` / `4908.4 MiB` | `16.2k` / `5312.7 MiB` | **`29.9k` / `4957.0 MiB`** |
| **`8192` (`1`)** | **`4.04 vs 38.31 ms` (`9.48×`, `16.1×` mem)** | **`24.99 vs 206.38 ms` (`8.26×`, `137.0 MiB`)** | `36.4k` / `4928.5 MiB` | **`41.0k` / `4911.3 MiB`** | `10.2k` / `5668.8 MiB` | **`28.1k` / `4960.0 MiB`** (`+6.0 MiB`) |
| **`16384` (`1`)** | **`8.52 vs 150.96 ms` (`17.72×`, `32.0×` mem)** | — | — | — | — | — |

### 2. Converged WikiText-103 (`T=512`, `29.5M` tok) & Zero-Shot Passkey Extrapolation (`16× M`)

![Converged WikiText-103 and Passkey Extrapolation](assets/fig2_v02_wt103_passkey.png)

All models are parameter-matched (`~18M` total, `~5.15M` non-embedding), trained for `2400` steps (`29.5M` GPT-2 BPE tokens) with identical AdamW + cosine schedule, evaluated strictly with `streaming=True, M=256` across 3 seeds (`42, 123, 777`).

| Architecture | Pretrain tok/s | `Val PPL@512` ↓ | `Val PPL@1024` ↓ | Passkey Seen `512 / 1K / 2K / 4K` | Passkey Unseen `512 / 1K / 2K / 4K` | `T=32K` State VRAM |
|---|---:|---:|---:|---|---|---:|
| `transformer_rope` *($O(T)$ KV)* | `57.0k/s` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` |
| `gdn_fla_hybrid` *($O(1)$)* | `46.6k/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` |
| `dual_memory_otm` *($O(T)$, all $\gamma=1$)* | `36.7k/s` | `61.86 ± 1.04` | `55.69 ± 1.44` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | `38.55 MiB` |
| `dual_memory_otm_decay` *(pre-WD fix)* | `35.8k/s` | `61.35 ± 0.81` | `55.02 ± 1.33` | `100.0 / 99.0 / 68.8 / 25.0%` | `78.1 / 69.3 / 41.7 / 15.6%` | `38.55 MiB` |
| `dual_memory_otm_decay` *(WD fixed)* | `35.6k/s` | `61.86 ± 0.91` | `55.55 ± 1.33` | `100.0 / 100.0 / 84.4 / 60.4%` | `87.5 / 81.2 / 62.5 / 37.5%` | `38.55 MiB` |
| **`dual_memory_otm_anchored`** *(25% $\gamma=1$)* | `35.7k/s` | **`61.63 ± 0.70`** | **`55.32 ± 0.52`** | **`100.0 / 100.0 / 100.0 / 95.8%`** | `82.3 / 83.9 / 70.8 / 50.0%` | **`38.55 MiB`** |

*\*`gdn_fla_hybrid` steady-state throughput on `s=123, 777` (3-seed mean including initial `fla` autotune is `41.1k/s`). Sources: [`public_wikitext103_v2_converged_3seed.json`](results/public_bench/public_wikitext103_v2_converged_3seed.json), [`public_wikitext103_otm_t512_3seed.json`](results/public_bench/public_wikitext103_otm_t512_3seed.json), [`public_wikitext103_p6_decay_t512_3seed.json`](results/public_bench/public_wikitext103_p6_decay_t512_3seed.json), [`public_wikitext103_p6_fixed_t512_3seed.json`](results/public_bench/public_wikitext103_p6_fixed_t512_3seed.json).*

### 3. Native `T=2048` (`8×` Compression) 5-Arm Showdown & Explicit Failure Boundaries

Source: [`public_wikitext103_p6_t2048_5arm_3seed.json`](results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json) (`B=6×2=12`, `1200` steps = `29.5M` tok, `M=256`, 3 seeds).

| Architecture | Pretrain tok/s | `Val PPL@2048` ↓ | `Val PPL@4096` ↓ | Passkey Seen `2K / 4K / 8K (32×M)` | Passkey Unseen `2K / 4K / 8K` |
|---|---:|---:|---:|---|---|
| `transformer_rope` *($O(T^2)$)* | `50.5k/s` | **`71.57 ± 0.97`** | `68.52 ± 1.10` | `33.3 / 20.8 / 0.0%` | `22.2 / 5.6 / 0.0%` |
| `transformer_swa` *($O(T)$)* | `50.3k/s` | `73.51 ± 0.21` | `68.31 ± 0.46` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `gdn_fla_hybrid` *($O(T)$)* | `44.5k/s` | `72.45 ± 0.77` | **`67.39 ± 0.97`** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `dual_memory_otm_decay` *($O(T)$)* | `32.0k/s` | `74.46 ± 0.56` | `69.47 ± 0.54` | `66.7 / 63.9 / 51.4%` | `16.7 / 16.7 / 2.8%` |
| **`dual_memory_otm_anchored`** *($O(T)$)* | `32.0k/s` | `73.29 ± 1.75` | `68.25 ± 1.54` | **`69.4 / 44.4 / 31.9%`** | **`41.7 / 26.4 / 19.4%`** |

**Phase 6 Limitations (Followed Up in Phase 7 Above):**
1. **Diffuse Background PPL at `8×` Compression (`T=2048, 1200` steps):** `dual_memory_otm_anchored` beats unanchored `decay` on 3/3 seeds and is one of only two models achieving non-zero `8K (32×M)` Passkey recall, **but `gdn_fla_hybrid` still wins background PPL by `~0.85 PPL` (`72.45 / 67.39`) at `1.39×` higher throughput** in this under-stepped regime.
2. **Ultra-Sparse Synthetic Cold Start:** On `<4%`-supervised hard `random_filler=True` Overwrite ([`public_overwrite_randfiller_otm_3seed.json`](results/public_bench/public_overwrite_randfiller_otm_3seed.json)), hard pointer Top-$M$ without STE stalls at chance (`0.12–0.15%`).
3. **130.7M × 2.0B Scale-Up Completed:** The `130.7M × 2.0B` FineWeb-Edu + true 2-step autoregressive RULER (`2K..16K`) + Iso-State (`M=32..512`) A100 showdown is now complete and reported above and in [**`docs/21_125m_fineweb_and_ruler.md`**](docs/21_125m_fineweb_and_ruler.md).

---

## Quickstart & Minimal Usage

### Installation & Tests

```bash
uv sync
uv run pytest -q
```

To run WikiText-103 / FineWeb-Edu benchmarks or regenerate plots, install optional extras:

```bash
uv sync --extra bench --extra viz
# Optional on CUDA Linux for the official Gated DeltaNet baseline:
# uv pip install flash-linear-attention
```

### Minimal Python Usage (Standalone Triton Ops & Model)

```python
import torch
from ruleshift.public_bench import PublicModelConfig, build_public_model
from ruleshift.public_bench.swa_ops import fused_sliding_window_attn

# 1. Standalone O(T * W * D) Flash Sliding-Window Attention (Triton on CUDA, exact fallback on CPU)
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
    y_parallel = model(tokens)
    y_stream = model.forward_streaming(tokens)
    print("max parallel-vs-streaming diff:", float((y_parallel - y_stream).abs().max()))
```

### Reproducing Phase 6 & Phase 7 Benchmarks

```bash
# 1. CUDA 8-grad / SWA numerical parity + T=512..16384 O(T) scaling benchmark
uv run python scripts/run_otm_scaling_bench.py \
  --out results/public_bench/public_phase6_swa_otm_scaling.json

# 2. Converged WikiText-103 T=512 (3 seeds, 2400 steps, multi-template Passkey 512..4096)
uv run --extra bench python scripts/run_public_text_lm.py \
  --models dual_memory_otm_decay,dual_memory_otm_anchored \
  --d-model 256 --n-layers 6 --n-heads 4 --seq-len 512 --batch-size 24 \
  --steps 2400 --lr 1.2e-3 --passkey-sft-steps 600 --multi-template-passkey \
  --seeds 42,123,777 --out results/public_bench/public_wikitext103_p6_fixed_t512_3seed.json

# 3. Native T=2048 (8x compression) 5-arm showdown (3 seeds)
uv run --extra bench python scripts/run_public_text_lm.py \
  --models transformer_rope,transformer_swa,gdn_fla_hybrid,dual_memory_otm_decay,dual_memory_otm_anchored \
  --d-model 256 --n-layers 6 --n-heads 4 --seq-len 2048 --batch-size 6 --grad-accum 2 \
  --steps 1200 --lr 1.5e-3 --passkey-sft-steps 600 --multi-template-passkey \
  --passkey-lengths 2048,4096,8192 --seeds 42,123,777 \
  --out results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json

# 4. Phase 7 A100 130.7M x 2.0B FineWeb-Edu + True-AR RULER (2K..16K) + Iso-State sweep
uv run --extra bench python scripts/run_125m_fineweb.py \
  --models dual_memory_otm_anchored,gdn_fla_hybrid,transformer_rope \
  --steps 7630 --batch-size 16 --grad-accum 8 --seq-len 2048 \
  --out results/public_bench/public_125m_fineweb_ruler.json

# 5. Regenerate v0.2.0 README / Tech Note figures directly from committed JSONs
uv run --extra viz python scripts/plot_v02_figures.py
```

---

## Repository Structure

```text
├── src/ruleshift/public_bench/   # Core Phase 2-7 operators, models & benchmarks
│   ├── compact_ops.py            # 5-kernel O(T*M*D) pointer-indirected Triton episodic memory (opt_v3)
│   ├── swa_ops.py                # 3-kernel O(T*W*D) zero-[T,T] Triton Flash SWA (Ampere 64x64)
│   ├── triton_ops.py             # Zero-[B,H,T,T] Triton ops for TriMemory V2 / WY
│   ├── models.py                 # CompactEpisodicV3Layer, PublicSequenceLM, YaRN, split_weight_decay_params
│   ├── fineweb.py                # FineWeb-Edu GPT-2 BPE shard cache & zero-wraparound loader
│   ├── ruler.py                  # True 2-step AR 4-task natural-English RULER suite (2K..16K)
│   ├── mqar.py                   # Fair MQAR & Stateful Overwrite benchmarks
│   └── text_lm.py                # WikiText-103 GPT-2 BPE & multi-template Passkey
├── src/ruleshift/stream/         # Pure-token streaming TriMemory, StaticKVCache & repaired baselines
├── scripts/                      # Benchmark runners (18M T4 & 130.7M A100) & plotting scripts
├── tests/                        # 70 unit tests (FD gradients, causality, streaming parity, true-AR RULER, WD audit)
├── results/public_bench/         # Raw committed JSON logs backing every Phase 2-7 table & plot
├── assets/                       # Generated v0.2.0 figures
├── docs/                         # Phase 7 v1.0 Capstone, Tech Notes (v0.2.0, v0.1.0) & full log (docs/README.md)
├── AUDIT_AND_RESET.md            # Line-by-line forensic audit of Phase 1 & methodology reset
└── LINEAGE.md                    # Architecture lineage & falsification log (Gen 0 -> Phase 7)
```

---

<details>
<summary><strong>Phase 1 Historical Archive (Domains 1–6, Audited — click to expand)</strong></summary>

> **Audit Warning:** The Phase 1 exploration records (`docs/01..14`, `src/ruleshift/models/`, `domains/`, `baselines/`, `sts2/`, `rust/a10_rs_vec/`) are preserved for full research traceability and **must not** be cited as rigorous evidence of outperforming Transformer/PPO/GDN/Titans. Every baseline handicap, confound, and single-seed variance issue is catalogued in [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md).

- **Domains 1–4 (`RuleShift-Card / Grid / Seq / Scale`, `docs/01..10`)**: Synthetic sandboxes with documented PPO buffer truncation, Domain 1 procedural-world leakage, Exam 2 tautological `reset_fast_state()`, and Exam 4 effective `12.5%` noise rate.
- **Domain 5 (`RuleShift-Stream`, `docs/11`)**: Pure-token benchmark with disjoint token-ID bands and originally handicapped baselines (subsequently repaired in `src/ruleshift/stream/` and replaced by public benchmarks in Phase 2).
- **Domain 6 (`STS2 sts2_rs v0.111.0`, `docs/12..14`, `results/domain6_sts2/`)**: Single-seed (`seed=42`) 20M runs (`0.0%–1.0%` win rate; `A12-LWM/TCR` paused). Optional local integration tests run only when an external `spire-mentor/sts2-pycli` checkout is provided:
  ```bash
  STS2_GAME_VERSION=v0.111.0 PYTHONPATH=/path/to/spire-mentor/sts2-pycli/python:src \
    uv run --no-sync pytest tests/sts2 -q
  ```

</details>

---

## License, Notices & Citation

- **License:** Apache License 2.0 ([`LICENSE`](LICENSE)). Third-party dependency attributions, optional external `spire-mentor` MIT attribution, dataset licenses (`WikiText-103 CC BY-SA 3.0`, `FineWeb-Edu ODC-By 1.0`, `Zoology MQAR Apache-2.0`), and game IP non-affiliation disclaimers are documented in [`NOTICE`](NOTICE).
- **Game IP Disclaimer:** Optional Phase 1 archival interfaces under `src/ruleshift/sts2/` interact only with external runtimes. *Slay the Spire* and *Slay the Spire 2* are trademarks of Mega Crit Games, LLC; this independent research repository has no affiliation with Mega Crit Games and contains no game assets, binaries, or decompiled code.
- **AI-Assisted Research Disclosure:** Code implementation, Triton kernel engineering, automated multi-round code/JSON audits, and experiment orchestration were developed with AI coding agents under author direction and review; every reported figure and metric is extracted programmatically from raw committed JSON logs in [`results/`](results/).
- **Citation:** GitHub's native *Cite this repository* button is configured via [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {nextgen-arch-lab: End-to-End O(T) Bounded Content-Overwrite Episodic Memory with Anchored Multi-Timescale Decay},
  author       = {mudaoYLW},
  year         = {2026},
  version      = {0.2.0},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```
