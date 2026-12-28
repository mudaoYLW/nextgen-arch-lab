# End-to-End $O(T)$ Bounded Content-Overwrite Episodic Memory with Anchored Multi-Timescale Decay

**Technical Note v0.2.0 — Open Research Log (`nextgen-arch-lab`)**  
**Date:** 2026-12-27 | **Codebase Commit:** `main` (Phase 6 complete; 64/64 local unit tests passing)  
**Supersedes:** [`TECHNICAL_REPORT_V0.1.md`](TECHNICAL_REPORT_V0.1.md) (preserved unchanged as immutable Phase 5 snapshot)

---

## Abstract

In v0.1.0, we introduced a 5-kernel pointer-indirected Triton engine (`compact_ops.py`) bringing bounded content-overwrite episodic memory to strict $O(T \cdot M \cdot D)$ training complexity and bit-exact $O(1)$ streaming parity (`1.67e-6`), but external code auditing exposed two critical blockers: (i) even-layer sliding-window attention (SWA) still materialized a quadratic `bool[T, T]` mask during training, preventing true whole-model $O(T)$ scaling; and (ii) omitting chunk-level time decay caused cross-document slot clutter at native `T=2048` (`8×` compression), whereas naive all-head decay degraded `4K` Passkey extrapolation.

In **v0.2.0 (Phase 6)**, we resolve both blockers and document a subtle optimizer bug caught during review:

1. **True Whole-Model End-to-End $O(T)$ Training (`swa_ops.py` + `compact_ops.py`)**: We implement a zero-`[T, T]`, zero-atomic 3-kernel Triton Flash Sliding-Window Attention operator (`17.72×` faster and `31.99×` less activation VRAM at `T=16384`, `44.1 MiB` flat across `T=512..8192`). Combined with `compact_ops.py`, a full 6-layer 18M **`dual_memory_otm_anchored`** model holds peak training VRAM within **`+6.0 MiB`** across a **`16×`** sequence stretch (`4954.0 → 4960.0 MiB` from `T=512` to `T=8192`, `2.75×` faster and `708.8 MiB` leaner than the prior $O(T^2)$ implementation).
2. **Anchored Multi-Timescale Decay (`dual_memory_otm_anchored`)**: We fuse learnable per-head chunk decay $\gamma_h$ (exact 8th gradient `dGamma`, zero extra matmuls) into `compact_ops.py`, while **hard-anchoring 25% of heads at $\gamma_h \equiv 1.0$** (infinite-horizon archival channels) and letting 75% of heads learn multi-timescale forgetting ($\gamma_h \in [0.90, 0.99]$).
3. **Optimizer Weight-Decay Audit Fix**: External review caught that reshaped `(1, H, 1, 1)` episodic scalar parameters (`epi_decay_logit`, `epi_beta_raw`, etc.) satisfied `p.ndim >= 2` and silently received `AdamW weight_decay=0.1` (while `RoPE / SWA / gdn_fla_hybrid` had 0 affected scalars), artificially shrinking $\gamma_3$ from `0.9975 → 0.9934` and collapsing `Passkey@4096` from `60.4% → 25.0%`. Excluding single-axis tensors via `sum(s > 1 for s in p.shape) >= 2` (`split_weight_decay_params`) immediately restored `+35.4pp` on `dual_memory_otm_decay`, and hard-anchoring 1 archival head added another `+35.4pp`.
4. **3-Seed Real-Language & Long-Context Evidence (strict `streaming=True, M=256`, Tesla T4)**:
   - **Converged WikiText-103 `T=512` (`29.5M` tok, 2400 steps)**: `dual_memory_otm_anchored` reaches **`Val PPL@512 = 61.63 ± 0.70`** and **`Val PPL@1024 = 55.32 ± 0.52`** — beating parameter-matched official `gdn_fla_hybrid` (`65.05 / 59.57`, **`-3.42 / -4.25 PPL`**), `transformer_swa` (`65.69 / 60.36`, **`-4.06 / -5.04 PPL`**), and $O(T)$-KV full-attention `transformer_rope` at `1024` (`56.43`, **`-1.11 PPL`**) across 3/3 seeds with `2.6–2.8×` lower seed variance than unanchored OTM variants, while sustaining **`100.0 / 100.0 / 100.0 / 95.8 ± 7.2%`** Passkey accuracy across `512..4096` (`16× M`; unseen templates `@4096 = 50.0 ± 25.6%`, vs `0.0%` for `RoPE` and `gdn_fla_hybrid`) at constant **`38.55 MiB`** `T=32K` streaming state.
   - **Honest Failure Boundaries**: (a) On native `T=2048` (`1200` optimizer steps, `8×` compression), `dual_memory_otm_anchored` beats unanchored `decay` on 3/3 seeds (`73.29 / 68.25` vs `74.46 / 69.47`), beats `transformer_swa`, beats `RoPE` at `4096`, and achieves **`69.4 / 44.4 / 31.9%`** Passkey across `2K / 4K / 8K (32×M)` (unseen `41.7 / 26.4 / 19.4%`) where `gdn_fla_hybrid` scores `0.0%` — **but `gdn_fla_hybrid` still wins background PPL (`72.45 / 67.39`, `-0.84 / -0.86 PPL`, `1.39×` faster)** in this under-stepped `8×`-compression regime; (b) on ultra-sparse (`<4%` target) hard `random_filler=True` synthetic Overwrite, hard pointer Top-$M$ without STE remains stuck at chance (`0.12–0.15%`).

---

## 1. Architecture & Operator Upgrades (v0.1 → v0.2)

### 1.1 Zero-`[T, T]` Flash Sliding-Window Attention (`swa_ops.py`)
Even layers alternate 1:1 with `CompactEpisodicV3Layer`. Replacing PyTorch masked SDPA with our 3-kernel Triton Flash SWA (`_swa_fwd_kernel`, `_swa_bwd_dq_kernel`, `_swa_bwd_dkv_kernel`; exact causal band $0 \le i - j < W$, FP16/BF16 Tensor Core autocast alignment, `64×64` tiles on `sm_80+`, zero atomics) removes the last quadratic tensor from the entire model. All SWA-bearing baselines (`transformer_swa`, `gdn_fla_hybrid`, `tri_memory*`, `dual_memory_otm*`) share this exact kernel.

### 1.2 Anchored Multi-Timescale Chunk Decay (`dual_memory_otm_anchored`)
Between consecutive chunks of size $C=32$, active episodic slot weights evolve via:
$$w_s^{(c+1)} = \gamma_h \cdot w_s^{(c)} \cdot \exp\!\left(-\eta_h \sum_{t \in \text{chunk } c} w_t \, \mathrm{ReLU}\!\left(\frac{3(k_t^\top k_s - \tau_h)}{1 - \tau_h}\right)\right)$$
where $\gamma_h \equiv 1.0$ is **hard-anchored** on the final $\max(1, H // 4)$ heads (25% archival channels with pure content-overwrite & importance eviction over infinite horizons), while the remaining 75% heads learn unconstrained multi-timescale decay $\gamma_h = \sigma(\text{logit}_h) \in (0, 1)$. Backward propagation fuses `dGamma` directly into `_compact_wscan_bwd_kernel` with zero extra matmuls or kernel launches (automatically following `torch.backends.cuda.matmul.allow_tf32` on `sm_80+`); heavy-eviction CUDA parallel-vs-$O(1)$-streaming error is **`1.91e-6`** across all three OTM variants.

---

## 2. Verified 3-Seed Results (100% Extracted from Committed JSONs)

*All figures below are generated programmatically from committed raw JSONs via [`scripts/plot_v02_figures.py`](../scripts/plot_v02_figures.py).*

### 2.1 Whole-Model 18M End-to-End $O(T)$ Scaling (`B·T = 8,192`, `M=256`, Tesla T4 FP16)
Source: [`results/public_bench/public_phase6_swa_otm_scaling.json`](../results/public_bench/public_phase6_swa_otm_scaling.json).

![Phase 6 End-to-End O(T) Scaling](../assets/fig1_v02_e2e_scaling.png)

| `T` (`B`) | SWA Flash vs Old Masked SDPA *(single layer, `W=64`)* | `transformer_rope` *(18M)* | `gdn_fla_hybrid` *(18M)* | Old $O(T^2)$ `tri_v2_no_scratch` *(18M)* | **`dual_memory_otm_anchored`** *(18M)* |
|---|---:|---:|---:|---:|---:|
| `512` (`16`) | `8.02 vs 4.44 ms` · `44.1 vs 44.6 MiB` | `55.4k` / `4920.2 MiB` | `44.0k` / `4906.2 MiB` | `40.0k` / `5010.2 MiB` | `35.0k` / `4954.0 MiB` |
| `1024` (`8`) | `4.72 vs 5.00 ms` (`1.06×`) · `44.1 MiB` | `50.4k` / `4918.3 MiB` | `42.5k` / `4906.4 MiB` | `31.1k` / `5052.0 MiB` | `32.1k` / `4955.0 MiB` |
| `2048` (`4`) | `3.98 vs 8.52 ms` (`2.14×`) · `44.1 MiB` | `48.9k` / `4919.4 MiB` | `43.2k` / `4906.7 MiB` | `23.8k` / `5137.6 MiB` | `31.3k` / `4956.5 MiB` |
| `4096` (`2`) | `4.03 vs 17.76 ms` (`4.41×`) · `44.1 MiB` | `44.6k` / `4921.9 MiB` | `42.9k` / `4908.4 MiB` | `16.2k` / `5312.7 MiB` | `29.9k` / `4957.0 MiB` |
| `8192` (`1`) | **`4.04 vs 38.31 ms` (`9.48×`) · `44.1 vs 708.2 MiB`** | `36.4k` / `4928.5 MiB` | `41.0k` / `4911.3 MiB` | `10.2k` / `5668.8 MiB` | **`28.1k` / `4960.0 MiB`** |
| `16384` (`1`) | **`8.52 vs 150.96 ms` (`17.72×`) · `88.3 vs 2824.4 MiB`** | — | — | — | — |

### 2.2 Converged WikiText-103 `T=512` (`29.5M` tok, 2400 steps, strict `streaming=True, M=256`, 3 seeds)
Sources: [`public_wikitext103_v2_converged_3seed.json`](../results/public_bench/public_wikitext103_v2_converged_3seed.json), [`public_wikitext103_otm_t512_3seed.json`](../results/public_bench/public_wikitext103_otm_t512_3seed.json), [`public_wikitext103_p6_decay_t512_3seed.json`](../results/public_bench/public_wikitext103_p6_decay_t512_3seed.json), [`public_wikitext103_p6_fixed_t512_3seed.json`](../results/public_bench/public_wikitext103_p6_fixed_t512_3seed.json).

![Converged WikiText-103 and Passkey Extrapolation](../assets/fig2_v02_wt103_passkey.png)

| Architecture | `Val PPL@512` ↓ | `Val PPL@1024` ↓ | Passkey Seen `512 / 1K / 2K / 4K` | Passkey Unseen `512 / 1K / 2K / 4K` | `T=32K` State VRAM |
|---|---:|---:|---|---|---:|
| `transformer_rope` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` |
| `transformer_swa` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` |
| `gdn_fla_hybrid` | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` |
| `dual_memory_otm` *(all $\gamma=1$)* | `61.86 ± 1.04` | `55.69 ± 1.44` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | `38.55 MiB` |
| `dual_memory_otm_decay` *(pre-WD fix)* | `61.35 ± 0.81` | `55.02 ± 1.33` | `100.0 / 99.0 / 68.8 / 25.0%` | `78.1 / 69.3 / 41.7 / 15.6%` | `38.55 MiB` |
| `dual_memory_otm_decay` *(fixed WD)* | `61.86 ± 0.91` | `55.55 ± 1.33` | `100.0 / 100.0 / 84.4 / 60.4%` | `87.5 / 81.2 / 62.5 / 37.5%` | `38.55 MiB` |
| **`dual_memory_otm_anchored`** *(fixed WD)* | **`61.63 ± 0.70`** | **`55.32 ± 0.52`** | **`100.0 / 100.0 / 100.0 / 95.8%`** | `82.3 / 83.9 / 70.8 / 50.0%` | **`38.55 MiB`** |

### 2.3 Native `T=2048` 5-Arm Showdown (`29.5M` tok, 1200 steps, `B=6×2`, `M=256 = 8×` compression, 3 seeds)
Source: [`results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json`](../results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json).

| Architecture | Pretrain tok/s | `Val PPL@2048` ↓ | `Val PPL@4096` ↓ | Passkey Seen `2K / 4K / 8K (32×M)` | Passkey Unseen `2K / 4K / 8K` |
|---|---:|---:|---:|---|---|
| `transformer_rope` | `50.5k` | **`71.57 ± 0.97`** | `68.52 ± 1.10` | `33.3 / 20.8 / 0.0%` | `22.2 / 5.6 / 0.0%` |
| `transformer_swa` | `50.3k` | `73.51 ± 0.21` | `68.31 ± 0.46` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `gdn_fla_hybrid` | `44.5k` | `72.45 ± 0.77` | **`67.39 ± 0.97`** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `dual_memory_otm_decay` | `32.0k` | `74.46 ± 0.56` | `69.47 ± 0.54` | `66.7 / 63.9 / 51.4%` | `16.7 / 16.7 / 2.8%` |
| **`dual_memory_otm_anchored`** | `32.0k` | `73.29 ± 1.75` | `68.25 ± 1.54` | **`69.4 / 44.4 / 31.9%`** | **`41.7 / 26.4 / 19.4%`** |

---

## 3. Explicit Limitations & Roadmap to Formal Preprint

1. **Scale**: All real-text benchmarks remain at 18M parameters (`~5.15M` non-embedding) / `29.5M` WikiText-103 tokens. Scaling to **`125M` parameters × `2.0B–2.5B` FineWeb-Edu tokens** on A100 with both **equal-token** and **equal-wall-clock** curves against `FlashAttention (YaRN-RoPE)` and `GDN-H2` is the decisive next step.
2. **Extreme Compression vs Dense State (`T=2048, M=256`)**: Under `8×` hard eviction at `1200` optimizer steps, `gdn_fla_hybrid` still leads `dual_memory_otm_anchored` by `~0.85 PPL` on diffuse background LM while failing exact retrieval (`0.0%`). Testing `2400+` steps and larger `M` / `125M` capacity will separate under-stepping effects from intrinsic compression trade-offs.
3. **Sparse-Reward Synthetic Cold Start**: On hard `random_filler=True` Overwrite (`<4%` supervised tokens, [`public_overwrite_randfiller_otm_3seed.json`](../results/public_bench/public_overwrite_randfiller_otm_3seed.json)), hard pointer Top-$M$ without STE stalls at uniform chance (`0.12–0.15%`).
4. **Short-Sequence Kernel Constant & Evaluation Breadth**: Autotuning `swa_ops.py` (`64×64` tiles or dispatching masked SDPA for `T ≤ 512`) and integrating **RULER / BABILong** are planned for the `125M` study.
