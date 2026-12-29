# When Bounded Episodic KV Reverses Against Delta-Rule Fast Weights: End-to-End $O(T)$ Triton Systems and Scaling Dynamics from 18M to 130.7M

**Technical Report `v1.0.0` (Phase A Capstone) — Open Research Log (`nextgen-arch-lab`)**  
**Author:** `mudaoYLW` | **Date:** 2026-12-28 | **License:** Apache-2.0  
**Supersedes:** [`TECHNICAL_REPORT_V0.2.md`](TECHNICAL_REPORT_V0.2.md) (preserved unchanged as immutable Phase 6 snapshot)  
**Reproducibility:** Every figure is generated directly from committed raw JSON logs in [`results/public_bench/`](../results/public_bench/) via [`scripts/plot_v10_figures.py`](../scripts/plot_v10_figures.py).

---

## Abstract

Hybrid sequence models seek to combine the $O(T)$ training and $O(1)$ inference memory of linear recurrent state-space models with the exact long-horizon retrieval of attention. Across Phases 2–7 of `nextgen-arch-lab`, we designed, audited, and scaled an end-to-end $O(T)$ hybrid architecture—**`dual_memory_otm_anchored`**—that interleaves local sliding-window attention (SWA) with a capacity-bounded, content-overwrite episodic KV bank (`CompactEpisodicV3Layer`) featuring anchored multi-timescale chunk decay.

This report consolidates **Phase A (`v1.0.0`)**, uniting our reusable Triton operator stack with controlled comparisons from `18M × 29.5M` WikiText-103 (3 seeds) up to **`130.7M × 2.0B` FineWeb-Edu + true 2-step autoregressive RULER (`2K..16K`) + zero-retrain Iso-State sweeps (`M=32..512`)** on an `NVIDIA A100-SXM4-40GB` against parameter-matched full-attention `transformer_rope` (Native & `+ YaRN`) and official `fla` Gated DeltaNet (`gdn_fla_hybrid`). We report four main findings:

1. **End-to-End $O(T)$ Triton Systems Verified at 130.7M Scale:** Our zero-`[T, T]`, zero-atomic 3-kernel Flash SWA ([`swa_ops.py`](../src/ruleshift/public_bench/swa_ops.py)) achieves **`40.14×` speedup** and **`10.73×` lower activation VRAM** at `T=16384` (`1.47` vs `59.00 ms`, flat `264.8 MiB`). Our zero-Python-loop 5-kernel pointer-indirected episodic engine ([`compact_ops.py`](../src/ruleshift/public_bench/compact_ops.py), `opt_v3`) achieves **`16.10×` speedup** at `T=8192` (`15.23` vs `245.19 ms`, flat `722.9 MiB`), 8-gradient IEEE FP32 parity `<= 3.24e-5`, and heavy-eviction CUDA parallel-vs-$O(1)$-streaming parity of **`1.19e-6`**. On full `130.7M` eager training, `dual_memory_otm_anchored` overtakes `transformer_rope` at `T=8192` (`75.0k` vs `74.7k tok/s`, `2K→8K ΔVRAM = +18.3 MiB`).
2. **Both $O(1)$-State Hybrids Outperform Full-Attention `RoPE` and `RoPE + YaRN` on FineWeb-Edu Perplexity (`2K..16K`):** At `2.0B` disjoint FineWeb-Edu tokens, **`gdn_fla_hybrid`** (`22.92 / 22.65 / 22.51 / 22.45`) and **`dual_memory_otm_anchored`** (`23.17 / 22.76 / 22.65 / 22.70`) both strictly outperform **`transformer_rope` Native** (`23.30 / 24.17 / 27.70 / 45.44`) **and `transformer_rope + YaRN`** (`23.30 / 22.91 / 23.36 / 24.38`) at every context length while cutting `32K` (`B=1`) streaming delta VRAM by **`5.0×–5.5×`** (`258.2 / 282.6 MiB` vs `1,412.8 MiB`).
3. **A Decisive `18M → 130.7M` Scale Reversal on Exact Long-Context Retrieval:** At `18M × 29.5M` WikiText-103 (3 seeds), undertrained `gdn_fla_hybrid` scored `0.0%` on Passkey (`512..4K`) while `dual_memory_otm_anchored` reached `95.8 ± 7.2%` at `4K` (`16× M`). Upon scaling to `130.7M × 2.0B` FineWeb-Edu + true 2-step autoregressive RULER (`2K..16K`, unseen entities & templates), **the ranking inverted completely**: **`gdn_fla_hybrid` reached `65.6% / 72.7% / 67.2% / 67.2%`** (`16K mv_niah = 87.5%`, `0.0%` stale error), decisively defeating both **`transformer_rope + YaRN`** (`44.5% / 51.6% / 50.8% / 42.2%`) and **`dual_memory_otm_anchored`** (`38.3% / 43.8% / 29.7% / 9.4%`). Zero-retrain Iso-State sweeps (`M=32..512`) confirm causal slot utility (`RULER@4K: 14.1% → 48.4%`, `PPL@4K: 25.56 → 23.54`), yet open-loop episodic slots trail GDN sharply at `1.01×` state-float parity (`M=32`).
4. **Mechanistic Lesson & Phase A Closure:** Scaling reveals a clean mechanistic divide: in the regime where active facts stay below head rank (`N_facts = 1–6 << d_head = 64`), GDN's 4-tap `ShortConv1d` + closed-loop Delta Rule $S_t = g_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)$ writes selectively with zero slot-eviction cliff, whereas an open-loop single-token write gate `write_proj(u)` with hard Top-$M$ eviction saturates `M=512` at `8K–16K` (`3.1%` retention budget). Meanwhile, nonparametric episodic slots retain lower Post-SFT LM forgetting (`+1.47` vs `+2.87` PPL) and `+11.8%` faster chunked streaming (`1,390` vs `1,243 tok/s`). We formally conclude **Phase A (`v1.0.0`)** here—rejecting open-loop static-write-gate KV as a standalone replacement for delta-rule fast weights—and pivot **Phase B / Phase 8** toward closed-loop surprise/prediction-error fast-slow memory and contractive test-time reasoning depth.

---

## 1. Introduction, Research Integrity & Related Work

Standard Transformers store an unbounded KV cache that scales as $O(T^2)$ in training compute and $O(T)$ in inference memory, and native Rotary Position Embeddings (RoPE) degrade sharply beyond their training horizon unless patched with frequency-scaling schemes such as YaRN. Conversely, modern linear-time recurrent architectures—including Mamba-2, Gated DeltaNet (`fla`), Samba, and Titans—maintain fixed $O(1)$ matrix states with $O(T)$ training, but theoretically face a fixed rank ceiling ($d_{\text{head}}$) per head when storing many orthogonal key-value associations.

A natural architectural hypothesis (**Phase A**) is to replace or augment the recurrent state with a **differentiable, capacity-bounded ($M$-slot) content-overwrite episodic KV bank** interleaved 1:1 with local sliding-window attention (SWA). Unlike post-hoc inference-time KV eviction heuristics (StreamingLLM, H2O, SnapKV) that suffer train-inference mismatch, or external non-differentiable kNN indices (Memorizing Transformers), our formulation trains the write gate, sharp key geometry, overwrite hazard rate, and multi-timescale decay end-to-end under the exact $M$-slot eviction rule used during $O(1)$ streaming inference.

**Methodological Discipline:** Early exploratory prototypes in this repository (`Phase 1`, Domains 1–6) underwent a line-by-line forensic audit documented transparently in [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md). All results in this report come exclusively from the audited Phase 2–7 public-benchmark codebase (`70/70` unit tests passing), with parameter-matched architectures, official `fla` Gated DeltaNet baselines, raw committed JSON logs, and explicit disclosure of every negative result and methodological limitation.

---

## 2. Architecture & End-to-End $O(T)$ Operator Stack

### 2.1 1:1 Interleaved Hybrid Topology

All hybrid models (`dual_memory_otm_anchored` and `gdn_fla_hybrid`) share an identical 1:1 interleaved layer schedule inside [`PublicSequenceLM`](../src/ruleshift/public_bench/models.py) (`RMSNorm`, SwiGLU FFN, tied token embeddings):
- **Even layers (`0, 2, 4, ...`):** Causal Sliding-Window Attention (`GatedCausalAttention`, RoPE, window $W=64$ at 18M or $W=128$ at 130.7M) executed via our zero-`[T, T]` Triton Flash SWA kernel (`swa_ops.py`).
- **Odd layers (`1, 3, 5, ...`):** Global memory mixer—either `CompactEpisodicV3Layer` (NoPE bounded content-overwrite episodic KV with $M$ slots) or official `fla.layers.GatedDeltaNet`. Full-attention `transformer_rope` uses standard Flash SDPA with RoPE across all layers (and YaRN evaluation scaling for length extrapolation).

### 2.2 Zero-`[T, T]` Flash Sliding-Window Attention (`swa_ops.py`)

Standard PyTorch `scaled_dot_product_attention` requires materializing a `bool[T, T]` mask for exact sliding windows, forcing quadratic memory and disabling FlashAttention. [`swa_ops.py`](../src/ruleshift/public_bench/swa_ops.py) implements a 3-kernel Triton Flash SWA (`_swa_fwd_kernel`, `_swa_bwd_dq_kernel`, `_swa_bwd_dkv_kernel`) enforcing exact causal band $0 \le i - j < W$ with online softmax, zero atomics, automatic `autocast` FP16/BF16 Tensor Core alignment, and `64×64` tiles on `sm_80+`. On non-power-of-two lengths (`T=197, W=64`), A100 FP32 parity against exact masked reference is `out = 1.91e-6`, `dQ = 2.74e-6`, `dK = 3.58e-6`, `dV = 2.86e-6`. All SWA-bearing architectures share this exact kernel.

### 2.3 Pointer-Indirected $O(T \cdot M \cdot D)$ Episodic Engine (`compact_ops.py`)

[`CompactEpisodicV3Layer`](../src/ruleshift/public_bench/models.py) processes sequences in chunks of size $C=32$. Between chunk $c$ and chunk $c+1$, each active episodic slot $s \in \{1, \dots, M\}$ updates its survival weight under **anchored multi-timescale chunk decay** and **content-similarity overwrite hazard**:

$$w_s^{(c+1)} = \gamma_h \cdot w_s^{(c)} \cdot \exp\!\left(-\eta_h \sum_{t \in \text{chunk } c} w_t \, \mathrm{ReLU}\!\left(\frac{3(k_t^\top k_s - \tau_h)}{1 - \tau_h}\right)\right)$$

where:
- $k_t, q_t$ are unit-normalized sharp keys/queries (no `ShortConv1d`, avoiding key smearing across adjacent tokens), $w_t = \sigma(\text{write\_proj}(u_t))$ is the open-loop single-token write gate, $\eta_h > 0$ is the learnable overwrite strength, and $\tau_h \in (0, 1)$ is the learnable cosine similarity threshold;
- $\gamma_h \equiv 1.0$ is **hard-anchored on the top 25% of heads** ($\max(1, H // 4)$ archival channels) while the remaining 75% of heads learn unconstrained decay rates $\gamma_h = \sigma(\text{logit}_h) \in (0, 1)$;
- After merging the $C$ newly written tokens (thresholded by `epi_write_thresh=0.05`) with the $M$ surviving slots, deterministic Top-$M$ compaction keeps the $M$ highest-weight pointers.

[`compact_ops.py`](../src/ruleshift/public_bench/compact_ops.py) (`opt_v3`) eliminates all `[B, H, T, T]` and `[B, H, N_c, T]` tensors via 5 zero-Python-loop Triton kernels:
1. `_compact_bank_build_fwd_kernel`: `uint64` bit-packed `tl.sort` matching `torch.topk` tie-breaking deterministically across chunks;
2. `_compact_read_fwd_kernel`: indirect-indexed Flash RBF retrieval over the $M$ active bank pointers + intra-chunk causal band;
3. `_compact_read_bwd_dq_kernel` / `_compact_read_bwd_dkvw_kernel`: zero-spill backward pass for queries, keys, values, and weights;
4. `_compact_wscan_bwd_kernel`: single reverse-time scan computing exact gradients through multi-chunk overwrite chains and `dGamma`;
5. `_compact_ow_bwd_kernel`: parallel backward pass for key similarity overwrite gradients (`dK`, `dEta`, `dTau`).

**Verified A100 Numerical & Streaming Parity (`public_a100_125m_scaling.json`):**
- **8-gradient IEEE FP32 max error** (`B=4, H=4, T=128, D=64, C=32, M=48`): `y = 9.54e-7`, `w_sum = 5.59e-9`, `dQ = 3.24e-5`, `dK = 2.86e-5`, `dV = 9.54e-7`, `dW = 9.54e-6`, `dBeta = 7.15e-6`, `dEta = 9.54e-7`, `dTau = 3.39e-7`, `dGamma = 1.62e-5`.
- **Heavy-eviction CUDA parallel-vs-$O(1)$-streaming parity** (`M=48 < T=128`, `epi_write_thresh=0.05`): **`1.19e-6`** (`dual_memory_otm_anchored`).
- **Optimizer Weight-Decay Audit Fix (`split_weight_decay_params`):** During Phase 6 external auditing, we discovered that `(1, H, 1, 1)` per-head scalar hyperparameters satisfied `p.ndim >= 2` and mistakenly received `AdamW weight_decay=0.1`, pulling `epi_decay_logit` toward `0` ($\gamma_h \to 0.5$) and collapsing `18M` `Passkey@4096` by `-35.4pp`. Filtering true matrix/conv weights via `sum(s > 1 for s in p.shape) >= 2` permanently closed this bug across all benchmarks.

---

## 3. A100 Systems & End-to-End $O(T)$ Scaling Verification

Source: [`results/public_bench/public_a100_125m_scaling.json`](../results/public_bench/public_a100_125m_scaling.json) (`NVIDIA A100-SXM4-40GB`, `130.7M` config: `d_model=768, L=12, H=12, d_head=64, W=128, C=32, M=512`, BF16, fixed `B·T = 16,384`).

![A100 End-to-End O(T) Triton Kernel Scaling](../assets/fig1_v10_a100_scaling.png)

| `T` (`B`) | Flash SWA (`W=128`) vs Masked SDPA | SWA Speedup / VRAM | Compact OTM (`M=512`) vs $O(T^2)$ `v2` | OTM Speedup / VRAM | Full `130.7M` Eager (`OTM` vs `GDN` vs `RoPE`) |
|---|---:|---:|---:|---:|---|
| `512` (`32`) | `1.59` vs `3.09 ms` (`264.8` vs `265.3 MiB`) | `1.94×` / `1.00×` | `10.56` vs `22.97 ms` (`720.7` vs `817.8 MiB`) | `2.18×` / `1.13×` | — |
| `1024` (`16`) | `1.62` vs `5.02 ms` (`264.8` vs `266.8 MiB`) | `3.10×` / `1.01×` | `11.64` vs `38.82 ms` (`721.8` vs `925.9 MiB`) | `3.34×` / `1.28×` | — |
| `2048` (`8`) | `1.44` vs `8.93 ms` (`264.8` vs `272.8 MiB`) | `6.20×` / `1.03×` | `12.50` vs `70.01 ms` (`722.6` vs `1142.2 MiB`) | `5.60×` / `1.58×` | `82.2k` vs `97.5k` vs `91.2k tok/s` (`18.3 GiB`) |
| `4096` (`4`) | `1.45` vs `13.78 ms` (`264.8` vs `296.8 MiB`) | `9.50×` / `1.12×` | `13.98` vs `131.25 ms` (`722.8` vs `1575.7 MiB`) | `9.39×` / `2.18×` | `79.3k` vs `97.2k` vs `85.0k tok/s` |
| **`8192` (`2`)** | `1.47` vs `27.91 ms` (`264.8` vs `728.8 MiB`) | `18.99×` / `2.75×` | **`15.23` vs `245.19 ms` (`722.9` vs `2445.8 MiB`)** | **`16.10×` / `3.38×`** | **`75.0k` > `RoPE 74.7k`** (`GDN 95.9k`; `OTM ΔVRAM +18.3 MiB`) |
| **`16384` (`1`)** | **`1.47` vs `59.00 ms` (`264.8` vs `2840.9 MiB`)** | **`40.14×` / `10.73×`** | — | — | — |

With `torch.compile(blocks + final_norm)` + zero-recompute compiled chunked cross-entropy (`ct=8192`), full `130.7M` pretraining (`T=2048, B=16, ga=8`) reaches **`121.85k tok/s`** (`dual_memory_otm_anchored`), **`138.83k tok/s`** (`gdn_fla_hybrid`), and **`143.98k tok/s`** (`transformer_rope`), all fitting inside `15.7–17.5 GiB` VRAM on a single 40GB A100.

---

## 4. Controlled `130.7M × 2.0B` FineWeb-Edu & True-AR RULER Study

Source: [`results/public_bench/public_125m_fineweb_ruler.json`](../results/public_bench/public_125m_fineweb_ruler.json) ([`scripts/run_125m_fineweb.py`](../scripts/run_125m_fineweb.py), commit [`ae4f601`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/ae4f601)).

### 4.1 Experimental Protocol
- **Dataset:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`), GPT-2 BPE (`V_padded = 50,304`), strictly disjoint `val = 4.00M` and `train = 2,050.0M` tokens (`0` wraparound, `0` token repetition over `7,630 × 262,144 = 2,000,158,720` training tokens).
- **Parameter Alignment (`<= 0.18%` non-embedding spread):**
  - `transformer_rope`: `130,666,752` total (`92,033,280` non-emb)
  - `dual_memory_otm_anchored`: `130,721,712` total (`92,088,240` non-emb, `+0.06%`)
  - `gdn_fla_hybrid`: `130,832,400` total (`92,198,928` non-emb, `+0.18%`)
- **Identical Optimization & Audit Controls:** Fused AdamW (`lr = 6e-4 → 6e-5`, 5% warmup, `betas=(0.9, 0.95)`, `weight_decay=0.1` via `split_weight_decay_params`, `clip=1.0`), `torch._dynamo.reset()` between arms/phases, compile warmup excluded from `train_wall_clock_s`. Before Arm 1 SFT/RULER and before Arms 2–3 launched, a 5-subagent live audit (`ae4f601`) fixed 4 real evaluation/systems bugs—Dynamo cross-arm cache exhaustion, `StaticKVCache` BF16→FP32 full-cache copy, BF16 truncation inside `forward_streaming_chunk`, and teacher-forced masking of `mv_niah` `stale_err` (upgraded to true 2-step autoregressive `generate_streaming_greedy` across all 3 arms)—without altering pretraining math or Iso-Wall-Clock fairness.

### 4.2 FineWeb-Edu Language Modeling: Iso-Token, Iso-Wall-Clock & `2K..16K` Extrapolation

![130.7M FineWeb-Edu Pretraining & 2K..16K Extrapolation](../assets/fig2_v10_fineweb_curves.png)

| Model (`~130.7M`, `seed=42`) | A100 Train Speed | `230m` Iso-Clock `PPL@2K / 4K` ↓ | Iso-Token `PPL@2K` ↓ | `PPL@4K` ↓ | `PPL@8K` ↓ | `PPL@16K` (`2nd`) ↓ | `32K` Delta VRAM (`B=1`) | `32K` Stream Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gdn_fla_hybrid`** *($O(1)$)* | `138.83k tok/s` | **`23.00 / 22.74`** | **`22.92`** | **`22.65`** | **`22.51`** | **`22.45`** (`22.41`) | **`258.2 MiB`** *(flat)* | `1,243 tok/s` |
| `dual_memory_otm_anchored` *($O(1)$)* | `121.85k tok/s` | `23.70 / 23.29` | `23.17` | `22.76` | `22.65` | `22.70` (`22.78`) | `282.6 MiB` *(flat)* | `1,390 tok/s` |
| `transformer_rope` *(Native, $O(T)$)* | **`143.98k tok/s`** | `23.32 / 24.19` | `23.30` | `24.17` | `27.70` | `45.44` (`74.46`) | `1,412.8 MiB` *(linear)* | **`1,521 tok/s`** |
| `transformer_rope` *(+ YaRN, $O(T)$)* | `143.98k tok/s` | — | `23.30` | `22.91` | `23.36` | `24.38` (`23.94`) | `1,412.8 MiB` *(linear)* | `1,521 tok/s` |

**Key Observation:** On natural-English FineWeb-Edu language modeling, **both $O(1)$-state hybrid architectures strictly outperform full-attention `transformer_rope` and `transformer_rope + YaRN` at every length (`2K..16K`)**, while shrinking `32K` streaming delta VRAM by **`5.0×–5.5×`**. At equal `230 min` A100 wall-clock time, `gdn_fla_hybrid` still beats `transformer_rope` at both `2K` and `4K`; `dual_memory_otm_anchored` beats Native `RoPE` at `4K` (`23.29` vs `24.19`) and streams **`+11.8%` faster** than `gdn_fla_hybrid` (`1,390` vs `1,243 tok/s`), though it trails `gdn_fla_hybrid` by `0.11–0.25 PPL` on Iso-Token LM.

### 4.3 The Decisive `18M → 130.7M` Scale Reversal on True-AR RULER (`2K..16K`)

Following identical 400-step RULER format SFT (`seq_len=2048`, `26.2M` tokens, strictly disjoint train/eval entity sets and phrasing templates, `lm_mix_weight=0.25`), we evaluated all three models using **true 2-step greedy autoregressive decoding** (`generate_streaming_greedy`) across four natural-English retrieval tasks: single-needle (`s_niah`), multi-key (`mk_niah`), multi-value state overwrite (`mv_niah`, reporting true-AR stale-value error), and 2-hop variable tracking (`vt`).

![The Decisive 18M to 130.7M Scale Reversal](../assets/fig3_v10_scale_reversal_ruler.png)

| Length | Model | `s_niah` | `mk_niah` | `mv_niah` *(true-AR `stale`)* | `vt` *(2-hop)* | **Macro Avg** | Post-SFT `PPL@2K` |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`2048`** | **`gdn_fla_hybrid`** | **`90.6%`** | **`65.6%`** | **`87.5%`** (`3.1%`) | `18.8%` | **`65.6%`** | `25.78` (`+2.87`) |
| **`2048`** | `transformer_rope` *(Native = YaRN)* | `37.5%` | `34.4%` | `78.1%` (`0.0%`) | `28.1%` | `44.5%` | `24.96` (`+1.65`) |
| **`2048`** | `dual_memory_otm_anchored` | `34.4%` | `37.5%` | `50.0%` (`3.1%`) | **`31.2%`** | `38.3%` | **`24.64`** (`+1.47`) |
| **`4096`** | **`gdn_fla_hybrid`** | **`100.0%`** | **`71.9%`** | **`93.8%`** (`6.2%`) | `25.0%` | **`72.7%`** | — |
| **`4096`** | `transformer_rope` *(+ YaRN)* | `50.0%` | `53.1%` | `75.0%` (`0.0%`) | `28.1%` | `51.6%` | — |
| **`4096`** | `dual_memory_otm_anchored` | `50.0%` | `50.0%` | `43.8%` (`6.2%`) | **`31.2%`** | `43.8%` | — |
| **`4096`** | `transformer_rope` *(Native)* | `37.5%` | `31.2%` | `68.8%` (`0.0%`) | `28.1%` | `41.4%` | — |
| **`8192`** | **`gdn_fla_hybrid`** | **`100.0%`** | **`62.5%`** | **`75.0%`** (`15.6%`) | **`31.2%`** | **`67.2%`** | — |
| **`8192`** | `transformer_rope` *(+ YaRN)* | `68.8%` | `43.8%` | `68.8%` (`3.1%`) | `21.9%` | `50.8%` | — |
| **`8192`** | `dual_memory_otm_anchored` | `46.9%` | `25.0%` | `37.5%` (`9.4%`) | `9.4%` | `29.7%` | — |
| **`8192`** | `transformer_rope` *(Native)* | `12.5%` | `6.2%` | `21.9%` (`0.0%`) | `0.0%` | `10.2%` | — |
| **`16384`** | **`gdn_fla_hybrid`** | **`93.8%`** | **`68.8%`** | **`87.5%`** (`0.0%`) | **`18.8%`** | **`67.2%`** | — |
| **`16384`** | `transformer_rope` *(+ YaRN)* | `50.0%` | `50.0%` | `50.0%` (`0.0%`) | `18.8%` | `42.2%` | — |
| **`16384`** | `dual_memory_otm_anchored` | `12.5%` | `18.8%` | `6.2%` (`6.2%`) | `0.0%` | `9.4%` | — |
| **`16384`** | `transformer_rope` *(Native)* | `0.0%` | `0.0%` | `0.0%` (`0.0%`) | `0.0%` | `0.0%` | — |

### 4.4 Mechanistic Diagnostics: Zero-Retrain Iso-State Sweep & Multi-Timescale Decay

To test whether `dual_memory_otm_anchored`'s episodic bank is causally utilized and to establish an exact state-float comparison against GDN (`64×64 = 4,096` floats/head), we swept inference bank size `M ∈ {32, 64, 128, 256, 512}` on the Post-SFT `dual_memory_otm_anchored` checkpoint without retraining.

![Mechanistic Diagnostics: Iso-State Pareto & Multi-Timescale Decay](../assets/fig4_v10_isostate_and_decay.png)

| Bank Size `M` | State Floats / Head | Ratio vs GDN (`4,096`) | Post-SFT `PPL@2K` | Post-SFT `PPL@4K` | `RULER@4K` Macro (`s / mk / mv [stale] / vt`) |
|---:|---:|---:|---:|---:|---|
| **`32`** | `4,128` | **`1.008×`** | `25.73` | `25.56` | `14.1%` (`12.5 / 6.2 / 31.2 [0.0%] / 6.2%`) |
| `64` | `8,256` | `2.016×` | `24.97` | `24.81` | `17.2%` (`12.5 / 6.2 / 37.5 [0.0%] / 12.5%`) |
| `128` | `16,512` | `4.031×` | `24.35` | `24.17` | `20.3%` (`18.8 / 12.5 / 37.5 [0.0%] / 12.5%`) |
| `256` | `33,024` | `8.062×` | `23.92` | `23.72` | `32.8%` (`37.5 / 31.2 / 43.8 [6.2%] / 18.8%`) |
| **`512`** | `66,048` | `16.125×` | **`23.77`** | **`23.54`** | **`48.4%`** (`50.0 / 56.2 / 56.2 [6.2%] / 31.2%`) |

Both perplexity and retrieval scale monotonically with $M$ at zero retraining cost—proving causal slot reliance—while the learned decay spectrum (`Figure 4B`) self-organizes cleanly across `0.884–0.994` on the 9 free heads alongside `1.0000` on the 3 anchored heads (Pretrain→Post-SFT `max |Δγ| = 0.0005`). Yet at exact **`1.01×` GDN state-float parity (`M=32`)**, open-loop episodic slots (`14.1%`) fall far behind `gdn_fla_hybrid` (`72.7%`).

---

## 5. Mechanistic Diagnosis: Why `18M` Reversed at `130.7M × 2.0B`

This `18M → 130.7M` scale reversal is the central scientific takeaway of Phase A, and a cautionary result for small-scale hybrid-memory benchmarks:

1. **Closed-Loop Delta Rule + 4-Tap `ShortConv1d` vs Open-Loop Single-Token Write Gate:**
   - At `18M × 29.5M` WikiText-103, `gdn_fla_hybrid` lacked capacity and tokens to learn selective associative routing (`0.0%` Passkey). Once scaled to `130.8M × 2.0B` FineWeb-Edu, GDN's **4-tap `ShortConv1d`** cleanly identifies multi-token entity assignment phrases (`"Record cobalt = silver falcon"`), and its **closed-loop Delta Rule** ($S_t = g_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)$) suppresses writes on irrelevant haystack prose ($\beta_t \to 0$) while subtractively erasing stale bindings (`16K mv_niah = 87.5%, stale = 0.0%`) without discrete slot eviction.
   - By contrast, `dual_memory_otm_anchored` omits `ShortConv1d` and gates writes using an **open-loop single-token projection `write_proj(u_t)`** with no prediction-error feedback (`v_t - y_read`). Trained at `T=2048` where `M=512` covers `25%` of context, the write gate admits too many ordinary prose tokens; stretched to `16K` (`M=512` = `3.1%` retention budget), ordinary tokens evict needles under non-differentiable hard Top-$M$, driving macro accuracy down from `43.8% → 29.7% → 9.4%`.
2. **Active Fact Count vs Head Rank (`N_facts << d_head`):**
   - Each RULER sequence stores only `1–6` active facts, far below the rank-`64` storage ceiling of a `64×64` GDN head matrix. Nonparametric KV's unbounded-rank advantage never engages in this regime, while hard eviction noise dominates.
3. **Genuine Residual Advantages of Nonparametric Episodic Memory:**
   - Outperforms `transformer_rope + YaRN` on `2K..16K` FineWeb-Edu PPL (`22.70` vs `24.38` at `16K`) at `5.0×` lower `32K` state VRAM;
   - Outperforms Native `transformer_rope` on `4K / 8K / 16K` RULER (`43.8% / 29.7% / 9.4%` vs `41.4% / 10.2% / 0.0%`);
   - Suffers **`~2×` less Post-SFT LM forgetting** (`+1.47` vs `+2.87` PPL for GDN), slightly leads GDN on `2K / 4K` 2-hop `vt` (`31.2%` vs `18.8% / 25.0%`), and streams `+11.8%` faster (`1,390` vs `1,243 tok/s`).

---

## 6. Explicit Failure Boundaries & Disclosed Limitations

1. **Single Seed at `130.7M`:** While Phases 2–6 (`18M`) ran across 3 seeds (`42, 123, 777`), the `130.7M × 2.0B` A100 capstone (~`14h` total GPU time across 3 arms) ran `seed=42` only.
2. **Small `16K` Validation Slice & RULER Sample Size:** Held-out streaming PPL used `32,768` tokens (`n_seqs=16/8/4/2` for `2K..16K`), making `16K` second-half PPL sensitive to document variance; RULER evaluated `n=32` samples/task at `2K..8K` and `n=16` at `16K`, with disjoint entity/template pools but shared adjective/noun value vocabularies (identical across all 3 arms).
3. **Ultra-Sparse Synthetic Cold Start:** On `<4%`-supervised hard `random_filler=True` synthetic Overwrite (`public_overwrite_randfiller_otm_3seed.json`), hard pointer Top-$M$ without STE stalls at chance (`0.12–0.15%`).
4. **Unapplied Kernel Micro-Optimizations (Frozen for Iso-Wall-Clock Fairness):** Our 5-subagent audit noted K5 sparse-skip degradation (`tl.min(w_c) > 1e-4`, `~4–7%`) and redundant `_project` FP32↔BF16 copies (`~1.5–2%`); both were intentionally frozen mid-run to preserve exact Iso-Wall-Clock fairness across arms.
5. **Unmeasured Super-Rank Crossover (`N_facts >> d_head`):** Evaluating whether nonparametric episodic slots overtake GDN when `N_facts` exceeds `d_head=64` (e.g., `128–256` simultaneous key-value facts per sequence) remains an explicit open test for follow-up work.

---

## 7. Phase A Closure & Phase B (Phase 8) Direction

Phase A (`v1.0.0`) cleanly answers its core question: **open-loop static-write-gate episodic KV should not replace closed-loop delta-rule fast weights (`GDN`) as the primary sequence memory backbone.** Its reusable deliverables—end-to-end $O(T)$ Triton kernels (`swa_ops.py` & `compact_ops.py`), controlled public-benchmark tooling, and the `18M → 130.7M` scale-reversal empirical record—are now finalized on `main`.

Active research in **Phase B / Phase 8** (`feat/phase8-explore` branch) pivots directly from these findings toward:
- **Track A — Closed-Loop Surprise / Prediction-Error Fast-Slow Memory:** Building adaptive memory writes *on top of* closed-loop delta-rule / surprise dynamics (rather than open-loop token projections), evaluated on continual rule-induction and 1D-ARC few-shot adaptation;
- **Track B — Contractive Test-Time Reasoning Depth:** Exploring mathematically grounded latent refinement loops with explicit falsification gates.

---

## References & Citation

- **Related Architectures & Benchmarks:** Dao & Gu (2024) *Mamba-2*; Yang et al. (2024) *Gated Delta Networks (`flash-linear-attention`)*; Behrouz et al. (2024) *Titans*; Ren et al. (2024) *Samba*; Peng et al. (2023) *YaRN*; Arora et al. (2023) *Zoology MQAR*; Hsieh et al. (2024) *RULER*; Lozhkov et al. (2024) *FineWeb-Edu*.
- **Full Chronological Research Log:** [`docs/README.md`](README.md) · [`LINEAGE.md`](../LINEAGE.md) · [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md).

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {When Bounded Episodic KV Reverses Against Delta-Rule Fast Weights: End-to-End O(T) Triton Systems and Scaling Dynamics from 18M to 130.7M},
  author       = {mudaoYLW},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```
