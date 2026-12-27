# Technical Note v0.1: Pointer-Indirected $O(T \cdot M \cdot D)$ Content-Overwrite Episodic Memory for Hybrid Sequence Models

**Author:** mudaoYLW  
**Version:** v0.1.0 *(Open Research Log & Preliminary Technical Report — 18M Proof-of-Concept)*  
**Date:** December 27, 2026  
**Repository:** [github.com/mudaoYLW/nextgen-arch-lab](https://github.com/mudaoYLW/nextgen-arch-lab)  
**License:** Apache-2.0 (see [`LICENSE`](../LICENSE), [`NOTICE`](../NOTICE), [`CITATION.cff`](../CITATION.cff))

> **Scope & Reproducibility Statement.** This is a **v0.1 preliminary technical note**, not a final scale-up paper. Every number reported below is programmatically verified from raw multi-seed JSON logs committed under [`results/public_bench/`](../results/public_bench/), and the standalone test suite passes cleanly (`uv run pytest -q`: 61 passed). We report both verified gains and explicit negative findings—including an audit-discovered whole-model SWA mask bottleneck, mixed results at native $T=2048$ ($8\times$ compression), and a gradient-truncation regression on sparse-reward synthetic retrieval—before scaling to 125M parameters on FineWeb-Edu + RULER/BABILong.

---

## Abstract

Hybrid sequence architectures typically pair sliding-window attention (SWA) with a fixed-size linear recurrent state such as Gated DeltaNet (GDN). While linear recurrences achieve $O(T)$ training and $O(1)$ inference memory, their fixed-rank matrix state struggles with exact long-range key–value recall and zero-shot length extrapolation. Conversely, adding a bounded non-parametric episodic KV bank usually introduces either an $O(T^2)$ training bottleneck or a train–inference mismatch when hard eviction is applied only at inference time.

In this technical note, we report two concrete findings from controlled 3-seed experiments at the 18M-parameter scale (`non_emb ≈ 5.15M`, Tesla T4):

1. **Occam's-Razor Phase Diagram for Hybrid Memory.** On converged WikiText-103 (`29.5M` tokens, strict $O(1)$ streaming evaluation at $M=256$), removing the linear GDN scratchpad entirely—leaving a pure 2-system hybrid of **1:1 SWA + Bounded Content-Overwrite Episodic KV**—outperforms both the 3-system variant and official `fla` GDN-Hybrid by **$-3.19$ to $-3.88$ PPL** (`Val PPL@512 = 61.86 ± 1.04`, `Val PPL@1024 = 55.69 ± 1.44` vs. `gdn_fla_hybrid` `65.05 / 59.57`), while achieving **100.0%** exact passkey recall up to `4096` ($16\times M$) on seen phrasings and **77.1 ± 17.2%** on unseen English phrasings (`transformer_rope` and `gdn_fla_hybrid`: `0.0%`). The linear GDN branch earns its keep specifically in the hard overflow regime ($N_{\text{active}} > M$) on sparse synthetic recall.
2. **Exact-Backward $O(T \cdot M \cdot D)$ Pointer-Indirected Triton Engine (`compact_ops.py`).** We eliminate the $O(T^2)$ training FLOPs and $O(T^2/C)$ metadata memory of earlier episodic layers via a zero-Python-loop 5-kernel Triton engine (`dual_memory_otm`) using bit-packed `uint64` `tl.sort` Top-$M$ merging and a single-launch reverse bank-weight scan. On Tesla T4, all 7 backward gradients match the PyTorch autograd oracle to `5.77e-7 – 2.81e-5` (IEEE FP32), heavy-eviction parallel training matches $O(1)$ streaming inference to **`1.67e-6`**, and single-layer training at $T=8192$ ($M=256$) achieves an **`8.17×` speedup** (`25.49 ms` vs. `208.16 ms`) with flat **`137.0 MiB`** activation memory across $T \in [512, 8192]$.

We also document three open gaps that must be closed before a formal 125M+ arXiv preprint: (i) replacing the `bool[T, T]` SWA training mask with a true $O(T \cdot W)$ sliding-window kernel, (ii) adding per-head chunk time-decay $\gamma_h$ to cure cross-document slot retention observed at native $T=2048$ (`73.31` vs. `gdn_fla_hybrid` `72.85`), and (iii) closing the wall-clock gap and testing scaling slopes on `125M × 2.5B` FineWeb-Edu + RULER/BABILong.

---

## 1. Architecture: From 3-System `TriMemory` to 2-System `dual_memory_otm`

In earlier phases of this repository ([`docs/15`](15_fair_audit_and_public_benchmarks.md)–[`docs/18`](18_triton_zero_quad_vram_synergy_and_curriculum.md)), we studied a 3-system cycle-free layer (`TriMemoryV2Layer`) combining:
- **System 1 (even layers):** RoPE Sliding-Window Attention (`W = 64`),
- **System 2 (odd layers):** Write-gated per-token WY Gated DeltaNet (`fla` `chunk_gated_delta_rule`),
- **System 3 (odd layers):** Bounded hypersphere RBF episodic KV memory with content-similarity overwrite decay (`tau_ow`, `eta_ow`).

Controlled ablation on converged WikiText-103 (`docs/18`) revealed a sharp **phase diagram**:
- **Natural Language (`N_active` sparse/semantic, dense LM supervision):** Removing System 2 (`tri_memory_v2_no_scratch`) improved both perplexity (`61.73 ± 0.06 / 55.74 ± 0.29` vs. 3-system `62.89 / 57.53`) and throughput (`43.1k` vs. `28.5k tok/s`).
- **Hard Capacity Overflow (`M < kv`, sparse retrieval):** Keeping System 2 + STE capacity pressure provided a `+50.0pp` floor on standard MQAR `@M=32` (`81.1%` vs. V1 `31.1%`).

Based on this Occam's-razor finding, **`dual_memory_otm`** adopts the clean 2-system alternating schedule (`SWA` on even blocks, `CompactEpisodicV3Layer` on odd blocks) and solves the remaining $O(T^2)$ training bottleneck inside System 3.

### Mathematical Formulation of `CompactEpisodicV3Layer`

Given chunk size $C$, bounded bank capacity $M$, unit-normalized queries/keys $q_t, k_t \in \mathbb{S}^{d-1}$, values $v_t \in \mathbb{R}^d$, output gate $g_t \in (0, 1)^d$, and thresholded write gate $w_t = \sigma(W_w u_t)\,\mathbb{I}[\sigma(W_w u_t) > \theta_w]$ ($\theta_w = 0.05$), the layer maintains a compact per-head bank of $M$ token pointers $\mathcal{I}_c \in \mathbb{Z}^M$ and effective weights $\omega_c \in \mathbb{R}_{\ge 0}^M$ entering chunk $c \in \{0, \dots, N_c - 1\}$:

1. **Causal Hypersphere RBF Read ($O(C \cdot M \cdot d)$ per chunk):**
   $$
   a_{t, m} = \omega_{c, m}\,\exp\!\big(\beta_h (\langle q_t, k_{\mathcal{I}_{c, m}}\rangle - 1)\big), \qquad
   y_t^{\text{epi}} = \frac{\sum_{m=1}^M a_{t, m}\, v_{\mathcal{I}_{c, m}}}{\sum_{m=1}^M a_{t, m} + \varepsilon}, \qquad
   \alpha_t = \frac{\sum_m a_{t, m}}{\lambda_h + \sum_m a_{t, m}}
   $$
   with output $y_t = W_o\big(g_t \odot (\alpha_t\, y_t^{\text{epi}})\big)$.
2. **Content-Similarity Overwrite Hazard ($O(C \cdot M \cdot d)$ per chunk):**
   Existing slots whose keys closely match incoming writes are smoothly suppressed via a learnable per-head cosine threshold $\tau_h \in (0.35, 0.90)$ and hazard strength $\eta_h \in (0, 1)$:
   $$
   h_{c, m} = \sum_{t \in \text{chunk } c} \eta_h\, w_t\, \text{ReLU}\!\left(\frac{3(\langle k_t, k_{\mathcal{I}_{c, m}}\rangle - \tau_h)}{\max(1 - \tau_h, 0.05)}\right), \qquad
   \tilde{\omega}_{c, m} = \omega_{c, m}\,\exp\!\big(-\min(h_{c, m}, 20)\big).
   $$
3. **Irreversible Compact Top-$M$ Merge ($O((M+C)\log(M+C))$):**
   Candidates $\tilde{\omega}_c \mathbin{\|} w_{\text{chunk } c}$ (length $M + C$) are ranked (with optional non-negative uniform exploration jitter `noise_std = 0.05` and tight-capacity regularization `p_tight = 0.35` during training) and pruned to the top $M$ entries to form $(\mathcal{I}_{c+1}, \omega_{c+1})$.

Because parallel training runs the exact same irreversible compact recurrence as streaming inference, **train–inference eviction discrepancy is strictly zero** (`eval` mode max diff `1.67e-6` on CUDA under heavy eviction $M=48 < T=256$).

---

## 2. Zero-Python-Loop 5-Kernel Triton Engine (`compact_ops.py`)

```mermaid
flowchart LR
    IN["q, k, v, w (B,H,T,D)<br/>beta, eta, tau (H)"] --> K1["Kernel 1: Bank Build Fwd<br/>grid=(BH,) · uint64 tl.sort<br/>O(T·M·D) · 1 launch"]
    K1 -->|"bank_idx, bank_w (N_c, M)"| K2["Kernel 2: Indirect RBF Read<br/>grid=(BH, N_c)<br/>O(T·M·D) parallel"]
    K2 --> OUT["y, w_sum"]
    OUT -->|"dY, dWsum"| K3["Kernel 3: RBF Read Bwd<br/>grid=(BH, N_c)<br/>dQ, dK_read, dV, dBankW, dBeta"]
    K3 -->|"dBankW + 1 inv scatter"| K4["Kernel 4: Reverse Weight Scan<br/>grid=(BH,) · O(N_c·M)<br/>g_h, dW_in · 1 launch"]
    K4 -->|"g_h"| K5["Kernel 5: Overwrite Bwd<br/>grid=(BH, N_c-1)<br/>dK_ow, dW_ow, dEta, dTau"]
```

Key systems details in [`src/ruleshift/public_bench/compact_ops.py`](../src/ruleshift/public_bench/compact_ops.py):
- **Zero `[B, H, T, T]` and zero `[B, H, N_c, T]` allocations.** Metadata stored across chunks is strictly `int32[B, H, N_c, M]` + `float32[B, H, N_c, M]`, giving $O(T \cdot D + (T/C)\cdot M)$ activation memory.
- **Bit-packed `uint64` `tl.sort` exact merge.** Active scores are clamped $\ge 10^{-12}$, bitcast to `uint32`, and packed as `(score_u32 << 16) | (4095 - idx)` into `uint64` before calling `tl.sort(..., descending=True)`. This matches `torch.topk` tie-for-tie inside a single Triton kernel (`0` Python chunk-loop launches).
- **Exact multi-chunk chain-rule gradients.** Every surviving bank slot carries exact backward gradients through arbitrary chains of chunkwise overwrite decays (`g_h`) back to its original write gate `w_t`, key `k_t`, value `v_t`, and per-head scalars `beta_h, eta_h, tau_h`.

### CUDA Numerical Parity Verification (`public_otm_scaling_bench.json`)

Tested on Tesla T4 (`B=4, H=4, T=128, D=64, C=32, M=48`, forced key collisions + heavy eviction + `m_eff_bh` + `noise_scores`, IEEE FP32) against the pure PyTorch autograd reference:

| Quantity | `y` | `w_sum` | `dQ` | `dK` | `dV` | `dW` | `dBeta` | `dEta` | `dTau` | CUDA Heavy-Eviction Stream Diff *(`T=256, M=48`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Max Abs Error | `7.75e-7` | `3.73e-9` | `1.72e-5` | `2.81e-5` | `9.54e-7` | `8.58e-6` | `1.57e-5` | `1.19e-6` | `5.77e-7` | **`1.67e-6`** |

---

## 3. Experimental Results (All 3-Seed, 100% JSON-Backed)

### 3.1 Sequence-Length Scaling: $O(T^2)$ vs. $O(T \cdot M)$ (Tesla T4, FP16, `C=32, M=256`, Fixed `B·T = 8,192`)

*Source: [`results/public_bench/public_otm_scaling_bench.json`](../results/public_bench/public_otm_scaling_bench.json)*

| Seq Len `T` (`B`) | Single-Layer Old $O(T^2)$ *(ms / Act MiB)* | **Single-Layer New $O(T \cdot M)$ *(ms / Act MiB)*** | Single-Layer Speedup | Full 18M Old $O(T^2)$ | **Full 18M `dual_memory_otm`** | Full 18M `gdn_fla_hybrid` | Full 18M `transformer_rope` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `512` (`16`) | `26.74 ms` / `135.9 MiB` | **`14.81 ms` / `136.9 MiB`** | `1.81×` | `40.4k/s` (`5047 MiB`) | `36.7k/s` (`4992 MiB`) | `46.2k/s` (`4944 MiB`) | `57.0k/s` (`4920 MiB`) |
| `1024` (`8`) | `34.78 ms` / `154.0 MiB` | **`16.79 ms` / `137.0 MiB`** | `2.07×` | `31.8k/s` (`5094 MiB`) | **`32.5k/s`** (`4997 MiB`) | `44.7k/s` (`4949 MiB`) | `53.4k/s` (`4918 MiB`) |
| `2048` (`4`) | `62.39 ms` / `190.4 MiB` | **`17.85 ms` / `137.0 MiB`** | `3.50×` | `22.4k/s` (`5197 MiB`) | **`29.4k/s`** (`5016 MiB`) | `40.2k/s` (`4967 MiB`) | `49.3k/s` (`4919 MiB`) |
| `4096` (`2`) | `114.56 ms` / `263.9 MiB` | **`20.91 ms` / `137.0 MiB`** | `5.48×` | `14.5k/s` (`5447 MiB`) | **`26.1k/s`** (`5090 MiB`, **`1.80×`**) | `34.0k/s` (`5044 MiB`) | `42.5k/s` (`4922 MiB`) |
| **`8192` (`1`)** | `208.16 ms` / `414.0 MiB` | **`25.49 ms` / `137.0 MiB`** | **`8.17×`** | — | — | — | — |

- Single-layer activation memory is **strictly flat at `137.0 MiB`** across a `16×` increase in sequence length (`T=512 → 8192`), cutting latency by **`8.17×`** vs. our previous zero-`[B,H,T,T]` $O(T^2)$ Triton layer.
- Full 18M `dual_memory_otm` crosses over at `T=1024` and reaches **`1.80×`** faster than the $O(T^2)$ predecessor at `T=4096` (`-356 MiB` VRAM), though it remains `23%–27%` slower than `gdn_fla_hybrid` and `39%–40%` slower than `transformer_rope` on T4 (FP32 non-Tensor-Core Triton kernels).
- **Important audit finding (hidden SWA $O(T^2)$ mask):** Notice that full-model peak VRAM increases identically (`+98..+100 MiB`) from `T=512 → 4096` for *both* `dual_memory_otm` (`4992 → 5090 MiB`) and `gdn_fla_hybrid` (`4944 → 5044 MiB`), whereas `transformer_rope` (`is_causal=True`) stays flat at `4920 MiB`. Tracing the code showed this comes from our even-layer SWA implementation (`GatedCausalAttention`), which materializes a dense `bool[T, T]` mask during training—addressed in Section 4.

---

### 3.2 Converged WikiText-103 (`T=512`, `29.5M` Tokens) + Multi-Template Passkey + `32K` Streaming VRAM

All models share identical architecture budget (`d=256, L=6, H=4, W=64, C=32, M=256`, `total ≈ 18.0M`, `non_emb ≈ 5.15M`), GPT-2 BPE vocabulary (`50,304`), `B=24, 2400 steps (29.5M tok)`, `lr=1.2e-3`, 3 seeds (`42, 123, 777`), and **strict `streaming=True` evaluation** enforcing bounded $M=256$ at both `512` and `1024`. Passkey SFT runs 600 steps on 4 phrasing templates and evaluates both the 4 seen templates and **2 held-out unseen English phrasings** up to `T=4096` ($16\times M$).

*Sources: `public_wikitext103_v2_converged_3seed.json`, `public_wikitext103_v2_ablation_3seed.json`, `public_wikitext103_otm_t512_3seed.json`, `public_vram_speed_v2_static_kv_profile.json`.*

| Architecture | `non_emb` | Train Speed *(2400 steps)* | `Val PPL@512` ↓ *(`M=256`)* | `Val PPL@1024` ↓ *(`M=256`)* | Seen 4-Template Passkey `512 / 1k / 2k / 4k` | **Unseen 2-Template** Passkey `512 / 1k / 2k / 4k` | `T=32K` State VRAM / Speed *(`B=2`)* |
|---|---:|---:|---:|---:|---|---|---:|
| `transformer_rope` *(`StaticKVCache`, $O(T)$)* | `5.140M` | `57.0k/s` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` / `7.7k/s` |
| `transformer_swa` *($O(1), W=64$)* | `5.140M` | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` / `15.1k/s` |
| `gdn_fla_hybrid` *($O(1)$, official `fla`)* | `5.156M` | `46.6k/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` / `9.8k/s` |
| `tri_memory` *(V1, 3-sys)* | `5.149M` | `31.3k/s` | `63.24 ± 0.32` | `57.45 ± 0.67` | `100.0 / 100.0 / 100.0 / 99.0%` | `91.1 / 84.4 / 81.2 / 75.0%` | `39.3 MiB` / `8.5k/s` |
| `tri_memory_v2` *(Phase 3, 3-sys)* | `5.149M` | `28.5k/s` | `62.89 ± 1.45` | `57.53 ± 1.65` | `100.0 / 100.0 / 100.0 / 100.0%` | `93.8 / 89.1 / 72.9 / 70.8%` | `39.3 MiB` / `8.0k/s` |
| `tri_memory_v2_no_scratch` *($O(T^2)$, 2-sys)* | `5.143M` | `43.1k/s` | `61.73 ± 0.06` | `55.74 ± 0.29` | `100.0 / 100.0 / 100.0 / 99.0%` | `87.0 / 81.2 / 76.0 / 65.6%` | `39.3 MiB` / `10.5k/s` |
| **`dual_memory_otm`** *($O(T \cdot M)$, 2-sys)* | `5.143M` | `36.7k/s` | **`61.86 ± 1.04`** | **`55.69 ± 1.44`** | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | **`38.6 MiB`** *(C=32)* / `6.2k/s` |

*\*`gdn_fla_hybrid` steady-state throughput on seeds `123, 777` is `46.6k/s` (`41.1k/s` 3-seed mean including seed `42` Triton autotune). `T=32K` profiles for the first 6 rows used streaming chunk `C=64` (`public_vram_speed_v2_static_kv_profile.json`); `dual_memory_otm` used `C=32` (`public_wikitext103_otm_t512_3seed.json`), staying strictly flat at `38.55 MiB` across `T=512 / 4096 / 32768`.*

- **Zero quality loss from $O(T^2) \to O(T \cdot M)$:** `dual_memory_otm` matches the $O(T^2)$ STE predecessor (`61.86 / 55.69` vs. `61.73 / 55.74`), outperforms `gdn_fla_hybrid` on **3/3 seeds** (`-3.19 / -3.88` PPL), slightly beats full-attention `transformer_rope` at `T=1024` (`55.69` vs. `56.43`), and sets our highest unseen-template `4096` passkey score (**`77.1 ± 17.2%`**).
- **Caveat on passkey format:** While the 2 held-out templates alter English phrasing, all templates share a short digit-sequence layout embedded in WikiText prose; stronger long-context validation requires RULER / BABILong at `125M` scale.

---

### 3.3 Native Long-Context WikiText-103 (`T=2048`, `M=256 = 8×` Training Compression)

To stress-test heavy compression *during pretraining*, we trained 3 arms natively at `T=2048` (`B=6`, `2400 steps = 29.5M tok`, `M=256` = $8\times$ compression during training and $16\times$ at `Val PPL@4096`, `passkey_sft_steps=0`).

*Source: [`results/public_bench/public_wikitext103_otm_t2048_3seed.json`](../results/public_bench/public_wikitext103_otm_t2048_3seed.json)*

| Architecture | Train Speed | `Val PPL@2048` ↓ *(`8×` comp.)* | `Val PPL@4096` ↓ *(`16×` comp.)* | Per-Seed `PPL@2048` (`42, 123, 777`) |
|---|---:|---:|---:|---|
| `transformer_rope` *($O(T)$ KV)* | `50.4k/s` | **`72.71 ± 5.00`** | `68.95 ± 5.59` | `[77.65, 67.64, 72.84]` |
| `gdn_fla_hybrid` *($O(1)$)* | `41.0k/s` | `72.85 ± 0.62` | **`67.36 ± 0.51`** | `[72.17, 73.00, 73.38]` |
| `dual_memory_otm` *($O(T \cdot M)$)* | `30.2k/s` | `73.31 ± 1.70` | `68.04 ± 1.96` | `[75.24, 72.67, 72.03]` |

**Diagnosis (honest mixed result):** Unlike `T=512` (where `dual_memory_otm` led `gdn_fla_hybrid` by `-3.19 / -3.88` PPL), at `T=2048` the three architectures tie within noise: `dual_memory_otm` beats `gdn_fla_hybrid` on 2/3 seeds at `2048` (`72.67 vs 73.00`, `72.03 vs 73.38`) and beats `transformer_rope` on mean `PPL@4096` (`68.04 vs 68.95`), yet trails `gdn_fla_hybrid` on 3-seed mean (`+0.46 / +0.68` PPL). Why?
1. **Zero cross-document time-decay:** `CompactEpisodicV3Layer` currently decays stored slots *only* upon key collision (`sim > tau_ow`). A `2048`-token WikiText stream crosses multiple concatenated Wikipedia articles; high-weight entities from an earlier article have near-orthogonal keys to the new article and linger in the 256-slot bank, whereas `gdn_fla_hybrid`'s exponential decay naturally forgets stale topics.
2. **Small batch noise (`B=6`):** All three arms worsened by ~`+11` PPL relative to `T=512 (B=24)` (with `RoPE` std jumping to `±5.00`), indicating gradient accumulation is needed for stable `T=2048` comparisons.

---

### 3.4 Zero-Shortcut Synthetic Recall: Hard `random_filler=True` MQAR & Stateful Overwrite

We removed the `0`-filler shortcut (`--random-filler`, shared vocab `V=1024`, `d=128, L=4, H=4, W=32, C=32`, 3 seeds) to test pure associative recall and stateful key overwrite under forced eviction.

*Sources: `public_mqar_v2_audit_3seed.json`, `public_mqar_l4_rope_3e3_3seed.json`, `public_mqar_randfiller_3seed.json`, `public_mqar_randfiller_otm_3seed.json`, `public_overwrite_randfiller_3seed.json`, `public_overwrite_randfiller_curriculum_3seed.json`.*

| Architecture | Standard MQAR (`M=96`) `ID / 4× / 16×` | Forced-Eviction MQAR (`M=32 < kv`) `ID / 4× / 16×` | **Hard `random_filler` MQAR** `ID / 4× / 16×` | **Hard `random_filler` Overwrite** `ID / 4×` *(4× stale err)* |
|---|---|---|---|---|
| `transformer_rope` *(`L=4, kv=32`)* | `99.7 / 51.1 / 10.0%` | — | `99.1 / 60.3 / 12.5%` | `45.5 / 4.7%` *(`7.1%`)* |
| `gdn_fla_hybrid` | `57.0 / 38.9 / 28.1%` | — | `30.3 / 6.3 / 1.5%` | `0.1 / 0.1%` |
| `tri_memory` *(V1, 3-sys)* | `99.6 / 99.4 / 80.0%` | `57.7 / 41.0 / 31.1%` | `98.0 / 46.3 / 18.9%` | **`67.8`** / `21.7%` *(`0.2%`)* |
| `tri_memory_v2` *(3-sys + $O(T^2)$ STE)* | **`99.6 / 95.2 / 92.0%`** | **`99.2 / 93.4 / 81.1%`** | **`99.3 / 86.6 / 43.6%`** *(M=32: **`92.5 / 67.2 / 36.3%`**)* | Curriculum `0.35`: `64.7` / **`40.5%`** *(`9.2%`, M=24: **`27.3 / 14.5%`**)* |
| `dual_memory_otm` *(2-sys + hard Top-$M$)* | — | — | `100.0 / 38.9 / 15.7%` *(M=32: `16.5 / 7.6 / 3.5%`)* | *not yet tested* |

**Honest negative trade-off:** On sparse-reward `random_filler` MQAR (~7% supervised answer tokens), `dual_memory_otm` reaches `100.0 ± 0.1%` in-distribution (`3.3×` higher than `gdn_fla_hybrid`), yet regresses sharply on `4× / 16×` extrapolation (`38.9% / 15.7%`) and stalls on 2/3 seeds under `@M=32` compared to 3-system $O(T^2)$ STE `tri_memory_v2` (`86.6% / 43.6%`, `@M=32: 67.2%`). Hard pointer eviction zeros out `dW` on dropped tokens, which hurts sparse-reward synthetic induction far more than dense next-token language modeling.

---

## 4. Explicit Limitations & Roadmap to v0.2 / 125M ArXiv Preprint

We consider the $O(T \cdot M \cdot D)$ episodic kernel ready for open inspection, but **not yet ready for a formal arXiv paper** until four concrete items are resolved:

1. **Eliminate the hidden SWA `[T, T]` training mask:** Replace the dense `bool[T, T]` mask in [`GatedCausalAttention`](../src/ruleshift/stream/models.py) with a true $O(T \cdot W)$ FlashAttention / FlexAttention sliding-window kernel so whole-model VRAM stays strictly flat to $T=16\text{K–}32\text{K}$.
2. **Per-head chunk time-decay $\gamma_h \in (0.95, 1.0]$ + gradient accumulation at `T=2048`:** Multiply surviving bank weights by $\gamma_h$ once per chunk inside `_compact_bank_build_fwd_kernel` / `_compact_wscan_bwd_kernel` (1 scalar per head, zero extra matmuls) so some heads preserve Passkey-range facts ($\gamma_h \to 1$) while others flush stale Wikipedia articles ($\gamma_h \approx 0.96$). Re-run `T=2048` with matched effective batch size, `transformer_swa`, and `2048..8192` Passkey.
3. **Scale-up to `125M × 2.5B` tokens on FineWeb-Edu (A100, `allow_tf32=True`):** Head-to-head against `FlashAttention (YaRN-RoPE)` and `gdn_fla_hybrid` reporting **both equal-token and equal-wall-clock** scaling curves.
4. **Public multi-task long-context suite:** Evaluate on **RULER** (multi-needle NIAH, variable tracking, aggregation) / **BABILong** plus hard `random_filler` Overwrite for `dual_memory_otm`.

---

## 5. Reproducibility, Compliance & Disclosure

- **Quick verification (no GPU or external assets required):**
  ```bash
  uv sync
  uv run pytest -q   # 61 passed
  ```
- **Raw data provenance:** All 17 public benchmark JSON files live under [`results/public_bench/`](../results/public_bench/), paired with runnable scripts in [`scripts/`](../scripts/). Historical Phase 1 exploration artifacts and their full methodological audit remain transparently archived in [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) and [`LINEAGE.md`](../LINEAGE.md).
- **Licensing & AI-Assisted Workflow Disclosure:** Source code is licensed under [Apache-2.0](../LICENSE) with third-party software and dataset attributions in [`NOTICE`](../NOTICE) and citation metadata in [`CITATION.cff`](../CITATION.cff). Code implementation, Triton kernel engineering, multi-round auditing, and experiment orchestration were carried out by the author in collaboration with AI coding agents; all reported numbers are extracted directly from committed raw JSON artifacts and independently audited.
