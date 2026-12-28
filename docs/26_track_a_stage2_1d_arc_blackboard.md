# Track A Stage A2 Mathematical Blackboard Memo: `1D-ARC` Continual Concept-Stream & Surprise-Gated Fast-Weight Plasticity

> **Date**: 2026-12-28 | **Branch**: `feat/phase8-explore`  
> **Author**: `phase8-math-theorist` (reviewed & archived by PI **before** writing any Stage A2 code)  
> **Scope**: Bridging Track A from synthetic Stage A1 (`NonPrefixStructuredOverwrite` + `ContinualRuleShift v2`, frozen & Gate #1d `PASS`, awaiting GPU) onto **genuine public few-shot abstract reasoning (`khalil-research/1D-ARC`, 18 official families × 50 tasks = 900 tasks)** under a zero-reset continual concept-stream + silent concept shift + 20% counterfactual demo noise protocol.

---

## 1. Capacity & Inductive-Bias Analysis (`1D-ARC` Operator Induction vs. Token-Slot Lookup)

### 1.1 The Critical SWA-Window Factorization Theorem
A `1D-ARC` task defines an unknown sequence operator $f_c: \{0..9\}^L \to \{0..9\}^{L'}$ ($L \in [10, 32]$) parameterized by a low-dimensional latent program descriptor $z_c$ ($\sim 10$–$30$ bits) plus optional discrete attribute tables (e.g., length $\mapsto$ color in `1d_recolor_cnt`). Autoregressive execution $p_\theta(y_j^{(q)} \mid \mathcal{D}_c, x^{(q)}, y_{<j}^{(q)})$ cleanly separates **local spatial execution** from **cross-demo/cross-concept memory** *iff*:
$$2 L_{\max} + 5 \;\le\; W_{\text{SWA}} \;\ll\; T_{\text{ep}} \;\ll\; T_{\text{stream}}$$
Setting **$W_{\text{SWA}} = 64$** (covering a full I/O pair of length $\le 65$) allows the slow SWA+FFN trunk to compute each demo's I/O diff / operator signature $\hat{z}^{(k)} = \Phi_{\text{slow}}(x^{(k)}, y^{(k)})$ at `<END>` and execute $f(x^{(q)}; z_c)$ locally, while strictly forcing cross-demo synthesis ($T_{\text{ep}} \approx 250 \approx 4 W$) and multi-concept retention ($T_{\text{stream}} \approx 850 \approx 13 W$) through the $O(1)$ fast state.

### 1.2 Honest Arm-by-Arm Fast-State Audit (Zero Wishful Thinking)
- **`transformer_rope` ($O(T)$ KV)**: Uncompressed pixel-level analogical attention + exact BWT within $T \approx 850$, but $O(T^2)$ FLOPs and vulnerable to stale-demo drag on same-tag silent shifts.
- **`gdn_hybrid` ($M_t \in \mathbb{R}^{d\times d}$)**: Naturally suited to continuous within-episode operator synthesis, **but fails Exam 2 BWT** ($\alpha_t^{600} \to 0$ erases $C_1$ across $C_2 \to C_4$) and hits an unresolvable **plasticity–stability dilemma** between Exam 1 silent flips and Exam 4 20% demo noise (purely instantaneous `decay_proj(u)`/`beta_proj(u)`).
- **`ttt_linear_hybrid`**: Strong within-episode weight-space adaptation and implicit chunk-SGD noise smoothing on Exam 4, but lacks multiplicative forgetting (higher `stale_rule_err` on Exam 1 silent shifts) and suffers $d_{\text{head}}$ rank cross-talk in Exam 2 BWT.
- **`static_dual_memory` & `surprise_dual_memory`**:
  - **Honest Representational Bottleneck**: An RBF slot bank $\sum_j \alpha_j(q) v_j$ cannot execute spatial operators internally; it can only cache sparse `<END>` demo-summary tokens $(k_{\text{tag}}, \hat{z}^{(k)})$ produced by SWA, trailing dense fast weights by `5–15pp` on multi-attribute single-episode operators.
  - **Three Mathematical Bugs Caught Pre-Code in Track A v2.0 for Stage A2**:
    1. **Outlier Insertion Leak** ([`models.py:740-765`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/src/ruleshift/phase8/track_a/models.py#L740-L765)): Under 1 corrupted demo in 5, `ow_cusum_gate < 0.17` blocks *overwriting* `w_dec`, **but `w_c` STILL enters `cand_w` with boosted weight** (`+ alpha_cusum * tanh(S_seq)` since $S_t > 0$), diluting the clean slot by $\sim 50\%$. Unconfirmed high-conflict tokens ($z_t > \kappa_h$ while $S_t < h_h$) MUST have their insert weight `w_c` damped!
    2. **`ctx_trace` Long-Horizon Drift** ([`models.py:485,662`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/src/ruleshift/phase8/track_a/models.py#L485-L489)): `c_t` decays with $\tau \approx 21$ tokens and shifts `k = k_u + k_ctx(c_{t-1})` while `q` omits `c_{t-1}`. Re-querying $C_1$ 600 tokens later after $C_4$ misaligns `k` and `q` unless `<TAG> t_c` precedes every pair.
    3. **`e_loc` Fire-Rate Mismatch**: Random input grid pixels have higher entropy than deterministic `<END>` summaries (unlike Stage A1's low-entropy Markov background).
- **`surprise_fast_slow_hybrid`**: Best inductive bias among the 6 Stage A1 arms (GDN for operator synthesis + $\gamma \equiv 1$ archival slots for BWT), currently bottlenecked because its GDN and archival branches are **decoupled** (no CUSUM protection on GDN under Exam 4, and no synchronized flush of archival slots on Exam 1 silent shifts).

---

## 2. Benchmark Selection & Zero-Leakage Official Split (`1D-ARC` Primary)

### 2.1 Why `1D-ARC` (Not `ConceptARC`) for Stage A2
- `khalil-research/1D-ARC` has **900 official tasks** (18 families × 50), compact streams ($T \approx 850$ for 4 concepts vs. `4K–12K` for `ConceptARC`), exact 1D causal locality alignment, and verifiable programmatic generators + $S_9$ foreground color equivariance. 2D `ConceptARC` is deferred to Track A+B fusion (2D axial RoPE + iterative loops).

### 2.2 Structurally Disjoint Family Partition (`12 TRAIN` / `6 OOD_OFFICIAL` + `4 OOD_COMP`)

| Operator Cluster | `TRAIN` Families (12) | `OOD_OFFICIAL` Held-Out (6) | Disjointness & Bayes-Solvability Notes |
|---|---|---|---|
| **Static vs. Dynamic Shift** | `1d_move_1p`, `1d_move_2p`, `1d_move_3p` | `1d_move_dp`, `1d_move_2p_dp` | Zero dynamic-shift leakage into `TRAIN`. |
| **Morphology** | `1d_fill`, `1d_padded_fill` | `1d_hollow` | Strict fill $\to$ carve inversion; 100% identifiable in 2 demos. |
| **Symmetry** | `1d_flip` | `1d_mirror` | In-place reversal $\to$ marker reflection; 100% identifiable in 2–3 demos. |
| **Denoising** | `1d_denoising_1c`, `1d_denoising_mc` | *(none)* | Clean noise-filter vocabulary in `TRAIN`. |
| **Replication vs. Dilation** | `1d_pcopy_1c`, `1d_pcopy_mc` | `1d_scale_dp` | Rigid copy $\to$ dynamic dilation *(stretch OOD tier)*. |
| **Object Recoloring** | `1d_recolor_cmp`, `1d_recolor_cnt` | `1d_recolor_oe` | Compare/count $\to$ mod-2 parity *(stretch OOD tier; finite-length parity ambiguity)*. |

- **Bayes-Solvable Compositional OOD (`OOD_COMP`, 4 Unseen 2-Primitive Compositions)**: `flip ∘ fill`, `move_2p ∘ fill`, `denoising_1c ∘ flip`, `recolor_cmp ∘ move_1p` — every atomic primitive exists in slow weights, forcing the fast state to induce the unseen composition in 3–4 shots.
- **Pristine Official Anchor & Zero Contamination**:
  1. **100% of all 900 official `khalil-research/1D-ARC` JSONs stay `EVAL_ONLY`** (`600 ID_OFFICIAL` + `300 OOD_OFFICIAL`).
  2. Training uses verified programmatic generators for the 12 `TRAIN` families (unit-tested to achieve **$\ge 95\%$ exact-match** solver fidelity against the official JSON test pairs; if any family has hand-crafted edge cases `< 90%`, fall back strictly to a hash-disjoint 35/15 official split) + foreground color permutation $\pi \in S_9$ (fixing `0`), random zero-padding/shifts, and demo-order permutation.
  3. **Canonical Hash-Disjointness Guard**: Reject any synthetic training grid pair whose color-canonicalized hash collides with any of the 900 official JSON tasks.
  4. **Mandatory Pre-Sweep Gate**: `transformer_rope` (`seed=42`) MUST clear $\ge 70\%$ exact-grid accuracy on `ID_OFFICIAL` and $\ge 50\%$ on `OOD_COMP` before launching any 3-seed sweep.

---

## 3. Zero-Shortcut Serialization & Four Audit-Clean Continual Exams

- **Unified Vocabulary (`V = 48`, `W_SWA = 64`)**: `0..9` (colors), `10..13` (`<TAG>`, `<IN>`, `<OUT>`, `<END>`, identical for demos and queries), `14..39` (`TRAIN_TAG_POOL`), `40..47` (`EVAL_TAG_POOL`).
- **Uniform Pair Format**: `<TAG> t_c <IN> x_1..x_L <OUT> y_1..y_L <END>` ($P \approx 50 \le W_{\text{SWA}}$). Training mixes single-concept episodes, 2–3 concept non-reset streams with re-queries, and same-tag silent flips — **strictly at `0%` demo corruption** so Exam 4 tests genuine architectural noise immunity.
- **Four Exams (Strictly ZERO `reset_fast_state()`)**:
  1. **Exam 1 (Few-Shot + Silent Concept Shift, $T \approx 500 \approx 8W$)**: 4 demos + query of $A$ under tag $t_A$, then **silently** (same tag $t_A$, zero reset, zero switch marker) 4 demos + query of $B$ across `ID_OFFICIAL`, `OOD_COMP`, `OOD_OFFICIAL`. Tracks `pre_flip`, `post_flip@{1..4}-shot`, and `stale_rule_err` (exact match to old rule $f_A(x^{(q)})$).
  2. **Exam 2 (True Non-Reset Multi-Concept BWT, $T \approx 850 \approx 13W$)**: $C_1(t_1) \to C_2(t_2) \to C_3(t_3) \to C_4(t_4) \to \text{re-query } C_1(t_1)$ with **zero reminder demos** ($> 600$ token gap $\approx 10W$, 0% reachable by SWA) + secondary 1-demo-reminder BWT.
  3. **Exam 3 (Counterbalanced FWT)**: Cyclic rotations of $(C_1..C_4)$ comparing 2-shot $C_{\text{4th}} - C_{\text{1st}}$, plus **Compositional FWT** ($A \to B \to B \circ A$ vs. cold $B \circ A$).
  4. **Exam 4 (Exact `20.0%` In-Domain Counterfactual Demo Noise)**: 1 of 5 demos replaces $y^{(k)}$ with $f_{\text{alt}}(x^{(k)}) \neq y_{\text{clean}}^{(k)}$ from a **valid alternative 1D-ARC operator** with identical length and episode color palette (zero syntax/length/static-noise shortcuts!). Primary stress metric: **`corrupt_at_last_demo`** (demo #5 corrupted immediately before query).

---

## 4. Proposed 7th-Arm Math Upgrade: Surprise-Gated Fast-Weight Plasticity (`SG-FastSlow`)

To simultaneously achieve **(i) continuous operator induction (GDN)**, **(ii) epistemic-vs-aleatoric separation (Huber-CUSUM)**, and **(iii) infinite-horizon non-reset BWT ($\gamma \equiv 1$ archival slots)**, couple Huber-CUSUM directly into GDN's plasticity $(\alpha_t, \beta_t)$ and patch the archival outlier insertion leak:

1. **Zero-Extra-Read GDN Predictive Innovation** (reusing Delta-Rule prediction $\hat{v}_t = M_{t-1} k_t$, strictly `.detach()`ed):
   $$z_t = \frac{2\,\|\text{sg}(v_t) - \text{sg}(\hat{v}_t)\|_{\text{RMS}}}{\sqrt{\tfrac{1}{2}(\|\text{sg}(v_t)\|_{\text{RMS}}^2 + \|\text{sg}(\hat{v}_t)\|_{\text{RMS}}^2) + \epsilon}}, \qquad a_t = \frac{\|\text{sg}(\hat{v}_t)\|_2^2}{\|\text{sg}(\hat{v}_t)\|_2^2 + \tau_a^2} \in [0, 1]$$
2. **Causal Event-Weighted Huber-CUSUM + Unconfirmed Outlier Suspicion**:
   $$\psi_t = c\,\tanh(z_t / c), \quad S_t = \operatorname{clip}\!\big(S_{t-1} + a_t(\psi_t - \kappa_h),\, 0,\, S_{\max}\big), \quad g_t^{\text{reset}} = \sigma\!\big(\gamma_h(S_t - h_h)\big)$$
   $$u_t^{\text{out}} = a_t\,\sigma\!\big(\gamma_{\text{out}}(\psi_t - \kappa_h)\big)\,(1 - g_t^{\text{reset}}) \in [0, 1]$$
3. **Unconditionally Stable Surprise-Gated GDN + Patched Archival Slots** (only $+H$ floats of extra state):
   $$\tilde{\alpha}_t = \alpha_t^{\text{base}}(1 - \lambda_{\text{flush}} g_t^{\text{reset}}), \qquad \tilde{\beta}_t = \operatorname{clip}\!\Big(\beta_t^{\text{base}}\big(1 - \lambda_{\text{damp}} u_t^{\text{out}} + \lambda_{\text{boost}} g_t^{\text{reset}}\big),\; 0,\; 1.95\Big)$$
   $$M_t = \tilde{\alpha}_t M_{t-1}(I - \tilde{\beta}_t k_t k_t^\top) + \tilde{\beta}_t v_t k_t^\top$$
   - **Archival Slot Patch**: Damp candidate insertion $w_c \leftarrow w_c(1 - \lambda_{\text{damp}} u_t^{\text{out}})$ on unconfirmed outliers, and synchronize archival overwrite with $g_t^{\text{reset}}$ on confirmed same-tag silent flips.
   - **Stability Guarantee**: Since $\|k_t\|_2=1$, $\tilde{\alpha}_t \in (0,1)$, and $\tilde{\beta}_t \in (0, 1.95]$, $\|\tilde{\alpha}_t(I - \tilde{\beta}_t k_t k_t^\top)\|_2 < 1$ holds unconditionally for arbitrary $T \to \infty$.

### Recommended Stage A2 Kill Criteria (3 Seeds, Matched Non-Emb Params `< 5%`)
- **PASS**: `sg_fast_slow` (or `surprise_fast_slow_hybrid`) achieves:
  1. Within $\le 5\text{pp}$ of best $O(1)$ baseline (`gdn_hybrid` / `ttt_linear_hybrid`) on clean `ID_OFFICIAL` & `OOD_COMP`;
  2. Beats BOTH `gdn_hybrid` and `ttt_linear_hybrid` on zero-demo Exam 2 BWT by **$\ge +10\text{pp}$ on `3/3` seeds** (`W0_after >= W0_before - 8pp`);
  3. Simultaneously beats `ttt_linear_hybrid` on Exam 1 `post_flip@2-shot` (lower `stale_rule_err`) AND beats `gdn_hybrid` on Exam 4 `corrupt_at_last_demo` by **$\ge +5\text{pp}$ on `3/3` seeds**.
- **KILL**: Fails Exam 4 `corrupt_at_last_demo` vs `gdn_hybrid` by `< +3pp` OR fails Exam 2 BWT vs both baselines by `< +5pp` on `3/3` seeds (max 2 rounds).
