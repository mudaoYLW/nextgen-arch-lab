# Phase 8 Blackboard Mathematical Derivation Memo (`Theory-First`)

> **Date**: 2026-12-28 | **Author**: `phase8-math-theorist` (reviewed & archived by PI **before** viewing Track A or Track B 3-seed empirical results)  
> **Purpose**: Ground Phase 8 in first-principles Bayesian inference, information theory, and dynamical systems; record sharp, falsifiable theoretical predictions to test directly against incoming 3-seed empirical probes and guide Round 2 redesign without trial-and-error alchemy.

---

## Part 1 — North Star Pillars 1 & 2 (Surprise Revision & Non-Reset Continual Learning)

### 1.1 Exact Sequential Bayesian Model (Switching Regime + $\varepsilon$-Contamination)
Model a non-stationary stream with latent world law $w_t \in \mathcal{W}$, regime index $z_t \in \{1, \dots, K_t\}$, change-point hazard $h \in (0, 1)$, and aleatoric target-corruption rate $\varepsilon \in [0, 1)$ via a **Sticky Switching State-Space / Huber-Contaminated Observation Model**:
$$P(z_t = m \mid z_{t-1}) = (1 - h)\mathbb{I}(m = z_{t-1}) + h\,\pi_m, \qquad p(y_t \mid x_t, w_m) = (1 - \varepsilon)\,p_{\text{clean}}(y_t \mid x_t, w_m) + \varepsilon\,q_{\text{noise}}(y_t)$$
*Note on Pillar 2*: Pure BOCPD resets $P(w_t \mid r_t=0) = \pi_0$, which solves Exam 1 (silent flip) but **destroys Exam 2 (BWT)**. Preserving old worlds without `reset_fast_state()` requires maintaining regime posteriors over an archived mixture $m \in \{1,\dots,M_{\text{worlds}}, \text{new}\}$.

The Bayes-optimal **Predict $\to$ Surprise $\to$ Revise** cycle is:
1. **Predict**: $p(y_t \mid x_t, \mathcal{D}_{1:t-1}) = \int p(y_t \mid x_t, w)\,P(w \mid \mathcal{D}_{1:t-1})\,dw$, with Gaussian-linearized predictive covariance $\Sigma_{t|t-1} = \sigma_{\text{ale}}^2 I + J_t P_{t|t-1} J_t^\top$ (splitting aleatoric vs. epistemic uncertainty).
2. **Surprise**: Log predictive likelihood ratio (not Euclidean distance) comparing regime switch $H_1$ vs. persistence $H_0$:
$$\ell_t = \log \frac{p(y_t \mid x_t, \pi_0)}{p(y_t \mid x_t, \mathcal{D}_{1:t-1})}, \qquad z_t^2 = (v_t - \hat{v}_t)^\top \Sigma_{t|t-1}^{-1} (v_t - \hat{v}_t)$$
3. **Revise**: Parametric Kalman/RLS assimilation when $H_0$ holds (precision-damped gain $K_t = P_{t|t-1} k_t (k_t^\top P_{t|t-1} k_t + \sigma_{\text{ale}}^2)^{-1}$) vs. structural reset / slot allocation when cumulative switch evidence crosses threshold.

### 1.2 Impossibility of Raw L2 Error & Minimal Sufficient Statistic (Huber-CUSUM)
**Proposition (Single-Step Indistinguishability)**: Consider a discrete rule over $K$ entities (e.g., `ContinualRuleShift`, $K=8$) under $\varepsilon=0.20$ uniform corruption ($H_{\text{glitch}}$) vs. step 1 of an unseen silent rule flip ($H_{\text{flip}}$). At a single mismatched step $t$, both generate $y_t \sim \text{Unif}(\mathcal{Y} \setminus \{\hat{y}_t\})$, hence the single-step L2 residual distributions coincide up to $O(1/K)$:
$$\text{TV}\!\big(p(e_t \mid H_{\text{glitch}}),\; p(e_t \mid H_{\text{flip}})\big) = O(1/K) \approx 0$$
Thus **no memoryless function $g(e_t)$ of instantaneous L2 error $e_t = \|v_t - \hat{v}_t\|$ can separate a 20% noise glitch from a rule flip**. Any high instantaneous overwrite gain pays an unavoidable corruption floor: $20\%$ of clean-world feedback steps overwrite valid memory.

**Minimal Sufficient Statistic**: Across sequential observations, the match indicator $I_s = \mathbb{I}(y_s \neq \hat{y}_s^{\text{old}})$ has $P(I_s=1 \mid H_0) = \varepsilon = 0.20$ vs. $P(I_s=1 \mid H_1) = 1 - 1/K = 0.875$. The step log-likelihood ratio $\lambda_s = \log \frac{p(I_s \mid H_1)}{p(I_s \mid H_0)}$ yields $+1.48$ nats on mismatch and $-1.86$ nats on confirmation, giving **opposite-sign drifts**:
$$\mathbb{E}_{H_0}[\lambda_s] = -D_{\text{KL}}(P_{H_0}\|P_{H_1}) = -1.19 < 0, \qquad \mathbb{E}_{H_1}[\lambda_s] = +D_{\text{KL}}(P_{H_1}\|P_{H_0}) = +1.06 > 0$$
By Lorden/Moustakides minimax optimality, the minimal recursive sufficient statistic is **Huber-bounded Page's CUSUM** (updated *only* on informative feedback events, never diluted by background tokens) paired with per-key confirmation count/precision $n_k$:
$$S_t = \max\!\big(0,\; S_{t-1} + \psi(z_t) - \kappa\big), \qquad \text{with } |\psi(z)| \le c_{\text{Huber}},\; \mathbb{E}_{H_0}[\psi] < \kappa < \mathbb{E}_{H_1}[\psi]$$
Because $|\psi| \le c_{\text{Huber}}$, a single glitch cannot cross threshold $h_{\text{cusum}}$ (and is damped by $1/(n_k+1)$), while $2$–$3$ consecutive mismatches drive $S_t \ge h_{\text{cusum}}$, resetting $n_k$ for rapid post-flip revision.

### 1.3 Critical Critique of Current Track A Prototypes (`src/ruleshift/phase8/track_a/models.py`)
- **Already sound**: Strictly detached `DetachedLocalPredictor`, confidence-gated `e_mem`, and Step-0 Top-$M$ exploration prior (`write_proj.bias = -1.8`, `alpha_* = 1.2`).
- **Five missing or flawed mathematical terms**:
  1. **Instantaneous noise leak & passive EMA dilution (`models.py:615-651`)**: Instantaneous `e_mem` enters `w_logit` and `ow_gate` **additively**, bypassing `p_mem` so a single 20% glitch triggers high write + overwrite hazard. Meanwhile `ema_mem_pers` decays passively on background/query tokens (`e_mem=0`) and lacks negative confirmation drift $-\kappa$ (not CUSUM).
  2. **Zero counterfactual gradients on evicted tokens (`models.py:663-683`)**: Hard `torch.topk` + `w_raw > 0.05` yield $\partial \mathcal{L} / \partial w_i \equiv 0$ for unselected tokens; `e_loc` lacks learned heteroscedastic variance $\sigma_\theta^2(u_{t-1})$.
  3. **Intra-chunk causality blindness (`C=8`, `models.py:596-658`)**: `e_mem` and `s_ow` query only the *prior* chunk's bank; two updates to the same key inside one 8-token chunk produce `e_mem = 0` and duplicate slots without overwrite.
  4. **World-context key collision hazard (Exam 2 BWT)**: 4 worlds $\times 8$ entities from shared `V=64` yields $\approx 33\%$ entity overlap with $W_0$. If opaque `ctx` sits beyond `window_size=12`, entity-only keys trigger `s_ow` and actively overwrite $W_0$ even on the $\gamma \equiv 1$ archival head.
  5. **Decoupled parallel branches in `SurpriseFastSlowHybridLayer` (`models.py:1002-1005`)**: `y_fast` and `y_slow` run independently with zero fast-to-slow residual routing; slow archival heads (`use_chunk_decay=False`, `ow_bias=-0.8`) can retain stale pre-flip values and fight fast GDN heads during silent flips.

### 1.4 Exact Regime Map: `GDN` / `TTT-Linear` vs. Episodic / Fast-Slow Hybrid
- **Linear capacity wall**: A $d \times d$ matrix stores at most $d = d_{\text{head}}$ orthogonal bindings without cross-talk. For $N > d$, Welch/Grassmannian packing enforces an irreducible interference floor $\text{MSE}_{\text{lin}} \ge \frac{N-d}{N}\sigma_v^2$. In contrast, an RBF bank ($\beta \gg 1$) supports $\exp(\Omega(d\epsilon^2))$ $\epsilon$-separable discrete slots.
- **Episodic / Fast-Slow MUST beat `GDN` & `TTT-Linear` when**: (i) **Super-rank discrete retention** ($d_{\text{head}} < N \le M$: A1.1 $2\times$ OOD `kv=18 > 16`, Exam 2 BWT `32 > 16`, assuming context-bound keys), (ii) **global law + discrete exceptions** (`cursed_pair_override`), or (iii) **non-decaying infinite-horizon BWT** ($\gamma \equiv 1$ vs. GDN decay $\alpha_t < 1$).
- **`TTT-Linear` / `GDN` WILL naturally win when**: (i) **Sub-rank algebraic generalization** ($N \le d_{\text{head}}$), (ii) **Iso-State (`M = d_head/2 = 8 < 16`)**, and (iii) **Exam 4 (20% noise)** where `TTT-Linear`'s chunk-averaged, LN-bounded small-step SGD acts as an implicit Robbins-Monro M-estimator.

### 1.5 Pre-Data Falsifiable Predictions (Track A1.1 & A1.2)
1. **A1.1 Cold-Start & Iso-State Crossover**: At `M=32`, `surprise_dual_memory` beats `static_dual_memory` by $\ge +15\text{pp}$ on `overwrite_acc` and beats linear arms on $2\times$ OOD (`kv=18 > 16`). At **Iso-State `M=8`**, `surprise_dual_memory` drops sharply on $2\times$ OOD while dense linear arms close/invert the gap on ID (`kv=10 <= 16`).
2. **A1.2 Exam 4 (20% Noise Warning)**: Because instantaneous `e_mem` bypasses `p_mem`, current `surprise_dual_memory` will suffer a larger noise drop than `ttt_linear_hybrid` unless overwrite is multiplicatively gated by Huber-CUSUM (`S_t - h`).
3. **A1.2 Exam 2 (BWT) Diagnostic**: On `surprise_*`, BWT will be near-perfect on *non-overlapping* $W_0$ entities, but show measurable negative BWT specifically on entities *reused* in $W_{1..3}$ if `ctx` lies outside `window_size=12`.
4. **A1.2 Exam 1 (`cursed_pair_override` vs. Silent Flip)**: `surprise_fast_slow_hybrid` outperforms pure `surprise_dual_memory` at 1–3 shots on OOD structural laws, but shows higher `stale_rule_err` on post-flip 1-shot due to its decoupled $\gamma \equiv 1$ slow branch.

---

## Part 2 — North Star Pillar 3 (Contractive & Verifiable Test-Time Compute)

### 2.1 Exact Mathematical Model (Fixed Points & Relational Energy)
Frozen-weight iterative reasoning defines an autonomous input-anchored operator $h^{(r+1)} = T_\theta(h^{(r)}; x_0)$, $h^{(0)} = x_0$.
- **Banach Contraction**: If $\|T_\theta(h; x_0) - T_\theta(h'; x_0)\| \le q\|h - h'\|$ ($q < 1$), iterates converge geometrically without overthinking drift and satisfy the **zero-label a posteriori error bound** $\|h^{(r)} - h^*\| \le \frac{q}{1-q}\|h^{(r)} - h^{(r-1)}\|$.
- **Constraint Energy**: Equivalently, $T_\theta$ descends a global relational energy $\mathcal{E}(h; x_0) = \sum_i \phi(h_i, x_{0,i}) + \sum_{i,j} \psi(h_i, h_j, x_{0,i}, x_{0,j})$. Path validity (start-to-goal connectivity, degree constraints, zero wall hits) is an intrinsically **non-separable relational predicate** ($\psi \neq 0$).

### 2.2 Critical Critique of Current Track B Prototypes (`src/ruleshift/phase8/track_b/models.py`)
- **`ContractiveLoopMazeModel` — Two Hidden Dynamical Flaws**:
  1. **Unnormalized-`h` Anchor Dilution (`models.py:515-523`)**: `h_next = h + g * raw_delta` is unbounded while `x_in = RMSNorm(h + sigmoid(alpha) * x0)`, so growth in $\|h^{(r)}\|$ over OOD depths $R=12, 16$ shrinks the effective anchor weight as $O(1/\|h^{(r)}\|)$. A convex update $h^{(r+1)} = (1-g)\odot h^{(r)} + g \odot \tilde{h}$ bounds $\|h^{(r)}\|$ identically.
  2. **Premature Contraction Tax (`models.py:623`)**: Unconditionally penalizing $\text{ReLU}(\delta_r - 0.85\,\text{sg}(\delta_{r-1}))$ from $r=2$ damps active Bellman wavefronts ($0.85^{15} \approx 0.087$) on OOD-Deep mazes (`L_opt in [16..22]`).
- **`EnergyTCRMazeModel` — Representational Limit of Pointwise Unary Energy (`models.py:703-732`)**:
  - After Gate #1b stripped maze stencils, `E_theta` is a purely **pointwise unary MLP** on `(h_normed.detach(), x0, [p, 4p(1-p), tanh(z/4)])` with zero inter-token attention.
  - No unary function can verify topological connectivity ($\psi \neq 0$). Thus `E_theta` collapses to a **logit-sharpening / confidence proxy** calibrated only on $R \in [2..6]$: it yields a confounded positive `within_maze_step_spearman_rho` on improving trajectories via `4p(1-p)`, but is **blind to confident wrong paths** at $R=12, 16$ and risks selecting premature $r^* < R$ steps under OOD `h_normed` shift.
  - **Principled Alternatives**: (a) Zero-parameter **intrinsic fixed-point residual $\delta_r$ / consecutive-draft KL** for divergence-safe halting; (b) **Domain-agnostic 1-layer relational self-attention energy + primal-dual dual-variable feedback** $\lambda^{(r+1)} = [\lambda^{(r)} + \eta \nabla_h \mathcal{E}_{\text{rel}}]_+$ for genuine length-invariant constraint verification.
- **Exact Mathematics of the One-Loop Tax**:
  Under `_sample_progressive_depth` (`r_total ~ Unif{2..6}`, `k_sup ~ Unif{2..min(4, r_total)}`), step $r=1$ receives exact expected loss weight **$15\%$** (vs. $85\%$ on $r \in [2..6]$), which combined with operator-idempotence conflict creates an irreducible $R=1$ gap vs. `static_iso_param`.

### 2.3 Pre-Data Falsifiable Predictions (Track B1 vs. Incoming 3-Seed JSON)
1. **`rcot_unconstrained` Collapse**: Peaks near $R=4$ and drops sharply at $R=12, 16$ on OOD-Deep with non-decaying `step_deltas`.
2. **`contractive_loop` Clears H-B1 + Measurable One-Loop Tax**: Scales cleanly from $R=1 \to 16$ (`acc@16 - acc@1 >= +15pp`, beats `static_iso_param` by $\ge +15\text{pp}$, zero collapse `acc@16 >= acc@4`), pays a **5–20pp One-Loop Tax** at $R=1$, and shows diminishing gains at $R=12 \to 16$ due to $\gamma=0.85$ damping.
3. **Brutal Prediction on Unary `energy_tcr` (H-B2)**: `within_maze_step_spearman_rho` will look moderate ($\sim 0.3$–$0.65$) via logit-entropy confounding, **but `energy_tcr (energy_best)` will FAIL to beat `contractive_loop (final)` by `+2pp` on `3/3` seeds at $R=12, 16$** (and risks slightly underperforming `final` via premature $r^* < R$ picks).
4. **Occam's Razor Ablation**: Zero-parameter intrinsic convergence selection (`argmin_r delta_rms` or `KL`) will match or beat unary `energy_tcr (energy_best)`; only a **relational self-attention energy head** can break the confident-wrong-path barrier.

---

## Part 3 — Unified North Star Synthesis (Bi-Level Online Variational Inference)

Track A (Pillars 1 + 2) and Track B (Pillar 3) are the exact **outer and inner loops of Bi-Level Online Variational Inference** — directly formalizing `docs/01_baseline_diagnosis.md`'s fast-world-model + slow-invariant-value insight in pure domain-agnostic form:

$$\underbrace{(S_t, \mathcal{M}_t) = \mathcal{F}_{\text{Bayes}}\!\big(S_{t-1}, \mathcal{M}_{t-1};\,\psi(\ell_t),\,\text{CUSUM}_t\big)}_{\textbf{Track A (Pillars 1+2):}\;\text{Epistemic filtering over world law } w_t} \;\;\Longrightarrow\;\; \underbrace{h^*(x_0, w_t) = \lim_{r\to\infty} T_\theta^{(r)}\!\big(x_0;\,S_t,\mathcal{M}_t\big) \approx \arg\min_{h}\,\mathcal{E}_{\text{rel}}\!\big(h;\,x_0,\hat{w}_t\big)}_{\textbf{Track B (Pillar 3):}\;\text{Contractive test-time planning \& verification under } w_t}$$
