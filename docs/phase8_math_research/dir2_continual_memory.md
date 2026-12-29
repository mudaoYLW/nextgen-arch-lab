# Direction 2 Deep Derivation & Falsification Appendix: Non-Reset Continual Memory, Even-Parity Probes & Positive Forward Transfer

> **Parent Blueprint**: [`docs/28_phase8_pure_math_blueprint.md`](../28_phase8_pure_math_blueprint.md)  
> **Blackboard Foundation**: [`docs/23_phase8_math_blackboard.md`](../23_phase8_math_blackboard.md) Part 1 (Pillar 2) | **CPU Verification**: [`scripts/phase8/math_verify/verify_dir2_math.py`](../../scripts/phase8/math_verify/verify_dir2_math.py) (`9/10 PASS + 1 [MATH-FAIL] Caught & Fixed`, `2.468s`)  
> **Disposition**: **3 Full Proposals SURVIVE (v2+ Locked) + 1 Salvaged & Fixed Probe** (`DF-SDN v2+`, `OAB-MetaMem v2`, `IT-SBRM v2` $\to$ unified `SBRM-PEBF-CSTE`, plus Even-Parity $C_{t,m}$ probe) | **3 PERMANENTLY KILLED** (`H-MetaTTT`, `DECO`, standalone Track-A `SCRM`).

---

## 0. Four Fundamental Obstructions to Non-Reset Continual Learning

1. **The BOCPD-vs-BWT Paradox**: Pure change-point reset ($P(w_t \mid r_t=0) = \pi_0$) solves Exam 1 silent flips but destroys Exam 2 non-reset Backward Transfer (BWT). Conversely, monolithic fast matrices (`GDN`, `TTT-Linear`) suffer both the Eckart–Young / Welch interference floor $\frac{(N_{\text{tot}} - d)_+}{N_{\text{tot}}}$ (`50%` MSE on Exam 2 `32 > 16`) and destructive erasure on overlapping entities (`~33%` entity reuse across $W_0..W_3$).
2. **Proposition 1.1 (LTI Context-Trace Impossibility — `CE-2a`)**: *For any scalar LTI filter $c_t = \rho c_{t-1} + (1 - \rho)u_t$ ($\rho \in (0, 1)$), achieving both distractor retention $\rho^{L_{\text{dist}}} \ge 1 - \epsilon$ over $L_{\text{dist}}$ distractors and world-transition purity $\rho^{\Delta_{\text{wake}}} \le \epsilon$ within $\Delta_{\text{wake}}$ tokens is feasible iff $\frac{L_{\text{dist}}}{\Delta_{\text{wake}}} \le \frac{|\log(1-\epsilon)|}{|\log \epsilon|}$. For every $\epsilon \in (0, \frac{1}{2})$ and ANY $L_{\text{dist}} \ge \Delta_{\text{wake}}$ (e.g., $\epsilon=0.2 \implies L/\Delta \le 0.139$), the feasible set for $\rho$ is **strictly empty**.*
   *Proof*: Rearranging $(1-\epsilon)^{1/L_{\text{dist}}} \le \rho \le \epsilon^{1/\Delta_{\text{wake}}}$ and negating negative logs gives $\frac{|\log(1-\epsilon)|}{L_{\text{dist}}} \ge \frac{|\log\epsilon|}{\Delta_{\text{wake}}}$, contradicting $L_{\text{dist}} \ge \Delta_{\text{wake}}$ whenever $\epsilon < \frac{1}{2}$. $\square$
3. **The Re-Grounding Nullity Trap (`ContinualRuleShift` Exam 3)**: When entities $E_m \subset \{0,\dots,V-1\}$ are resampled uniformly per world with random role permutations, any coordinate-space meta-average of token-to-token maps vanishes identically: $\mathbb{E}[W_m] = 0$ and $\operatorname{Cov}(W_m) \propto I_d$. Genuine FWT requires an **$O(d)$-equivariant (coordinate-free) structural meta-state**.
4. **Lemma (i.i.d.-Training Meta-Collapse Trap)**: Because multi-world training episodes draw rule families i.i.d., $I(W_k; W_{<k}) = 0$ under $\mathcal{P}_{\text{train}}$, so any unconstrained learnable cross-world trust gate $\tau_\theta \in [0, 1]$ has unique Bayes optimum $\tau_\theta^* = 0$ unless structurally lower-bounded.

---

## 1. Shared Information-Time Sticky HMM Controller (Repairs S1–S3 & Lock L3)

Shared across both **`DF-SDN v2+`** (Dense Iso-State) and **`IT-SBRM v2` / `SBRM-PEBF-CSTE`** (Super-Rank Episodic), maintaining $R$ regimes (`R=4` at Track A) in FP32 (`R(d_ctx + 4) = 80` floats/layer: log-posterior $\ell_t \in \mathbb{R}^R$, unnormalized vMF prototype sums $\bar{\mu} \in \mathbb{R}^{R \times d_{\text{ctx}}}$, occupancies $n \in \mathbb{R}_{\ge 0}^R$, information-time LRU recency $a \in [0, 1]^R$, and per-regime conflict CUSUM $F \in [0, F_{\max}]^R$).

### 1.1 Context-Invariant Entity Keys & Leaky-STE Deadzoned Salience (Repair S3)
Entity projections remain 100% context-invariant (no `ctx_trace` pollution). Context direction $c_t = \operatorname{norm}_2(W_c u_t) \in \mathbb{S}^{d_{\text{ctx}}-1}$ is gated by a deadzoned salience gate with **training-only `1e-2` STE leak** (forward value bit-identical in train/eval/streaming, exact `0` on distractors at eval, zero dead-zone trapping of unseen `EVAL_CTX_POOL`):
$$\tilde{s}_t = \frac{[\sigma(w_s^\top u_t + b_s) - \tau_s]_+}{1 - \tau_s} + \mathbb{I}(\text{train}) \cdot 10^{-2}\big(\sigma(w_s^\top u_t + b_s) - \operatorname{sg}(\sigma(w_s^\top u_t + b_s))\big) \quad (\tau_s = 0.25,\; b_s^{\text{init}} = 0.0)$$
At chunk start $t_0$: $\omega_m = \frac{n_m}{n_m + n_0}$ ($n_0 = 0.25$: $\omega_1 = 0.941$ at $n_1=4$, $0.985$ at $n_1=16$), $\mu_m = \frac{\bar{\mu}_m}{\|\bar{\mu}_m\|_2 + 10^{-6}}$. Stick-breaking vacant + information-time LRU overflow prior $b_m = v_m \prod_{j<m}(1-v_j) + \big(\prod_{j=1}^R(1-v_j)\big)\operatorname{softmax}_m(-\tau_{\text{age}} a_m)$ ($v_m = (1-10^{-3})e^{-\eta_n n_m}$, $q_k^{\text{birth}}(m) \propto b_m \mathbb{I}(m \neq k)$) breaks $S_R$ symmetry at Token 0 with `0` aux losses.

### 1.2 Emissions & Decoupled Token-0 Transition Matrix (Repair S1)
With per-regime predictive familiarity $\alpha_{t,m} \in [0, 1)$ and scale-invariant residual $z_{t,m} \in [0, 2]$, the $\varepsilon$-contaminated Bayes LLR and penalty-only context emission ($\le 0$, never fighting same-`ctx_0` silent flips!) are:
$$\ell_{t,m}^{\text{pred}} = \alpha_{t,m}\log\!\Big((1-\varepsilon_{\text{pred}})\exp\!\big(\kappa_0 - \tfrac{z_{t,m}^2}{2\sigma_z^2}\big) + \varepsilon_{\text{pred}}\Big), \qquad \ell_{t,m}^{\text{ctx-pen}} = \tilde{s}_t \log\!\Big(1 - \omega_m(1-\varepsilon_c) + \omega_m(1-\varepsilon_c)\exp\!\big(-\kappa_{\text{pen}}[1 - \langle c_t, \mu_m\rangle - \tau_{\text{nov}}]_+\big)\Big)$$
with $\varepsilon_{\text{pred}}=0.20, \kappa_0=2.08, \sigma_z=0.35$, **$\varepsilon_c = 0.01, \kappa_{\text{pen}} = 10, \tau_{\text{nov}} = 0.45$**, and $\ell^{\text{emit}}_{t,m} = \ell^{\text{pred}}_{t,m} + \ell^{\text{ctx-pen}}_{t,m}$.

Row $k$ of the state-dependent transition matrix $A_t \in \mathbb{R}^{R \times R}$ (linear in $\tilde{\pi}_{t-1}$, enabling exact $\lceil\log_2 C\rceil$ parallel log-semiring scan!) decouples three hazards ($d_{t,k}^{\text{ctx}} = \tilde{s}_t \omega_k (1 - \langle c_t, \mu_k\rangle)$):
1. **Archived Wake-Up**: $h^{\text{wake}}_{t,k} = h_{\text{wake}}\tanh(\gamma_w[d^{\text{ctx}}_{t,k} m^*_{t,-k} - \tau_w]_+)$ ($h_{\text{wake}}=0.96$) toward $q^{\text{wake}}_{t,k}(m) = \operatorname{softmax}_{m\neq k}(\log(\omega_m+10^{-6}) + \kappa_c\langle c_t, \mu_m\rangle)$.
2. **Context-Novelty Birth (Fixes Transition-0 Bleed)**: $h^{\text{ctx-birth}}_{t,k} = h_{\max}^{\text{ctx}}\tanh(\gamma_b[d^{\text{ctx}}_{t,k} - \tau_b]_+)$ ($h_{\max}^{\text{ctx}}=0.25, \tau_b=0.35, \gamma_b=6.0$) toward vacant/LRU $q_k^{\text{birth}}$.
3. **Silent Archived-World Revisit (NEVER Spawns Vacant Slots $\implies$ Zero Prototype Cloning!)**: $h^{\text{pred-rev}}_{t,k} = h_{\max}^{\text{pred}}(1 - e^{-\gamma_s \bar{\alpha}_{t,k}})$ ($h_{\max}^{\text{pred}}=0.05 \implies B_{\text{pred}}=2.94$ nats) strictly toward occupied archived regimes $q_k^{\text{arch}}(m) \propto \mathbb{I}(m \neq k)\omega_m$.

Running the max-shifted $\lceil\log_2 C\rceil$ log-semiring parallel scan $\tilde{\ell}_t = (\log M_t \otimes \dots \otimes \log M_{t_0}) \otimes \ell_{t_0-1}$ (where $(\log M_t)_{m,k} = \ell^{\text{emit}}_{t,m} + \log A_{t,k\to m}$ with exact `-1e9` masking; Baum–Welch backward Jacobian $\gamma_t(k \mid m) \in [0, 1]$, explosion-free!) yields:
$$\pi_t^{\text{read}} = \operatorname{softmax}(\ell_t), \qquad \pi_t^{\text{write}} = \operatorname{entmax}_{1.5}(\ell_t / \tau_\pi) \quad (\tau_\pi = 0.75 \implies \text{exact } 0 \text{ whenever } \max_j \ell_{t,j} - \ell_{t,m} \ge 1.50)$$

- **Exact Token-0 Proof on `W0 -> W1` (`ctx_1`)**: At $n_1=16$ ($\omega_1=0.985$), $h^{\text{ctx-birth}}_{0,1} = 0.250 \implies B_{\text{ctx}} = 1.10$ nats while $\ell^{\text{ctx-pen}}_{0,1} = -3.55$ nats, giving Token-0 log-odds $\Lambda_0 = +2.45 > 2\tau_\pi = 1.50$ (and $\Lambda_0 = +1.53 > 1.50$ even at $n_1=4$), forcing $\pi^{\text{write}}_{0,1} \equiv \mathbf{0.000}$ *before* Transition 0 of $W_1$ is written!
- **Bit-Exact Distractor Invariance (`CE-2a`)**: On any distractor ($\tilde{s}_t = 0, \bar{\alpha}_{t,m} = 0$), all hazards vanish identically $\implies A_t = I_R, \ell^{\text{emit}}_t = \mathbf{0} \implies M_t = I_R$, leaving $\ell_{t+L} = \ell_t$ bit-for-bit across arbitrary $L \to \infty$ (`verify_dir2_math.py`: `err = 0.0` at `L=128`).

### 1.3 Vectorized Edge-Triggered In-Place Flush & Mandatory Lindley `.clamp(min=0.0)` Fix (Repair S2 + Lock L3)

> [!CAUTION]
> **Lock L3 (Critical Bug Caught in `#55` Repair S2 & Verified in `verify_dir2_math.py`)**: `#55` wrote $F_{t,m} = \max(F_{t_0-1,m} + P_{t,m},\, P_{t,m} - \min_{t_0 \le s \le t} P_{s-1,m})$, omitting $u=t$ (i.e. `0.0`). On a clean confirmation ($\delta_{t_0} = -1.89, F_{t_0-1}=0$), `#55` produced **`-1.89` negative debt**, delaying silent-flip detection across chunks by 5+ steps!

**Locked Exact Lindley Page's CUSUM Identity** ($P_{t,m} = \sum_{s=t_0}^t \delta_{s,m}^F$, $P_{t_0-1,m} = 0$, 2 vectorized ops, zero Python loops):
$$F_{t,m} = \max\!\Big(\mathbf{0},\;\; F_{t_0-1,m} + P_{t,m},\;\; P_{t,m} - \min_{t_0 \le s \le t} P_{s-1,m}\Big) \quad \Big(\text{exact equivalence to } F_t = \max(0, F_{t-1} + \delta_t^F)\Big)$$
verified to `max_err = 1.07e-14` over 600 mixed-sign steps in `verify_dir2_math.py`. Build the edge-triggered flush envelope via `torch.cummax` + `diff` ($h_{\text{flip}} = 2.60, \gamma_{\text{fl}} = 6.0, \eta_{\text{fl}} = 6.0$):
$$E_{t,m} = \max_{t_0 \le s \le t}\sigma\!\big(\gamma_{\text{fl}}(F_{s,m} - h_{\text{flip}})\big) \in [0, 1], \qquad \Delta E_{t,m} = E_{t,m} - E_{t-1,m} \ge 0 \quad (E_{t_0-1,m} = 0)$$
with chunk-end self-reset $F_{c,m} = (1 - E_{t_1-1,m})\min(F_{\max}, F_{t_1-1,m})$. On a same-`ctx_0` silent flip (single OR double flip), $r_1$ retains `ctx_0` in-place (`cloned_occ = 0.0`), conflict #2 spikes $\Delta E_{t^*, 1} \approx 0.97$ strictly at $t^*$ (zero self-amnesia on $t > t^*$, zero touch to dormant regimes), while a single 20% glitch stops at $F_1 = 1.60 < 2.60$ ($E \approx 0.002$).

---

## 2. Salvaged Even-Parity Delta-Probe $C_{t,m}$ (Lock L2 — The `[MATH-FAIL]` Discovery)

### 2.1 Why `DF-SDN` v1's Spherical Null-Calibration Was Refuted
`DF-SDN` v1 (`#17` Prop 2.2) assumed $\|S_m\|_2 \le 1$ to bound $\operatorname{Var}(\|S_m k\|_2^2) \le \frac{2\mu_{\text{null}}(1-\mu_{\text{null}})_+}{d+2}$. Red-team falsified this directly on Track A's own TRAIN family `hub_bijection`: two orthogonal keys $k_1=e_1, k_2=e_2 \mapsto \tilde{v}=e_1$ ($\alpha=\beta=1$) yield $S_2 = e_1(e_1+e_2)^\top$ with $\|S_2\|_2 = \sqrt{2} > 1$ and $\|S_2^\top S_2\|_F^2 = 4 > \|S_2\|_F^2 = 2$. Once $\mu_{\text{null},m} \ge 1$, $(1-\mu_{\text{null},m})_+ = 0$ collapses $\sigma^{\text{ub}}_{\text{null}} \to 0.01$ while true variance is $O(1)$, exploding $z^{\text{fam}}$ on unseen distractors.

### 2.2 Theorem 2A.1(1) — Unconditional Frobenius Bound Under Dormant Freeze
Replace Prop 2.2 with a $v_t$-independent per-regime probe $C_{t,g,m} \in \mathbb{R}^{d_p \times d}$ ($d_p = 4$ at $d=16$, $d_p = 8$ at $d=64$; $C_{0,g,m} = 0$) updated inside `DF-SDN v2`'s **single augmented rectangular WY pass** on $[v_t;\, \tilde{u}_t] \in \mathbb{R}^{d+d_p}$ with clamped $\tilde{\alpha}_t \in (0, a_{\max}]$ ($a_{\max} = 0.995$), $\tilde{\beta}_t \in (0, 1]$, $\alpha_{t,m} = \tilde{\alpha}_t^{\pi_{t,m}}$, $\beta_{t,m} = \pi_{t,m} w^{\text{irls}}_{t,m} \tilde{\beta}_t \in [0, \pi_{t,m}]$, and unit tag $\tilde{u}_t \in \mathbb{S}^{d_p - 1}$:
$$C_{t,g,m} = \alpha_{t,m}\, C_{t-1,g,m}(I_d - \beta_{t,m} k_t k_t^\top) + \beta_{t,m}\, \tilde{u}_t k_t^\top$$
*Exact Convexity + Bernoulli Proof*: Decomposing $C_{t,g,m} = \alpha_{t,m} C_{t-1}(I_d - k_t k_t^\top) + [(1-\beta_{t,m})(\alpha_{t,m} C_{t-1} k_t) + \beta_{t,m}\tilde{u}_t] k_t^\top$ yields orthogonal row spaces. By Pythagoras and convexity of $\|\cdot\|_2^2$ on weights $(1-\beta_{t,m}) + \beta_{t,m} \equiv 1$ ($\|\tilde{u}_t\|_2=1$):
$$\|C_{t,g,m}\|_F^2 \le \alpha_{t,m}^2\|C_{t-1,g,m}\|_F^2 + \beta_{t,m} \le a_{\max}^{2\pi}\|C_{t-1,g,m}\|_F^2 + \pi$$
Since $\pi \mapsto (a_{\max}^2)^\pi$ is convex on $[0, 1]$, $a_{\max}^{2\pi} \le 1 - \pi(1 - a_{\max}^2)$. By induction from $C_{0,g,m} = 0$:
$$\|C_{t,g,m}\|_F^2 \le \big(1 - \pi(1 - a_{\max}^2)\big)(1 - a_{\max}^2)^{-1} + \pi = (1 - a_{\max}^2)^{-1} \qquad \forall t \ge 0,\; \forall \pi \in [0, 1]$$
At $a_{\max} = 0.995$, $\|C_{t,g,m}\|_F \le \mathbf{10.0125}$ unconditionally (immune to `hub_bijection` and adversarial collinear keys; bit-exact freeze $C_t \equiv C_{t-1}$ when $\pi = 0$). $\square$

### 2.3 The Critical `#71` `[MATH-FAIL]` & Verified Even-Parity Hash Fix (Lock L2)

> [!WARNING]
> **Critical CPU Discovery (`verify_dir2_math.py`)**: Both `#55`'s linear tag $\operatorname{norm}_2(W_{\text{tag}}[k_t, c_t])$ **AND** `#52`'s literal nonlinear tag $\tilde{u}_t = \operatorname{norm}_2(\operatorname{Center}(\operatorname{SiLU}(P_{\text{tag}}\,\operatorname{sg}(k_t))))$ **FAILED** the required $\ge +2.5\sigma$ written-vs-unseen familiarity separation:
> - `#55` linear tag (`d=16, N_m=8, d_p=4`): `written=1.000`, `unseen=+0.458 ± 0.307` $\implies$ **`z = +1.77σ`** (`FAIL`).
> - `#52` literal `SiLU(gain=1)` (`d=16, N_m=8, d_p=4`): `written=1.000`, `unseen=+0.425 ± 0.355` $\implies$ **`z = +1.62σ`** (**`[MATH-FAIL]`**, even worse than linear!).
> - `#52` high-gain `SiLU(8 * P_tag k)`: `unseen=+0.320 ± 0.378` $\implies$ **`z = +1.80σ`** (`FAIL`).
> - `#52` literal `SiLU` at `d=64, N_m=32, d_p=8`: `unseen=+0.470` $\implies$ **`z = +2.26σ`** (vs claimed `+4.00σ`, `FAIL`).

**Mathematical Root Cause**: $\operatorname{SiLU}(x) = \frac{1}{2}x + \frac{1}{4}x^2 + O(x^4)$ has a $>95\%$ **odd linear Hermite-1 component** at $\operatorname{std}(P_{\text{tag}} k) = 1/\sqrt{d}$ (even $\operatorname{ReLU}$ has $50\%$ variance in its linear Hermite-1 mode!). Consequently, $C_m = \sum_{i=1}^{N_m} \tilde{u}(k_i) k_i^\top$ still approximates a nonzero linear map $\mathbb{E}[\tilde{u}(k) k^\top] \neq \mathbf{0}$ that interpolates onto *unseen* keys $k_{\text{new}}$, while `Center` over $d_p = 4$ collapses effective rank $4 \to 3$.

**Exact Even-Parity Symmetry Theorem & Locked Replacement (0 Extra Live State)**:
Require strictly **even parity** $\tilde{u}(-k) \equiv +\tilde{u}(k)$ on $\mathbb{S}^{d-1}$. By symmetry under $k \mapsto -k$, the Hermite-1 linear cross-covariance vanishes **identically**:
$$\mathbb{E}_{k \sim \operatorname{Unif}(\mathbb{S}^{d-1})}\!\big[\tilde{u}(k)\, k^\top\big] = \mathbb{E}\!\big[\tilde{u}(-k)(-k)^\top\big] = -\mathbb{E}\!\big[\tilde{u}(k)\, k^\top\big] \;\Longrightarrow\; \mathbb{E}\!\big[\tilde{u}(k)\, k^\top\big] \equiv \mathbf{0}$$
Eliminating the linear mean restores exact theoretical separation $z = \sqrt{d \cdot d_p / N_m}$ (`+2.83σ` at `d=16, N_m=8, d_p=4`; `+4.00σ` at `d=64, N_m=32, d_p=8`). Two verified drop-in replacements pass cleanly in `verify_dir2_math.py`:
- **Primary Lock (Fix-B — 0 Extra Params vs `#52`)**: Frozen semi-orthogonal $P_{\text{tag}} \in \mathbb{R}^{d_p \times d}$, zero odd phase:
  $$\boxed{\tilde{u}_t = \operatorname{norm}_2\!\Big(\cos\!\big(3\sqrt{d}\, P_{\text{tag}}\,\operatorname{sg}(k_t)\big)\Big) \in \mathbb{S}^{d_p - 1}}$$
  Measured: `d=16`: `unseen=+0.008 ± 0.354`, **`z = +2.80σ`**; `d=64`: `unseen=+0.003`, **`z = +3.99σ`**.
- **Polynomial Alternative (Fix-A — Zero Trig)**: Frozen semi-orthogonal $[P_1; P_2] \in \mathbb{R}^{2 d_p \times d}$:
  $$\tilde{u}_t = \operatorname{norm}_2\!\Big(\big(P_1\,\operatorname{sg}(k_t)\big) \odot \big(P_2\,\operatorname{sg}(k_t)\big)\Big) \in \mathbb{S}^{d_p - 1}$$
  Measured: `d=16`: `unseen=-0.001 ± 0.371`, **`z = +2.70σ`**; `d=64`: `unseen=-0.003`, **`z = +3.90σ`**.

Chunk-start familiarity readout ($O(C R d_p d)$):
$$s_{t,m}^{\text{fam}} = \frac{1}{G}\sum_{g=1}^G \tilde{u}_t^\top \big(\operatorname{sg}(C_{t_0, g, m})\,\operatorname{sg}(k_t)\big), \qquad \alpha_{t,m} = \frac{\|\operatorname{sg}(C_{t_0, m})\|_F^2}{\|\operatorname{sg}(C_{t_0, m})\|_F^2 + \lambda_0}\,\sigma\!\big(\gamma_\alpha(s_{t,m}^{\text{fam}} - \tau_{\text{fam}})\big)\, g_t^{\text{obs}}$$
with $\tau_{\text{fam}}=0.50, \gamma_\alpha=6.0, \lambda_0=0.25$. **Bonus Simplification**: Because $C_{t,g,m}$ is completely independent of $v_t$, `DF-SDN v2+` **drops the obsolete unit-norm constraint on $v_t$** (using scale-invariant RMS $z_{t,m}$ as in DIR1), restoring unconstrained readout norms and native `ATCD-Head` compatibility!

---

## 3. `DF-SDN v2+` — Iso-State Multi-World Backbone & Impossibility of Merging $\Sigma_t$

*(Flagship #1 — Tier 1 Iso-State Dense Multi-World Backbone, `1,376` floats/layer base `< 1,600` `gdn_exact`, `0` auxiliary losses.)*

### 3.1 Locked Equations & Grouped Readout
1. **1-to-1 Grouped Readout (Fixes `#17`'s Hidden $O(T H^2 d^2)$ Blowup)**: Partition the $H$ fast matrices into $G$ groups $\times R$ regimes ($G \cdot R = H$; Track A: $G=1, R=4, d=16$; large scale $H=16$: $G=4, R=4, d=64$). Each group projects one query $q_{t,g} = \operatorname{norm}_2(W_{q,g} u_t) \in \mathbb{S}^{d-1}$, reads 1-to-1 inside its $R$ regime WY passes ($Y_{t,g,m}^{\text{wy}} = S_{t-1,g,m} q_{t,g}$), mixes $y_{t,g} = \sum_{m=1}^R \pi_{t,m}^{\text{read}} Y_{t,g,m}^{\text{wy}}$, and lifts to $D$ dims via `W_up`: $\operatorname{out}_t = W_o((W_{\text{up}}\operatorname{RMSNorm}(y_{t,1..G})) \odot \operatorname{SiLU}(W_g u_t))$. WY update + readout costs **`1.25×` `gdn_exact`** at Track A ($d_p/d = 4/16$) and **`1.06×`** at $d=64$ (zero $H^2$ blowup!).
2. **Dormant-Frozen Rectangular WY + Edge Flush + Lock L3 `CE-1b` Guard**:
   With $\tilde{\beta}_t = \sigma(w_\beta^\top u_t + b_\beta) \in (0, 1]$, $\tilde{\alpha}_t = a_{\max}\sigma(w_\alpha^\top u_t + b_\alpha) \in (0, 0.995]$, and `#70`'s `16`-float detached active-regime conflicting-key trace $\bar{k}_{\text{conf}} \in \mathbb{R}^d$ (reset via $\gamma_c^{\text{reg}}$ on regime switch/flush) supplying $d_t^{\text{dist}}$ into $\delta_{t,m}^F = \pi_{t,m}^{\text{write}}\, d_t^{\text{dist}}(-\ell_{t,m}^{\text{pred}})$ (closing `CE-1b` single-key false flush!):
   $$\log\alpha_{t,m} = \pi_{t,m}^{\text{write}}\log\tilde{\alpha}_t - \eta_{\text{fl}}\Delta E_{t,m}, \qquad \beta_{t,m} = \pi_{t,m}^{\text{write}}\!\left[(1 - \alpha_{t,m}) + \alpha_{t,m}\frac{c_H}{\sqrt{c_H^2 + z_{t,m}^2}}\right]\tilde{\beta}_t$$
   updating $\widetilde{S}_{t,g,m} = [S_{t,g,m};\, C_{t,g,m}] \in \mathbb{R}^{(d+d_p)\times d}$ in one native `_wy_chunkwise` pass on $[v_t;\, \tilde{u}_t]$ (optional `0`-state `torch.no_grad()` Pass-1 WY solve on $[S_{t_0}; C_{t_0}]$ recommended at $C=32$ to close intra-chunk `CE-1c` blindness).

### 3.2 Theorems & Exact Iso-State Accounting
- **Theorem 2.1 ($R\times$ Multi-World Welch Breakthrough & Bit-Exact Dormant Freeze)**: While any un-routed $H$-head linear state ($H d^2$ floats) suffers Eckart–Young/Welch MSE $\ge \frac{(N_{\text{tot}}-d)_+}{N_{\text{tot}}}$ (`>= 50%` on Exam 2 `32 > 16`), `DF-SDN v2+` freezes every dormant regime bit-for-bit ($\pi_{t,m}^{\text{write}} \equiv 0 \implies \alpha_{t,m} \equiv 1, \beta_{t,m} \equiv 0 \implies \|S_{t+L,m} - S_{t,m}\|_F \equiv 0$) and isolates each world's $N_m$ bindings, dropping the Welch floor to $\frac{(N_m - d)_+}{N_m} = \mathbf{0.00}$ up to $N_{\text{tot}} \le R d = 64$ at identical $H d^2$ matrix budget. $\square$
- **Proposition 2.3 (1st-Sighting 20% Corruption Recovery)**: At $c_H = 0.8$ ($w(z_{\text{orth}}) = 0.492$), a confirmed binding hit by 1 glitch stays $\ge 0.754 v^* + 0.246 v_{\text{bad}}$, while a 1st-sighting corrupted binding has strictly positive Robbins–Monro drift $(1-\varepsilon)w(z_{\text{orth}}) - \varepsilon = 0.394 - 0.200 = \mathbf{+0.194 > 0}$ back toward $v^*$. $\square$
- **Exact Live State Floats (Track A `G=1, R=4, d=16, d_p=4, d_ctx=16`)**:
  - `DF-SDN v2` core ($S_m$: `1,024` + $C_m$: `256` + HMM incl. $F_m$: `80`) = **`1,360`**;
  - `+` active-regime $\bar{k}_{\text{conf}}$ (`16`) = **`1,376` floats/layer (`-14.0%` vs `gdn_exact` `1,600`)**.
- **15-Min GPU Kill Criterion (Stage 1 Base, `3/3` seeds)**: **KILL `DF-SDN v2+`** if Iso-State Exam 2 `W0_after` fails to beat BOTH `gdn_hybrid` and `ttt_linear_hybrid` by `>= +20pp` (or `BWT < -8pp`), OR `Exam 2-Distractor (L=128)` drops `> 5pp`, OR Exam 1/4 trails `ttt_linear_hybrid` by `> 5pp`, OR active regime entropy collapses `< 1.0` nat, OR step time exceeds `1.6× gdn_hybrid`.

### 3.3 Formal Proof: Why `BayesDelta-SR v2`'s $\Sigma_t$ Cannot Merge Into `DF-SDN v2` Under Iso-State
Combining `BayesDelta-SR v2`'s directional precision $\Sigma_t$ ([DIR1 §1](dir1_surprise_revision.md#1-bayesdelta-sr-v2--iso-state-two-pass-robust-kalman-delta-filter)) with `DF-SDN v2`'s $R=4$ dormant-frozen regimes collides both budget-wise and algebraically:
1. **Per-Regime $\Sigma_{t,m} \in \mathbb{S}_+^{d\times d}$ Violates Iso-State**: Adding $R d^2 = 1,024$ floats inflates live state to **`2,384` floats/layer (`+49.0%` over `1,600`)** — still `2,128` (`+33.0%`) even deleting $C_{t,m}$. Reducing $R: 4 \to 2$ breaks Exam 2's 4-world non-reset BWT ($4 > R$ forces LRU eviction of $W_0$).
2. **One Shared Global $\Sigma_t$ (`+256` floats) Breaks Exam 2 Overlapping Entities**: Suppose $W_0$ ($r_1$) confirms key $k_a$ ($n_{k_a} = k_a^\top \Sigma_t k_a = 3.0$), then $W_1$ ($r_2$, $S_{0,2} = 0$) reuses $k_a$ (33–100% overlap):
   - *Without switch-flush*: $r_2$ sees $n_{k_a} = 3.0$ on an **unseen** binding, collapsing 1-shot Kalman gain $\beta^*: 0.67 \to 0.20$ (1-shot paralysis!) and falsely setting $\alpha^{\text{conf}} = 0.75$.
   - *With switch-flush*: Returning to $W_0$ (`[ctx_0, x]`) sees $n_{k_a} = 0$, destroying revisit noise protection.
3. **$C_{t,m}$ Cannot Emulate Unbounded $n_k$**: $C_{t,m}$ saturates at $s^{\text{fam}} = 1.0$ on 1 write ($\beta = 1$); damping $\beta_{\text{probe}}$ to track count $n_k$ halves written-vs-unseen separation (`+2.80σ -> +1.40σ`), breaking Sticky HMM familiarity.

Therefore, `DF-SDN v2+` (Operating Point 2A) and `BayesDelta-SR v2` (Operating Point 2B) stay **strictly separate** on the shared WY-DeltaNet codebase and race head-to-head on GPU.

---

## 4. `OAB-MetaMem v2` — Modular Exam-3 FWT Toggle (Lock L4)

*(Modular plug-in atop `DF-SDN v2+` solving Exam 3's Re-Grounding Nullity Trap with `0` auxiliary losses; deleted standalone wrapper/archive completely.)*

### 4.1 Locked Equations (Including `#59` `Phi_last` `2×` FLOP Cut)

1. **Canonical Endomorphism Space & Transition-Boundary Gate (Fixes `ctx` Hub Pollution)**:
   Per group $g$, project $z_t = \operatorname{norm}_2(W_Z^{(g)} u_t) \in \mathbb{S}^{d-1}$, setting $q_t = v_t = z_t$ and $k_t = z_{t-1}$ (carrying `z_last` + `s_last`, `d + 1 = 17` floats). Couple a learned transition gate $g_t^{\text{tr}} = \sigma(w_{\text{tr}}^\top u_t + b_{\text{tr}})$ with `DF-SDN v2+`'s context salience $\tilde{s}_t$:
   $$\beta_t^{\text{tr}} = \big(1 - \operatorname{sg}(\tilde{s}_t)\big)\big(1 - \operatorname{sg}(\tilde{s}_{t-1})\big)\, g_t^{\text{tr}}\,\tilde{\beta}_t \in (0, 1], \qquad \beta_{t,m} = \pi_{t,m}^{\text{write}}\, w_{t,m}^{\text{irls}}\,\beta_t^{\text{tr}}$$
   Suppresses both `y -> ctx` and `ctx -> x` hub edges when $\tilde{s}(\text{ctx}) \to 1$, while Step-0 $(1-0.333)^2 \cdot 0.5 = 0.222 > 0$ stays strictly alive.
   - *Why `OAB-MetaMem v2` MUST Stay a Toggle*: Its endomorphic constraint ($q_t = v_t = z_t, k_t = z_{t-1}$) is ideal for relational `ContinualRuleShift`, but bottlenecks general bipartite KV tasks (`A1.1` `[cue1, cue2, k, v]` or separator tokens) where distinct $(W_Q, W_K, W_V)$ outperform.
2. **Degree-$\le 2$ $O(d)$-Equivariant WY-Krylov Basis & Lock L4 `Phi_last` `2×` FLOP Cut**:
   Using `DF-SDN v2+`'s per-regime WY factor $\Delta_{c,m}$, evaluate the complete degree-$\le 2$ Weyl/Procesi *-algebra basis $u_{1..6} = \{M q, M^\top q, M^2 q, (M^\top)^2 q, M M^\top q, M^\top M q\}$ **ONCE per chunk via 6 `tril(0)` forward/adjoint passes** (`12 T H (d^2 + Cd)` FLOPs — **2× cheaper** than `#54`'s duplicate `tril(0)` + `tril(-1)` `24 T H (d^2 + Cd)`!), radially soft-clipped ($\tau = 2.0$) into $\tilde{\phi}_{1..6,t,m}^{\text{rd}}$ and residualized $\bar{\Phi}_{t,m}^{\text{rd}} = (1 - \alpha_{t,m}^{\text{dir}})[\tilde{\phi}_{2..6,t,m}^{\text{rd}}]$ ($\alpha^{\text{dir}} = \|u_1\|_2^2 / (\|u_1\|_2^2 + \lambda_{\text{dir}})$). Because $k_t = z_{t-1} = q_{t-1}$, shifting `tril(0)` right by 1 token via `Phi_last` (`+6d = 96` floats) recovers the exact strictly-prior scoring basis $(\tilde{\phi}_{1,t,m}^{\text{pre}}, \bar{\Phi}_{t,m}^{\text{pre}})$ at `1.19e-7` parity vs `tril(-1)` (`2.98e-7` vs sequential $M_{t-1} k_t$)!
3. **Detached-$\bar{\Phi}$ Pooled RLS, Unrolled 25-Op FP32 Cholesky & Chunk-Batched Prediction-Space BMA**:
   Aggregating $\tilde{\phi}_{1,t}^{\text{pre}}, \bar{\Phi}_t^{\text{pre}}$ via $\pi_{t,m}^{\text{write}}$ with causal residual $r_t = \operatorname{sg}(v_t - \tilde{\phi}_{1,t}^{\text{pre}})$ and **oblivious ($\omega^{\text{base}}$-only)** Huber weight $w_t^{\text{rob}} = c_H / \max(c_H, \|v_t - \hat{v}_t^{\text{clip,pre}}(\omega_{c-1}^{\text{base}})\|_2)$ ($\mu_t \in [0, 1] \implies \mu_{\max} \equiv 1$):
   $$\widehat{G}_c = \sum_{t\in c} \mu_t \operatorname{sg}(\bar{\Phi}_t^{\text{pre}})^\top \operatorname{sg}(\bar{\Phi}_t^{\text{pre}}), \qquad \widehat{b}_c = \sum_{t\in c} \mu_t \operatorname{sg}(\bar{\Phi}_t^{\text{pre}})^\top r_t$$
   Detaching $\bar{\Phi}_t^{\text{pre}}$ inside $(H, b)$ eliminates 4th-order $M_t^2 \to W_Z$ spikes. Maintain trace-capped cross-world prior ($H_{\max} = 10.0$, $\gamma_{\text{meta}} \in [0.95, 0.999]$ never flushed!) and active-regime local posterior reset by $\gamma_c^{\text{reg}} = \operatorname{sg}(\langle \bar{\pi}_{c-1}^{\text{read}}, \bar{\pi}_c^{\text{read}}\rangle(1 - p_c^{\text{flush}}))$ with **$p_c^{\text{flush}} = E_{t_1-1, m^*}$ wired directly from Repair S2**! Solve the stacked `[2B, G, 5, 5]` SPD systems ($A^{\text{base}} = H^{\text{loc}} + \lambda_0 I_5$, $A^{\text{meta}} = H^{\text{loc}} + \rho_{\text{prior}} H^{\text{meta}} + \lambda_0 I_5$, $\lambda_0 \in [0.25, 4.0], \rho_{\text{prior}} \in [0.25, 1.0], \kappa \le 41$) via an **unrolled 25-op FP32 Cholesky** (zero cuSOLVER calls, `rel_err = 3.35e-7`, FP64 `gradcheck=True`).
   Compute chunk-batched BMA gate with **exact block-Hessian exp-concave temperature** ($B = 1.5$):
   $$\kappa_{\text{eb}} = \frac{\sigma(\ell_\kappa)}{2 C \mu_{\max}(B+1)^2} \in \Big(0,\, \frac{1}{2C(B+1)^2}\Big] \;\;(\le 0.01 \text{ at } C=8), \qquad b_{\text{eb}} = \operatorname{softplus}(\ell_b) \ge 0$$
   $$\tau_c^{\text{eb}} = \sigma\!\big(\operatorname{clamp}_{[-15,15]}(\kappa_{\text{eb}}(L_{c-1}^{\text{base}} - L_{c-1}^{\text{meta}}) + b_{\text{eb}})\big)$$
   and **strict prediction-space BMA readout** $\hat{v}_{t,m}^{\text{BMA}} = \tau_c^{\text{eb}}\hat{v}^{\text{clip}}(\omega_{c-1}^{\text{meta}}) + (1 - \tau_c^{\text{eb}})\hat{v}^{\text{clip}}(\omega_{c-1}^{\text{base}})$, mixed across regimes via $\pi_{t,m}^{\text{read}}$.

### 4.2 Patched Theorem 1-v2 & Combined Budget
- **Theorem 1-v2**:
  1. *(Exact $O(d)$-Invariance)*: $\tilde{\phi}_j(Q M Q^\top, Q q) \equiv Q \tilde{\phi}_j(M, q)$ for all $Q \in O(d)$ (`det Q = ±1` verified to `4.77e-7`), so $(H^{\text{meta}}, b^{\text{meta}})$ concentrates at $O(1/k)$ even when $\mathbb{E}[M_m^*] = 0$.
  2. *(Trace-Capped Pooled Bayes-MSE & Zero $\Sigma_{\text{OOD}}>0$ Overconfidence)*: With bounded $\lambda_{\text{pool}}(k) = \rho_{\text{prior}}\min(k N_W \sigma_\phi^2, H_{\max}/5) \le 2.0$, exact pooled MSE is $\frac{5 n \sigma_\phi^2\sigma_\varepsilon^2 + \lambda_{\text{pool}}^2\nu_k^2 + (\lambda_{\text{pool}}+\lambda_0)^2\operatorname{tr}(\Sigma_{\text{OOD}}) + \lambda_0^2\|\Delta_{\text{OOD}}\|_2^2}{(n\sigma_\phi^2 + \lambda_{\text{pool}} + \lambda_0)^2}$, strictly beating cold-start at $n=0$ whenever $\|\Delta_{\text{OOD}}\|_2^2 > \frac{\lambda_{\text{pool}}}{2\lambda_0 + \lambda_{\text{pool}}}\nu_k^2$ and converging to $0$ as $O(1/n)$ without stalling on $\Sigma_{\text{OOD}} > 0$.
  3. *(Exact Chunk-Batched Block-Hessian Exp-Concavity)*: For $\ell_c(\hat{V}_c) = \sum_{t\in c}\mu_t\|e_t\|_2^2$, Cauchy–Schwarz gives $u^\top\nabla^2(-e^{-\eta\ell_c})u \ge 2\eta e^{-\eta\ell_c}(1 - 2\eta \sum_{t\in c}\mu_t\|e_t\|_2^2)\sum_{t\in c}\mu_t\|u_t\|_2^2 \ge 0$ whenever $\kappa_{\text{eb}} \le \frac{1}{2C\mu_{\max}(B+1)^2}$, yielding exact Vovk/Hedge cumulative regret $\le \frac{\ln(1/\min(\tau_0, 1-\tau_0))}{\kappa_{\text{eb}}}$ ($O(C/N_W)$ excess risk on arbitrary adversarial $W_k$). $\square$
- **Exact Combined Live State Floats (`DF-SDN v2+` + `OAB-MetaMem v2`, Track A)**:
  `1,376` (`DF-SDN v2+`) `+ 62` (RLS+BMA) `+ 17` (`z_last, s_last`) `+ 4` ($\bar{\pi}_{c-1}^{\text{read}}$) `+ 96` (`Phi_last` `2×` FLOP cut) = **`1,555` floats/layer (`-2.8%`, strictly `< 1,600` `gdn_exact`)**, marginal slow params `+76`/layer (`+0.07%`).
- **15-Min Plug-In Kill Criterion (Stage 1 Toggle Ablation, `3/3` seeds)**: **KEEP `OAB-MetaMem v2` ONLY IF** Exam 3 `FWT >= +5.0pp` AND beats base `DF-SDN v2+` on `W3_3shot` by `>= +5.0pp`, Exam 2 `BWT >= -2.0pp` (zero regression), adversarial $W_3$ (`CE-2c`) holds `FWT_adv >= -2.0pp` (with `tau_eb === 1` degrading it), `H_meta === 0` ablation drops `W3_3shot >= +3.0pp`, and step time stays `<= 1.6× gdn_hybrid`; else **KILL toggle** and keep pure `DF-SDN v2+`.

---

## 5. `IT-SBRM v2` & Unified Super-Rank `SBRM-PEBF-CSTE` Engine (Locks L1 & L3)

*(Flagship #3 — Tier 1 Unified Super-Rank Episodic Engine, strictly scoped to $M \ge R \cdot K$ [Iso-State `M=7` explicitly dropped], `0` auxiliary losses.)*

### 5.1 `IT-SBRM v2` Repairs
Standalone `IT-SBRM v2` (`#55` §3) incorporates shared HMM Repairs S1–S3 + Lock L3 `.clamp(min=0.0)` Lindley CUSUM, replaces chunk-start-only reads with the vectorized `(M+C)` intra-chunk causal pool (`<25%` of $M=32$ cost, curing `CE-1c`), applies intra-chunk pre-flip decay $\exp(-\eta_{\text{fl}}\rho_{u,m}(E_{t_1-1,m} - E_{t,m}))$ and readout attenuation $\exp(-\eta_{\text{fl}}\rho_{u,m} E_{t-1,m})$ to pre-flip slots, and explicitly drops Iso-State `M=7` (`4,372` floats/layer at `M=29` parity; `4,816` at `M=32`).

### 5.2 Unified `SBRM-PEBF-CSTE` Composition (`#70` §1.2)
Composing `IT-SBRM v2`, `PEBF-MultiScale v2`, and `AP-CSTE v2` yields ONE strictly cleaner 0-aux-loss super-rank layer:
1. **Sticky HMM Replaces `PEBF` Split-Keys**: Delete `PEBF`'s $12+4$ split key, gated $c_t$ (`-64` floats), $W_{cd}/W_{kc}/W_{qc}$, $\theta_h$, $\phi^{\text{ctx}}$, and `DetachedLocalPredictor` (**`0` auxiliary losses**). `IT-SBRM v2`'s Sticky HMM restores full $d=16$ entity geometry, bit-exact $M_t=I_R$ distractor invariance, and Token-0 world switch.
2. **Regime-Filtered Conjugate Fusion (`0` Extra Floats)**: Replace `IT-SBRM`'s raw duplicate slot insertion with `PEBF v2`'s ridge-free partition-of-unity in-place fusion gated by active-regime overlap $S^{\text{reg}}_{kk}[j,u] = (k_j^\top k_u)\langle \pi^{\text{write}}_j, \rho_u\rangle$. On any dormant slot $u$ ($\pi^{\text{write}}_{j,r_u} \equiv 0$), $m_{j\to u} \equiv \mathbf{0}$ bit-for-bit; within the active regime, a 20% glitch fuses in-place (`0.89 v_clean + 0.11 v_glitch`) with zero duplicate slots.
3. **3-Scale Change-Point Hierarchy**: Pair `PEBF`'s private per-slot CUSUM $s_u$ (`CE-1b` localized override) with `IT-SBRM`'s Lindley-clamped per-regime CUSUM $F_m$ gated by $\delta^F_{t,m} = \pi^{\text{write}}_{t,m}\, d_t^{\text{dist}}\,\sigma(4(0.5 - \bar{s}^{\text{prev}}_{t,m}))(-\ell^{\text{pred}}_{t,m})$ plus intra-chunk pre-flip attenuation $\exp(-\eta_{\text{fl}}\rho_{u,m}(E_{t_1-1,m}-E_{t,m}))$ and readout attenuation $\exp(-\eta_{\text{fl}}\rho_{u,m} E_{t-1,m})$.
4. **Active-Budget Partitioned `AP-CSTE` + Per-Regime Frozen $\lambda^*_{h,m}$ (Lock L1)**:
   Naive global `AP-CSTE` Top-$M$ lets active worlds $W_1..W_3$ evict dormant $W_0$ slots and drifts global $\lambda_c^*$; conversely, a flat rank-fair bonus saturates $p_j(1-p_j)$ on single-world `A1.1`. **Exact Fix**: Store unbounded additive log-priority $\ell_u$ plus **per-regime frozen OT dual** $\lambda^*_{h,m} \in \mathbb{R}$ (`+HR = 16` floats/layer; updated ONLY when regime $m$ is active, frozen when dormant!). At chunk $c$ end, partition the $N_{\text{act}} \le M+C$ candidates into:
   - **Protected Dormant Set**: $\mathcal{P}_{\text{dorm}} = \{u : \bar{c}^{\text{w}}_u = 0 \;\land\; \operatorname{rk}_u < \lfloor M / R_{\text{occ}}\rfloor\}$ (kept bit-for-bit untouched; $|\mathcal{P}_{\text{dorm}}| \le M - \lfloor M / R_{\text{occ}}\rfloor$);
   - **Competing Pool**: $\mathcal{C}_{\text{comp}} = \{1..N_{\text{act}}\} \setminus \mathcal{P}_{\text{dorm}}$, competing for exact remaining capacity $M_{\text{comp}} = M - |\mathcal{P}_{\text{dorm}}|$ via `AP-CSTE v2`'s exact 1D Entropic OT Capped-Simplex ($\sum_{j \in \mathcal{C}_{\text{comp}}} p_j^{(c)} = M_{\text{comp}}$), with regime-aware overwrite mask $m^{\text{ow}}(t,i;c) = \mathbb{I}[\neg(c_{\text{src}}(t) > c \land S(k_t^{\text{hit}}, k_i) > 0 \land \langle \rho_t^{\text{hit}}, \rho_i\rangle > 0.5)]$ and regime-weighted counterfactual query similarity $\langle \pi^{\text{read}}_t, \rho_i\rangle K(q_t, k_i)$.
   - *Simultaneous Verification of All 3 Theorems*: (i) Single-world (`R_occ = 1`): $\mathcal{P}_{\text{dorm}} = \emptyset, M_{\text{comp}} = M \implies$ bit-identical to `AP-CSTE v2` (breaks `0.12%` cold-start with `0` aux losses); (ii) Multi-world (`Exam 2, R_occ=4, M=32`): all 24 dormant slots sit in $\mathcal{P}_{\text{dorm}}$ with frozen $\lambda^*_{h,1..3}$ (`0.0` revisit drift, exact Thm 1.2(2) BWT); (iii) Shift invariance: $\nu_u^{\text{eff}} = \nu_{\max}\sigma((\ell_u - \lambda^*_{h,r_u})/\varepsilon_{\text{ot}})$ preserves exact telescoping $\partial \mathcal{L}_{\text{tot}} / \partial b_w \equiv \mathbf{0}$ (draw `U_t` strictly outside $\lceil\sqrt{N_c}\rceil$ checkpoint).
- **Exact Live State Floats (`H=4, d=16, R=4, d_ctx=16`)**: $S = H M (2d + 2 + R) + R(d_{\text{ctx}} + 4) + H R = 38 H M + 96$ = **`4,352` floats/layer** at `M=28` (`0.998×` `surprise_epi(M=32)` `4,360`) / **`4,960` floats/layer** at `M=32` (`+3.0%` vs `IT-SBRM v2` `4,816`). *(Honest Caveat: individual engines `AP-CSTE v2`, `PEBF-CSTE`, and `IT-SBRM v2` all passed CPU verification; the unified partitioned `SBRM-PEBF-CSTE` seam was derived in Wave 2 synthesis and requires a dedicated 5-min CPU regression test verifying `|dL/db_w| < 1e-12` and dormant invariance before Stage 3 GPU runs.)*
- **15-Min GPU Kill Criterion (Stage 3, `3/3` seeds)**: **PASS** iff A1.1 ID `overwrite >= 80%` (`+20pp` vs `static`) & `random_filler >= 70%`, A1.1 `2× OOD (kv=18 > 16)` beats ALL dense arms `>= +15pp`, beats `surprise_v1` `>= +8pp` on Exam 4 & Exam 1 `post_flip_3shot`, Exam 2 `BWT >= -3pp` (`L=128` distractor drop `<= 5pp`), and `C=32` drop `<= 5pp`.

#### DIR2 Baseline Regime Comparison (Iso-Param `<5%`, Iso-State vs Super-Rank)

| Architecture | Track A State / Layer | Exam 1 Silent Flip | Exam 2 Non-Reset BWT (`32 > 16`) | Exam 2 + `L=128` Distractors | Exam 3 Re-Grounded FWT | Exam 4 (20% Noise) | Single-World `kv=18 > 16` |
|---|---|---|---|---|---|---|---|
| `gdn_hybrid` / `ttt_linear_hybrid` | `1,600` / `1,088` | Fast adapt | **Fails** (Welch $\ge 50\%$ + overlap) | Fails / Moderate | Negative/0 FWT | Mod. / **Strong** | Hits rank-$d$ wall |
| `surprise_dual_memory` (`M=8 / 32`) | `1,192` / `4,360` | Good (CUSUM) | Degrades (`ctx_trace` lag / `M=8` starve) | **Fails** ($\rho^{128}\to 0$) | `0` FWT (cold start) | Megaphone bug | Fails (`M=8`) / Good (`M=32`) |
| **`DF-SDN v2+` (Iso-State)** | **`1,376`** (`-14%`) | **Strong** (Lindley flush + $\bar{k}_{\text{conf}}$) | **Wins** (`0.00` Welch up to $Rd=64$) | **Exact `0` drift** ($M_t=I_R$) | `0` FWT (base) | **Strong** (Huber-IRLS) | **Honestly loses** ($18 > d=16$) |
| **`DF-SDN v2+` + `OAB-MetaMem v2`** | **`1,555`** (`-2.8%`) | **Strong** | **Wins** (bit-exact BWT) | **Exact `0` drift** | **Wins** ($O(d)$ Krylov + BMA) | **Strong** | **Honestly loses** (endomorphic) |
| **`SBRM-PEBF-CSTE` (`M=28/32`)** | **`4,352 / 4,960`** | **Strong** (3-scale CUSUM) | **Wins** (Protected $\mathcal{P}_{\text{dorm}}$) | **Exact `0` drift** | `0` FWT (episodic) | **Wins** (conjugate fusion) | **Wins** (full $M=28..32$, `0` aux) |

---

## 6. DIR2 CPU Verification Ledger (`verify_dir2_math.py`: `9/10 PASS + 1 [MATH-FAIL] Caught & Fixed`, `2.468s`)

| # | Test Name (`verify_dir2_math.py`) | Verdict | Exact Measured Output |
|---:|---|---|---|
| 1 | `C_{t,m} probe Frobenius bound <= 10.0125 (hub/collinear/pi) & WY parity` | **PASS** | `hub=2.005`, `coll=1.489`, `orth_pi=3.820 <= 10.0125`, `dormant_diff=0.0`, `wy_err=3.33e-16` |
| 2 | `Seam Lock #2 [LITERAL #52]: norm_2(Center(SiLU(P_tag k))) >= +2.5 sigma` | **`[MATH-FAIL]`** | `#52_SiLU(gain=1)`: `un=+0.425 ± 0.355`, **`z=+1.62σ`** (`d=64: +2.26σ`); `SiLU(8x)`: `+1.80σ`; `#55` linear: `+1.77σ` — **caught & replaced by Test #3!** |
| 3 | `Seam Lock #2 [EVEN-HASH FIX]: norm_2((P1 k)*(P2 k)) & cos(3*sqrt(d)*P k) >= +2.5 sigma` | **PASS** | **Fix-B `cos`**: `d=16: un=+0.008 ± 0.354, z=+2.80σ`; `d=64: un=+0.003, z=+3.99σ`. **Fix-A quad**: `d=16: -0.001 ± 0.371, z=+2.70σ`; `d=64: -0.003, z=+3.90σ` |
| 4 | `Bug Fix #3: Vectorized Page's CUSUM .clamp(min=0.0) Lindley parity < 1e-7` | **PASS** | Buggy `#55`: `-1.89`; Fixed Lindley: `0.00`, 600-seq `max_err = 1.07e-14 < 1e-7` |
| 5 | `DF-SDN v2 Token-0 W0->W1 switch, exact M_t=I_R distractors & 0.0 dormant drift` | **PASS** | `Lambda0(n=16)=+2.432`, `Lambda0(n=4)=+1.529 > 1.50`, `pi_write_{0,1}===0.0`, `M_dist===I_R` (`err=0.0`) over `L=128`, `\|\Delta S_{W0}\|_F===0.0` |
| 6 | `DF-SDN v2 double silent flip on same ctx_0 (0 cloning, 0 self-amnesia)` | **PASS** | `cloned_occ=0.0`, `flip1 dE=0.971` / `W0b_cos=1.000`, `flip2 dE=0.968` / `W0c_cos=1.000`, `conf dE=0.000` |
| 7 | `OAB-MetaMem v2 exact O(d)-equivariance < 1e-5 (det Q = ±1)` | **PASS** | `max\|dH_meta\|=4.77e-7`, `max\|db_meta\|=1.19e-7`, `max\|dv_BMA - Q v_BMA\|=1.79e-7` |
| 8 | `OAB-MetaMem v2 #59 2x FLOP cut: shifted tril(0) Phi_last == tril(-1) < 1e-6` | **PASS** | `max_diff = 1.19e-7` (vs `tril(-1)`) / `2.98e-7` (vs sequential $M_{t-1} k_t$) |
| 9 | `OAB-MetaMem v2 unrolled 5x5 Cholesky parity < 1e-6 & FP64 gradcheck` | **PASS** | `FP32 rel_err=3.35e-7`, `unit_b_abs=2.38e-7`, `randn_b_abs=1.19e-6` (200 SPD `cond<=21.7`); FP64 `gradcheck=True` |
| 10 | `OAB-MetaMem v2 Thm 1-v2(3) adversarial BMA regret bound (chunk-batched kappa_eb)` | **PASS** | All 9 adversarial cases `max reg/bnd = 0.699 <= 1.0` (`kappa_eb=0.01`); old `#20` `kappa=0.08` fails (`321.5 > 8.7`) |

---

## 7. Permanent Kills Post-Mortem (Direction 2)

### 7.1 `H-MetaTTT` — Permanent Kill
`H-MetaTTT` (`#20` Prop 2) was killed unanimously in Round 1 (`#41`, `#46`):
1. **Inverted Adversarial `-2M*` Meta-Pull (`CE-2c`)**: When BMA correctly drove $\tau^{\text{eb}} \to 0$ on adversarial $W_{\text{adv}} = -M^*$ ($\Delta W \to -M^*$), §1.4 formed $E_c = \operatorname{sg}(\Delta W) + (\tau^{\text{eb}}-1)UV^\top = \mathbf{-2M^*}$ and stepped Oja-Reptile at full $\psi^{\text{shift}} = 1$, aggressively pulling $(U, V)$ toward the adversary and destroying clean meta-structure.
2. **Invalid BMA Proof & Non-Srebro Fixed Point**: Experts 0 and 1 shared the same $\Delta W_{c-1}$ updated under $\tau^{\text{eb}}$ and $D_{\text{eff}}(\tau^{\text{eb}})$, violating oblivious-expert Vovk/Hedge independence; denominator $\|V\|_F^2/r + \varepsilon_v$ produced a cubic fixed point $u^2 = \frac{\sigma - \lambda_{\text{reg}}\varepsilon}{1 + \lambda_{\text{reg}}}$, not Srebro's $(\sigma_i - \lambda_{\text{reg}})_+$.
3. **Re-Grounding Collapse & Bloat**: Drove $UV^\top \to 0$ on Exam 3, inherited chunk-lagged $\bar{c}_{c-1}$ and stale-archival fighting, and had the highest parameter count (`25.3K`/layer) in DIR2.

### 7.2 `DECO` — Permanent Kill
`DECO` (Differentiable Eviction-to-Linear Consolidation, `#21` Prop 2B) was killed unanimously in Round 1 (`#41`, `#46`):
1. **Theorem 2B.2 Coupled-Decay Wrong-Sign Gradient Bug**: Coupling $\log a_i^{\text{cons}} = w_i^{\text{cons}}\log a_{\text{base}} < 0$ pushed random filler **UP** at Step 0 (when decaying random noise in $M_c$ reduces loss) AND flipped sign mid-training to push useful late KV tokens **DOWN** whenever eroding previously consolidated entries in $M_{c-1}$ outweighed one new write.
2. **Triton Atomic-Scatter Backward Bottleneck**: Consolidating previously banked slots ($p \le M_1$) into WY required scattering `[C, r]` and `[C, d_v]` backward gradients to arbitrary historical chunks via `tl.atomic_add`, breaking `compact_ops.py`'s zero-atomic determinism invariant and bloating autograd VRAM.
3. **Un-Flushed $M_c$ Ghosts & $\mathbb{S}^3/\mathbb{S}^2$ Packing Wall**: $h^{\text{flip}}$ never flushed $M_c$ (leaving capacity-evicted $W_a$ ghosts fighting $W_b$), and Track A `d_e=4, d_c=3, r=7, d_v=5` triggered cross-world $\cos \ge 0.86 > 0.72$ false overwrites plus a `68.2%` Welch MSE floor on Exam 2. Strictly dominated by DIR1 `AP-CSTE v2`.

### 7.3 Standalone Track-A `SCRM` — Permanent Kill (Probe $C_{t,m}$ Salvaged; Large-Scale `d >= 64` Note)
Standalone `SCRM` (`#21` Prop 2A) was permanently killed at Track A `d=16` (`#46`, `#52`), while salvaging its $C_{t,m}$ probe (upgraded to Even-Parity Hash in §2):
1. **Exam-2 Regular-Base Forgetting Contradiction**: Residual routing deliberately withheld low-residual regular $W_0$ rules ($z^{\text{res}} \approx 0, \pi_{\text{fast}} \approx 1$) from archive $R_t$, while `SCRM`'s own Thm 2A.1(3) proved $W_{1..3}$ wipe $L_t$ at rate $a^m(1-\beta/r)^m \to 0$ — preserving exceptions while forgetting $W_0$'s entire regular law.
2. **Track A $\mathbb{S}^3$ Sphere-Packing Collapse (`r=6, d_e=4, d_c=4, M_s=8`)**: $r=6 < K=8$ caused an immediate `25%` single-world Welch floor; packing $V=64$ onto $\mathbb{S}^3$ ($\mu_{\text{Welch}} \ge 0.488$, empirical $\ge 0.75$) yielded same-world split-key $\cos = 0.838 > \tau_{\text{ow}} = 0.72$ (intra-world false overwrites) and cross-world overlapping-key $\cos = 0.808 > 0.72$.
3. **Level-Triggered Flip Self-Amnesia & Unvectorized CUSUM**: Level-triggered $g_{\text{flip}}(S_t)$ erased newly written $W_b$ slots on flip steps 4–6; scalar $g_t^{\text{ctx}} \in (0, 1)$ lacked a deadzone; and §1.3 used a sequential per-token CUSUM loop.
- *Future Large-Scale Scope Note (`#41`, `#52`)*: Standalone `SCRM` is strictly restricted to large head dimensions ($d \ge 64$ / `125M` scale, where $r=24, d_e=10, d_c=6, M_s=72$ avoid $\mathbb{S}^3$ packing) and requires swapping $g_t^{\text{ctx}}$ for `#17` Sticky HMM and vectorizing CUSUM via `#18`'s 3-tuple scan.
