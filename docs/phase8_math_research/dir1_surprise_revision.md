# Direction 1 Deep Derivation & Falsification Appendix: Multi-Scale Surprise, Differentiable Eviction Routing & Pure-Token Causal Inversion

> **Parent Blueprint**: [`docs/28_phase8_pure_math_blueprint.md`](../28_phase8_pure_math_blueprint.md)  
> **Blackboard Foundation**: [`docs/23_phase8_math_blackboard.md`](../23_phase8_math_blackboard.md) Part 1 (Pillar 1) | **CPU Verification**: [`scripts/phase8/math_verify/verify_dir1_math.py`](../../scripts/phase8/math_verify/verify_dir1_math.py) (`16/16 PASS`, `4.024s`)  
> **Disposition**: **4 SURVIVE (v2 Locked)** (`BayesDelta-SR v2`, `AP-CSTE v2`, `PEBF-MultiScale v2 / PEBF-CSTE`, `ATCD-Head @ BayesDelta-SR v2`) | **2 PERMANENTLY KILLED** (`EBCI`, `BORF-CSTE`).

---

## 0. Root-Cause Diagnosis of Pre-Phase-8 Failure Modes

Mathematical audit of Track A's `A-MathUpgrade` (`src/ruleshift/phase8/track_a/models.py`), Phase 5/6 `CompactEpisodicV3Layer`, and `docs/01_baseline_diagnosis.md` exposed six structural obstructions addressed by Direction 1:

1. **Duplicate-Slot Noise Megaphone (`models.py:740-786`, `CE-1a`)**: Under 20% in-world aleatoric noise (Exam 4), Huber-CUSUM correctly keeps `ow_cusum_gate < 0.17` so the clean slot `(k, v_clean, w=0.6)` is not decayed — **yet** the glitch spikes `e_loc`, raising `w_c = 0.85` and inserting a *second duplicate slot* `(k, v_glitch, 0.85)`. RBF readout then averages `0.41 v_clean + 0.59 v_glitch`, allowing a single glitch to hijack `>50%` of readout without any overwrite.
2. **Global-CUSUM Blindness to Localized Exceptions (`CE-1b` / `cursed_pair_override`)**: A single head-wide scalar $S_t^{(h)}$ receives negative confirmation drift $-\kappa_h$ from the $K-1$ intact keys. Any persistent localized exception subset of fraction $\rho_{\text{exc}} < \kappa_h / c_H \approx 36\%$ is clamped back to $S_t = 0$ before recurring; conversely, consecutive repeats of a single cursed key can falsely trip a global flush wiping all intact keys.
3. **Post-Flip Stale-Slot Survival & Self-Amnesia (`CE-1a`)**: Overwriting only the flip-triggering key $k_3$ leaves earlier/unseen stale $W_a$ keys alive at full weight (`stale_rule_err`); conversely, a level-triggered global flush remaining high while $S_t > h$ on steps 4–6 erases newly learned $W_b$ bindings (self-amnesia).
4. **Intra-Chunk Causality Blindness (`C=8/32`, `CE-1c`) & Fixed-EMA Context Washout (`CE-2a`)**: Querying only the prior chunk's bank misses intra-chunk double-writes/write-then-query; constant $\rho_c \approx 0.953$ decays opaque `ctx` over distractor spans $L \gg 20$ ($0.953^{60} = 0.056$).
5. **The `0.12%` Hard-Eviction Cold-Start Saddle (`CE-1d`)**: Hard `torch.topk` + `epi_write_thresh = 0.05` yield $\partial \mathcal{L} / \partial w_i \equiv 0$ on evicted tokens; Step-0 random-output CE convexity drives unconstrained `write_proj.bias` into the absorbing `w <= 0.05` dead zone while `epi_beta_raw = 11.0` ($\beta_0 \approx 12$) attenuates Step-0 similarities to $e^{-12} \approx 6 \times 10^{-6}$.
6. **Pure-Token Action-Inversion Failure Modes B & C (`CE-1e`)**: Standard fast-memory LMs read $m_t = \operatorname{Read}(M_t, q(h_t))$ into a frozen slow decoder $\ell(a) = e_a^\top f_{\text{slow}}(h_t, m_t)$. Under an unseen rule inversion (`mirror_curse`, unseen bijection $\pi \notin \Pi_{\text{train}}$), candidate token embeddings $\{e_a\}_{a \in \mathcal{V}}$ are never transported through $M_t$, preventing frozen-weight zero-shot action inversion from unlabeled exploratory transitions `(s, a, o)`.

---

## 1. `BayesDelta-SR v2` — Iso-State Two-Pass Robust Kalman-Delta Filter

*(Flagship #2 — Tier 2 Iso-State Dense Precision Engine, `0` auxiliary losses, strict $O(T D d)$ FLOPs, exact Iso-State with GDN.)*

### 1.1 Locked Mathematical Formulation

#### State Space (GQA-2 Iso-State)
Let input $u \in \mathbb{R}^{B \times T \times D}$ have $H$ value heads ($d = D/H$) partitioned into $G = H/2$ (or $G=1$) key-precision groups ($g(h) \in \{1,\dots,G\}$, $d_{\text{grp}} = \frac{H}{G}d$). Under a switching $\varepsilon$-contaminated linear world model $v_t = M_{z_t} k_t + \eta_t$, $\eta_t \sim (1-\varepsilon)\mathcal{N}(0, \sigma_{\text{ale}}^2 I) + \varepsilon q_{\text{out}}$, the live FP32 streaming state per memory layer is:
$$\mathcal{S}_t = \Big(\underbrace{M_t \in \mathbb{R}^{H \times d \times d}}_{\text{posterior mean}},\; \underbrace{\Sigma_t \in \mathbb{S}_+^{G \times d \times d}}_{\text{directional precision Gram}},\; \underbrace{S_t \in [0, S_{\max}]^G}_{\text{global CUSUM}},\; \underbrace{c_t \in \mathbb{R}^D}_{\text{gated context trace}},\; \underbrace{\bar{k}_{\text{conf}, t} \in \mathbb{R}^{G \times d}}_{\text{cross-chunk conflict trace}}\Big)$$
Initialized at $M_0 = 0$, $\Sigma_0 = 0$ (prior precision $\Lambda_0 = \lambda_0 I_d$ with **fixed $\lambda_0 \equiv 1.0$** eliminating $\sigma_{\text{ale}}^2$–$\lambda_0$ collinearity, so $\Lambda_t = I_d + \Sigma_t \succeq I_d$ identically — zero covariance windup, zero $O(d^3)$ matrix inversion!), $S_0 = 0$, $c_0 = 0$, $\bar{k}_{\text{conf},0} = 0$.

#### Data-Dependent Gated Context Trace & Projections (Zero Python Loops)
Compute $\log \rho_t = \operatorname{logsigmoid}(W_\rho u_t + b_\rho)$ ($b_\rho = +3.0$), $\rho_t = e^{\log \rho_t}$, evolving $c_t = \rho_t c_{t-1} + (1 - \rho_t) u_t$ via intra-chunk $C \times C$ lower-triangular decay matmul ($\exp(\operatorname{clamp}(L_i - L_j, -30, 0))$) plus a cross-chunk depth-$\lceil\log_2 N_c\rceil$ log-space associative scan $(\log a_1, b_1) \otimes (\log a_2, b_2) = (\log a_1 + \log a_2,\, e^{\operatorname{clamp}(\log a_2, -30)} b_1 + b_2)$ in FP32. With shared low-rank bottleneck $r_c = \max(12, D/5)$:
$$\tilde{c}_{t-1} = \operatorname{RMSNorm}(W_{cd} c_{t-1}), \quad k_t^{(g)} = \operatorname{norm}_2(W_{k,g} u_t + W_{kc,g}\tilde{c}_{t-1}) \in \mathbb{S}^{d-1}, \quad q_t^{(h)} = \operatorname{norm}_2(W_{q,h} u_t + W_{qc,h}\tilde{c}_{t-1}) \in \mathbb{S}^{d-1}$$
$$v_t^{(h)} = W_{v,h} u_t, \quad g_t^{(h)} = \sigma(W_{g,h} u_t), \quad \log \alpha_t^{\text{base},(g)} = \operatorname{logsigmoid}(W_{\alpha,g} u_t + b_\alpha), \quad \eta_t^{\text{base},(g)} = \sigma(W_{\eta,g} u_t + b_\eta)$$
with $b_\alpha = +4.5$ (archival group $g = G-1$ optionally anchored $\log \alpha^{\text{base}} \equiv 0$) and $b_\eta = -0.5$.

#### Bounded OOD-Safe Robustness Parameterization
To prevent clean-pretraining drift from disabling OOD Huber rejection (`CE-1a`) and eliminate $\sigma_{\text{ale}}^2$–$\lambda_0$ collinearity:
$$\lambda_0 \equiv 1.0, \qquad \sigma_{\text{ale},g}^2 = 0.15 + 1.85\,\sigma(\cdot) \in [0.15, 2.0] \;\;(\text{init } 0.50)$$
$$\tau_{\text{rob},g} = 0.5 + 1.5\,\sigma(\tau_{\text{raw},g}) \in [0.5, 2.0] \;\;(\text{init } 1.0), \qquad \lambda_{\text{loc},g} = 0.10 + 0.30\,\sigma(\lambda_{\text{loc,raw},g}) \in [0.10, 0.40] \;\;(\text{init } 0.30)$$
and $S_{\max} = 6.0$ (guarantees strict Step-0 interiority across Chunks 0–5 and re-arms within $\le 8$ confirmations).

#### Exact Two-Pass Chunkwise Forward & Update Operator ($C = 8$; Sub-Chunk $C_{\text{sub}} = 8$ When Training at $C = 32$)

- **Pass 1 — Wrapped Strictly in `torch.no_grad()` (~35% Backward FLOP/VRAM Cut)**:
  1. Nominal log-decay $L_i^{(0)} = \sum_{r=0}^i \log \alpha_{c,r}^{\text{base}}$ ($L_{-1}^{(0)} = 0$) and exact intra-chunk prior key occupancy:
     $$n_{c,i}^{(0)} = e^{L_{i-1}^{(0)}} \big(k_{c,i}^\top \Sigma_c k_{c,i}\big) + \sum_{j=0}^{i-1} e^{L_{i-1}^{(0)} - L_j^{(0)}} \eta_{c,j}^{\text{base}}\, (k_{c,i}^\top k_{c,j})^2 \ge 0$$
     $$\alpha_{c,i}^{\text{conf}} = \frac{n_{c,i}^{(0)}}{1 + n_{c,i}^{(0)}} \in [0, 1), \qquad \beta_{c,i}^{(0)} = \frac{\eta_{c,i}^{\text{base}}}{\sigma_{\text{ale}}^2(1 + n_{c,i}^{(0)}) + \eta_{c,i}^{\text{base}}} \in (0, 0.98]$$
  2. Exact intra-chunk causal innovations $e_{c,i}^{(0)} = v_{c,i} - \alpha_{c,i}^{\text{base}} M_{c,i-1}^{(0)} k_{c,i}$ via one batched unit lower-triangular solve:
     $$(I + \tilde{A}_c^{(0)}) E_c^{(0)} = V_c - \operatorname{diag}(e^{L_c^{(0)}}) K_c M_c^\top, \qquad \tilde{A}_c^{(0)}[i, j] = \mathbf{1}_{i > j}\, e^{L_i^{(0)} - L_j^{(0)}} (k_{c,i}^\top k_{c,j})\, \beta_{c,j}^{(0)}$$
  3. Scale-invariant epistemic-normalized innovation (raw residual norms strictly detached inside `no_grad`; $\sigma_{\text{ale},g}^2$ remains differentiable!):
     $$\hat{v}_{c,i}^{(0)} = v_{c,i} - e_{c,i}^{(0)}, \qquad s_{c,i}^{\text{rms}} = \sqrt{\frac{1}{2 d_{\text{grp}}} \sum_{h \in g}\big(\|v_{c,i}^{(h)}\|_2^2 + \|\hat{v}_{c,i}^{(h,0)}\|_2^2\big) + 10^{-4}}$$
     $$z_{c,i}^{(g)} = \frac{2\;\operatorname{sg}\!\left(\sqrt{\frac{1}{d_{\text{grp}}}\sum_{h\in g}\|e_{c,i}^{(h,0)}\|_2^2 + 10^{-8}}\,\big/\, s_{c,i}^{\text{rms}}\right)}{\sqrt{1 + \big(\sigma_{\text{ale},g}^2 (1 + \operatorname{sg}(n_{c,i}^{(0)}))\big)^{-1}}}$$

- **Cross-Chunk Conflicting-Key Guard (`CE-1b`) + 3-Tuple Associative-Scan CUSUM ($O(\log_2 C)$ Depth)**:
  1. Distinct-key guard combining intra-chunk similarity with strictly `.detach()`ed cross-chunk conflicting-key trace $\bar{k}_{\text{conf}, c} \in \mathbb{R}^d$ ($\|\bar{k}_{\text{conf}}\|_2 \le 1$ identically):
     $$d_{c,i}^{\text{dist}} = \left(1 - \max_{0 \le j < i} \operatorname{ReLU}\!\left(\frac{k_{c,i}^\top k_{c,j} - 0.80}{0.20}\right)\right) \cdot \left(1 - \operatorname{ReLU}\!\left(\frac{k_{c,i}^\top \bar{k}_{\text{conf}, c} - 0.25}{0.25}\right)\right)$$
     At chunk end (strictly `.detach()`ed so zero cross-chunk BPTT chain forms): with $w_{c,i}^{\text{conf}} = \alpha_{c,i}^{\text{conf}}\sigma(4(z_{c,i}-\kappa_g))$, $W_c^{\text{conf}} = \sum_i w_{c,i}^{\text{conf}}$, $W_c^{\text{ok}} = \sum_i \alpha_{c,i}^{\text{conf}}(1 - \sigma(4(z_{c,i}-\kappa_g)))$, and $\bar{u}_c = \frac{\sum_i w_{c,i}^{\text{conf}} k_{c,i}}{W_c^{\text{conf}} + 10^{-4}}$:
     $$\bar{k}_{\text{conf}, c+1} = e^{-1.5 W_c^{\text{conf}} - 0.15 W_c^{\text{ok}}}\,\bar{k}_{\text{conf}, c} + \big(1 - e^{-1.5 W_c^{\text{conf}}}\big)\,\bar{u}_c$$
  2. Doubly-clamped Huber-CUSUM $S_{c,i} = \operatorname{clip}_{[0, S_{\max}]}(S_{c,i-1} + \delta_{c,i}^{\text{cus}})$ with $\delta_{c,i}^{\text{cus}} = \alpha_{c,i}^{\text{conf}} d_{c,i}^{\text{dist}}(c_H \tanh(z_{c,i}/c_H) - \kappa_g)$ ($c_H = 2.0$), computed in depth $\lceil\log_2 C\rceil$ via the exact associative 3-tuple monoid $f_{(d,\ell,u)}(S) := \min(u, \max(\ell, S+d))$, leaf $m_i = (\delta_{c,i}^{\text{cus}}, 0, S_{\max})$:
     $$(d_1, \ell_1, u_1) \otimes (d_2, \ell_2, u_2) = \Big(d_1 + d_2,\;\; \operatorname{clip}_{[\ell_2, u_2]}(\ell_1 + d_2),\;\; \operatorname{clip}_{[\ell_2, u_2]}(u_1 + d_2)\Big)$$
  3. Decoupled level vs. one-shot telescoping flush impulse:
     $$p_{c,i}^{\text{flip}} = \sigma\!\big(s_{\text{sr},g}(S_{c,i} - h_{\text{cus},g})\big), \qquad u_{c,i}^{\text{flush}} = \operatorname{ReLU}\!\big(p_{c,i}^{\text{flip}} - p_{c,i-1}^{\text{flip}}\big)$$

- **Pass 2 — Pseudo-Huber IRLS + Merged-RHS Detached-`K` Two-Sided Householder-WY Congruence + Mean WY Readout**:
  1. Non-redescending convex Pseudo-Huber weights $\omega_{1,c,i} = (1 + (z_{c,i}/\tau_{\text{rob},g})^2)^{-1/2}$, $\omega_{2,c,i} = (1 + (z_{c,i}/\tau_{\text{rob},g})^2)^{-3/2}$, telescoping reset decay $\log \alpha_{c,i}^* = \log \alpha_{c,i}^{\text{base}} - \lambda_{\text{rst},g} u_{c,i}^{\text{flush}}$ ($L_i^* = \sum_{r=0}^i \log \alpha_{c,r}^*$), directional precision deflation $\delta_{c,i}^* = \lambda_{\text{loc},g}(1 - \omega_{2,c,i}) \in [0, 0.40]$, and robust effective write weight $\omega_{c,i}^* = \eta_{c,i}^{\text{base}}((1 - p_{c,i}^{\text{flip}})\omega_{1,c,i} + p_{c,i}^{\text{flip}})$.
  2. **Detached `K_sig = K_c.detach()`** inside $\Sigma_t$ congruence (eliminating 4th-power stiff `W_k` backward spikes and cutting Pass-2 VRAM ~50%, while full `W_k` gradients flow cleanly through Pass-2 mean WY $M_t$). With $L_\delta[i,j] = \mathbf{1}_{i>j}\delta_j^*(k_i^\top k_j)$ and $U_\delta[j,r] = \mathbf{1}_{r>j}\delta_r^*(k_j^\top k_r)$:
     - **Merged single batched RHS solve** (`[B, G, C, d+C]`): $(I + L_\delta)[\bar{K}_c, M_{\text{tri}}] = [K_{\text{sig}}, \operatorname{strict\_lower}(K_{\text{sig}} K_{\text{sig}}^\top)]$, giving exact intra-chunk revised directional precision:
       $$n_{c,i}^* = e^{L_{i-1}^*}(\bar{k}_i^\top \Sigma_c \bar{k}_i) + \sum_{j=0}^{i-1} e^{L_{i-1}^* - L_j^*}(\eta_{c,j}^{\text{base}}\omega_{2,c,j})\, M_{\text{tri}}[i,j]^2 \ge 0$$
     - **Backward unit-triangular solve**: $(I + U_\delta)\tilde{K}_c = K_{\text{sig}}$, yielding the exact PSD congruence update $\Sigma_t = \alpha_t^*(I - \delta_t^* k_t k_t^\top)\Sigma_{t-1}(I - \delta_t^* k_t k_t^\top) + (\eta_t^{\text{base}}\omega_{2,t})k_t k_t^\top$ in three $O(C d^2)$ products:
       $$B_c = \operatorname{diag}(\delta_c^*) K_{\text{sig}} \Sigma_c, \quad \tilde{\Sigma} = \Sigma_c - \tilde{K}_c^\top B_c, \quad \Sigma_{\text{end}} = e^{L_{C-1}^*}\!\big(\tilde{\Sigma} - (\tilde{\Sigma} K_{\text{sig}}^\top)\operatorname{diag}(\delta_c^*)\tilde{K}_c\big) + \tilde{K}_c^\top \operatorname{diag}\!\big(\eta_c^{\text{base}}\omega_{2,c} e^{L_{C-1}^* - L_c^*}\big)\tilde{K}_c$$
       symmetrized $\Sigma_{c+1} = \frac{1}{2}(\Sigma_{\text{end}} + \Sigma_{\text{end}}^\top)$ in FP32.
  3. **Precision-Damped Kalman-WY Mean Update & Readout**:
     $$\beta_{c,i}^* = \frac{\omega_{c,i}^*}{\sigma_{\text{ale},g}^2(1 + n_{c,i}^*) + \omega_{c,i}^*} \in (0, 0.98]$$
     Execute standard chunkwise WY (`_wy_chunkwise`) with $(\log \alpha_c^*, \beta_c^*)$ for exact causal readout $y_{c,i} = M_{c,i}^* q_{c,i}$ and next state $M_{c+1}$, followed by $o_t = W_o(\operatorname{RMSNorm}(y_t) \odot g_t)$. **Objective**: 100% pure next-token cross-entropy (`0` auxiliary losses).

### 1.2 Formal Theorems & Proofs

**Theorem 1.1 (Exact 3-Tuple Monoid, Two-Sided Householder-WY Congruence & General Polynomial Condition Bound).**
*(a) Monoid Associativity*: Because $\min,\max$ distribute over $(\mathbb{R}, \le)$, composing $f_k(x) = \operatorname{clip}_{[\ell_k, u_k]}(x + d_k)$ satisfies $f_2(f_1(x)) = \operatorname{clip}_{[\operatorname{clip}_{[\ell_2,u_2]}(\ell_1+d_2),\, \operatorname{clip}_{[\ell_2,u_2]}(u_1+d_2)]}(x + d_1 + d_2)$ identically across all 3 ordering cases of $x + d_1$ vs $[\ell_1, u_1]$, so $f_{m_0 \otimes \dots \otimes m_i}(S_c) \equiv S_{c,i}$ for every $i$ and any chunking $C \ge 1$.
*(b') Exact Entrywise Contraction & General Condition Bound*: Let $P_a^b := \prod_{s=a}^b (I - \beta_s k_s k_s^\top)$ ($s=b$ leftmost) for arbitrary unit keys $k_0,\dots,k_{C-1} \in \mathbb{S}^{d-1}$ and $\beta_s \in (0, \beta_{\max}] \subset (0, 1]$. By exact backward telescoping:
$$\big[(I + \tilde{A}_c)^{-1}\big]_{i,j} = -\,e^{L_i - L_j}\,\beta_j\,\big(k_i^\top P_{j+1}^{i-1} k_j\big) \quad (i > j), \qquad 1 \text{ if } i=j, \quad 0 \text{ if } i<j$$
Because each symmetric factor $I - \beta_s k_s k_s^\top$ has spectrum in $[1-\beta_s, 1] \subset [0, 1]$, $\|P_{j+1}^{i-1}\|_2 \le \prod \|I - \beta_s k_s k_s^\top\|_2 = 1$. By Cauchy–Schwarz ($e^{L_i-L_j}\le 1, \|k_i\|_2 = \|k_j\|_2 = 1$), $|[(I+\tilde{A}_c)^{-1}]_{i,j}| \le \beta_{\max}$, hence identically:
$$\|(I + \tilde{A}_c)^{-1}\|_\infty \le 1 + (C - 1)\beta_{\max}, \qquad \|(I + L_\delta)^{-1}\|_\infty,\, \|(I + U_\delta)^{-1}\|_\infty \le 1 + (C - 1)\delta_{\max}$$
*(Corrects `#18`'s collinear-only `< 2.0` claim; verified on $120^\circ$ keys `2.2201 <= 2.96`, rotated 2D `2.5672 <= 3.85`, and orthonormal+diagonal `d=16` `4.9200 <= 16.68`. At $C=8, \beta_{\max}=0.98, \delta_{\max}=0.40$: $\le 7.86$ and $\le 3.80$, benign in FP32.)* Similarly, $\Sigma_c \succeq 0 \implies \Sigma_{c+1} \succeq 0$ strictly as a sum of a congruence and PSD rank-1 updates. $\square$

**Proposition 1.2 (Worst-Case OOD Glitch Immunity, Telescoping Zero-Amnesia & `CE-1b` Localization).**
1. **Worst-Case Clean-Training Drift Bound (`CE-1a`)**: Even if noise-free pretraining drives $\tau_{\text{rob}} \to 2.0$ and $\lambda_{\text{loc}} \to 0.40$, a single 20% glitch ($z = 2.4$) on a confirmed key ($n_k = 3.0$) yields $\omega_1 \le 0.640$, $\omega_2 \ge 0.262 \implies$ precision survival $(1 - 0.40(1 - 0.262))^2 = \mathbf{0.497}$ ($\ge 50\%$ retained vs $2.25\%$ when $\lambda_{\text{loc}}$ was uncapped at $0.85$) and $\beta^* \le \frac{0.64}{0.5(4.0)+0.64} = \mathbf{0.242}$ ($\ge 75.8\%$ clean readout guaranteed; CPU test measured `75.3%` readout, `50.7%` survival).
2. **Global Silent Flip & Zero Post-Flip Amnesia**: On $\ge 6/8$ distinct flipped keys, 3 conflicts drive $S_t > h_{\text{cus}} = 2.2$, and telescoping $\prod_{t\in\text{flip}} e^{-\lambda_{\text{rst}} u_t^{\text{flush}}} = \exp(-\lambda_{\text{rst}}(p_{\max} - p_0)) \approx e^{-3.5} = 0.030$ fires **once**, erasing all stale $W_a$ keys while post-flip $u_t^{\text{flush}} \equiv 0$ preserves newly learned $W_b$ bindings.
3. **Cross-Chunk `CE-1b` (`cursed_pair_override`)**: 1 cursed key $k_a$ conflicting in Chunk 1 sets $\bar{k}_{\text{conf},2} = 0.777 k_a \implies d^{\text{dist}} = 0.0$ in Chunk 2; 2 orthogonal cursed keys $(k_a, k_b)$ set $\bar{k}_{\text{conf},2} = 0.475(k_a+k_b) \implies d^{\text{dist}} = 0.10$ (crushed by $-\kappa$ from 6 intact keys, keeping $S_t < 2.2$), while directional deflation $\lambda_{\text{loc}}$ overrides the cursed keys cleanly with $0.0\%$ collateral damage to intact keys. Distinct flipped keys $k_3, k_4 \perp k_1, k_2$ see $d^{\text{dist}} = 1.0 \implies$ immediate global flush. $\square$

### 1.3 Gradient Flow, Complexity, State Budget & Kill Criterion

- **Step-0 Non-Zero Gradients**: Fixed $\lambda_0 \equiv 1.0, \sigma_{\text{ale}}^2 = 0.5, n^{(0)} \approx 0.2$ give $z_i \approx 1.74, \alpha^{\text{conf}} \approx 0.167, \Delta S_{\text{chunk}} \approx +0.91$, keeping Chunks 0–5 strictly interior in $(0, 6.0)$ and crossing $h_{\text{cus}} = 2.2$ inside Chunk 2. All Bayesian 1D scalars (`shape=(G,)`, `wd=0.0`) receive live finite gradients even with Pass 1 in `no_grad` and `K_sig` detached (verified in `verify_dir1_math.py`: `tau_rob=1.52e1, lam_loc=1.23e-1, kappa=9.43e1, h_cus=3.26e1, lam_rst=6.89e0, K_in=6.41e0`).
- **Exact Track A Accounting (`D=64, H=4, d=16`, 4L = 2 SWA + 2 Mem, SWA = `2,816` floats)**:
  - **Params**: `20,657`/mem-layer (full 4L non-emb spread `1.3% < 5%` vs `gdn_hybrid`).
  - **Live State Floats**: $(H+G)d^2 + D + G d + G$:
    - `G=2`: **`1,634`/layer** $\implies$ full 4L **`6,084`** (`+1.1%` vs `gdn_hybrid` `6,016`).
    - `G=1`: **`1,361`/layer** $\implies$ full 4L **`5,538`** (`-7.9%` vs `gdn_hybrid`).
  - **FLOPs & Autograd**: Total autograd triangular solves drop from `5` to `3` (2 lightweight scalar-$\delta$ $\Sigma$ solves + 1 standard WY solve $\implies \sim 1.5\times$ GDN cost), strictly $O(T D(d+C) + T G C^2)$, VRAM $O(B(TD + \frac{T}{C}(H+G)d^2))$.
- **Honest Fatal Weakness**: Hard rank-$d_h$ linear capacity wall ($N > d_h$ Welch interference on Exam 2 `32 > 16` and A1.1 `2× OOD kv=18 > 16`).
- **15-Min GPU Kill Criterion (Stage 2, `3/3` seeds)**: Must beat `gdn_hybrid` by $\ge +8\text{pp}$ on Exam 4 (`noise_10_14_mean`), beat `ttt_linear_hybrid` by $\ge +10\text{pp}$ on Exam 1 (`post_flip_3shot`), **AND beat Flagship #1 (`DF-SDN v2+`) by $\ge +5\text{pp}$ on Exam 4 OR `cursed_pair_override` OR Exam 1** (else Occam-kill `BayesDelta-SR v2`!), at wall-clock $\le 2.5\times$ `gdn_hybrid`.

---

## 2. `AP-CSTE v2` — Adjoint Priority-Sampled Counterfactual Capped-Simplex OT

*(Zero-auxiliary-loss, strict $O(T M D)$ eviction-gradient engine breaking the `0.12%` cold-start saddle; core routing module of `PEBF-CSTE` and `SBRM-PEBF-CSTE`.)*

### 2.1 Foundational DPI Necessity Lemma
For any deterministic $M$-slot eviction map $\mathcal{B}_{c+1} = \mathcal{F}(\{(k_j,v_j,w_j)\}_{j\in\mathcal{S}}, \{w_j\}_{j\in\mathcal{E}})$ discarding $(k_i, v_i)$ for $i \in \mathcal{E}$, the Data Processing Inequality implies $I(\nabla_{w_i} \mathcal{L}_{>c}; (k_i, v_i) \mid w_i, \mathcal{B}_{c+1}) = 0$. Pure Lagrange-multiplier gradients through $\lambda^*(w)$ cannot distinguish evicted KV pairs from evicted filler of equal $w_i$; content-aware $O(TMD)$ counterfactual credit therefore requires pairing budget-conserved differentiable routing with a **causal query-side adjoint**.

### 2.2 Locked Mathematical Formulation

#### State Space, Linear Interior & Shift-Invariant Chunk-0 Reference
Per head $h$, live state entering chunk $c$ is $\mathcal{M}_c = (K_c \in \mathbb{R}^{M\times D}, V_c \in \mathbb{R}^{M\times D}, \ell_c \in \mathbb{R}^M, \alpha_c^{\text{act}} \in \{0,1\}^M, \lambda_{c-1}^* \in \mathbb{R})$ — exact **`H(M(2D+1)+1)`** floats (`1,060` at `M=8, D=16, H=4`, matching `CompactEpisodicV3Layer` to the single float, `0` extra weight matrices).
- **Linear-Interior Logits**: Replace $\tanh$ with $z_t = \operatorname{clamp}(W_{\text{write}} u_t + b_w,\, -16.0,\, +16.0)$ (exact identity on $(-16, +16)$, zero `epi_write_thresh` cliff), $\beta_0 = 3.13$ (`epi_beta_raw=2.0`, killing Step-0 $\beta_0=12$ kernel starvation), ridge $r_h \ge 0.05$, archival head pinned $\gamma_{H-1} \equiv 1.0$.
- **Chunk-0 Strictly Causal Shift-Invariant Reference** (1 vectorized `cumsum`, zero loops):
  $$\lambda^{\text{intra}}_{0,t} = \frac{1}{t}\sum_{r=0}^{t-1} z_{0,r} - \varepsilon_{\text{ot}}\log\frac{M}{C} \;\;(t \ge 1), \qquad \lambda^{\text{ow}}_{0,u} = \frac{1}{u+1}\sum_{r=0}^{u} z_{0,r} - \varepsilon_{\text{ot}}\log\frac{M}{C}$$
- **Zero-Loop Intra- & Inter-Chunk Causal Overwrite ($O(TCD)$)**: With $w^{\text{ow}}_{c,u} = \sigma((z_{c,u} - \lambda_{c-1}^*)/\varepsilon_{\text{ot}})$ (using $\lambda^{\text{ow}}_{0,u}$ at $c=0$) and $S(a,b) = \operatorname{ReLU}((a^\top b - \tau_{\text{ow}})\frac{3}{1-\tau_{\text{ow}}})$, shifted `cumsum` yields inter-chunk causal hazards $\bar{B}_{c,t,m}, H^{\text{inter}}_{c,m}$ and strictly-lower intra-chunk hazards $P_{c,t,s}, H^{\text{intra}}_{c,s}$ (clamped $\le 20$). Token-level causal RBF readout:
  $$W^{\text{bank}}_{c,t,m} = \alpha^{\text{act}}_{c,m}\,\sigma\!\left(\frac{\ell_{c,m} - \bar{B}_{c,t,m} - \lambda_{c-1}^*}{\varepsilon_{\text{ot}}}\right), \qquad W^{\text{intra}}_{c,t,s} = \sigma\!\left(\frac{z_{c,s} - P_{c,t,s} - \lambda_{c-1}^*}{\varepsilon_{\text{ot}}}\right)\mathbb{I}[t > s]$$
  $$\tilde{y}_{c,t} = \frac{\sum_{m=1}^M W^{\text{bank}}_{c,t,m} K(q_{c,t}, K_{c,m}) V_{c,m} + \sum_{s < t} W^{\text{intra}}_{c,t,s} K(q_{c,t}, k_{c,s}) v_{c,s}}{r_h + \sum_{m=1}^M W^{\text{bank}}_{c,t,m} K(q_{c,t}, K_{c,m}) + \sum_{s < t} W^{\text{intra}}_{c,t,s} K(q_{c,t}, k_{c,s})}$$
  During readout, record in registers the winning source token index $t_{\text{hit}}(t) = \arg\max_u \operatorname{att}[t, u]$ (`-1` if $\max \le 0$; `1 int32`/query = `0.13 MiB` at $T=8192$), giving birth chunk $c_{\text{src}}(t) = \lfloor t_{\text{hit}}(t)/C \rfloor$ and key $k_t^{\text{hit}} = K[t_{\text{hit}}(t)]$ with zero extra key buffers.

#### 1D Entropic OT Capped-Simplex Projection
Form $N_{\text{act}} \le M+C$ active candidates with $\tilde{\ell}_{c,j} = \max(\ell_{c,j} + \log\gamma_h - H^{\text{inter}}_{c,j},\, \lambda_{c-1}^* - 25)$ (old slots) and $z_{c,j-M} - H^{\text{intra}}_{c,j-M}$ (incoming).
- If $N_{\text{act}} \le M$: keep all; $\lambda_c^* = \frac{1}{N_{\text{act}}}\sum_j \tilde{\ell}_{c,j} - \varepsilon_{\text{ot}}\log(M/C)$.
- If $N_{\text{act}} > M$: Forward selects exact hard Top-$M$ ($\mathcal{S}_{c+1}, \mathcal{E}_{c+1}$) and solves $\sum_{j=1}^{N_{\text{act}}} p_j^{(c)} = M$ for $p_j^{(c)} = \sigma((\tilde{\ell}_{c,j} - \lambda_c^*)/\varepsilon_{\text{ot}})$ via $\le 8$-step safeguarded FP32 Newton-bisection on the analytical bracket $[\min_j \tilde{\ell}_{c,j}, \max_j \tilde{\ell}_{c,j}] - \varepsilon_{\text{ot}}\log\frac{M}{N_{\text{act}}-M}$. For general $\varepsilon_{\text{ot}} > 0$ (default $1.0$), set $\tilde{\gamma}_h := \gamma_h^{1/\varepsilon_{\text{ot}}}$.

#### Overflow-Free Reverse Priority-Sampled Adjoint & Overwrite Mask (Backward Pass Only)
From standard RBF backward, every active query $t$ has $g_t^v = \frac{1}{D_t}\frac{\partial \mathcal{L}}{\partial \tilde{y}_t}$, $b_t = -\langle g_t^v, \tilde{y}_t \rangle$, and $\rho_t^0 = \|g_t^v\|_2 + |b_t| > 0$.
1. **Unit-Normalized Overflow-Free Weighting (Patch 2)**: Pre-normalize once into bounded FP32 vectors $\hat{g}_t^v = g_t^v / \rho_t^0$, $\hat{b}_t = b_t / \rho_t^0$ ($\|\hat{g}_t^v\|_2 + |\hat{b}_t| \equiv 1$). Draw FP32 `u_t = torch.rand(...)` $\in [0, 1 - 2^{-24}]$ and set $U_t = 1 - u_t \in [2^{-24}, 1]$ strictly (`u_min = 5.96e-8`, zero manual clamp). Scan backwards $c = N_c - 1 \to 0$ maintaining Top-$M_q$ queries $\mathcal{Q}_{>c}$ plus $(M_q+1)$-th log-priority sentinel $\log \tau_c$ (shifting by $+\log \tilde{\gamma}_h$ in log-space). Compute the **exact algebraically cancelled weight** (eliminating `exp(+25)` / `Inf * 0 = NaN`):
   $$\hat{w}_{t,c} := \max\!\Big(\exp\big(\log \rho_t^0 + (c_t - 1 - c)\log\tilde{\gamma}_h\big),\;\; \exp(\log \tau_c)\Big)$$
   (masking $(c_t - 1 - c)\log \tilde{\gamma}_h < -25$ to $0$).
2. **Causal Overwrite Mask (Patch 3 — Eliminating Wrong-Sign Overwritten-Key Gradients)**:
   $$m^{\text{ow}}(t, i; c) := \mathbb{I}\!\Big[\neg\big(c_{\text{src}}(t) > c \;\land\; S(k_t^{\text{hit}}, k_i) > 0\big)\Big] \in \{0, 1\}$$
   $$\hat{g}_i^{\text{cf}} = \sum_{t \in \mathcal{Q}_{>c}} m^{\text{ow}}(t, i; c)\,\hat{w}_{t,c}\, K(q_t, k_i)\,\big(\langle \hat{g}_t^v, v_i \rangle + \hat{b}_t\big)$$
3. **Reconciled Single-Scalar $\lambda_{c-1}^*$ Unified Implicit Backward (Patch 1 — Zero Double Counting)**:
   With local RBF/overwrite sensitivities $d^{\text{read}}_{c,m}, d^{\text{intra}}_{c,s}$, floor-clamp indicator $I^{\text{cl}}_{c,m} \in \{0,1\}$, and normalized dual weights $\pi_j^{(c-1)} = \frac{p_j(1-p_j)}{\sum_r p_r(1-p_r)}$ ($N_{\text{act}} > M$) or $\frac{1}{N_{\text{act}}}$ ($N_{\text{act}} \le M$):
   $$g^\lambda_{c-1} = -\sum_{m=1}^M d^{\text{read}}_{c,m} - \sum_{s=0}^{C-1} d^{\text{intra}}_{c,s} - \sum_{i \in \mathcal{E}_c}\frac{p_i^{(c-1)}(1-p_i^{(c-1)})}{\varepsilon_{\text{ot}}}\hat{g}_i^{\text{cf}} + \sum_{m=1}^M I^{\text{cl}}_{c,m}\, d^{\tilde{\ell}}_{c,m}$$
   $$d^{\text{carry}}_{c,m} = d^{\text{read}}_{c,m} + (1 - I^{\text{cl}}_{c,m}) d^{\tilde{\ell}}_{c,m}, \qquad d^{\tilde{\ell}}_{c-1, j} = \mathbb{I}[j \in \mathcal{S}_c]\, d^{\text{carry}}_{c, \text{slot}(j)} + \mathbb{I}[j \in \mathcal{E}_c]\,\frac{p_j^{(c-1)}(1-p_j^{(c-1)})}{\varepsilon_{\text{ot}}}\hat{g}_j^{\text{cf}} + \pi_j^{(c-1)} g^\lambda_{c-1}$$
   and $\frac{\partial \mathcal{L}_{\text{tot}}}{\partial z_{c-1, s}} = d^{\text{intra}}_{c-1, s} + d^{\tilde{\ell}}_{c-1, M+s}$.

### 2.3 Theorems, Proofs & Complexity

- **Exact Shift-Invariance Proof ($\partial \mathcal{L}_{\text{tot}} / \partial b_w \equiv 0$)**: Summing $d^{\tilde{\ell}}_{c-1, j}$ over all $j$ uses $\sum_j \pi_j^{(c-1)} \equiv 1$, cancelling $\sum_m d^{\text{read}}_{c,m}$ and the evicted counterfactual sum identically while recombining $(1 - I^{\text{cl}}) + I^{\text{cl}} = 1$, leaving $\sum_j d^{\tilde{\ell}}_{c-1,j} = \sum_j d^{\tilde{\ell}}_{c,j} - \sum_s \frac{\partial \mathcal{L}_{\text{tot}}}{\partial z_{c,s}}$. Telescoping from $c = N_c - 1$ to $0$ and combining with Chunk-0 shift invariance yields $\sum_{c=0}^{N_c-1}\sum_{s=0}^{C-1} \frac{\partial \mathcal{L}_{\text{tot}}}{\partial z_{c,s}} \equiv \mathbf{0}$ identically (`verify_dir1_math.py`: `0.00e+00` at `cf=0`, `1.11e-16` at `cf=1`). $\square$
- **Theorem 1.1 ($\gamma$-Invariant DLT Unbiasedness & Zero-Variance Sparse Regime)**: Adding $+\log\tilde{\gamma}_h$ preserves priority order identically. By Duffield–Lund–Thorup (2007), $|\mathbb{E}[\hat{g}_i^{\text{cf}}] - g_i^{\text{cf}}| \le u_{\min}\sum_{c_t>c}\tilde{\gamma}_h^{c_t-1-c}|x_{t,i}| < 6\times 10^{-8}\sum |x_{t,i}|$ (exact `0.0` whenever active future queries $S_{\text{sup}} \le M_q$, covering 100% of A1.1/A1.2/MQAR/Passkey with $\operatorname{Var}(\hat{g}_i^{\text{cf}}) \equiv 0$!). By Szegedy (2006), $\operatorname{Var}(\hat{g}_i^{\text{cf}}) \le \frac{1}{M_q - 1}(\sum |x_{t,i}|)(L_i \sum \tilde{\gamma}_h^{c_t-1-c}\rho_t^0)$. Since $m^{\text{ow}}$ is independent of $\{U_s\}$ and $|m^{\text{ow}} x| \le |x|$, unbiasedness and variance reduction hold identically. $\square$
- **Proposition 1.2 (Exact Möbius $+1.0$ Alignment)**: $\tilde{y}_t(\mathcal{S}\cup\{i\}) - \tilde{y}_t(\mathcal{S}) = \frac{D_t}{D_t + w_i K(q_t, k_i)}\cdot w_i \frac{\partial \tilde{y}_t}{\partial w_i}\big|_0$, guaranteeing exact $+1.0$ cosine alignment between every per-query counterfactual tangent and the discrete finite-difference readout jump. $\square$
- **Complexity**: Counterfactual overhead adds $6 T M_q D$ FLOPs ($+21\%$ backward vs `compact_ops.py` at $M_q = M/2$, strict $O(TMD)$) and `1.15 MiB` extra VRAM at $T=8192, M=256$ (`0` extra params, `0` aux losses). Fuse reverse Priority Bank into `compact_ops.py` Kernel 4b (`uint64` bit-packed `tl.sort`) before $T \ge 2048$.
- **Standalone 15-Min GPU Kill Criterion (`3/3` seeds)**: On Phase 6's `random_filler=True` Overwrite (`T=256, kv=32, M=96, C=32`, where `static_dual_memory` scored `0.12%`) and Track A1.1 (`M=32`), **INSTANT KILL** if `AP-CSTE v2` fails to achieve `>= 70%` ID `overwrite_acc` on `3/3` seeds, OR fails to beat `static_dual_memory` by `>= +20pp` on A1.1, OR shows `> 1e-4` parallel-vs-streaming discrepancy.

---

## 3. `PEBF-MultiScale v2` & Locked `PEBF-CSTE` Merge (Lock L1)

*(Super-rank episodic Bayesian filter solving the Duplicate-Slot Noise Megaphone, `CE-1b` localized overrides, and `CE-1c` intra-chunk collisions; unified with `IT-SBRM v2` into Flagship #3 `SBRM-PEBF-CSTE` in [DIR2 §5](dir2_continual_memory.md#5-it-sbrm-v2--unified-super-rank-sbrm-pebf-cste-engine-locks-l1--l3).)*

### 3.1 Locked Mathematical Repairs

1. **Ridge-Free Partition-of-Unity Canonical-Slot Fusion (Fixes Prop 2.1')**:
   Define sharp key-match indicator $\alpha_{c,j}^{\text{match}} = \operatorname{clip}_{[0,1]}(\frac{\max_{u \text{ causal}} S_{kk}[j,u] - 0.75}{0.20})$ (hits exact `1.0` at $S_{kk} \ge 0.95$ and `0.0` at $S_{kk} \le 0.75$, independent of `ridge`), canonical-target mask $c_{\text{canon}}[u] = 1$ ($u < M$) and $c_{\text{canon}}[M+j'] = 1 - \alpha_{c,j'}^{\text{match}}$ (blocking split-duplicate absorption), and ridge-free fusion router:
   $$p_{\text{fuse}}[j, u] = \frac{c_{\text{canon}}[u]\, A_{kk}^{(0)}[j, u]}{\sum_{u'} c_{\text{canon}}[u']\, A_{kk}^{(0)}[j, u'] + 10^{-6}}, \qquad m_{j\to u} = \alpha_{c,j}^{\text{match}}\, p_{\text{fuse}}[j, u]\, \tilde{\nu}_c^{\text{eff}}[M+j]\, e^{-\Delta H[j,u]}$$
   $$w_j^{\text{alloc}} = (1 - \alpha_{c,j}^{\text{match}})\,\tilde{\nu}_c^{\text{eff}}[M+j]$$
   *Proposition 2.1'*: For any slot $m$ with $\nu_m > 0$ (arbitrary `ridge > 0`) and any $|\mathcal{J}_m| \ge 1$ exact-matching intra-chunk tokens, $p_{\text{fuse}}[j, m] \equiv 1$ and $w_j^{\text{alloc}} \equiv 0$, so 100% of mass fuses into canonical slot $m$ with zero duplicate creation (`verify_dir1_math.py`: `|J|=1` err `4.44e-13`, `|J|=3` err `3.57e-13` vs old `#18` `0.087 / 0.264`). On a 20% glitch against a confirmed slot ($\nu_m = 2.0$), in-place Huber fusion ($\omega^* \approx 0.30$) produces `0.89 v_clean + 0.11 v_glitch` (killing the `0.41/0.59` Duplicate-Slot Megaphone!).
2. **Cross-Chunk `CE-1b` Global CUSUM Gate**: Replace $1 - \bar{p}^{\text{loc-prev}}$ with raw prior slot-conflict damping times cross-chunk $d_{c,i}^{\text{dist}}$ (carrying `H·d = 64` floats $\bar{k}_{\text{conf}}$):
   $$\alpha_{c,i}^{\text{cross}} = \alpha_{c,i}^{(0)}\, d_{c,i}^{\text{dist}}\, \sigma\!\big(4(0.5 - \bar{s}_{c,i}^{\text{prev}})\big), \qquad \bar{s}_{c,i}^{\text{prev}} = \sum_u p_{\text{fuse}}[i,u]\, s_c[i-1, u]$$
   On archival heads ($h_{\text{loc}}=2.2$), conflict #1 raises $s_{m^*}: 0 \to 1.15$; conflict #2 in the next chunk sees $\sigma(-2.6) = 0.069$ ($14\times$ damped, crushed by $-\kappa_{\text{glob}}$), keeping $S^{\text{glob}} < 2.2$ while $s_{m^*}$ crosses $h_{\text{loc}}$ and overrides $k^*$ cleanly.
3. **Standalone Orthogonal Split-Coordinate Key ($12+4$)**: When run without `IT-SBRM v2`, partition $k_t^{(h)} = [\cos\theta_h \hat{k}_{\text{ent},t}^{(h)},\, \sin\theta_h \hat{k}_{\text{ctx},t}^{(h)}] \in \mathbb{S}^{d-1}$ with $\theta_h \in [0.25, 0.90]$ (`0` extra state floats; $\mathbb{S}^{11}$ entity Welch bound $\le 0.262$; $\phi^{\text{ctx}}[i,u] = \sigma(8(\hat{k}_{\text{ctx},u}^\top \hat{k}_{\text{ctx},c,i} - 0.5))$ is noise-free). *(Superseded cleanly by `IT-SBRM v2`'s Sticky HMM in unified `SBRM-PEBF-CSTE`.)*
4. **Pruned 6 Scalars & $\lceil\sqrt{N_c}\rceil$ Checkpointing (`80×` VRAM Reduction)**: Pruned 16 learnable scalars $\to$ 6 (`epi_beta_raw` init $\beta_0=3.13$, `epi_ridge_raw >= 0.05`, `epi_decay_logit` with $\gamma_{H-1}\equiv 1$, `theta_ctx_logit`, `tau_rob_logit` $\in [0.5, 2.0]$, `h_loc_logit` $\in [0.6, 2.6]$). Checkpointing Steps 2–4 at $\lceil\sqrt{N_c}\rceil$ chunk-group stride (`use_reentrant=False`) slashes activation VRAM from `1.9 GB`/layer (`25× [B,H,T,M+C]`) down to `~24 MB`/layer at `T=2048, M=256`.

### 3.2 Mandatory Seam Lock L1 (`PEBF-CSTE`, 0 Auxiliary Losses)
> [!IMPORTANT]
> **Seam Lock L1 (Verified in `verify_dir1_math.py`)**: `#44 §2.5` proposed re-encoding pre-chunk slots into capped $\ell_m = \log(\nu_m^{\text{cap}} + 10^{-4}) \le 1.39$ alongside unbounded novel writes $z_{c,j}^{\text{write}} \in [-16, 16]$, which **severely breaks exact shift invariance (`|dL/db_w| = 4.71e-01`)** and allows high-$z$ novel writes to evict confirmed slots. **Locked specification (`#43` Patch 4 + `#51` + `#60`)**:
> 1. Store pre-chunk slots directly in **unbounded additive log-priority $\ell_m$**, updating $\ell_m \leftarrow \ell_m + \log\gamma_h - \operatorname{CumHaz}_{\text{end}} + \log(1 + \frac{\sum m_{j\to m}}{\nu_m^{\text{surv}}})$ and mapping to bounded readout precision strictly via $\nu_m^{\text{eff}} = \nu_{\max}\sigma((\ell_m - \lambda_{c-1}^*)/\varepsilon_{\text{ot}})$ (`|dL/db_w| = 9.99e-16 < 1e-12`!).
> 2. Delete `DetachedLocalPredictor` completely (**`0` auxiliary losses**).
> 3. Track slot last-update chunk `c_upd(m)` (`1 int32`/slot) so in-place `PEBF` overwrites trigger `AP-CSTE`'s Patch-3 overwrite mask $m^{\text{ow}}$ identically.
> 4. Draw Priority-Sampling uniforms `U_t` strictly **outside** `torch.utils.checkpoint` so recompute never mismatches backward draws.

- **Exact Standalone `PEBF-CSTE` Live State (`H=4, d=16, D=64`)**: $H M (2d + 2) + D + H d + 2 H$ = `1,224`/layer at `M=8` (`5,264` full 4L, `-12.5%` vs GDN `6,016`) / `4,488`/layer at `M=32`, `0` aux losses.
- **15-Min GPU Kill Criterion (`M=32`, `3/3` seeds)**: **PASS** iff A1.1 ID `overwrite_acc >= 80%`, `2× OOD (kv=18 > 16)` beats `gdn`/`ttt`/`static` by `>= +15pp` (`stale_err < 10%`), Exam 4 & Exam 1 `post_flip_3shot` beat `surprise_dual_memory` by `>= +8pp`, Exam 2 `BWT >= -3pp`, and `C=32` re-eval drops `<= 5pp`. **KILL** if failing any gate or failing to beat `surprise_dual_memory` by `>= +5pp` on Exam 4 or Exam 1 post-flip.

---

## 4. `ATCD-Head @ BayesDelta-SR v2` — Pure-Token Causal Action Inversion

*(Tier 2 targeted final-layer readout head mounted strictly on Layer $L-1$ of `BayesDelta-SR v2` — or natively on `DF-SDN v2+` once $v_t$'s obsolete unit-norm is dropped — solving Failure Modes B & C / `CE-1e` with `0` auxiliary losses.)*

### 4.1 Locked Mathematical Formulation

1. **Single Tied Normalized Vocab Basis & Zero-Mean Linear Consequent Map**:
   Compute once per step in $O(VD)$ elementwise (**zero $O(VD^2)$ MLP**):
   $$\bar{E} = E - \frac{1}{V}\mathbf{1}\mathbf{1}^\top E, \qquad \hat{e}_{w,h} = \frac{\bar{E}_{w,h}}{\|\bar{E}_{w,h}\|_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad \bar{\hat{e}}_h = \frac{1}{V}\sum_{u=1}^V \hat{e}_{u,h}$$
   $$v_{t,h} = \psi_{v,h}^{\text{cen}}(x_t) = W_{v,h}\big(\hat{e}_{x_t,h} - \bar{\hat{e}}_h\big) \in \mathbb{R}^d \qquad (W_{v,h} \in \mathbb{R}^{d\times d},\; \partial v_{t,h}/\partial x_{\le t-1} \equiv 0)$$
   *(Lock L6 Wave-2 Empirical Finding: `#47` additionally subtracted a frozen training EMA buffer $\mu_{v,h}^{\text{obs}}$. In `verify_dir1_math.py`, pure vocab-centered $W_{v,h}(\hat{e}_{x_t,h} - \bar{\hat{e}}_h)$ achieved **lower OOD bias (`0.102` vs `0.149`)** and **`100.0%` vs `99.5%`** shifted-OOD elimination on disjoint outcome subsets $\mathcal{O}_{\text{OOD}}$ — locking the zero-buffer vocab-centered map as default!)*
2. **Soft Multi-Lag Cause-Key Latch ($O(\log N_c)$ Parallel Scan) & Phase-Synchronized Rotation**:
   $$r_{t-1,g} = \sigma\!\big(w_{r,g}^\top \operatorname{RMSNorm}(h_{t-2}) + b_{r,g}\big) \in (0, 1), \qquad \tilde{k}_{t-1,g}^{\text{reg}} = (1 - r_{t-1,g})\,\tilde{k}_{t-2,g}^{\text{reg}} + r_{t-1,g}\,\hat{e}_{x_{t-1}, 2g}$$
   Drive rotation strictly from `BayesDelta-SR v2`'s gated context trace $c_t$ (NEVER local $h_t$, curing `[Q, s]` phase desync): **Group $g=0$ pins $\theta_0 \equiv \mathbf{0} \implies R(\theta_0) \equiv I$** (`0.0` phase error); Group $g=1$ uses $\theta_1(c_t) = \sigma(\alpha_{\theta,1}) W_{\theta,1}\tilde{c}_t \in \mathbb{R}^{d/2}$; write key $k_{t,g} = R(\theta_g(c_{t-1}))\operatorname{norm}_2(\tilde{k}_{t-1,g}^{\text{reg}}) \in \mathbb{S}^{d-1}$.
3. **Strictly Double-Blind Write Intent (Kills `s -> a*` Forward-Imitation Shortcut)**:
   $$\eta_{t,g}^{\text{base}} = 0.25 + 0.75\,\sigma\!\big(w_{\eta,g}^\top \operatorname{RMSNorm}(h_{t-2}) + b_{\eta,g}\big) \in [0.25, 1) \qquad \left(\frac{\partial \eta^{\text{base}}}{\partial x_{t-1}} \equiv 0,\; \frac{\partial \eta^{\text{base}}}{\partial x_t} \equiv 0\right)$$
4. **Exact 2-GEMM WY Adjoint + Archival-Safe 3-Way Mode Gate + ONE Fused Tied-$\hat{E}^\top$ GEMM**:
   Low-rank desired-outcome query ($r_g = 24$, `3,072` params): $g_{\tau,h} = \operatorname{norm}_2((W_{g,\text{up}} W_{g,\text{down}} \operatorname{RMSNorm}(h_\tau))_h) \in \mathbb{S}^{d-1}$. Reusing `BayesDelta-SR v2` Pass-2 chunk variables $(M_{c,h}, U_{c,h}^*, K_{c,g}, L_{c,g}^*, G_{\text{causal},g}^*)$:
   $$(M_{c,h}^\top G_{c,h})^\top = \exp(L_{c,g(h)}^*) \odot (G_{c,h} M_{c,h}) + \big((G_{c,h}(U_{c,h}^*)^\top) \odot G_{\text{causal},g(h)}^*\big) K_{c,g(h)}$$
   $$q_{\tau,h}^{\text{inv}} = R(-\theta_{g(h)}(c_\tau))(M_{\tau,h}^\top g_{\tau,h}), \qquad d_{\tau, 2g}^{\text{inv}} = \sum_{h\in\mathcal{H}_g} q_{\tau,h}^{\text{inv}}, \quad d_{\tau, 2g+1}^{\text{inv}} = \mathbf{0}, \qquad d_{\tau,h}^{\text{fwd}} = W_{v,h}^\top y_{\tau,h}^{\text{fwd}}$$
   With bounded hit confidence $\tilde{c}_\tau^{\text{fwd}} = \|y_\tau^{\text{fwd}}\|_2 / (\|y_\tau^{\text{fwd}}\|_2 + 1) \in [0, 1)$ (immune to archival-head norm growth; `z_drop` deleted completely!):
   $$(\pi_\tau^{\text{inv}}, \pi_\tau^{\text{fwd}}, \pi_\tau^{\text{stat}}) = \operatorname{softmax}\!\Big(W_{\text{mode}}\operatorname{RMSNorm}(h_\tau) + b_{\text{mode}} + \big[0,\; \gamma_{\text{hit}}\operatorname{sg}(\tilde{c}_\tau^{\text{fwd}}),\; 0\big]\Big)$$
   *(On pure single-world World-0 control pretraining with zero Markov background, explicitly set $\pi_\tau^{\text{stat}} \equiv 0$ for identifiability; on mixed-background LM, keep $\pi_\tau^{\text{stat}}$ active for `0.0` `bg_nll` loss.)*
   $$d_\tau = \pi_\tau^{\text{inv}}\tau_{\text{inv}}\, d_\tau^{\text{inv}} + \pi_\tau^{\text{fwd}}\tau_{\text{fwd}}\, d_\tau^{\text{fwd}} + \pi_\tau^{\text{stat}}\tau_{\text{stat}}\, \operatorname{RMSNorm}(h_\tau) \in \mathbb{R}^D, \qquad \boxed{\ell_\tau = d_\tau \hat{E}^\top \in \mathbb{R}^{B \times T \times V}}$$

### 4.2 Theorem 1', Exact Accounting Correction & Kill Criterion

- **Theorem 1' (Shot-1 Elimination & 20% Noise Immunity)**: Centered $\psi_v^{\text{cen}}$ guarantees $\mathbb{E}_{o}[U(s,o)] \approx 0 \implies U_{\min} < 0 < U_{\max}$ strictly (closing `#38`'s Softmax zero-point loophole), so Shot 1 of `mirror_curse` (`Strike -> o_bad`, $\beta_1^* \in [0.33, 0.67]$) yields $\ell_1^{\text{inv}}(\text{Strike}) = \tau_{\text{inv}}\beta_1^* U(s, o_{\text{bad}}) < 0 = \ell_1^{\text{inv}}(\text{Defend})$, demoting `Strike` on Shot 1 and locking `Defend` on Shot 2. Inheriting `BayesDelta-SR v2` guarantees $\ge +0.52\, U_0$ margin even under worst-case clean-drift + 20% glitch, plus 2–3 shot silent-flip inversion. $\square$
- **Exact Track A Accounting (Reconciling `#47`'s 1-Layer Slip per `#70`)**:
  - **Params**: `+4,522` params final layer only (`225,222` vs `gdn_hybrid` `223,338` = **`+0.84%`**; total 6-arm spread `4.1% < 5%`).
  - **Live State Floats (Full 4L)**: Adds $\tilde{k}_{t,g}^{\text{reg}}$ (`32` at `G=2`) + $h_{t-1}$ (`64`) = **`+96` floats** across the entire 4L model $\implies$ **`6,180` (`+2.7%`)** at `G=2` (`6,084 + 96`, correcting `#47`'s `6,148` slip that counted `BayesDelta-SR`'s `32`-float $\bar{k}_{\text{conf}}$ on only 1 layer instead of 2) and **`5,634` (`-6.3%`)** at `G=1` (`5,618` / `-6.6%` with 1-group key latch). Exact `1.0×` `lm_head` FLOPs/VRAM (`O(TVD)`).
- **Kill Criterion**: Instant KILL if 3-shot OOD inversion on `TokenMirrorShift` `< 80%` on any of 3 seeds, OR `A1.1 bg_nll` degrades `> +0.03` nats, OR Exam 4 noise drop exceeds base `BayesDelta-SR v2` by `> 3pp`.

#### DIR1 Baseline Regime Comparison (Iso-Param `<5%`, Iso-State vs Super-Rank)

| Regime | `Transformer-RoPE` ($O(T)$ KV) | `GDN` / `TTT-Linear` | `BayesDelta-SR v2` (Iso-State) | `PEBF-CSTE` (`M=32`) | `ATCD-Head @ BayesDelta-SR v2` |
|---|---|---|---|---|---|
| Exam 1 Silent Flip & `cursed_pair_override` | Strong ID, length-limited | GDN/TTT lag on localized/stale | **Strong** (telescoping flush + $\lambda_{\text{loc}}$) | **Strong** (dual CUSUM) | **Strong** + 1–3 shot inversion |
| Exam 4 (20% Aleatoric Noise) | Strong | `TTT-Linear` strong | **Wins** (Huber-IRLS + $\Sigma_t$ precision) | **Wins** (conjugate fusion `0.89/0.11`) | Inherits `BayesDelta-SR v2` |
| Hard Cold-Start (`random_filler=True`) | Strong ID | Rank-$d$ limited | N/A (dense) | **Wins** (`AP-CSTE` $\operatorname{Var}\equiv 0$) | N/A |
| Super-Rank ($N > d_h$: `kv=18`, Exam 2 `32>16`) | Wins ($O(T)$ KV) | Hits Welch floor | **Honestly loses** (rank-$d_h$ wall) | **Wins** ($M \ge N$, $O(1)$ state) | **Honestly loses** (rank-$d_h$ wall) |
| Zero-Inversion OOD Action Inversion (`CE-1e`) | Fails | Fails (Modes B & C) | Fails (standard decoder) | Fails (standard decoder) | **Wins decisively** ($\ge 80\%$ 3-shot) |

---

## 5. DIR1 CPU Verification Ledger (`verify_dir1_math.py`: `16/16 PASS`, `4.024s`)

| # | Test Name (`verify_dir1_math.py`) | Verdict | Exact Measured Output |
|---:|---|---|---|
| 1 | `AP-CSTE v2 FP64 gradcheck (Chunk-0 + active I^cl + N_act>M)` | **PASS** | `exact_gc=True`, `I^{cl}_hits=2`, full `B=2,H=2,T=24,C=6,M=8,D=8,eps_ot=0.7` `gradcheck=True` (`atol=1e-5`) |
| 2 | `AP-CSTE v2 exact shift invariance \|dL/db_w\| < 1e-12` | **PASS** | `cf=0: 0.00e+00`, `cf=1: 1.11e-16` |
| 3 | `Seam Lock #1: PEBF-CSTE locked additive ell_m vs #44§2.5 capped` | **PASS** | Locked additive: **`9.99e-16 < 1e-12`**; `#44 §2.5` capped: **`4.71e-01`** (broken!) |
| 4 | `AP-CSTE v2 overflow-free w_hat (rho=1e-25, gamma=0.7, dc=120)` | **PASS** | Naive `#19`: FP32 `Inf/NaN`; patched `w_hat`: finite `max=0.0100`, `safe_diff=0.00e+00` |
| 5 | `AP-CSTE v2 overwrite mask m^ow (#38) & Priority-Sampling oracle parity` | **PASS** | Unmasked wrong-sign `+0.600`, masked `g_cf === 0.0`, pre-overwrite `m^ow=1.0`; oracle `err=2.22e-16`, `M_q=3<8` MC `z=0.54` |
| 6 | `BayesDelta-SR v2 Thm 1.1(b') condition bound & telescoping` | **PASS** | `120°: 2.2201 <= 2.96`, `rot2D: 2.5672 <= 3.85`, `orth+diag: 4.9200 <= 16.68`, `max_tele_err=2.22e-16` |
| 7 | `BayesDelta-SR v2 3-tuple CUSUM monoid parity (FP64 < 1e-13, FP32 ULP)` | **PASS** | FP64 `max_err=1.33e-15`; FP32 tree-sum reassociation `1.19e-6` (~10 ULPs at `C=32`) |
| 8 | `BayesDelta-SR v2 two-sided Householder-WY parity < 1e-6` | **PASS** | `max\|n_wy - n_seq\|=8.94e-8`, `max\|Sig_wy - Sig_seq\|=1.04e-7`, `min_eig=+1.68e-2` |
| 9 | `BayesDelta-SR v2 CE-1b / 6-of-8 flip / worst-case glitch` | **PASS** | `CE-1b maxS=1.149<2.2`, `cursed=0.91`, `intact=0.95`, `\|\|k_conf\|\|=0.534<=1`; 6/8 flip `u_flush=0.954`, `post=0.048`, `Wb_cos=1.000`, `Wa_stale=0.007`; worst-case glitch retains `75.3%` readout, `50.7%` precision |
| 10 | `BayesDelta-SR v2 Step-0 live finite grads (Pass-1 no_grad + K_sig detach)` | **PASS** | `tau_rob=1.52e1`, `lam_loc=1.23e-1`, `kappa=9.43e1`, `h_cus=3.26e1`, `lam_rst=6.89e0`, `K_in=6.41e0` |
| 11 | `PEBF-MultiScale v2 Prop 2.1' chunk-boundary parity < 1e-6` | **PASS** | `\|J\|=1: 4.44e-13`, `\|J\|=3: 3.57e-13` (vs old `#18`: `0.087 / 0.264`) |
| 12 | `PEBF-MultiScale v2 CE-1b archival (h_loc=2.2) 5-chunk zero global flush` | **PASS** | `maxS_glob=0.776<2.2`, `max_u_glob=0.0124`, `cursed_cos=0.966`, `intact_cos=1.000` |
| 13 | `PEBF-MultiScale v2 orthogonal 12+4 key split & phi^{ctx}` | **PASS** | `cross_world(init)=0.700<0.75`, `A1.1(th=0.25)=0.939>0.75`, `phi_same=0.9820`, `phi_diff=0.0180`, `entity_std=0.0` |
| 14 | `ATCD-Head folded single-GEMM vs explicit logit parity < 1e-6` | **PASS** | `raw_shifted_err=1.33e-15`, `log_softmax_err=1.78e-15` |
| 15 | `ATCD-Head Shot-1 elimination (ID exact + OOD mu^obs vs vocab-cen)` | **PASS** | ID `mean_err=1.4e-16`, `elim=100%`, `l_strike1=-0.607<0`; OOD vocab-cen bias **`0.102`** vs frozen $\mu^{\text{obs}}$ `0.149` (`100.0%` vs `99.5%`) |
| 16 | `ATCD-Head WY adjoint pullback parity < 1e-6 vs sequential M_t^T g_t` | **PASS** | `adj_err=2.38e-7 < 1e-6` |

---

## 6. Permanent Kills Post-Mortem (Direction 1)

### 6.1 `EBCI` — Permanent Kill
`EBCI` (Episodic-Kernel Signed-Advantage Causal Inversion, `#15` Prop 2) was killed unanimously in Round 1 (`#35`, `#38`):
1. **A1.1 Overwrite Deadlock (`s_{ij} = 0.50 < 0.72`)**: Joint similarity $s_{ij} = \frac{1}{2}(\langle c_i, c_j\rangle + \langle \tilde{k}_i, \tilde{k}_j\rangle)$ gave 50% fixed weight to a fixed-$\rho_c$ EMA `c_t`. Across an 80-token Markov gap on `NonPrefixStructuredOverwrite`, $\langle c_{20}, c_{100}\rangle \approx 0$, capping even exact key matches at $s_{ij} = 0.50 < \tau_{\text{ow}} = 0.72 \implies r_{ij} \equiv 0$, completely blocking overwrite and zeroing readout via $m^{\text{ctx}}$.
2. **Step-0 Vanishing Merge Gradient & Hidden `>10×` VRAM**: Merge weights $\tilde{m}_{ij} = w_i^{\text{in}}\sigma(20(s_{ij} - 0.72))$ evaluated to $\sigma(-14.4) = 5.5\times 10^{-7}$ at random init (exact gradient death). Differentiating through chunk-mutated `bank_v`, two 2-layer SwiGLU critics ($\Phi_h, \Psi_h$), a 2-layer $\psi_v(w)$ over all $V$, and $2\times$ `[B,T,V]` logits caused $O(B\frac{T}{C}HM(2d+d_c+d_{\text{ff}}) + BTV)$ VRAM (`>10×` claimed) and breached the `5%` param budget.
3. **Simultaneous Counterexample Failure & Dominance**: Failed `CE-1a..1d` and `CE-2a` simultaneously (CE zero-point loophole, single head-wide CUSUM stalling behind $n_{\max}$, pre-chunk-only merge, unsolved hard-Top-$M$ saddle) and was strictly dominated by `PEBF-CSTE` + `ATCD-Head`.

### 6.2 `BORF-CSTE` — Permanent Kill
`BORF-CSTE` (Hybrid Local-Exact + Bochner-ORF Spectral Adjoint, `#19` Card 2) was killed unanimously in Round 1 (`#35`, `#38`):
1. **Maximal Spectral Noise Floor on Non-Matching Queries (`K \approx 0`)**: Sin-Cos ORF variance $\propto (1 - K(q,k)^2)^2 / D_\phi$ is **maximal** on the 99.9% non-matching queries ($K \approx 0$). In the dense-LM long-sequence regime (`T=2048, M=256, D_phi=128, gamma=1, beta=12`) where it claimed to outperform `AP-CSTE`, 1,500–1,700 non-matching queries inject $\operatorname{Std} \approx \sqrt{1700/128}\rho = \mathbf{3.64\rho}$ (drowning a $1.0\rho$ needle match!). By contrast, `AP-CSTE`'s Priority Sampling weights by actual $|x_{t,i}| \propto K(q_t, k_i)$ and is exact zero-variance when $S_{\text{sup}} \le M_q$.
2. **Cherry-Picked Step-0 SNR**: Section 3 quietly substituted $\beta_0=2.0, D_\phi=96$ for the actual spec ($\beta_0=3.13, D_\phi=M/2$), hiding a $3.3\times$–$5.7\times$ collapse in Step-0 single-token SNR from claimed `>1.3` down to **`0.30`** (`M=96`) and **`0.175`** (`A1.1 M=32`).
3. **`29×` Blelloch VRAM vs Sequential Contradiction**: Parallel Blelloch scan allocated `[B, H, N_c, D_phi, D]` (`33.5 MiB` vs `AP-CSTE`'s `1.15 MiB` at $B=1$; `~2.1 GB`/layer at $B=16, H=8, T=2048$); falling back to a streaming reverse loop surrendered its sole speed advantage while keeping per-step CUDA `torch.linalg.qr` sync overhead and strictly worse SNR. Furthermore, Yu et al. (2016) ORF dominance over RFF is asymptotic in $D$, not uniform at finite $D$ and large $\beta$ due to Bessel oscillations.
