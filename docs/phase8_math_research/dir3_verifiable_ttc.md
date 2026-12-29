# Direction 3 Deep Derivation & Falsification Appendix: Structurally Monotone Primal-Dual Planning, Equilibrium Credit & Open-Loop Verification

> **Parent Blueprint**: [`docs/28_phase8_pure_math_blueprint.md`](../28_phase8_pure_math_blueprint.md)  
> **Blackboard Foundation**: [`docs/23_phase8_math_blackboard.md`](../23_phase8_math_blackboard.md) Part 2 (Pillar 3) | **Sprint 1 Kill Baseline**: [`docs/24_phase8_sprint1_track_b_kill_and_track_a_ready.md`](../24_phase8_sprint1_track_b_kill_and_track_a_ready.md) (`0/3` seeds)  
> **CPU Verification**: [`scripts/phase8/math_verify/verify_dir3_math.py`](../../scripts/phase8/math_verify/verify_dir3_math.py) (`13/13 PASS`, `3.529s`)  
> **Disposition**: **4 Revised/Open-Loop Components SURVIVE (Unified into Flagship #4)** (`MS-PDHG v2`, `T-GMRES(m=8, mu=2e-3) + R=1 Proj`, Open-Loop `PD-ALCE v2`, Open-Loop `SC-BPC v2`) | **2 Full Proposals + All Closed-Loop Verifier Feedback Loops PERMANENTLY KILLED** (`HIT-DEQ` [`R=1 Proj` salvaged], `KV-PIF`, `PD-ALCE` $\lambda$-integrator, `SC-BPC` rotating injection).

---

## 0. Root Mathematical Dichotomy & Lemma 0 (Why Sprint 1 Track B Died on Both Sides)

Sprint 1 Track B (`DepthStratifiedMaze`, [`docs/24`](../24_phase8_sprint1_track_b_kill_and_track_a_ready.md)) revealed a sharp mathematical dichotomy — not a hyperparameter tuning failure:
1. Unconstrained BPTT (`rcot_unconstrained`) achieved `97.7% val_id@R4` and `21.8% ood_med@R8` via `min_kl`, but suffered radial blowup (`mean_h_norm: 2.59 -> 12.05`) and `0.0% ood_deep`.
2. Convex norm-locked `contractive_loop_v2` held `mean_h_norm in [0.961, 0.998]`, yet rotated angularly on $\mathbb{S}^{d-1}$ into spurious fixed points (`59.9% -> 8.1%`, `0.0% ood_deep`) because norm-boundedness does not eliminate skew-symmetric Jacobian curl $\frac{1}{2}(J_T - J_T^\top)$, while detached-warmup truncated BPTT severed multi-hop credit.
3. Intrinsic convergence (`min_delta` / `min_kl`) vanished identically at wrong attractors, yielding `within_maze_delta_spearman_rho = -0.91` on `ood_deep`.
4. Uniform Euclidean contraction ($\|J_h\|_2 \le q < 1$, Round 1 $\gamma = 0.85$) suffers **exponential spatial screening**:

**Lemma 0 (Exponential Spatial Screening of Uniform Contractions).**
*Let $h^{(r+1)} = T_\theta(h^{(r)}; x_0)$ ($h^{(0)} = \phi_0(x_0)$, $0$-local, $\|J_{\phi_0}\|_2 \le L_0$) have $k$-hop local sensitivity in $h$ and $k_0$-hop local sensitivity in $x_0$ ($\|J_{x_0}\|_2 \le L_{x_0}$). If $\|J_h(h; x_0)\|_2 \le q < 1$ uniformly, then for ANY token pair $(i, j)$ at graph distance $d_G(i,j) = L > k_0$ and EVERY depth $r \ge 1$:*
$$\left\|\frac{\partial h_i^{(r)}}{\partial x_{0,j}}\right\|_2 \le L_0 q^r \mathbb{I}(rk \ge L) + L_{x_0}\sum_{m = m_{\min}}^{r-1} q^m \le \left(L_0 + \frac{L_{x_0}}{1-q}\right) q^{\lceil (L - k_0)/k \rceil}, \qquad m_{\min} := \left\lceil\frac{L - k_0}{k}\right\rceil$$
*Proof*: Unrolling $S^{(r)} = \frac{\partial h^{(r)}}{\partial x_0} = (\prod_{t=0}^{r-1} J_h^{(t)}) J_{\phi_0} + \sum_{s=0}^{r-1}(\prod_{t=s+1}^{r-1} J_h^{(t)}) J_{x_0}^{(s)}$, any product with $m < m_{\min}$ factors of $k$-local $J_h$ has support radius $mk + k_0 < L$, so its $(i,j)$ block $P_i(\cdot)P_j^\top$ vanishes identically; every surviving term satisfies $\|P_i(\prod J_h) J_{x_0} P_j^\top\|_2 \le q^m L_{x_0}$. Summing the geometric tail yields the bound (at $L=22, k=1, q=0.85$: $0.85^{22} = \mathbf{0.028}$ even as $r \to \infty$!). $\square$

**Resolution**: Escaping Lemma 0 without angular drift requires sitting at the **unit nonexpansive edge** ($\|J_T\| = 1$ on macroscopic wavefront modes, $\xi = \infty$) with **Kelvin–Voigt spatial dissipation** (damping grid-scale noise in $O(1)$ steps while vanishing as $O(1/L^2)$ on scale-$L$ wavefronts) AND **structural Fejér monotonicity** holding for every $\theta \in \mathbb{R}^P$ under unconstrained AdamW + BF16.

---

## 1. `MS-PDHG v2` — Moreau-Schur Primal-Dual Hyperbolic Operator (Lock L5)

*(Flagship #4 Core Operator — `218,322` params [`0.982×` `static_iso_param`], `N·D` exact `1.00×` Iso-State, `0.414×` per-step FLOPs [`15.07M`], `0` auxiliary losses.)*

### 1.1 Locked Mathematical Formulation

Partition recurrent state $z^{(r)} = (u^{(r)}, v^{(r)}) \in \mathbb{R}^{N \times d} \times \mathbb{R}^{N \times d}$ with $d = D/2$ (`7,776` floats at Track B $N=81, D=96$), initialized $u^{(0)} = W_{u0} x_0, v^{(0)} = W_{v0} x_0$ (or $0$ if $R=1$ Proj is ablated).

1. **Batched FP32 Householder-Orthogonal Group Bank (`HOGB`, Exact $\|W\|_2 \le 0.98$, Zero $O(D^3)$ SVD)**:
   Materialized **once per batch** in FP32 (`u: [g, p, d]`, `gamma: [g, d]`, `eta: [d]` in AdamW `no_decay`; $p = 12$ fixed, vectorized across all $g$ groups with zero loop over $g$, costing $4 p d_{\text{ff}} d = 0.75\text{M}$ FLOPs/batch, `<0.03 ms`):
   $$\hat{u}_{k,m} = \frac{u_{k,m}}{\sqrt{\|u_{k,m}\|_2^2 + 10^{-8}}}, \qquad Q_k = \prod_{m=1}^{p}\big(I_d - 2\hat{u}_{k,m}\hat{u}_{k,m}^\top\big), \qquad \Sigma_{k,j} = 0.98\,\sigma(\eta_j)\sqrt{\operatorname{softmax}_k(\gamma_{\cdot, j})_k}$$
   $$W = \operatorname{concat}_k\big(Q_k \operatorname{diag}(\Sigma_k)\big) \in \mathbb{R}^{(gd)\times d} \qquad (\|W\|_2 \le 0.98 \;\forall \theta \in \mathbb{R}^P)$$
   Cast `W.to(bf16)` once for all $R$ Tensor-Core GEMMs (`0.98` safely absorbs BF16 rounding: verified `max_bf16 = 0.981781 < 1.0`).
2. **Pre-Loop Row-Shifted Schur Coupling $\mathcal{K}_\theta(x_0)$ & Exact Adjoint (Computed Once in FP32)**:
   For $H$ heads ($d_h = d/H$), $W^{(h)}_{ij} = \exp(S^{(h)}_{ij}(x_0) - \max_{j'} S^{(h)}_{ij'}(x_0))$, $r_i^{(h)} = \sum_j W^{(h)}_{ij} + 10^{-6}$, $c_j^{(h)} = \sum_i W^{(h)}_{ij} + 10^{-6}$, $\tilde{A}^{(h)}_{ij} = W^{(h)}_{ij} / \sqrt{r_i^{(h)} c_j^{(h)}}$. With HOGB stacked $V_{\text{both}} = [V_{\text{msg}}; V_{\text{self}}] \in \mathbb{R}^{2d \times d}$ ($g=2$) and mixing angles $\theta_h$ ($\alpha_h = \cos\theta_h, \beta_h = \sin\theta_h$, init $-\pi/4$):
   $$(\mathcal{K}_\theta(x_0)\, u)^{(h)} = \alpha_h \tilde{A}^{(h)}(x_0)(V_{\text{msg}} u)^{(h)} + \beta_h (V_{\text{self}} u)^{(h)}, \qquad \mathcal{K}_\theta(x_0)^\top v = V_{\text{msg}}^\top \operatorname{concat}_h\!\big(\alpha_h (\tilde{A}^{(h)})^\top v^{(h)}\big) + V_{\text{self}}^\top \operatorname{concat}_h\!\big(\beta_h v^{(h)}\big)$$
3. **Closed-Form Compact-Domain Moreau Prox with Cancellation-Free FP32 $\sigma_{16}$ ($B = 64$, Lock L5)**:
   Precompute input-conditioned gates once from $x_{0,i}$: $\Lambda_i = \operatorname{diag}(\sigma(W_\lambda x_{0,i}+b_\lambda))$, $s_i = \sigma(W_s x_{0,i}+b_s)$, $b_i, c_i$. Use $C^2$ flat-interior smooth box $\sigma_B(z)$ with **$B = 64.0$** ($\sigma_B'(z) \equiv 1$ on $[-32, 32]$, supporting unit edge cost $c=1.0$ up to $L_{\text{opt}} \le 64$ without box clipping!) and **cancellation-free FP32 sharp smooth box-prox $\sigma_{16}(z) \in (0, 1)$** ($\gamma = 16.0$; Lock L5 prevents naive BF16 ULP breakdown `[0.75, 1.12]` for $z > 20$!):
   $$\sigma_{16}(z) := \begin{cases} \dfrac{1}{16}\Big(\operatorname{softplus}\big(16(z + 0.5)\big) - \operatorname{softplus}\big(16(z - 0.5)\big)\Big) & z < 0 \\ 1 + \dfrac{1}{16}\Big(\operatorname{softplus}\big(-16(z + 0.5)\big) - \operatorname{softplus}\big(-16(z - 0.5)\big)\Big) & z \ge 0 \end{cases}$$
   $$P_\theta(y_i; x_{0,i}) := \Lambda_i\,\sigma_B(y_i + c_i) + (I - \Lambda_i)^{1/2} W^\top\!\Big(s_i \odot \sigma_{16}\!\big(W(I - \Lambda_i)^{1/2} y_i + b_i\big)\Big)$$
   Exact symmetric Jacobian $0 \preceq J_P(y_i) \preceq I$ on compact range $\overline{B(0, R_{\max})}$ $\implies$ exact Moreau proximal operator $P_\theta \equiv \operatorname{prox}_{\phi_\theta}$ (Moreau 1965) with $K_{\text{in}} = 1$. *(1-line GPU ablation: test hard-clip $\gamma = \infty$, $\operatorname{clip}_{[0,1]}(z+0.5)$, specifically comparing checkpointed BPTT vs `T-GMRES` at tight LP vertices.)*
4. **Pure Markov Primal-Dual Step $T_{\text{PDHG}}$**:
   With $\tau = \rho_{\max} e^\kappa, \sigma = \rho_{\max} e^{-\kappa}$ ($\rho_{\max} = 0.90$, $\kappa = 1.5\tanh(\tilde{\kappa}) \in (-1.5, 1.5)$, locking $\tau\sigma \equiv 0.81 < 1$ identically), carry $(u^{(r)}, v^{(r)})$ in FP32:
   $$u^{(r+1)} = P_u\!\big(u^{(r)} - \tau \mathcal{K}_\theta(x_0)^\top v^{(r)};\; x_0\big), \qquad \bar{u}^{(r+1)} = 2 u^{(r+1)} - u^{(r)}, \qquad v^{(r+1)} = P_v\!\big(v^{(r)} + \sigma \mathcal{K}_\theta(x_0)\,\bar{u}^{(r+1)};\; x_0\big)$$
   Readout: $\hat{y}^{(r)} = W_{\text{out}}\operatorname{RMSNorm}_{\text{final}}(\operatorname{concat}(u^{(r)}, v^{(r)}))$. **Objective**: Pure task loss $\mathcal{L}_{\text{task}}$ (`0` aux losses).

### 1.2 Theorem 1 (Exact Schur Bound, Fejér Convergence, Ballistic Waves, LP Witness & BPTT Bound)

**Theorem 1.** *For every $\theta \in \mathbb{R}^P$ and every input $x_0$:*
1. **(Exact Schur Bound)**: By Cauchy–Schwarz, $|\langle y, \tilde{A}^{(h)} x\rangle| < \|y\|_2\|x\|_2 \implies \|\tilde{A}^{(h)}\|_2 < 1$ even on star graphs; $\|V_{\text{both}}\|_2 \le 0.98$ yields $\|\mathcal{K}_\theta(x_0)\|_2 < 0.98 < 1$.
2. **(Sion Minimax Existence & Global He–Yuan Fejér Convergence — Kills `CE-3a`)**: Metric $M_- := \begin{pmatrix}\tau^{-1} I & -\mathcal{K}^\top \\ -\mathcal{K} & \sigma^{-1} I\end{pmatrix} \succ 0$ obeys $(1-\rho_{\max})\min(\tau^{-1},\sigma^{-1}) I \preceq M_- \preceq (1+\rho_{\max})\max(\tau^{-1},\sigma^{-1}) I$. Compact convex $\operatorname{dom}(\Phi_\theta), \operatorname{dom}(\Psi_\theta^*)$ guarantee $\mathcal{Z}^* = \operatorname{Saddle}(\mathcal{L}_\theta) \neq \emptyset$ by Sion's Minimax Theorem (1958). Exact He–Yuan (2012) firm nonexpansiveness holds for all $z, \tilde{z}$:
   $$\|T_{\text{PDHG}}(z) - T_{\text{PDHG}}(\tilde{z})\|_{M_-}^2 \le \|z - \tilde{z}\|_{M_-}^2 - \|(z - T_{\text{PDHG}}(z)) - (\tilde{z} - T_{\text{PDHG}}(\tilde{z}))\|_{M_-}^2$$
   Setting $\tilde{z} = z^*$ gives strict Fejér monotonicity and global Opial convergence $z^{(r)} \to z^* \in \mathcal{Z}^*$ — **zero angular drift, zero limit cycles, zero $R \to \infty$ collapse**.
3. **(Undamped $O(L_{\text{opt}})$ Kelvin–Voigt Ballistic Waves — Kills Lemma 0 `CE-3b`)**: In the flat interior, eliminating $v$ yields $u^{(r+2)} - 2 u^{(r+1)} + u^{(r)} = -\tau\sigma \mathcal{K}^\top\mathcal{K}(2 u^{(r+1)} - u^{(r)})$ with roots $\lambda = (1-a) \pm i\sqrt{a(1-a)}$ ($a = \rho_{\max}^2 \mu^2$, $|\lambda| = \sqrt{1-a}$, $\sin\phi = \rho_{\max}\mu$). On a 1D chain ($\mu(k) = \sin(k/2)$): ballistic group speed $v_g = \frac{\rho_{\max}}{2} = \mathbf{0.45}$ edges/step ($R_{\text{wave}} = O(L_{\text{opt}})$), cumulative survival $|\lambda|^{R_{\text{wave}}} = \exp(-O(1/L)) \xrightarrow{L\to\infty} \mathbf{1}$, while high-frequency grid noise ($\mu \approx 1$) damps at $\sqrt{1 - 0.81} = \mathbf{0.436}$/step!
4. **(Repaired Dilogarithm Shortest-Path LP Witness — Fixing `#53` Entropic Smearing)**: Inverting $v = \sigma_\gamma(z)$ gives $z = v - \frac{1}{2} + \frac{1}{\gamma}\log\frac{1 - e^{-\gamma v}}{1 - e^{-\gamma(1-v)}}$ and exact Moreau dual gap $\Delta B_\gamma = \frac{\pi^2}{3\gamma^2} - O(e^{-0.5\gamma}/\gamma^2)$ (`0.01285` at $\gamma=16$, $7.5\times$ below `sigmoid(4z)`'s `0.0966`). On $L_1=22$ vs $L_2=24$ ($c=1.0, \sigma=0.90, \gamma=16, x = \frac{\sigma\gamma c\Delta L}{L_1+L_2} = 0.6261$): total entropic bonus is `0.314 < 1.0`, equilibrium detour flow is $\epsilon^* = -\frac{1}{16}\log(1 - e^{-x}) = \mathbf{4.78\%}$ (**`95.22%` shortest-path concentration** vs `sigmoid(4z)` smearing `21.42% / 35.92%`), and equilibrium derivative stays live at $\sigma_{16}'(z^*) = e^{-x} = \mathbf{0.535 \gg 0}$!
5. **($R$-Independent BPTT Jacobian Bound)**: $\|J_{T_{\text{PDHG}}}\|_{M_-} \le 1 \implies \|\prod_{t=s}^{R-1} J_T^{(t)}\|_2 \le \sqrt{\operatorname{cond}(M_-)} \le \sqrt{\frac{1+0.90}{1-0.90}} e^{|\kappa|} = \mathbf{4.36\, e^{|\kappa|}}$. $\square$

- **Exact Step-0 Spectral Bound**: At Step 0 ($\Lambda_i=0.5, s_i=0.5, \sigma_{16}'(0)=0.9993, \|W\|_2 \le 0.49 \implies J_P \preceq 0.560 I$), the exact $2\times 2$ block $G(\mu)$ has $\operatorname{tr}=2\beta(1-\beta a), \det=\beta^2(1-a)$, giving **$\rho(J_T) \le 0.560$ globally** ($0.560^{16} = 9.3\times 10^{-5}$; CPU verified `rho = 0.5452`).
- **Honest Fatal Weaknesses**: (1) Fixed-$x_0$ $\mathcal{K}_\theta(x_0)$ cannot perform state-dependent dynamic $Q(h)K(h)^\top$ pointer-chasing; (2) CFL factor-of-2 speed ($v_g = 0.45 \implies R \approx 48$ for $L_{\text{opt}}=22$, still $0.44\times$ FLOPs of RCoT@24); (3) global convergence does not by itself guarantee training on $L_{\text{opt}} \le 10$ aligns $z^*$ on $L_{\text{opt}} \in [16, 22]$.
- **15-Min GPU Kill Criterion (Stage 4 Solver, `3/3` seeds, strictly `mode="final"`, zero oracle)**: **PASS** iff `val_id@R24 >= 95.0%` (`val_id@R64 >= val_id@R24 - 1.0pp`), `ood_med@R32 >= 50.0%`, **`ood_deep@R48 >= 35.0%`** (non-degrading to `R=64`, `max|u^(48)| < 28 < B/2`), and Global 2D One-Loop Tax `<= 5.0pp`. **INSTANT KILL** if `val_id@R24 < 90%`, OR `val_id@R64` drops `> 2.0pp`, OR `ood_deep@R48 < 15.0%` on any seed.

#### Baseline Regime Comparison (Track B `DepthStratifiedMaze`, Iso-Param & Iso-State)

| Metric / Regime | `static_iso_param` (2L, 222K) | `static_iso_flops` (8L, 888K) | `rcot_unconstrained` (222K) | `contractive_loop_v2` (227K) | **`MS-PDHG v2 + T-GMRES` (218K)** |
|---|---|---|---|---|---|
| $R \to \infty$ Stability | Fixed depth | Fixed depth | Radial blowup (`12.05`) | Angular drift (`59.9% -> 8.1%`) | **Global Fejér Convergence** |
| Wavefront Survival ($L=22$) | Light-cone blocked | Light-cone blocked | Collapses at $R \gg 4$ | Freezes at wrong attractor | **$1 - O(1/L) \to 1$ ($v_g = 0.45$)** |
| Per-Step / `R=24` Fwd FLOPs | `36.4M` / N/A | `145.6M` / N/A | `36.4M` / `873.4M` | `37.1M` / `891.3M` | **`15.07M (0.41×)` / `393.9M (0.44×)`** |
| Recurrent State / Aux Losses | N/A / `0` | N/A / `0` | `N·D` / `0` | `N·D` / `0` | **`N·D (1.00×)` / `0`** |
| Where It Honestly Loses | 1-pass ID tasks | Fixed-depth ID with dynamic $A(h)$ | Dynamic state-dependent $Q(h)K(h)^\top$ | None (strictly dominated) | **Cannot do state-dependent $A(h^{(r)})$ routing** |

---

## 2. `T-GMRES(m=8, mu=2e-3) + R=1 Proj @ MS-PDHG v2` (Lock L5)

*(Flagship #4 Equilibrium Credit Engine — Stripped from `PIRK-DEQ` [`#14` P2] + salvaged `R=1 Proj` [`#14` P1]: deleted $\mathcal{L}_{\text{jac}}^{\text{FD}}, \mathcal{L}_{\text{fp}}$, KM wrapper, Anderson(5), and 50% random init. **`0` aux losses, `0` extra params, strict $O(1)$ VRAM (`1.53 MB`/sample)**.)*

### 2.1 Locked Algorithm & Mandatory Post-`T-GMRES` Hook Ordering (Lock L5)

Run `MS-PDHG v2` forward for $R_{\text{fwd}} \in [16, 24]$ steps (`no_grad` on steps $0 \dots R_{\text{fwd}}-3$ using detached pre-loop caches; live autograd ONLY on the final 2 steps $z^{(R-2)} \to z^{(R-1)} \to z^{(R)}$ — curing `#25`'s fatal $R \in [2..6]$ transient-vs-saddle mismatch!). Compute detached per-sample relative residual $\rho_{\text{res},b} = \|z_b^{(R)} - z_b^{(R-1)}\|_F / (\|z_b^{(R)}\|_F + 10^{-6})$ and convergence mask $m_b = \mathbb{I}(\rho_{\text{res},b} \le 0.05)$.

1. **Step 1 — Pure FP32 VJP-Only `T-GMRES(m=8, mu=2e-3)` (BEFORE Registering Any Hook!)**:
   Solve $(I - J_T^\top) a^* = m \cdot g_*$ via $m=8$ steps of Double-Reorthogonalized MGS2 Arnoldi on $A = I - J_T^\top$ using **pure FP32 tiny single-step VJPs** (`autograd.grad(z_r, z_rm1, q_j, retain_graph=True)` — `<0.4 ms`, zero `create_graph=True`, zero `forward_ad` JVP, eliminating both BF16 and TF32 Arnoldi noise!) and FP32 $8 \times 8$ SPD Tikhonov solve at **locked $\mu = 2\times 10^{-3}$** (overriding `#62`'s stale `0.02`):
   $$y_m^* = \big(\bar{H}_m^\top \bar{H}_m + \mu I_m\big)^{-1}\bar{H}_m^\top(\|m g_*\|_2 e_1), \qquad a_{m,\mu}^{\text{T-GMRES}} = Q_m y_m^*$$
2. **Step 2 — Mandatory Post-`T-GMRES` Hook Registration & Unified Backward (Lock L5)**:
   > [!CAUTION]
   > **Critical Autograd Bug Caught (`#66/#67`) & Confirmed in `verify_dir3_math.py`**: `#61` Patch 2 registered `z_rm1.register_hook(lambda g: (1.0 - m) * g)` *before* `T-GMRES`. In PyTorch, tensor hooks ALSO fire during `autograd.grad(z_r, z_rm1, q)`, multiplying $J_T^\top q$ by `0.0` on every converged sample ($m=1$) and **silently collapsing `T-GMRES` into trivial 1-step JFB** (`||J_T^T q|| = 0.0`, `rel_err_IFT = 0.846`, `param_err = 0.675`)!
   > **Exact 1-Line Fix**:
   > ```python
   > handle = z_rm1.register_hook(lambda g: (1.0 - m) * g)   # STRICTLY AFTER T-GMRES!
   > z_r.backward(m * a_tgmres + (1.0 - m) * g_star)
   > handle.remove()
   > ```
   - **Converged ($m_b = 1$)**: `T-GMRES` receives full `J_T^T q` (`||J_T^T q|| = 13.98`, `rel_err_IFT = 0.0362`, `rel_err_Tik = 0.0342`); hook blocks step $R-1$ backprop (zero double-counting!).
   - **Unconverged ($m_b = 0$)**: `T-GMRES` returns `0` (zero IFT bias!); hook passes exact $J_{R-1}^\top g_*$ into step $R-1$ (**exact 2-step / 4-hop BPTT parity `0.00e+00`**), zero CPU–GPU sync.
3. **Step 3 — Salvaged Norm-Matched Conflict-Free $R=1$ Projection (Dual Duty: One-Loop Tax + Live `W_u0, W_v0` Grads)**:
   With $g_1 = \nabla_\theta \mathcal{L}_{\text{task}}(\hat{y}^{(1)})$ and $\alpha_1 = 0.25$:
   $$g_1^\perp = g_1 - \frac{\min(0, \langle g_1, g_{\text{main}}\rangle)}{\|g_{\text{main}}\|_2^2 + \varepsilon} g_{\text{main}}, \qquad g_{\text{total}} = g_{\text{main}} + \min\!\left(\alpha_1,\; \frac{\alpha_1 \|g_{\text{main}}\|_2}{\|g_1^\perp\|_2 + \varepsilon}\right) g_1^\perp$$
   Guarantees $\cos\angle(g_{\text{total}}, g_{\text{main}}) \ge (1 + \alpha_1^2)^{-1/2} = \mathbf{0.970}$ identically (`verify_dir3_math.py`: `min_cos = 0.97014`) AND gives live $\Theta(1)$ gradients to `W_u0, W_v0` (which pure IFT leaves `None` because $z^*$ is init-invariant!).

### 2.2 Theorem 2' (Global 1-Co-Coercivity, Step-0 Conditioning & Wave-Mode Calibration)

**Theorem 2'.** *For every $\theta \in \mathbb{R}^P$, every $x_0$, and every state $z$ of `MS-PDHG v2` (with $A := I - J_T^\top$, $L = M_-^{1/2}$, $\tilde{A} = L^{-1} A L$):*
1. **(Exact Global 1-Co-Coercivity — Zero Auxiliary Losses)**: Differentiating He–Yuan firm nonexpansiveness yields $\|J_T v\|_{M_-}^2 + \|(I - J_T)v\|_{M_-}^2 \le \|v\|_{M_-}^2 \iff \|2\tilde{J} - I\|_2 \le 1 \iff \|2\tilde{J}^\top - I\|_2 \le 1$, which is algebraically equivalent to:
   $$\operatorname{Re}\langle w, \tilde{A} w\rangle \ge \|\tilde{A} w\|_2^2 \ge 0 \quad \forall w \in \mathbb{C}^{2Nd} \quad \Longleftrightarrow \quad \operatorname{spec}(A) \subseteq \overline{\mathbb{D}}\!\left(\tfrac{1}{2}, \tfrac{1}{2}\right)$$
   *(CPU verified: `min margin = +1.003e-1 >= 0`, `max|eig(A) - 0.5| = 0.407352 <= 0.5`.)*
2. **(Step-0 Conditioning)**: At Step 0, $|J_T| \le 0.560$ and $\sigma_{\min}(A) \ge 0.383$, so Tikhonov filter $\sigma_i^2 / (\sigma_i^2 + \mu)$ at $\mu = 2\times 10^{-3}$ retains **`98.7%`** of exact $A^{-1} g_*$ (curing `#34/#53` cold-start choking).
3. **(Macroscopic Wave-Mode Calibration & Exact Tikhonov-Floor Nuance)**: On a converged flat-interior scale-$L$ wave mode, $|1 - \lambda_L|^2 = a_L = \rho_{\max}^2\sin^2(\frac{\pi}{2L})$, giving $a_{10} = 0.01982$ (**`90.8%` retained** at $\mu=2\times 10^{-3}$, vs `50%` at old $\mu=0.02$) and $a_{22} = 0.00412$ (**`67.3%` retained**), with unconditional norm bound $\|a_{m,\mu}^*\|_2 \le \frac{1}{2\sqrt{\mu}}\|g_*\|_2 = \mathbf{11.18}\,\|g_*\|_2$.
   - *Proof-Hygiene & CPU Verification Nuance (`#67`, `#72`)*: Real-interval Chebyshev rates do not apply literally to complex conjugate wave modes on the circle $|\zeta - \frac{1}{2}| = \frac{1}{2}$ (governed by complex Faber/Elman bounds). Direct CPU verification (`verify_dir3_math.py`) confirms `T-GMRES(m=8, mu=2e-3)` crushes `Neumann(8)` on both scales: at `L=10`, residual **`0.1358`** vs Neumann `1.0318` (Krylov error `6.35e-6`); at `L=22`, residual **`0.3747`** vs Neumann `0.9993` — where `0.3747` is **100% the exact irreducible Tikhonov damping floor at $\mu = 2\times 10^{-3}$** (true Krylov solve error vs exact Tikhonov is **`1.76e-5`**!). $\square$

### 2.3 Exact FLOPs & VRAM Comparison vs Checkpointed Full BPTT (`MS-PDHG v2`, Track B)

Using $F_1 = 36.41\text{M}$ (`2L` RCoT step), $F_{\text{pre}} = 0.884 F_1$, $F_{\text{step}} = 0.414 F_1$, $M_{\text{pre}} = 0.63\text{ MB}$/sample, $M_{\text{step}}^{\text{pdhg}} = 0.31\text{ MB}$/sample:

| Differentiation Method on `MS-PDHG v2` | Training FLOPs Formula | `R=16` FLOPs / VRAM | `R=24` FLOPs / VRAM | `R=48` FLOPs / VRAM | Credit Horizon |
|---|---|---|---|---|---|
| Uncheckpointed Full BPTT | $(2.65 + 1.242 R) F_1$ | `22.5 F_1` / `5.62 MB` | `32.5 F_1` / `8.12 MB` | `62.3 F_1` / `15.6 MB` | Finite $R$ |
| 1-Step Checkpointed Full BPTT | $(2.65 + 1.656 R) F_1$ | `29.1 F_1` / `1.44 MB` | `42.4 F_1` / `1.69 MB` | `82.1 F_1` / `2.43 MB` | Finite $R$ |
| **`T-GMRES(m=8, mu=2e-3)` (Pure)** | $(2.65 + 0.414(R+12)) F_1$ | **`14.2 F_1`** / **`1.53 MB`** | **`17.6 F_1` (`2.41×` faster)** / **`1.53 MB`** | **`27.5 F_1` (`2.99×` faster)** / **`1.53 MB`** | **$R\to\infty$ ($O(1)$ VRAM)** |
| **`T-GMRES(m=8, mu=2e-3) + R=1 Proj`** | $+3.01 F_1$ | **`17.3 F_1`** / **`1.53 MB`** | **`20.6 F_1` (`2.06×` faster)** / **`1.53 MB`** | **`30.5 F_1` (`2.69×` faster)** / **`1.53 MB`** | **$R\to\infty$ + $R=1$ Tax** |

- **Kill Gate (Stage 4)**: Must match Checkpointed Full BPTT(`R=24`) within `2.0pp` at `<= 0.60×` wall-clock AND beat Neumann(`m=8`) by `>= +10pp` on `ood_deep@48` (`unconverged_frac < 5%` after step 500) — else **KILL `T-GMRES`** and default to 1-Step Checkpointed Full BPTT on `MS-PDHG v2`.

---

## 3. Strictly Open-Loop Verifiers: `PD-ALCE v2` & `SC-BPC v2` (Lock L6)

All closed-loop feedback (`PD-ALCE` $\lambda$-integrator, `SC-BPC` rotating injection) is **permanently killed**. Both verifiers operate strictly **open-loop** on the rounded discrete candidate $\bar{\mathbf{p}}^{(r)} = \operatorname{one\_hot}(\arg\max \mathbf{p}^{(r)}) \in \{0,1\}^{N \times C}$ ($H(\bar{\mathbf{p}}^{(r)}) \equiv 0$) at outer checkpoints $\mathcal{R}_{\text{ckpt}} = \{8, 16, 24, 48\}$ (skipping unchanged drafts): **`0` recurrent state floats, `0` inner-loop BPTT cost, `0` Fejér interference**, and strictly **1 disjoint verifier loss** ($\theta \cap \phi = \emptyset$ / $\theta \cap \psi = \emptyset$).

- **Shared DPI Confidence Immunity**: $I(\mathcal{C}(\bar{\mathbf{p}}^{(r)}; x_0);\; (h^{(r)}, |z^{(r)}|) \mid \bar{\mathbf{p}}^{(r)}, x_0) \equiv 0$ identically (`verify_dir3_math.py`: `z -> 10z` produces exact `0.0e+00` delta).
- **Shared Overflow-Free FP32 Zero-Floor Smooth-Max $E_{\max}(v)$** ($a_i = v_i / \tau \ge 0$, $m = \operatorname{sg}(\max_i a_i)$):
  $$E_{\max}(v; \tau) := \tau m + \tau \log\!\Big(e^{-m} + \sum_{i=1}^N e^{a_i - m}\big(-\operatorname{expm1}(-a_i)\big)\Big)$$
  Exact properties for all $N$: $E_{\max}(\mathbf{0}) \equiv 0$, single-violation $E_{\max}(M e_{i^*}) \equiv M$ (zero $1/N$ dilution), exact analytical gradient with `m.detach()`, zero FP32 overflow/underflow.

### 3.1 Strictly Open-Loop `PD-ALCE v2` (Lock L6)
- **Architecture**: 2-layer translation-equivariant bilinear local relational operator $C_\phi(\bar{\mathbf{p}}; x_0)$ ($L_C = 2$, Hadamard interaction $W_{\text{bil}}(u \odot a)$, Pseudo-Huber $v_i = \sqrt{\frac{1}{K}\|r_i\|_2^2 + \epsilon_v^2} - \epsilon_v$ with $K=8, \epsilon_v=10^{-2}$, Step-0 anti-saddle $W_c \sim \mathcal{N}(0, 1/d_v)$, $\mathcal{E}_\phi = \frac{1}{N}\sum v_i + E_{\max}(v; \tau=0.1)$).
- **Hardened 4-Type 2-Hop Iso-Entropy Negative Pool ($\mathcal{L}_{\text{feas}}(\phi) = \mathcal{E}_\phi(y^*) + \frac{1}{4}\sum_{\tilde{y}\in\mathcal{N}} \mathbb{I}(\tilde{y}\neq y^*)\operatorname{ReLU}(1 - \mathcal{E}_\phi(\tilde{y}))$)**:
  1. *Connected-Spur / Branch*: **Lock L6**: sample $i_{\text{ref}}$ strictly from **modal token types (`multiplicity >= 2`)** in $\operatorname{supp}(y^*)$ (preventing ~20% fallback wall flips on unique Start/Goal tokens!), restrict to $\mathcal{B}_{\text{same}} = \{j \in \partial_1(y^*) : x_{0,j} = x_{0,i_{\text{ref}}}\}$, and activate a 1–2 hop walk inside $\mathcal{B}_{\text{same}}$.
  2. *Count-Preserving Cut / 1-Cell Shift*: 50% deactivate 1–2 adjacent tokens in $\operatorname{supp}(y^*)$; 50% swap an interior active token with an adjacent $j \in \mathcal{N}(i)\cap\mathcal{B}_{\text{same}}$ (exact positive-count & wall-free parity!).
  3. *Contiguous Slice Erasure*: deactivate a contiguous 25–50% block of $\operatorname{supp}(y^*)$.
  4. *On-Policy Rounded Solver / Cross-Instance Fallback*: $\bar{\mathbf{p}}^{(R_{\text{fwd}})}$ if $\neq y^*$ else $y^{*(\pi(b))}$.
- **Resources & Exact Gaifman Boundary**: **`15,349` params** (`d_v=24, d_ff_v=64`, `+6.9%` vs `222K`) / `29,552` (`d_v=32`), **`0` state floats**, `2.50M` FLOPs/ckpt (**`10.0M = 1.3%`** worst-case across all 4 checkpoints on `MS-PDHG v2@48` `755.6M`). Strictly OOD depth-invariant ($L_C=2$ ego-subgraphs), but by Gaifman's locality theorem **cannot reject locally-valid disconnected cycles or suboptimal detours of girth $> 2L_C + 1 = 5$**.

### 3.2 Strictly Open-Loop `SC-BPC v2`
- **Architecture (`F.unfold` $3\times 3 \to 5\times 5$ Cropped Tiles)**: Partition $9\times 9$ into $G=9$ exact $3\times 3$ tiles $M_g$ (+ optional $G_{\text{seam}}=4$ half-shifted seam tiles), extracting each tile + 1-hop unmasked boundary collar $\partial_1 M_g$ as a vectorized $5\times 5$ crop ($N_{\text{crop}} = 25$) via `F.unfold` (outer borders padded with learned `<PAD>` token `V`, strict translation equivariance `0.00e+00`). Score with a **non-recurrent 3-layer local attention block** ($L_Q = 3, K_Q = 1, d_Q = 32, d_{ff,Q} = 64, H = 4$), clamped logits $[-10, 10]$, $v_i^{\text{SC}} = -\log q_i^{(g(i))}(\bar{\mathbf{p}}_i)$, $\mathcal{R}_{\text{SC}} = \frac{1}{N}\sum v_i^{\text{SC}} + E_{\max}(v^{\text{SC}}; \tau=0.25)$.
- **Exact Repaired Propositions**:
  1. *Pigeonhole ID-Depth Bound*: Since $|M_g| = 3 \times 3 = 9$ cells, ANY simple path (or disjoint multi-crossing union) inside $M_g$ has **$\le 8$ interior edges ($\le 10$ with boundary crossings) $\le L_{\text{train}} = 10$ unconditionally** for all $L_{\text{opt}} \to \infty$ (curing `5×5` snaking `16 > 10`!).
  2. *Exact Chebyshev Light-Cone*: Every masked cell $(r,c) \in \{1,2,3\}^2$ has Chebyshev distance $\le 3 = L_Q$ to all 25 crop cells (exact `225/225` in-crop sensitivity, `0.0` outside crop, zero internal recurrence!).
- **Port-Stratified Multi-Crossing Training & Strictly In-Cone Loss**: Sample random-offset $3\times 3$ crops across all 49 positions stratified 50% uniform / 50% $d_\partial \ge 3$ multi-crossing tails from real `train` mazes; supervise pure CE (0 margins) 50% clean-collar strictly on $M_g$ (9 cells) and 50% sparse-collar-denoising strictly on $M_g \cup \partial_1 M_g$ (25 cells; ablate `50%` vs `15%` collar-corruption rate if clean multi-crossing FPR exceeds `5%`).
- **Resources, Boundary & Occam's-Razor Race**: **`31,421` params** (`+14.1%` vs `222K`), **`0` state floats**, `14.60M` FLOPs per 9-tile ckpt (**`1.93%`** of `MS-PDHG@48`; `3.9%` typical / `7.7%` worst-case across 4 ckpts), `< 1.0%` training FLOPs (`4.87M`). Catches girth-6..8 detours and $2\times 2$/$3\times 3$ cycle islands, **but honestly cannot detect globally consistent perimeter detours of diameter $> 3$**. **Occam Kill Gate**: Keep `SC-BPC v2` ONLY if it beats cheaper `PD-ALCE v2` by `>= +15pp` AUROC on girth-8 detours OR `>= +2pp` checkpoint halting with `FPR <= 5%` (else ship `PD-ALCE v2`).

---

## 4. DIR3 CPU Verification Ledger (`verify_dir3_math.py`: `13/13 PASS`, `3.529s`)

| # | Test Name (`verify_dir3_math.py`) | Verdict | Exact Measured Output |
|---:|---|---|---|
| 1 | `MS-PDHG v2 HOGB \|\|W\|\|_2 <= 0.98 (50 random + 10 AdamW, FP32 & BF16)` | **PASS** | `rand50_max=0.980000`, `adam10_fp32=0.979841`, `adam10_bf16=0.981781 < 1.0` |
| 2 | `MS-PDHG v2 \|\|A_tilde\|\|_2 < 1 & \|\|K_theta\|\|_2 < 1 (random + star graph)` | **PASS** | `A_rand=1.000000` *(strictly `< 1`, 6-dec display)*, `A_star=0.999999 (<1)`, `\|\|K_theta\|\|_2=0.801306`, `\|\|K^T - K_adj\|\|=5.55e-17` |
| 3 | `MS-PDHG v2 cancellation-free FP32 sigma_16 vs broken naive BF16` | **PASS** | Naive BF16(`z>20`) breaks `(0,1)`: `[0.75, 1.12]`; FP32 cf `max_err=5.13e-08`, autograd deriv in `[0,1]` (`\|z\|<=100`), strict `(0,1)` FP32(`\|z\|<=5`) / FP64(`\|z\|<=40`) |
| 4 | `MS-PDHG v2 L1=22 vs L2=24 LP witness (sigma_16 vs sigmoid(4z))` | **PASS** | `sigma_16(c=1)`: **`eps*=4.78%`**, `short=95.22%`, `sigma'(z*)=0.535>0.45`, `max\|u\|=11.5<32`; old `sigmoid(4z)` smears `21.42%` (`c=1`) / `35.92%` (`c=0.1`) |
| 5 | `MS-PDHG v2 Moreau prox, Fejér monotonicity (r=1..64) & Step-0 rho<=0.560` | **PASS** | `J_Pu` sym eigs `[0.500, 0.560]`, `max_fejer_viol=-1.68e-32 <= 0`, Step-0 `rho=0.5452<=0.560`, `\|\|dz16\|\|/\|\|dz1\|\|=1.38e-04<1e-3` |
| 6 | `T-GMRES Hook-Order Regression (#66/#67 bug vs post-hook fix + mixed batch)` | **PASS** | **Buggy pre-hook**: `\|\|J_T^T q\|\|=0.0`, `rel_err_IFT=0.846`, `param_err=0.675`. **Fixed post-hook**: `\|\|J_T^T q\|\|=13.98`, **`rel_err_IFT=0.0362`**, `rel_err_Tik=0.0342`, `mixed_param_err=0.0239`, `m=0 diff=0.00e+00` |
| 7 | `T-GMRES Thm 2'(1) global 1-co-coercivity & spec(A) in D(1/2, 1/2)` | **PASS** | `min(Re<w,Aw> - \|\|Aw\|\|^2) = +1.003e-01 >= -1e-5` (200 complex `w`), `max\|eig(A)-0.5\| = 0.407352 <= 0.5` |
| 8 | `T-GMRES(m=8, mu=2e-3) complex wave-mode benchmark (L=10, L=22 vs Neumann)` | **PASS** | `L10`: `TG=0.1358` (`Tik_fl=0.1358`, Krylov `6.35e-6`) vs `Neu=1.0318`; `L22`: `TG=0.3747` (`Tik_fl=0.3747`, **Krylov `1.76e-5`**) vs `Neu=0.9993`; pt-source `0.473/0.467` vs `0.672/0.658`; `max\|\|a\|\|/\|\|g\|\|=10.82<=11.18` |
| 9 | `T-GMRES + R=1 Proj cosine >= 0.970 (obtuse conflict) & live W_u0/W_v0 grads` | **PASS** | `min_cos=0.97014>=0.970` (100 obtuse conflicts); pure IFT `grad(W_u0)=None`; `R=1` restores `\|\|W_u0\|\|=2.83e0`, `\|\|W_v0\|\|=1.48e0` |
| 10 | `Open-Loop Verifiers exact DPI invariance (z -> 10*z gives 0.0 diff)` | **PASS** | `max\|dE_phi\|=0.0e+00`, `max\|dR_SC\|=0.0e+00` |
| 11 | `Overflow-free E_max(0)===0, E_max(M e_i)==M & FP64 m.detach() gradcheck` | **PASS** | `E_max(0)=0.0`, `err(1e-3)=4.75e-11`, `err(1.0)=0.0`, `err(50.0)=0.0`, FP64 `gradcheck=True` |
| 12 | `Open-Loop Verifiers exact disjoint parameter grads (theta vs phi/psi)` | **PASS** | `L_task`: `grad_phi=0, grad_psi=0, grad_theta>0`; `L_feas/L_proj`: `grad_theta=0, grad_phi>0, grad_psi>0` |
| 13 | `SC-BPC v2 F.unfold translation equivariance & 3-layer Chebyshev light-cone` | **PASS** | `trans_eq_err=0.00e+00`, `in_crop_nonzero=225/225` (`min\|\|dq/du\|\|=2.72e-03`), `out_crop_max=0.0e+00` |

---

## 5. Permanent Kills Post-Mortem (Direction 3)

### 5.1 `HIT-DEQ` — Permanent Kill (`R=1 Proj` Salvaged)
`HIT-DEQ` (`#14` Prop 1) was killed unanimously in Round 1 (`#45`, `#53`):
1. **Blind Hutchinson Frobenius $\neq$ Spectral Probe (`CE-3a`)**: $\mathbb{E}[\|\Delta y\|_F^2/(\epsilon^2\|\delta_\perp\|_F^2)] = \frac{1}{ND-N}\|J_{\text{tan}}\|_F^2$ measured average squared singular value, not $\sigma_{\max}^2$: 50 unstable rotating modes at $\sigma_i = 3.0$ (remaining 7,645 at $0.5$) yielded `0.307 < 0.85^2 = 0.7225`, setting $\mathcal{L}_{\text{jac}}^{\text{FD}} \equiv 0$! Conversely, enforcing true $\|J_*\|_2 \le 0.85$ re-triggered Lemma 0 spatial screening (`0.85^{11} = 0.167`).
2. **Circular KM Stability**: Krasnoselskii–Mann $\lambda = 0.5$ failed to stabilize unconstrained `Local3x3 + RMSNorm_0` ($\mu = 1.5 e^{i\pi/3} \implies |0.5 + 0.5\mu| = 1.09 > 1$).
3. **`2.3×–3×` Wasted FLOPs on Dead Krylov Tails**: On unconverged rollouts ($\|r_4\|_{\text{rms}} = 0.5 > \tau = 0.20$), $\tilde{\beta} \le e^{-6.25} = 0.0019$, spending `28–36 F_1`/step (`O(\sqrt{R})` VRAM) to multiply 4 Krylov VJPs by $\approx 0$ — strictly dominated by checkpointed BPTT and `MS-PDHG v2 + T-GMRES`. Only its Norm-Matched $R=1$ Projection was salvaged.

### 5.2 `KV-PIF` — Permanent Kill
`KV-PIF` (Kelvin-Voigt Proximal-Inertial Relational Energy Flow, `#25` Prop 2) was killed unanimously in Round 1 (`#45`, `#53`):
1. **Global-Shift $+10^{-6}$ Conductivity Collapse**: Shifting symmetric logits by global $m^{(h)} = \max_{i,j} S_{\text{sym},ij}$ with unbounded `no_decay` `rel_pos_bias` allowed any single wall-wall edge leading by $\Delta S \ge 15$ to drop open corridor edges to $e^{-15} = 3.06\times 10^{-7} < 10^{-6}$ inside $r_i = \sum_j W_{ij} + 10^{-6}$, collapsing $\tilde{A}_{\text{sym}} \to 0$ and paralyzing wavefronts and gradients.
2. **1-Hop Light-Cone Failure & `3.6×` Worse FLOPs/Hop**: Used `3·N·D` state (`3×` `MS-PDHG`) and `27.3M` FLOPs/step (`1.81×` `MS-PDHG`) for only 1 hop/step (so at $R=4$, raw bidirectional light-cone `8 < L_train = 10` cannot even connect Start to Goal!).
3. **Overclaimed Dynamic Attention & Nonconvex Trapping**: $\omega_{ij} \le \tilde{A}_{\text{sym}}(x_0)$ only attenuated pre-loop edges (never creating new edges), while nonconvex Welsch basins admitted confident-wrong local minima (`CE-3d`) and $\lambda_{\max}^{24} = 1.171^{24} = 44.3\times$ deep-BPTT blowup. Strictly dominated by convex `MS-PDHG v2`.

### 5.3 All Closed-Loop Verifier Feedback Loops — Permanent Kill
1. **Closed-Loop `PD-ALCE` $\lambda$-Integrator (`#16` Prop 1)**: Un-decayed $\lambda^{(r+1)} = \operatorname{clamp}(\lambda^{(r)} + \eta_\lambda r_{\bar{\phi}}(\mathbf{p}^{(r)}))$ accumulated diffuse off-manifold soft-$\mathbf{p}$ transient bias to $\pm 4.0$ and **never reset** once $r_{\bar{\phi}} \to 0$ at a valid fixed point, permanently pushing trajectories off valid solutions via unconstrained `W_dual` and destroying `MS-PDHG v2`'s Fejér monotonicity.
2. **Closed-Loop `SC-BPC` Rotating Mask Injection (`#16` Prop 2)**: Injecting $\delta_{\text{proj}}^{(r)}$ over rotating mask $g_r = r \bmod 4$ on discontinuous $\arg\max \bar{\mathbf{p}}^{(r)}$ created non-autonomous period-4 limit cycles destroying equilibrium smoothness, while $5\times 5$ quadrant masks allowed valid OOD snaking paths of length `16 > L_train = 10` (exceeding $Q_\psi$'s radius-6 light cone) and forced beyond-light-cone global denoising.
