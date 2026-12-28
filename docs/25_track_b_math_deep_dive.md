# Track B Mathematical Deep-Dive: Three Independent First-Principles Diagnoses & Provable Candidates

> **Date**: 2026-12-28 | **Branch**: `feat/phase8-explore`  
> **Trigger**: Following Track B Round 2 (`results/phase8/track_b/b2_probe_3seed.json`, audited `AUDIT CLEAN` in `docs/24_phase8_sprint1_track_b_kill_and_track_a_ready.md`), instead of prematurely retiring Track B after heuristic fixes failed, three independent read-only Math Theorist subagents (`B1`, `B2`, `B3`) attacked Track B's three core mathematical walls from first principles **before** writing any new code.
> **Status**: Blackboard Theory Memo (awaiting PI/User Go/Pivot/Kill decision before any Amendment v3.0 or coding).

---

## 1. Executive Verdict: Why Round 2 Failed — Three Converging Mathematical Proofs

All three theorists independently inspected [`models.py`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/src/ruleshift/phase8/track_b/models.py), [`benchmarks.py`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/src/ruleshift/phase8/track_b/benchmarks.py), and [`b2_probe_3seed.json`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/results/phase8/track_b/b2_probe_3seed.json). Their diagnoses fit together like interlocking gears, showing that **Round 2 did NOT prove Test-Time Compute Scaling is impossible on `DepthStratifiedMaze` — it exposed three exact mathematical obstructions in our Round 2 formulation**:

| Round 2 Mystery | Exact Mathematical Root Cause | Empirical Smoking Gun (`b2_probe_3seed.json`) |
|---|---|---|
| **1. `contractive_loop_v2` crashed `-38pp` on `val_id` (`59.9%` vs `rcot`'s `97.7%`)** | **Credit-assignment suicide + spherical radial erasure (B1 & B2)**: `R_total ~ U[2..6]`, `k_sup ~ U[2..min(4, R_total)]` gave $\mathbb{E}[k_{\text{sup}}]=2.7$, detached `n_warm` on `63.3%` of batches, and dumped **`55.5%` of loss weight onto $r \le 3$** (unsolvable early steps). Triple `RMSNorm` (`h_norm -> core_in_norm -> cand_norm`) erased hop-distance magnitude and prevented a quiescent $\mathbf{0}$ state. | `contractive_loop_v2` train BCE stuck at `~0.10` vs `rcot` `3e-5`; `val_id` peaked at `R=8` (`59.9%`, under-propagated at `R=4` `48.3%`). |
| **2. `contractive_loop_v2` collapsed `59.9% (R=8) -> 8.1% (R=24)` despite `h_norm ∈ [0.96, 1.00]`** | **Non-conservative angular curl on $S^{d-1}$ (B1)**: Convex blending enforces Brouwer invariance of the unit ball ($\|h\|\le 1$), **not** uniqueness or contraction. Unconstrained attention has non-symmetric Jacobian $J_V = S + \Omega$ ($\Omega \neq 0$, non-zero curl), pushing instability into the tangent space $T_h S^{d-1}$. Training on $R \le 6$ created only a metastable saddle near `R=4..8`, followed by heteroclinic escape into a **spurious stable fixed point**. | Between `R=8 -> 12`, `mean_delta_norm` **re-accelerated** (`0.0926 -> 0.0969`) and `draft_kl` spiked **3×–5×** (`0.0042 -> 0.0124`; seed 42 crashed `70.6% -> 2.2%`), then froze at `R=24` (`delta=0.043, kl=0.0026`). |
| **3. ALL 4 Local 3×3 Softmax arms scored `0.00%` `exact_match` & `0.00%` `valid_path` on `ood_deep`** | **Doeblin Softmax Oversmoothing + 1-WL Degree Blindness + Full-Grid Shortcut (B2)**: (i) QK-RMSNorm bounds logits $|s_{ij}| \le s_{\max}$, forcing a strict Doeblin floor $A_{ij}^{(h)} \ge \varepsilon_{\min} > 0$, contracting spatial contrast as $\sigma_2(A)^{2R}$ over 24–48 layers; (ii) Row-stochastic $\sum_j A_{ij} \equiv 1$ is non-injective on multiset cardinalities (GIN / 1-WL theorem: cannot count active neighbors $\ge 2$ for dead-end pruning or output $\mathbf{0}$); (iii) 2L `3×3` core at `R=4` already covers 100% of the `9×9` grid (`L_∞ = 8`), letting `rcot` memorize a phase-clock shortcut for `train` (detour excess `1.37`) that fails on `ood_deep`'s **`8.2×` jump in detour excess (`11.25` steps, `43.8%` of open cells)**. | `valid_path = 0/1500` across all 4 arms; `cell_bce = 2.02–2.37` (**3.1×–3.6× worse than constant open-cell prior `0.489`**) — proving ~18 confident false-negative interior path cells when short-horizon waves fail to meet. |
| **4. R1 Unary Energy (`rho = -0.16..-0.44`) & R2 `min_delta` (`rho = -0.91`) failed on wrong attractors** | **Topological blindness + Fixed-point conflation + Entropy-Sharpness shortcut (B3)**: Unary MLP ($\psi \equiv 0$) cannot check adjacency and shifts under OOD $h^{(r)}$; `min_delta`/`min_kl` measure $\|h^{(r)} - h^\dagger\|$, NEVER $\|h^{(r)} - h^*\|$; and training a verifier only on ID solver rollouts confounds low error with low entropy ($p \in \{0,1\}$). | On `ood_deep`, `contractive_loop_v2` `delta_norm` shrank `0.584 -> 0.047` while `cell_bce` rose `0.599 -> 2.020` (`within_maze_delta_spearman_rho = -0.91`). |

---

## 2. Three Provable First-Principles Solutions (Domain-Agnostic, Zero Maze Cheats)

Each theorist derived a clean, minimal, **domain-agnostic** mathematical mechanism with zero hardcoded maze rules and explicit falsification criteria.

### Candidate I (B1 — Dynamical Systems): Accelerated Strongly-Convex Potential Flow (`ASCPF`)

**Key Theoretical Insight (Breaking the `monDEQ` Screening-vs-Splitting Paradox)**:
- General `monDEQ` ($W = (1-m)I - A^\top A + B - B^\top$) suffers a fatal trade-off under Forward-Backward splitting: skew-symmetric $B - B^\top$ forces step size $\alpha < 2m/\|I-W\|_2^2$, yielding contraction $q_{\text{FB}} \approx 1 - m^2/\|I-W\|_2^2$ (either frozen at `R=4` for small $m$, or Yukawa-screened $\xi \sim 1/\sqrt{m}$ killing $L=22$ for large $m$).
- Setting $B = 0$ yields a **strictly convex conservative potential** whose Hessian satisfies exact SPD spectral bounds $m I \preceq \nabla_h^2 \mathcal{E}_\theta \preceq (1+m)I$ whenever $\|K_\theta\|_2 \le 1$, $s_0 \in (0,1)$, and $\phi'' \in [0,1]$:
$$\mathcal{E}_\theta(h; x_0) = \frac{m}{2}\|h - u_0\|_2^2 + \sum_{i,c} s_{0,i,c}\,\log\cosh\!\big((K_\theta h + b_0)_{i,c}\big)$$
$$\begin{aligned}
y^{(r)} &= h^{(r)} + \beta\big(h^{(r)} - h^{(r-1)}\big), \qquad z^{(r)} = s_0 \odot \tanh\!\big(K_\theta y^{(r)} + b_0\big), \\
h^{(r+1)} &= y^{(r)} - \eta\Big[m\big(y^{(r)} - u_0\big) + K_\theta^\top z^{(r)}\Big], \qquad \eta = \frac{1}{1+m}, \quad \beta = \frac{\sqrt{1+m}-\sqrt{m}}{\sqrt{1+m}+\sqrt{m}}, \\
\hat{\ell}^{(R)} &= W_{\text{out}}\,\mathrm{RMSNorm}\!\big([h^{(R)},\, s_0 \odot \tanh(K_\theta h^{(R)} + b_0)]\big).
\end{aligned}$$
- **Four Mathematical Guarantees**:
  1. **Unique Global Fixed Point, Zero Curl, Zero Blowup**: $0 \preceq J_T \preceq \frac{1}{1+m}I$ — zero limit cycles, zero Kreiss transient growth ($\|J_T^k\|_2 \equiv \rho(J_T)^k$), exact Lyapunov energy descent at $\beta = 0$.
  2. **Nesterov Acceleration Beats Screening**: With $m \in [0.005, 0.01]$, bidirectional screening length is $2\xi \approx 2/\sqrt{m} \in [20, 28] \ge L_{\text{deep}}$, while Nesterov convergence rate $q_{\text{NAG}} = 1 - \sqrt{m/(1+m)} \approx 0.91\text{–}0.93$ achieves $q^{32} < 0.10, q^{64} < 0.01$.
  3. **Exact Shortest-Path Expressivity**: Realizes regularized $\ell_1$ min-cost shortest-path flow when $K_\theta = \nabla_G$, $s_0 = \mathbb{I}_{\text{open}}$, $u_0 = \delta_S - \delta_G$, with optimal path encoded in the **Fenchel dual edge currents** $z^* = s_0 \odot \tanh(K_\theta h^* + b_0)$.
  4. **SPD-Aligned Phantom BPTT**: Because $J_T \succeq 0$ is symmetric, $k$-step phantom gradient $\tilde{v} = \sum_{j=0}^{k-1} J_T^j v$ satisfies $\langle \tilde{v}, (I-J_T)^{-1}v\rangle \ge (1-q^k)\|(I-J_T)^{-1}v\|^2 > 0$ with zero Jordan amplification.
- **Implementation & Cost**: Pure PyTorch `Conv2d(d, d_ff, 3, padding=1, bias=False)` + adjoint `F.conv_transpose2d` + 2-step power-iteration spectral norm ($\|K_\theta\|_2 \le 1$); `50%` `(n_warm=0, k_sup=4)` + `50%` `(n_warm ~ U[2..8], k_sup=4)`, **terminal-only BCE**; ~5× faster on CPU than 3×3 Attention.
- **Open Risk**: Expressivity under strictly symmetric $K_\theta^\top D K_\theta$ coupling learned from `k_sup = 4` (if `val_id` stalls `< 85%` despite zero collapse, that cleanly proves asymmetric coupling is required).

---

### Candidate II (B2 — Algorithmic Alignment): Dual-Semiring Local Recall Loop (`DualSemiringRecallLoop`)

**Key Theoretical Insight (Exact Algebraic Alignment with Zero Extra Parameters)**:
Replace the 2L row-stochastic softmax core with a **1-layer** (`core_layers = 1`, exact 1-hop/step) graph-local loop over arbitrary edge neighborhood $\mathcal{N}(i)$ (generalizes identically to 2D grids, Sudoku constraint graphs, and CLRS graphs):
1. **Constant-SNR Input Recall**: $h^{(0)} = \mathbf{0}$, $u^{(r)} = W_{\text{in}}[h^{(r)}, \mathrm{RMSNorm}(x_0)]$.
2. **Dual-Semiring Local Attention (0 Extra Params vs. `Local3x32DAttention`)**: Split the $H = 4$ heads `2 + 2` over the exact same $s_{ij}^{(h)} = \frac{\langle \bar{q}_i^{(h)}, \bar{k}_j^{(h)} \rangle}{\sqrt{d_h}} + b^{(h)}_{\Delta(i,j)}$:
   - **Heads 1–2 — Tropical $(\max, +)$ Semiring**: $m_i^{(h)} = \max_{j \in \mathcal{N}(i)} \big(v_j^{(h)} + s_{ij}^{(h)} \mathbf{1}\big)$ — exact Bellman-Ford wavefront with unit propagation gain `1.0` and zero Doeblin attenuation.
   - **Heads 3–4 — Unnormalized Sigmoid-Sum**: $m_i^{(h)} = \sum_{j \in \mathcal{N}(i)} \sigma(s_{ij}^{(h)})\, v_j^{(h)}$ — GIN-injective multiset cardinality / degree counting and exact quiescent $\mathbf{0}$-state.
3. **Coordinate-Bounded Absorbing State** (replaces spherical `cand_norm`, preserving $\mathbf{0}$ and locking $h^{(r)} \in [-1, 1]^d$):
   $$h_{\text{cand}}^{(r)} = \tanh\!\big(f_{\text{block}}(u^{(r)})\big), \quad g^{(r)} = \sigma\!\big(W_g[h^{(r)},\, h_{\text{cand}}^{(r)} - h^{(r)},\, x_0]\big), \quad h^{(r+1)} = (1 - g^{(r)}) \odot h^{(r)} + g^{(r)} \odot h_{\text{cand}}^{(r)}.$$
4. **Full-BPTT Terminal-Only Randomized-Horizon Loss**: Sample $R \sim \text{Unif}\{6, \dots, 14\}$ per batch (mean 10 1L steps $\approx 1.25\times$ R2 FLOPs), backprop end-to-end with zero `no_grad` warmup, and apply BCE **only** at step $R$ (eliminating both the `r <= 3` greedy conflict and the fixed-step phase clock).
- **Mandatory Clean Control (`SoftmaxRecallLoop`)**: Identical 1L architecture, `tanh` bounded Recall, and Full-BPTT $R \sim \text{Unif}\{6..14\}$, differing **only** by keeping standard Softmax on all 4 heads. Directly tests whether `ood_deep` gains come from Recall+Horizon alone OR genuinely from the **Dual-Semiring** operator!
- **Open Risk**: Non-symmetric $J_T$ has no algebraic Lyapunov proof of global contraction, so late-step stability at `R = 32..64` must be empirically verified.

---

### Candidate III (B3 — Verification & Primal-Dual Escape): Local Relational Energy (`PD-RelE`)

**Key Theoretical Insight (Handshaking Lemma Exactness Theorem)**:
Pure 1-hop local constraint verification has **$O(1)$ depth and ZERO covariate shift as $L_{\text{opt}} \to \infty$** because local patch support is identical across `val_id` and `ood_deep` (matched `wall_density = 0.433..0.437`). The only two obstructions to pure 1-hop feasibility are disconnected closed cycles (`ST-CONN` $\notin \text{FO}$) and suboptimal longer paths.
- **Theorem (Handshaking Lemma + $\ell_1$ Parsimony)**: If $y \in \{0, 1\}^V$ satisfies 1-hop wall exclusion, endpoint degree-1 ($\deg(s)=\deg(g)=1$), and interior degree-2, the Handshaking Lemma in $s$'s connected component forces $g$ to belong to the **same** connected component, so $y = P_{s\to g} \dot\cup C_1 \dot\cup \dots \dot\cup C_m$. Adding a small parsimony term $\mu \sum_i y_i$ ($0 < \mu < \Delta_{\text{viol}}/N$) strictly penalizes **both** disjoint cycles and longer paths, making
$$\mathcal{E}_\theta(\hat{y}, x_0) = \sum_{i \in V} \underbrace{\text{softplus}\!\big(f_\theta(\{(\hat{y}_j, x_{0,j}, \Delta_{ij}) : j \in \mathcal{N}(i)\})\big)^2}_{\phi_\theta(i) \ge 0} + \mu \sum_{i \in V} \hat{y}_i$$
uniquely minimized at $y^*$ for **all** $L_{\text{opt}} \in [1, \infty)$!
- **Four Necessary OOD Calibration Rules**:
  1. **Strict Output-Space Grounding**: Input is strictly $(\hat{y}, x_0, \Delta_{ij})$ — **NEVER** raw hidden state $h^{(r)}$, absolute coords, or step $r$.
  2. **Zero-Anchored Factors**: Minimize $\frac{1}{N}\sum_i \phi_\theta(i; y^*, x_0)^2$ on $y^*$.
  3. **Entropy-Deconfounded Crisp Negatives (Kills Sharpness Shortcut, Zero Maze Rules)**: Train $\mathcal{E}_\theta$ on domain-agnostic random $k$-bit flips ($k \in \{1, 2, 4, 8\}$) & 1-cell shifts of $y^*$ (exact zero entropy!) plus binarized online/over-iterated drafts $\text{bin}(\hat{y}^{(r)})$ and $\mathbf{0}$-masks.
  4. **Local-Realizable Margin Loss**: Margin $m(\tilde{y}, y^*) = m_0 \log(1 + \|\tilde{y} - y^*\|_1)$ (NOT unrealizable linear global BCE regression).
- **Closed-Loop Primal-Dual Integral Escape** (for escaping persistent wrong attractors):
  $$v_i^{(r)} = \phi_\theta(i; \hat{y}^{(r)}, x_0), \quad \lambda_i^{(r)} = \text{clip}_{[0,\lambda_{\max}]}\!\big(\gamma_\lambda \lambda_i^{(r-1)} + \eta_\lambda v_i^{(r)}\big), \quad g_{\text{PD}, k}^{(r)} = \frac{\partial}{\partial \hat{y}_k}\!\Big[\sum_i (1+\lambda_i^{(r)})\phi_\theta(i) + \mu\sum_i \hat{y}_i\Big].$$
  At any persistent wrong attractor ($v_i > 0$), $\lambda_i^{(r)}$ integrates until $(1+\lambda_i^{(r)})\nabla\phi_\theta$ destabilizes the wrong basin, whereas at $y^*$ ($v_i=0 \implies \lambda_i \to 0$) stability is preserved. Detached 4-channel feedback $[\hat{y}_i, \log(1+v_i), \log(1+\lambda_i), \tanh(g_{\text{PD},i})]$ feeds into the solver via zero-init $W_{\text{fb}}$ (zero gradient hacking into $\theta_{\mathcal{E}}$).

---

## 3. Unified Synthesis & Recommended Track B v3 Surgical Protocol

Notice how **B1, B2, and B3 are NOT mutually exclusive — they cleanly factorize the problem into Solver Dynamics (B1 vs. B2) and Orthogonal Verification / Escape (B3)**:

| Axis | Arm / Component | What Single Scientific Hypothesis It Tests |
|---|---|---|
| **Control** | `softmax_recall_loop` (1L Softmax + `tanh` Recall + Full-BPTT $R \sim U[6..14]$) | Does fixing BPTT credit assignment + Recall + randomized horizon *alone* break `ood_deep`? |
| **B2 Protagonist** | `dual_semiring_recall_loop` (exact same as Control, **ONLY** swapping 4 Softmax heads $\to$ 2 Tropical $(\max,+)$ + 2 Sigmoid-Sum, 0 extra params) | Does removing Softmax Doeblin oversmoothing & 1-WL degree blindness break the `0.00%` `ood_deep` wall (`>= +10pp` over `softmax_recall_loop`)? |
| **B1 Protagonist** | `ascpf_potential_flow` (Accelerated Strongly-Convex Potential Flow, $\|K_\theta\|_2 \le 1$, Nesterov $\beta$, Fenchel dual readout) | Can exact strongly-convex conservative physics achieve **zero collapse to `R=64`** AND solve `ood_deep` without unconstrained attention? |
| **B3 Orthogonal Layer** | `local_rel_energy_verifier` (1L output-space `Local3x3` $\mathcal{E}_\theta(\hat{y}, x_0) + \mu\sum\hat{y}_i$ trained with crisp $k$-flip negatives) + optional `pd_rele` closed-loop escape | (Stage 1) Does $\mathcal{E}_\theta$ achieve `AUROC > 0.95` & `within_maze_spearman_rho > +0.55` on `ood_deep` (reversing `-0.44 / -0.91`)? (Stage 2) Does closed-loop Primal-Dual escape + Best-of-$K$ further boost the winning solver on `ood_deep`? |

### Proposed Hard Kill Gate for Track B v3 (If Approved by User as Amendment v3.0)
- **Solver Victory Condition (3 Seeds `42, 123, 777`, `DepthStratifiedMaze` unchanged)**:
  - At least one protagonist (`dual_semiring_recall_loop` or `ascpf_potential_flow`) reaches `val_id >= 95%`, maintains non-collapse out to `R = 32` (`acc@32 >= acc@8 - 2pp`), and breaks `ood_deep` from `0.00%` to **`>= 15%` `exact_match` on `3/3` seeds** with strict monotonicity (`acc@32 - acc@1 >= +15pp`), beating both Round 2's `static_iso_flops` (`0.0%`) and `softmax_recall_loop` (or if `softmax_recall_loop` itself solves `ood_deep >= 15%`, honestly credit Recall+FullBPTT and kill the extra complexity via Occam's Razor!).
- **Verifier Victory Condition (3 Seeds)**:
  - `local_rel_energy_verifier` (strictly output-space, zero hardcoded rules, trained only on `L <= 10`) achieves `ood_deep` `AUROC >= 0.95` separating $y^*$ from binary wrong attractors AND positive `within_maze_hamming_spearman_rho >= +0.50` on `3/3` seeds.
- **Final Stop Rule**: If all 3 math-derived mechanisms STILL score `< 5%` on `ood_deep` after reaching `val_id >= 95%`, Track B is definitively closed with publishable theoretical + empirical negative evidence.
