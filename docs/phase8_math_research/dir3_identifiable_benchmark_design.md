# Direction 3 Identifiable Depth-Extrapolation Benchmark Theory & Track A Multi-Scale Audit (`d=64 → d=128 1D-ARC → 130M`)

> **Date**: 2026-12-29 | **Branch**: `feat/phase8-explore`  
> **Parent Blueprint**: [`docs/28_phase8_pure_math_blueprint.md`](../28_phase8_pure_math_blueprint.md) | **Track B Closure Ledger**: [`docs/27_track_b_final_closure_and_track_a_handoff.md`](../27_track_b_final_closure_and_track_a_handoff.md)  
> **Companion Appendices**: [`dir1_surprise_revision.md`](dir1_surprise_revision.md) | [`dir2_continual_memory.md`](dir2_continual_memory.md) | [`dir3_verifiable_ttc.md`](dir3_verifiable_ttc.md) | [`docs/26_track_a_stage2_1d_arc_blackboard.md`](../26_track_a_stage2_1d_arc_blackboard.md)  
> **CPU Verification Script**: [`scripts/phase8/math_verify/verify_dir3_identifiability.py`](../../scripts/phase8/math_verify/verify_dir3_identifiability.py) (**`7/7 PASS` in `1.919s`**, CPU-only, zero training loops)

---

## Executive Summary

This document resolves two foundational theoretical obstructions before spending Phase 8 GPU compute on Track B (`Flagship #4`) or scaling Track A (`Flagships #1–#3`) from Stage A1 (`d=64`) to Stage A2 (`d=128, 1D-ARC`) and `130M` (`d=768, FineWeb/RULER`):

1. **Task 1 — Solving the Track B Algorithmic Identifiability Obstruction (`TwinGateDetourMaze`, `B2-Identifiable`)**:
   - **Diagnosis**: On `9×9 DepthStratifiedMaze`, `51.7%–64.7%` of `train` mazes had **zero detour excess** (`opt_len == manhattan_dist`, mean excess `1.09–1.57` vs `10.81–11.25` on `ood_deep` — an **`8.2×–9.9×` topological regime shift**), allowing a trivial no-backtracking Manhattan greedy heuristic to solve **`65.2%–71.3%`** of `train` and an `8L Local3x3` static network (receptive field `17×17 ⊃ 9×9`) to see the entire grid in one pass (`86.3% val_id`, `0.00% ood_deep`).
   - **Exact Solution (`TwinGateDetourMaze`)**: A strictly zero-shortcut, $D_4$- and translation-equivariant twin-coupled 2D shortest-path benchmark pairing 50% **Type I (Deep Dead-End Trap Twins)** and 50% **Type II (Zero-Stub Girth-6 Competing-Cycle Twins)** across `train/val_id` (`15×15`, $L \in [16, 22]$), `ood_med` (`15×15`, $L \in [24, 32]$), `ood_deep_same` (`15×15`, $L \in [34, 42]$), and `ood_deep_large` (`21×21`, $L \in [42, 56]$) at matched detour ratio ($\rho \approx 2.9 \to 3.4$, `1.19×` vs `9.9×`), exact twin wall-count parity, and `0` cross-split $D_4$ skeleton/wall leakage.
   - **Proved Lower Bounds (Theorem 1 + Corollaries 1.1–1.3)**: Even on **`TRAIN`**, ANY $r$-local model ($L_{\text{static}} \le 8$, including `static_iso_flops` 8L `Local3x3`, even with absolute coordinates and infinite width!) incurs **exact Bayes error $\ge 50.0\%$** (`oracle_r8_err = 50.0%`); Manhattan greedy incurs **`88.3%` error**; bounded bidirectional BFS (`R=6`) incurs **`100.0%` error**; and infinite-round dead-end peeling ($R = \infty$) incurs **`50.0%` error** (`100.0%` failure on Type II cycles).
   - **Open-Loop Verifier Length-Blowup Cure**: Proves quantitatively why `LocalRelationalEnergyVerifier`'s 4th-power anchor (`606×` weaker gradient at $\epsilon=0.065$) + unnormalized sum + $\mu > 0$ caused linear `pos_E` growth (`1.15 → 1.60 → 1.87`) and inverted right at $L \approx 16$ (`E_stub ≈ 1.59`), whereas `PD-ALCE v2`'s $\frac{1}{N}\sum v_i + E_{\max}(v; \tau)$ + linear anchor + $\mu \equiv 0$ grows only as **$O(\tau \log L)$** (`3.5×–5.3×` stub margin out to $L = 60$).

2. **Task 2 — Track A Multi-Scale Math Audit (`d=64 → d=128 1D-ARC → 130M`) & Critical `1D-ARC` Multi-Chunk CUSUM Catch**:
   - **Critical Bug Caught Before GPU Launch**: In official `1D-ARC`, a single demo spans `19–71` tokens (up to `191` in `1d_padded_fill`) — **`7.0` `C=8` chunks on average**. Across real Exam 4 episodes, ONE single corrupted demo emits **`8.85–8.95` differing output pixels spanning `2.58–2.67` consecutive `C=8` chunks (`91.7%` $\ge 2$ chunks)**, while `60%–80%` of output pixels are matching background `0`s! Consequently, Stage A1's un-capped token-level CUSUM suffers a **two-sided catastrophe on `1D-ARC`**:
     1. **Exam 4 False Flushes**: **`52.5%`** (`BayesDelta-SR v2`) and **`60.0%`** (`DF-SDN v2+` / `SBRM-PEBF-CSTE`) of single corrupted demos falsely cross `h_cus / h_flip` and **wipe all 4 clean demos** (distinct spatial pixel keys defeat `d_dist`!).
     2. **Exam 1 Background-Pixel Amnesia**: Matching `0` pixels emit unbounded $-\kappa$ drift between shifted demos, dragging 2-shot shift detection down to **`53.3%`**!
   - **Locked Scale-Invariant Fix (`RB-CUSUM`, Theorem 2)**: **Asymmetric Refractory-Budget CUSUM** (`+2` FP32 state floats/group or regime, exact $O(\log_2 C)$ parallel linear-affine + 3-tuple scans, `par_err = 2.7e-15`, zero hardcoded token IDs) decouples the dimensionless burst ceiling ($\Delta_+ = 1.00, \Delta_- = 0.35, h_{\text{rb}} = 1.25$) from the saturation rate ($\tau_+ = \tau_- = 0.50$). Verified on real `1D-ARC` episodes: **`0.0%` Exam 4 false flush (`maxS = 1.04 < 1.25`)**, **`100.0%` Exam 1 2-shot detection**, exact Stage A1 3-token backwards compatibility, and `130M` zero-delimiter 100-token burst immunity (`maxS = 1.00 <= 1.00`).
   - **Four Additional `d_h = 16 → 32 → 64` Scaling Locks**: (i) `SBRM-PEBF-CSTE` Step-0 RBF sharpness **$\beta_0(M) = \log M$** (curing `22.3×` background dilution at `M=512`), (ii) `BayesDelta-SR v2` **`G=1`** Iso-State lock (`1.007× / 0.965×` `gdn_exact`) + **`C_sub=8`** sub-chunking at `C=32` (capping $\|(I+\tilde{A})^{-1}\|_\infty$ from `31.4` to `7.9`), (iii) `DF-SDN v2+` **`d_p = 4 → 6 → 8`** (`0.865× → 0.956× → 0.992×` Iso-State, Even-Parity `cos` probe separation improving **`+2.77σ → +3.70σ → +4.18σ`**) + `no_grad` Pass-1 WY at `C=32` + `OAB-MetaMem v2` strictly OFF on `1D-ARC`/`130M`, and (iv) `SBRM-PEBF-CSTE` $\lceil\sqrt{N_c}\rceil$ checkpointing for `130M` VRAM.

---

# Part I — Solving the Track B Algorithmic Identifiability Obstruction

## 1. Exact Mathematical Post-Mortem of `9×9 DepthStratifiedMaze`

In [`docs/27`](../27_track_b_final_closure_and_track_a_handoff.md) §1, all 9 Track B architectures across 3 rounds scored **`0.00%` (`0/500`) on `ood_deep`** (`L ∈ [16, 22]`), even after `dual_semiring_recall_loop` and `softmax_recall_loop` cured overthinking collapse completely (`val_id = 100.0% / 99.8%`, `loss = 1.56e-5`, `R=64` stable). Inspecting [`src/ruleshift/phase8/track_b/benchmarks.py`](../../src/ruleshift/phase8/track_b/benchmarks.py) exposes **four compounding mathematical flaws** that rendered global shortest-path planning statistically unidentifiable from `train`:

1. **Finite-Grid Detour Collapse (`8.2×–9.9×` Regime Shift)**: On a fixed $9 \times 9$ grid, the Manhattan distance between random reachable pairs cannot exceed $\sim 8$ (mean `5.63` on `train`, `7.74` on `ood_deep`). Stratifying solely by shortest-path length $L$ forced `train` ($L \in [4, 10]$) to have mean detour excess $E := L - d_1(S, G) = \mathbf{1.37}$ (`1.09` in the T1 150-maze audit, with **`51.7%–64.7%` having $E \equiv 0$** — pure Manhattan staircases!), whereas `ood_deep` ($L \in [16, 22]$) had mean detour excess **$E = 11.25$** (`0.0%` zero-excess, `93.5%` having $E \ge 6$).
2. **Trivial Greedy Solvability on `TRAIN`**: A single-pass, zero-backtracking Manhattan-greedy walker already solves **`65.2%–71.3%`** of `train` (`val_id: 67.0%`) — and a radius-4 local bounding-box corridor heuristic solves **`> 95%`** of `train` — leaving almost zero training gradient pressure to learn deep dead-end pruning or global cycle comparison.
3. **Receptive-Field Horizon Saturation (`17×17 ⊃ 9×9`)**: An 8-layer `Local3x3` static model (`static_iso_flops`) has Chebyshev ($L_\infty$) receptive radius $r = 8$, i.e., a $17 \times 17$ receptive window that covers **100% of a $9 \times 9$ grid** from every single cell! Thus `static_iso_flops` 8L Local `3×3` hit `86.3%` on `val_id` purely via fixed-depth spatial template matching without learning any depth-invariant fixed-point recurrence.
4. **Confounded Active-Cell Density Shift (`17.5% → 43.8%`)**: Holding grid size fixed at $9 \times 9$ (~45.6 open cells) while scaling $L$ from `7 → 19` caused active path coverage $(L+1)/N_{\text{open}}$ to jump **`2.5×`**, directly triggering `LocalRelationalEnergyVerifier`'s linear `pos_E` blowup (`1.15 → 1.87`, §4).

---

## 2. Formal Specification of `TwinGateDetourMaze` (`B2-Identifiable`)

To make global shortest-path planning **mathematically mandatory even on `TRAIN`** while testing **pure $R \to \infty$ iteration extrapolation** on `OOD_DEEP`, we formulate **`TwinGateDetourMaze` (`B2-Identifiable`)** — retaining the exact 4-token grid vocabulary (`0=WALL, 1=OPEN, 2=START, 3=GOAL`), exact 4-neighbor BFS uniqueness (`ways[G] == 1`), and exact programmatic verifier [`verify_maze_prediction`](../../src/ruleshift/phase8/track_b/benchmarks.py#L138-L234), while replacing naive depth-only sampling with **Coupled Twin-Gate Topology Construction**.

### 2.1 Twin-Coupled Topology Construction (Canonical Pre-$D_4$ Frame)

On a square grid of size $H \times H$ with $H \in \{15, 21\}$ (chosen so $H \equiv 0 \pmod 3$, giving exact zero-remainder $3 \times 3$ tiling $G = 25$ and $G = 49$ for `SC-BPC v2`!), every sample is generated as an **exact twin pair $(X, X')$** from a randomized base skeleton $B_0$:

1. **Randomized Anchor Placement & Critical Horizon $r_{\text{req}}$**:
   - Sample Start $S = (r_S, c_S)$ with $r_S \in \{\lfloor H/2\rfloor - 1, \lfloor H/2\rfloor, \lfloor H/2\rfloor + 1\}$, $c_S \in \{0, 1\}$, and Goal $G = (r_G, c_G)$ with randomized off-row offset $r_G \in \{r_S - 1, r_S, r_S + 1\}$ and $c_G$ chosen so the target shortest-path length $L \in [L_{\min}, L_{\max}]$ satisfies the **matched detour ratio** $\rho = L / d_1(S, G) \in [\rho_{\min}, \rho_{\max}]$ (with parity $L \equiv d_1(S, G) \pmod 2$).
   - Place the **distant decision gate column** at $c_{\text{gate}} \in \{c_S + r_{\text{req}} + 1, \dots, H - 2\}$, locking the exact Chebyshev ($L_\infty$) separation between both fork exits $v_A^* = (r_S - 1, c_S)$, $v_B^* = (r_S + 1, c_S)$ and EVERY gate cell $w \in \mathcal{W}_{\text{gate}} \subseteq \{c_{\text{gate}}, c_{\text{gate}} + 1\}$:
     $$\min_{v^* \in \{S, v_A^*, v_B^*\}}\;\min_{w \in \mathcal{W}_{\text{gate}}}\; \|v^* - w\|_\infty \;\ge\; c_{\text{gate}} - c_S \;\ge\; r_{\text{req}} + 1$$
     Specifically: **$r_{\text{req}} = 8$ on $15 \times 15$** (strictly exceeding `static_iso_flops` 8L `Local3x3`!) and **$r_{\text{req}} = 12$ on $21 \times 21$**.
2. **Two Disjoint Randomized Meandering Branches + Central Greedy Lure + Growing-Tree Fill**:
   - Carve Upper Branch $P_A$ in rows $[0 \dots \min(r_S, r_G) - 1]$ and Lower Branch $P_B$ in rows $[\max(r_S, r_G) + 1 \dots H - 1]$, each routing from $S$ via randomized **wall-separated width-2 U-bends** (`cols [cc, cc+2]` with solid wall at `cc+1`, staying $\ge 2$ rows clear of the return leg) to the vertical gate segment on $c_{\text{gate}}$ and returning to $G$, with exact equal base length $L(P_A) = L(P_B) = L$.
   - Carve a **central greedy Manhattan lure** from $(r_S, c_S + 1)$ east toward $G$, terminating behind a wall $\ge 2$ cells short of $G$.
   - Mask a 1-cell buffer around $P_A \cup P_B \cup \text{lure} \cup \mathcal{W}_{\text{gate}}$ and fill all remaining wall regions with a **randomized parity-shifted growing-tree background maze**, normalizing wall density to `~0.58–0.60` uniformly across all splits.
3. **50/50 Twin Gate Mixture (Exact Wall-Count Parity)**:
   - **Type I — Deep Dead-End Trap Twins (`50%`)**: Let $w_A = (r_{A,\text{mid}}, c_{\text{gate}})$ and $w_B = (r_{B,\text{mid}}, c_{\text{gate}})$. Set $X = B_0 \setminus \{w_B\}$ (open $w_A$, block $w_B$) and $X' = B_0 \setminus \{w_A\}$ (block $w_A$, open $w_B$). Thus $P_A$ is the unique shortest path in $X$ while $P_B$ becomes a deep dead-end trap of length $\ge 11$ (and symmetrically in $X'$), with $\text{walls}(X) \equiv \text{walls}(X')$.
   - **Type II — Zero-Stub Girth-6 Competing-Cycle Twins (`50%`)**: On each branch's vertical gate segment $(r_{\text{far}}, c_{\text{gate}}) \to (r_{\text{mid}}, c_{\text{gate}}) \to (r_{\text{ret}}, c_{\text{gate}})$, toggling **SHORT** (open $(r_{\text{mid}}, c_{\text{gate}})$, length 2) vs **BUMP** (close $(r_{\text{mid}}, c_{\text{gate}})$ and open the 3-cell detour $(r_{\text{far}}, c_{\text{gate}}+1) \to (r_{\text{mid}}, c_{\text{gate}}+1) \to (r_{\text{ret}}, c_{\text{gate}}+1)$, length 4) creates a **girth-6 local length switch** ($\Delta L = 2$) with **zero dead-end stubs** (`deg(v) >= 2` on every cell of $P_A \cup P_B$!). Set $X = (A\text{=SHORT}, B\text{=BUMP})$ and $X' = (A\text{=BUMP}, B\text{=SHORT})$:
     - In $X$: $(L_A, L_B) = (L, L+2)$, unique shortest path $P_A$, $\text{walls}(X) \equiv \text{walls}(X')$;
     - In $X'$: $(L_A, L_B) = (L+2, L)$, unique shortest path $P_B$, $\text{walls}(X') \equiv \text{walls}(X)$.
4. **Full $D_4$ Symmetry & Zero-Leakage Split Partitioning**:
   - Apply the same uniform random $g \in D_4$ (8 rotations/reflections) to $(X, X', Y^*, Y'^*)$.
   - **Mandatory Twin-Cohesion & Zero-Leakage Invariant**: Both twins $(X, X')$ ALWAYS reside in the **same split**, and ALL splits are deduplicated globally by BOTH the $D_4$-canonical base-skeleton hash `canonical_grid_hash(B_0)` AND both wall hashes `canonical_wall_hash(X), canonical_wall_hash(X')`. Zero base topology ever crosses a split boundary.

### 2.2 Five Splits & Regime-Shift Elimination Table

| Split | Grid $H\times H$ (`SC-BPC` tiles) | Target $L$ | Horizon $r_{\text{req}}$ | Target $\rho$ | Verified Mean $L$ (`T2`) | Verified Mean $\rho$ (`T2`) | Role |
|---|---|---|---:|---|---:|---:|---|
| `train_15` | `15×15` (`G=25` $3\times 3$) | `[16, 22]` | `8` (`> 8L static`) | `[2.4, 3.8]` | `20.5` | `2.86` | Training (`3,000` twins = `6,000` mazes) |
| `val_id_15` | `15×15` (`G=25`) | `[16, 22]` | `8` | `[2.4, 3.8]` | `20.5` | `2.86` | ID generalization (`250` twins = `500` mazes) |
| `ood_med_15` | `15×15` (`G=25`) | `[24, 32]` | `8` | `[2.4, 4.0]` | `28.5` | `3.30` | `1.4×` same-grid depth extrapolation (`500` mazes) |
| `ood_deep_15` | `15×15` (`G=25`) | `[34, 42]` | `8` | `[2.6, 4.4]` | `37.4` | `3.95` | `1.8×–2.2×` fixed-$N$ (`N=225`) depth extrapolation (`500` mazes) |
| **`ood_deep_21`** | **`21×21` (`G=49` $3\times 3$)** | **`[42, 56]`** | **`12`** | **`[2.4, 3.8]`** | **`48.6` (`2.37×`)** | **`3.41` (`1.19×`)** | **Primary `2.4×–3.5×` depth + size extrapolation (`500` mazes)** |

Compare the regime-shift ratio between `train` and `ood_deep`:
- Old `9×9 DepthStratifiedMaze`: detour excess jumped **`1.09 → 10.81` (`9.9×` shift)** (`1.37 → 11.25`, `8.2×` on full 5.5K seed), zero-excess dropped **`64.7% → 0.0%`**, path open-cell coverage jumped **`17.5% → 43.8%` (`2.5×`)**.
- New `TwinGateDetourMaze` (`train_15 → ood_deep_21`): detour ratio $\rho$ shifts only **`2.86 → 3.41` (`1.19×`)**, zero-excess is **`0.0%` on ALL splits**, Type I/II ratio is **`50/50` on ALL splits**, wall density is **`~0.59` on ALL splits**, and `ood_deep_21` max path $L = 56$ stays strictly below `MS-PDHG v2`'s flat box ceiling $B = 64$ ($\max |u| = L/2 \le 28 < B/2 = 32$).

---

## 3. Formal Information-Theoretic & Algorithmic Lower Bounds

### 3.1 Theorem 1 (Exact Finite-Receptive-Field $\ge 50.0\%$ Bayes Error Lower Bound on `TRAIN`)

Let $B_\infty(v, r) := \{u \in \{0,\dots,H-1\}^2 : \|u - v\|_\infty \le r\}$ denote the $(2r+1)\times(2r+1)$ Chebyshev ball of radius $r$ around cell $v$. Note that $B_\infty(v, r)$ is the **exact maximal receptive field** of ANY $r$-layer `Local3x3` network (including `static_iso_flops` with $L_{\text{static}} = r$ layers, arbitrary hidden width $D$, arbitrary heads $H$, and even arbitrary **non-translation-equivariant** coordinate-dependent weights!) and strictly contains both the 4-neighbor $L_1$ ball $B_1(v, r)$ and the graph-distance ball $B_G(v, r)$.

**Theorem 1 (Le Cam Two-Point Indistinguishability Lower Bound).**
*Let $\mathcal{P}$ be the `TwinGateDetourMaze` distribution on `train_15` ($r = 8$) or `ood_deep_21` ($r = 12$). Let $f_r : \{0,1,2,3\}^{H \times H} \to \Delta(\{0,1\}^{H \times H})$ be ANY (possibly randomized, possibly coordinate-aware, infinite-width, Bayes-optimal) $r$-local predictor whose marginal output distribution at each cell $v$ depends only on $(X|_{B_\infty(v, r)}, v)$. Then:*
1. *(Zero Conditional Mutual Information)*: At both fork exits $v^* \in \{v_A^*, v_B^*\}$,
   $$I\!\Big(Y^*_{v^*} ;\; \big(X|_{B_\infty(v^*, r)},\, v^*\big)\Big) \;\equiv\; 0 \qquad \Longleftrightarrow \qquad H\!\Big(Y^*_{v^*} \;\Big|\; X|_{B_\infty(v^*, r)},\, v^*\Big) \;\equiv\; 1 \text{ bit}$$
2. *(Exact $\ge 50.0\%$ Exact-Match Error Floor on `TRAIN`)*:
   $$\Pr_{(X, Y^*) \sim \mathcal{P}}\!\big[\hat{Y}(X) \neq Y^*\big] \;\ge\; \Pr_{(X, Y^*) \sim \mathcal{P}}\!\big[\hat{Y}_{v_A^*}(X) \neq Y^*_{v_A^*}\big] \;\ge\; \mathbf{\frac{1}{2} = 50.0\%}$$

*Proof.* By §2.1, $\mathcal{P}$ is an exact uniform mixture over twin pairs $(X, X' = \Phi(X))$ generated from base skeletons $B_0$ under the measure-preserving involution $\Phi$ swapping the distant gate state on $\mathcal{W}_{\text{gate}}$. For every twin pair $(X, X')$:
- Every cell where $X$ and $X'$ differ belongs to $\mathcal{W}_{\text{gate}}$, which satisfies $\|v^* - w\|_\infty \ge r + 1$ for every $w \in \mathcal{W}_{\text{gate}}$ and $v^* \in \{v_A^*, v_B^*\}$ (invariance of $L_\infty$ distance under $D_4$ preserves this inequality identically after $D_4$ transformation!). Hence:
  $$X\big|_{B_\infty(v^*, r)} \;\equiv\; X'\big|_{B_\infty(v^*, r)} \qquad \text{bit-for-bit}$$
- Consequently, the marginal law of any $r$-local predictor at $v^*$ is identical on both twins: $q(X) := \Pr[\hat{Y}_{v^*}(X) = 1 \mid X] \equiv \Pr[\hat{Y}_{v^*}(X') = 1 \mid X'] = q(X')$.
- Meanwhile, by exact BFS uniqueness and the twin switch construction, $Y^*_{v_A^*}(X) = 1$ and $Y^*_{v_A^*}(X') = 0$ (so $Y^*_{v_A^*}(X) + Y^*_{v_A^*}(X') \equiv 1$). Therefore, for every pair $(X, X')$:
  $$\frac{1}{2}\Big(\Pr[\hat{Y}_{v_A^*}(X) \neq Y^*_{v_A^*}(X)] + \Pr[\hat{Y}_{v_A^*}(X') \neq Y^*_{v_A^*}(X')]\Big) = \frac{1}{2}\big((1 - q(X)) + q(X)\big) \equiv \mathbf{\frac{1}{2}}$$
- Taking the expectation over $\mathcal{P}$ and using $\{\hat{Y}_{v_A^*} \neq Y^*_{v_A^*}\} \subseteq \{\hat{Y} \neq Y^*\}$ yields $\Pr[\hat{Y} \neq Y^*] \ge \frac{1}{2}$ identically. Since $P(Y^*_{v^*} = 1 \mid X|_{B_\infty(v^*, r)}, v^*) \equiv \frac{1}{2}$ a.s., $H(Y^*_{v^*} \mid X|_{B_\infty(v^*, r)}, v^*) \equiv 1$ bit and $I = 1 - 1 \equiv 0$. $\square$

### 3.2 Corollaries: Simultaneous Elimination of ALL Four Shortcut Families

- **Corollary 1.1 (Greedy & Bounded-Lookahead Corridor Heuristics — Error $\ge 50.0\%$, Empirically `88.3%`)**:
  Because $X$ and $X'$ share identical $(S, G)$, identical wall counts, and identical $17\times 17$ local patches around $S$, ANY greedy heuristic (Manhattan greedy, $A^*$ with heuristic-only no-backtrack, or $k$-step beam/corridor lookahead with $k \le r$) MUST choose the exact same first fork exit on both $X$ and $X'$, incurring exact error $\ge 50.0\%$ on every twin pair — and with the central Manhattan lure trap, deterministic Manhattan greedy incurs **`88.3%` error** on `train_15` (`T3`, vs only `28.7%` error on `9×9 DepthStratifiedMaze`!).
- **Corollary 1.2 (Infinite-Round Dead-End Peeling / Connectivity-Only Solvers — Error $\ge 50.0\%$)**:
  On every Type II Competing-Cycle maze (`50%` of every split), every vertex $v \in P_A \cup P_B$ satisfies $\deg_{P_A \cup P_B}(v) \ge 2$ (zero dead-end stubs!). Thus iterative degree-1 dead-end pruning leaves the entire cycle $P_A \cup P_B$ strictly invariant even as $R \to \infty$, failing **`100.0%`** of Type II mazes (`>= 50.0%` total error, verified `T3`: `inf_peel_err = 50.0%, type2 = 100.0%`). Solving `TwinGateDetourMaze` therefore **provably forces exact shortest-path distance comparison** (Tropical Bellman–Ford / Primal-Dual min-cost flow LP), not mere connectivity/peeling!
- **Corollary 1.3 (Bounded-Depth Global-Attention Transformers — Honest Scope & Conditional Complexity Wall)**:
  Theorem 1's finite-ball bound does **not** unconditionally apply to an $L_{\text{static}}$-layer **global** $O(N^2)$ attention model because 1 global layer has infinite spatial radius. However, global-attention static models face three sharp structural obstructions on `TwinGateDetourMaze`:
  1. *Serial Pointer-Doubling Depth Wall (Sanford–Hsu–Telgarsky 2024 / MPC 1-vs-2-Cycle Conjecture)*: Determining $s$-$t$ shortest-path connectivity on graphs of path length $L$ with bounded width $D = O(1) \ll N$ and $O(\log N)$ precision requires $\Omega(\log L)$ global attention layers via pointer doubling; on `ood_deep_21` ($L \le 56$), fixed-$L_{\text{static}}$ models trained on $L \le 22$ cannot dynamically extend pointer-doubling depth.
  2. *Size-Extrapolation Failure*: Any global-attention model relying on absolute 2D positional embeddings cannot even execute on `ood_deep_21` ($21 \times 21$, $N = 441$ vs $N = 225$), while 2D-RoPE global attention suffers OOD relative offset shifts and $O(N^2)$ attention dilution (already confirmed empirically in Round 1 [`docs/27`](../27_track_b_final_closure_and_track_a_handoff.md) §1.1: `8L Global Attn 888K` fell `83.5% → 6.8% → 0.00%`).
  3. *Iso-FLOPs / Iso-State Advantage of Local Recurrence*: Global attention costs $O(N^2 D)$ per layer (`441^2 = 194K` pairs on `21×21`), whereas `MS-PDHG v2` and `dual_semiring_recall_loop` remain strictly $O(N D)$ translation-equivariant and scale linearly to arbitrary $H \times H$.

### 3.3 `MS-PDHG v2` LP Witness Verification on `TwinGateDetourMaze` (`T4`)

By [`dir3_verifiable_ttc.md`](dir3_verifiable_ttc.md) Theorem 1(4), on a Type II competing cycle of lengths $L_1 < L_2$ with unit edge cost $c = 1.0$, $\sigma = 0.90$, sharp box-prox $\gamma = 16.0$, and flat box $B = 64.0$, the exact equilibrium detour flow leakage is $\epsilon^* = -\frac{1}{\gamma}\log(1 - e^{-x})$ with $x = \frac{\sigma \gamma c (L_2 - L_1)}{L_1 + L_2}$ and live derivative $\sigma'_{16}(z^*) = e^{-x}$:

| Split & Cycle Lengths $(L_1, L_2)$ | $x$ | Shortest-Path Flow $1 - \epsilon^*$ | Equilibrium $\sigma'_{16}(z^*)$ | Max Potential $\|u^*\|_\infty = L_2/2$ vs $B/2 = 32$ |
|---|---:|---:|---:|---|
| `train_15` (`18 vs 20`, $\Delta L=2$) | `0.758` | **`96.0%`** | `0.47` (live) | `10 < 32` (0 clipping) |
| `ood_med_15` (`28 vs 30`, $\Delta L=2$) | `0.497` | **`94.1%`** | `0.61` (live) | `15 < 32` (0 clipping) |
| `ood_deep_15` (`38 vs 40`, $\Delta L=2$) | `0.369` | **`92.7%`** | `0.69` (live) | `20 < 32` (0 clipping) |
| `ood_deep_21` (`48 vs 50`, $\Delta L=2$) | `0.294` | **`91.5%`** | `0.75` (live) | `25 < 32` (0 clipping) |
| `ood_deep_21` (`52 vs 56`, $\Delta L=4$) | `0.533` | **`94.5%`** | `0.59` (live) | `28 < 32` (0 clipping) |

---

## 4. Open-Loop Verifier Analysis: Why `PD-ALCE v2` Eliminates `LocalRelationalEnergyVerifier`'s `1.15 → 1.87` Length Blowup

### 4.1 Exact Root-Cause Derivation of `LocalRelationalEnergyVerifier`'s `3k` Rollout Inversion

In Round 3 ([`docs/27`](../27_track_b_final_closure_and_track_a_handoff.md) §1.2 & `results/phase8/track_b/b3_seed42_final_stop/verifier_cal_3k_s42.json`), [`LocalRelationalEnergyVerifier`](../../src/ruleshift/phase8/track_b/models_v3.py#L920-L1058) scored `0.991` synthetic AUROC on `ood_deep` yet **inverted catastrophically to `0.3323` AUROC (`ham_rho = -0.427`)** on converged `3k` solver rollouts (`val_id: pos_E = 1.146, AUROC = 0.909` $\to$ `ood_med: pos_E = 1.604, AUROC = 0.562` $\to$ `ood_deep: pos_E = 1.871, AUROC = 0.332`). Even `ablation_mu_zero` ($\mu \equiv 0$) suffered `pos_E` growth `0.974 → 1.397 → 1.737` and dropped to `0.9080` (`ham_rho = -0.181`).

Three exact mathematical flaws caused this inversion:

1. **4th-Power Vanishing Anchor Gradient**: `LocalRelationalEnergyVerifier` defined $\phi_i = \operatorname{softplus}(a_i)^2$ and trained `anchor_loss = pos_out.phi.pow(2).mean()` $= \frac{1}{N}\sum_{i=1}^N \operatorname{softplus}(a_i)^4$. Its gradient w.r.t. pre-activation $a_i$ vanishes as the **cube**:
   $$\left|\frac{\partial \mathcal{L}_{\text{anchor}}^{\text{old}}}{\partial a_i}\right| = \frac{4}{N}\operatorname{softplus}(a_i)^3 \sigma(a_i)$$
   At equilibrium active-cell residual $\phi_i = \epsilon_{\text{act}} = 0.065$ ($\operatorname{softplus}(a_i) = 0.255$), $|\partial \mathcal{L}_{\text{anchor}}^{\text{old}} / \partial a_i| = \mathbf{1.8 \times 10^{-4}}$ — **`606×` weaker** than `PD-ALCE v2`'s linear-anchor gradient (`T5`)! Against margin-loss pushback from flipped negatives, active path cells stall at $\epsilon_{\text{act}} \approx 0.065$/cell (`0.0636`/cell empirically from `ablation_mu_zero`: $(1.737 - 0.974)/12 = 0.0636$!).
2. **Unnormalized Sum Imposes Linear Length Tax $\Omega(L \epsilon_{\text{act}})$**: Summing $\sum_{i=1}^N \phi_i + \mu \sum_{i=1}^N y_i$ yields:
   $$E_{\text{old}}(y^*) \;\approx\; (L + 1)(\epsilon_{\text{act}} + \mu) + (N - L - 1)\epsilon_{\text{bg}}$$
   At $\epsilon_{\text{act}} = 0.065, \epsilon_{\text{bg}} = 0.008, \mu = 0.005$: $E_{\text{old}}(y^*)$ climbs linearly from **`1.14` (`L=7`) → `1.52` (`L=13`) → `1.89` (`L=19`)** — matching the empirical `1.146 → 1.604 → 1.871` curve!
3. **Guaranteed Sparse-Stub Inversion Threshold**: Converged `3k` solvers fail on `ood_deep` into **near-empty sparse stubs** $\tilde{y}_{\text{stub}}$ violating Start/Goal degree at only **2 cells** ($E_{\text{old}}(\tilde{y}_{\text{stub}}) \approx 2 v_{\text{end}} + (N-2)\epsilon_{\text{bg}} \approx \mathbf{1.59}$, confirmed by `ood_med`'s `AUROC = 0.5625` right at `pos_E = 1.604`!). Inversion $E_{\text{old}}(\tilde{y}_{\text{stub}}) < E_{\text{old}}(y^*)$ is mathematically guaranteed whenever:
   $$L + 1 \;>\; \frac{2(v_{\text{end}} - \epsilon_{\text{bg}})}{\epsilon_{\text{act}} + \mu - \epsilon_{\text{bg}}} \;\approx\; 15.2 \qquad (\text{precisely the `ood_deep` boundary } L \ge 16!)$$

### 4.2 Theorem (Exponential Length-Inversion Immunity of Open-Loop `PD-ALCE v2`)

`PD-ALCE v2` ([`dir3_verifiable_ttc.md`](dir3_verifiable_ttc.md) §3.1) replaces unnormalized 4th-power sum + $\mu$ with linear-tail Pseudo-Huber residuals $v_i = \sqrt{\frac{1}{K}\|r_i\|_2^2 + \epsilon_v^2} - \epsilon_v$, **zero parsimony ($\mu \equiv 0$)**, **linear anchor loss $\mathcal{L}_{\text{pos}} = \mathcal{E}_\phi(y^*)$**, and **mean + zero-floor smooth-max**:
$$\mathcal{E}_\phi(\bar{\mathbf{p}}; x_0) \;=\; \frac{1}{N}\sum_{i=1}^N v_i \;+\; E_{\max}(v; \tau), \qquad E_{\max}(v; \tau) := \tau \log\!\Big(1 + \sum_{i=1}^N \big(e^{v_i/\tau} - 1\big)\Big) \quad (\tau = 0.1)$$

**Proposition (Logarithmic $O(\tau \log L)$ Growth & Exponential Inversion Ceiling).**
*Suppose $v_i(y^*) \le \epsilon$ on the $L+1$ active cells (and $0$ on background) while a 2-defect sparse stub $\tilde{y}_{\text{stub}}$ incurs $v_S = v_G = M \ge 1.0$. Then:*
1. **Strict $O(\tau \log L)$ Upper Bound**:
   $$\mathcal{E}_\phi(y^*) \;\le\; \frac{L+1}{N}\epsilon + \tau\log\!\big(1 + (L+1)(e^{\epsilon/\tau} - 1)\big) \;\le\; \frac{L+1}{N}\epsilon + \epsilon + \tau\log(L+1)$$
   whereas $\mathcal{E}_\phi(\tilde{y}_{\text{stub}}) \ge \frac{2M}{N} + M + \tau\log 2 > M + 0.069$.
2. **Exponential Inversion Length**: Even holding the *exact same* stale residual $\epsilon = 0.065$ where `LocalRelationalEnergyVerifier` inverted at $L = 16$, `PD-ALCE v2` keeps $\mathcal{E}_\phi(y^*) = \mathbf{0.312} \ll \mathbf{1.094} = \mathcal{E}_\phi(\tilde{y}_{\text{stub}})$ (**`3.5×` margin** at $L=19$, `T5`), and inversion requires $L + 1 > \exp((M - 2\epsilon)/\tau) \approx \mathbf{6,000}$! Moreover, because linear-anchor $\mathcal{E}_\phi(y^*)$ delivers a **`606×` stronger zero-anchoring gradient** than 4th-power $\phi^2$ (`T5`), $\epsilon$ drops to $O(10^{-2})$, giving **`5.3×` margin (`0.202 << 1.074`) even at $L = 60$ on `21×21`** (`T5`)! $\square$

### 4.3 Exact Gaifman Separation: `PD-ALCE v2` vs `SC-BPC v2` on `TwinGateDetourMaze`

- **`PD-ALCE v2`** ($L_C = 2$, `15.3K` params, `0` state, `+1.3%` FLOPs): Detects all local connectivity/degree/wall defects, broken stubs, and dead-end spurs of arbitrary length without length blowup; by Gaifman's locality theorem, it is **blind to locally-valid cycles/detours of girth $> 2 L_C + 1 = 5$**.
- **`SC-BPC v2`** (`F.unfold` $3\times 3 \to 5\times 5$ crops, `31.4K` params, `0` state, $G=25$ exact tiles on `15×15` and $G=49$ on `21×21`): Directly catches our **Type II girth-6 bump detours** (and any $2\times 2$/$3\times 3$ local cycle island) inside a single $5\times 5$ tile collar! Neither verifier can detect a globally consistent wrong-branch switch of girth $> 12$ — delineating the exact theoretical frontier of $O(1)$-state open-loop verification.

---

## 5. Pre-Registered Experimental Protocol, Kill Criteria & Runtime Budget (Track B `B2-Identifiable`)

### 5.1 Matched-Param Arms (`~220K` Non-Emb Params, `< 5%` Spread, Zero Abs PE)
1. **`static_iso_flops` (8L Local `3×3`, `~888K` params)**: Compute-matched local baseline; **provably capped at $\le 50.0\%$ on `train_15` and `val_id_15` by Theorem 1** (empirically certifies benchmark identifiability!).
2. **`static_iso_flops_global` (8L Global 2D-RoPE Attn, `~888K` params)**: Diagnostic global-attention control testing Corollary 1.3's OOD depth & `15×15 → 21×21` size-extrapolation wall.
3. **`dual_semiring_recall_loop` (1L Recall Loop, `221K` params, `R_train ~ Unif{16..28}` Full BPTT)**: Strongest Round 3 survivor (Tropical + Sigmoid-Sum + `tanh` absorbing state).
4. **`MS-PDHG v2 + T-GMRES(m=8, mu=2e-3) + R=1 Proj` (`218K` params, `N·D` Iso-State, `0` aux losses, Lock L5)**: Flagship #4 core with `R_fwd ~ Unif{32..44}` in **$O(1)$ training VRAM** (`4.2 MB`/sample on `15×15`, vs `~18 MB`/sample for `R=28` Full BPTT!), plus 1-arm ablation vs Checkpointed Full BPTT & `Neumann(8)`.
5. **Open-Loop Verifiers (Strictly Disjoint $\theta \cap \phi = \emptyset$, Zero Feedback, $\mathcal{R}_{\text{ckpt}} = \{16, 32, 64, 96, 128\}$)**: **`PD-ALCE v2`** (`15.3K`, Lock L6) vs **`SC-BPC v2`** (`31.4K`, $G=25 / 49$ exact $3\times 3$ tiles).

### 5.2 Exact Pre-Registered Kill Criteria (`3/3` Seeds `{42, 123, 777}`, Strictly `mode="final"`, Zero Oracle)

| Gate | Requirement on `3/3` Seeds (`TwinGateDetourMaze`) | Hard Kill / Fallback Action |
|---|---|---|
| **G0 (Benchmark Sanity)** | `static_iso_flops` (8L Local `3×3`) MUST score **`<= 52.0%`** exact match on `train_15` & `val_id_15` (confirming Theorem 1 empirically!) | Halt & audit dataset generator if `> 52%` (indicates horizon bug) |
| **G1 (Solver Convergence)** | Recurrent arm clears `val_id_15@R48 >= 95.0%` with `R=128` overthinking drop `<= 1.0pp` (`max|u| < 30 < B/2 = 32`) | **KILL** solver if `val_id_15 < 90%` or `@R128` drops `> 2.0pp` |
| **G2 (OOD-Deep Extrapolation)** | **`ood_med_15@R64 >= 70.0%`**, **`ood_deep_15@R96 >= 50.0%`**, AND **`ood_deep_21@R128 >= 35.0%`** (`mode="final"`), beating `static_iso_flops_global` by **`>= +25pp`** on `ood_deep_21` | **KILL** if `ood_deep_21@R128 < 15.0%` on any seed; if `MS-PDHG v2` fails to beat `dual_semiring_recall_loop` on `ood_deep_21` OR training VRAM/throughput, apply Occam's razor |
| **G3 (`T-GMRES` Credit)** | Matches Checkpointed Full BPTT(`R=36`) within `2.0pp` on `ood_deep_21` at `<= 0.60×` wall-clock AND beats `Neumann(8)` by `>= +10pp` (`unconverged_frac < 5%`) | **KILL `T-GMRES`** and default `MS-PDHG v2` to 1-Step Checkpointed BPTT |
| **G4 (Open-Loop Verifiers)** | **`PD-ALCE v2`** clears `roll_bin_AUROC >= 0.92`, `roll_ham_rho >= +0.55`, AND `pos_E(ood_deep_21) / pos_E(val_id_15) <= 1.8×` (zero sparse-stub inversion!). Keep **`SC-BPC v2`** ONLY if it beats `PD-ALCE v2` by **`>= +15pp` AUROC on Type II girth-6 detours** OR **`>= +2.0pp` anytime halting** at `FPR <= 5%` | **KILL `SC-BPC v2`** (ship cheaper `PD-ALCE v2` alone) if failing Occam margin |

### 5.3 Exact Compute & Runtime Budget (`1× T4/L4 GPU`, `3,000` Steps, `B = 64`)
- **Dataset Generation (CPU, cached once)**: `6,000 train` + `4 × 500 eval` = `8,000` mazes (`4,000` twin pairs) generates in **`~3.5s` on 1 CPU core** (`T2` measured `0.28s` for `640` mazes).
- **Per-Arm `3,000`-Step GPU Budget (`15×15`, $N = 225 = 2.78 \times 81$)**:
  - `MS-PDHG v2 + T-GMRES(m=8)` (`41.9M` FLOPs/step, `R_fwd ∈ [32, 44]`, `O(1)` VRAM `4.2 MB`/sample): **`~5.5 min/seed`** on L4 (`~16.5 min` for 3 seeds).
  - `dual_semiring_recall_loop` (`R ∈ [16, 28]` Full BPTT): **`~8.0 min/seed`** on L4 (`~24 min` for 3 seeds).
  - `static_iso_flops` (8L Local + 8L Global) + Open-Loop `PD-ALCE v2` / `SC-BPC v2` (`1,500` disjoint steps): **`~12 min` total (3 seeds)**.
  - **Total Full Track B `B2-Identifiable` 3-Seed GPU Suite**: **`~52 min` on `1× L4` (`~1.5 Colab CU`)** — strictly gated by a **1-seed (`seed=42`, `~18 min`) G0 + G2 early-exit check** before burning seeds `123, 777`.

---

# Part II — Track A Multi-Scale Mathematical Audit (`d=64 → d=128 1D-ARC → 130M`)

## 6. Critical Discovery: The `1D-ARC` Multi-Chunk Corrupted-Demo CUSUM Catastrophe

### 6.1 Empirical Token-Horizon Audit of Official `1D-ARC` (`khalil-research/1D-ARC`, 3,604 Pairs)

In Stage A1 (`ContinualRuleShift v2`), one demo was a 3-token tuple `[ctx, x, y]` ($L_{\text{demo}} = 3 \ll C = 8$), so a single 20% noisy demo emitted **at most 1 conflicting token** on **1 key**. Moving to Stage A2 (`1D-ARC`, [`continual_stream.py`](../../src/ruleshift/phase8/track_a/stage2/continual_stream.py)) fundamentally breaks this 1-demo = 1-token assumption:

| Empirical `1D-ARC` Measurement (`arc1d_data.py` & `build_exam4_episodes`) | Min | Median | Mean | P75 | P90 | Max | `C=8` Chunks (Mean / Max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 3,604 official pairs (`<TAG> t <IN> x <OUT> y <END>`) | `19` | `55.0` | **`56.20`** | `69.0` | `71.0` | `191` | **`7.46` / `24`** |
| 17/18 families (excl. `1d_padded_fill`) | `19` | `55.0` | **`52.31`** | `69.0` | `71.0` | `71` | **`6.97` / `9`** |
| Output grid tokens `y_1..y_L` (all / excl. `padded_fill`) | `7` | `25.0` | **`25.60 / 23.65`** | `32.0` | `33.0` | `93 / 33` | **`3.62 / 3.38` (max `12 / 5`)** |
| **Exam 4 differing output pixels (`y_corrupt != y_clean`) per 1 demo** | `1` | **`6.0`** | **`8.95`** | `10.2` | — | **`78`** | **`2.67` chunks touched (`91.7%` $\ge 2$, `41.7%` $\ge 3$)** |

### 6.2 Exact Diagnosis: Why ALL Three Flagships (and `sg_fast_slow`) Break on BOTH Exam 4 AND Exam 1

Tracing a single `1D-ARC` demo through Stage A1's locked CUSUM equations ([`dir1`](dir1_surprise_revision.md) §1.1, [`dir2`](dir2_continual_memory.md) §1.3 & §5.2) exposes a **severe two-sided mathematical failure**:

1. **Failure Mode 2A — Exam 4 Single-Demo False Global Flush (Defeats `d_dist` AND `bar_k_conf`!)**:
   - Inside ONE corrupted `1D-ARC` demo (`corrupt_at_last_demo`), the $m \approx 8.95$ differing output pixels (`max = 78`) occur at **distinct spatial positions** with distinct local input contexts `(x_{j-2..j+2}, y_{<j})`. Therefore, their memory write keys $k_{t_1}, \dots, k_{t_m}$ are **nearly orthogonal** ($\cos \ll 0.80$ intra-chunk, $\cos \ll 0.25$ cross-chunk), leaving **`d_dist ≈ 1.0`** on every conflicting pixel!
   - Even if keys shared a partial tag component, the `~20.8` matching output pixels (`y_corrupt[j] == y_clean[j]`) interspersed across the `2.67` chunks decay `bar_k_conf` mid-demo via $e^{-0.15 W_c^{\text{ok}}}$!
   - Consequently, ONE single corrupted demo accumulates $\Delta S \approx m \cdot \alpha \cdot \bar{\delta} \approx 9 \times 0.72 = \mathbf{+6.48 \gg h_{\text{cus}} = 2.20}$ in `BayesDelta-SR v2` (and just **2 adjacent differing pixels** add $2 \times 1.37 = \mathbf{+2.74 > h_{\text{flip}} = 2.60}$ in `DF-SDN v2+` and `SBRM-PEBF-CSTE`!).
   - **Verified on real official `1D-ARC` Exam 4 episodes (`T6`)**: Stage A1's un-capped CUSUM triggers catastrophic false global flushes on **`52.5%` (`BayesDelta-SR v2`)** and **`60.0%` (`DF-SDN v2+` / `SBRM-PEBF-CSTE`)** of single corrupted demos — wiping all 4 clean demos right before the query! (Note: Stage A2's existing [`sg_fast_slow`](../../src/ruleshift/phase8/track_a/stage2/models.py#L729-L748) uses `h_thr ≈ 1.95` with zero `d_dist`, suffering the exact same multi-token Exam 4 false-flush vulnerability!)
2. **Failure Mode 2B — Exam 1 Background-Pixel Negative-Drift Amnesia**:
   - Conversely, in `1D-ARC`, **`60%–80%` of pixels in `y_1..y_L` are background `0`s** that agree identically between Rule $A$ and Rule $B$ during a genuine same-tag silent shift (`Exam 1: A -> B`)!
   - After Demo #1 of Rule $B$ raises $S_t$ on `2–5` conflicting foreground pixels, the trailing matching background `0` pixels emit unbounded negative drift (`-0.56` each in `BayesDelta-SR v2`; `-1.60` each in `DF-SDN v2+`!), clamping $S_t \to 0.0$ **before Demo #2 even arrives**!
   - **Verified on real official `1D-ARC` Exam 1 episodes (`T6`)**: Un-capped token CUSUM misses 2-shot shift detection on **`46.7%`** of real silent shifts (`old_E1_2shot = 53.3%`)!
3. **Why Naive Fixes Fail Mathematically**:
   - *Raising fixed $h_{\text{cus}}$* (e.g., `2.2 → 15.0`): **Impossible** because $m \in [1, 78]$ overlaps completely between 1 long corrupted demo ($m=40$) and 2 short shifted demos ($m=3+3=6$).
   - *Naive chunk-size-$C$ capping ($\Delta S_c \le 1.0$ per `C=8` chunk)*: **Still fails** because `91.7%` of corrupted `1D-ARC` demos span $\ge 2$ chunks and `41.7%` span $\ge 3$ chunks (up to `12` chunks!), so $3 \times 1.0 = 3.0 > h_{\text{cus}}$ still false-flushes!
   - *Hardcoding `<END>` token ID `13`*: Violates zero-domain-hardcoding and cannot transfer to delimiter-free `130M FineWeb/RULER`.

---

## 7. Exact Scale-Invariant Fix: Asymmetric Refractory-Budget CUSUM (`RB-CUSUM`)

### 7.1 Locked Mathematical Specification (`+2` FP32 State Floats / Group or Regime, Zero Token IDs)

Replace raw unbounded token increments $\delta_t^{\text{raw}}$ inside `DF-SDN v2+`, `BayesDelta-SR v2`, and `SBRM-PEBF-CSTE` with a **decoupled telescoping refractory-budget filter** maintaining two bounded reservoirs $(b_t^+, b_t^-) \in [0, 1]^2$ per group/regime (initialized $b_0^+ = b_0^- = 1.0$):

1. **Domain-Agnostic Refill Rate Coupled to Existing Salience $\tilde{s}_t$ & $W_{\text{SWA}}$**:
   - In `DF-SDN v2+` and `SBRM-PEBF-CSTE`: reuse the Sticky HMM's existing Leaky-STE salience gate $\tilde{s}_t \in [0, 1]$ ([`dir2`](dir2_continual_memory.md) §1.1, which already fires $\tilde{s}_t \to 1$ on `ctx`/`<TAG>` boundaries and starts at $\tilde{s}_0 = 0.333$ at Step 0 for live gradients!).
   - In `BayesDelta-SR v2`: reuse the deadzoned context-trace input gate $\tilde{s}_t := [1 - \rho_t - \tau_s]_+ / (1 - \tau_s)$ (with $\tau_s = 0.25$ and Repair S3 `1e-2` train-only STE leak, `0` extra state floats!).
   - Define the per-token refill probability with slow passive fallback matched to the SWA horizon ($\tau_{\text{ref}} = 8 W_{\text{SWA}}$, active only on non-conflicting tokens $\delta_t^+ = 0$):
     $$r_t^{\text{ref}} := \operatorname{clip}_{[0,1]}\!\Big(\tilde{s}_t + (1 - \tilde{s}_t)\,\mathbb{I}(\delta_t^+ \le 10^{-8})\,\big(1 - e^{-1/(8 W_{\text{SWA}})}\big)\Big) \in [0, 1]$$
2. **Pre-Token Refill & Decoupled Telescoping Burst Capping**:
   Split $\delta_t^+ = [\delta_t^{\text{raw}}]_+$ and $\delta_t^- = [-\delta_t^{\text{raw}}]_+$. With canonical dimensionless constants **$\Delta_+ = 1.00,\; \tau_+ = 0.50,\; \Delta_- = 0.35,\; \tau_- = 0.50,\; \gamma_{\text{inh}} = 4.0,\; h_{\text{rb}} = 1.25$**:
   $$b_{t,\text{pre}}^+ = (1 - r_t^{\text{ref}}) b_{t-1}^+ + r_t^{\text{ref}}, \qquad b_{t,\text{pre}}^- = (1 - r_t^{\text{ref}}) b_{t-1}^- + r_t^{\text{ref}}$$
   $$\tilde{\delta}_t^+ = b_{t,\text{pre}}^+\,\Delta_+\!\big(1 - e^{-\delta_t^+ / \tau_+}\big), \qquad b_{t,\text{inh}}^- = b_{t,\text{pre}}^-\,e^{-\gamma_{\text{inh}} \delta_t^+}, \qquad \tilde{\delta}_t^- = b_{t,\text{inh}}^-\,\Delta_-\!\big(1 - e^{-\delta_t^- / \tau_-}\big)$$
   $$b_t^+ = b_{t,\text{pre}}^+\,e^{-\delta_t^+ / \tau_+}, \qquad b_t^- = b_{t,\text{inh}}^-\,e^{-\delta_t^- / \tau_-}, \qquad S_t = \operatorname{clip}_{[0, S_{\max}]}\!\big(S_{t-1} + \tilde{\delta}_t^+ - \tilde{\delta}_t^-\big)$$
3. **Exact $O(\log_2 C)$ Chunk-Parallel Computation (Zero Python Token Loops)**:
   Eliminating $b_{t,\text{pre}}$ yields two **exact 1D linear-affine recurrences** $b_t^+ = a_t^+ b_{t-1}^+ + c_t^+$ and $b_t^- = a_t^- b_{t-1}^- + c_t^-$ with:
   $$a_t^+ = (1 - r_t^{\text{ref}})e^{-\delta_t^+/\tau_+},\;\; c_t^+ = r_t^{\text{ref}} e^{-\delta_t^+/\tau_+}, \qquad a_t^- = (1 - r_t^{\text{ref}})e^{-\gamma_{\text{inh}}\delta_t^+ - \delta_t^-/\tau_-},\;\; c_t^- = r_t^{\text{ref}} e^{-\gamma_{\text{inh}}\delta_t^+ - \delta_t^-/\tau_-}$$
   Both compile directly to depth-$\lceil\log_2 C\rceil$ parallel associative scans, followed by the exact 3-tuple CUSUM monoid scan (or Lindley `.clamp(min=0.0)` scan for `DF-SDN v2+` / `SBRM-PEBF-CSTE`). Verified in `T6`: exact FP64 parallel-vs-sequential parity **`max_err = 2.7e-15`**!

### 7.2 Theorem 2 (Exact Demo-Length, Chunk-Size & Background-Fraction Invariance)

**Theorem 2.** *Consider any burst (demo) spanning an arbitrary number of tokens $L_{\text{demo}} \in [1, W_{\text{SWA}}]$ and an arbitrary number of chunks $K = \lceil L_{\text{demo}}/C\rceil \ge 1$ with $\tilde{s}_t = 0$ on interior tokens, containing $m_+ \ge 1$ conflicting tokens ($\sum \delta_t^+ = D_+$) and $m_- \ge 0$ matching background tokens:*
1. *(Exact Telescoping Upper Bound — Zero Exam 4 False Flushes)*: With $\tilde{s}_t = 0$ inside the output span (passive refill at most $m_- / (8 W_{\text{SWA}}) \le 1/8$), the total positive CUSUM mass added by ONE corrupted demo obeys:
   $$\sum_{t \in \text{demo}} \tilde{\delta}_t^+ \;\le\; \Delta_+\!\Big(1 - e^{-D_+ / \tau_+}\Big) + \Delta_+\,\frac{m_-}{8 W_{\text{SWA}}} \;\le\; 1.00 + \frac{1}{8} \;=\; \mathbf{1.125 \;<\; h_{\text{rb}} = 1.25}$$
   **identically for ALL $m_+ \in [1, \infty)$ and ALL chunk sizes $C \ge 1$** (verified on 40 real `1D-ARC` Exam 4 episodes in `T6`: **`0.0%` false flush, `maxS = 1.04 < 1.25`**, and on a 100-token delimiter-free `130M` burst: **`maxS = 1.00 <= 1.00`**!).
2. *(Guaranteed 2-Shot Shift Detection Despite 80% Leading Background `0`s)*: On 2 consecutive shifted demos separated by a salience boundary ($\tilde{s}_t = 1$), each having $D_+ \ge 1.44$ ($\ge 2$ conflicting pixels, $1 - e^{-1.44/0.50} = 0.944$), even if 100% of Demo #2's matching background `0`s arrive *before* Demo #2's foreground (draining the full cap $-\Delta_- = -0.35$):
   $$S_{\text{after 2 demos}} \;\ge\; 0.944 - 0.350 + 0.944 \;=\; \mathbf{1.538 \;>\; h_{\text{rb}} = 1.25}$$
   while conflict-inhibition $e^{-\gamma_{\text{inh}} \delta_t^+}$ kills trailing background drainage immediately (`T6`: **`100.0%` Exam 1 2-shot detection** vs `53.3%` old!).
3. *(Clean Recovery & Stage A1 Backwards Compatibility)*: A single glitch on Stage A1 ($D_+ = 0.90$) raises $S$ to $0.835 < 1.25$, drains back to $0.13$ within 3 clean tuples (`3 × 0.35 = 1.05`), and fires immediately on Shot 2 of a silent flip ($1.67 > 1.25$, `T6`). $\square$

---

## 8. Complete Dimensional Scaling Audit (`d=64 → d=128 1D-ARC → 130M FineWeb/RULER`)

### 8.1 Exact Multi-Scale Accounting Table Across All 3 Repo Regimes

Comparing exact per-memory-layer live streaming state floats against **`gdn_exact`** ($H d_h^2 + 9 D$ with `k_conv = 4`) across the three canonical repository configurations ([`run_a1_probe.py`](../../scripts/phase8/track_a/run_a1_probe.py), [`stage2/models.py`](../../src/ruleshift/phase8/track_a/stage2/models.py), [`run_125m_fineweb.py`](../../scripts/run_125m_fineweb.py)):

| Scale & Config | `gdn_exact` State/L | **`DF-SDN v2+` (`+RB-CUSUM`)** | **`BayesDelta-SR v2` (`+RB-CUSUM`)** | **`SBRM-PEBF-CSTE` (`+RB-CUSUM`)** |
|---|---:|---|---|---|
| **Stage A1 (Synthetic)** `D=64, L=4, H=4, d_h=16, W=12, C=8` | `1,600` | `G=1, R=4, d_p=4, d_ctx=16`: **`1,384` (`0.865×`)** | `G=2`: `1,638` (`1.024×`) / **`G=1`: `1,363` (`0.852×`)** | `M=28` (`4,360` parity) / `M=32`: **`4,968`** (`3.11×` GDN) |
| **Stage A2 (`1D-ARC`)** `D=128, L=4, H=4, d_h=32, W=72, C=8` | `5,248` | `G=1, R=4, d_p=6, d_ctx=24`: **`5,016` (`0.956×`)** | `G=2`: `6,342` (`1.208×` ❌) / **`G=1`: `5,283` (`1.007×` ✓)** | `M=64, R=4`: **`18,056`** (`1.08×` `epi(64)`, `3.44×` GDN) |
| **`130M` (`FineWeb/RULER`)** `D=768, L=12, H=12, d_h=64, W=128, C=32` | `56,064` | `G=3, R=4, d_p=8, d_ctx=32`: **`55,640` (`0.992×`)** | `G=6`: `74,898` (`1.336×` ❌) / **`G=1`: `54,083` (`0.965×` ✓)** | `M=512, R=4`: **`823,496`** (`1.04×` `epi(512)`, **`30.6×` `< 16K KV`**) |

### 8.2 Four Dimensional Scaling Traps Caught & Exact Scale-Invariant Fixes

1. **Trap #1 — `SBRM-PEBF-CSTE` Step-0 RBF Background Dilution at `130M` (`M = 512`)**:
   - At fixed Stage A1 init $\beta_0 = 3.13$, the non-matching background mass from $M - 1$ orthogonal slots scales linearly with $M$: $W_{\text{bg}} = (M - 1) e^{-\beta_0} = \mathbf{1.35}$ (`M=32`) $\to$ `2.75` (`M=64`) $\to$ **`22.34` (`M=512`, diluting 95.7% of Step-0 readout!)** (`T7`).
   - **Locked Scale-Invariant Init**: Set **$\beta_0(M) = \log M$** (`3.47` at `M=32`, `4.16` at `M=64`, **`6.24` at `M=512`**). At `M=512`, $e^{-6.24} = 1.95 \times 10^{-3} \gg 6\times 10^{-6}$ (zero kernel starvation!) AND $W_{\text{bg}} = 511 / 512 = \mathbf{1.00}$ (exact 50/50 Step-0 signal-to-background invariance across ALL $M \in [8, 4096]$, verified `T7`!).
   - *Bonus `1D-ARC` Advantage*: With $M = 64, R = 4$ ($M/R = 16$ slots/regime), a 55-token demo overflows $16$ slots if raw pixels are written. `AP-CSTE v2`'s zero-aux-loss counterfactual eviction gradient directly teaches `write_proj` to reserve the $16$ slots/regime for `<END>` operator summaries and attribute descriptors — fixing BOTH `sg_fast_slow`'s `epi_write_thresh = 0.05` saddle and its `e_loc` random-pixel fire-rate mismatch ([`docs/26`](../26_track_a_stage2_1d_arc_blackboard.md) §1.2).
2. **Trap #2 — `BayesDelta-SR v2` Group-Count Iso-State Overflow & `C = 32` Triangular-Solve Conditioning**:
   - Keeping Stage A1's `G = H/2` violates Iso-State at `d_h = 32` (`1.21×`) and `130M` (`G=6 → 1.34×`). **Lock `G = 1` for $d_h \ge 32$** (`1.007×` at `d_h=32`, `0.965×` at `130M`, `T7`).
   - By [`dir1`](dir1_surprise_revision.md) Theorem 1.1(b'), $\|(I + \tilde{A}_c)^{-1}\|_\infty \le 1 + (C - 1)\beta_{\max}$ jumps from `7.86` at $C=8$ to **`31.38`** at `130M` $C=32$ (while $O(T G C^2)$ solve cost jumps $4\times$/token). **Lock Pass-1 / $\Sigma_t$ sub-chunk size at `C_sub = 8`** inside `C = 32` macro-chunks (keeping condition bound $\le 7.86$ and exact intra-chunk causality while preserving `C = 32` Tensor-Core Pass-2 WY GEMMs!).
   - *Cosine Concentration Bonus*: Random unit-key cosine std $1/\sqrt{d_h}$ shrinks `0.250 → 0.177 → 0.125`, making `d_dist`'s `0.25` deadzone strictly cleaner (`+1.0σ → +1.41σ → +2.00σ`); locking $\tau_{\text{conf}}(d_h) = \max(0.20, 1.5/\sqrt{d_h})$ keeps false-collision rate uniformly $\le 6.7\%$ at all $d_h$.
3. **Trap #3 — `DF-SDN v2+` Probe Scaling, `C = 32` Intra-Chunk Blindness, `OAB` Scope & Open-Domain `130M` Guard**:
   - Scaling Even-Parity probe rank $d_p = 4 \to 6 \to 8$ across $d_h = 16 \to 32 \to 64$ keeps `DF-SDN v2+` strictly **below `1.00×` Iso-State** (`0.865× → 0.956× → 0.992×`, `T7`), **improves** Even-Parity `cos` familiarity separation (**`+2.77σ → +3.70σ → +4.18σ`** at $N_m = d_h/2$, `T7`), and **cuts** probe WY FLOP overhead in half (`25.0% → 18.8% → 12.5%`).
   - At `130M` (`C = 32`), chunk-start-only innovation evaluation misses intra-chunk write-then-overwrite (`CE-1c`); **lock `0`-state `torch.no_grad()` Pass-1 WY (at `C_sub = 8`)** before Pass-2.
   - **`OAB-MetaMem v2` Toggle MUST Stay OFF on `1D-ARC` & `130M`**: Its canonical 1-lag endomorphism ($q_t = v_t = z_t, k_t = z_{t-1}$) targets 1-token Markov worlds (`ContinualRuleShift`), not 25-token `<IN> → <OUT>` grids or natural language.
   - **`130M` Open-Domain Regime Guard**: On tag-free `FineWeb` documents, mount `DF-SDN v2+` on alternating memory layers (3 of 6 memory layers, pairing with `SBRM-PEBF-CSTE` or `130M`-scale `SCRM` on the remaining 3 layers) so single-topic passages never suffer a $1/R$ head-utilization penalty while `RULER` `16K` haystacks still inherit exact $M_t = I_4$ distractor preservation.
4. **Trap #4 — `SBRM-PEBF-CSTE` `130M` Activation VRAM (`T = 2048, M = 512, C = 32`)**:
   - A single `[B=16, H=12, T=2048, M+C=544]` FP32 tensor occupies `855 MB`/layer (`> 50 GB` OOM across 6 layers without checkpointing). Mandatory lock for `130M`: $\lceil\sqrt{N_c}\rceil = 8$ chunk-group checkpointing (`use_reentrant=False`, drawing Priority-Sampling `U_t` strictly outside `checkpoint` per Lock L1) + fused Triton Kernel 4b (`M_q = 64`), holding peak activation VRAM to `~1.1 GB`/layer on `1× A100`.

---

## 9. CPU Verification Ledger ([`verify_dir3_identifiability.py`](../../scripts/phase8/math_verify/verify_dir3_identifiability.py): `7/7 PASS`, `1.919s`)

| # | Test Name (`verify_dir3_identifiability.py`) | Verdict | Exact Verified Measurements |
|---:|---|---|---|
| **T1** | `DepthStratifiedMaze 9x9 shortcut gap` | **PASS** | `train_exc=1.09` (`zero_exc=64.7%`, `greedy_acc=71.3%`) vs `ood_deep_exc=10.81` (**`9.9×` shift**, `greedy_acc=21.3%`) |
| **T2** | `TwinGateDetourMaze 5-split audit & zero leakage` | **PASS** | `220` twin pairs (`440` mazes), `x_skel=0`, `x_wall=0`, `wall_par=True`, `L: 20.5 → 48.6 (2.37×)`, `rho: 2.86 → 3.41 (1.19×)` |
| **T3** | `Theorem 1 >=50% TRAIN error lower bound (5 solvers)` | **PASS** | `oracle_r8_err=50.0%` (exact!), `greedy_err=88.3%`, `bidir_bfs6_err=100.0%`, `inf_peel_err=50.0%` (`type2=100.0%`), `exact_bfs_err=0.0%` |
| **T4** | `MS-PDHG v2 Type-II LP witness (L=18..56, B=64)` | **PASS** | `18v20: 96.0% (s'=0.47)`, `28v30: 94.1%`, `38v40: 92.7%`, `48v50: 91.5%`, `52v56: 94.5% (s'=0.59, |u|=28<32)` |
| **T5** | `PD-ALCE v2 vs LocalRelE length blowup & stub inversion` | **PASS** | Old: `L7=1.14<1.59`, `L13=1.52~1.59`, `L19=1.89>1.59 [INVERT!]`; `PD-ALCE v2`: `L19(same_eps)=0.312<<1.094 (3.5×)`, `L60(eps=0.01)=0.202<<1.074 (5.3×)`, **`anchor_grad=606×`** |
| **T6** | `1D-ARC CUSUM multi-chunk bug & RB-CUSUM fix` | **PASS** | Real `1D-ARC`: `mean_diff=8.85px / 2.58 chunks`; old E4 false-flush: **`BD=52.5%, DF/SBRM=60.0%`** vs **`RB=0.0% (maxS=1.04<1.25)`**; old E1 2-shot: **`53.3%`** vs **`RB=100.0%`**; `par_err=2.7e-15`; `A1: 1g=0.83→0.13 / 2f=1.67`; `130M 100-tok burst=1.00<=1.00` |
| **T7** | `Track A scaling invariants (d=16->32->64)` | **PASS** | Iso-State: `DF=0.865× / 0.956× / 0.992×`, `BD(G1)=0.852× / 1.007× / 0.965×`; `RBF_bg@M512: fixed=22.3 vs log(M)=1.00`; Even-Parity `cos` probe: **`+2.77σ / +3.70σ / +4.18σ`** |
