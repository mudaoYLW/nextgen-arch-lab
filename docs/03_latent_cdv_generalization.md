# Experimental Report 03: `Latent-CDV (A3)` — Removing All Domain Crutches

**Date**: 2026-12-23  
**Milestone**: Proving that **Causal Fast-Weight Dynamics × Slow Invariant Value** works in a **100% domain-agnostic learned latent space**, with ZERO hand-mapped state deltas, ZERO manual confounder slicing, and ZERO search tree.

---

## 1. What We Deleted from `A2` → `A3`

| Crutch in `A2` | Status in `A3 (Latent-CDV)` | General Replacement |
|---|---|---|
| Environment `res.deltas` + `apply_predicted_delta` index map | **DELETED** | Opaque `obs -> next_obs` encoded into flat Euclidean `z = E_slow(x) ∈ R^24` |
| Manual `extract_canon_value_state` (dropping `intent_dmg`) | **DELETED** | JEPA predictability alignment + VICReg whitening + 2-step post-consequence valuation |
| Explicit `d=2` turn-rollout search loop (`65.8 ms/step`) | **DELETED** | Two batched passes through the SAME latent operator (`z -> z1 -> z2`, **`12.6 ms/step`**) |
| Hand-coded terminal HP boundary override | **DELETED** | 100% pure learned `V_slow(z)` with Polyak EMA targets |

---

## 2. The Unified `Latent-CDV` Equation

For ANY opaque observation $x_t$ and legal option embedding $e_a$:
1. **Encode into flat Euclidean latent space**: $z_t = E_{\text{slow}}(x_t) \in \mathbb{R}^{D_z}$
2. **Multiplicative state × action shift basis**:
   $$\psi(z_t, e_a) = \big[\, e_a,\;\; \tfrac{1}{2}\tanh(W_z z_t) \odot \tanh(W_e e_a) \,\big] \in \mathbb{R}^{K}$$
3. **Latent Fast-Weight Transition Operator** (zero-init $S_t \in \mathbb{R}^{K \times D_z}$, `840` fast floats):
   $$\hat{z}_{t+1}(a) = z_t + f_{\text{slow}}(z_t, e_a) + \psi(z_t, e_a)^\top S_t$$
4. **Online Test-Time Adaptation (Zero Backprop, Zero Slow-Weight Drift)**:
   Observe real $x_{t+1}$, encode $z_{t+1} = E_{\text{slow}}(x_{t+1})$, form Huber-clipped latent surprise residual $r_t = \text{clip}((z_{t+1} - z_t) - \widehat{\Delta z}_t, -1.5, 1.5)$, and update $(S_t, P_t)$ via **Anisotropic Joseph-Form SPD-RLS** (fast prior $\lambda_a = 0.75$ on direct option tokens, conservative prior $\lambda_{\text{nl}} = 3.375$ on higher-order interaction basis).
5. **Batched 2-Step Latent Imagination**:
   $\hat{z}^{(1)}_a = \text{step}(z_t, e_a)$, $\hat{z}^{(2)}_a = \text{step}(\hat{z}^{(1)}_a, e_{\text{pass}})$, scored by frozen $V_{\text{slow}}$.

---

## 3. 3-Seed Verification (`A3` vs `A2` vs All 5 Frontier Baselines)

All models trained on identical 1,000-episode budget on disjoint training worlds (`~18.5K–24.6K` params).

| Architecture | Domain Priors? | Params | Speed | **E1@1** | **E1@5** | **E1@10** | **E1@25** | `W0` Return | **E4 (50% Noise)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0 PurePPO` | Raw obs | 19,942 | 8.4 ms | 34.0% | 34.0% | 33.5% | 33.5% | 90% | 32.0% |
| `B1 Fast-LoRA (FST)` | Raw obs | 21,595 | 10.2 ms | 31.5% | 28.0% | 27.0% | 26.0% | 78% | 35.3% |
| `B2 Gated DeltaNet` | Raw obs + `deltas` | 24,606 | 10.3 ms | 31.0% | 31.0% | 31.0% | 31.0% | 84% | 30.0% |
| `B3 Titans Memory` | Raw obs + `deltas` | 21,409 | 11.9 ms | 26.0% | 26.0% | 26.0% | 26.0% | 86% | 34.0% |
| `B4 TTT WorldModel` | Raw obs + `deltas` | 19,491 | 11.9 ms | 28.5% | 32.0% | 33.0% | 36.5% | 84% | 37.3% |
| `A2 (d=0)` *(3-seed mean)* | `deltas` + manual map | 18,297 | 20.4 ms | 48.5% | 60.5% | 58.2% | 54.8% | 76.0% | 66.0% |
| **`A3.2 Latent-CDV` *(3-seed mean)*** | **ZERO (100% latent)** | **18,505** | **12.6 ms** | **55.7%** | **67.2%** | **65.7%** | **67.7%** | **74.0% (80.7% warmed)** | **65.6%** |

### Per-Seed Breakdown of `A3.2 (Latent-CDV)`
- **`seed=42`**: `ep1=55.5% → ep5=66.0% → ep10=72.5% → ep25=67.5%` | `thor=70% iron=92% shie=46% mirr=82%` | `W0=96→70%` | **`E4=80.7%`**
- **`seed=123`**: `ep1=50.5% → ep5=61.5% → ep10=49.0% → ep25=59.0%` | `thor=52% iron=58% shie=36% mirr=50%` | `W0=54→66%` | `E4=47.3%`
- **`seed=777`**: `ep1=61.0% → ep5=74.0% → ep10=75.5% → ep25=76.5%` | `thor=78% iron=82% shie=66% mirr=76%` | `W0=92→86%` | `E4=68.7%`

---

## 4. Key Ablation Lessons Inside `A3`

1. **Euclidean Manifold Consistency (`A3.0 → A3.1`, `+4pp` to `+12pp`)**:
   Output `LayerNorm` on `E_slow(x)` trapped real embeddings on a sphere while additive `z + dz` stepped off the sphere. Removing output `LayerNorm` (and anchoring Euclidean scale via VICReg band) jumped `seed=42` `ep10` from `62.5% → 74.5%` and `seed=777` from `51.0% → 63.5%` (`ep25: 47.0% → 71.5%`).
2. **Anisotropic Prior Precision (`A3.1 → A3.2`, `+5pp` 3-seed mean)**:
   Splitting prior shrinkage between direct action tokens ($\lambda_a = 0.75$) and higher-order bilinear interaction features ($\lambda_{\text{nl}} = 3.375$) prevented 5-episode overfitting of stochastic draw noise and lifted 3-seed `E1@5` from `61.2% → 67.2%` and `E1@10` from `60.7% → 65.7%` (with `seed=777` peaking at `76.5%`!).
3. **Why `A3.2` Beat Hand-Mapped `A2 (d=0)` on 3-Seed Mean**:
   A learned 24-dim JEPA latent space adapts its coordinate axes to be simultaneously linear-RLS-predictable AND value-aligned, while warm-start exploration eliminated `A2`'s `seed=777` collapse.

---

## 5. Next Scientific Stress Test (Proving Cross-Domain Generality)

`Latent-CDV (A3.2)` no longer assumes *anything* about cards or physical state indices. The next two decisive tests to prove whether this is a genuinely universal architectural primitive:
1. **Non-Card Domain Blind Test**: Drop the exact same `LatentCDVNetwork` + Anisotropic SPD-RLS layer into a completely unrelated non-card benchmark (e.g., **Hidden-Rule Grid Navigation / Contextual Bandit-MDP / Algorithmic Sequence Shift**) and test if it beats PPO / DeltaNet / Titans there too!
2. **Scaling Up to `Slay the Spire 2` (A0 + 1M Mini-Model)**: Attach `Latent-CDV` directly on top of an Entity-Transformer's pooled latent state `h_state` (`spire-rl-lab` Lv.7) where `S_t` learns run-specific card/relic/boss physics across floors!
