# Experimental Report 08: `A7 (EquivariantEntityCDV)` — Cracking Nonlinear Galois-Field $\mathbb{F}_5$ Rule Induction via Equivariant Per-Entity Fast-Weight World Models

**Date**: 2026-12-23  
**Milestone**: Following a controlled X-ray that **falsified our own Report 07 hypothesis**, we designed **`A7` ([`EquivariantEntityCDVAgent`](../src/ruleshift/models/equivariant_entity_cdv.py))** — an **18,346-parameter** equivariant per-entity fast-weight world model (fewer slow parameters than `B0 PurePPO`'s `19,942`, `B4 TTT`'s `19,491`, and `A6.1`'s `23,819`!) with **ZERO `WorldLaw` leakage**, **ZERO `deltas`**, **ZERO test-time backprop**, and **ZERO precomputed match/distance shortcuts (`obs[4..9]` completely omitted!)**. Across **3 independent seeds (`42 / 123 / 777`)** on Domain 3 (`RuleShift-Seq`), **`A7.1`** **doubled** `A6.1`'s held-out win rate from **`43.3% → 86.7% ± 2.4%` (`E1@10`)** and **`46.0% → 89.8% ± 3.1%` (`E1@25`)**, shattering `mod_multiply` (**`14.0% → 73.3% ± 5.2% @25`**, peak **`78%`**) while achieving **`98.7% → 98.0%`** `W0` retention (`0.0` slow-weight drift) and **`80.7%–88.7%`** under 50% opcode jitter!

---

## 1. The Controlled X-Ray That Falsified Our Report 07 Hypothesis

In [Report 07](07_domain3_symbolic_seq.md), `A6.1` crushed all 7 flat-MLP baselines (`W0 = 85.3%`, `op_permute = 68.0%`, `cursed_symbol = 50.0%`), but stalled at **`14.0%`** on `mod_multiply` (`OP0: (2s+3)%5 + coupled ripple`, `OP1: (3s+1)%5 - coupled ripple`, `OP4: rotate_left`). Our initial guess in Report 07 was that *frozen `V_slow` was topologically invalidated by multiplying by `2 mod 5`*.

Before designing `A7`, we ran a **two-part controlled X-ray** on `A6.1` (`seed=42`):
1. **Part 1 — Plug TRUE world dynamics into `A6.1`'s FROZEN `V_slow`** (testing pure planning with zero `V_slow` retraining):
   - `standard`: `H=1: 95.0% | H=2: 100.0% | H=3: 100.0%`
   - `cipher_invert`: `H=1: 87.5% | H=2: 100.0% | H=3: 100.0%`
   - **`mod_multiply`**: **`H=1: 65.0% | H=2: 80.0% | H=3: 95.0%`**!!
   - `op_permute`: `H=1: 95.0% | H=2: 100.0% | H=3: 100.0%`
   - `cursed_symbol`: `H=1: 92.5% | H=2: 100.0% | H=3: 100.0%`
2. **Part 2 — Measure `A6.1`'s actual fast-weight dynamics prediction MSE on `mod_multiply`**:
   - Latent transition MSE: `prior_dz_MSE = 0.056 → adapted_dz_MSE = 0.059` (**WORSE than the unadapted prior!**)
   - Reward MSE: `prior_r_MSE = 0.013 → adapted_r_MSE = 0.019` (**WORSE than the unadapted prior!**)

**True Root Cause Exposed**: Frozen `V_slow` was **NOT** the bottleneck (`H=2..3` already reached `80%–95%`!). The real failure was **Representation Entanglement in the Fast Dynamics Target**: `A6` factorized its *input* via entity cross-attention (`c_a`), but still predicted a **monolithic global pooled `Δz`**! Because global `Δz` tangles `(slot_index, current_symbol, target_goal)`, fast-weight updates collected across different cursor positions and goals cancelled into noise!

---

## 2. Architectural Cure: `A7 (EquivariantEntityCDVAgent)` — `18,346` Slow Params

Implemented in [`src/ruleshift/models/equivariant_entity_cdv.py`](../src/ruleshift/models/equivariant_entity_cdv.py), `A7` replaces monolithic global-latent `Δz` prediction with **four domain-general, zero-hardcoding equivariant principles**:

1. **Mixture-of-Relations Slow Dynamics + Translation-Equivariant Relative-Edge Peer Attention**:
   - A lightweight relation gate `rel_i = Softmax(rel_net(p_i))` (`R = 3`) gates `R` slow dynamics experts with **NO raw `p_i` bypass** into `tok_stem`. Slow dynamics backprop *automatically* discovers exact 1-hot relation prototypes (`{cursor}`, `{right_neighbor}`, `{other}`) without supervision.
   - Peer attention `peer_edge_net(edge_ij)` operates purely on pairwise relative offsets `edge_ij` (T5/RoPE-style translation equivariance, only `4 × 2 = 8` parameters!) plus a mild entropy/head-diversity regularizer (`loss_beta`). Learning local `swap` (`0↔1`) during pretraining therefore transfers **100% zero-shot** to global cyclic `rotate_left` across all 4 registers (`0→1→2→3→0`).

2. **Symmetric Equivariant Per-Entity Fast-Weight World Model (`S_tok` + `S_copy` + `S_glob`)**:
   - Every entity token's next mutable state $u'_i$ is predicted by **ONE shared equivariant fast operator** across all $N$ entities:
     $$u'_i = u_i + f_{\text{slow}}(u_i, m_i, r_i, \tilde{e}_a) + x_{\text{copy}}(r_i, \tilde{e}_a, m_i - u_i)^\top S_{\text{copy}} + \psi_{\text{local}}(r_i, \tilde{e}_a, u_i)^\top S_{\text{tok}}$$
   - **Symmetric `R = 3` Kronecker Basis (`S_tok`)**: ALL `R = 3` relation gates carry the full Kronecker block $r_{i,k} (\tilde{e}_a \otimes u_i)$ (`75` dims) — zero gate-permutation asymmetry — giving exact closed-form linear expressivity for ANY nonlinear finite-field transition $f(s, a)$ on cursor AND coupled neighbor simultaneously. Every real transition generates $N = 4$ equivariant entity samples (`4×` sample multiplication) that transfer 100% zero-shot across all slots and all target goals!
   - **Equivariant Peer-Copy Fast Weights (`S_copy`)**: Scalar weights per `(action, peer_head)` + `(rel, action, peer_head)` applied to `(m_i - u_i)` (`40` dims) solve cyclic `rotate_left` in **1 single transition**.
   - **Global Mutable Pointer Fast Weights (`S_glob`)** + **Prequential BMA Action Rebinding (`H_id` vs `H_rebind`)**: Retains instant closed-form opcode permutation recovery (`op_permute`, `cipher_invert`).

3. **Invariant Next-State Outcome Prior `(z_cur, z_next)` + Written-Entity Fast Hazard Residual**:
   - Crucially, `A7` **completely drops** `obs[4..9]` (`match_frac`, circular distances) and `obs[12..15]` (verified by unit test!). A 2-layer `ent_in_proj` + `GatedEntityBlock` learns exact goal comparison internally.
   - Imagined `(g'_mut, u'_{1..N}, c_static, p')` is re-encoded into `z_next`, feeding BOTH frozen `V_slow(z_next)` AND an **invariant state-transition outcome head** `trans_rew_head(z_cur, z_next)` + `trans_done_head(z_next)`. Thus, hitting the goal under an unseen Galois law immediately triggers the exact `+1.0..+1.25` win reward & termination zero-shot!
   - Novel world-specific faults (`cursed_symbol`) are isolated in 1 shot by `out_rls + Surprise KV` keyed on **modified entity states** `written_u_rel = rel ⊙ change_mask ⊙ u_next` (which is identically `0` on pure cursor moves!).

4. **Self-Contained Recursive `H = 3` Batched Beam Imagination**:
   - Because `A7` predicts valid entity states on the simplex, it recursively rolls forward `H = 3` steps in 3 batched passes (`5 → 25 → 50` states, **`12.3 ms/step`** on 1 CPU core, **0** test-time autograd).

---

## 3. Domain 3 (`RuleShift-Seq`) 3-Seed Results (`42 / 123 / 777`)

Identical `1,800`-episode pretraining (`eval_eps = 50`), strict `< 24,606` parameter parity, zero `deltas` for `A4..A7`:

| Architecture | Params | PreWR | E1@1 | E1@5 | **E1@10** | **E1@25** | `ciph@10` | **`mod@10` / `@25`** | `perm@10` | `curs@10` | **`W0` Return** | **E4 (50% Jitter)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0..B4` (Best Baseline `B4 TTT`) | 19,491 | 10.0% | 13.0% | 13.0% | 13.0% | 13.0% | 36.0% | 16.0% / — | 0.0% | 0.0% | 6→6% | 10.7% |
| `A5.1 Triple-Fast` (MLP) | 23,433 | 16.0% | 16.0% | 19.0% | 14.5% | 7.0% | 36.0% | 16.0% / — | 4.0% | 2.0% | 10→10% | 14.7% |
| `A6.1 Entity-CDV + Conj` *(3-seed)* | 23,819 | 58.0% | 22.7% | 44.3% | 43.3% ± 0.6% | 46.0% ± 0.8% | 41.3% | 14.0% / — | 68.0% | 50.0% | 77→85% | 39.8% |
| **`A7.0` (`tok_lam=0.25`, no `loss_beta`) *(3-seed)*** | **18,346** | **70.0%** | **🔥 57.5% ± 6.3%** | **77.7% ± 3.3%** | **84.0% ± 2.9%** | **🔥 90.7% ± 0.8%** | **93.3%** | **🔥 62.7%** / — | **94.7%** | 85.3% | **🔥 99→99%** | **🔥 88.7%** |
| **`A7.1` (`tok_lam=0.16`, `+ loss_beta`) *(3-seed)*** | **18,346** | **68.7%** | **52.3% ± 2.9%** | **🔥 79.5% ± 2.9%** | **🔥 86.7% ± 2.4%** | **🔥 89.8% ± 3.1%** | **🔥 94.0%** | **59.3% / 🔥 73.3%** | **🔥 98.0%** | **🔥 95.3%** | **🔥 99→98%** | **80.7%** |

### Per-Seed Breakdown of `A7.1` (`18,346` slow params, exact `0.0` slow-weight drift)
- **`seed=42`**:  `PreWR=77.0% | E1: 56.0 → 82.5 → 90.0 → 92.5%` | `@10 [ciph=94 / mod=70 / perm=100 / curs=96%]` | **`@25 [98 / 78 / 100 / 94%]`** | `W0=98→98%` | `E4=75.3%`
- **`seed=123`**: `PreWR=65.0% | E1: 49.0 → 80.5 → 85.5 → 91.5%` | `@10 [ciph=92 / mod=54 / perm=98  / curs=98%]` | **`@25 [100 / 66 / 100 / 100%]`** | `W0=98→96%` | `E4=82.7%`
- **`seed=777`**: `PreWR=64.0% | E1: 52.0 → 75.5 → 84.5 → 85.5%` | `@10 [ciph=96 / mod=54 / perm=96  / curs=92%]` | **`@25 [94 / 76 / 98 / 74%]`** | `W0=100→100%` | `E4=84.0%`

*(Honest Ridge Trade-off between `A7.0` vs `A7.1`)*: Lowering `tok_rls` ridge from `0.25 → 0.16` and adding `loss_beta` raised `E1@10` (`84.0% → 86.7%`), `op_permute@10` (`94.7% → 98.0%`), and stabilized `cursed_symbol@10` (`85.3% ± 14.3% → 95.3% ± 2.5%`, eliminating `seed=123`'s dip!), while trading `-8.0pp` on 50% opcode-jitter noise (`E4: 88.7% → 80.7%`) because lower ridge reacts slightly faster to stochastic slips. On `W0` retention (`98.7% → 98.0%`), slow weights experience literally `0.0` parameter drift (verified by `torch.equal` in `tests/test_seq_domain.py`); the `0.7pp` gap is simply 5-ep adapted fast weights on `W0` vs 0-ep pure slow prior after `reset_fast_state()`.

---

## 4. Controlled 4-Way Mechanistic Ablation (`seed=42`, Exact Same Frozen Slow Weights)

To prove every component of `A7.1` pulls its own causal weight — and that the breakthrough is **NOT** merely deeper tree search — we ablated each pillar on the exact same frozen `seed=42` slow network:

| Ablation Variant (`seed=42`, identical `18,346` slow params) | **E1@10** | `ciph / mod / perm / curs @10` | **E1@25** | `ciph / mod / perm / curs @25` | Causal Finding |
|---|---:|---|---:|---|---|
| **Full `A7.1` (`H=3`, `S_tok + S_copy`)** | **90.0%** | **94 / 70 / 100 / 96%** | **92.5%** | **98 / 78 / 100 / 94%** | All four pillars working synergistically |
| `A7_H2_only` (`rollout_depth = 2`) | 83.0% (`-7.0pp`) | 84 / 64 / 96 / 88% | 86.0% (`-6.5pp`) | 88 / 72 / 98 / 86% | `H=3` beam adds `+6.5~7.0pp` cleanly across all 4 worlds |
| **`A7_H1_only` (`rollout_depth = 1`, zero tree search!)** | **69.0%** (`-21.0pp`) | 68 / **54** / 88 / 66% | **72.5%** (`-20.0pp`) | 74 / **52** / 96 / 68% | **Even pure 1-step `A7` crushes `A6.1 (H=2)` by `+25.7pp` (`69.0%` vs `43.3%`)** and jumps `mod_multiply` from `14% → 54%`! |
| `A7_no_S_copy` (disable equivariant peer-copy `S_copy`) | 77.5% (`-12.5pp`) | 82 / **54** / 100 / 74% | 74.0% (`-18.5pp`) | 86 / **54** / 100 / 56% | Without `S_copy`, `mod_multiply@25` drops **`-24pp`** (`78→54%`) and `ciph@10` drops **`-12pp`** (`rotate_left` loses 1-shot peer copy!) |
| `A7_no_S_tok` (disable equivariant Kronecker `S_tok`) | 76.0% (`-14.0pp`) | 94 / **34** / 96 / 80% | 78.0% (`-14.5pp`) | 92 / **36** / 98 / 86% | Without `S_tok`, **`mod_multiply@25` crashes `-42pp` (`78→36%`)**, while `ciph/perm` remain `92–98%` via BMA Rebinding + `S_copy`! |

---

## 5. Mechanistic X-Ray Proofs (`seed=42`)

1. **Unsupervised Relation-Prototype Emergence (`rel_net(p)`)**:
   - Without any slot labels, Mixture-of-Relations backprop automatically converged to **exact 1-hot relation gates**:
     - `d=0 (cursor)`: `[0.000, 1.000, 0.000]`
     - `d=1 (right neighbor)`: `[0.000, 0.000, 1.000]`
     - `d=2 (opposite)` & `d=3 (left neighbor)`: `[1.000, 0.000, 0.000]`
2. **Relative-Edge Peer Disentanglement (`peer_edge_net` + `loss_beta`)**:
   - In `A7.0` (no `loss_beta`), both peer heads softly mixed `+1/-1` (`0.67/0.30` and `0.43/0.54`). Adding the 3-line `loss_beta` diversity loss snapped `Head 0` to **`0.998`** on `-1 (left neighbor)` and `Head 1` to **`0.715`** on `+1 (right neighbor)` with **`0.001`** leak to `-1` — transferring local `swap` directly to global cyclic `rotate_left`!
3. **`mod_multiply` Fast Dynamics & Reward MSE Collapse (Zero Backprop!)**:
   - Per-entity next-symbol MSE (`A7.0` ep1→ep10): `prior = 0.1972 → adapted = 0.0018` (**110× reduction**, vs `A6.1`'s `0.056 → 0.059` failure!).
   - Invariant `z_next` reward MSE (`A7.1` ep1→ep10): `prior = 1.2920 → adapted = 0.0003` (**4,300× reduction**!).
   - BMA gate cleanly stayed on `H_id` (`rebind_weight = 0.088` on `mod_multiply`) while flipping cleanly to `H_rebind` on `op_permute` (`98.0% @10`, `99.3% @25`!).

---

## 6. Honest Architectural Scope & Next Frontier

- **Where `A7` Excels**: Any **entity-factored, observable-state domain** where actions transform individual entities and their pairwise relationships — including symbolic/algorithmic machines (`RuleShift-Seq`), card-combat games (`RuleShift-Card`, **`Slay the Spire 2`**, where cards, relics, buffs, and enemies are directly observable entity tokens!), and structured planning environments.
- **Honest Boundary (Partial Observability)**: Because `A7` rolls forward explicit observable entity states `u'_i`, domains with **strict partial observability** (such as `RuleShift-Grid`'s radius-1 local sensor window, where cells at distance $\ge 2$ are unobserved until the agent steps closer) cannot roll out unseen tiles directly in observable token space beyond radius 1. Unifying `A6`'s latent dynamics with `A7`'s equivariant per-entity factorization — **Equivariant Latent-Slot Dynamics (`A8`)**, where each entity maintains a fast-updated *latent* slot vector $h'_i$ — is the clean next frontier for partially observable multi-entity worlds.
