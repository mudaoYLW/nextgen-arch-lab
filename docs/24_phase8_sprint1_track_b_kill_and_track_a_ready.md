# Phase 8 Sprint 1 Falsification Ledger: Track B Permanently Killed (`0/3`) & Track A Huber-CUSUM Audit-Ready

> **Date**: 2026-12-28 | **Branch**: `feat/phase8-explore` (isolated from `main`; zero edits to `public_bench/` or `run_125m_fineweb.py`)  
> **Compute Used**: **0.0 Colab CU** (100% local 4-core Xeon CPU; `p7-a100` untouched)  
> **Governance**: Pre-registered (`docs/22_phase8_preregistration.md`) + Blackboard Theory-First (`docs/23_phase8_math_blackboard.md`) + Independent Read-Only Red-Team Audits (Gates #1 & #2).

---

## 1. Track B Final Disposition: **PERMANENT KILL** (`0/3` Seeds Across Rounds 1 & 2)

Both Round 1 ([`b1_probe_3seed.json`](../results/phase8/track_b/b1_probe_3seed.json)) and Round 2 ([`b2_probe_3seed.json`](../results/phase8/track_b/b2_probe_3seed.json)) passed independent Red-Team Forensic Gate #2 (`VERDICT: PASS — AUDIT CLEAN`, zero leakage, zero dropped seeds, exact `mean ± std` verified against raw JSON).

### 1.1 Round 1 (`Global 2D Attention`, 800 steps, 5 arms × 3 seeds) — H-B1 & H-B2 Falsified
- `static_iso_param` (2L, 226K): `val_id = 22.0 ± 4.9%`, `ood_med = 0.2%`, `ood_deep = 0.07%`.
- `static_iso_flops` (8L, 898K): `val_id = 83.5 ± 2.0%`, `ood_med = 6.8 ± 1.9%`, `ood_deep = 0.00%`.
- `rcot_unconstrained` (2L shared): `val_id` peaked at `R=4: 82.8%` then collapsed `-66.1pp` to `R=16: 16.7%`; `ood_med: 9.8% -> 1.1%`; `ood_deep: 0.00%`.
- `contractive_loop` (unbounded `h + g*delta` + `r>=2` `0.85` contraction penalty): `val_id: 42.5% (R4) -> 30.9% (R16)` (`2/3` seeds froze by step 2 as `delta_norm` collapsed `7–24×`); `ood_med: 1.8% -> 0.9%`; `ood_deep: 0.00%`; One-Loop Tax `-16.0 ± 4.4pp`.
- `energy_tcr` (domain-agnostic pointwise unary MLP after Gate #1 removed maze stencils): **KILLED via Occam's Razor** — OOD Spearman correlation with true error turned **negative** (`ood_med: -0.185`, `ood_deep: -0.159`, within-maze `R=2/4: -0.44`); blind to confident wrong paths (`mean_energy` fell `0.877 -> 0.775` while seed-42 `val_id` crashed `83% -> 32%`).

### 1.2 Round 2 Final Shot (`B-Pivot`: Local 3×3 Equivariant Attention, 1500 steps, 4 arms × 3 seeds) — §6.1 Kill Gate Triggered

| Model (Mode) | Params | `val_id` (`R1 → R4 → R8 → R16 → R24`) | `ood_med` (`R4 → R8 → R16 → R24`) | `ood_deep` (`R1..24`) | `mean_h_norm` (`R4→R24`) |
|---|---:|---|---|---|---:|
| `static_iso_param` (2L) | `222K` | `3.8 ± 1.2%` | `0.0%` | `0.0%` | `3.09` |
| `static_iso_flops` (8L) | `888K` | `86.3 ± 9.2%` | `3.9 ± 2.6%` | `0.0%` | `6.71` |
| `rcot_unconstrained` (`final`) | `222K` | `0.3 → 97.7 ± 0.5 → 39.7 → 0.6 → 0.5%` | `12.1 → 7.4 → 0.1 → 0.0%` | `0.0%` | `2.59 → 12.05` |
| **`rcot_unconstrained` (`min_kl`)** | `222K` | `0.3 → 91.1 → 95.3 ± 2.9 → 82.8 → 75.7%` | `2.8 → 21.8 ± 11.5 → 15.2 → 11.3%` | `0.0%` | `2.54 → 7.16` |
| `contractive_loop_v2` (`final`) | `227K` | `1.5 → 48.3 → 59.9 ± 7.8 → 11.1 → 8.1%` | `1.3 → 4.8 → 0.5 → 0.3%` | **`0.0%`** | **`0.978 → 0.998`** |
| `contractive_loop_v2` (`min_kl`) | `227K` | `1.5 → 46.0 → 63.8 → 36.8 → 18.3%` | `1.0 → 4.9 → 4.0 → 1.7%` | **`0.0%`** | `0.987 → 0.997` |

### 1.3 Verified Scientific Lessons Archived from Track B
1. **Norm-boundedness $\neq$ Banach contraction**: Convex updates kept `mean_h_norm` strictly locked in `[0.961, 0.998]` through `R=24`, yet iterates rotated angularly on $S^{d-1}$ into spurious attractors around `R=10..12` (`59.9% -> 8.1%` collapse).
2. **Intrinsic convergence (`min_delta` / `min_kl`) cannot detect convergence to a WRONG fixed point**: On `ood_deep`, `contractive_loop_v2`'s `delta_norm` shrank monotonically `0.584 -> 0.047` while true `cell_bce` rose `0.599 -> 1.960`, yielding `within_maze_delta_spearman_rho = -0.91` — confirming `docs/23_phase8_math_blackboard.md` §2.2.
3. **Genuine diagnostic bright spot**: Clean end-to-end BPTT on Local 3×3 `rcot_unconstrained` + zero-parameter `min_kl` halting hit **`97.7%` `val_id@R4`** (`+11.4pp` over 4×-larger `static_iso_flops`) and **`21.8 ± 11.5%` `ood_med@R8`** (`5.6×` higher than `static_iso_flops` `3.9%` on `3/3` seeds), outperforming truncated-BPTT `contractive_loop_v2` by `4.4×` — though radial blowup (`h_norm -> 12.05`) still left `ood_deep = 0.0%`.
4. **Honoring Anti-Drift Law (No Round 3)**: Per `docs/22_phase8_preregistration.md` §6.1, Track B is **permanently killed** in Phase 8; 100% of remaining Phase 8 budget shifts to Track A.

---

## 2. Track A Status: **AUDIT-CLEAN & READY FOR GPU (`Gate #1d: VERDICT: PASS`)**

- **Codebase**: `src/ruleshift/phase8/track_a/{benchmarks,models}.py`, `scripts/phase8/track_a/run_a1_probe.py`, `tests/phase8/track_a/test_track_a1.py` (**68/68 unit tests passing, 0 warnings**).
- **Red-Team Audit Gate #1d (`0 Critical / 0 Major / 0 Minor`) verified**:
  - **Zero functional-graph isomorphism leakage** (`TRAIN_RULE_FAMILIES` vs `OOD_TEST_RULE_FAMILIES` `(2,2,4)` and `(3,5)` derangement verified by canonical AHU/cycle-rotation signatures);
  - **Scale-invariant Huber-CUSUM** (single glitch bounded `< 0.17`, 3 consecutive conflicts trigger `> 0.93`, confirmations pull `S_t -> 0`, **zero dead parameters** at Step 0 verified end-to-end across all 16 upgraded params);
  - **Context-bound key projection** (`dist=16 > W=12` distant context separation verified);
  - **Heteroscedastic detached local predictor** (exact `0.0` backbone grad leak + bit-identical post-clip trunk grads);
  - **Exam 4 100% in-world 20.0% noise** (zero out-of-world outlier shortcut) & **Exam 2 strictly zero `reset_fast_state()`** across all 6 arms;
  - **Strict parity**: `4.12%` non-embedding param spread across all 6 arms (`217,792 .. 226,762`) + exact live-tensor `state_floats()` for both `M=32` and **Iso-State `M=8`** (`4,936 .. 6,016`).
- **Next Execution Step**: Once a GPU slot opens after `p7-a100` finishes, run the full `192k`-sequence (`3000 steps × B=64`) 6-arm × 3-seed sweeps (Standard `M=32` + Iso-State `M=8`) across both `a1_overwrite` and `a1_continual` on a single T4/L4 (~15–20 min total, ~0.5–1.0 CU), followed by Red-Team Gate #2!
