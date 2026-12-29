# Phase 8 Track B Permanent Closure Ledger & Track A GPU Launch Readiness

> **Date**: 2026-12-28 | **Branch**: `feat/phase8-explore`  
> **Governance**: Theory-First Blackboard (`docs/23`, `docs/25`, `docs/26`) + Pre-Registration (`docs/22` v1.0–v3.1) + Independent Read-Only Red-Team Audits (Gate #1b/c `PASS`, Gate #2 `AUDIT CLEAN`).  
> **Verdict**: **Track B Permanently Closed under §7.1 FINAL STOP** (with publishable 3-round theoretical + empirical findings). **100% of remaining Phase 8 GPU budget transfers cleanly to Track A (Stage A1 + Stage A2 `1D-ARC` + `sg_fast_slow`, both Gate #1 `PASS` and GPU-ready).**

---

## 1. Track B Complete 3-Round Scientific Ledger (`DepthStratifiedMaze`, `9×9`, 5,500 D4-Disjoint Mazes)

> **Reporting Scope Transparency (Per Red-Team Gate #2)**:
> - **Round 1** ([`b1_probe_3seed.json`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/results/phase8/track_b/b1_probe_3seed.json)) and **Round 2** ([`b2_probe_3seed.json`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/results/phase8/track_b/b2_probe_3seed.json)) are **full 3-seed (`42, 123, 777`) Gate #2 `AUDIT CLEAN`** sweeps.
> - **Round 3** ([`b3_seed42_final_stop/`](file:///home/antigravity/mudaoYLW/nextgen-arch-lab/results/phase8/track_b/b3_seed42_final_stop/)) is **single-seed (`seed=42`) Gate #2 `AUDIT CLEAN` Final-Stop evidence**: because §7.1 requires `3/3` seeds to clear `ood_deep >= 15%` after reaching `val_id >= 95%`, hitting `0.0%` (`0/500`) across all `R = 1..64` at `val_id = 100.0% / 99.8%` mathematically falsifies the `3/3` gate and cleanly triggers §7.1 FINAL STOP without burning ~70 CPU-min on seeds `123, 777`.

### 1.1 Three-Round Solver Progression (`val_id: L∈[4,10]`, `ood_med: L∈[11,15]`, `ood_deep: L∈[16,22], detour=2.97×`)

| Round | Architecture (Params Non-Emb) | Seeds / Steps | `val_id` Peak → Tail (`final` / `min_kl`) | `ood_med` Peak (`final` / `min_kl`) | `ood_deep` (`R=1..64`, all modes) | Outcome |
|---|---|---|---:|---:|---:|---|
| **R1** | `static_iso_param` 2L Global Attn (`222K`) | 3 / 800 | `22.0%` | `0.2%` | `0.07%` | Baseline |
| **R1** | `static_iso_flops` 8L Global Attn (`888K`) | 3 / 800 | `83.5%` | `6.8%` | `0.00%` | Compute ceiling |
| **R1** | `rcot_unconstrained` Global Attn (`222K`) | 3 / 800 | `82.8% -> 16.7%` (`R16`) | `9.8% -> 1.1%` | `0.00%` | Overthinking collapse (`-66.1pp`) |
| **R1** | `contractive_loop` (`0.85` penalty, `227K`) | 3 / 800 | `42.5% -> 30.9%` | `1.5%` | `0.00%` | Froze on 2/3 seeds; One-Loop Tax `-16pp` |
| **R1** | `energy_tcr` (unary MLP energy) | 3 / 800 | — | — | `0.00%` (`rho=-0.16..-0.44`) | **KILLED (Occam's Razor)** |
| **R2** | `static_iso_flops` 8L Local 3×3 (`888K`) | 3 / 1500 | `86.3 ± 9.2%` | `3.9 ± 2.6%` | `0.00%` | Compute ceiling (no abs PE) |
| **R2** | `rcot_unconstrained` 2L Local 3×3 (`222K`) | 3 / 1500 | `97.7% -> 0.5%` (`R24`) / `75.7%` (`min_kl`) | `12.1% -> 0.0%` / **`21.8 ± 11.5%`** (`min_kl@8`) | `0.00%` (`h_norm -> 12.05`) | Radial blowup + wall dilution |
| **R2** | `contractive_loop_v2` (spherical `cand_norm`) | 3 / 1500 | `59.9% (R8) -> 8.1% (R24)` | `4.8% -> 0.3%` | `0.00%` (`delta_rho=-0.91`) | Angular curl on $S^{d-1}$ + truncated BPTT |
| **R3** | `ascpf_potential_flow` (`220.5K`, B1) | `s42` / 1000 | `6.6% -> 4.8% (R64)` | `0.0%` | `0.00%` (`bce 1.25->0.58`, `rho=+0.968`) | **KILLED**: exact Lyapunov descent, symmetric expressivity wall |
| **R3** | `softmax_recall_loop` (`221.2K`, B2 Ctrl) | `s42` / 1000 → **3000** | `1k: 24.2%` → **`3k: 99.8% (R24) -> 73.8% (R64)`** / **`99.6% -> 93.4%`** (`min_kl`) | `1k: 1.8%` → **`3k: 29.4%` / `30.6%` (`min_kl@24..32`)** | **`0.00%`** (`0/500`, `h_norm <= 0.89`) | Cured overthinking & beat 8L static **`7.8×`** on `ood_med`; failed `ood_deep` |
| **R3** | `dual_semiring_recall_loop` (`221.2K`, **0 diff**, B2) | `s42` / 1000 → **3000** | `1k: 81.4%` (`+57.2pp`) → **`3k: 100.0% (R12..16) -> 86.0% (R64)`** / **`100.0%` (`R12..64` `min_kl`!)** | `1k: 17.6%` → **`3k: 25.4%` / `26.6%` (`min_kl@32`)** | **`0.00%`** (`0/500`, `h_norm <= 0.88`) | `3×` faster convergence & `100%` `R64` lock; failed `ood_deep` (**§7.1 FINAL STOP**) |

### 1.2 Stage 3a `LocalRelationalEnergyVerifier` (`11,827` Params, Pure Output Space, Zero Maze Rules, `seed=42`)

| Variant | Rollout Source (`ood_deep`, 500 mazes = 8K wrong drafts/solver) | `pos_E` | `syn_AUROC` | `roll_bin_AUROC` (Pooled) | `dual` / `softmax` `roll_bin_AUROC` | `roll_ham_rho` |
|---|---|---:|---:|---:|---:|---:|
| `ablation_no_crisp_flips` | `1k` / `3k` | `0.106` / `0.102` | `0.834` / `0.806` | **`0.0011`** / **`0.00006`** | `0.0000/0.0032` / `0.0001/0.0000` | `-0.309` / `-0.424` |
| `ablation_mu_zero` | `1k` / `3k` | `0.801` / `1.737` | `1.000` / `0.993` | **`0.9973`** / **`0.9080`** | `0.9999/0.9918` / `0.9199/0.8961` | `-0.295` / `-0.181` |
| `full_crisp_mu005` | `1k` / `3k` | `2.739` / `1.871` | `0.983` / `0.991` | **`0.9325`** / **`0.3323`** | `0.9711/0.8429` / `0.4362/0.2285` | `-0.005` / `-0.427` |

### 1.3 What Track B Scientifically Proved (Both Positive & Negative Takeaways)
1. **Genuine Positive Mechanism Discovered (Curing Overthinking Collapse)**: Replacing 2L spherical `cand_norm` + truncated `n_warm` BPTT with **1L Constant-SNR Input Recall + coordinate-bounded `tanh` absorbing state + Full-BPTT Terminal-Only Randomized Horizon ($R \sim \text{Unif}\{6..14\}$)** completely eliminated `R > R_train` collapse out to `R = 64` (`100.0%` `val_id` locked `R=12..64` under `min_kl`, `86.0%` even in raw `final` at `R=64`) and lifted `ood_med` to `30.6%` (`7.8×` compute-matched static 8L, single-seed `seed=42`).
2. **Honest Occam's Razor Verdict on Dual-Semiring**: At exact `0` extra parameters, Tropical $(\max,+)$ + Sigmoid-Sum accelerated convergence **`3×`** (`81.4%` vs `24.2%` at `1k` steps) and sharpened `R=64` retention (`100.0%` vs `93.4%` `min_kl`; `86.0%` vs `73.8%` `final`), **but did NOT outperform Softmax on `ood_med` (`26.6%` vs `30.6%`) once both converged** — demonstrating why premature 1k-step comparisons are misleading.
3. **Why ALL 9 Architectures Across 3 Rounds Hit `0.00%` on `ood_deep` (Algorithmic Identifiability Obstruction)**: On `9×9` `DepthStratifiedMaze`, training mazes (`L∈[4,10]`, mean detour excess `1.37` steps) are almost completely free of deep U-turns and switchbacks, allowing a short-detour local corridor heuristic to hit **`100.0%` `val_id` (`loss = 1.56e-5`)** with zero gradient pressure to learn global dead-end pruning for `ood_deep`'s **`8.2×` larger detour excess (`11.25` steps, `43.8%` of open cells)**. Architecture alone cannot force an algorithm that is statistically unidentifiable from the training distribution.
4. **Why Local Relational Verification Failed on Converged `3k` Rollouts (Valuable Red-Team Catch)**: Zero-entropy crisp $k$-flips decisively eliminated the `0.0011` sharpness-shortcut inversion on messy `1k` rollouts (`0.9973` AUROC). However, 4th-power zero-anchoring (`phi^2 = softplus^4`) left residual per-cell energy (`pos_E` grew linearly `1.15 -> 1.60 -> 1.87` with path length $L$), so when converged `3k` solvers failed into **near-empty sparse stubs** (only 2 endpoint defects vs 17–23 active cells in $y^*$), `full_crisp_mu005` inverted to `0.3323` AUROC and `ablation_mu_zero` fell to `0.9080` (`ham_rho = -0.181`), failing both §7.1 verifier thresholds.

---

## 2. Track A GPU Launch Readiness (100% Audit-Clean, Zero Code Changes Needed)

Both Track A stages passed independent read-only Red-Team Gate #1 audits (`0 Critical / 0 Major / 0 Minor`) and full-repo regression testing (`212/212` tests passing, 0 warnings). The instant `p7-a100` finishes and a single GPU (T4 / L4 / A100) opens, run the two turnkey suites below:

### Stage A1 — Synthetic Zero-Shortcut Suite (`NonPrefixStructuredOverwrite` + `ContinualRuleShift v2`, Gate #1d `PASS`)
- **6 Matched-Param Arms (`4.12%` spread, `d=64, L=4, H=4, d_head=16, W=12, C=8`)**: `transformer_rope`, `gdn_hybrid`, `ttt_linear_hybrid`, `static_dual_memory`, `surprise_dual_memory` (Huber-CUSUM v2.0 + context-bound key + heteroscedastic predictor), `surprise_fast_slow_hybrid`.
- **Empirical Tesla T4 CUDA Verification (`20 steps × B=64`, `PyTorch 2.14.1+cu130`)**: All 6 arms verified green (`2.5s–10.4s` for 20 steps: `transformer_rope 2.5s`, `static_dual_memory 3.3s`, `ttt_linear_hybrid 3.9s`, `surprise_dual_memory 8.5s`, `gdn_hybrid 9.3s`, `surprise_fast_slow_hybrid 10.4s`; note `run_a1_probe.py` defaults to `--device cpu`, so ALWAYS pass `--device cuda`!).
- **Standard (`M=32`) & Iso-State (`M=8`) GPU Run (~1–1.5h on T4 or ~25–35 min on L4/A100)**:
```bash
# 1. NonPrefixStructuredOverwrite (Standard M=32 & Iso-State M=8, 3 seeds x 3000 steps x B=64 = 192K seqs)
python3 -u scripts/phase8/track_a/run_a1_probe.py \
  --task a1_overwrite --models all --seeds 42,123,777 --steps 3000 --batch-size 64 --device cuda \
  --out results/phase8/track_a/a1_overwrite_std_3seed.json
python3 -u scripts/phase8/track_a/run_a1_probe.py \
  --task a1_overwrite --iso-state --models all --seeds 42,123,777 --steps 3000 --batch-size 64 --device cuda \
  --out results/phase8/track_a/a1_overwrite_iso_3seed.json

# 2. ContinualRuleShift v2 (Exams 1-4: OOD few-shot + silent flip, zero-reset BWT, FWT, exact 20% in-world noise)
python3 -u scripts/phase8/track_a/run_a1_probe.py \
  --task a1_continual --models all --seeds 42,123,777 --steps 3000 --batch-size 64 --device cuda \
  --out results/phase8/track_a/a1_continual_std_3seed.json
python3 -u scripts/phase8/track_a/run_a1_probe.py \
  --task a1_continual --iso-state --models all --seeds 42,123,777 --steps 3000 --batch-size 64 --device cuda \
  --out results/phase8/track_a/a1_continual_iso_3seed.json
```

### Stage A2 — Genuine Public `1D-ARC` Continual Concept-Stream + 7th Arm `sg_fast_slow` (Gate #1b `PASS`)
- **Official Anchor**: All 901 `khalil-research/1D-ARC` tasks strictly `EVAL_ONLY` (`600 ID_OFFICIAL` across 12 families with `600/600 = 100.0%` programmatic generator fidelity + `301 OOD_OFFICIAL` across 6 disjoint families) + `4 OOD_COMP` unseen 2-primitive compositions + canonical $S_9$ SHA-256 zero-leakage guard.
- **7 Matched-Param Arms (`3.98%` spread at `d=128, L=4, H=4, d_head=32, W_SWA=72, C=8, M=64`)**: All 6 Stage A1 arms + **`sg_fast_slow`** (zero-extra-read Huber-CUSUM Surprise-Gated GDN plasticity $(\tilde{\alpha}_t, \tilde{\beta}_t)$ with unconditional contraction $< 1$ + outlier-damped $\gamma \equiv 1$ archival slots).
- **Empirical Tesla T4 CUDA Note (`d=128, B=32`)**: Training `10 steps` measured `1.5s` (`transformer_rope`) to `10.6s` (`gdn_hybrid`); full 901-task + 4-exam streaming eval runs `~138s–217s` per arm per seed at the end of training (`--shard-out` + `--merge-shards` are built in and Gate #1b audited for safe incremental checkpoints!).
- **Mandatory Pre-Sweep Solvability Gate (`transformer_rope` `seed=42` $\ge 70\%$ `ID_OFFICIAL` & $\ge 50\%$ `OOD_COMP`), then 7-Arm × 3-Seed GPU Sweep**:
```bash
# Ensure read-only official 1D-ARC JSONs exist on the GPU host:
git clone --depth 1 https://github.com/khalil-research/1D-ARC.git data/phase8/1d_arc && rm -rf data/phase8/1d_arc/.git

# 1. Pre-sweep solvability gate on baseline transformer_rope (seed=42)
python3 -u scripts/phase8/track_a/run_a2_arc1d.py \
  --arms transformer_rope --seeds 42 --steps 5000 --batch-size 32 --d-model 128 --device cuda \
  --out results/phase8/track_a/stage2/a2_gate_transformer_s42.json

# 2. Full 7-arm x 3-seed GPU sweep (shard per arm/seed with --shard-out and combine via --merge-shards)
python3 -u scripts/phase8/track_a/run_a2_arc1d.py \
  --arms all --seeds 42,123,777 --steps 5000 --batch-size 32 --d-model 128 --device cuda \
  --out results/phase8/track_a/stage2/a2_arc1d_3seed.json
```
- **Post-Sweep Gate**: Every Track A raw JSON MUST pass independent read-only Red-Team Audit Gate #2 before any claim or v1.1 architecture decision is made.
