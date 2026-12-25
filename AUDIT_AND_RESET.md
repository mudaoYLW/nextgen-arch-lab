# Methodological Audit & Research Reset (`AUDIT_AND_RESET.md`)

**Date**: 2026-12-25  
**Scope**: Full source-code and raw-JSON audit of Phase 1 (`Domains 1–6`, architectures `B0–B4`, `A1–A12`, reports `docs/01..14`).  
**Decision**: Freeze Phase 1 historical reports as exploratory archive (do not delete or hide them), pause STS2-specific `A12-LWM` / `A12-TCR` prototyping, and reset active research onto **Route A — General Pure-Token Sequence/Memory Primitives evaluated on Public Third-Party Benchmarks against Official/Fair Strong Baselines**.

---

## 1. Why This Reset Was Necessary

During Phase 1 (45 hours of high-velocity iteration across `A1 → A12`), engineering velocity outpaced experimental rigor. An external line-by-line code and JSON audit—subsequently verified against every source file in this repository—established that while the underlying research questions and several system/architectural components are sound, **almost every headline performance claim in `docs/01..14` suffers from baseline handicaps, evaluation confounds, or single-seed variance**.

Rather than patching narrative around flawed results, this document records every verified flaw with exact file/line citations and establishes binding experimental standards for Phase 2.

---

## 2. Verified Flaws by Domain (Line-Cited)

### 2.1 Domains 1–4 (`RuleShift-Card`, `Grid`, `Seq`, `Scale` — `A1–A9` vs `B0–B4`)

1. **Asymmetric Baseline Setup & Silent Episode Drop**:
   - `B0–B4` (`src/ruleshift/baselines/ppo.py`) are pure on-policy, model-free PPO agents without planning (even `B4` trains a world model but never runs lookahead planning), whereas `A1–A9` use persistent cross-world off-policy replay buffers, dense multi-term supervision, structured entity/slot parsers, and 1–3 step lookahead search on short-horizon (2–5 step) environments.
   - `src/ruleshift/baselines/ppo.py:80,161` updates every `update_every_episodes = 4` episodes, while `eval_suite.py` calls `reset_fast_state()` every 10 episodes—clearing the PPO buffer and silently dropping episodes 9–10 (**20% of pretraining budget**).
2. **Domain 1 Train/Test World-Family Leakage**:
   - `src/ruleshift/worlds.py:108-159` (`sample_procedural_world`) samples the same rule archetype families used in the 4 nominally "held-out" evaluation worlds (`thorns`, `iron_shell`, `shield_master`, `mirror_curse`).
3. **Tautological Exam 2 ("Zero Forgetting")**:
   - `src/ruleshift/eval_suite.py:194-200` explicitly calls `agent_c.reset_fast_state()` before switching worlds and before re-evaluating `W0`. Any architecture with frozen slow weights trivially achieves ~0% forgetting on `W0` under this protocol—at the cost of 100% forgetting `W1–W4`.
4. **Mislabeled Exam 4 Noise Level (`4×` Overstatement)**:
   - `src/ruleshift/domains/grid_env.py:262`, `seq_env.py:333`, and `scale_env.py:404` trigger stochastic jitter with probability `0.25 * self.noise_level`. Passing `noise_level = 0.5` yields a real slip/jitter probability of **12.5%**, not 50%.
5. **Domain 4 Scaling Confound & Memory Accounting Bug**:
   - `src/ruleshift/models/delta_world_transformer.py:96-207` (`DeltaWorldConfig.from_scale`) scales slow parameters simultaneously with `slot_dim` (`8 → 48`, crossing `x_dim = 14`) and episodic lookup capacity `kv_capacity_ent` (`384 → 1536`, crossing the ~940 distinct rules in `S2`). Without a fixed-KV control, improved accuracy cannot be attributed to slow-parameter scaling.
   - `src/ruleshift/models/delta_world_transformer.py:403-404` (`num_floats()`) reports active `self.size` rather than preallocated KV buffer capacity, understating unadapted memory footprint as `0`.

### 2.2 Domain 5 (`RuleShift-Stream` — `A10` vs `M0-Full`, `M1-GDN`, `M2-Titans`)

1. **Benchmark Bias & Noise Bug**:
   - `src/ruleshift/stream/benchmark.py:46-53` partitions input symbols `[16..63]`, output symbols `[64..95]`, context tags `[96..167]`, and distractors `[168..255]` into **four 100% disjoint token-ID bands**. A single linear gate at Layer 0 can trivially separate write targets from distractors without learning syntactic context.
   - `src/ruleshift/stream/benchmark.py:408-411` zeroes the first two corruption flags whenever `sum(corrupt_flags) >= 2`, reducing the real `S5` corruption rate from the stated 30% to **20.15%**.
   - `A10`'s episodic bank (`epi_bank_size = 768` / `1024`) exceeds the ~549 total output tokens in `S3@4096`, meaning cache eviction is never actually stressed.
   - `src/ruleshift/stream/models.py:326-327` implements overwrite hazard as a hard linear threshold `F.relu((s_kk - 0.72) * (3.0 / 0.28))`, not the smooth RBF kernel described in `docs/11`.
2. **Three Severely Handicapped Baselines**:
   - **`M0-Full` starved of gradient & poorly initialized**: `scripts/run_a10_stream_benchmark.py:317` sets `--aux-lm-weight 0.0`, leaving ~93% of sequence tokens with zero loss (~22 supervised answer tokens per 512-token sequence). Combined with `nn.init.normal_(tok_emb, std=1.0)` tied to `lm_head` (`src/ruleshift/stream/models.py:737,742`, causing an initial $+\sqrt{d}$ self-repetition logit spike), unscaled RoPE (`theta=10000`, which collapses on 8× length extrapolation while `A10`'s memory is NoPE), and half the sequence-mixing layers, `M0-Full`'s `10.8%–15.3%` score reflects configuration failure rather than Transformer capacity.
   - **`M1-GDN` stripped of per-token gating**: `src/ruleshift/stream/models.py:497-499` replaces Gated DeltaNet's per-token decay/write gates with 32-token chunk-mean scalar gates (`u_cm = u_pad.mean(dim=2)`), whereas `A10` keeps per-token `w_t`.
   - **`M2-Titans` crippled by `/ C` gradient scaling**: `src/ruleshift/stream/models.py:586` divides prediction error by chunk size `C = 32` (`diff = (pred - vc) / C`) on top of norm clipping `1.0`, choking 1-shot test-time updates.
3. **No Positive Scaling Law Observed**:
   - `A10-Full` aggregate score across `1.2M → 16.1M → 59.4M` is **`82.5% → 74.9% → 81.7%`** (`1.2M` beat `59.4M` on 5 of 6 core sub-metrics). On `S1` compositional zero-shot, `y1` and compositional `y2` remain near random guessing (~8.3%).

### 2.3 Domain 6 (Real *Slay the Spire 2* — `LV6 / GDN / A10 / A11 / RCOT / RCOT_A11`, `A12`)

1. **Single Training Seed Pseudoreplication**:
   - All 6 arms in `results/domain6_sts2/` were trained with **a single seed (`seed=42`)**. Paired 200-seed evaluation p-values compare two specific checkpoints, not architecture distributions.
   - Across the last 4 checkpoints (`14M, 16M, 18M, 20M`), `LV6`'s mean floor (`26.02`) is slightly **higher** than `A11`'s (`25.96`), with `LV6` beating `A11` at both `16M` (`26.38` vs `26.00`) and `18M` (`25.95` vs `24.92`).
   - In `results/domain6_sts2/results_l4_nextgen_litmus.json`, switching to `EMA0.999` drops `A11` by **`-0.80` floors (`27.57 → 26.77`)**—a negative result omitted from `docs/14`'s main table while `RCOT_A11 (EMA0.999)` was highlighted.
2. **Unconverged Regime**:
   - At 20M decisions, win rate across all 6 arms is `0.0%–1.0%` (0–2 wins out of 200 seeds; all dying mid-Act 2). This measures early representation shaping, not asymptotic architecture strength.
3. **Uncontrolled Auxiliary Supervision Confound (`A11` vs `LV6`)**:
   - `A11`'s learned `plan_scale` shrank from `0.05` to `0.00238`; turning off planning at test time improved mean floor (`27.57 → 27.72`), and turning off fast dynamics changed `0/200` runs.
   - `A11`'s training advantage came from un-detached gradients into the shared trunk from 23 hand-crafted STS2 physical deltas (`src/ruleshift/sts2/phys_obs.py:88`), privileged critic `V_imag` distillation (`src/ruleshift/sts2/a11_world_model.py:1012,1111`), and non-decaying reward prediction—without an `LV6 + identical 23-dim aux & V-distill` control arm.
4. **`A10` vs `GDN` Confound & Null System 3 Effect**:
   - `A10` System 3 ablation in `results_l4_a10_1m_20m.json` was `+0.17 ± 0.35` floors (`z = +0.49`, statistically indistinguishable from zero). `A10` vs `GDN` was also confounded by `A10`'s `B=64` warm-start (`0–2M`) and `aux_epi=0.08`.
5. **Over-Specialization & Engineering Mismatch**:
   - `A12-LWM` (1,299 LOC, 10 losses) and `A12-TCR` (1,523 LOC, 7 losses) hard-code STS2 mechanics (one-shot hand cards, `ROUND` boundaries, 23–27 dim STS2 physics) without first running the `LV6 + aux` control or multi-seed validation. Both are **paused and archived as unvalidated prototypes**.
   - `src/ruleshift/sts2/fast_trainer.py:784` disables CUDA Graph rollout for `A11 / RCOT / A12`, leaving much of the fast-rollout engineering unused by those arms.

---

## 3. What Remains Valuable

Despite the flawed benchmark claims, three concrete assets survive scrutiny:

1. **The Cycle-Free Tri-Memory Primitive (`TriMemoryFastLayer`)**: Separating local sliding-window attention (System 1), per-token Gated DeltaNet associative state (System 2), and bounded content-overwrite episodic KV (System 3) via an acyclic Bayesian merge `y = alpha * y_epi + (1 - alpha) * y_lin` (`src/ruleshift/stream/models.py:343-350`) is a clean, domain-agnostic pure-token layer worth testing properly.
2. **Negative Results Honestly Logged**: Pure linear-state `GDN` degradation on long-horizon RL (`-4.18` floors), unconstrained weight-shared looping `RCOT` failing to scale at `R > 1`, and fast-key contamination under `PERMUTE`.
3. **Domain 6 System Engineering**: The standalone Rust/Rayon vector environment (`rust/a10_rs_vec/`), Triton BF16 kernels (`src/ruleshift/sts2/ops.py`), and bucketed CUDA Graph runner (`src/ruleshift/sts2/cuda_graph_rollout.py`) are clean, verified systems artifacts.

---

## 4. Binding Scientific Rules for Phase 2 (Route A)

Every experiment going forward **must** satisfy all four rules before results are added to any table or summary:

1. **Multi-Seed Mandatory**: Minimum **3 independent training seeds** (`42, 123, 777`) reported as `mean ± std` (and individual seeds in raw JSON). Single-seed runs may never be placed on a leaderboard or used to claim architectural superiority.
2. **Equal Supervision & Strong Official/Fair Baselines**:
   - All compared models receive identical token vocabularies (no disjoint token-ID bands), identical loss definitions, matched parameter counts, and fair per-model learning-rate tuning.
   - Compare directly against **PyTorch SDPA / FlashAttention Transformer** (both RoPE and NoPE), **Sliding-Window Transformer (SWA)**, and **faithful per-token Gated DeltaNet** (using official `fla` `flash-linear-attention` kernels whenever GPU-available, plus exact PyTorch reference parity).
3. **Recognized Public Third-Party Benchmarks First**:
   - **Step 2A (Fair Domain 5 Re-Audit)**: Fix the 3 baseline handicaps (`M0-Full`, `M1-GDN`, `M2-Titans`) and `S5` noise bug, then re-run across 3 seeds to measure `A10`'s true residual margin.
   - **Step 2B (Official MQAR + Stateful Overwrite + Length Extrapolation)**: Standard Arora et al. (*Zoology*, ICLR 2024) shared-vocabulary (`V=8192`) power-law MQAR, zero-shot `4×` length extrapolation, and dynamic key-overwrite stress tests where `num_kv_pairs` exceeds both linear head dimension `d_h` and episodic bank capacity `M` (explicitly stressing eviction).
   - **Step 2C (Real Natural Language Modeling + Long-Context Passkey Retrieval)**: Standard English corpus (`WikiText-103` / `TinyStories` / `FineWeb-Edu`, GPT-2 BPE) measuring validation perplexity (PPL), Passkey / Needle-in-a-Haystack recall at `1K / 2K / 4K / 8K`, peak VRAM, and tokens/sec.
4. **Zero-Hype Reporting**:
   - No superlatives ("碾压 / 铁证 / 横扫 / 破局 / 里程碑 / 教科书级") or cherry-picked EMA variants.
   - Whenever standard FlashAttention Transformer or official Gated DeltaNet matches or beats `TriMemory`, report it in the headline summary with equal prominence.
