# Documentation Index

This directory contains the Phase A `v1.0` capstone report, self-contained English Technical Notes, the rigorous Phase 2–7 public-benchmark reports, and the preserved Phase 1 exploratory logs.

## Technical Notes & Capstone (Start Here)

| Document | Version | Summary |
|---|---|---|
| [**`21_125m_fineweb_and_ruler.md`**](21_125m_fineweb_and_ruler.md) | **Phase A `v1.0` Capstone (Latest)** | Controlled `130.7M × 2.0B` FineWeb-Edu 3-arm A100 showdown (`dual_memory_otm_anchored` vs `gdn_fla_hybrid` vs `transformer_rope + YaRN`), A100 `40.14×` / `16.10×` Triton scaling, `2K..16K` streaming PPL & `32K` VRAM, true 2-step autoregressive RULER (`2K..16K`), zero-retrain Iso-State (`M=32..512`), honest `18M → 130.7M` scale-reversal diagnosis, and Phase 8 handoff. |
| [**`TECHNICAL_REPORT_V0.2.md`**](TECHNICAL_REPORT_V0.2.md) | v0.2.0 (Phase 6) | End-to-end $O(T)$ Flash SWA (`swa_ops.py`) + $O(T \cdot M \cdot D)$ Triton episodic memory (`compact_ops.py`), Anchored Multi-Timescale Decay (`dual_memory_otm_anchored`), weight-decay audit fix, 3-seed WikiText-103 / Passkey / Overwrite results, and explicit failure boundaries. |
| [`TECHNICAL_REPORT_V0.1.md`](TECHNICAL_REPORT_V0.1.md) | v0.1.0 (Snapshot) | Immutable Phase 5 snapshot introducing the 5-kernel $O(T \cdot M \cdot D)$ Triton engine (`dual_memory_otm`). |

## Core Public-Benchmark Research Log (Phase 2 – Phase 7)

All metrics in Phases 2–7 are backed by raw committed JSONs in [`../results/public_bench/`](../results/public_bench/).

- [**`../AUDIT_AND_RESET.md`**](../AUDIT_AND_RESET.md) — Forensic line-by-line audit of Phase 1 (`Domain 1–6`) and strict experimental methodology reset.
- [**`../LINEAGE.md`**](../LINEAGE.md) — Unvarnished architecture lineage & falsification log (`Gen 0 → Phase 7`).
- [**`21_125m_fineweb_and_ruler.md`**](21_125m_fineweb_and_ruler.md) — **Phase 7 (Phase A `v1.0` Capstone)**: `130.7M × 2.0B` FineWeb-Edu 3-arm A100 showdown, true 2-step AR RULER (`2K..16K`), Iso-State `M=32..512`, and `18M → 130.7M` scale-reversal verdict.
- [**`20_flash_swa_and_anchored_decay.md`**](20_flash_swa_and_anchored_decay.md) — **Phase 6**: Whole-model $O(T)$ Flash SWA, Anchored Multi-Timescale Decay, `weight_decay` causal fix, native `T=2048` 5-arm showdown, and hard Overwrite negative result.
- [**`19_otm_compact_episodic_memory.md`**](19_otm_compact_episodic_memory.md) — **Phase 5**: Pointer-indirected 5-kernel $O(T \cdot M \cdot D)$ Triton episodic engine (`dual_memory_otm`) and `T=512..8192` scaling.
- [**`18_triton_zero_quad_vram_synergy_and_curriculum.md`**](18_triton_zero_quad_vram_synergy_and_curriculum.md) — **Phase 4**: Zero-`[B,H,T,T]` Triton ops, `StaticKVCache`, Occam's-razor `no_scratch` ablation, and Overwrite curriculum.
- [**`17_trimemory_v2_audit_and_results.md`**](17_trimemory_v2_audit_and_results.md) — **Phase 3**: `TriMemoryV2Layer` (overflow consolidation + STE Top-$K$) and 7 external audit fixes.
- [**`16_trimemory_theory_and_overflow_distillation.md`**](16_trimemory_theory_and_overflow_distillation.md) — **Theory & Pre-Registration**: Eviction cliff theorem and V2 design derivation.
- [**`15_fair_audit_and_public_benchmarks.md`**](15_fair_audit_and_public_benchmarks.md) — **Phase 2**: Fair public benchmarks (MQAR, Stateful Overwrite, WikiText-103 + Passkey) against official `fla` Gated DeltaNet and full RoPE.

## Phase 1 Historical Archive (`Domain 1–6`, Audited)

> **Audit Notice:** Retained strictly for research traceability. See [`../AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) for documented baseline handicaps, confounds, and single-seed variance caveats before citing any Phase 1 result.

- **Synthetic RuleShift Sandboxes (Domains 1–4):** [`01`](01_baseline_diagnosis.md) · [`02`](02_cdv_net_breakthrough.md) · [`03`](03_latent_cdv_generalization.md) · [`04`](04_cross_domain_dual_fast.md) · [`05`](05_a5_gated_triple_fast.md) · [`06`](06_a6_entity_triple_fast.md) · [`07`](07_domain3_symbolic_seq.md) · [`08`](08_a7_equivariant_entity_world_model.md) · [`09`](09_a8_unified_equivariant_slot_cdv.md) · [`10`](10_a9_scalable_delta_world_transformer.md)
- **RuleShift-Stream (Domain 5):** [`11_a10_pure_token_tri_memory_transformer.md`](11_a10_pure_token_tri_memory_transformer.md)
- **Real STS2 Integration (Domain 6):** [`12`](12_domain6_sts2_4arm_2m.md) · [`13`](13_domain6_sts2_a10_20m_l3_engine.md) · [`14`](14_domain6_sts2_nextgen_6arm_20m.md)
