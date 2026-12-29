# Scripts Directory Guide

All scripts are kept at their original paths so historical audit links in [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) and [`docs/`](../docs/README.md) remain intact. They fall into two groups:

## 1. Phase A (`v1.0.0`) Public Benchmarks, Scaling & Figure Generation

| Script | Purpose |
|---|---|
| [`plot_v10_figures.py`](plot_v10_figures.py) | Regenerates all 4 `v1.0.0` publication figures (`assets/fig1..4_v10_*.png`) directly from committed JSONs |
| [`run_125m_fineweb.py`](run_125m_fineweb.py) | Controlled `130.7M × 2.0B` FineWeb-Edu 3-arm trainer, `2K..16K` streaming PPL, `32K` VRAM profile, true 2-step AR RULER, & zero-retrain Iso-State sweep |
| [`run_otm_scaling_bench.py`](run_otm_scaling_bench.py) | CUDA 8-grad / SWA numerical parity, heavy-eviction streaming parity, and `T=512..16384` $O(T)$ scaling benchmarks (`18M` & `125M`) |
| [`run_public_text_lm.py`](run_public_text_lm.py) | `18M` 3-seed WikiText-103 pretraining + multi-template Passkey extrapolation (`T=512` & native `T=2048`) |
| [`run_public_mqar.py`](run_public_mqar.py) | Fair shared-vocabulary Zoology MQAR & Stateful Overwrite benchmarks (`random_filler`, capacity warmup, eviction sweeps) |
| [`run_public_vram_profile.py`](run_public_vram_profile.py) | `T=32K` streaming VRAM & throughput profiler (`StaticKVCache` vs `O(1)` hybrids) |
| [`run_triton_v2_microbench.py`](run_triton_v2_microbench.py) | Phase 4 `TriMemoryV2Layer` zero-`[B,H,T,T]` Triton microbenchmarks |
| [`plot_v02_figures.py`](plot_v02_figures.py) | Regenerates immutable `v0.2.0` Phase 6 figures (`assets/fig1..2_v02_*.png`) |
| [`run_phase2_gpu_suite.sh`](run_phase2_gpu_suite.sh) | Phase 2 3-seed GPU suite launcher |

## 2. Phase 1 Archived Exploratory Scripts (`Domain 1–5`)

> Preserved strictly for historical traceability; see [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) before citing any Phase 1 output.

- `calibrate_sandbox.py`, `run_all_baselines.py`, `run_grid_benchmark.py`, `run_seq_benchmark.py`, `run_a9_scaling_curve.py` — Synthetic RuleShift sandboxes (Domains 1–4)
- `run_a10_stream_benchmark.py`, `profile_a10_streaming.py` — Domain 5 `RuleShift-Stream` runner & streaming profiler (baselines repaired in `src/ruleshift/stream/`)
