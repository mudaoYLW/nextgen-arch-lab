# nextgen-arch-lab *(原 `ruleshift-lab`)*

[![CI](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tech Note](https://img.shields.io/badge/Tech_Note-v0.2.0-10B981.svg)](docs/TECHNICAL_REPORT_V0.2.md)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](pyproject.toml)

[English](README.md) | **简体中文** · [English Tech Note v0.2.0](docs/TECHNICAL_REPORT_V0.2.md) · [文档总索引](docs/README.md) · [审计与重置记录](AUDIT_AND_RESET.md)

> **端到端 $O(T)$ 有界内容覆写情景记忆与混合序列架构实验仓**：在严格控制参数量、多随机种子与公认公开基准下，检验 **双记忆端到端 $O(T)$ 架构（`dual_memory_otm_anchored`：零 `[T, T]` Triton Flash SWA + 有界内容覆写情景 KV + 锚定多尺度块衰减）** 及 **`TriMemory` 系列** 与 **标准 Full-Attention Transformer（RoPE/NoPE）**、**Sliding-Window Transformer**、**官方 `fla` Gated DeltaNet（`gdn_fla_hybrid`）** 的真实性能与失败边界。
>
> **必读声明**：在 2026-12-25 的全仓逐行代码与原始 JSON 审计后，我们识别出 Phase 1（`Domain 1–6`，`docs/01..14`）中存在多处基线不公平、评测混杂与单种子方差问题。所有已核实问题、代码行号与新的科研铁律均已完整公开于 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 当前主线成果：Phase 6（整机端到端 $O(T)$ Flash SWA + 锚定多尺度衰减 `dual_memory_otm_anchored`）

在 Phase 5 建成 5-Kernel 指针间接块递推 $O(T \cdot M \cdot D)$ 引擎 [`compact_ops.py`](src/ruleshift/public_bench/compact_ops.py) 的基础上，Phase 6 彻底扫清了第四/五轮外部代码审计指出的两道核心壁垒：
1. **消除整机最后一块 $O(T^2)$ 掩码**：实现零 `[T, T]`、零原子加的 3-Kernel Triton Flash 滑动窗口注意力 [`swa_ops.py`](src/ruleshift/public_bench/swa_ops.py)（单层 `T=16384` 快 **`17.72×`**、降显存 **`31.99×`**，并在 `sm_80+` 上自动启用 `64×64` Tensor Core 分块），公平接入全部含 SWA 的架构；全 6 层 18M 整机横跨 `T=512 → 8192`（`16×` 长度）峰值显存仅增 **`+6.0 MiB`**（`4954.0 → 4960.0 MiB`）。
2. **锚定多尺度块衰减（`dual_memory_otm_anchored`）+ `weight_decay` 审计闭环**：在 `compact_ops.py` 融合分头块衰减 $\gamma_h$（第 8 路精确反传 `dGamma` 误差 `8.58e-6`，重度淘汰流式误差 **`1.91e-6`**，`sm_80+` 自动跟随 PyTorch `allow_tf32` 解锁 Tensor Core），将末 25% 头硬锚定在 **$\gamma_h \equiv 1.0$**（无限期归档通道），其余 75% 头自由学习跨文档遗忘率；同时修复外部评审抓出的 `AdamW weight_decay=0.1` 误伤 4D `(1,H,1,1)` 标量参数 Bug（[`split_weight_decay_params`](src/ruleshift/public_bench/models.py)）。完整报告见 [**`docs/20_flash_swa_and_anchored_decay.md`**](docs/20_flash_swa_and_anchored_decay.md)，全部原始 JSON 位于 [`results/public_bench/`](results/public_bench/)。

### 核心 3 种子实测汇总（Tesla T4，FP16，`mean ± std`，100% 原始 JSON 提取）

#### 1. 整机端到端 $O(T)$ 训练扩展律（Tesla T4，`W=64, C=32, M=256`，固定 `B·T = 8,192`，`T=16384` 为 `B=1`）

![Phase 6 整机端到端 O(T) 扩展律](assets/fig1_v02_e2e_scaling.png)

| 序列长度 `T` (`B`) | 单层 Flash SWA vs 旧掩码 SDPA | 单层 $O(T\cdot M)$ vs 旧 $O(T^2)$ | 全 18M `RoPE` | 全 18M `gdn_fla_hybrid` | 全 18M 旧 $O(T^2)$ `v2_no_scratch` | **全 18M `dual_memory_otm_anchored`** |
|---|---:|---:|---:|---:|---:|---:|
| `512` (`16`) | `8.02 vs 4.44 ms` / `44.1 MiB` | `15.00 vs 20.20 ms` / `136.9 MiB` | `55.4k` / `4920.2 MiB` | `44.0k` / `4906.2 MiB` | `40.0k` / `5010.2 MiB` | **`35.0k` / `4954.0 MiB`** |
| `1024` (`8`) | `4.72 vs 5.00 ms` (`1.06×`) | `17.02 vs 34.64 ms` (`2.04×`) | `50.4k` / `4918.3 MiB` | `42.5k` / `4906.4 MiB` | `31.1k` / `5052.0 MiB` | **`32.1k` / `4955.0 MiB`** |
| `2048` (`4`) | `3.98 vs 8.52 ms` (`2.14×`) | `18.21 vs 62.37 ms` (`3.43×`) | `48.9k` / `4919.4 MiB` | `43.2k` / `4906.7 MiB` | `23.8k` / `5137.6 MiB` | **`31.3k` / `4956.5 MiB`** |
| `4096` (`2`) | `4.03 vs 17.76 ms` (`4.41×`) | `20.27 vs 114.90 ms` (`5.67×`) | `44.6k` / `4921.9 MiB` | `42.9k` / `4908.4 MiB` | `16.2k` / `5312.7 MiB` | **`29.9k` / `4957.0 MiB`** |
| **`8192` (`1`)** | **`4.04 vs 38.31 ms` (`9.48×`, `16.1×` 显存)** | **`24.99 vs 206.38 ms` (`8.26×`, `137.0 MiB`)** | `36.4k` / `4928.5 MiB` | **`41.0k` / `4911.3 MiB`** | `10.2k` / `5668.8 MiB` | **`28.1k` / `4960.0 MiB`** (`+6.0 MiB`) |
| **`16384` (`1`)** | **`8.52 vs 150.96 ms` (`17.72×`, `32.0×` 显存)** | — | — | — | — | — |

#### 2. 收敛版真实英文 WikiText-103（`18M / non_emb≈5.15M`，`29.5M tok`，`2400` 步，强制 `streaming=True, M=256`）+ 多模板 Passkey

![收敛版 WikiText-103 与 Passkey 零样本外推](assets/fig2_v02_wt103_passkey.png)

| 架构 | 2400 步实训吞吐 | `Val PPL@512` ↓ | `Val PPL@1024` ↓ | 见过 4 模板 Passkey `512 / 1k / 2k / 4k` | **未见过 2 模板** Passkey `512 / 1k / 2k / 4k` | `T=32K` 状态显存 *(`B=2`)*† |
|---|---:|---:|---:|---|---|---:|
| `transformer_rope` *(`StaticKVCache`, $O(T)$)* | `57.0k/s` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` |
| `gdn_fla_hybrid` *($O(1)$)* | `46.6k/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` |
| `tri_memory_v2_no_scratch` *($O(T^2)$, 2-sys)* | `43.1k/s` | `61.73 ± 0.06` | `55.74 ± 0.29` | `100.0 / 100.0 / 100.0 / 99.0%` | `87.0 / 81.2 / 76.0 / 65.6%` | `39.3 MiB` |
| `dual_memory_otm` *($O(T)$, 全 $\gamma=1$)* | `36.7k/s` | `61.86 ± 1.04` | `55.69 ± 1.44` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | `38.55 MiB` *(C=32)* |
| `dual_memory_otm_decay` *($O(T)$, 修复后 WD)* | `35.6k/s` | `61.86 ± 0.91` | `55.55 ± 1.33` | `100.0 / 100.0 / 84.4 / 60.4%` | `87.5 / 81.2 / 62.5 / 37.5%` | `38.55 MiB` *(C=32)* |
| **`dual_memory_otm_anchored`** *($O(T)$, 25% 归档)* | `35.7k/s` | **`61.63 ± 0.70`** | **`55.32 ± 0.52`** | **`100.0 / 100.0 / 100.0 / 95.8%`** | `82.3 / 83.9 / 70.8 / 50.0%` | **`38.55 MiB`** *(C=32)* |

*\*注：`gdn_fla_hybrid` 的 `46.6k/s` 为 `s=123, 777` 稳态实训吞吐（含 `s=42` 首次 `fla` autotune 的 3 种子均值为 `41.1k/s`）。†前 4 行 `T=32K` 状态显存来自 `public_vram_speed_v2_static_kv_profile.json`（`C=64`）；后 3 行 `38.55 MiB` 来自对应 Phase 5/6 JSON（`C=32`）。*

#### 3. 原生 `T=2048`（`8×` 压缩）5 臂 WikiText-103 + Passkey `2K..8K`（`B=6×2=12`, `1200` 步 = `29.5M tok`, 3 种子）

| 架构 | 实训吞吐 | `Val PPL@2048` ↓ | `Val PPL@4096` ↓ | 见过模板 `2K / 4K / 8K (32×M)` | 未见模板 `2K / 4K / 8K` |
|---|---:|---:|---:|---|---|
| `transformer_rope` *($O(T^2)$)* | `50.5k/s` | **`71.57 ± 0.97`** | `68.52 ± 1.10` | `33.3 / 20.8 / 0.0%` | `22.2 / 5.6 / 0.0%` |
| `transformer_swa` *($O(T)$)* | `50.3k/s` | `73.51 ± 0.21` | `68.31 ± 0.46` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `gdn_fla_hybrid` *($O(T)$)* | `44.5k/s` | `72.45 ± 0.77` | **`67.39 ± 0.97`** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` |
| `dual_memory_otm_decay` *($O(T)$)* | `32.0k/s` | `74.46 ± 0.56` | `69.47 ± 0.54` | `66.7 / 63.9 / 51.4%` | `16.7 / 16.7 / 2.8%` |
| **`dual_memory_otm_anchored`** *($O(T)$)* | `32.0k/s` | `73.29 ± 1.75` | `68.25 ± 1.54` | **`69.4 / 44.4 / 31.9%`** | **`41.7 / 26.4 / 19.4%`** |

#### 4. 严格同配 `L=4, kv=32` 强制淘汰与零 `0`-Filler 捷径 MQAR / Overwrite（3 种子，`V=1024`）

| 架构 | **标准 MQAR (`M=96`)** `ID / 4× / 16×` | **标准 MQAR (`M=32`)** `ID / 4× / 16×` | **硬 `random_filler=True` MQAR** `ID / 4× / 16×` | **硬 `random_filler=True` Overwrite (`T=256`)** `ID / 4× (stale)` |
|---|---|---|---|---|
| `transformer_rope` *(同配 `L=4, kv=32`)* | `99.7 / 51.1 / 10.0%` | — | `99.1 / 60.3 / 12.5%` | `45.5 / 4.7%` (`26.8%`) |
| `gdn_fla_hybrid` | `57.0 / 38.9 / 28.1%` | — | `30.3 / 6.3 / 1.5%` | `0.1 / 0.1%` |
| `tri_memory` *(V1)* | `99.6 / 99.4 / 80.0%` | `57.7 / 41.0 / 31.1%` | `98.0 / 46.3 / 18.9%` | **`67.8`** / `21.7%` (`3.5%`) *(M=24: `18.1 / 5.7%`)* |
| `tri_memory_v2` *(3-sys + $O(T^2)$ STE)* | **`99.6 / 95.2 / 92.0%`** | **`99.2 / 93.4 / 81.1%`** | **`99.3 / 86.6 / 43.6%`** *(M=32: **`92.5 / 67.2 / 36.3%`**)* | 课程 `0.35`: `64.7` / **`40.5%`** (`9.5%`) *(M=24: **`27.3 / 14.5%`**)* |
| `dual_memory_otm*` *(2-sys + 硬 Top-$M$)* | — | — | `100.0 / 38.9 / 15.7%` *(M=32: `16.5 / 7.6 / 3.5%`)* | `0.12–0.15 / 0.11%` *(稀疏梯度鞍点卡死)* |

- **Phase 6 核心结论与诚实边界**：(1) **全模型端到端 $O(T)$ 已打通**：`swa_ops.py` + `compact_ops.py` 让 18M 整机横跨 `T=512 → 8192` 峰值显存仅增 `+6.0 MiB`；(2) **锚定多尺度衰减 `dual_memory_otm_anchored` 坐实帕累托优势**：在收敛版 WT103 `T=512` 上拿到修复后 $O(1)$ 最佳且最稳 PPL（`61.63±0.70 / 55.32±0.52`，3/3 种子胜 `gdn_fla_hybrid` `-3.42/-4.25` 且 `@1024` 3/3 胜 `RoPE` `-1.11`），同时守住 `Passkey@4096 = 95.8 ± 7.2%`（比无锚定 `decay` 高 `+35.4pp`、方差缩 `6×`）；(3) **诚实边界**：① 原生 `T=2048`（`1200` 步欠收敛 + `8×` 重压缩）下 `gdn_fla_hybrid` 在背景 PPL 上仍小胜 `0.84–0.86 PPL` 且快 `1.39×`（但 Passkey `2K..8K` 全 `0.0%`，而 `anchored/decay` 达 `69.4% / 51.4%@8K`）；② 极稀疏（`<4%`）硬 Overwrite 下无 STE 硬 Top-$M$ 停在 `0.1%`；③ 下一步进入 **`125M × 2.5B` FineWeb-Edu（A100 等 Token + 等挂钟算力）+ RULER / BABILong** 正式规模验证。

*(编年报告：Phase 2 [`docs/15`](docs/15_fair_audit_and_public_benchmarks.md) · V2 理论 [`docs/16`](docs/16_trimemory_theory_and_overflow_distillation.md) · Phase 3 [`docs/17`](docs/17_trimemory_v2_audit_and_results.md) · Phase 4 [`docs/18`](docs/18_triton_zero_quad_vram_synergy_and_curriculum.md) · Phase 5 [`docs/19`](docs/19_otm_compact_episodic_memory.md) · **Phase 6 端到端 $O(T)$ 与锚定衰减 [`docs/20`](docs/20_flash_swa_and_anchored_decay.md)** · **English Tech Note [`v0.2.0`](docs/TECHNICAL_REPORT_V0.2.md)**。)*

---

## 快速开始与一键复现

### 安装与测试

```bash
uv sync
uv run pytest -q
```

运行真实文本基准或重绘图表时安装对应可选依赖：

```bash
uv sync --extra bench --extra viz
# CUDA Linux 下可选安装官方 Gated DeltaNet 基线：
# uv pip install flash-linear-attention
```

### 5 行代码上手（独立调用 Triton 算子与整模型）

```python
import torch
from ruleshift.public_bench import PublicModelConfig, build_public_model
from ruleshift.public_bench.swa_ops import fused_sliding_window_attn

# 1. 独立调用 O(T * W * D) Flash 滑动窗口注意力（CUDA 走 Triton，CPU 自动精确回退）
q = k = v = torch.randn(1, 4, 1024, 64)
out = fused_sliding_window_attn(q, k, v, window_size=64)

# 2. 构建端到端 O(T) dual_memory_otm_anchored 并验证并行/流式位级一致
cfg = PublicModelConfig(
    vocab_size=1024, d_model=256, n_layers=4, n_heads=4,
    window_size=64, chunk_size=32, epi_bank_size=64,
)
model = build_public_model("dual_memory_otm_anchored", cfg).eval()
tokens = torch.randint(0, 1024, (1, 128))
with torch.no_grad():
    diff = float((model(tokens) - model.forward_streaming(tokens)).abs().max())
    print("parallel vs streaming max diff:", diff)
```

### 一键复现 Phase 6 实验与图表

```bash
# 1. CUDA 8 梯度与 SWA 数值对齐 + T=512..16384 整机 O(T) 扩展律
uv run python scripts/run_otm_scaling_bench.py \
  --out results/public_bench/public_phase6_swa_otm_scaling.json

# 2. 收敛版 WikiText-103 T=512（3 种子，2400 步 + 多模板 Passkey 512..4096）
uv run --extra bench python scripts/run_public_text_lm.py \
  --models dual_memory_otm_decay,dual_memory_otm_anchored \
  --d-model 256 --n-layers 6 --n-heads 4 --seq-len 512 --batch-size 24 \
  --steps 2400 --lr 1.2e-3 --passkey-sft-steps 600 --multi-template-passkey \
  --seeds 42,123,777 --out results/public_bench/public_wikitext103_p6_fixed_t512_3seed.json

# 3. 原生 T=2048（8× 压缩）5 臂对决（3 种子）
uv run --extra bench python scripts/run_public_text_lm.py \
  --models transformer_rope,transformer_swa,gdn_fla_hybrid,dual_memory_otm_decay,dual_memory_otm_anchored \
  --d-model 256 --n-layers 6 --n-heads 4 --seq-len 2048 --batch-size 6 --grad-accum 2 \
  --steps 1200 --lr 1.5e-3 --passkey-sft-steps 600 --multi-template-passkey \
  --passkey-lengths 2048,4096,8192 --seeds 42,123,777 \
  --out results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json

# 4. 直接由原始 JSON 重绘全部 v0.2.0 图表
uv run --extra viz python scripts/plot_v02_figures.py
```

---

## 仓库结构

- [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md)：Phase 1 全仓代码/数据审计明细与 Phase 2–6 实验规范
- [`LINEAGE.md`](LINEAGE.md)：去夸大化的架构演进与证伪记录（`Gen 0 → Phase 6`）
- [`src/ruleshift/public_bench/`](src/ruleshift/public_bench/)：核心端到端 $O(T)$ 算子（`compact_ops.py`、`swa_ops.py`、`triton_ops.py`）、架构模型与公开基准（MQAR / Overwrite / WikiText-103 + Passkey）
- [`src/ruleshift/stream/`](src/ruleshift/stream/)：纯 Token 流 `TriMemoryTransformer`（`A10`）及修复后的公平基线（`M0-Full / M0-NoPE / M1-GDN / M2-Titans`）
- [`src/ruleshift/models/`](src/ruleshift/models/)、[`domains/`](src/ruleshift/domains/)、[`baselines/`](src/ruleshift/baselines/)：Phase 1 合成沙盒（Domain 1–4，历史归档）
- [`src/ruleshift/sts2/`](src/ruleshift/sts2/) 与 [`rust/a10_rs_vec/`](rust/a10_rs_vec/)：Phase 1 Domain 6 真实 STS2 可选研究接口与 Rust/Triton 引擎（`A12-LWM` / `A12-TCR` 已按审计结论暂停归档）
- [`docs/`](docs/README.md)、[`assets/`](assets/) 与 [`results/`](results/)：技术报告、编年文档索引、复现图表与全部原始 JSON 数据归档

---

<details>
<summary><strong>Phase 1 历史探索归档（Domain 1–6，含审计警示 — 点击展开）</strong></summary>

> **重要说明**：以下为 Phase 1（2026-12-23 至 12-25）的原始探索记录，**不可作为“超越 Transformer / PPO / GDN / Titans”的严谨结论**；每一项的已知混杂项、基线劣势与统计局限均已在 [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md) 逐条列明。保留这些记录与原始 JSON 是为了维持完整可追溯的科研日志。

### 历史 Domain 1–4（合成沙盒：`RuleShift-Card / Grid / Seq / Scale`）

- 报告：[01](docs/01_baseline_diagnosis.md) · [02](docs/02_cdv_net_breakthrough.md) · [03](docs/03_latent_cdv_generalization.md) · [04](docs/04_cross_domain_dual_fast.md) · [05](docs/05_a5_gated_triple_fast.md) · [06](docs/06_a6_entity_triple_fast.md) · [07](docs/07_domain3_symbolic_seq.md) · [08](docs/08_a7_equivariant_entity_world_model.md) · [09](docs/09_a8_unified_equivariant_slot_cdv.md) · [10](docs/10_a9_scalable_delta_world_transformer.md)
- **关键审计警示**：
  - `B0–B4` 为无规划纯 on-policy PPO，且受 `update_every=4` 与每 10 局清空 buffer 冲突静默丢失 20% 预训练局；`A1–A9` 拥有跨世界 off-policy replay、密集监督与 1–3 步搜索。
  - Domain 1 `sample_procedural_world` 与 4 个测试世界存在规则族泄漏；Exam 2 “零遗忘”在评测前显式 `reset_fast_state()`（同义反复）；Exam 4 标称 50% 噪声实际概率为 `0.25 * 0.5 = 12.5%`。
  - Domain 4 `A9` 缩放同步拉大了 `slot_dim (8→48)` 与 `kv_capacity_ent (384→1536)`，缺少固定 KV 容量的对照，不能归因为慢参数缩放定律。

### 历史 Domain 5（自建纯 Token 流：`RuleShift-Stream`）

- 报告：[11](docs/11_a10_pure_token_tri_memory_transformer.md)
- **关键审计警示**：
  - 原基准使用 4 个 100% 不相交的 Token ID 频段；`S5` 噪声因 `corrupt_flags` 逻辑实为 `20.15%`（非 `30%`）；`A10` 情景库 `768/1024` 大于 `S3@4096` 全部 ~549 个输出 token，未触发淘汰。
  - 原 `M0-Full` 因 `--aux-lm-weight=0.0`（93% token 无梯度）、`std=1.0` 绑定嵌入初始化和无缩放 RoPE 严重受限；原 `M1-GDN` 被削弱为 32-token 块均值门控；原 `M2-Titans` 因 `/ 32` 梯度缩放失效。
  - `A10-Full` 在 `1.2M → 16.1M → 59.4M` 上综合分为 `82.5% → 74.9% → 81.7%`，未呈正向缩放，且 `S1` 组合项停在随机水平。
  - **处置**：已在 `src/ruleshift/stream/` 修复全部基线与 `S5` 噪声代码缺陷并纳入单测；GPU 3 种子评测已整体转向零词表分段的公认公开基准（见 [`docs/15_fair_audit_and_public_benchmarks.md`](docs/15_fair_audit_and_public_benchmarks.md)）。

### 历史 Domain 6（真实 STS2 `sts2_rs v0.111.0`，单种子 `20M` 实测）

- 报告：[12](docs/12_domain6_sts2_4arm_2m.md) · [13](docs/13_domain6_sts2_a10_20m_l3_engine.md) · [14](docs/14_domain6_sts2_nextgen_6arm_20m.md) · 原始数据：[`results/domain6_sts2/`](results/domain6_sts2/)
- **实测数字（单训练种子 `seed=42`，200 相同 DEV 种子评测，全员远未收敛，胜率 `0.0%–1.0%`）**：

| 架构 | 参数量 | `@20M` WR / Act1 / Act2 | `@20M` Mean Floor | `EMA0.999` Mean Floor | `14M–20M` 均值 | 审计备注 |
|---|---:|---|---:|---:|---:|---|
| `LV6-1M` *(静态基线)* | `1.069M` | `0.5% / 66.5% / 11.0%` | `25.73` | — | **`26.02`** | 仅 5 维 `0.03` aux；16M/18M 胜 `A11`；L4 `6,121 dec/s` |
| `A11-1M` *(23 维物理/WM)* | `1.075M` | `1.0% / 72.5% / 17.0%` | `27.57` | `26.77` (`-0.80`) | `25.96` | 规划权重缩至 `0.00238`（关规划反升至 `27.72`）；含未控制的 23 维物理 + PRIV V-distill 监督 |
| `A10-1M` *(三元记忆)* | `1.062M` | `1.0% / 75.5% / 14.5%` | `27.09` | — | — | Sys3 消融 `+0.17±0.35 (z=+0.49)` 为噪声；与 `GDN` 存在 `B=64` 热身混杂 |
| `RCOT_A11-1M` | `1.079M` | `R=1: 0.5% / 73.0% / 13.0%` | `R=1: 26.41` (`R=2: 24.88`) | `25.80` | — | `R=2..6` 退化至 `22.66`（证伪无约束共享循环） |
| `RCOT-1M` | `1.073M` | `0.0% / 64.0% / 3.5%` | `24.61` | — | — | `R=1..6` 平坦不动点 |
| `GDN-1M` | `1.062M` | `0.0% / 48.5% / 4.5%` | `21.55` | — | — | 20M 长程显著落后于 `LV6`（`-4.18` 层） |
| `A12-LWM` / `A12-TCR` | — | *未运行* | — | — | — | **已暂停归档**（强绑定 STS2 规则，先回到通用公开基准验证原语） |

可选运行 Domain 6 的外部 `sts2_rs` 集成测试（仅当本机同级存在 `spire-mentor/sts2-pycli` 时启用）：

```bash
STS2_GAME_VERSION=v0.111.0 PYTHONPATH=/path/to/spire-mentor/sts2-pycli/python:src \
  uv run --no-sync pytest tests/sts2 -q
```

</details>

---

## 开源协议、版权声明与引用（License, Notices & Citation）

- **开源协议**：本项目源代码采用 [**Apache License 2.0**](LICENSE) 开源协议；第三方开源依赖归属（含可选外部集成依赖 `spire-mentor` 的 MIT 版权声明）、公开数据集授权（WikiText-103 `CC BY-SA 3.0`、FineWeb-Edu `ODC-By 1.0`、Zoology MQAR `Apache-2.0`）以及完整的免责条款详见 [**`NOTICE`**](NOTICE)。
- **游戏 IP 免责声明**：Phase 1 历史归档中的 `src/ruleshift/sts2/` 仅包含面向外部引擎的可选研究接口。*Slay the Spire* 与 *Slay the Spire 2* 是 Mega Crit Games, LLC 的注册商标；本项目为独立学术研究仓库，与 Mega Crit Games 无隶属或背书关系，且**不包含任何游戏资产、二进制程序集或反编译代码**。
- **研究流程透明披露**：本仓库的代码实现、Triton 算子工程、自动化多轮审计与实验编排均在作者指导与复核下借助 AI 编程代理协同完成；所有公开汇报的数值均由独立脚本直接从 [`results/`](results/) 中的原始 JSON 提取并经多轮外部审计核验。
- **引用（Citation）**：仓库根目录已提供标准 [**`CITATION.cff`**](CITATION.cff)（GitHub 支持一键引用），或使用以下 BibTeX：

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {nextgen-arch-lab: End-to-End O(T) Bounded Content-Overwrite Episodic Memory with Anchored Multi-Timescale Decay},
  author       = {mudaoYLW},
  year         = {2026},
  version      = {0.2.0},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```
