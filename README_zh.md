# nextgen-arch-lab *(原 `ruleshift-lab`)*

[![CI](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mudaoYLW/nextgen-arch-lab/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tech Report](https://img.shields.io/badge/Tech_Report-v1.0.0-10B981.svg)](docs/TECHNICAL_REPORT_V1.0.md)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](pyproject.toml)

[English](README.md) | **简体中文** · [**技术报告 `v1.0.0` (English)**](docs/TECHNICAL_REPORT_V1.0.md) · [文档总索引](docs/README.md) · [架构演进与证伪账](LINEAGE.md) · [审计与重置记录](AUDIT_AND_RESET.md)

---

**面向下一代亚二次方（训练 $O(T)$ / 推理 $O(1)$ 状态）记忆与推理架构的开放实验仓：严格参数对齐、自研可复用 Triton 算子栈、原始 JSON 全量公开、不隐藏负结果。**

---

## 15 秒读懂本仓库（做完了什么 · 结论是什么 · 正在做什么）

仓库内全部代码与实验严格划分为**三个清晰阶段**，互不混淆：

| 阶段 | 状态与位置 | 核心研究问题 | 核心结论 / 交付物 |
|---|---|---|---|
| **阶段 0 · Phase 1** *（早期探索）* | **已审计归档**（[`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md)、`docs/01..14`） | 合成规则突变沙盒与 STS2 RL 原型（`A1–A12`） | 经逐行代码审计后主动冻结归档，**不作为严格基线结论引用**。 |
| **阶段 1 · Phase A** *（有界情景 KV）* | **已完成并发布 — `main` 分支 `v1.0.0`**（[**`TECHNICAL_REPORT_V1.0.md`**](docs/TECHNICAL_REPORT_V1.0.md)） | 端到端 $O(T)$ **有界内容覆写情景 KV**（`dual_memory_otm_anchored`）从 `18M` 放大到 `130.7M × 2.0B` 后，能否匹敌或超越 `RoPE + YaRN` 与官方 `fla` Gated DeltaNet（`gdn_fla_hybrid`）？ | **`v1.0.0` 正式收官**：交付可复用 A100 Triton 算子（`40.1×` Flash SWA、`16.1×` 情景 OTM）；**双 $O(1)$ 混合架构在 FineWeb-Edu `2K..16K` PPL 全面击败 `RoPE + YaRN`（省 `5.0–5.5×` 显存）**；发现**决定性 `18M → 130.7M` 规模反转**——充分训练后闭环 `gdn_fla_hybrid` 在真自回归 RULER 上反杀开环情景 KV（`67.2%` vs `9.4%@16K`）。 |
| **阶段 2 · Phase B / Phase 8** *（当前主攻）* | **探索进行中 — [`feat/phase8-explore`](https://github.com/mudaoYLW/nextgen-arch-lab/tree/feat/phase8-explore) 分支** | 承接 Phase A 证伪结论，转向**闭环惊奇度/预测误差快慢记忆（Track A）**与**压缩映射测试时推理深度（Track B）** | 在 `src/ruleshift/phase8/` 推进理论优先证伪与小规模门控验证，成熟后并回 `main`。 |

```mermaid
flowchart LR
    S0["阶段 0 · Phase 1<br/>早期沙盒与 STS2 原型<br/>(已逐行审计归档)"]
    S1["阶段 1 · Phase A (main 分支 v1.0.0)<br/>端到端 O(T) 情景 KV vs GDN vs RoPE<br/>18M (3 种子) → 130.7M × 2.0B A100<br/>✅ Triton O(T) 算子 + FineWeb PPL 胜出<br/>🔄 18M→130.7M 真自回归 RULER 规模反转"]
    S2["阶段 2 · Phase B / Phase 8<br/>(进行中: feat/phase8-explore)<br/>闭环惊奇度快慢记忆 (Track A)<br/>与测试时推理深度 (Track B)"]
    S0 --> S1 --> S2
```

---

## `v1.0.0` 核心成果（Phase A 终局）

> **100% 原始 JSON 溯源**：下方全部数字与高清图表均由 [`scripts/plot_v10_figures.py`](scripts/plot_v10_figures.py) 直接从 [`results/public_bench/`](results/public_bench/) 中的原始 JSON 自动生成。完整英文论文级技术报告见 [**`docs/TECHNICAL_REPORT_V1.0.md`**](docs/TECHNICAL_REPORT_V1.0.md)（细节原始对账见 [`docs/21_125m_fineweb_and_ruler.md`](docs/21_125m_fineweb_and_ruler.md)）。

### 1. 可独立复用的 A100 端到端 $O(T)$ Triton 算子栈（`40.14×` SWA · `16.10×` 情景 OTM）

![A100 端到端 O(T) Triton 算子扩展律](assets/fig1_v10_a100_scaling.png)

- **[`swa_ops.py`](src/ruleshift/public_bench/swa_ops.py)** — 零 `[T, T]` 掩码、零原子加的 3-Kernel Triton Flash 滑动窗口注意力（Ampere `64×64` 分块）：`T=16384` 时比 PyTorch 掩码 SDPA 快 **`40.14×`**（`1.47` vs `59.00 ms`）、激活显存低 **`10.73×`**（恒定 `264.8 MiB` vs `2,840.9 MiB`）。
- **[`compact_ops.py`](src/ruleshift/public_bench/compact_ops.py)** — 零 Python 循环的 5-Kernel 指针间接 $O(T \cdot M \cdot D)$ 内容覆写情景记忆引擎（`opt_v3`）：`T=8192` 快 **`16.10×`**（`15.23` vs `245.19 ms`），单层激活显存锁死 **`722.9 MiB`**，8 路反传 IEEE FP32 误差 `<= 3.24e-5`，重度淘汰并行/流式一致误差仅 **`1.19e-6`**；130.7M Eager 整机在 `T=8192` 反超全注意力 `RoPE`（`75.0k` vs `74.7k tok/s`，`2K→8K ΔVRAM = +18.3 MiB`）。

### 2. `130.7M × 2.0B` FineWeb-Edu 严格三臂对决与 `18M → 130.7M` 规模反转

![18M 到 130.7M 决定性规模反转](assets/fig3_v10_scale_reversal_ruler.png)

三套架构严格对齐非嵌入参数量（偏差 `<= 0.18%`，`~130.7M` 总参 / `~92.1M` 非嵌入，`d_model=768, L=12, H=12, W=128, M=512`），在 `NVIDIA A100-SXM4-40GB` 上以完全相同的 `torch.compile` + 编译分块 CE 训满 `2.0B` 无重叠 FineWeb-Edu token（`7,630 × 262,144`，`seed=42`），并以真 2 步自回归解码评测未见实体与模板 RULER（[`public_125m_fineweb_ruler.json`](results/public_bench/public_125m_fineweb_ruler.json)）：

| 架构（`~130.7M`, `seed=42`） | A100 实训吞吐 | FineWeb 流式 PPL `2K / 4K / 8K / 16K` ↓ | `32K` 增量显存 (`B=1`) | 真 2 步自回归 RULER 宏均值 `2K / 4K / 8K / 16K` ↑ | Post-SFT `PPL@2K` ↓ |
|---|---:|---|---:|---|---:|
| **`gdn_fla_hybrid`** *($O(1)$)* | `138.83k tok/s` | **`22.92 / 22.65 / 22.51 / 22.45`** | **`258.2 MiB`** | **`65.6% / 72.7% / 67.2% / 67.2%`** | `25.78` (`+2.87`) |
| `dual_memory_otm_anchored` *($O(1)$)* | `121.85k tok/s` | `23.17 / 22.76 / 22.65 / 22.70` | `282.6 MiB` | `38.3% / 43.8% / 29.7% / 9.4%` | **`24.64`** (`+1.47`) |
| `transformer_rope` *(Native, $O(T)$)* | **`143.98k tok/s`** | `23.30 / 24.17 / 27.70 / 45.44` | `1,412.8 MiB` | `44.5% / 41.4% / 10.2% / 0.0%` | `24.96` (`+1.65`) |
| `transformer_rope` *(+ YaRN, $O(T)$)* | `143.98k tok/s` | `23.30 / 22.91 / 23.36 / 24.38` | `1,412.8 MiB` | `44.5% / 51.6% / 50.8% / 42.2%` | `24.96` |

**三项核心科学结论：**
1. **语言建模双双击败全注意力**：两个 $O(1)$ 混合架构在 `2K..16K` 全长度 FineWeb-Edu PPL 上均优于 `transformer_rope` **以及 `transformer_rope + YaRN`**，同时将 `32K` 流式增量显存压缩 **`5.0×–5.5×`**。
2. **决定性 `18M → 130.7M` 规模反转（证伪开环情景 KV 替代闭环快权重）**：在欠训练 `18M` WT103（3 种子）上 `dual_memory_otm_anchored` 达 `95.8%@4K` 而 `gdn_fla_hybrid` 为 `0%`；但放大到 `130.7M × 2.0B` 后排名彻底反转——在单序列 `1–6` 事实（远低于头秩 `d_head=64`）区间，GDN 的 4-tap `ShortConv1d` + 闭环 Delta Rule（$S_t = g_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^\top k_t)$）以 `67.2%@16K`（`mv_niah=87.5%`，旧值污染 `0.0%`）大幅击败 `RoPE + YaRN` 与开环 `dual_memory_otm_anchored`（后者受单 token 开环写门控 + 硬 Top-$M$ 淘汰限制，在 `16K` 跌至 `9.4%`）。
3. **非参数槽位保留的真实价值**：零重训 Iso-State 扫描（`M=32→512`）单调提升 `RULER@4K`（`14.1%→48.4%`）并降低 `PPL@4K`（`25.56→23.54`），且非参数情景记忆使 Post-SFT 语言建模遗忘减半（`+1.47` vs `+2.87` PPL）、分块流式推理快 `+11.8%`（`1,390` vs `1,243 tok/s`）。完整预训练曲线（`fig2`）、Iso-State 与多尺度衰减热力图（`fig4`）及方法学局限见 [**`TECHNICAL_REPORT_V1.0.md`**](docs/TECHNICAL_REPORT_V1.0.md)。

<details>
<summary><strong>Phase 6 基础阶段汇总（18M 3 种子 WikiText-103 与 T4 扩展律 — 点击展开）</strong></summary>

在 `18M`（`~5.15M` 非嵌入，`29.5M` WikiText-103 token，3 种子 `42, 123, 777`，严格 `streaming=True, M=256`）上：
- **`dual_memory_otm_anchored`**：`Val PPL@512 = 61.63 ± 0.70`，`Val PPL@1024 = 55.32 ± 0.52`，Passkey Seen `512..4K = 100 / 100 / 100 / 95.8%`，`T=32K` 状态显存 `38.55 MiB`，T4 整机 `T=512→8192` 峰值显存增量仅 `+6.0 MiB`。
- **`gdn_fla_hybrid`**：`Val PPL@512 = 65.05 ± 0.42`，`Val PPL@1024 = 59.57 ± 0.71`，Passkey `0.0%`。
- **`transformer_rope`**：`Val PPL@512 = 60.64 ± 1.47`，`Val PPL@1024 = 56.43 ± 1.83`，Passkey `100 / 85.4 / 19.8 / 0.0%`，`T=32K` 状态显存 `608.9 MiB`。
- 完整 18M 分表（`T=512`、原生 `T=2048`、MQAR/Overwrite 与 4D 标量 `weight_decay` 修复因果证明）详见 [`docs/TECHNICAL_REPORT_V0.2.md`](docs/TECHNICAL_REPORT_V0.2.md) 与 [`docs/20_flash_swa_and_anchored_decay.md`](docs/20_flash_swa_and_anchored_decay.md)。

</details>

---

## 快速开始与一键复现

### 安装与单测验证（`70/70` 全部通过）

```bash
uv sync
uv run pytest -q
# 运行文本基准或重绘高清图表时安装可选依赖：
uv sync --extra bench --extra viz
```

### 5 行代码独立调用 $O(T)$ Triton 算子与整模型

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

### 一键复现 `v1.0.0` 实验与 4 张核心图表

```bash
# 直接由原始 JSON 重绘全部 4 张 v1.0.0 论文级图表
uv run --extra viz python scripts/plot_v10_figures.py

# A100 O(T) 数值对齐与 130.7M 扩展律基准
uv run python scripts/run_otm_scaling_bench.py --scale 125m \
  --out results/public_bench/public_a100_125m_scaling.json

# 完整 130.7M × 2.0B FineWeb-Edu + 真自回归 RULER (2K..16K) + Iso-State 扫描
uv run --extra bench python scripts/run_125m_fineweb.py \
  --models dual_memory_otm_anchored,gdn_fla_hybrid,transformer_rope \
  --steps 7630 --batch-size 16 --grad-accum 8 --seq-len 2048 \
  --out results/public_bench/public_125m_fineweb_ruler.json
```

---

## 清晰目录导航（按生命周期分层）

```text
├── docs/TECHNICAL_REPORT_V1.0.md   ★ 首选阅读：Phase A (v1.0.0) 完整统一技术报告
├── docs/README.md                  # 文档总索引（v1.0.0 终局 -> Phase 2–7 编年 -> Phase 1 归档）
├── LINEAGE.md                      # 去夸大化架构演进与证伪明细账（Gen 0 -> Phase 7）
├── AUDIT_AND_RESET.md              # Phase 1 全仓代码/数据审计明细与方法论重置
│
├── [已完成发布 · Phase A v1.0.0]
│   ├── src/ruleshift/public_bench/ # 核心 Triton 算子 (swa_ops.py, compact_ops.py)、模型、FineWeb、RULER
│   ├── src/ruleshift/stream/       # 纯 Token 流式层、StaticKVCache 与修复后的公平基线
│   ├── scripts/                    # 详见 scripts/README.md（清晰区分 v1.0.0 活跃脚本与 Phase 1 归档）
│   ├── tests/                      # 70 项单元测试（8 路有限差分、严格因果、流式一致、真自回归 RULER、WD）
│   ├── results/public_bench/       # 支撑 v1.0.0 全部表格与图表的原始 JSON 日志
│   └── assets/                     # 论文级复现图表（fig1..4_v10_*.png 与 v0.2.0 历史快照）
│
├── [正在推进 · Phase B / Phase 8]
│   └── 分支 feat/phase8-explore    # 闭环惊奇度快慢记忆 (Track A) 与测试时推理深度 (Track B)
│
└── [历史归档 · Phase 1 早期探索（已审计，切勿引用为 SOTA）]
    ├── src/ruleshift/{models,domains,baselines,sts2}/
    ├── rust/a10_rs_vec/            # 可选 Phase 1 STS2 Rust 向量环境
    └── results/domain6_sts2/       # 单种子 STS2 历史日志
```

<details>
<summary><strong>Phase 1 历史归档声明（Domain 1–6 — 点击展开）</strong></summary>

早期探索源码与日志（`src/ruleshift/{models,domains,baselines,sts2}/`、`rust/a10_rs_vec/`、`docs/01..14`、`results/domain6_sts2/`）按原路径完整保留，以确保 [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md) 中全部审计引用均可追溯，**不可作为“超越 Transformer / PPO / GDN / Titans”的严谨结论引用**。可选运行本地 STS2 集成测试（仅当同级存在外部 `spire-mentor/sts2-pycli` 时启用）：
```bash
STS2_GAME_VERSION=v0.111.0 PYTHONPATH=/path/to/spire-mentor/sts2-pycli/python:src \
  uv run --no-sync pytest tests/sts2 -q
```

</details>

---

## 开源协议、版权声明与引用（License, Notices & Citation）

- **开源协议**：本项目源代码采用 [**Apache License 2.0**](LICENSE) 协议；第三方依赖归属、公开数据集授权（FineWeb-Edu `ODC-By 1.0`、WikiText-103 `CC BY-SA 3.0`、Zoology MQAR `Apache-2.0`）及免责声明详见 [**`NOTICE`**](NOTICE)。
- **游戏 IP 免责声明**：Phase 1 历史归档中的 `src/ruleshift/sts2/` 仅包含面向外部引擎的可选研究接口。*Slay the Spire* 与 *Slay the Spire 2* 是 Mega Crit Games, LLC 的注册商标；本项目为独立学术研究仓库，与 Mega Crit Games 无隶属或背书关系，且**不包含任何游戏资产、二进制程序集或反编译代码**。
- **研究流程透明披露**：本仓库的代码实现、Triton 算子工程、自动化多轮审计与实验编排均在作者指导与复核下借助 AI 编程代理协同完成；所有公开汇报的数值均由独立脚本直接从 [`results/`](results/) 中的原始 JSON 提取并经多轮外部审计核验。
- **引用（Citation）**：仓库根目录已提供标准 [**`CITATION.cff`**](CITATION.cff)（GitHub 支持一键引用），或使用以下 BibTeX：

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {When Bounded Episodic KV Reverses Against Delta-Rule Fast Weights: End-to-End O(T) Triton Systems and Scaling Dynamics from 18M to 130.7M},
  author       = {mudaoYLW},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```
