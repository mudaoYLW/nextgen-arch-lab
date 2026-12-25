# nextgen-arch-lab *(原 `ruleshift-lab`)*

> **序列记忆与通用架构实验仓**：在严格控制变量、多随机种子与公认公开基准下，检验 **三元记忆序列层（`TriMemoryFastLayer`：局部窗口注意力 + 逐 Token 门控 Delta 状态 + 有界内容覆写情景 KV）** 与 **标准 Full-Attention Transformer（SDPA/RoPE/NoPE）**、**Sliding-Window Transformer**、**逐 Token Gated DeltaNet（含官方 `fla` 内核对照）** 的真实边界。
>
> **必读声明**：在 2026-12-25 的全仓逐行代码与原始 JSON 审计后，我们识别出 Phase 1（`Domain 1–6`，`docs/01..14`）中存在多处基线不公平、评测混杂与单种子方差问题。所有已核实问题、代码行号与新的科研铁律均已完整公开于 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 当前主线成果：Phase 3（外部审计全量修复 + `TriMemory-V2` 3 种子实测）

在完成 Phase 2 后，我们对全仓做了第二轮外部代码与数据审计，逐条确认并修复了 7 项隐蔽缺陷（统一 `gdn_fla` 初始化并新增 `gdn_fla_hybrid`、`tri_memory_no_epi` 与赢家本体 `@M=32/24` 消融、补齐零 `0`-filler 捷径的 `random_filler=True` 考场、强制 `PPL@512` 走 `streaming=True`、WikiText-103 扩训 `3×` 至充分收敛区、多模板 + 未见措辞 Passkey、删除 V2 推理期死参数 `cons_logit`、编写无原子写 Flash 式 Triton System 3 算子以及修复 `conftest.py` 外部克隆兼容）。完整实测与负结果见 [**`docs/17_trimemory_v2_audit_and_results.md`**](docs/17_trimemory_v2_audit_and_results.md)，全部 3 种子原始数据位于 [`results/public_bench/`](results/public_bench/)。

### 核心 3 种子实测汇总（Tesla T4，FP16，`mean ± std`）

#### 1. 充分收敛版真实英文 WikiText-103（`18M / non_emb≈5.15M`，`29.5M tok`，全长强制 `streaming=True`）+ 多模板 Passkey（600 步 SFT）

| 架构 | 预训练吞吐 | `Val PPL@512` ↓ *(`M=256`)* | `Val PPL@1024` ↓ *(`M=256`)* | 见过 4 模板 Passkey `512 / 1k / 2k / 4k` | **未见过 2 模板** Passkey `512 / 1k / 2k / 4k` | `T=32K` 状态显存 *(`B=2`)* |
|---|---:|---:|---:|---|---|---:|
| `transformer_rope` *($O(T)$)* | `57.0k/s` | **`60.64 ± 1.47`** | **`56.43 ± 1.83`** | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `725.5 MiB`* |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.4 MiB` |
| `gdn_fla_hybrid` *(修复初始化, $O(1)$)* | `46.6k/s` | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `35.9 MiB` |
| **`tri_memory_v2`** *(Triton, $O(1)$)* | `28.5k/s` | **`62.89 ± 1.45`** | **`57.53 ± 1.65`** | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`93.8 / 89.1 / 72.9 / 70.8%`** | **`38.9 MiB`** |

*\*注：最小参考实现每 64 步 `torch.cat` 约使 `RoPE` 显存峰值较静态预分配 KV（`384 MiB` + 激活）高 `~1.8×`，但 `tri_memory_v2` 的 $O(1)$ 常数状态（`38.9 MiB`）在 `32K` 下仍具 `~10×` 以上真实显存优势。*

#### 2. 强制淘汰边界（`M=32 < kv`）与零 `0`-Filler 捷径（`random_filler=True`）MQAR / Overwrite（3 种子，`V=1024`）

| 架构 | **标准 MQAR (`M=96`)** `ID / 4× / 16×` | **标准 MQAR 强制淘汰 (`M=32`)** `ID / 4× / 16×` | **硬 `random_filler=True` MQAR** `ID / 4× / 16×` | **硬 `random_filler=True` Overwrite (`T=256`)** `ID / 4× (stale)` |
|---|---|---|---|---|
| `transformer_rope` | *(见 Phase 2: `100/84.6/25.2%`)* | — | `99.1 / 60.3 / 12.5%` | `45.5 / 4.7%` (`26.8%`) |
| `gdn_fla_hybrid` *(修复初始化)* | `57.0 / 38.9 / 28.1%` | — | `30.3 / 6.3 / 1.5%` | `0.1 / 0.1%` |
| `tri_memory_no_epi` *(V1 去 Sys3)* | `86.4 / 34.2 / 17.4%` | — | `99.0 / 41.3 / 6.4%` | `0.1 / 0.1%` |
| `tri_memory` *(V1)* | `99.6 / 99.4 / 80.0%` | `57.7 / 41.0 / 31.1%` | `98.0 / 46.3 / 18.9%` | **`67.8 / 21.7%`** (`3.5%`) *(M=24: `18.1 / 5.7%`)* |
| **`tri_memory_v2`** *(纯可微 V2)* | **`99.6 / 95.2 / 92.0%`** | **`99.2 / 93.4 / 81.1%`** | **`99.3 / 86.6 / 43.6%`** *(M=32: **`92.5 / 67.2 / 36.3%`**)* | `46.5 / 19.9%` (`21.0%`) *(M=24: `0.2 / 0.1%` — **H2 未通过**)* |

- **已证实的正向证据**：(1) 充分收敛真实英文 WikiText-103（强制 `streaming=True`）上，`tri_memory_v2` 在 3/3 种子均领先修复初始化的 `gdn_fla_hybrid`（`-2.16 / -2.04` PPL）与 `SWA`，且多模板 Passkey 在见过表述 `512..4096`（`16× M`）全达 `100.0 ± 0.0%`、未见新表述 `4096` 仍达 `70.8%`（`RoPE` / `gdn_fla_hybrid` 均为 `0.0%`）；(2) 标准 MQAR 的 `M=32` 淘汰悬崖被纯可微 V2 彻底消除（`31.1% → 81.1%`, `+50.0pp`，无需流式 `@cons` 补丁），零捷径 `random_filler=True` MQAR 上较 V1 提升 `+40.3pp @4× / +24.7pp @16×`；(3) Flash 式 Triton 算子将 System 3 显存削减 `7.40×`、提速 `1.67×`。
- **明确暴露的未解决短板**：(1) 在更难的 `T=256` `random_filler=True` Overwrite 上，从第 0 步开启静态 `60%` 容量丢弃会推迟/阻断相变（`tri_memory_v2@M=24` 停在 `0.2%`，**H2 未通过**，需后续验证预热退火课程）；(2) System 3 训练 FLOPs 仍为 $O(T^2)$ 且 System 2 尚无融合 Triton WY 内核，完整 18M 预训练速度（`28.5k tok/s`）慢于 `gdn_fla_hybrid`（`46.6k`）与 `RoPE`（`57.0k`）；(3) `100M+` 参数与多亿 token 规模缩放尚未验证。

*(前期 Phase 2 初版公开基准见 [`docs/15_fair_audit_and_public_benchmarks.md`](docs/15_fair_audit_and_public_benchmarks.md)，V2 理论与审计修订预注册见 [`docs/16_trimemory_theory_and_overflow_distillation.md`](docs/16_trimemory_theory_and_overflow_distillation.md)。)*

---

## 快速开始

使用 [`uv`](https://docs.astral.sh/uv/) 同步环境并运行无外部依赖的本地测试套件：

```bash
uv sync
uv run pytest -q
```

可选运行 Phase 1 Domain 6 的真实 `sts2_rs` 集成测试（仅当本机同级存在 `spire-mentor/sts2-pycli` 时启用）：

```bash
STS2_GAME_VERSION=v0.111.0 PYTHONPATH=/path/to/spire-mentor/sts2-pycli/python:src \
  uv run --no-sync pytest tests/sts2 -q
```

---

## 仓库结构

- [`AUDIT_AND_RESET.md`](AUDIT_AND_RESET.md)：Phase 1 全仓代码/数据审计明细与 Phase 2 实验规范
- [`LINEAGE.md`](LINEAGE.md)：去夸大化的架构演进与证伪记录（`Gen 0 → Phase 2`）
- [`src/ruleshift/public_bench/`](src/ruleshift/public_bench/)：Phase 2 公认公开基准（MQAR / Stateful Overwrite / 真实文本 LM PPL + Passkey）与强基线实现
- [`src/ruleshift/stream/`](src/ruleshift/stream/)：纯 Token 流 `TriMemoryTransformer`（`A10`）及修复后的公平基线（`M0-Full / M0-NoPE / M1-GDN / M2-Titans`）
- [`src/ruleshift/models/`](src/ruleshift/models/)、[`domains/`](src/ruleshift/domains/)、[`baselines/`](src/ruleshift/baselines/)：Phase 1 合成沙盒（Domain 1–4，历史归档）
- [`src/ruleshift/sts2/`](src/ruleshift/sts2/) 与 [`rust/a10_rs_vec/`](rust/a10_rs_vec/)：Phase 1 Domain 6 真实 STS2 训练器、Rust Rayon 向量环境、Triton BF16 算子与分桶 CUDA Graph 引擎（`A12-LWM` / `A12-TCR` 已按审计结论暂停归档）
- [`docs/01..14`](docs/) 与 [`results/`](results/)：完整编年历史报告与原始 JSON 数据归档

---

## Phase 1 历史探索归档（Domain 1–6，含审计警示）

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
  - **处置**：已在 `src/ruleshift/stream/` 修复全部基线与 `S5` 噪声代码缺陷并纳入单测；因原基准存在词表分段，GPU 3 种子评测已整体转向零词表分段的公认公开基准（见 [`docs/15_fair_audit_and_public_benchmarks.md`](docs/15_fair_audit_and_public_benchmarks.md)）。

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
