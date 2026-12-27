# nextgen-arch-lab *(原 `ruleshift-lab`)*

> **序列记忆与通用架构实验仓**：在严格控制变量、多随机种子与公认公开基准下，检验 **三元记忆序列层（`TriMemoryFastLayer`：局部窗口注意力 + 逐 Token 门控 Delta 状态 + 有界内容覆写情景 KV）** 与 **标准 Full-Attention Transformer（SDPA/RoPE/NoPE）**、**Sliding-Window Transformer**、**逐 Token Gated DeltaNet（含官方 `fla` 内核对照）** 的真实边界。
>
> **English Technical Note (v0.1.0):** For a concise, self-contained English summary of our $O(T \cdot M \cdot D)$ Triton episodic memory engine, 3-seed benchmarks, and explicit limitations, see [**`docs/TECHNICAL_REPORT_V0.1.md`**](docs/TECHNICAL_REPORT_V0.1.md).
>
> **必读声明**：在 2026-12-25 的全仓逐行代码与原始 JSON 审计后，我们识别出 Phase 1（`Domain 1–6`，`docs/01..14`）中存在多处基线不公平、评测混杂与单种子方差问题。所有已核实问题、代码行号与新的科研铁律均已完整公开于 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 当前主线成果：Phase 5（打穿 $O(T^2)$ 训练墙——指针间接块递推 $O(T \cdot M \cdot D)$ `dual_memory_otm`）

继 Phase 4 奥卡姆剃刀消融发现自然语言上二元 `SWA + 有界内容覆写情景 KV`（`tri_memory_v2_no_scratch`）全面优于三元版后，Phase 5 构建了零 Python 循环 5-Kernel Triton 引擎 [`compact_ops.py`](src/ruleshift/public_bench/compact_ops.py) 与 [`CompactEpisodicV3Layer`](src/ruleshift/public_bench/models.py)（架构名 **`dual_memory_otm`**），将训练复杂度压至严格 **$O(T \cdot M \cdot D)$ FLOPs**、激活显存压至平直 **$O(T \cdot D + (T/C) \cdot M)$**，并实现与 $O(1)$ 流式推理的位级一致（重度淘汰最大误差 **`1.67e-6`**，7 梯度 CUDA 精度 `5.77e-7 ~ 2.81e-5`）。完整报告见 [**`docs/19_otm_compact_episodic_memory.md`**](docs/19_otm_compact_episodic_memory.md)，全部原始 JSON 位于 [`results/public_bench/`](results/public_bench/)。

### 核心 3 种子实测汇总（Tesla T4，FP16，`mean ± std`，100% 原始 JSON 提取）

#### 1. $O(T \cdot M)$ 长度扩展律（Tesla T4，`C=32, M=256`，固定 `B·T = 8,192`）

| 序列长度 `T` (`B`) | 单层旧版 $O(T^2)$ 耗时 / 激活显存 | **单层新版 $O(T \cdot M)$ 耗时 / 激活显存** | 单层提速 | 全 18M 旧版 $O(T^2)$ 吞吐 | **全 18M `dual_memory_otm`** | 全 18M `gdn_fla_hybrid` / `RoPE` |
|---|---:|---:|---:|---:|---:|---:|
| `T=512` (`B=16`) | `26.74 ms` / `135.9 MiB` | **`14.81 ms` / `136.9 MiB`** | `1.81×` | `40.4k/s` | `36.7k/s` | `46.2k/s` / `57.0k/s` |
| `T=1024` (`B=8`) | `34.78 ms` / `154.0 MiB` | **`16.79 ms` / `137.0 MiB`** | `2.07×` | `31.8k/s` | **`32.5k/s`** (`1.02×`) | `44.7k/s` / `53.4k/s` |
| `T=2048` (`B=4`) | `62.39 ms` / `190.4 MiB` | **`17.85 ms` / `137.0 MiB`** | `3.50×` | `22.4k/s` | **`29.4k/s`** (`1.31×`) | `40.2k/s` / `49.3k/s` |
| `T=4096` (`B=2`) | `114.56 ms` / `263.9 MiB` | **`20.91 ms` / `137.0 MiB`** | `5.48×` | `14.5k/s` | **`26.1k/s`** (**`1.80×`**) | `34.0k/s` / `42.5k/s` |
| **`T=8192` (`B=1`)** | `208.16 ms` / `414.0 MiB` | **`25.49 ms` / `137.0 MiB`** | **`8.17×`** | — | — | — |

#### 2. 收敛版真实英文 WikiText-103（`18M / non_emb≈5.15M`，`29.5M tok`，强制 `streaming=True, M=256`）+ 多模板 Passkey

| 架构 | 2400 步实训吞吐 | `Val PPL@512` ↓ | `Val PPL@1024` ↓ | 见过 4 模板 Passkey `512 / 1k / 2k / 4k` | **未见过 2 模板** Passkey `512 / 1k / 2k / 4k` | `T=32K` 状态显存 *(`B=2`)*† |
|---|---:|---:|---:|---|---|---:|
| `transformer_rope` *(`StaticKVCache`, $O(T)$)* | `57.0k/s` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` |
| `gdn_fla_hybrid` *($O(1)$)* | `46.6k/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` |
| `tri_memory` *(V1, 3-sys)* | `31.3k/s` | `63.24 ± 0.32` | `57.45 ± 0.67` | `100.0 / 100.0 / 100.0 / 99.0%` | `91.1 / 84.4 / 81.2 / 75.0%` | `39.3 MiB` |
| `tri_memory_v2` *(Phase 3, 3-sys)* | `28.5k/s` | `62.89 ± 1.45` | `57.53 ± 1.65` | `100.0 / 100.0 / 100.0 / 100.0%` | `93.8 / 89.1 / 72.9 / 70.8%` | `39.3 MiB` |
| `tri_memory_v2_no_scratch` *($O(T^2)$, 2-sys)* | `43.1k/s` | `61.73 ± 0.06` | `55.74 ± 0.29` | `100.0 / 100.0 / 100.0 / 99.0%` | `87.0 / 81.2 / 76.0 / 65.6%` | `39.3 MiB` |
| **`dual_memory_otm`** *($O(T \cdot M)$, 2-sys)* | `36.7k/s` | **`61.86 ± 1.04`** | **`55.69 ± 1.44`** | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | **`38.6 MiB`** *(C=32)* |

*\*注：`gdn_fla_hybrid` 的 `46.6k/s` 为 `s=123, 777` 稳态实训吞吐（含 `s=42` 首次 `fla` autotune 的 3 种子均值为 `41.1k/s`）。†前 6 行 `T=32K` 状态显存来自 `public_vram_speed_v2_static_kv_profile.json`（流式分块 `C=64`）；`dual_memory_otm` 的 `38.55 MiB` 来自 `public_wikitext103_otm_t512_3seed.json`（流式分块 `C=32`）。*

#### 3. 原生 `T=2048` 长上下文 WikiText-103 三臂对决（`M=256 = 8×` 训练期压缩，`B=6, 29.5M tok`, 3 种子）

| 架构 | 2400 步实训吞吐 | `Val PPL@2048` ↓ *(`8×` 压缩)* | `Val PPL@4096` ↓ *(`16×` 压缩)* | 逐种子 `PPL@2048` (`s=42, 123, 777`) |
|---|---:|---:|---:|---|
| `transformer_rope` *($O(T)$ KV)* | `50.4k/s` | **`72.71 ± 5.00`** | `68.95 ± 5.59` | `[77.65, 67.64, 72.84]` |
| `gdn_fla_hybrid` *($O(1)$)* | `41.0k/s` | `72.85 ± 0.62` | **`67.36 ± 0.51`** | `[72.17, 73.00, 73.38]` |
| **`dual_memory_otm`** *($O(T \cdot M)$)* | `30.2k/s` | `73.31 ± 1.70` | `68.04 ± 1.96` | `[75.24, 72.67, 72.03]` *(2/3 种子胜 GDN & RoPE)* |

#### 4. 严格同配 `L=4, kv=32` 强制淘汰与零 `0`-Filler 捷径 MQAR / Overwrite（3 种子，`V=1024`）

| 架构 | **标准 MQAR (`M=96`)** `ID / 4× / 16×` | **标准 MQAR (`M=32`)** `ID / 4× / 16×` | **硬 `random_filler=True` MQAR** `ID / 4× / 16×` | **硬 `random_filler=True` Overwrite (`T=256`)** `ID / 4× (stale)` |
|---|---|---|---|---|
| `transformer_rope` *(同配 `L=4, kv=32`)* | `99.7 / 51.1 / 10.0%` | — | `99.1 / 60.3 / 12.5%` | `45.5 / 4.7%` (`26.8%`) |
| `gdn_fla_hybrid` | `57.0 / 38.9 / 28.1%` | — | `30.3 / 6.3 / 1.5%` | `0.1 / 0.1%` |
| `tri_memory` *(V1)* | `99.6 / 99.4 / 80.0%` | `57.7 / 41.0 / 31.1%` | `98.0 / 46.3 / 18.9%` | **`67.8`** / `21.7%` (`3.5%`) *(M=24: `18.1 / 5.7%`)* |
| `tri_memory_v2` *(3-sys + $O(T^2)$ STE)* | **`99.6 / 95.2 / 92.0%`** | **`99.2 / 93.4 / 81.1%`** | **`99.3 / 86.6 / 43.6%`** *(M=32: **`92.5 / 67.2 / 36.3%`**)* | 课程 `0.35`: `64.7` / **`40.5%`** (`9.5%`) *(M=24: **`27.3 / 14.5%`**)* |
| `dual_memory_otm` *(2-sys + 硬 Top-$M$)* | — | — | `100.0 / 38.9 / 15.7%` *(M=32: `16.5 / 7.6 / 3.5%`)* | — |

- **Phase 5 核心结论与剩余边界**：(1) **单层算法墙已打穿**：`CompactEpisodicV3Layer` 在单层 `T=8192` 提速 **`8.17×`**（激活显存恒定 `137.0 MiB`）、全 18M `T=4096` 提速 **`1.80×`**，且在 `T=512` WT103 上零退化（`61.86 / 55.69`，3/3 种子胜 `gdn_fla_hybrid` `-3.19 / -3.88` PPL，`@1024` 略胜 `RoPE`，未见模板 Passkey `@4096 = 77.1%` 创新高）；(2) **诚实边界**：① **整机隐藏 $O(T^2)$ 掩码待修**：偶数层 `swa`（`GatedCausalAttention`）训练期仍构造 `bool[T, T]` 滑窗掩码（同步影响了 `dual_memory_otm` 与 `gdn_fla_hybrid` 在 `T=4096` 的 `+74..+100 MiB` 峰值显存增长），迈向 `T ≥ 16K` 训练前须换为真 $O(T \cdot W)$ FlashAttention / FlexAttention 滑窗核；② 原生 `T=2048`（`8×` 压缩跨多词条）下因缺乏跨文档自然时间衰减，`dual_memory_otm` 与 `gdn_fla_hybrid` 缠斗（2/3 种子胜出，均值 `73.31` vs `72.85`）；③ 极稀疏监督的硬 `random_filler` MQAR 暴露出硬指针 Top-$M$ 缺少 STE 梯度的问题（`38.9%` vs 三元 STE `86.6%`）；④ 下一步拟修掉 SWA `[T, T]` 掩码并加入零开销块级时间衰减标量 $\gamma_h$ 后，迈向 **`125M` FineWeb-Edu + RULER / BABILong** 正式规模对决。

*(编年报告：Phase 2 初版公开基准 [`docs/15`](docs/15_fair_audit_and_public_benchmarks.md) · V2 理论预注册 [`docs/16`](docs/16_trimemory_theory_and_overflow_distillation.md) · Phase 3 V2 实测 [`docs/17`](docs/17_trimemory_v2_audit_and_results.md) · Phase 4 审计闭环与协同消融 [`docs/18`](docs/18_triton_zero_quad_vram_synergy_and_curriculum.md) · **Phase 5 $O(T \cdot M)$ 紧凑情景引擎 [`docs/19`](docs/19_otm_compact_episodic_memory.md)**。)*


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

---

## 开源协议、版权声明与引用（License, Notices & Citation）

- **开源协议**：本项目源代码采用 [**Apache License 2.0**](LICENSE) 开源协议；第三方开源依赖归属（含可选外部集成依赖 `spire-mentor` 的 MIT 版权声明）、公开数据集授权（WikiText-103 `CC BY-SA 3.0`、FineWeb-Edu `ODC-By 1.0`、Zoology MQAR `Apache-2.0`）以及完整的免责条款详见 [**`NOTICE`**](NOTICE)。
- **游戏 IP 免责声明**：Phase 1 历史归档中的 `src/ruleshift/sts2/` 仅包含面向外部引擎的可选研究接口。*Slay the Spire* 与 *Slay the Spire 2* 是 Mega Crit Games, LLC 的注册商标；本项目为独立学术研究仓库，与 Mega Crit Games 无隶属或背书关系，且**不包含任何游戏资产、二进制程序集或反编译代码**。
- **研究流程透明披露**：本仓库的代码实现、Triton 算子工程、自动化多轮审计与实验编排均在作者指导与复核下借助 AI 编程代理协同完成；所有公开汇报的数值均由独立脚本直接从 [`results/`](results/) 中的原始 JSON 提取并经多轮外部审计核验。
- **引用（Citation）**：仓库根目录已提供标准 [**`CITATION.cff`**](CITATION.cff)（GitHub 支持一键引用），或使用以下 BibTeX：

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {nextgen-arch-lab: Capacity-Constrained Content-Overwrite Episodic Memory and Hybrid Sequence Architectures},
  author       = {mudaoYLW},
  year         = {2026},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```


