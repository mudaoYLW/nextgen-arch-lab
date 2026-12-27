# nextgen-arch-lab *(原 `ruleshift-lab`)*

> **序列记忆与通用架构实验仓**：在严格控制变量、多随机种子与公认公开基准下，检验 **三元记忆序列层（`TriMemoryFastLayer`：局部窗口注意力 + 逐 Token 门控 Delta 状态 + 有界内容覆写情景 KV）** 与 **标准 Full-Attention Transformer（SDPA/RoPE/NoPE）**、**Sliding-Window Transformer**、**逐 Token Gated DeltaNet（含官方 `fla` 内核对照）** 的真实边界。
>
> **必读声明**：在 2026-12-25 的全仓逐行代码与原始 JSON 审计后，我们识别出 Phase 1（`Domain 1–6`，`docs/01..14`）中存在多处基线不公平、评测混杂与单种子方差问题。所有已核实问题、代码行号与新的科研铁律均已完整公开于 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 当前主线成果：Phase 4（第三轮审计全闭环 + 零 `[B,H,T,T]` Triton + WT103 协同消融与课程调度）

在第三轮外部代码审计后，我们修正了 `docs/17` 与 `README.md` 全部数据勘误，将支持每头 `tau_ow` 的 `fused_overwrite_hazard` 与官方 `fla` System 2 快速路径正式接入 `TriMemoryV2Layer`（端到端零 `[B,H,T,T]` 分配），修复了 `tau.detach()` 与 `epi_write_thresh=0.05` 流式同步，升级 `GatedCausalAttention` 为预分配 `StaticKVCache`（全仓 `59 passed` 零告警），并补齐了 **收敛版 WikiText-103 `tri_memory_v2_no_scratch` 消融**、**硬 `random_filler=True` Overwrite 容量预热课程** 与 **同配 `L=4, kv=32` `transformer_rope`** 3 种子实测。完整报告见 [**`docs/18_triton_zero_quad_vram_synergy_and_curriculum.md`**](docs/18_triton_zero_quad_vram_synergy_and_curriculum.md)，全部原始 JSON 位于 [`results/public_bench/`](results/public_bench/)。

### 核心 3 种子实测汇总（Tesla T4，FP16，`mean ± std`）

#### 1. 充分收敛版真实英文 WikiText-103（`18M / non_emb≈5.15M`，`29.5M tok`，全长强制 `streaming=True`）+ 多模板 Passkey + 真实 `StaticKVCache` 32K 剖面

| 架构 | 2400 步实训吞吐 *(微基准)* | `Val PPL@512` ↓ *(`M=256`)* | `Val PPL@1024` ↓ *(`M=256`)* | 见过 4 模板 Passkey `512 / 1k / 2k / 4k` | **未见过 2 模板** Passkey `512 / 1k / 2k / 4k` | `T=32K` 状态显存 / 吞吐 *(`B=2`)* |
|---|---:|---:|---:|---|---|---:|
| `transformer_rope` *(`StaticKVCache`, $O(T)$)* | `57.0k` *(61.8k)* | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` / `7.7k/s` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k` *(59.4k)* | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` / `15.2k/s` |
| `gdn_fla_hybrid` *($O(1)$)* | `46.6k` *(50.3k)* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` / `9.8k/s` |
| `tri_memory` *(V1, 3-sys)* | `31.3k` *(32.5k)* | `63.24 ± 0.32` | `57.45 ± 0.67` | `100.0 / 100.0 / 100.0 / 99.0%` | `91.1 / 84.4 / 81.2 / 75.0%` | `39.3 MiB` / `8.5k/s` |
| `tri_memory_v2` *(Phase 3, 3-sys)* | `28.5k` *(39.9k)* | `62.89 ± 1.45` | `57.53 ± 1.65` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`93.8 / 89.1 / 72.9 / 70.8%`** | `39.3 MiB` / `8.0k/s` |
| **`tri_memory_v2_no_scratch`** *(**仅 `SWA + Sys3`**)* | **`43.1k`** *(44.8k)* | **`61.73 ± 0.06`** | **`55.74 ± 0.29`** | `100.0 / 100.0 / 100.0 / 99.0%` | `87.0 / 81.2 / 76.0 / 65.6%` | **`39.3 MiB` / `10.5k/s`** |

#### 2. 严格同配 `L=4, kv=32` 强制淘汰（`M=32 < kv`）与零 `0`-Filler 捷径（`random_filler=True`）MQAR / Overwrite（3 种子，`V=1024`）

| 架构 | **标准 MQAR (`M=96`)** `ID / 4× / 16×` | **标准 MQAR 强淘汰 (`M=32`)** `ID / 4× / 16×` | **硬 `random_filler=True` MQAR** `ID / 4× / 16×` | **硬 `random_filler=True` Overwrite (`T=256`)** `ID / 4× (stale)` |
|---|---|---|---|---|
| `transformer_rope` *(同配 `L=4, kv=32`)* | `99.7 / 51.1 / 10.0%` | — | `99.1 / 60.3 / 12.5%` | `45.5 / 4.7%` (`26.8%`) |
| `gdn_fla_hybrid` | `57.0 / 38.9 / 28.1%` | — | `30.3 / 6.3 / 1.5%` | `0.1 / 0.1%` |
| `tri_memory_no_epi` *(V1 去 Sys3)* | `86.4 / 34.2 / 17.4%` | — | `99.0 / 41.3 / 6.4%` | `0.1 / 0.1%` |
| `tri_memory` *(V1)* | `99.6 / 99.4 / 80.0%` | `57.7 / 41.0 / 31.1%` | `98.0 / 46.3 / 18.9%` | **`67.8`** / `21.7%` (`3.5%`) *(M=24: `18.1 / 5.7%`)* |
| `tri_memory_v2` *(静态第 0 步丢弃)* | **`99.6 / 95.2 / 92.0%`** | **`99.2 / 93.4 / 81.1%`** | **`99.3 / 86.6 / 43.6%`** *(M=32: **`92.5 / 67.2 / 36.3%`**)* | `46.5 / 19.9%` (`21.0%`) *(M=24: `0.2 / 0.1%`)* |
| **`tri_memory_v2` + 容量预热课程 (`0.35`)** | — | — | — | `64.7` / **`40.5%`** (`9.5%`) *(M=24: **`27.3 / 14.5%`**)* |

- **本轮最核心的奥卡姆剃刀发现**：(1) 在真实英文 WikiText-103 上，**去掉 System 2 的二元模型 `tri_memory_v2_no_scratch`（仅 `SWA + 容量约束内容覆写情景 KV`）** 反而以 **`61.73 ± 0.06 / 55.74 ± 0.29`** 全面优于三元 V2（`-1.16 / -1.79` PPL，方差缩小 `24×`）、V1（`-1.51 / -1.71` PPL）与官方 `gdn_fla_hybrid`（`-3.32 / -3.83` PPL），在 `T=1024` 甚至略胜全注意力 `RoPE`（`56.43`），且实训速度达 `gdn_fla_hybrid` 的 **`89.1%`**（`44.8k` vs `50.3k`）、`32K` 流式达 **`10.5k tok/s`**（同时快于 `gdn_fla_hybrid` 与 `StaticKVCache RoPE`）、显存低 **`15.5×`**；(2) System 2（GDN）的真正价值边界在于 **`N_active > M` 硬容量溢出区**（MQAR `M=32 < kv=64` 上提供 `+50.0pp` 兜底）；(3) 在硬 `random_filler=True` Overwrite 上，仅加入 `--capacity-warmup-frac 0.35` 即把 V2 的 `4×` 推至 **`40.5 ± 3.8%`**（近 2× 于 V1 `21.7%` 与静态 V2 `19.9%`），并把 `@M=24` 从 `0.2% / 0.1%` 救活至 **`27.3% / 14.5%`**。
- **剩余诚实边界**：(1) System 3 虽已彻底消除 `[B,H,T,T]` 显存，但训练 FLOPs 仍为 $O(T^2)$，扩至 `T ≥ 4K` 长序列训练仍需块级 Top-$M$ 稀疏路由；(2) 硬 Overwrite `@M=24` 在 `3,000` 步下仍有种子方差（`[22.4, 3.3, 17.9%]`）；(3) `100M+` 参数与 RULER / BABILong 规模缩放尚未验证。

*(编年报告：Phase 2 初版公开基准 [`docs/15`](docs/15_fair_audit_and_public_benchmarks.md) · V2 理论预注册 [`docs/16`](docs/16_trimemory_theory_and_overflow_distillation.md) · Phase 3 V2 实测 [`docs/17`](docs/17_trimemory_v2_audit_and_results.md) · Phase 4 审计闭环与协同消融 [`docs/18`](docs/18_triton_zero_quad_vram_synergy_and_curriculum.md)。)*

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

## 开源协议与引用（License & Citation）

本项目源代码采用 [**Apache License 2.0**](LICENSE) 开源协议。使用、修改或基于本项目开展后续研究时，请保留原始版权与修改声明，并在论文或技术报告中引用：

```bibtex
@misc{mudaoylw2026nextgenarchlab,
  title        = {nextgen-arch-lab: Capacity-Constrained Content-Overwrite Episodic Memory and Hybrid Sequence Architectures},
  author       = {mudaoYLW},
  year         = {2026},
  howpublished = {\url{https://github.com/mudaoYLW/nextgen-arch-lab}}
}
```

