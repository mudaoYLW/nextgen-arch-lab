# nextgen-arch-lab *(原 `ruleshift-lab`)*

> **序列记忆与通用架构实验仓**：在严格控制变量、多随机种子与公认公开基准下，检验 **三元记忆序列层（`TriMemoryFastLayer`：局部窗口注意力 + 逐 Token 门控 Delta 状态 + 有界内容覆写情景 KV）** 与 **标准 Full-Attention Transformer（SDPA/RoPE/NoPE）**、**Sliding-Window Transformer**、**逐 Token Gated DeltaNet（含官方 `fla` 内核对照）** 的真实边界。
>
> **必读声明**：在 2026-12-25 的全仓逐行代码与原始 JSON 审计后，我们识别出 Phase 1（`Domain 1–6`，`docs/01..14`）中存在多处基线不公平、评测混杂与单种子方差问题。所有已核实问题、代码行号与新的科研铁律均已完整公开于 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 当前活跃主线：Phase 2（Route A — 公平对照与公认公开基准）

Phase 2 彻底剥离 STS2 领域硬编码与自建“不相交词表”捷径，严格执行 **`AUDIT_AND_RESET.md` 四条铁律**（至少 3 训练种子 `mean ± std`、同等监督损失、公平/官方强基线、零夸张叙事）：

1. **Step 2A — Domain 5 公平复审（`src/ruleshift/stream/`）**：
   - 修复审计发现的 3 处基线缺陷：`M0-Full` 补回稠密 LM 监督与公平初始化/NoPE 对照、`M1-GDN` 恢复真正的逐 Token 门控（取消 32-token 块均值标量门控）、`M2-Titans` 移除窒息更新的 `/ C` 梯度缩放，并修复 `S5` 实际噪声率偏移（`20.15% → 30.0%`）；在 **3 个训练种子** 上重测 `A10` 的真实净差。
2. **Step 2B — 公认合成基准：MQAR（Zoology, ICLR 2024）+ 动态覆写与长度外推（`src/ruleshift/public_bench/`）**：
   - 共享大词表（`V = 8192`，零词表分段）、幂律查询间隔、严格等参数量与同等 LR 扫描（3 种子），涵盖标准 MQAR、`4×` 零样本长度外推、以及同时超出线性头秩 `d_h` 与情景槽容量 `M` 的动态键值覆写（实测淘汰机制）。
3. **Step 2C — 真实自然语言建模与长上下文检索（`src/ruleshift/public_bench/`）**：
   - 使用标准英文语料（GPT-2 BPE）在同等参数量、同等 token 预算与优化器下对比验证集困惑度（Validation PPL）、`1K–8K` Passkey 检索准确率、峰值显存与吞吐（tokens/s）。

> **Phase 2 实测报告**（完成后归档）：`docs/15_fair_audit_and_public_benchmarks.md` 与 `results/public_bench/`。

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
  - **处置**：已在 Phase 2 Step 2A 中修复全部基线与噪声缺陷并重跑 3 种子复审。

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
