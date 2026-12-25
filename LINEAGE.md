# 架构演进路线图与取舍日志（Architecture Lineage & Falsification Ledger）

> **本实验室的唯一北极星**：寻找真正能与静态 Transformer + PPO 分庭抗礼的**下一代通用智能架构**——只需人类级的极少样本即可悟出规律、零反传持续学习不遗忘、且在冻结权重下“多想几步就更强”。
>
> **铁律**：每一代架构（`B0–B4` → `A1` → `A12`）都清晰写明 **提出假设 → 关键结构 → 实机战绩 → 证伪/暴露的致命缺陷 → 为什么催生下一代**。宁可证伪十个漂亮想法，绝不在玩具结果里自嗨。

---

## 一、四大终极关卡当前进度总览

| 终极关卡 | 核心目标 | 当前进度 | 关键突破与剩余瓶颈 |
|---|---|---:|---|
| **关卡 1：样本效率跃迁** | 从纯 PPO 的几十亿步压到极少样本悟规律 | **🟢 55%** | 沙盒（Domain 1–5）已达 **1–10 局**学会全新法则；真实 STS2（Domain 6）上 `A11`/`RCOT_A11` 世界模型达成 **`2.5×–3.0×`** 早期加速并显著胜过静态基线（`+1.84 层, p=0.023`），但距人类几十局仍差组合因果抽象。 |
| **关卡 2：零反传在线适应与不遗忘** | 规则突变时几局内自愈、旧知识零遗忘 | **🟡 45%** | 沙盒 Domain 1–5 已达 **90%+** 零遗忘与高秩覆写（`A10` 59M 碾压 `GDN +22pp`）；真实 STS2 上 `A10` 跑通 `A0→A10 +7.0pp`，但 `Card-ID Permutation` 暴露“快键受慢 ID 嵌入污染（双臂 `-1.12 层`）”，待 `A12` 快键解耦打穿。 |
| **关卡 3：测试时思考深度缩放** | 权重冻结，`R=1 < R=2 < R=4 <= R=6` 单调变强 | **🔄 攻关中 (20%)** | Gen 3 在真实 STS2 上干脆证伪了“无约束空转共享循环 `RCOT`”（`R=1` 达峰、多循环空转/漂移）；当前 **Gen 4（`A12-LWM` 多步潜束搜索 vs `A12-TCR` 闭环自批判收缩循环）** 正在正面攻坚！ |
| **关卡 4：参数缩放红利（Scaling Law）** | 随参数量扩大，优势相对 Transformer 持续放大 | **🟡 50%** | 沙盒 Domain 4（`A9` `24K→9.47M`, `400×`）与 Domain 5（`A10` `1.2M→59.4M`, `50×`）已验证强正向 Scaling；真实 STS2（Domain 6）目前完成 `1.07M` 筛型，待第 2/3 关跑通后向 `4M–10M+` 扩张验证。 |

---

## 二、完整代际演进决策树（`Gen 0 → Gen 4`）

```mermaid
flowchart TD
    G0["Gen 0 基线诊断 (B0-B4)<br/>PPO / Fast-LoRA / GDN / Titans / TTT<br/>❌ 全部卡在 OOD 策略解码瓶颈 (~33% / Grid 0%)"]
    G1["Gen 1 沙盒破局 (A1-A6)<br/>Causal Delta Value + 三重闭式快记忆<br/>✅ Card 80.5% / Grid 63.8% / lava_swap 68.7%"]
    G1B["Gen 1.5 跨领域统一与缩放 (A7-A10 沙盒)<br/>等变单实体 → 纯 PyTorch A9 (9.5M) → 纯 Token 流 A10 (59.4M)<br/>✅ 5 大沙盒全部打穿，A10 综合 81.7% 胜 GDN +22pp"]
    G2["Gen 2 迁移真实 STS2 (Domain 6: A10 / GDN / L3 引擎)<br/>1.06M A10 20M 首通 + L4 6,121 dec/s<br/>❌ 证伪纯 GDN (-4.18 层) | ✅ A10 A0→A10 TTA +7.0pp"]
    G3["Gen 3 真实 STS2 六臂 20M 大考 (A11 / RCOT / RCOT_A11)<br/>2×2 因子 + Litmus 1-4 + V4 整图加速 (+32%–49%)<br/>✅ A11 总冠 (+1.84 层 p=0.023), RCOT_A11 2.5-3× 样本效率<br/>❌ 证伪空转循环 R>1 | 定位快键污染 (-1.12 层)"]
    G4["Gen 4 正在攻关 (A12-LWM vs A12-TCR)<br/>第 3 关：多步世界模型潜束搜索 vs 闭环思考-自批判-修正<br/>→ 下一步第 2 关：原始 Card-ID 锚定快键 + 5% 在线置换元训练"]

    G0 --> G1 --> G1B --> G2 --> G3 --> G4
```

---

## 三、逐代架构取舍与证伪明细账

| 代际与架构 | 考场（Domain） | 提出动机 / 核心改动 | 关键实机战绩 | 被证伪或暴露的缺陷 | 为什么催生下一代 | 详细报告 |
|---|---|---|---|---|---|---|
| **Gen 0：`B0–B4`** (`PPO / FST / GDN / Titans / TTT`) | D1 Card · D2 Grid · D3 Seq | 复现主流快慢权重与序列记忆基线作为标尺 | Card `26–36.5%`，Grid `inv=0%`，Seq `0–13%` | 稀疏 RL 梯度毒化 `Fast-LoRA`；冻结慢策略 $\pi_{\text{slow}}(s, m_t)$ **无法解码 OOD 记忆状态** | 彻底放弃“把快记忆喂给慢策略头”，转向**快世界模型 + 冻结慢价值推演** | [Report 01](docs/01_baseline_diagnosis.md) |
| **Gen 1：`A1 → A6`** (`CDV-Net` → `Entity-Transformer + TripleFastCDV`) | D1 Card · D2 Grid | 不改策略头，在线闭式更新动力学残差 `Δx/Δz`，由慢价值 $V_{\text{slow}}$ 决策 | `A2(d=2)` Card `80.5%`；`A6` Grid `63.8%`、`lava_swap 68.7%`、`W0 90%` | 领域三纯符号非交换代数（`mod_multiply`）仍仅 `14%` | 需要**单实体等变动力学**来表达符号/寄存器级非线性规律 | [02](docs/02_cdv_net_breakthrough.md) · [03](docs/03_latent_cdv_generalization.md) · [04](docs/04_cross_domain_dual_fast.md) · [05](docs/05_a5_gated_triple_fast.md) · [06](docs/06_a6_entity_triple_fast.md) |
| **Gen 1.5：`A7 → A9.2`** (`EquivariantCDV` → `DeltaWorldTransformer`) | D1–D4 (`RuleShift-Scale` 400×) | 先做等变大统一（`A7/A8.1`），再彻底砍掉 Kronecker 墙重构为纯 PyTorch 三记忆原语 `A9.2` | D3 Seq `90.3%`；D4 `A9` `24K→9.47M` 飙升至 **`70.0%`**（碾压静态 `B0 14.4%` `4.9×`） | 仍含槽位结构与离散动作头，尚未验证 100% 纯 Token 流通用底座 | 验证能否去领域化为 100% 纯 Token 流通用序列模型 | [07](docs/07_domain3_symbolic_seq.md) · [08](docs/08_a7_equivariant_entity_world_model.md) · [09](docs/09_a8_unified_equivariant_slot_cdv.md) · [10](docs/10_a9_scalable_delta_world_transformer.md) |
| **Gen 1.8：`A10-Stream`** (`TriMemoryTransformer` `1.2M→59.4M`) | D5 `RuleShift-Stream` | 100% 纯 Token 流（System 1 局部注意力 + System 2 块迹 GDN + System 3 海马体内容覆写 KV） | `59.4M` 综合 **`81.7%`**（胜 `GDN +22.0pp`、胜全注意力 `+70.7pp`），`8×` 外推 `96.2%` | 仅在合成 Token 流验证，尚未在真实超复杂长局 RL 游戏里接受实锤考验 | **直奔真实《杀戮尖塔 2》（`sts2_rs`）接受真刀真枪大考！** | [Report 11](docs/11_a10_pure_token_tri_memory_transformer.md) |
| **Gen 2：`A10-SpireNet` + L3/路线 A 引擎** | **D6 真实 STS2** (`sts2_rs v0.111.0`, `no-SL`) | 将三记忆接入真实 `E2ENet` 实体主干；自研 Rust Rayon 向量环境 + Triton BF16 TC + CUDA Graph | `1.06M A10` `20M` 步真实通关（`WR 1.0% / Act1 75.5% / Fl 27.09`）；L4 吞吐飙至 **`5,208–6,121 dec/s`** | **纯 `GDN`（仅 Sys2）在 20M 长程显著崩塌（`-4.18 层, p<0.0001`）**；`A10` 只有记忆、没有世界模型与测试时思考 | 在同 `1.07M` 参数下正面检验 **世界模型（`A11`）** 与 **循环思考（`RCOT`）** | [12](docs/12_domain6_sts2_4arm_2m.md) · [13](docs/13_domain6_sts2_a10_20m_l3_engine.md) |
| **Gen 3：`A11` / `RCOT` / `RCOT_A11` 六臂决战 + V4 加速** | **D6 真实 STS2** (6 臂同参 `20M` + Litmus 1–4) | 2×2 析因验证 `23 维物理/JEPA 世界模型` × `权重共享循环思考`；修复 `999,999,999` HP 哨兵与异策略深度 KL；V4 整图编译 | 🏆 **`A11` 总冠**（`Act2 17.0% / Fl 27.57`, vs `LV6 +1.84 层 p=0.023`）；⚡ **`RCOT_A11` `2.5–3×` 样本效率**；`RCOT Permute` `#1 (+17pp)`；V4 提速 **`+32%–49%`** | ① **证伪无约束空转循环**：`RCOT` 平坦不动点，`RCOT_A11` `R=1` 达峰 `26.41` 后 `R=2..6` 漂移至 `22.66`；<br>② **定位快记忆污染根因**：`PERMUTE` 开快记忆双臂精确掉 `-1.12 层`（快键在慢 ID 嵌入之后） | **Gen 4 先攻第 3 关（多步世界模型束搜索 `A12-LWM` vs 闭环自批判收缩循环 `A12-TCR`），再攻第 2 关（原始 Card-ID 快键 + 5% 在线置换元训练）！** | [Report 14](docs/14_domain6_sts2_nextgen_6arm_20m.md) |
| **Gen 4：`A12-LWM` vs `A12-TCR`** *(正在构建与验证)* | **D6 真实 STS2** (第 3 关专项对决) | **两条正交机制冲击测试时缩放**：① `A12-LWM`（4 步开环多步世界模型 + 剩余手牌 `FiLM` + 向量化潜束搜索）；② `A12-TCR`（0-Prelude/Coda 2L 宽核心 + 每步世界模型反事实自批判回注 + 单调精炼 & Banach 收缩损失） | *进行中（预注册判据：同权冻结下 `R=4 > R=1` 且 `z>=+2.0`、`R=6 >= R=1`、绝对成绩胜同预算 `LV6`）* | — | 若第 3 关跑通，立即叠加原始 Card-ID 快键攻克第 2 关，随后向 `4M–6M` 缩放！ | `docs/15_domain6_sts2_level3_a12_think.md` *(待生成)* |
