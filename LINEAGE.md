# 架构演进与证伪日志（Architecture Lineage & Falsification Ledger）

> **研究原则**：记录每一次结构假设、实验验证、事后代码审计暴露的混杂与负结果，不删除历史探索，也不将未经公平对照与多随机种子验证的早期数字当作既成结论。
>
> 完整方法论审计见 [**`AUDIT_AND_RESET.md`**](AUDIT_AND_RESET.md)。

---

## 一、演进主线总览（Phase 1 探索归档 → Phase 2 公开基准重置）

```mermaid
flowchart TD
    P1A["Phase 1a: 合成沙盒 D1-D4 (B0-B4, A1-A9)<br/>探索快权重动力学 + 慢价值函数<br/>⚠️ 审计发现: 基线无规划且丢 20% 预算, D1 泄漏, D4 混杂 KV 容量"]
    P1B["Phase 1b: 自建纯 Token 流 D5 (A10 TriMemory)<br/>提出无环三元记忆层 (SWA + GDN + 覆写 KV)<br/>⚠️ 审计发现: 词表分段 + 三基线配置受限 + 无正向缩放"]
    P1C["Phase 1c: 真实 STS2 D6 (6 臂 20M + A12 原型)<br/>建成 Rust/Triton/CUDA Graph 引擎; 证伪纯 GDN 与无约束循环 RCOT<br/>⚠️ 审计发现: 单种子方差 + 未收敛(WR<=1%) + A11 辅助监督未对照"]
    RST["2026-12-25 方法论审计与重置 (AUDIT_AND_RESET.md)<br/>暂停 STS2 特化原型 A12-LWM / A12-TCR; 确立 3 种子 + 公平/官方基线铁律"]
    P2A["Phase 2a: Domain 5 基线与噪声代码修复 (单测验证)<br/>修复逐 token WY GDN / Titans / GPT-2 init / S5 30% 噪声; 停用词表分段玩具流"]
    P2B["Phase 2b: 公认合成基准 (3 种子, V=1024 共享词表)<br/>Zoology MQAR (16x: 80.4% vs 33.4/25.2%) + Overwrite (4x: 64.3% vs 33.3%)<br/>⚠️ 暴露 M<kv 淘汰悬崖 (跌至 24.7% / 9.1%, 低于纯 GDN)"]
    P2C["Phase 2c: WikiText-103 初版 + Passkey + 32K 剖面 (3 种子)<br/>⚠️ 外部审计发现 7 项隐患: gdn_fla 初始化未对齐, 0-filler 捷径, PPL@512 未流式, 9.8M 欠训练"]
    P3["Phase 3: 外部审计 7 项闭环 + TriMemory-V2 + Triton (3 种子)<br/>✅ H1 成立: M=32 淘汰 31.1%->81.1%; random_filler MQAR 86.6%/43.6% 胜 V1 & RoPE<br/>✅ 收敛 WT103 (streaming=True) 胜 gdn_fla_hybrid (-2.1 PPL); 未见模板 Passkey 70.8%@4096<br/>❌ H2 未通过; ⚠️ 第三轮审计发现 docs/17 错引、ow_hazard 未接线、缺 no_scratch 消融"]
    P4["Phase 4: 第三轮审计闭环 + 零 [B,H,T,T] Triton + 奥卡姆剃刀消融 (3 种子)<br/>✅ 端到端零 [B,H,T,T] + fla Sys2 加速 (39.9k/44.8k tok/s) + StaticKVCache 32K 剖面<br/>✅ 决定性发现: WT103 上仅 SWA+Sys3 (no_scratch) 达 61.73/55.74 PPL (胜 V2/V1/GDN 且 1024 胜 RoPE)<br/>✅ 容量预热课程救活 H2: 硬 Overwrite 4x 19.9%->40.5% (2x V1), @M=24 0.1%->14.5%"]
    P5["Phase 5: 指针间接块递推 O(T·M·D) 引擎 dual_memory_otm (3 种子)<br/>✅ 单层 T=8192 提速 8.17x (显存平直 137.0 MiB); 全 18M T=4096 提速 1.80x; 重度淘汰流式差 1.67e-6<br/>✅ WT103 T=512 零退化 61.86/55.69 PPL (胜 GDN -3.19/-3.88; 未见 Passkey 77.1%@4096 创新高)<br/>⚠️ 审计发现 SWA 偶数层仍构造 bool[T,T] 掩码; 原生 T=2048 缺跨文档衰减"]
    P6["Phase 6: 整机端到端 O(T) Flash SWA + 锚定多尺度衰减 dual_memory_otm_anchored (3 种子)<br/>✅ Flash SWA T=16K 快 17.72x 降显存 31.99x; 18M 整机 T=512->8192 峰值显存仅 +6.0 MiB<br/>✅ 修复 4D 标量误吃 weight_decay Bug; WT103 T=512 录得 61.63±0.70 / 55.32±0.52 (3/3 胜 GDN & @1024 胜 RoPE) + Passkey@4K 95.8%<br/>⚠️ 原生 T=2048 (1200 步, 8x 压缩) anchored 3/3 胜 decay 且 8K Passkey 唯一非零, 但背景 PPL 仍小负 GDN 0.85; 硬 Overwrite 负结果 0.1%"]
    P7["Phase 7 / Phase A 终局 (v1.0): 130.7M x 2.0B FineWeb-Edu + 真自回归 RULER + Iso-State (A100)<br/>✅ A100 Flash SWA 40.14x / OTM 16.10x (显存平直 722.9 MiB); 双 O(1) 架构 FineWeb PPL 2K..16K 均胜 RoPE+YaRN (32K 显存低 5.0-5.5x)<br/>🔄 决定性规模反转: 130.7M RULER 上闭环 gdn_fla_hybrid (65.6/72.7/67.2/67.2%) 压倒性击败 RoPE+YaRN (42.2%@16K) 与开环 OTM (9.4%@16K)<br/>🧭 Phase A 正式收官: 证伪“开环静态写门控情景 KV 替代 Delta-Rule 快权重”; Phase 8 转向闭环惊奇度快慢记忆 + 压缩映射测试时推理"]

    P1A --> P1B --> P1C --> RST --> P2A --> P2B --> P2C --> P3 --> P4 --> P5 --> P6 --> P7
```

---

## 二、逐代架构与审计状态明细账

| 阶段 / 架构 | 考场 | 核心结构与动机 | 历史观察到的现象 | 审计核实的局限 / 证伪结论 | 当前状态 | 文档 |
|---|---|---|---|---|---|---|
| **Gen 0：`B0–B4`** | D1–D3 合成沙盒 | 复现 PPO / Fast-LoRA / GDN / Titans / TTT 基线 | `B0–B4` 在未见规则上停滞在 `0–36.5%` | 基线为纯 on-policy 无规划且因每 10 局清 buffer 静默丢掉 20% 预训练局，不能与带 replay + lookahead 的 `A` 系列直接公平比较 | 历史归档 | [01](docs/01_baseline_diagnosis.md) |
| **Gen 1：`A1–A6`** | D1 Card · D2 Grid | 快权重动力学残差 + 冻结慢价值推演 | 沙盒内可在 1–25 局适应反转规则 | D1 存在训练/测试世界族泄漏；Exam 2 零遗忘因评测前重置快状态呈同义反复；Exam 4 真实噪声为 `12.5%`（非 `50%`） | 历史归档 | [02](docs/02_cdv_net_breakthrough.md)–[06](docs/06_a6_entity_triple_fast.md) |
| **Gen 1.5：`A7–A9.2`** | D1–D4 `RuleShift-Scale` | 等变实体动力学 → 去除 Kronecker 的纯 PyTorch 块更新与块迹稳定 GDN | D4 `24K → 9.47M` 从 `14.4%` 升至 `70.0%`；沉淀了可迁移的块迹稳定 GDN 原语 | 扩参同时放大 `slot_dim` 与 `kv_capacity_ent`，未做固定 KV 对照；`fast_memory_floats()` 未计入预分配显存 | 历史归档 | [07](docs/07_domain3_symbolic_seq.md)–[10](docs/10_a9_scalable_delta_world_transformer.md) |
| **Gen 1.8：`A10-Stream`** | D5 `RuleShift-Stream` | **纯 Token 流无环三元记忆层 `TriMemoryFastLayer`**（SWA + 逐 token 门控 Delta + 内容覆写 KV） | 原基准上 `1.2M/16M/59M` 综合 `82.5% / 74.9% / 81.7%` | 原基准存在词表分段与 `S5` 噪声 bug；`M0-Full / M1-GDN / M2-Titans` 三基线存在严重实现/配置劣势；`A10` 自身无正向缩放且 `S1` 组合项未解出 | **代码缺陷已修复；核心原语转入公开基准验证** | [11](docs/11_a10_pure_token_tri_memory_transformer.md) |
| **Gen 2–3：`A10 / GDN / A11 / RCOT` + L3/V4 引擎** | D6 真实 STS2 (`20M`) | 实机验证记忆、23 维物理世界模型与共享循环；建成 Rust Rayon + Triton + CUDA Graph 高速引擎 | 工程提速 `4–6×`（`4,000–6,121 dec/s`）；证伪纯 `GDN (-4.18 层)` 与无约束共享循环 `RCOT (R>1 漂移)`；定位 `PERMUTE` 快键污染 | 全 6 臂仅单种子 `seed=42` 且未收敛（WR `0–1%`）；`14M–20M` 均值 `LV6 (26.02) > A11 (25.96)`；`A11 EMA0.999` 跌至 `26.77`；`A11` 靠未控制的 23 维物理 + PRIV V-distill 而非规划头（`plan_scale=0.00238`，关规划反升）；`A10` Sys3 消融为噪声 | 引擎保留；架构结论按审计降级归档 | [12](docs/12_domain6_sts2_4arm_2m.md)–[14](docs/14_domain6_sts2_nextgen_6arm_20m.md) |
| **Gen 4：`A12-LWM` / `A12-TCR`** | D6 真实 STS2 | 4 步手牌潜束搜索与 27 维 STS2 物理自批判循环 | 仅完成源码与单测，未训练 | 强耦合 STS2 领域规则（7–10 loss），且前置 `LV6 + aux` 对照未完成，偏离通用架构目标 | **已暂停归档** | — |
| **Phase 2（V1 初版公开基准）** | MQAR + Overwrite + WT103 (`9.8M`) | `TriMemoryFastLayer` 直面 SDPA / 官方 `fla` GDN / `gdn_hybrid`（3 种子） | MQAR `16×: 80.4%`、Overwrite `4×: 64.3%`、WT103 `134.04`、32K 显存低 `52.6×` | 第二轮外部审计指出 7 项隐患：`gdn_fla` 未统一 `0.02` init 且缺 hybrid、`random_filler=False` 留 `0`-filler 捷径、缺赢家本体消融、`PPL@512` 非流式、WT103/Passkey 欠训练、`M<kv` 淘汰断崖 | **全部 7 项已在 Phase 3 闭环重测** | [15](docs/15_fair_audit_and_public_benchmarks.md) |
| **Phase 3（`TriMemory-V2` + Triton 初版）** | 零捷径 `random_filler=True` MQAR/Overwrite + 收敛版 WT103 (`29.5M`) + 多模板 Passkey | 纯可微 `TriMemoryV2Layer`（去卷积锐利键 + 写门控 WY + STE Top-K + `p_zero` + 可学习 `tau_ow`） | **H1 成立**：`M=32` 淘汰 `31.1% → 81.1%`（`@cons` 证伪无净增益）；`random_filler` MQAR `86.6% / 43.6%` 胜 V1 & RoPE；收敛 WT103 `62.89 / 57.53` 3/3 胜 `gdn_fla_hybrid`；Passkey 未见模板 `70.8%` @4096 | 第三轮审计指出：`docs/17` 错引 Phase 2 `gdn_fla`、`fused_overwrite_hazard` 未接线、缺 `no_scratch` 消融、`tau` 未 detach、`epi_write_thresh` 未同步、`StaticKVCache` 未实现、H2 失败 | **全部审计项已在 Phase 4 闭环** | [16](docs/16_trimemory_theory_and_overflow_distillation.md) · [17](docs/17_trimemory_v2_audit_and_results.md) |
| **Phase 4（第三轮审计闭环 + 零 `[B,H,T,T]` + 协同消融与课程调度）** | 18M 端到端速度/显存 + `StaticKVCache` 32K + 收敛 WT103 6 臂全消融 + 硬 Overwrite 课程（3 种子） | 零 `[B,H,T,T]` `fused_overwrite_hazard` (`tau_ow`) + `fla` System 2 快速路径 + `StaticKVCache` + **`tri_memory_v2_no_scratch`** 精确消融 + `--capacity-warmup-frac 0.35` | **奥卡姆剃刀突破**：WT103 上去掉 System 2 的二元 **`tri_memory_v2_no_scratch`（仅 `SWA + Sys3`）** 录得 `61.73±0.06 / 55.74±0.29`（全面胜 V2/V1/`gdn_fla_hybrid`，`1024` 略胜 `RoPE` `56.43`），32K 流式 `10.5k/s`、显存低 `15.5×`；容量预热课程救活 H2（硬 Overwrite `4×` `19.9% → 40.5%`） | System 3 训练 FLOPs 仍为 $O(T^2)$，长序列预训练需块级 Top-$M$ 稀疏路由 | 已演进至 Phase 5/6 | [18](docs/18_triton_zero_quad_vram_synergy_and_curriculum.md) |
| **Phase 5（$O(T \cdot M \cdot D)$ 紧凑情景记忆 `dual_memory_otm`）** | `T=512..8192` 扩展律 + WT103 `T=512` & 原生 `T=2048` + 硬 MQAR（3 种子） | 零 Python 循环 5-Kernel 指针间接块递推 `compact_ops.py` + `CompactEpisodicV3Layer` | 单层 `T=8192` 提速 `8.17×`（显存平直 `137.0 MiB`）；WT103 `T=512` `61.86 / 55.69`（未见 Passkey `@4096=77.1%`） | 第四轮审计发现偶数层 SWA 仍构造 `bool[T,T]` 掩码；原生 `T=2048` 缺跨文档衰减；硬 MQAR 缺 STE 梯度 | 已演进至 Phase 6 | [19](docs/19_otm_compact_episodic_memory.md) |
| **Phase 6（整机端到端 $O(T)$ Flash SWA + 锚定多尺度衰减 `dual_memory_otm_anchored`）** | `T=512..16K` SWA & 18M 扩展律 + 收敛 WT103 `T=512` + 原生 `T=2048` 5 臂 + 硬 Overwrite（3 种子） | 零 `[T,T]` Triton Flash SWA (`swa_ops.py`) + 8 梯度融合衰减 `compact_ops.py` + 25% 零衰减归档头 (`dual_memory_otm_anchored`) + 修复 4D 标量误吃 `weight_decay` | **全模型真 $O(T)$**：Flash SWA `T=16K` 快 `17.72×`/省显存 `31.99×`，18M 整机 `T=512→8192` 仅增 `+6.0 MiB`；WT103 `T=512` `anchored` 录得 **`61.63±0.70 / 55.32±0.52`**（3/3 胜 `GDN` `-3.42/-4.25`、`@1024` 3/3 胜 `RoPE` `-1.11`）+ **`Passkey@4K = 95.8%`**；`T=2048` 上 `anchored` 3/3 胜无锚定 `decay` 且为唯二突破 `8K (32×M)` 架构 | 原生 `T=2048`（`1200` 步, `8×` 压缩）背景 PPL 仍小负 `gdn_fla_hybrid` `~0.85 PPL`（后者 Passkey `0.0%`）；极稀疏硬 Overwrite 停在 `0.1%` | 已演进至 Phase 7（130.7M 终局验证） | [20](docs/20_flash_swa_and_anchored_decay.md) · [v0.2](docs/TECHNICAL_REPORT_V0.2.md) |
| **Phase 7（Phase A `v1.0` 终局：`130.7M × 2.0B` FineWeb-Edu + 真自回归 RULER + Iso-State）** | A100 `130.7M × 2.0B` FineWeb-Edu (`2K..16K` PPL & `32K` VRAM) + 真 2 步自回归 RULER (`2K..16K`) + `M=32..512` Iso-State | Zero-spill `opt_v3` `compact_ops.py` + Ampere `64×64` Flash SWA + 3 臂严格参数/算子对齐（`dual_memory_otm_anchored` vs `gdn_fla_hybrid` vs `transformer_rope + YaRN`） | **A100 算子验证**：SWA `40.14×` @16K，OTM `16.10×` @8K（`722.9 MiB` 平直）；**语言建模双胜全注意力**：`gdn_fla_hybrid`（`22.92..22.45`）与 `anchored`（`23.17..22.70`）全长度胜 `RoPE + YaRN`（`23.30..24.38`）且 `32K` 增量显存省 `5.0×–5.5×`；`anchored` Post-SFT 遗忘最低（`+1.47` vs `+2.87`），Iso-State `M=32→512` 单调提升 `RULER@4K` (`14.1%→48.4%`) | **决定性 `18M→130M` 规模反转（证伪假设）**：真自回归 RULER 上闭环 `gdn_fla_hybrid`（`65.6/72.7/67.2/67.2%`）大幅击败 `RoPE+YaRN`（`42.2%@16K`）与开环 `anchored`（`38.3/43.8/29.7/9.4%`）；在 `1.01×` GDN 浮点预算（`M=32`）下开环槽位仅 `14.1%`；单种子 `seed=42` | **Phase A `v1.0` 正式收官；移交 Phase 8（`feat/phase8-explore`）** | [**21**](docs/21_125m_fineweb_and_ruler.md) · [**v1.0**](docs/TECHNICAL_REPORT_V1.0.md) |

