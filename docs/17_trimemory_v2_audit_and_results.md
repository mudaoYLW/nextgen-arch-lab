# 17. 外部审计全量修复与 `TriMemory-V2` 3 种子公开基准实测报告

> **日期**：2026-12-25  
> **硬件**：Google Colab Tesla T4（16 GB, FP16 AMP），全部实验均已完成并已释放 GPU 实例（`Active assignments: 0`）。  
> **原始数据**：[`results/public_bench/`](../results/public_bench/) 下 6 份 3 种子原始 JSON（全部数字均由脚本直接核对，无挑种子、无单种子外推、无夸大措辞）。  
> **核心代码**：[`src/ruleshift/public_bench/models.py`](../src/ruleshift/public_bench/models.py)、[`src/ruleshift/public_bench/triton_ops.py`](../src/ruleshift/public_bench/triton_ops.py)、[`src/ruleshift/public_bench/text_lm.py`](../src/ruleshift/public_bench/text_lm.py)、[`scripts/run_public_mqar.py`](../scripts/run_public_mqar.py)、[`scripts/run_public_text_lm.py`](../scripts/run_public_text_lm.py)。

---

## 一、外部审计 7 项硬伤核查与闭环清单

在执行本轮 V2 GPU 实测前，外部代码与数据审计指出了 Phase 2（[`docs/15`](15_fair_audit_and_public_benchmarks.md)）与 V2 初版预注册方案（[`docs/16`](16_trimemory_theory_and_overflow_distillation.md)）中的 **7 项具体缺陷**。逐行核查源码后确认 **7 项全部属实**，并已于提交 [`3990c33`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/3990c33) 与 [`6d52bd8`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/6d52bd8) 全部修复后再运行本轮实验：

| # | 审计发现的问题 | 核查结果 | 代码 / 实验闭环措施 |
|---|---|---|---|
| 1 | `PublicSequenceLM.__init__` 跳过 `gdn_fla`，导致 `fla.layers.GatedDeltaNet` 保留 PyTorch 默认 Kaiming Uniform 初始化且 `o_proj` 未缩放到 `0.02/√(2L)`，同时缺少 `SWA + 官方 fla GDN` 同排布混合对照 | **属实** | 统一所有架构（含 `gdn_fla` / `gdn_fla_hybrid`）线性权重为 `N(0, 0.02)` + `o_proj` 残差缩放（保留 `A_log / dt_bias / ShortConv`）；新增 `gdn_fla_hybrid` 并修复稠密 `fla_layer_idx` 以支持 `fla.models.utils.Cache` |
| 2 | 缺少赢家本体的受控消融（`tri_memory_no_epi`）与赢家本体的淘汰压力边界（`tri_memory@M=32 / @M=24`） | **属实** | 新增 `tri_memory_no_epi`（`enable_episodic=False`），并在 MQAR 与 Overwrite 均直接实测 `tri_memory@M=32 / @M=24` |
| 3 | Phase 2 的 MQAR / Overwrite 原始 JSON 中 `random_filler` 均为 `false`，保留了 `0`-token 写门控捷径 | **属实** | 新增完整的 3 种子 **`random_filler=True`** MQAR 与 Overwrite 考场（100% 干扰符均从同一共享词表 `V=1024` 均匀采样） |
| 4 | WikiText-103 `PPL@512` 用了 `streaming=False`（未施加 `M=256` 限制），`9.83M` tokens 严重欠训练（`SWA < RoPE`）；Passkey `250` 步欠拟合且仅单一固定字面模板 | **属实** | `run_public_text_lm.py` 将 `val_ppl_512` 改为严格 **`streaming=True`**；预训练扩大 `3×` 至 **`29.5M` tokens**（`steps=2400`），Passkey SFT 增至 **`600` 步**并启用 **`--multi-template-passkey`**（4 训练模板 + 2 训练期从未见过的留出模板） |
| 5 | `GatedCausalAttention` 流式 `torch.cat` 将 `RoPE` 峰值显存虚增近 `1.8×`，且 `TriMemory` 并行训练仍为 $O(T^2)$ FLOPs | **属实** | 编写 Flash 式无原子写 Triton 算子 [`triton_ops.py`](../src/ruleshift/public_bench/triton_ops.py)（本轮实验接入了 `fused_episodic_rbf_attn`；`fused_overwrite_hazard` 与 `StaticKVCache` 于后续审计闭环提交中完成接线与实测），并明确披露训练 FLOPs 仍为 $O(T^2)$ 及 `RoPE` 静态 KV 理论值 |
| 6 | `docs/16` 命题 1 将单头秩-32 上界错套到 4 头模型（已被 `gdn_fla s=777` `73.0% / 55.0%` 证伪）；§4.4 `cons_logit` 仅在 `@torch.no_grad()` 流式推理出现，为训练期零梯度死参数 | **属实** | 修正 `docs/16` 理论表述；删除 `cons_logit`（单测断言全参数零死梯度）；将硬编码 `0.72` 改为每头可学习 `tau_ow ∈ (0.35, 0.90)`；默认关闭流式二次写入（`evict_consolidate=False`），仅保留无参数 `@cons` 作为独立消融；并修复 `_apply_ste_topk_capacity` 在 `epi_bank_size ≥ T` 时的 `k_min >= T` 边界判断 |
| 7 | `tests/sts2/conftest.py` 调用 `find_spec("ppo.e2e")` 在无 `ppo` 包的外部克隆中抛 `ModuleNotFoundError`，破坏 `uv run pytest -q` | **属实** | 封装 `_has_module()` 捕获 `(ModuleNotFoundError, ValueError)`，全仓 `56 passed` 零报错 |

---

## 二、Triton 融合算子微基准与数值等价性（Tesla T4）

> **勘误备注（2026-12-26 第三轮审计核实）**：在提交 `b18c1df`（本报告所有 6 份 Phase 3 JSON 所跑版本）中，`TriMemoryV2Layer.forward()` 仅接入了 `fused_episodic_rbf_attn`，而 `fused_overwrite_hazard` 尚未适配每头可学习 `tau_ow` 且未接线（因此 Phase 3 实跑的 `ow_tok` 仍通过 eager PyTorch 实例化了 `[B, H, T, T]`）。该问题已在后续审计闭环提交中彻底修复（接入每头可学习 `tau_ow` 的 `fused_overwrite_hazard` + Tensor Core + 融合 `fused_wy_state_scan` 并补齐单测与端到端实测，详见最新实验报告）。

以下为 `b18c1df` 当时针对独立算子（`fused_episodic_rbf_attn` / 硬编码 `0.72` 版 `fused_overwrite_hazard`）的单算子数值检验记录：

- **独立单算子数值精度（vs PyTorch eager fp32 参考，`B=4, H=4, T=128, D=64, C=32`）**：
  - `fused_overwrite_hazard`（独立测，未接入 Phase 3 主干）前向/反向（`dK / dW / dEta`）：**逐比特 `0.0` 最大误差**；
  - `fused_episodic_rbf_attn` 前向（`y / w_sum`）：`2.98e-7 / 1.91e-6`；反向（`dQ / dK / dV / causal dWa / dBeta`）：`3.3e-6 / 9.5e-6 / 9.5e-7 / 5.7e-6 / 6.1e-5`。
- **独立 System 3 注意力前向 + 反向微基准（`B=24, H=4, T=512, D=64, C=32`，Tesla T4）**：
  - PyTorch eager：`32.40 ms` | `704.5 MiB`
  - Triton 融合算子：**`19.40 ms`（`1.67×` 提速）** | **`95.3 MiB`（`7.40×` 独立注意力显存削减）**
- **诚实说明**：算法级 FLOPs 仍为 $O(T^2)$；在 `b18c1df` 版本中，受 eager `ow_tok` 与 System 2 纯 PyTorch WY 块循环限制，完整 6 层 WikiText-103 预训练吞吐为 `28.5k tok/s`（慢于官方 `fla` 的 `gdn_fla_hybrid` `46.6k tok/s` 与 `transformer_rope` `56.9k tok/s`）。

---

## 三、实验 A1：标准共享词表 MQAR — 赢家消融、淘汰断崖与 V2 验证（3 种子）

配置：`V=1024` 单一共享词表、`d=128, L=4, H=4, W=32, C=32, M=96`（强制淘汰边界 `@M=32`）、训练 `T=128, kv=32`（`steps=2500, B=64`）、零样本外推 `4× (T=512, kv=48)` 与 `16× (T=2048, kv=64)`、`random_filler=False`、3 种子 `42, 123, 777`（原始数据：[`public_mqar_v2_audit_3seed.json`](../results/public_bench/public_mqar_v2_audit_3seed.json) 与 [`public_mqar_gdn_fla_fixed_1e3_3seed.json`](../results/public_bench/public_mqar_gdn_fla_fixed_1e3_3seed.json)）：

| 模型（`non_emb ≈ 0.85M`，3 种子 `mean ± std`） | `LR` | 槽位 `M` | `ID (T=128, kv=32)` | `4× (T=512, kv=48)` | `16× (T=2048, kv=64)` |
|---|---:|---:|---:|---:|---:|
| `gdn_fla` *(修复 `0.02` 初始化，扫参选 `3e-3`)* | `3e-3` | — | `22.8 ± 39.2%` | `13.6 ± 23.2%` | `8.5 ± 14.5%` |
| `gdn_fla` *(修复 `0.02` 初始化，补跑 `1e-3`)* | `1e-3` | — | `0.1 ± 0.1%` | `0.2 ± 0.0%` | `0.1 ± 0.0%` |
| `gdn_fla_hybrid` *(修复 `0.02` 初始化 + `1:1 SWA`)* | `1e-3` | — | `57.0 ± 41.0%` | `38.9 ± 35.4%` | `28.1 ± 27.7%` |
| `tri_memory_no_epi` *(V1 去掉 System 3 精确消融)* | `1e-3` | `0` | `86.4 ± 1.6%` | `34.2 ± 24.2%` | `17.4 ± 23.8%` |
| `tri_memory` *(V1 赢家本体)* | `3e-3` | `96` | `99.6 ± 0.6%` | **`99.4 ± 0.6%`** | `80.0 ± 0.6%` |
| **`tri_memory@M=32`** *(V1 强制淘汰 `M < kv`)* | `3e-3` | `32` | **`57.7 ± 0.7%`** | **`41.0 ± 0.5%`** | **`31.1 ± 1.2%`** |
| **`tri_memory_v2`** *(纯可微 V2，无 `@cons`)* | `1e-3` | `96` | **`99.6 ± 0.6%`** | `95.2 ± 4.7%` | **`92.0 ± 6.0%`** |
| **`tri_memory_v2@M=32`** *(纯可微 V2，强制淘汰，无 `@cons`)* | `1e-3` | `32` | **`99.2 ± 1.0%`** | **`93.4 ± 2.3%`** | **`81.1 ± 4.3%`** |
| `tri_memory_v2@M=32@cons` *(同权重 + 流式二次刷新消融)* | `1e-3` | `32` | `99.1 ± 0.8%` | `93.0 ± 2.9%` | `81.2 ± 4.5%` |

*(注：经第三轮审计勘误，本表原列出的“Phase 2 原 Kaiming `gdn_fla (3e-3)` `87.2 / 59.4 / 48.2%`”系误记的错误数字，已移除。Phase 2 原始 [`public_mqar_gdn_fla_3e3_3seed.json`](../results/public_bench/public_mqar_gdn_fla_3e3_3seed.json) 实测为 `96.3 ± 3.7% (ID) | 50.0 ± 21.2% (4×) | 33.4 ± 19.5% (16×)`，且其配置为 `L=2, kv=16, steps=3000`，与本表 `L=4, kv=32, steps=2500` 不同，不可直接同行混比。)*

### 关键实证结论（A1）
1. **预注册假设 H1 决定性成立**：
   - 在真实赢家本体上直接触发淘汰（`tri_memory@M=32`），准确率同样出现断崖式崩塌（`99.6% → 57.7%`、`99.4% → 41.0%`、`80.0% → 31.1%`），证实了 [`docs/16`](16_trimemory_theory_and_overflow_distillation.md) 的根因分析；
   - 纯可微 **`tri_memory_v2@M=32`**（零死参数、零推理期二次蒸馏）将淘汰边界提升 **`+41.5pp / +52.4pp / +50.0pp`**（`99.2% / 93.4% / 81.1%`），仅用 `1/3` 情景槽位（`M=32` vs `96`）就在 `16× (kv=64 = 2M)` 上小幅超过无约束 V1（`81.1%` vs `80.0%`）；无约束 `tri_memory_v2`（`M=96`）更是把 `16×` 进一步推至 **`92.0 ± 6.0%`**（`+12.0pp` vs V1）。
2. **`tri_memory_no_epi` 因果定位**：去掉 System 3 后，V1 的块均值 Gershgorin System 2 在 `16×` 跌至 `17.4 ± 23.8%`，证明 V1 的长程回忆主要来自 System 3，而 V2 通过“逐 token 写门控 WY + `p_zero` 防梯度饿死”真正激活了 System 2。
3. **外部审计对 `@cons` 的质疑被证伪式验证**：`tri_memory_v2@M=32@cons`（`93.0% / 81.2%`）与默认纯可微 `tri_memory_v2@M=32`（`93.4% / 81.1%`）在 3 种子上**统计无差异**（`s=42` `+1.8pp`、`s=123` `-0.7pp`），证实全部 `+50pp` 收益来自纯可微 V2 主体本身，流式二次刷新可彻底弃用。
4. **关于 `gdn_fla` 初始化与扫参的诚实观察**：统一 `N(0, 0.02)` + `o_proj` 缩放叠加仅 `600` 步 `{1e-3, 3e-3}` 扫参（未含 `1e-2`），在短步数合成 MQAR（`L=4, kv=32`）上将 `fla` 内部的 `q/k/v/g` 线性投影压小了 `~4×` 并放大了归纳头鞍点方差（`gdn_fla_hybrid` 单种子分别为 `96.0% / 14.3% / 60.8%`，`gdn_fla` 在 `3e-3` 仅 `22.8 ± 39.2%`），故合成 MQAR 上 `gdn_fla*` 的退化不代表官方 `fla` 的上限。

---

## 四、实验 A2 & A3：彻底消除 `0`-Filler 捷径（`random_filler=True`，3 种子）

所有背景填充符全部替换为从同一共享词表 `V=1024` 均匀采样的随机 token——`write_proj` 再也无法靠线性识别 token `0` 屏蔽干扰符。

### 4.1 实验 A2：`random_filler=True` MQAR（[`public_mqar_randfiller_3seed.json`](../results/public_bench/public_mqar_randfiller_3seed.json)）

| 模型（`random_filler=True`, `V=1024`, `steps=2500`, 3 种子） | 槽位 `M` | `ID (T=128, kv=32)` | `4× (T=512, kv=48)` | `16× (T=2048, kv=64)` |
|---|---:|---:|---:|---:|
| `transformer_rope` *($O(T)$)* | — | `99.1 ± 0.8%` | `60.3 ± 7.3%` | `12.5 ± 1.8%` |
| `gdn_fla_hybrid` *(修复初始化)* | — | `30.3 ± 9.7%` | `6.3 ± 1.8%` | `1.5 ± 0.3%` |
| `gdn_hybrid` | — | `1.8 ± 1.5%` | `0.6 ± 0.4%` | `0.3 ± 0.2%` |
| `tri_memory_no_epi` *(V1 去 System 3)* | `0` | `99.0 ± 0.9%` | `41.3 ± 6.1%` | `6.4 ± 0.5%` |
| `tri_memory` *(V1)* | `96` | `98.0 ± 3.4%` | `46.3 ± 1.0%` | `18.9 ± 1.1%` |
| `tri_memory@M=32` *(V1 强制淘汰)* | `32` | `47.8 ± 0.2%` | `17.1 ± 0.5%` | `6.8 ± 0.3%` |
| **`tri_memory_v2`** *(纯可微 V2)* | `96` | **`99.3 ± 0.4%`** | **`86.6 ± 2.7%`** | **`43.6 ± 2.8%`** |
| **`tri_memory_v2@M=32`** *(纯可微 V2，强制淘汰)* | `32` | **`92.5 ± 0.7%`** | **`67.2 ± 1.3%`** | **`36.3 ± 1.5%`** |

- **外部审计 #3 的担忧被直接证实**：在零 `0`-filler 捷径下，V1（`tri_memory`）训练期因无 `M` 约束，`write_proj` 把大量随机同词表干扰符写入 96 槽位，导致 `4×` 从 `99.4%` 暴跌至 `46.3%`（**反不如 `transformer_rope` `60.3%`**），`16×` 暴跌至 `18.9%`；`tri_memory@M=32` 更跌至 `47.8% / 17.1% / 6.8%`。
- **V2 在零捷径下依然建立显著净优势**：训练期可微 STE Top-K 压迫迫使 `write_proj` 借助前序 SWA 层学出**基于上下文结构的写入稀疏性**——`tri_memory_v2` 在 `4×` 达 **`86.6 ± 2.7%`**（`+40.3pp` vs V1、`+26.3pp` vs RoPE），`16×` 达 **`43.6 ± 2.8%`**（`+24.7pp` vs V1、`+31.1pp` vs RoPE）；即便是 `M=32` 强制淘汰的 `tri_memory_v2@M=32`（`67.2% / 36.3%`）也全面领先无约束 V1（`46.3% / 18.9%`）和全注意力 RoPE（`60.3% / 12.5%`）。
- **诚实边界**：当 `T=2048` 混入约 `1,920` 个同词表随机干扰符时，即使 V2 也会从 `random_filler=False` 的 `92.0%` 衰减至 `43.6%`，且标准 MQAR 仍将全部 KV 排列在序列前缀 `[0..2*kv-1]`（存在前缀位置边界特征），表明纯局部上下文过滤在极低信噪比与非前缀随机插入下仍有误写泄漏。

### 4.2 实验 A3：`random_filler=True` Stateful Key-Overwrite（`T=256`, 3 种子 — **H2 未通过，诚实负结果**）

配置：`T=256, kv=32 → 4× (T=1024, kv=48)`、`random_filler=True`、统一公平 `lr=1e-3, steps=3000`（原始数据：[`public_overwrite_randfiller_3seed.json`](../results/public_bench/public_overwrite_randfiller_3seed.json)）：

| 模型（`random_filler=True` Overwrite，3 种子） | `ID Acc` | `ID Overwrite` | `ID Stale Err` ↓ | `4× (T=1024, kv=48)` | `4× Stale Err` ↓ |
|---|---:|---:|---:|---:|---:|
| `transformer_rope` | `45.5 ± 5.8%` | `43.5 ± 7.0%` | `26.8 ± 2.2%` | `4.7 ± 0.7%` | `7.1 ± 1.8%` |
| `gdn_fla_hybrid` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.1%` | `0.1 ± 0.0%` |
| `tri_memory_no_epi` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.0 ± 0.0%` |
| **`tri_memory` *(V1, `M=96`)*** | **`67.8 ± 0.5%`** | **`71.8 ± 1.6%`** | **`3.5 ± 1.0%`** | **`21.7 ± 0.7%`** | **`0.2 ± 0.0%`** |
| `tri_memory@M=24` *(V1 强制淘汰)* | `18.1 ± 0.3%` | `20.6 ± 0.6%` | `1.2 ± 0.1%` | `5.7 ± 0.4%` | `0.1 ± 0.0%` |
| `tri_memory_v2` *(V2, `M=96`, 第 0 步丢弃)* | `46.5 ± 9.4%` | `42.8 ± 6.0%` | `21.0 ± 3.4%` | `19.9 ± 4.5%` | `9.8 ± 1.9%` |
| **`tri_memory_v2@M=24`** *(V2, 第 0 步硬限制)* | **`0.2 ± 0.0%`** | `0.2 ± 0.0%` | `0.3 ± 0.0%` | **`0.1 ± 0.1%`** | `0.2 ± 0.1%` |

- **负结果与精确归因**：**预注册假设 H2 在 3,000 步预算内被证伪（未通过）**。在同时叠加“160 个同词表随机干扰 + 16 组键覆写 + `T=256`”的极低信噪比考场上：
  - `gdn_fla_hybrid` 与 `tri_memory_no_epi` 全程停在 `0.1%`；
  - `tri_memory`（V1，无容量丢弃）在 `step 1500` 跨过相变点（并行训练 `97.3%`），流式 `M=96` 达 `67.8% / 21.7%`（`stale=3.5% / 0.2%`），但 `M=24` 仍暴跌至 `18.1% / 5.7%`；
  - `tri_memory_v2` 因**从第 0 步即开启静态 `60%` 容量丢弃**（`p_zero=0.25 + p_tight=0.35`），直到 `step 2200`（余弦学习率已大幅衰减）才勉强过相变（`46.5% / 19.9%`），而 `tri_memory_v2@M=24` 因第 0 步即叠加硬 `M=24` 上限导致 3,000 步内完全无法脱离初始鞍点（`0.2%`）。
- **明确暴露的设计局限**：静态第 0 步容量丢弃存在“早期相变延迟”副作用；在诱导头尚未形成前即大幅截断 System 3 会扼杀早期梯度信号。后续若要解决该边界，应检验“先无丢弃过相变、再线性退火 `p_zero / p_tight` 与 `M`”的课程调度（此为待验假设，本报告不作提前宣称）。

---

## 五、实验 B1：充分收敛版真实英文 WikiText-103（`streaming=True`）+ 多模板 Passkey（3 种子）

为彻底回应外部审计 #1 与 #4，本轮把 WikiText-103 预训练扩大至 **`29.5M` tokens**（`d=256, L=6, H=4, W=64, C=32, M=256`, `18.0M` 总参 / `5.15M` 非嵌入参, `steps=2400, B=24, T=512, lr=1.2e-3`），将 `PPL@512` 与 `PPL@1024` **全部强制走 `streaming=True`（严格受 `M=256` 约束）**，并将 Passkey SFT 增至 **`600` 步**且启用 **`--multi-template-passkey`**（4 种训练英文表述，额外在 **2 种训练期从未见过的留出英文表述**上做零样本泛化测试）。原始数据：[`public_wikitext103_v2_converged_3seed.json`](../results/public_bench/public_wikitext103_v2_converged_3seed.json)。

### 5.1 真实英文语言建模 PPL（全长严格 `streaming=True`）与吞吐（3 种子 `mean ± std`）

| 架构（`non_emb ≈ 5.15M`） | 预训练吞吐 *(T4)* | `Val PPL @ 512` ↓ *(`streaming=True`)* | `Val PPL @ 1024` ↓ *(`streaming=True`)* | 3 种子 `PPL@512` 明细 | 3 种子 `PPL@1024` 明细 |
|---|---:|---:|---:|---|---|
| `transformer_rope` *($O(T)$ KV)* | `57.0k tok/s` | **`60.64 ± 1.47`** | **`56.43 ± 1.83`** | `[62.11, 59.18, 60.65]` | `[58.11, 54.48, 56.71]` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k tok/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `[66.06, 65.11, 65.90]` | `[60.25, 59.88, 60.96]` |
| `gdn_fla_hybrid` *(修复初始化, $O(1)$)* | `46.6k tok/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `[64.60, 65.42, 65.12]` | `[58.75, 59.98, 59.98]` |
| **`tri_memory_v2`** *(Triton, $O(1)$ `M=256`)* | `28.5k tok/s` | **`62.89 ± 1.45`** | **`57.53 ± 1.65`** | `[62.36, 64.53, 61.79]` | `[56.57, 59.44, 56.58]` |

*\*注：`gdn_fla_hybrid` 在 `s=42` 包含约 `345s` 一次性 Triton autotune 磁盘缓存编译（该种子均值 `30.1k tok/s`），缓存后 `s=123 / 777` 稳态吞吐均为 `46.6k tok/s`。*

### 5.2 多模板 Passkey 精确匹配率（4 种见过表述 vs **2 种从未见过的新英文表述**，3 种子）

| 架构 | 见过模板 `512` (1×) | 见过模板 `1024` (2×) | 见过模板 `2048` (4×) | 见过模板 `4096` (8×) | **未见模板 `512`** | **未见模板 `1024`** | **未见模板 `2048`** | **未见模板 `4096`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer_rope` | **`100.0 ± 0.0%`** | `85.4 ± 4.8%` | `19.8 ± 11.0%` | `0.0 ± 0.0%` | `83.3 ± 18.3%` | `38.5 ± 9.5%` | `4.2 ± 4.8%` | `0.0 ± 0.0%` |
| `transformer_swa` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` |
| `gdn_fla_hybrid` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` |
| **`tri_memory_v2`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`93.8 ± 7.2%`** | **`89.1 ± 11.3%`** | **`72.9 ± 24.3%`** | **`70.8 ± 28.4%`** |

### 关键实证结论（B1）
1. **彻底进入充分收敛的长程建模区**：`transformer_rope`（`60.64 / 56.43`）在 3/3 种子上稳定领先纯滑窗 `transformer_swa`（`65.69 / 60.36`）`-5.05 / -3.93` PPL，且分布内 Passkey 3/3 种子均达 `100.0 ± 0.0%`，证明本轮对照完全摆脱了 Phase 2 的欠训练缺陷。
2. **同排布收敛对照确立 `tri_memory_v2` 相对 `gdn_fla_hybrid` 的真实英文净优势**：
   - 经初始化修复 + 1:1 SWA 混合排布 + `3×` 预训练（`29.5M` tok；不可与 Phase 2 `9.83M` tok 纯 6 层 `gdn_fla` 的 `188.4` 直接归因对比），官方 `gdn_fla_hybrid` 稳定收敛至 `65.05 ± 0.42 / 59.57 ± 0.71`（略优于 `SWA` `-0.64 / -0.79` PPL）；
   - 在严格 `streaming=True`（有界 `M=256 < 512, 1024`）约束下，**`tri_memory_v2` 在全部 3 个种子上同时优于同排布官方 `gdn_fla_hybrid`（均值 `-2.16` @512、`-2.04` @1024）和 `transformer_swa`（`-2.80 / -2.83`）**，收窄了与全注意力 `transformer_rope` 超过一半的差距（仅差 `+2.25` @512、`+1.10` @1024，且在 `s=42` 和 `s=777` 的 `PPL@1024` 上以 `56.57 / 56.58` 略胜 `RoPE` `58.11 / 56.71`）。*(注：本轮尚未在同一收敛配置下跑 `tri_memory_v2_no_scratch` 消融以剥离 System 2 与 System 3 各自贡献，该决定性消融已在下一轮闭环实验中补齐。)*
3. **跨长度与跨未见措辞的真实检索泛化**：
   - `tri_memory_v2` 在 4 种见过模板上 3/3 种子跨 `512 → 4096`（`16× M`）全部录得 **`100.0 ± 0.0%`**（零失败种子，完全消除了 Phase 2 250 步 SFT 的相变方差），而全注意力 `RoPE` 在 `2048 / 4096` 跌至 `19.8% / 0.0%`，`gdn_fla_hybrid` 在 600 步内仍为 `0.0%`；
   - 在 **2 种训练期从未见过的留出英文模板**上，`tri_memory_v2` 仍保持 **`93.8% → 89.1% → 72.9% → 70.8%`**（`s=777` 达 `100.0% → 96.9%`），而 `transformer_rope` 为 `83.3% → 38.5% → 4.2% → 0.0%`——排除了单一字面短语记忆假说，但需注意 6 种模板仍共享“5 个空格隔开单数字”的格式特征且 `2048/4096` 每种子评测 `32` 条序列。

---

## 六、实验 B2：`T=512 → 32,768` 流式显存与吞吐剖面（Tesla T4, `B=2`）

原始数据：[`public_vram_speed_v2_profile.json`](../results/public_bench/public_vram_speed_v2_profile.json)（`d=256, L=6, H=4, W=64, M=256, B=2`, FP16，`chunk=64` 流式解码）：

| 架构 | `T=512` 峰值显存 / 吞吐 | `T=4,096` | `T=16,384` | `T=32,768` | 状态复杂度 |
|---|---:|---:|---:|---:|---|
| `transformer_rope` | `43.68 MiB` / `6.49k/s` | `106.68 MiB` / `7.21k/s` | `367.84 MiB` / `6.82k/s` | `725.49 MiB` / `4.13k/s` | $O(T)$ 线性增长* |
| `transformer_swa` | `36.35 MiB` / `7.99k/s` | `36.35 MiB` / `7.35k/s` | `36.35 MiB` / `6.94k/s` | `36.35 MiB` / `7.06k/s` | $O(1)$ 恒定 |
| `gdn_fla_hybrid` | `35.94 MiB` / `4.39k/s` | `35.94 MiB` / `4.51k/s` | `35.94 MiB` / `4.92k/s` | **`35.94 MiB`** / `5.17k/s` | $O(1)$ 恒定 |
| `tri_memory` *(V1)* | `38.93 MiB` / `4.54k/s` | `38.93 MiB` / `4.63k/s` | `38.93 MiB` / `4.61k/s` | `38.93 MiB` / `4.27k/s` | $O(1)$ 恒定 |
| **`tri_memory_v2`** | **`38.93 MiB`** / `3.87k/s` | **`38.93 MiB`** / `3.49k/s` | **`38.93 MiB`** / `3.66k/s` | **`38.93 MiB`** / `3.67k/s` | **$O(1)$ 恒定** |

*\*显存与吞吐诚实备注（回应审计 #5）*：`transformer_rope` 在本仓库最小流式参考实现中每 64 步执行 `torch.cat` 拼接 KV Cache，其 `725.49 MiB` 峰值约含 `~1.8×` 的临时拼接分配（静态预分配 FP16 KV Cache 理论值为 `6 × 2 × 2 × 32768 × 256 × 2B = 384 MiB` + 激活开销），但即使按静态 KV 理论值计算，`tri_memory_v2` 的 `38.93 MiB` 在 `T=32K` 下仍保持 `~10×` 以上的真实常数级显存优势且随 `T` 继续线性拉大；而在 `B=2` 小批 `chunk=64` Python 循环下，V2 流式吞吐（`3.67k tok/s`）略慢于 V1（`4.27k`）与 `gdn_fla_hybrid`（`5.17k`），主要开销在每块调用纯 PyTorch `_wy_chunkwise`。

---

## 七、当前真实边界与下一步最具价值的研究问题

经过完整外部审计修复与本轮 6 组 3 种子公开实测，我们可以冷静给出 `TriMemory-V2` 当前**站得住的成果**与**未解决的真实短板**：

### 已站住的证据
1. **在真实英文充分收敛区（WikiText-103 `29.5M tok`, `streaming=True`）**：`tri_memory_v2` 以恒定 $O(1)$ 状态（`38.93 MiB`, `M=256`）在 3/3 种子上稳定领先修复初始化后的官方 `gdn_fla_hybrid`（`-2.16 / -2.04` PPL）与 `transformer_swa`（`-2.80 / -2.83` PPL），并在多模板 Passkey 上做到 **3/3 种子 `100.0%` 跨 `16× M`（`T=4096`）** 以及 **未见英文措辞 `70.8%` @4096**（同期 `RoPE` 与 `gdn_fla_hybrid` 均为 `0.0%`）。
2. **在强制淘汰边界与零捷径随机干扰考场上**：纯可微 `tri_memory_v2@M=32` 彻底消除了 V1 在标准 MQAR 上的 `M < kv` 断崖（`31.1% → 81.1%`），并在彻底取消 `0`-filler 捷径的 `random_filler=True` MQAR 上较 V1 净增 `+40.3pp @4× / +24.7pp @16×`（`86.6% / 43.6%` vs `46.3% / 18.9%`）。

### 明确暴露、尚未解决的 3 项短板
1. **静态第 0 步容量丢弃的相变延迟（实验 A3 负结果）**：在极低信噪比的 `T=256` `random_filler=True` Overwrite 上，从第 0 步即开启 `60%` 丢弃与硬 `M=24` 导致 `tri_memory_v2@M=24` 停在 `0.2%`；需在后续验证“先无约束过相变、再线性退火容量约束”的课程调度。
2. **预训练复杂度与吞吐瓶颈**：尽管 Triton 融合算子将 System 3 激活显存削减了 `7.40×` 并提速 `1.67×`，System 3 的块间查找 FLOPs 仍为 $O(T^2)$，且 System 2 的纯 PyTorch WY 循环尚未写成融合 Triton 内核，导致 18M WikiText-103 预训练速度（`28.5k tok/s`）仍慢于 `gdn_fla_hybrid`（`46.6k`）和 `RoPE`（`57.0k`）。
3. **规模化（Scaling）尚未检验**：本轮仅验证至 `18M` 参数 / `29.5M` tokens；`TriMemory-V2` 在 `100M–300M+` 参数、多亿 token、以及 RULER / BABILong 等公开长上下文套件上的缩放斜率仍有待更高算力验证。
