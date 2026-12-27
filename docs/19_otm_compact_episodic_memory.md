# 19. Phase 5：打穿 $O(T^2)$ 训练墙——指针间接块递推 $O(T \cdot M \cdot D)$ 紧凑情景记忆（`dual_memory_otm`）

> **方法论与口径声明**：本文所有实验数据均由脚本直接从 [`results/public_bench/`](../results/public_bench/) 中的 4 份新落盘原始 JSON（`public_otm_scaling_bench.json`、`public_mqar_randfiller_otm_3seed.json`、`public_wikitext103_otm_t512_3seed.json`、`public_wikitext103_otm_t2048_3seed.json`）及 Phase 3–4 对照 JSON 严格提取，**零未落盘控制台数字、零单种子榜单、零跨口径混排**。同时如实汇报所有正向实证、负向权衡（硬淘汰梯度截断）与等挂钟算力差距。

---

## 1. 背景与核心目标

在 Phase 4（[`docs/18`](18_triton_zero_quad_vram_synergy_and_curriculum.md)）完成第三轮审计闭环与奥卡姆剃刀消融后，我们定位出走向 `100M+` 参数与原生 `T ≥ 2048` 长序列预训练前的最后一道算法壁垒：
- `tri_memory_v2_no_scratch` 虽然已实现零 `[B, H, T, T]` 显存分配，但前反向仍维护 `[B, H, N_c, T]` 块-历史生存权矩阵，训练计算量仍为 **$O(T^2)$**、中间元数据显存仍为 **$O(T^2 / C)$**；
- 此外，训练期每块对全历史 `[0..t]` 重算全局 Top-$K$ 允许“此前已被淘汰的旧 token 在后续块重新复活”，与真实 $O(1)$ 流式推理的不可逆淘汰动力学存在轻微训练/推理不一致。

本阶段目标：**把二元记忆层（`SWA + 有界内容覆写情景 KV`）彻底重构为严格 $O(T \cdot M \cdot D)$ FLOPs、$O(T \cdot D + (T/C) \cdot M)$ 显存、且训练与流式推理位级一致的 `CompactEpisodicV3Layer`（架构名 `dual_memory_otm`）**，在 Tesla T4 上验证其 CUDA 数值等价、$T=512..8192$ 扩展律，并在 3 种子硬 `random_filler=True` MQAR、收敛版 WikiText-103（`T=512`）及原生 `T=2048` 长上下文 WikiText-103 上做正面实测。

---

## 2. 指针间接块递推 $O(T \cdot M \cdot D)$ 引擎设计

核心实现位于 [`src/ruleshift/public_bench/compact_ops.py`](../src/ruleshift/public_bench/compact_ops.py) 与 [`CompactEpisodicV3Layer`](../src/ruleshift/public_bench/models.py)。关键设计取消了任何 `[B, H, T, T]` 或 `[B, H, N_c, T]` 张量，仅维护紧致槽位指针 `bank_idx ∈ int32[B, H, N_c, M]` 与槽位权 `bank_w ∈ float32[B, H, N_c, M]`：

1. **零 Python 循环 5-Kernel Triton 引擎**（`compact_ops.py`）：
   - **Kernel 1 (`_compact_bank_build_fwd_kernel`, grid `(BH,)`)**：在单个 Triton 启动内遍历全部 $N_c - 1$ 块，仅对当前 $M$ 个活跃槽位计算内容覆写危险率（$O(C \cdot M \cdot D)$），并通过位打包 `uint64`（`(score_bits << 16) | (4095 - idx)`）调用 `tl.sort(..., descending=True)` 完成确定性 $M+C \to M$ 精确归并；同时支持训练期每头容量扰动 `m_eff_bh`（`p_tight=0.35`）与 Noisy Top-$M$ 探索抖动 `noise_scores`（`noise_std=0.05`）。
   - **Kernel 2 (`_compact_rbf_fwd_kernel`, grid `(BH, N_c)`)**：按 `bank_idx` 间接寻址读取 $K/V$ 的并行 Flash-style 球面 RBF 读核，总复杂度严格 $O(T \cdot M \cdot D)$。
   - **Kernel 3 (`_compact_rbf_bwd_kernel`, grid `(BH, N_c)`)**：单趟并行反传，计算 `dQ, dK_read, dV, dBankW, dBeta`。
   - **Kernel 4 (`_compact_wscan_bwd_kernel`, grid `(BH,)`)**：经 1 次向量化 `inv_all.scatter_` 构造逆槽位映射后，在单次 Triton 启动内反向扫描全部 $N_c - 1$ 块，精确传播覆写乘子链式梯度 `g_h` 与写入权重梯度 `dW_in`。
   - **Kernel 5 (`_compact_ow_bwd_kernel`, grid `(BH, N_c - 1)`)**：并行覆写反传，计算 `dK_ow, dW_ow, dEta, dTau`。
2. **与 $O(1)$ 流式推理精确等价**：`CompactEpisodicV3Layer.forward_streaming_chunk` 执行完全相同的不可逆 Top-$M$ 归并与 `epi_write_thresh=0.05` 过滤，彻底消除旧版 $O(T^2)$ 全局 Top-$K$ 的“淘汰后复活”训练/推理失配。
3. **单元测试覆盖**：[`tests/test_public_bench.py`](../tests/test_public_bench.py) 新增重度淘汰（`M=24 < T=128`, `epi_write_thresh=0.05`）并行/流式等价、严格因果性、零死参数检查与全部 7 个输入张量的有限差分梯度检验（全仓 `61 passed`，零告警）。

---

## 3. GPU 数值等价与 $T=512..8192$ 扩展律实测

> 数据来源：[`results/public_bench/public_otm_scaling_bench.json`](../results/public_bench/public_otm_scaling_bench.json)（Tesla T4，FP16 autocast，`C=32, M=256`，固定每步总 token 数 `B·T = 8,192`）。

### 3.1 CUDA 前反向 7 梯度与重度淘汰流式等价（`B=4, H=4, T=128, D=64, C=32, M=48`，含 `m_eff_bh` 与 `noise_scores`）

| 检验项 | `y` | `w_sum` | `dQ` | `dK` | `dV` | `dW` | `dBeta` | `dEta` | `dTau` | CUDA 重度淘汰流式差 *(`T=256, M=48`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 最大绝对误差 (`IEEE FP32`) | `7.75e-7` | `3.73e-9` | `1.72e-5` | `2.81e-5` | `9.54e-7` | `8.58e-6` | `1.57e-5` | `1.19e-6` | `5.77e-7` | **`1.67e-6`** |

### 3.2 单层前反向扩展（`D=256, H=4, C=32, M=256, B·T=8,192`）：旧版 $O(T^2)$ vs 新版 $O(T \cdot M)$

| 序列长度 `T` (`B`) | 旧版 `tri_v2_no_scratch` ($O(T^2)$) 耗时 / 吞吐 / 激活显存 | 新版 `compact_epi_v3` ($O(T \cdot M)$) 耗时 / 吞吐 / 激活显存 | 速度倍率 | 激活显存缩减 |
|---|---:|---:|---:|---:|
| `T=512` (`B=16`) | `26.74 ms` / `306.3k/s` / `135.9 MiB` | **`14.81 ms` / `553.0k/s` / `136.9 MiB`** | `1.81×` | `0.99×` |
| `T=1024` (`B=8`) | `34.78 ms` / `235.5k/s` / `154.0 MiB` | **`16.79 ms` / `488.0k/s` / `137.0 MiB`** | `2.07×` | `1.12×` |
| `T=2048` (`B=4`) | `62.39 ms` / `131.3k/s` / `190.4 MiB` | **`17.85 ms` / `458.8k/s` / `137.0 MiB`** | `3.50×` | `1.39×` |
| `T=4096` (`B=2`) | `114.56 ms` / `71.5k/s` / `263.9 MiB` | **`20.91 ms` / `391.8k/s` / `137.0 MiB`** | `5.48×` | `1.93×` |
| **`T=8192` (`B=1`)** | `208.16 ms` / `39.4k/s` / `414.0 MiB` | **`25.49 ms` / `321.4k/s` / `137.0 MiB`** | **`8.17×`** | **`3.02×`** |

- **关键验证**：在固定总 token 数下，单层激活显存从 `T=512` 到 `T=8192` 全程严格锁死 **`137.0 MiB`**（零平方项增长），`T=8192` 单层提速达 **`8.17×`**。
- *(诚实注记：单层合成输入使用各向同性随机键，多数 `sim < tau_ow` 会触发 `_compact_ow_bwd_kernel` 稀疏跳过；下文整机 18M 测速包含真实相关键覆写与完整前反向 + 优化器步，代表真实端到端开销。)*

### 3.3 全 18M 6 层整机训练步扩展（`d=256, L=6, H=4, W=64, C=32, M=256, B·T=8,192`，含 `AdamW`）

| 序列长度 `T` (`B`) | `transformer_rope` | `gdn_fla_hybrid` | `tri_memory_v2_no_scratch` ($O(T^2)$) | **`dual_memory_otm` ($O(T \cdot M)$)** | `otm` vs 旧版 $O(T^2)$ |
|---|---:|---:|---:|---:|---:|
| `T=512` (`B=16`) | `57.0k/s` (`143.7 ms`, `4920 MiB`) | `46.2k/s` (`177.3 ms`, `4944 MiB`) | `40.4k/s` (`202.8 ms`, `5047 MiB`) | `36.7k/s` (`223.1 ms`, `4992 MiB`) | `0.91×` (`-55 MiB`) |
| `T=1024` (`B=8`) | `53.4k/s` (`153.3 ms`, `4918 MiB`) | `44.7k/s` (`183.1 ms`, `4949 MiB`) | `31.8k/s` (`257.5 ms`, `5094 MiB`) | **`32.5k/s` (`252.4 ms`, `4997 MiB`)** | **`1.02×`** (`-97 MiB`) |
| `T=2048` (`B=4`) | `49.3k/s` (`166.1 ms`, `4919 MiB`) | `40.2k/s` (`203.6 ms`, `4967 MiB`) | `22.4k/s` (`364.9 ms`, `5197 MiB`) | **`29.4k/s` (`278.8 ms`, `5016 MiB`)** | **`1.31×`** (`-181 MiB`) |
| **`T=4096` (`B=2`)** | `42.5k/s` (`192.8 ms`, `4922 MiB`) | `34.0k/s` (`241.2 ms`, `5044 MiB`) | `14.5k/s` (`565.2 ms`, `5447 MiB`) | **`26.1k/s` (`314.2 ms`, `5090 MiB`)** | **`1.80×`** (`-356 MiB`) |

- **交叉点清晰可见**：`T=512` 下由于 5-kernel 块递推扫描与相关键覆写反传的固定常数开销略高于纯并行 `T=512` 分块，`dual_memory_otm` 略慢 `9%`；自 **`T=1024`** 起全面反超旧版 $O(T^2)$，至 **`T=4096`** 整机已领先 **`1.80×`** 且显存回落 `-356 MiB`（接近 `gdn_fla_hybrid` 的 `5044 MiB`）。
- **但仍须正视常数项速度差距**：在 T4 上 `dual_memory_otm` 仍慢于 `gdn_fla_hybrid`（`T=2048/4096` 为 `73%–77%`）与 `transformer_rope`（`T=2048/4096` 为 `60%–61%`），后续在 `sm_80+`（A100/L4）开启 `TF32` 并在 `_compact_bank_build_fwd_kernel` 合并小块扫描后仍有进一步提速空间。

---

## 4. 三大 3 种子核心任务实测（真实语言建模 + 硬合成诊断）

### 4.1 收敛版真实英文 WikiText-103（`T=512, B=24, 2400 steps = 29.5M tok`，强制 `streaming=True, M=256`）+ 多模板 Passkey

> 数据来源：[`public_wikitext103_otm_t512_3seed.json`](../results/public_bench/public_wikitext103_otm_t512_3seed.json) 对照 [`public_wikitext103_v2_converged_3seed.json`](../results/public_bench/public_wikitext103_v2_converged_3seed.json) 与 [`public_wikitext103_v2_ablation_3seed.json`](../results/public_bench/public_wikitext103_v2_ablation_3seed.json)（完全同超参、`seeds=42,123,777`）。

| 架构 | `non_emb` | 2400 步实训吞吐 | `Val PPL@512` ↓ *(`M=256`)* | `Val PPL@1024` ↓ *(`M=256`)* | 见过 4 模板 Passkey `512 / 1k / 2k / 4k` | **未见过 2 模板** Passkey `512 / 1k / 2k / 4k` |
|---|---:|---:|---:|---:|---|---|
| `transformer_rope` *($O(T)$ KV)* | `5.140M` | `57.0k/s` | **`60.64 ± 1.47`** `[62.11, 59.18, 60.65]` | `56.43 ± 1.83` `[58.11, 54.48, 56.71]` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` |
| `transformer_swa` *($O(1)$, $W=64$)* | `5.140M` | `55.0k/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` |
| `gdn_fla_hybrid` *($O(1)$)* | `5.156M` | `46.6k/s`* | `65.05 ± 0.42` `[64.60, 65.42, 65.12]` | `59.57 ± 0.71` `[58.75, 59.98, 59.98]` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` |
| `tri_memory` *(V1, 3-sys)* | `5.149M` | `31.3k/s` | `63.24 ± 0.32` | `57.45 ± 0.67` | `100.0 / 100.0 / 100.0 / 99.0%` | `91.1 / 84.4 / 81.2 / 75.0%` |
| `tri_memory_v2` *(Phase 3, 3-sys)* | `5.149M` | `28.5k/s` | `62.89 ± 1.45` | `57.53 ± 1.65` | `100.0 / 100.0 / 100.0 / 100.0%` | `93.8 / 89.1 / 72.9 / 70.8%` |
| `tri_memory_v2_no_scratch` *($O(T^2)$)* | `5.143M` | `43.1k/s` | `61.73 ± 0.06` `[61.78, 61.73, 61.66]` | `55.74 ± 0.29` `[55.51, 55.64, 56.07]` | `100.0 / 100.0 / 100.0 / 99.0%` | `87.0 / 81.2 / 76.0 / 65.6%` |
| **`dual_memory_otm` ($O(T \cdot M)$)** | `5.143M` | `36.7k/s` | **`61.86 ± 1.04`** `[60.90, 61.71, 62.97]` | **`55.69 ± 1.44`** `[54.47, 55.30, 57.28]` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** |

*\*注：`gdn_fla_hybrid` 的 `46.6k/s` 为 `s=123, 777` 稳态实训吞吐（含 `s=42` 首次 `fla` autotune 的 3 种子均值为 `41.1k/s`）。`dual_memory_otm` 流式剖面（`B=2`, `T=512 / 4096 / 32768`）状态显存严格锁定 **`38.55 / 38.55 / 38.55 MiB`**（`5.82k / 6.07k / 6.16k tok/s`）。*

- **核心结论**：
  1. 在将训练复杂度从 $O(T^2)$ 降至严格 $O(T \cdot M)$ 后，**`dual_memory_otm` 在真实自然语言上零退化**：`Val PPL@512 = 61.86 ± 1.04` 与旧版 $O(T^2)$ `61.73 ± 0.06` 持平，**3/3 种子大幅领先同排布官方 `gdn_fla_hybrid`（`-3.19 / -3.88` PPL）与 `transformer_swa`（`-3.83 / -4.67` PPL）**；
  2. 在 `2×` 外推 `Val PPL@1024` 上录得全场最低均值 **`55.69 ± 1.44`**（优于全注意力 `RoPE` 的 `56.43`，且 `s=42` 与 `s=123` 分别达 `54.47 / 55.30`）；
  3. 多模板 Passkey 见过模板 `512..4096`（`16× M`）3/3 种子全达 **`100.0 ± 0.0%`**，未见模板 `@4096` 达 **`77.1 ± 17.2%`**（`[93.8%, 59.4%, 78.1%]`，创全仓历史最高，同期 `RoPE` 与 `gdn_fla_hybrid` 均为 `0.0%`）。
  4. **诚实观察**：`dual_memory_otm` 的 3 种子 PPL 方差（`±1.04 / ±1.44`）高于旧版 $O(T^2)$ STE `tri_memory_v2_no_scratch`（`±0.06 / ±0.29`），反映了硬指针 Top-$M$ + 随机抖动比全局软阈值 STE 具有略高的优化轨迹随机性。

---

### 4.2 原生 `T=2048` 长上下文 WikiText-103 三臂正面对决（`M=256 = 8×` 训练期压缩，`B=6, 2400 steps = 29.5M tok`）

> 数据来源：[`results/public_bench/public_wikitext103_otm_t2048_3seed.json`](../results/public_bench/public_wikitext103_otm_t2048_3seed.json)（严格 `streaming=True` 评测 `Val PPL@2048` 与 `2×` 外推 `Val PPL@4096`，即对 `M=256` 构成 `8×` 与 `16×` 压缩）。

| 架构 | `non_emb` | 2400 步实训吞吐 | `Val PPL@2048` ↓ *(`M=256`, `8×` 压缩)* | `Val PPL@4096` ↓ *(`M=256`, `16×` 压缩)* |
|---|---:|---:|---:|---:|
| `transformer_rope` *($O(T)$ KV)* | `5.140M` | `50.4k/s` | **`72.71 ± 5.00`** `[77.65, 67.64, 72.84]` | `68.95 ± 5.59` `[74.57, 63.40, 68.86]` |
| `gdn_fla_hybrid` *($O(1)$)* | `5.156M` | `41.0k/s` | `72.85 ± 0.62` `[72.17, 73.00, 73.38]` | **`67.36 ± 0.51`** `[66.77, 67.66, 67.64]` |
| **`dual_memory_otm` ($O(T \cdot M)$)** | `5.143M` | `30.2k/s` | `73.31 ± 1.70` `[75.24, 72.67, 72.03]` | `68.04 ± 1.96` `[70.14, 67.70, 66.27]` |

- **极高信息量的相图发现（必须冷静解读）**：
  1. **高压缩比（`8× / 16×`）下三臂进入缠斗区**：与 `T=512`（`2×` 压缩，`dual_memory_otm` 大胜 `gdn_fla_hybrid` `-3.19 / -3.88` PPL）不同，当训练上下文拉长到 `T=2048` 且情景槽位仍保持 `M=256`（`8×` 压缩）时，`dual_memory_otm` 在 **2/3 种子（`s=123, 777`）上仍小胜 `gdn_fla_hybrid`（`72.67 vs 73.00`、`72.03 vs 73.38`）**、在 **2/3 种子（`s=42, 777`）与 `@4096` 均值上胜出全注意力 `RoPE`（`68.04 vs 68.95`）**，但因 `s=42` 偏高（`75.24 / 70.14`），3 种子均值略逊于 `gdn_fla_hybrid`（`+0.46 / +0.68` PPL），且方差（`±1.70 / ±1.96`）高于 `gdn_fla_hybrid`（`±0.62 / ±0.51`）。
  2. **根因诊断——跨词条槽位淤积（Zero Cross-Document Time-Decay）**：
     - `CompactEpisodicV3Layer` 当前只有**内容相似键覆写衰减**（`sim > tau_ow`），而没有**门控时间衰减**。
     - `T=512` 通常落在一篇 Wikipedia 词条内，无时间衰减正好保护全篇实体；而 `T=2048` 跨越了多篇拼接词条，前一篇词条的高权旧实体因与新词条键向量正交（`sim < 0.72`）而无法被覆写，在 `8×` 压缩下持续占用 256 个槽位；反观 `gdn_fla_hybrid` 的逐 token 指数衰减 `g_t` 能在主题切换时自然遗忘旧文档。
  3. **等挂钟算力现实**：在 `T=2048` 与 `29.5M` tokens 下，`dual_memory_otm`（`30.2k/s`）仍比 `gdn_fla_hybrid`（`41.0k/s`）慢 `26%`、比 `transformer_rope`（`50.4k/s`）慢 `40%`。

---

### 4.3 硬 `random_filler=True` MQAR（负向权衡诊断：硬指针淘汰的梯度截断）

> 数据来源：[`public_mqar_randfiller_otm_3seed.json`](../results/public_bench/public_mqar_randfiller_otm_3seed.json) 对照 [`public_mqar_randfiller_3seed.json`](../results/public_bench/public_mqar_randfiller_3seed.json)（`d=128, L=4, H=4, V=1024, T=128, kv=32, random_filler=True, 2500 steps`，3 种子）。

| 架构 | `lr` | `ID (T=128, kv=32)` | `4× (T=512, kv=48)` | `16× (T=2048, kv=64)` |
|---|---:|---:|---:|---:|
| `transformer_rope` | `1e-3` | `99.1 ± 0.8%` | `60.3 ± 7.3%` | `12.5 ± 1.8%` |
| `gdn_fla_hybrid` | `1e-3` | `30.3 ± 9.7%` | `6.3 ± 1.8%` | `1.5 ± 0.3%` |
| `tri_memory` *(V1)* | `3e-3` | `98.0 ± 3.4%` | `46.3 ± 1.0%` | `18.9 ± 1.1%` |
| `tri_memory_v2` *(3-sys + $O(T^2)$ STE)* | `1e-3` | `99.3 ± 0.4%` | **`86.6 ± 2.7%`** | **`43.6 ± 2.8%`** |
| `tri_memory_v2@M=32` *(3-sys + $O(T^2)$ STE)* | `1e-3` | `92.5 ± 0.7%` | **`67.2 ± 1.3%`** | **`36.3 ± 1.5%`** |
| **`dual_memory_otm`** *(2-sys + 硬 Top-$M$)* | `1e-3` | **`100.0 ± 0.1%`** | `38.9 ± 23.8%` `[27.5, 22.8, 66.3]` | `15.7 ± 12.8%` `[9.0, 7.7, 30.4]` |
| **`dual_memory_otm@M=32`** *(2-sys + 硬 Top-$M$)* | `1e-3` | `16.5 ± 27.9%` `[0.5, 0.4, 48.8]` | `7.6 ± 13.0%` `[0.1, 0.1, 22.6]` | `3.5 ± 5.9%` `[0.1, 0.1, 10.4]` |

- **清晰诚实的机理诊断**：
  1. 在稀疏监督（仅 7% 答案 token 有梯度）的合成 MQAR 上，`dual_memory_otm` 虽然以 **`100.0 ± 0.1%`** 稳稳学满分布内 `ID`（并显著高于同排布 `gdn_fla_hybrid` 的 `30.3%`），但 `4× / 16×` 外推显著退步于旧版三元 $O(T^2)$ STE `tri_memory_v2`（`38.9%` vs `86.6%`），且在极端强淘汰 `@M=32`（`32 < 64` 个 KV token）上 2/3 种子卡死在相变鞍点。
  2. 原因有二：(a) **硬指针 Top-$M$ 淘汰没有 STE 直通梯度**——被淘汰出 `bank_idx` 的 token 收到 `dW = 0`，在稀疏监督下很难靠 `noise_std=0.05` 自救；(b) **去掉了 System 2 线性回退**，在 `M=32 < 64` 物理溢出区没有线性兜底。
  3. 对比 §4.1 可见一个极为干净的边界：**在密集 LM 损失的自然语言预训练上，硬指针 $O(T \cdot M)$ + Noisy Top-$M$ 与全局 $O(T^2)$ STE 表现持平甚至更优（Passkey 未见模板 `77.1%` 创新高）；但在极稀疏奖励的硬溢出合成检索上，STE 直通梯度与 System 2 兜底仍有不可替代的价值。**

---

## 5. 结论、整机审计附注与迈向 `125M` 正式论文前的行动建议

1. **单层算法墙已打穿**：`compact_ops.py` 证明了有界内容覆写情景记忆可以在严格 **$O(T \cdot M \cdot D)$ FLOPs 与平直 $O(T \cdot D + (T/C) \cdot M)$ 显存** 下进行端到端反向传播（单层 `T=8192` 提速 **`8.17×`**，激活显存恒定 `137.0 MiB`；整机 18M 在 `T=4096` 提速 **`1.80×`**；CUDA 7 梯度精度 `10^-5`；重度淘汰流式误差 `1.67e-6`），且在真实英文 WT103 `T=512` 上以零退化保持了对 `gdn_fla_hybrid` 的 `-3.19 / -3.88` PPL 优势和 `77.1%` 未见模板 `4096` Passkey。
2. **代码审计发现的整机隐藏 $O(T^2)$ 瓶颈（来自偶数层 SWA）**：
   - 在表 3.3 中，`dual_memory_otm`（`4992 → 5090 MiB`，`+98 MiB`）与 `gdn_fla_hybrid`（`4944 → 5044 MiB`，`+100 MiB`）随 `T=512→4096` 同步出现平方级峰值显存增长，而采用 `is_causal=True` 的 `transformer_rope` 反而保持平直（`4920 → 4922 MiB`）。
   - 根因不在 `CompactEpisodicV3Layer`，而在于偶数层 `swa`（[`GatedCausalAttention`](../src/ruleshift/stream/models.py)）训练期仍显式构造 `int64[T, T]` 与 `bool[T, T]` 滑窗掩码并传给 SDPA（禁用 FlashAttention）。在扩至 `T=16K–32K` 长序列训练前，必须将其替换为真正的 $O(T \cdot W)$ FlashAttention / FlexAttention 滑窗核。
3. **迈向 `125M × 2.5B` FineWeb-Edu（`T=2048`）与正式 arXiv 论文前的 3 项关键拼图**：
   - **SWA 真 $O(T \cdot W)$ 滑窗核**：消除偶数层 `[T, T]` 掩码，使整机 `dual_memory_otm` 与 `gdn_fla_hybrid` 均实现平直 $O(T)$ 显存。
   - **可学习块级时间衰减 $\gamma_h \in (0.95, 1.0]$ + 梯度累积**：每头仅增 1 个标量，零额外矩阵乘、直接熔合进 `_compact_bank_build_fwd_kernel` 与 `_compact_wscan_bwd_kernel`，解决 §4.2 的 `T=2048` 跨文档占槽问题，同时以更大有效 batch size 消除 `B=6` 方差并在 `T=2048` 补跑 `transformer_swa` 与 Passkey 评测。
   - **`125M` FineWeb-Edu + RULER / BABILong 等挂钟算力对决**：在 A100（`sm_80`）开启 `allow_tf32=True`，与 `FlashAttention (YaRN-RoPE)` 及 `gdn_fla_hybrid` 在同 token 与同挂钟算力双口径下正面决出缩放斜率。

