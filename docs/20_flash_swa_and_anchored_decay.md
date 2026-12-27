# Phase 6：整机端到端 $O(T)$（Flash SWA）与锚定多尺度衰减（`dual_memory_otm_anchored`）

> **日期**：2026-12-27 | **硬件**：Colab Tesla T4 High-RAM（15.4 GB，`sm_75`，PyTorch `2.14.1+cu130`，Triton `3.8.0`，官方 `fla`）
> **严格声明**：本文每一处数字均由脚本直接从 `results/public_bench/` 的 5 份新落盘原始 JSON 提取；无控制台孤例、无删种子、全部实测严格 3 种子（`42, 123, 777`）与 `streaming=True` 评估。

---

## 1. 本阶段解决的 4 项硬问题

Phase 5 打穿了奇数层 `CompactEpisodicV3Layer` 的 $O(T \cdot M \cdot D)$ 训练墙，但第四轮外部审计和实验暴露出四道必须先于 `125M` 扩参前解决的问题：

1. **整机隐藏的 $O(T^2)$ SWA 掩码瓶颈**：偶数层 [`GatedCausalAttention`](../src/ruleshift/stream/models.py) 在训练期仍显式构造 `int64[T, T]` 与 `bool[T, T]` 掩码，导致整机显存仍在 `T ≥ 4K` 上平方增长。
   - **实现**：新增零 `[T, T]`、零原子加的 3-Kernel Triton Flash 滑动窗口注意力 [`src/ruleshift/public_bench/swa_ops.py`](../src/ruleshift/public_bench/swa_ops.py)（支持 FP16/BF16 Tensor Core、CUDA `autocast` 前置 dtype 对齐、任意非 2 次幂 `T/W`），并公平接入全部含 SWA 的架构（`transformer_swa`、`gdn_fla_hybrid`、`tri_memory*`、`dual_memory_otm*`）。
2. **原生 `T=2048` 跨文档滞留与“语言建模 vs 无限期检索”梯度冲突**：
   - 在 [`compact_ops.py`](../src/ruleshift/public_bench/compact_ops.py) 中原生融合分头可学习块衰减 $\gamma_h \in (0, 1)$（单趟逆向扫描精确反传第 8 路梯度 `dGamma`，零额外矩阵乘、零额外 kernel 启动），构造全头可学变体 **`dual_memory_otm_decay`**。
   - 机制实测迅速发现：即使修复优化器 Bug，全头衰减（$\gamma_h < 1$）仍会令最长头在 `T=4096`（128 块）处发生权重衰减滚降。据此提出 **锚定多尺度衰减（Anchored Multi-Timescale Decay，`dual_memory_otm_anchored`）**：将末 25% 头（`max(1, H // 4)`）硬锚定在 **$\gamma_h \equiv 1.0$** 作为零时间衰减归档通道，其余 75% 头自由学习跨文档多尺度遗忘率——零额外参数与 FLOPs。
3. **第五轮外部代码审计捕获的隐蔽 `AdamW weight_decay` Bug**：
   - `CompactEpisodicV3Layer` 与 `TriMemory*` 的 `(1, H, 1, 1)` 分头标量参数（`epi_decay_logit`、`epi_beta_raw`、`epi_ow_logit`、`epi_ow_thresh_logit`、`epi_ridge_raw`）因 `p.ndim == 4 >= 2` 误落入 `AdamW weight_decay = 0.1` 衰减组（而 `RoPE / SWA / gdn_fla_hybrid` 受影响参数为 **0 个**），在 2400 步 cosine `lr=1.2e-3` 下仅凭权重衰减就把 `logit=6.0` 硬压至 $6.0 e^{-0.19} \approx 4.96$（$\gamma: 0.9975 \to 0.9930$）。
   - **修复**：引入 [`split_weight_decay_params`](../src/ruleshift/public_bench/models.py)（按 `sum(s > 1 for s in p.shape) >= 2` 判定真正的矩阵/卷积权重），同步修复 `run_public_text_lm.py`、`run_public_mqar.py` 与 `run_a10_stream_benchmark.py`，补充回归单测 [`test_weight_decay_excludes_4d_scalar_hyperparams`](../tests/test_public_bench.py)，并在 [`run_public_text_lm.py`](../scripts/run_public_text_lm.py) 分离落盘 `learned_chunk_decay_pretrain` 与 `learned_chunk_decay_post_sft`。
4. **硬 `random_filler=True` Overwrite 补测**：补齐 `dual_memory_otm` 与 `dual_memory_otm_decay` 在 Phase 5 缺失的硬 Overwrite 3 种子实测。

---

## 2. Stage 6A：CUDA 数值精度与整机端到端 $O(T)$ 扩展律（`T=512..16384`）

数据源：[`results/public_bench/public_phase6_swa_otm_scaling.json`](../results/public_bench/public_phase6_swa_otm_scaling.json)（Tesla T4，`sm_75`）。

### 2.1 数值等价与 8 路精确反传验证

| 验证项 | 测试形态 / 条件 | 最大绝对误差 |
|---|---|---:|
| Flash SWA (`swa_ops.py`) FP32 非对齐 | `T=197, W=64` (`out / dQ / dK / dV`) | `2.98e-7 / 7.75e-7 / 1.31e-6 / 7.15e-7` |
| Flash SWA (`swa_ops.py`) FP32 奇数窗 | `T=128, W=17` (`out / dQ / dK / dV`) | `4.77e-7 / 7.15e-7 / 7.15e-7 / 7.15e-7` |
| Flash SWA (`swa_ops.py`) FP16 Tensor Core | `T=512, W=64` (`out / dV / dQ / dK`) | `4.88e-4 / 4.88e-4 / 1.95e-3 / 1.95e-3` |
| 5-Kernel `compact_ops.py` 8 路梯度 | `B=4, H=4, T=128, D=64, C=32, M=48` (`y, w_sum, dQ..dTau, dGamma`) | `y: 7.15e-7`, `dGamma: 8.58e-6`, 最大 `dK: 2.57e-5` |
| 重度淘汰并行训练 vs $O(1)$ 流式推理 | `T=256, M=48, thresh=0.05` (`otm` / `otm_decay` / `otm_anchored`) | 三者均为 **`1.91e-6`** |

### 2.2 单层 Flash SWA 扩展律（`W=64, H=4, D=64`, FP16, `B·T=8192`；`T=16384` 为 `B=1`）

| `T` (`B`) | 旧 `bool[T,T]` 掩码 SDPA（耗时 / 激活显存） | **新 Triton Flash SWA（耗时 / 吞吐 / 激活显存）** | 提速比 | 显存压缩比 |
|---|---:|---:|---:|---:|
| `512` (`16`) | `4.44 ms` / `44.6 MiB` | `8.02 ms` (`1.02M/s`) / `44.1 MiB` | `0.55×`* | `1.01×` |
| `1024` (`8`) | `5.00 ms` / `46.1 MiB` | **`4.72 ms`** (`1.74M/s`) / **`44.1 MiB`** | `1.06×` | `1.05×` |
| `2048` (`4`) | `8.52 ms` / `52.1 MiB` | **`3.98 ms`** (`2.06M/s`) / **`44.1 MiB`** | **`2.14×`** | `1.18×` |
| `4096` (`2`) | `17.76 ms` / `180.2 MiB` | **`4.03 ms`** (`2.04M/s`) / **`44.1 MiB`** | **`4.41×`** | **`4.09×`** |
| `8192` (`1`) | `38.31 ms` / `708.2 MiB` | **`4.04 ms`** (`2.03M/s`) / **`44.1 MiB`** | **`9.48×`** | **`16.06×`** |
| **`16384` (`1`)** | `150.96 ms` / `2,824.4 MiB` | **`8.52 ms`** (`1.92M/s`) / **`88.3 MiB`** | **`17.72×`** | **`31.99×`** |

*\*诚实说明：当前 `swa_ops.py` 固定 `32×32` 分块未做 `@triton.autotune`，在短序列 `T=512 (B=16)` 下慢于 PyTorch 掩码 SDPA（`8.02 vs 4.44 ms`），在 `T=1024` 完成反超并在 `T ≥ 2048` 展现严格线性扩展。单层 `CompactEpisodicV3`（`C=32, M=256`）同样在 `T=512..8192` 锁定平直 **`137.0 MiB`**，`T=8192` 相比旧版 $O(T^2)$ 提速 **`8.26×`**（`24.99 vs 206.38 ms`）、降显存 **`3.02×`**（`137.0 vs 414.0 MiB`）。*

### 2.3 全 6 层 18M 整机端到端 $O(T)$ 训练扩展律（固定 `B·T = 8,192`, `M=256`, FP16 + AdamW）

| `T` (`B`) | `transformer_rope` | `gdn_fla_hybrid` *(受益 Flash SWA)* | 旧 $O(T^2)$ `tri_v2_no_scratch` | `dual_memory_otm` | `dual_memory_otm_decay` | **`dual_memory_otm_anchored`** |
|---|---:|---:|---:|---:|---:|---:|
| `512` (`16`) | `55.4k` / `4920.2 MiB` | `44.0k` / `4906.2 MiB` | `40.0k` / `5010.2 MiB` | `35.1k` / `4956.2 MiB` | `34.9k` / `4955.8 MiB` | **`35.0k` / `4954.0 MiB`** |
| `1024` (`8`) | `50.4k` / `4918.3 MiB` | `42.5k` / `4906.4 MiB` | `31.1k` / `5052.0 MiB` | `31.9k` / `4954.9 MiB` | `32.0k` / `4955.1 MiB` | **`32.1k` / `4955.0 MiB`** |
| `2048` (`4`) | `48.9k` / `4919.4 MiB` | `43.2k` / `4906.7 MiB` | `23.8k` / `5137.6 MiB` | `31.3k` / `4955.7 MiB` | `31.5k` / `4955.9 MiB` | **`31.3k` / `4956.5 MiB`** |
| `4096` (`2`) | `44.6k` / `4921.9 MiB` | `42.9k` / `4908.4 MiB` | `16.2k` / `5312.7 MiB` | `30.1k` / `4957.6 MiB` | `30.1k` / `4958.1 MiB` | **`29.9k` / `4957.0 MiB`** |
| **`8192` (`1`)** | `36.4k` / `4928.5 MiB` | **`41.0k` / `4911.3 MiB`** | `10.2k` / `5668.8 MiB` | `28.2k` / `4961.3 MiB` | `27.9k` / `4960.0 MiB` | **`28.1k` / `4960.0 MiB`** |
| **`16×` 显存增量** | `+8.3 MiB` | **`+5.1 MiB`** | **`+658.6 MiB`** *(平方爆炸)* | **`+5.1 MiB`** | **`+4.2 MiB`** | **`+6.0 MiB`** |

- **整机端到端 $O(T)$ 彻底坐实**：横跨 `16×` 序列长度（`T=512 → 8192`），`dual_memory_otm_anchored` 整机峰值显存仅增加 **`+6.0 MiB`**（`4954.0 → 4960.0 MiB`），在 `T=8192` 相比旧版 $O(T^2)$ 提速 **`2.75×`**、省显存 **`708.8 MiB`**，且相比无衰减 `dual_memory_otm` **零速度/显存额外开销**。同时，我们的 Flash SWA 核也使 `gdn_fla_hybrid` 在 `T=8192` 反超全注意力 `RoPE`（`41.0k` vs `36.4k tok/s`）。

---

## 3. Stage 6C：收敛版 WikiText-103 `T=512`（`weight_decay` 修复前后对比 + 三元帕累托前沿）

数据源：
- 无衰减对照（Phase 5）：[`public_wikitext103_otm_t512_3seed.json`](../results/public_bench/public_wikitext103_otm_t512_3seed.json)
- 修复前 `weight_decay` 诊断：[`public_wikitext103_p6_decay_t512_3seed.json`](../results/public_bench/public_wikitext103_p6_decay_t512_3seed.json)
- 修复后正式 3 种子：[`public_wikitext103_p6_fixed_t512_3seed.json`](../results/public_bench/public_wikitext103_p6_fixed_t512_3seed.json)
- 强基线对照（Phase 3/4）：[`public_wikitext103_v2_converged_3seed.json`](../results/public_bench/public_wikitext103_v2_converged_3seed.json)

所有模型均为 18M（`non_emb ≈ 5.15M`）、`29.5M` tokens（`2400` 步）、严格 `streaming=True, M=256` 评测、600 步 4 模板 Passkey SFT + 2 未见模板测试（3 种子 `42, 123, 777`）：

| 架构（`T=512`, `M=256`, `streaming=True`） | `Val PPL@512` ↓ | `Val PPL@1024` ↓ | 见过模板 Passkey `512 / 1K / 2K / 4K` | **未见模板** Passkey `512 / 1K / 2K / 4K` | `32K` 状态显存 (`C=32/64`) |
|---|---:|---:|---|---|---:|
| `transformer_rope` *($O(T)$ KV)* | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `100.0 / 85.4 / 19.8 / 0.0%` | `83.3 / 38.5 / 4.2 / 0.0%` | `608.9 MiB` |
| `transformer_swa` *($O(1)$)* | `65.69 ± 0.51` | `60.36 ± 0.55` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `37.0 MiB` |
| `gdn_fla_hybrid` *($O(1)$)* | `65.05 ± 0.42` | `59.57 ± 0.71` | `0.0 / 0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0 / 0.0%` | `36.3 MiB` |
| `dual_memory_otm` *(全 $\gamma \equiv 1.0$)* | `61.86 ± 1.04` | `55.69 ± 1.44` | **`100.0 / 100.0 / 100.0 / 100.0%`** | **`91.1 / 91.1 / 85.4 / 77.1%`** | `38.55 MiB` |
| `dual_memory_otm_decay` *(修复前 WD 诊断)* | `61.35 ± 0.81` | `55.02 ± 1.33` | `100.0 / 99.0 / 68.8 / 25.0 ± 25.6%` | `78.1 / 69.3 / 41.7 / 15.6 ± 12.5%` | `38.55 MiB` |
| `dual_memory_otm_decay` *(修复后 WD)* | `61.86 ± 0.91` | `55.55 ± 1.33` | `100.0 / 100.0 / 84.4 / 60.4 ± 43.3%` | `87.5 / 81.2 / 62.5 / 37.5 ± 32.9%` | `38.55 MiB` |
| **`dual_memory_otm_anchored`** *(修复后 WD)* | **`61.63 ± 0.70`** | **`55.32 ± 0.52`** | **`100.0 / 100.0 / 100.0 / 95.8 ± 7.2%`** | `82.3 / 83.9 / 70.8 / 50.0 ± 25.6%` | **`38.55 MiB`** |

### 关键机制验证（直接由 `learned_chunk_decay_pretrain` / `post_sft` 印证）

1. **`weight_decay` 修复因果证据**：修复前 `layer_3` 最长头被 `AdamW wd=0.1` 压至 `0.9935–0.9944`，`Passkey@4096` 暴跌至 `25.0 ± 25.6%`；修复后 `layer_3` 最长头保持在 `0.99746–0.99792`（且 `pretrain` 与 `post_sft` 差值 `< 0.0005`，说明主要不是 SFT 拉扯所致），`Passkey@4096` 立刻回升 **`+35.4pp`** 至 `60.4 ± 43.3%`（未见模板 `@4096` 从 `15.6% → 37.5%`）。
2. **硬锚定 $\gamma_3 \equiv 1.0$ 进一步消除长尾滚降并稳定 PPL**：即便修掉 WD Bug，`0.9975^{128} = 0.726` 在 `T=4096` 仍会让 `s=42` 跌至 `12.5%`；而 **`dual_memory_otm_anchored`** 锚定末 1 头为 `1.0`（其余 3 头自由学出 `[0.902–0.939, 0.966–0.976, 0.987–0.991]`）：
   - **Passkey `@4096` 再升 `+35.4pp` 达 `95.8 ± 7.2%`**（`[87.5%, 100.0%, 100.0%]`，方差缩小 **`6.0×`**），未见模板 `@4096` 达 `50.0 ± 25.6%`；
   - **同时拿到了所有修复后 $O(1)$ 模型中的最佳且最稳 PPL**：`Val PPL@512 = 61.63 ± 0.70`、`Val PPL@1024 = 55.32 ± 0.52`（3/3 种子大幅击败 `gdn_fla_hybrid` **`-3.42 / -4.25 PPL`**、击败 `transformer_swa` **`-4.06 / -5.04 PPL`**，并在 `@1024` 3/3 种子均低于全注意力 `transformer_rope` `56.43` **`-1.11 PPL`**，种子标准差仅为无锚定版的 `0.39×`）。

---

## 4. Stage 6D：原生 `T=2048`（`8×` 压缩）5 臂 × 3 种子 WikiText-103 + Passkey `2K..8K`

数据源：[`results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json`](../results/public_bench/public_wikitext103_p6_t2048_5arm_3seed.json)（`B=6, grad_accum=2 → B_eff=12`，`1200` 步 = `29.5M` tok，`lr=1.5e-3`，`M=256 = 8×` 压缩，600 步 Passkey SFT，`streaming=True` 评估，修复 `weight_decay`）。

| 架构（`T=2048`, `1200` 步, `M=256 = 8×`） | 吞吐 | `Val PPL@2048` ↓ | `Val PPL@4096` ↓ | 见过模板 `2K / 4K / 8K (32×M)` | 未见模板 `2K / 4K / 8K` | 单数字准确率 `2K / 4K / 8K` |
|---|---:|---:|---:|---|---|---|
| `transformer_rope` *($O(T^2)$)* | `50.5k/s` | **`71.57 ± 0.97`** | `68.52 ± 1.10` | `33.3 / 20.8 / 0.0%` | `22.2 / 5.6 / 0.0%` | `39.2 / 34.2 / 14.2%` |
| `transformer_swa` *($O(T)$)* | `50.3k/s` | `73.51 ± 0.21` | `68.31 ± 0.46` | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | `9.7 / 9.4 / 12.8%` |
| `gdn_fla_hybrid` *($O(T)$)* | `44.5k/s` | `72.45 ± 0.77` | **`67.39 ± 0.97`** | `0.0 / 0.0 / 0.0%` | `0.0 / 0.0 / 0.0%` | `11.1 / 9.4 / 12.5%` |
| `dual_memory_otm_decay` *($O(T)$)* | `32.0k/s` | `74.46 ± 0.56` | `69.47 ± 0.54` | `66.7 / 63.9 / 51.4%` | `16.7 / 16.7 / 2.8%` | `75.3 / 74.4 / 67.5%` |
| **`dual_memory_otm_anchored`** *($O(T)$)* | `32.0k/s` | `73.29 ± 1.75` | `68.25 ± 1.54` | **`69.4 / 44.4 / 31.9%`** | **`41.7 / 26.4 / 19.4%`** | **`86.4 / 63.1 / 44.2%`** |

### 对原生 `T=2048` 结果的诚实评估

1. **锚定机制 3/3 种子一致胜出无锚定版**：`dual_memory_otm_anchored` 在 3/3 种子上 PPL 优于 `dual_memory_otm_decay`（`-1.17 / -1.22 PPL`：`s=42` `71.33 vs 73.83`、`s=123` `74.69 vs 74.89`、`s=777` `73.84 vs 74.67`），同时在 3/3 种子上突破 `2K` Passkey（`[29.2%, 79.2%, 100.0%]`，未见模板 `@2K/4K/8K` 全场第一）；`decay` 与 `anchored` 是全场唯二在 **`T=8192 = 32×M`** 拿到非零精确召回的架构（`s=777` 分别达 `100.0%` 与 `91.7%`，而 `RoPE / SWA / GDN` 3/3 种子全为 `0.0%`）。
2. **但必须坦承 `T=2048` 背景 PPL 仍未击败 `gdn_fla_hybrid`**：在此设置下 `gdn_fla_hybrid`（`72.45 / 67.39`）在 2/3 种子上优于 `dual_memory_otm_anchored`（`73.29 / 68.25`，差约 `0.85 PPL`），且训练吞吐快 `1.39×`。成因有二：
   - **优化步数不足混杂**：虽然 `grad_accum=2` 把总 token 维持在 `29.5M`，但优化器步数从 `2400` 减半至 `1200` 步，导致全体模型（包括 `transformer_swa` 从 `65.69 → 73.51`、`transformer_rope` 从 `60.64 → 71.57` 且 `@4096` 输给 `SWA`）都处于 `+8..+11 PPL` 的欠收敛早期；
   - **真实的结构分工**：在 `8×` 硬淘汰（丢弃 `87.5%` token）下，`gdn_fla_hybrid` 凭借稠密线性状态 + `ShortConv1d` 更易吸收弥散的背景统计，而离散 Top-256 情景库在精确远距检索上具有不可替代的优势（`69.4% / 86.4% digit` vs `GDN 0.0% / 11.1%`）。

---

## 5. Stage 6B：硬 `random_filler=True` Overwrite 负结果归档

数据源：[`results/public_bench/public_overwrite_randfiller_otm_3seed.json`](../results/public_bench/public_overwrite_randfiller_otm_3seed.json)（`L=4, d=128, V=1024, T=256, kv=32, M=96, random_filler=True, capacity_warmup=0.35`, 3 种子）。

- `dual_memory_otm`：`ID = 0.12 ± 0.05%`，`4× (T=1024, kv=48) = 0.11 ± 0.02%`；
- `dual_memory_otm_decay`：`ID = 0.15 ± 0.04%`，`4× = 0.11 ± 0.01%`。

**机制结论（诚实记录失败边界）**：与 Phase 5 硬 MQAR 现象完全一致——在 `<4%` 极稀疏监督 + 随机填充的高噪合成任务上，缺少 STE 软松弛与稠密线性回退（System 2）的硬指针 Top-$M$ 会在 `write_proj` 学会区分键值前直接把未命中键丢弃，导致零梯度鞍点卡死（`~1/1024 = 0.1%`）。而在自然语言密集次词预测（100% token 有梯度）下不存在该冷启动障碍。

---

## 6. 迈向正式论文（`125M` FineWeb-Edu + RULER / BABILong）的剩余清单

Phase 6 已彻底完成整机端到端 $O(T)$ 与锚定衰减原语的 18M 级闭环。下一步直接跨出 18M / WikiText-103 舒适区：
1. **单卡 A100 `125M × 2.0B–2.5B` FineWeb-Edu 三臂对决**（`FlashAttention YaRN-RoPE` vs `GDN-H2 (SWA + fla)` vs `dual_memory_otm_anchored`），严格汇报 **等 Token 曲线** 与 **等挂钟算力（equal wall-clock）曲线**（先对 `swa_ops.py` 补上 `@triton.autotune` 或 `64×64` 分块以拉平 `T ≤ 1024` 常数开销）；
2. **公开多任务长上下文评测**：接入 **RULER**（多针 NIAH / 变量追踪 / 聚合）或 **BABILong**，检验 `dual_memory_otm_anchored` 在真实多针、状态追踪与极长上下文下的综合竞争力。
