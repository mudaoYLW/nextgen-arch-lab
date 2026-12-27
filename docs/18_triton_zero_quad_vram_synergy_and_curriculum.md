# 18. 第三轮审计闭环、零 `[B,H,T,T]` Triton 加速、WikiText-103 协同消融与课程调度实测报告

> **日期**：2026-12-26  
> **硬件**：Google Colab Tesla T4（16 GB, FP16 AMP），全部实验已完成且 GPU 已彻底释放（`Active assignments: 0`, `Usage rate: 0.00/hr`）。  
> **原始数据**：[`results/public_bench/`](../results/public_bench/) 下 5 份新 3 种子/微基准 JSON（[`public_triton_v2_microbench.json`](../results/public_bench/public_triton_v2_microbench.json)、[`public_vram_speed_v2_static_kv_profile.json`](../results/public_bench/public_vram_speed_v2_static_kv_profile.json)、[`public_mqar_l4_rope_3e3_3seed.json`](../results/public_bench/public_mqar_l4_rope_3e3_3seed.json)、[`public_overwrite_randfiller_curriculum_3seed.json`](../results/public_bench/public_overwrite_randfiller_curriculum_3seed.json)、[`public_wikitext103_v2_ablation_3seed.json`](../results/public_bench/public_wikitext103_v2_ablation_3seed.json)）。全部主表与 3 种子实测指标均直接由脚本从原始 JSON 提取；§2.1 表格最右列单算子耗时、官方 `fla` 误差/耗时与 CUDA 流式等价校验来自同机 Tesla T4 诊断脚本日志（未单独落盘为 JSON）。

---

## 一、第三轮外部审计全部硬伤闭环清单

针对 Phase 3（[`b18c1df`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/b18c1df) 与 [`docs/17`](17_trimemory_v2_audit_and_results.md)）的第三轮逐行外部审计揪出了 6 项必须立即修正的文档、代码与对照缺口。全部项目均已在提交 [`723190d`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/723190d) 与 [`86d19e8`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/86d19e8) 及本轮 3 种子实测中完整闭环：

| # | 第三轮审计指出的问题 | 核查与代码/实验闭环 |
|---|---|---|
| 1 | `docs/17` L49/L63 错引 Phase 2 `gdn_fla` 为 `87.2 / 59.4 / 48.2%`（原始 JSON 实为 `96.3 / 50.0 / 33.4%` 且为 `L=2, kv=16`）；`README.md` 把 `L=2` RoPE 混入 `L=4` 表；`docs/17` 将 `6L 纯 gdn_fla@9.8M` 与 `hybrid@29.5M` 混比 | 已修正 `docs/17` 与 `README.md` 全部勘误；并补跑严格同配 `L=4, kv=32, V=1024` 的 3 种子 `transformer_rope (lr=3e-3)` 强基线（[`public_mqar_l4_rope_3e3_3seed.json`](../results/public_bench/public_mqar_l4_rope_3e3_3seed.json)：`99.7 ± 0.3% / 51.1 ± 2.1% / 10.0 ± 0.9%`） |
| 2 | `fused_overwrite_hazard` 为未接线死代码且硬编码 `0.72`，导致 `b18c1df` 的 `TriMemoryV2Layer.forward()` 仍在 eager 实例化 `[B,H,T,T]` | 升级 `fused_overwrite_hazard` 支持每头可学习 `tau_ow` 及精确 `dTau_ow` 反向并正式接入 `TriMemoryV2Layer.forward()`（端到端零 `[B,H,T,T]` 分配），同时新增 `fused_wy_state_scan` 与 `D≥64` 官方 `fla` `chunk_gated_delta_rule` 快速路径，并补齐 `triton_ops.py` 单测 |
| 3 | `_apply_ste_topk_capacity` 阈值 `tau` 未 `.detach()`；`forward()` 忽略 `epi_write_thresh=0.05` | 修复 `tau = (0.5 * (v_k + v_k1)).detach()`；在 `forward()` 中同步应用 `epi_write_thresh=0.05` 并新增 `epi_write_thresh=0.05` 严格流式等价单测（CUDA `max_diff = 9.54e-7`） |
| 4 | `GatedCausalAttention` 流式 `torch.cat` 虚增 `RoPE` 显存仅加脚注未改代码 | 新增预分配 `StaticKVCache`（零拷贝原地切片写入，并行/流式 `max_diff = 1.19e-6`），重测 `T=512..32,768` 真实显存与吞吐 |
| 5 | 收敛版 WikiText-103 缺少 `tri_memory_v2_no_scratch`（仅 `SWA + System 3`）与 V1 `tri_memory` 对照，无法判断 `-2.16` PPL 来自三元协同还是仅靠 `SWA + System 3` | 补跑 3 种子 `29.5M tok` 严格 `streaming=True` + 多模板 Passkey 消融（见第三节，得出极具分量的因果结论） |
| 6 | 硬 `random_filler=True` Overwrite（H2 失败）的“先无丢弃过相变、再线性退火容量约束”课程假设尚未验证 | 在 `run_public_mqar.py` 实现 `--capacity-warmup-frac 0.35` 并跑完 3 种子实测（见第四节） |

---

## 二、零 `[B,H,T,T]` Triton 融合算子、System 2 加速与 `StaticKVCache` 实测（Tesla T4）

### 2.1 三项 Triton 算子 CUDA 数值精度与工程发现（[`public_triton_v2_microbench.json`](../results/public_bench/public_triton_v2_microbench.json)）

在 Tesla T4（`B=4, H=4, T=128, D=64, C=32`）上实测对比了全部 3 个 Triton 算子在 **精确 IEEE FP32（`use_tensor_cores=False`）** 与 **动态块最大值缩放 FP16 Tensor Core（`use_tensor_cores=True`）** 下的前向/反向最大绝对误差（vs PyTorch eager FP32 参考）：

| 算子 | IEEE FP32 (`TC=False`, **默认**) 前向 / 反向最大误差 | 动态缩放 FP16 (`TC=True`) 前向 / 反向最大误差 | T4 单算子耗时 (`B=24, T=512`) `TC=False` vs `TC=True` |
|---|---|---|---|
| `fused_overwrite_hazard` *(含每头 `tau_ow`)* | `fwd 4.77e-7` · `dK/dW 9.54e-7` · `dEta 1.91e-6` · `dTau 1.86e-5` | `fwd 2.74e-3` · `dTau 2.29e-2` | **`6.73 ms`** vs `9.13 ms` (**`1.36×` 更快**) |
| `fused_episodic_rbf_attn` | `y 7.75e-7` · `w_sum 3.73e-9` · `dQ 2.48e-5` · `dK 2.29e-5` · `causal_dWa 9.54e-6` | `y 1.68e-3` · `dK 3.24e-2` | **`13.15 ms`** vs `20.10 ms` (**`1.53×` 更快**) |
| `fused_wy_state_scan` *(无 `fla` 时回退)* | `U_out 7.63e-6` · `M_fin 1.53e-5` · 全梯度 `≤ 1.22e-4` | `M_fin 2.29e-2` · `dDec 2.97e-1` | `11.69 ms` (仅扫描) |
| **`fla.ops.gated_delta_rule`** *(System 2 `D≥64` 快速路径)* | `y 3.04e-6` · `M 7.27e-6` · 全梯度 `dq/dk/dv/dg/db ≤ 2.91e-5` | — | **`9.88 ms`** vs eager WY `39.88 ms` (**`4.04×` 更快**) |

- **实测工程结论**：在 `32×32` 块尺寸与 T4 (`sm_75`) 上，动态缩放 FP16 Tensor Core 内循环里的逐块 `tl.max(tl.abs(...))` 规约开销大于矩阵乘节省，因此 **精确 IEEE FP32 反倒快 `1.36×–1.53×` 且精度高 4 个数量级**；同时，因 `TriMemory-V2` 的 System 2 与官方 `fla` `chunk_gated_delta_rule(scale=1.0, use_qk_l2norm_in_kernel=False)` 在数学上严格同构（最大误差 `3.04e-6`），接入该快速路径（无 `fla` 或 `D<64` 时自动回退到我们的融合 Triton WY 扫描）直接把 System 2 从 `39.88 ms` 压到 **`9.88 ms`**。
- **CUDA 并行 vs 流式严格等价（含 `epi_write_thresh=0.05` 与 `fla` 流式 `initial_state`）**：`transformer_rope (StaticKVCache)` `1.19e-6`、`tri_memory_v2` `9.54e-7`、`tri_memory_v2_no_scratch` `1.19e-6`。

### 2.2 端到端单层与完整 6 层 `18M` 预训练吞吐 / 峰值显存（`B=24, T=512`, FP16 AMP, Tesla T4）

- **单层前向 + 反向（`B=24, T=512, D=256, H=4, C=32`）**：
  - `tri_v1_eager`：`65.33 ms` | **`1,027.1 MiB`**
  - `tri_v2`（全融合零 `[B,H,T,T]` + `fla` System 2）：**`39.12 ms`（`1.67×` 提速）** | **`265.7 MiB`（`3.87×` 端到端激活显存削减）**
  - `tri_v2_no_scratch`（仅 System 3，零 System 2）：**`28.55 ms`（`2.29×` 提速）** | **`204.4 MiB`（`5.02×` 激活显存削减）**

| 完整 6 层 `18M` 架构（`B=24, T=512`，25 步均值） | 非嵌入参数 | 单步耗时 | 训练吞吐 | 相对 `gdn_fla_hybrid` | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| `transformer_rope` | `5,140,480` | `198.78 ms` | `61.8k tok/s` | `122.8%` | `8,425.6 MiB` |
| `transformer_swa` | `5,140,480` | `206.92 ms` | `59.4k tok/s` | `118.0%` | `8,427.8 MiB` |
| `gdn_fla_hybrid` | `5,155,672` | `244.18 ms` | `50.3k tok/s` | `100.0%` | `8,464.6 MiB` |
| `tri_memory` *(V1 eager)* | `5,149,384` | `377.76 ms` | `32.5k tok/s` | `64.6%` | `10,188.9 MiB` |
| **`tri_memory_v2`** *(零 `[B,H,T,T]` + `fla` Sys2)* | `5,149,396` | **`307.96 ms`** | **`39.9k tok/s`** | **`79.3%`** | **`8,840.5 MiB`** *(`-1,348 MiB` vs V1)* |
| **`tri_memory_v2_no_scratch`** *(仅 `SWA + Sys3`)* | `5,143,228` | **`274.35 ms`** | **`44.8k tok/s`** | **`89.1%`** | **`8,621.9 MiB`** *(`-1,567 MiB` vs V1)* |

### 2.3 真实 `StaticKVCache` `T=512 → 32,768` 流式显存与吞吐剖面（`B=2, chunk=64`, Tesla T4）

原始数据：[`public_vram_speed_v2_static_kv_profile.json`](../results/public_bench/public_vram_speed_v2_static_kv_profile.json)（已彻底消除 `transformer_rope` 此前每 64 步 `torch.cat` 的显存与拷贝虚增；注：`T ≥ 4K` 因传入 2D bool `attn_mask` 在 T4 触发 Math SDPA 回退，实测 `608.94 MiB` 包含约 `+214 MiB` 临时缓冲，静态 KV 本身理论值为 `384 MiB`，相对 `39.3 MiB` 仍具 `9.8×–15.5×` 真实显存差距）：

| 架构 | `T=512` 峰值显存 / 吞吐 | `T=4,096` | `T=16,384` | **`T=32,768`** | 状态复杂度 |
|---|---:|---:|---:|---:|---|
| `transformer_rope` *(预分配 `StaticKVCache`)* | `40.80 MiB` / `14.85k/s` | `85.47 MiB` / `15.17k/s` | `309.81 MiB` / `12.64k/s` | `608.94 MiB` / `7.73k/s` | $O(T)$ 线性增长且随长减速 |
| `transformer_swa` | `37.04 MiB` / `14.33k/s` | `37.04 MiB` / `15.25k/s` | `37.04 MiB` / `15.37k/s` | `37.04 MiB` / `15.15k/s` | $O(1)$ 恒定 |
| `gdn_fla_hybrid` | `36.34 MiB` / `9.65k/s` | `36.34 MiB` / `9.94k/s` | `36.34 MiB` / `9.99k/s` | `36.34 MiB` / `9.79k/s` | $O(1)$ 恒定 |
| `tri_memory` *(V1)* | `39.34 MiB` / `8.31k/s` | `39.34 MiB` / `8.59k/s` | `39.34 MiB` / `8.34k/s` | `39.34 MiB` / `8.54k/s` | $O(1)$ 恒定 |
| **`tri_memory_v2`** | `39.34 MiB` / `8.04k/s` | `39.34 MiB` / `7.72k/s` | `39.34 MiB` / `7.98k/s` | **`39.34 MiB` / `8.04k/s`** | **$O(1)$（显存省 `15.5×`，32K 已快于 `RoPE`）** |
| **`tri_memory_v2_no_scratch`** | `39.33 MiB` / `10.50k/s` | `39.33 MiB` / `10.56k/s` | `39.33 MiB` / `10.69k/s` | **`39.33 MiB` / `10.54k/s`** | **$O(1)$（显存省 `15.5×`，快于 `gdn_fla_hybrid` 与 `RoPE`）** |

---

## 三、决定性消融 C1：收敛版 WikiText-103（`29.5M tok`, `streaming=True`）上到底是谁在起作用？（3 种子）

为直接回答外部审计最尖锐的问题——“收敛版 WikiText-103 上 `-2.16 / -2.04` PPL 是来自 System 2 + System 3 的三元协同，还是单纯来自 `SWA + M=256` 稀疏内容覆写 KV（System 3）？”——我们在**完全一致的 `29.5M tok` 预训练（`d=256, L=6, H=4, W=64, M=256, steps=2400, B=24, T=512, lr=1.2e-3`, 严格 `streaming=True`）与 600 步多模板 Passkey SFT** 下补跑了 3 种子 **`tri_memory_v2_no_scratch`**（完全移除 System 2 GDN 且 `p_zero=0.0`）与 **`tri_memory`（V1）**。合并原始数据：[`public_wikitext103_v2_converged_3seed.json`](../results/public_bench/public_wikitext103_v2_converged_3seed.json) 与 [`public_wikitext103_v2_ablation_3seed.json`](../results/public_bench/public_wikitext103_v2_ablation_3seed.json)。

### 3.1 完整 6 架构真实英文语言建模 PPL（全长严格 `streaming=True`）与实训吞吐

| 架构（`non_emb ≈ 5.15M`，3 种子 `mean ± std`） | 实训吞吐 *(T4)* | `Val PPL @ 512` ↓ *(`M=256`)* | `Val PPL @ 1024` ↓ *(`M=256`)* | 3 种子 `PPL@512` 明细 | 3 种子 `PPL@1024` 明细 |
|---|---:|---:|---:|---|---|
| `transformer_rope` *($O(T)$ KV)* | `57.0k tok/s` | **`60.64 ± 1.47`** | `56.43 ± 1.83` | `[62.11, 59.18, 60.65]` | `[58.11, 54.48, 56.71]` |
| `transformer_swa` *($O(1)$, $W=64$)* | `55.0k tok/s` | `65.69 ± 0.51` | `60.36 ± 0.55` | `[66.06, 65.11, 65.90]` | `[60.25, 59.88, 60.96]` |
| `gdn_fla_hybrid` *($O(1)$)* | `46.6k tok/s`* | `65.05 ± 0.42` | `59.57 ± 0.71` | `[64.60, 65.42, 65.12]` | `[58.75, 59.98, 59.98]` |
| `tri_memory` *(V1, 3-sys, 无 STE Top-K)* | `31.3k tok/s` | `63.24 ± 0.32` | `57.45 ± 0.67` | `[62.88, 63.48, 63.36]` | `[56.68, 57.91, 57.77]` |
| `tri_memory_v2` *(Phase 3 版, 3-sys, `p_zero=0.25`)* | `28.5k → 39.9k`† | `62.89 ± 1.45` | `57.53 ± 1.65` | `[62.36, 64.53, 61.79]` | `[56.57, 59.44, 56.58]` |
| **`tri_memory_v2_no_scratch`** *(**仅 `SWA + Sys3`**, 零 GDN)* | **`43.1k tok/s`** | **`61.73 ± 0.06`** | **`55.74 ± 0.29`** | **`[61.78, 61.73, 61.66]`** | **`[55.51, 55.64, 56.07]`** |

*\*注：`gdn_fla_hybrid` 稳态缓存后 `46.6k tok/s`（含 `s=42` 首次编译为 `41.1k`）。†`tri_memory_v2` 的 WT103 成绩为 Phase 3（修复 `tau.detach()` 前）所跑，接入零 `[B,H,T,T]` + `fla` System 2 后 25 步微基准稳态吞吐为 `39.9k tok/s`。*

### 3.2 完整 6 架构多模板 Passkey 精确匹配率（4 见过模板 vs 2 未见新模板，3 种子）

| 架构 | 见过 `512` | 见过 `1024` | 见过 `2048` | 见过 `4096` | **未见 `512`** | **未见 `1024`** | **未见 `2048`** | **未见 `4096`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer_rope` | `100.0 ± 0.0%` | `85.4 ± 4.8%` | `19.8 ± 11.0%` | `0.0 ± 0.0%` | `83.3 ± 18.3%` | `38.5 ± 9.5%` | `4.2 ± 4.8%` | `0.0 ± 0.0%` |
| `transformer_swa` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` |
| `gdn_fla_hybrid` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` |
| **`tri_memory`** *(V1)* | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `99.0 ± 1.8%` | `91.1 ± 12.7%` | `84.4 ± 18.0%` | **`81.2 ± 20.5%`** | **`75.0 ± 20.5%`** |
| **`tri_memory_v2`** *(3-sys)* | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`93.8 ± 7.2%`** | **`89.1 ± 11.3%`** | `72.9 ± 24.3%` | `70.8 ± 28.4%` |
| **`tri_memory_v2_no_scratch`** | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `99.0 ± 1.8%` | `87.0 ± 10.0%` | `81.2 ± 14.9%` | `76.0 ± 13.0%` | `65.6 ± 19.5%` |

### 3.3 奥卡姆剃刀式因果发现（本轮最重要科学结论）

1. **在真实英文 WikiText-103 上，System 3 独自贡献了全部乃至超额的语言建模收益——不是三元协同**：
   - 彻底移除 System 2（GDN）且设 `p_zero=0.0` 后，更简洁的二元模型 **`tri_memory_v2_no_scratch`（`SWA + 容量约束内容覆写情景 KV`）** 录得全场 $O(1)$ 模型最低的 **`Val PPL@512 = 61.73 ± 0.06`** 与 **`Val PPL@1024 = 55.74 ± 0.29`**：
     - 3/3 种子大幅优于官方 `gdn_fla_hybrid`（**`-3.32` @512、`-3.83` @1024**）；
     - 3/3 种子大幅优于 V1 `tri_memory`（**`-1.51` @512、`-1.71` @1024**），证明训练期 STE Top-K 容量约束在自然语言 `M=256` 流式评估下确有实效；
     - 3/3 种子优于 Phase 3 完整版三元 `tri_memory_v2`（`-1.16` @512、`-1.79` @1024，且 `@512` 种子方差从 `±1.45` 降至 `±0.06`；*跨版本诚实备注：Phase 3 的 `tri_memory_v2` 尚未在修复 `tau.detach()` 与 `epi_write_thresh=0.05` 后重跑，故这部分方差收敛由“去掉 System 2 / `p_zero`”与“`tau.detach()` 修复”共同贡献，不可全归因于前者*）；
     - 在 `T=1024`（`2×` 预训练长度、`streaming=True, M=256`）上，仅凭 256 个内容覆写槽位的 **`tri_memory_v2_no_scratch`（`55.74 ± 0.29`）甚至在 3 种子均值上略胜 $O(T)$ 全注意力 `transformer_rope`（`56.43 ± 1.83`，`-0.69` PPL）**，同时实训吞吐达 **`43.1k tok/s`**（`gdn_fla_hybrid` 的 `92.5%`）、32K 流式吞吐达 **`10.54k tok/s`**（同时快于 `gdn_fla_hybrid` 与静态 KV `RoPE`）、显存低 **`9.8×–15.5×`**。
2. **未见模板 Passkey 的诚实权衡**：V1 `tri_memory`（`75.0 ± 20.5%` @4096）与完整 V2（`70.8 ± 28.4%`）在未见模板上略高于 `tri_memory_v2_no_scratch`（`65.6 ± 19.5%`），但三者均在误差棒内重叠且远胜 `RoPE` / `gdn_fla_hybrid`（`0.0%`）。
3. **清晰的两区架构相图**：
   - **稀疏显著长程区（`N_active ≤ M`，自然语言建模 & 长文本检索）**：**二元记忆（`SWA + 容量约束内容覆写情景 KV`）严格占优**——更简单、更快、PPL 更低、方差极小；
   - **硬容量溢出区（`N_active > M`，例如 MQAR `M=32 < kv=64`）**：情景槽物理容量封顶在 `M/kv = 50%`，此时 **System 2 线性联想记忆 + `p_zero` 协同训练** 才是不可替代的溢出兜底通道（在 `docs/17` 实验 A1 中把 `M=32` 的 `16×` 从 `31.1%` 拉升至 `81.1%`）。

---

## 四、决定性实验 C2：用容量预热课程救活硬 `random_filler=True` Overwrite（H2 复验，3 种子）

针对 `docs/17` §4.2 中 H2 未通过的根因诊断（“从第 0 步即开启静态 `60%` 容量丢弃在低信噪比下阻断归纳头脱离初始鞍点”），我们在**完全相同的配置**（`T=256, kv=32 → 4× T=1024, kv=48`, `random_filler=True`, `V=1024`, `steps=3000, lr=1e-3`, 3 种子 `42, 123, 777`）下，仅添加无额外参数的线性容量预热课程 `--capacity-warmup-frac 0.35`（前 `35%` 步 `cap_scale=0.0`，`35%→55%` 步线性升至 `1.0`，后 `45%` 步保持全额 `1.0`）。原始数据：[`public_overwrite_randfiller_curriculum_3seed.json`](../results/public_bench/public_overwrite_randfiller_curriculum_3seed.json) 对比 [`public_overwrite_randfiller_3seed.json`](../results/public_bench/public_overwrite_randfiller_3seed.json)：

| 模型（硬 `random_filler=True` Overwrite，3 种子） | 容量课程 | `ID Acc` | `ID Overwrite` | `ID Stale Err` ↓ | **`4× (T=1024, kv=48)`** | `4× Stale Err` ↓ | 3 种子 `4×` 明细 |
|---|---|---|---|---:|---:|---:|---|
| `transformer_rope` | — | `45.5 ± 5.8%` | `43.5 ± 7.0%` | `26.8 ± 2.2%` | `4.7 ± 0.7%` | `7.1 ± 1.8%` | `[4.3, 4.2, 5.5]` |
| `gdn_fla_hybrid` | — | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.0%` | `0.1 ± 0.1%` | `0.1 ± 0.0%` | `[0.1, 0.2, 0.0]` |
| `tri_memory` *(V1, `M=96`)* | 无 | **`67.8 ± 0.5%`** | **`71.8 ± 1.6%`** | **`3.5 ± 1.0%`** | `21.7 ± 0.7%` | **`0.2 ± 0.0%`** | `[21.2, 21.3, 22.5]` |
| `tri_memory@M=24` *(V1 强淘汰)* | 无 | `18.1 ± 0.3%` | `20.6 ± 0.6%` | `1.2 ± 0.1%` | `5.7 ± 0.4%` | `0.1 ± 0.0%` | `[5.4, 5.5, 6.2]` |
| `tri_memory_v2` *(Phase 3 静态第 0 步丢弃)* | 静态 `0.0` | `46.5 ± 9.4%` | `42.8 ± 6.0%` | `21.0 ± 3.4%` | `19.9 ± 4.5%` | `9.8 ± 1.9%` | `[14.9, 23.6, 21.2]` |
| `tri_memory_v2@M=24` *(Phase 3 静态硬限)* | 静态 `0.0` | `0.2 ± 0.0%` | `0.2 ± 0.0%` | `0.3 ± 0.0%` | `0.1 ± 0.1%` | `0.2 ± 0.1%` | `[0.1, 0.2, 0.1]` |
| **`tri_memory_v2` *(本轮预热课程)*** | **`warmup=0.35`** | **`64.7 ± 4.6%`** | **`66.5 ± 5.2%`** | `9.5 ± 3.8%` | **`40.5 ± 3.8%`** | `9.2 ± 5.8%` | **`[44.8, 37.8, 38.8]`** |
| **`tri_memory_v2@M=24` *(本轮预热课程)*** | **`warmup=0.35`** | **`27.3 ± 7.5%`** | **`22.4 ± 4.4%`** | `7.7 ± 3.5%` | **`14.5 ± 10.0%`** | `2.8 ± 2.3%` | `[22.4, 3.3, 17.9]` |

- **机理归因被直接验证，同时拆解诚实短板**：
  - 仅加入线性容量预热，`tri_memory_v2` 的 `ID` 从 `46.5%` 跃升至 `64.7 ± 4.6%`（`+18.2pp`，旧值污染减半 `21.0% → 9.5%`），**`4× (T=1024, kv=48)` 直接翻倍至 `40.5 ± 3.8%`**（`+20.6pp` vs 静态 V2 `19.9%`、`+18.8pp` vs V1 `21.7%`、`8.6×` vs `RoPE 4.7%`，3/3 种子零失败）；
  - **拆分 Retain vs Overwrite 诚实观察**：`4×` 的 `40.5%` 主要来自未覆写键保留率的大幅提升（`Retain = 54.8 ± 2.3%` vs V1 `19.3%`，`+35.5pp`），而被覆写键准确率提升温和（`Overwrite = 26.2 ± 6.0%` vs V1 `24.0%`，`+2.2pp`）且 `4× Stale Err = 9.2%` 仍高于 V1（`0.2%`）；
  - 强淘汰边界 `tri_memory_v2@M=24` 从静态 V2 的彻底塌缩（`0.2% / 0.1%`）救活至 **`27.3 ± 7.5% (ID) / 14.5 ± 10.0% (4×)`**，均值超过 V1 `@M=24`（`18.1% / 5.7%`, `2.54×`），但 `s=123` 仍出现较晚相变（`4×` 仅 `3.3%`）。

---

## 五、当前最清醒的定位与下一步真正值得投入的瓶颈

经过三轮严格外部审计、零 `[B,H,T,T]` 工程闭环与本轮决定性消融，项目的真实科研价值已非常清晰：

1. **真正站得住的核心原语**：不是复杂的三元堆叠，而是更简洁的 **`SWA + 容量约束内容覆写情景 KV`（`tri_memory_v2_no_scratch`）**——它在充分收敛的真实英文 WikiText-103 上以 `43.1k tok/s` 预训练、`10.54k tok/s` 32K 流式、`39.3 MiB` 恒定状态显存，跑出 **`PPL@512 = 61.73 ± 0.06 / PPL@1024 = 55.74 ± 0.29`**（全面领先同排布 `gdn_fla_hybrid` `-3.32 / -3.83` PPL，在 `1024` 略胜全注意力 `RoPE`），并在 `16× M`（`4096`）多模板 Passkey 上保持 `99.0%`（见过）与 `65.6%`（未见新表述）；而当且仅当任务进入 **`N_active > M` 硬溢出区** 时，叠加 System 2 线性状态 + 容量预热课程才有必要。
2. **仅剩的两大真壁垒（后续立项前提）**：
   - **长序列训练 FLOPs 从 $O(T^2)$ 降至 $O(T \cdot M)$**：目前零 `[B,H,T,T]` Triton 算子已解决训练显存并把 `T=512` 预训练推至 `gdn_fla_hybrid` 的 `89.1%`，但在 `T ≥ 4K` 长序列预训练上，仍需将 System 3 改为块级增量维护 Top-$M$ 活跃槽位表，彻底去掉 $O(T^2)$ FLOPs；
   - **真正的大规模验证（`100M–300M+` 参数 & 多亿 token + RULER / BABILong）**：在公开多任务长上下文基准与多倍参数规模上检验 `SWA + 内容覆写情景 KV` 的真实缩放斜率。
