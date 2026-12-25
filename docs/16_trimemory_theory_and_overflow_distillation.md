# 16 · TriMemory 理论推导、外部审计修正与 V2 容量协同设计（修订版预注册）

> **日期**：2026-12-25（基于外部代码审计修订，全部修订仍在**运行任何 V2 GPU 实验之前**完成并锁定）
> **前置实验数据**：[`docs/15_fair_audit_and_public_benchmarks.md`](15_fair_audit_and_public_benchmarks.md) · [`results/public_bench/`](../results/public_bench/)
> **科研规范声明**：严格执行 [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) 四条铁律（3 训练种子 `42/123/777` `mean ± std`、严格 1-Mixer-Per-Block 等参数量、公平初始化的官方基线对照、零夸张叙事）。

---

## 1. 外部审计核实清单（全部 7 项确认属实并已修正）

在提交报告 15 与初版报告 16 后，外部逐行代码与原始 JSON 审计指出了 7 处真实存在的实验混杂与理论漏洞。经逐项核对代码与 JSON，**全部 7 项均属实**，现公开记录并在启动 V2 GPU 实验前一次性修清：

1. **官方 `gdn_fla` 初始化失配 Bug（`models.py:616`）**：旧版 `PublicSequenceLM.__init__` 对自研层做了 `N(0, 0.02)` + `o_proj * 1/√(2L)`，却显式跳过了 `gdn_fla`；而 `OfficialFLAGatedDeltaNetWrapper` 单独实例化 `fla.layers.GatedDeltaNet`，未走 HF `GatedDeltaNetPreTrainedModel._init_weights`，导致其 Linear 投影滞留在 PyTorch 默认 Kaiming 尺度（大 `3–5×`）且 `o_proj` 未缩放，直接拖垮 `gdn_fla` 的 WikiText-103 PPL（`188.4 ± 9.1`）与 MQAR/Overwrite 方差。**已修复**：对全部模型（含 `gdn_fla` 与 `gdn_fla_hybrid`）统一执行 `N(0, 0.02)` Linear 初始化与 `o_proj` 残差缩放（保留 `A_log / dt_bias / ShortConv`）。
2. **缺少赢家本体消融（`tri_memory_no_epi` 与 `tri_memory@M=32/@M=24`）**：旧版淘汰压力测试仅跑在 `tri_memory_wy` 上，未测赢家本体 `tri_memory@M=32/@M=24`，亦缺 `tri_memory_no_epi`。**已补齐**。
3. **MQAR / Overwrite 未测 `random_filler=True`**：旧版 `public_mqar_v1024_3seed.json` 与 `public_overwrite_v1024_3seed.json` 中 `"random_filler": false`，背景填 token `0` 仍留有写门控捷径。**已纳入本轮必跑对照**。
4. **WikiText-103 `PPL@512` 存在 `streaming=False` 不对称 + `9.83M` tokens 欠训练 + Passkey 单模板 250 步欠拟合**：旧版 `PPL@512` 走并行 `forward()`（无 `M=256` 限制），且 `9.83M` tokens 处纯滑窗 `transformer_swa`（`135.01`）仍优于全注意力 `transformer_rope`（`137.67`）。**已修复**：`val_ppl_512` 改为严格 `streaming=True`；新增 6 模板多句式 Passkey（4 训练 / 2 未见测试模板）；后续长训拉至 `transformer_rope` 明显优于 `transformer_swa` 且 3/3 种子分布内 Passkey 收敛。
5. **32K 显存/速度剖析存在实现偏差，且并行训练仍为 $O(T^2)$ 计算**：旧版 `GatedCausalAttention` 每 64 token `torch.cat` 一次 KV Cache 虚增了约 `1.8×` 峰值显存；`gdn_fla` 的 64-token Python 循环限制了其原生 Triton 速度；且 `TriMemory` 并行训练仍是 $O(T^2)$ 计算量（Flash 风格 Triton 算子将 System 3 HBM 读写从 $O(T^2)$ 降至 $O(T \cdot N_c)$、省 `7.4×` 激活显存，但计算复杂度仍为 $O(T^2)$，不是 $O(T)$）。
6. **初版报告 16 存在 3 处理论/设计漏洞（已全部修订）**：
   - 删去错误套用于多头模型的“单头秩-$d_h$ 硬上界命题”（实测 `gdn_fla seed=777` 在 `H=4, d_h=32` 下已达 `kv=48: 73.0% > 32/48`、`kv=64: 55.0% > 32/64`）；
   - 删除 V2 中仅在 `@torch.no_grad()` 推理期使用的**死参数 `cons_logit`**，默认关闭非参数流式二次写入（`v2_evict_consolidate=False`，仅作为独立 `@cons` 消融），保证 100% 参数可微且训练/推理语义一致；
   - 将魔法常数 `0.72` 替换为每头可学习余弦覆写阈值 $\tau_{\text{ow}} = 0.35 + 0.55\sigma(\theta_{\text{ow}}) \in (0.35, 0.90)$（初始化于 `0.72`）。
7. **开箱单测环境 Bug（`tests/sts2/conftest.py:20`）**：`importlib.util.find_spec("ppo.e2e")` 在未安装父包 `ppo` 时抛 `ModuleNotFoundError`。**已用 `_has_module()` 安全捕获修复**。

---

## 2. TriMemory 形式化数学推导与学术谱系定位

> **学术定位**：`TriMemory` 属于 **“局部滑窗注意力（SWA）+ 连续快权重线性状态（Gated DeltaNet）+ 有界可淘汰情景 KV”** 混合序列架构谱系（相关工作包括 Compressive Transformer、Infini-attention、H2O/SnapKV、Samba、GDN-H2）。其核心辨识度在于：**内容相似度驱动的连续覆写危险率（Overwrite Hazard）+ 线性/情景无环并联精度融合**。

### 2.1 层结构与无环贝叶斯融合（Cycle-Free Bayesian DAG）

对于输入序列 $U = (u_1, \dots, u_T) \in \mathbb{R}^{T \times D}$ 与注意力头 $h \in \{1, \dots, H\}$（头维 $d_h = D/H$）：

$$
q_t = \frac{W_q u_t}{\|W_q u_t\|_2 + \epsilon}, \qquad
k_t = \frac{W_k u_t}{\|W_k u_t\|_2 + \epsilon}, \qquad
v_t = W_v u_t \in \mathbb{R}^{d_h}, \qquad
w_t = \sigma(W_w u_t + b_w) \in (0, 1).
$$

偶数层为局部滑动窗口注意力 `SWA`（System 1，窗口 $W$）；奇数层并联 System 2 与 System 3 并共享同一平稳值投影 $v_t$（避免参数状态与非参数缓存互相写残差的循环反馈）：

1. **System 2（连续压缩线性状态 $M_t \in \mathbb{R}^{d_h \times d_h}$）**：
   $$
   M_t = a_t M_{t-1} + \beta_t \big(v_t - a_t M_{t-1} k_t\big) k_t^\top, \qquad
   y_{\text{lin}, t} = M_t q_t.
   $$
2. **System 3（有界内容覆写情景库 $\mathcal{B}_t = \{(k_i, v_i, \tilde{w}_i)\}_{i=1}^{M}$）**：
   当新写入键 $k_t$ 与历史槽位 $k_j$ 相似度超过可学习阈值 $\tau_{\text{ow}, h} \in (0.35, 0.90)$ 时施加单调覆写危险率：
   $$
   h_{t \to j} = \eta_{\text{ow}, h} \, w_t \cdot \mathrm{ReLU}\!\left(\frac{3}{1 - \tau_{\text{ow}, h}}\big(k_t^\top k_j - \tau_{\text{ow}, h}\big)\right), \qquad
   \tilde{w}_j \leftarrow \tilde{w}_j \exp\!\Big(-\!\sum_{t \in \text{chunk}} h_{t \to j}\Big).
   $$
   读取采用球面 RBF 核 $\kappa(q_t, k_j) = \exp(\beta_{\text{epi}, h}(q_t^\top k_j - 1))$：
   $$
   W_t = \sum_{j=1}^{M} \tilde{w}_j \kappa(q_t, k_j), \qquad
   y_{\text{epi}, t} = \frac{\sum_{j=1}^{M} \tilde{w}_j \kappa(q_t, k_j) v_j}{W_t + \epsilon}.
   $$
3. **精度加权融合（Precision-Weighted Bayesian Readout）**：
   $$
   \alpha_t = \frac{W_t}{\lambda_h + W_t} \in [0, 1), \qquad
   y_t = \alpha_t \, y_{\text{epi}, t} + (1 - \alpha_t) \, y_{\text{lin}, t}.
   $$

### 2.2 多头线性状态的实际容量-干扰权衡（修正版）

对于 $H$ 个独立头的线性矩阵 $\{M^{(h)} \in \mathbb{R}^{d_h \times d_h}\}_{h=1}^H$，**理论总线性秩为 $H d_h$（而非单头 $d_h$）**。例如在 Exp 1（`H=4, d_h=32`）中总单层线性秩为 `128 > 64`，因此单头 `32/N` 并**不是**多头模型的理论硬天花板——事实上官方 `gdn_fla` 的 `seed=777` 在 `kv=48` 达到了 `73.0%`（高于 `32/48=66.7%`）、在 `kv=64` 达到了 `55.0%`（高于 `32/64=50.0%`）。

线性状态模型在长序列外推（`T=128 → 2048`）与动态覆写上的真正困难来自两项叠加因素：
1. **跨头键路由与衰减耦合**：要把 $N > d_h$ 个随机键无碰撞地分配到 $H$ 个不同头的正交子空间里，同时在长距离干扰 token 中维持接近 $1$ 的保持率 $a_t$，优化难度显著增大（表现为跨种子方差大，且一旦键路由未完全解耦，单头内 $N_{\text{head}} > d_h$ 仍会产生非零最小二乘串扰 $\ge \max(0, 1 - d_h/N_{\text{head}})$）；
2. **System 3 的定位**：情景库用显式非线性球面核在每头内部直接提供最多 $M$ 个低串扰精确槽位与显式内容覆写衰减，使高精确度回忆更容易稳定习得；其代价是**受限于槽位上限 $M$（溢出时必须由 System 2 承接）以及 $O(T^2)$ 并行训练计算复杂度**。

---

## 3. 容量溢出悬崖（`M < N_active`）的三重根因诊断

1. **梯度饿死（System 3 屏蔽 System 2）**：由于 $\partial \mathcal{L}/\partial y_{\text{lin}, t} = (1 - \alpha_t)\,\partial \mathcal{L}/\partial y_t$，训练期 $N_{\text{train}} \le M_{\text{train}}$ 时 $\alpha_t \to 1 \implies 1 - \alpha_t \to 0$，System 2 几乎收不到联想检索梯度；测试期发生淘汰使 $\alpha_t \to 0$ 时被迫回退到未充分训练的 $y_{\text{lin}, t}$。
2. **训练-推理容量失配导致写门控 `w_t` 缺乏稀疏竞争**：旧版并行 `forward()` 忽略 `epi_bank_size = M`（等价 $M_{\text{train}} = T$），填充/查询 token 即使输出高 $w_t$ 也无损失惩罚；流式推理强制截断至 $M$ 后，无关 token 占满槽位并挤出真实键值。
3. **`ShortConv1d(k=4)` + `SiLU` 引起的正卦限坍缩与跨边界键涂抹**：在 `TriMemoryWYLayer` 中，对 `q/k/v` 先卷积再 `SiLU` 导致球面键聚集在正卦限并混入左邻上下文，削弱覆写键匹配。

---

## 4. `TriMemory-V2` 精简可微设计（零死参数、训练-推理一致）

`TriMemoryV2Layer`（[`src/ruleshift/public_bench/models.py`](../src/ruleshift/public_bench/models.py#L469-L725)）彻底移除不可微死参数，所有权重均在训练期直接接收梯度：

1. **全超球面锐利键投影 + 可学习覆写阈值 $\tau_{\text{ow}, h}$**：保留无卷积、无 `SiLU` 的完整球面归一化 $q_t, k_t \in \mathbb{S}^{d_h - 1}$，并以可学习每头阈值 $\tau_{\text{ow}, h} = 0.35 + 0.55\sigma(\theta_{\text{ow}, h})$ 替代固定 `0.72`。
2. **写门控逐 Token 精确 WY Gated DeltaNet（System 2）**：
   $$
   \log a_t = w_t \cdot \log\sigma(W_a u_t + b_a), \qquad
   \beta_t = 2 \, w_t \, \sigma(W_\beta u_t + b_\beta),
   $$
   无关 token（$w_t \to 0$）对连续状态 $M_t$ 产生零衰减与零写入干扰；写入 token 执行精确逐 token Householder Delta 更新。
3. **训练期三态容量协同（Capacity-Scheduled Co-Training + STE Top-$K$）**：
   - `p_zero = 0.25`：每 `(batch, head)` 以 25% 概率置 $\alpha = 0$，强制 System 2 在相同 `(q, k, v)` 空间内独立满血训练；
   - `p_tight = 0.35`：随机采样紧容量 $K \sim \mathrm{Uniform}[\max(4, \min(M,T)/16),\; \min(M, T/3)]$，施加对称阈值直通估计器（STE）Top-$K$ 掩码，迫使 `write_proj` 在填充与事实之间竞争稀疏排序，同时把被挤出查询的残差梯度直接导入 System 2；
   - `p_full = 0.40`：按硬上限 $\min(M, T)$ 截断，校准满槽位精确回忆与 $\alpha_t$。
4. **System 3 融合 Triton 算子（[`src/ruleshift/public_bench/triton_ops.py`](../src/ruleshift/public_bench/triton_ops.py)）**：
   - 在 CUDA 上以 FlashAttention 风格分块计算球面 RBF 注意力前/反向（零原子加），已于 Tesla T4 实测与 eager 数值误差 `< 6e-6`、System 3 前+反向提速 `1.67×`、峰值激活显存降低 `7.40×`（`704.5 → 95.3 MiB`）。
   - **复杂度诚实声明**：该算子将 System 3 的 HBM 读写由 $O(T^2)$ 降至 $O(T \cdot N_c)$，但**并行训练计算量（FLOPs）仍为 $O(T^2)$**，不宣称训练期 $O(T)$ 计算复杂度。
5. **可选非参数流式淘汰刷新（默认关闭，仅作独立消融 `@cons`）**：默认 `v2_evict_consolidate=False`，确保训练与流式推理完全一致；仅在显式指定 `@cons` 时测试无参数固定步长 $\eta = 0.5$ 的流式淘汰二次写入是帮手还是干扰。

---

## 5. 修订后的预注册可证伪验证清单（3 种子 GPU 实测）

1. **公平基线修复验证**：在修复初始化后重测 **`gdn_fla`（fixed init）** 与 **`gdn_fla_hybrid`（`SWA + 官方 fla GDN`）**，并在赢家本体上补齐 **`tri_memory_no_epi`** 与 **`tri_memory@M=32 / @M=24`** 消融。
2. **干掉 `0`-filler 捷径（`random_filler=True`）**：在 Official MQAR 与 Stateful Overwrite 上开启 `--random-filler`（背景全从共享词表 `V=1024` 均匀随机采样），检验 `tri_memory` / `tri_memory_v2` 在无 `0`-filler 捷径下相对 `transformer_rope`、`gdn_fla_hybrid`、`gdn_hybrid` 的真实净差。
3. **淘汰悬崖检验（H1 / H2）**：在 `@M=32`（MQAR `kv=48/64`）与 `@M=24`（Overwrite `kv=48/64`）上，检验 `tri_memory_v2`（默认无二次写入）与 `tri_memory_v2@cons` 是否彻底消除淘汰悬崖（严格优于纯线性基线与 `tri_memory@M=32/@M=24`）。
4. **充分训练区 WikiText-103 + 多模板 Passkey（H3）**：在 `PPL@512` 严格 `streaming=True` 约束下，对比核心三强（`transformer_rope`、`gdn_fla_hybrid`、`tri_memory_v2` + `transformer_swa` 参考）的更长 token 预算 PPL 与充分收敛后的多模板（含 2 个未见句式）Passkey 检索。
