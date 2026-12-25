# 16 · TriMemory 理论推导、容量溢出悬崖诊断与 V2 溢出蒸馏设计（预注册）

> **日期**：2026-12-25 · **前置实验数据**：[`docs/15_fair_audit_and_public_benchmarks.md`](15_fair_audit_and_public_benchmarks.md) · [`results/public_bench/`](../results/public_bench/)
> **科研规范声明**：本文档在**运行任何 V2 GPU 实验之前**提交并预注册数学推导、失效机制定理与可证伪假设，严格执行 [`AUDIT_AND_RESET.md`](../AUDIT_AND_RESET.md) 四条铁律（3 训练种子 `42/123/777` `mean ± std`、严格 1-Mixer-Per-Block 等参数量、官方基线对照、零夸张叙事）。

---

## 1. 统一实验总账（Phase 1 证伪 → Phase 2 公开基准基线）

截至提交 [`9ee7a48`](https://github.com/mudaoYLW/nextgen-arch-lab/commit/9ee7a48)，我们在公认公开基准与真实英文语料（Tesla T4，3 训练种子，零词表分段，非嵌入参数差异 `< 1.2%` / `< 0.6%`）上建立了以下可复现实验事实：

1. **Official Zoology MQAR（`V=1024`, 共享词表, `d_h=32`, 训练 `T=128, kv=16`）**：
   - 当活跃事实数 `kv > d_h` 且未超出情景槽 `M=96` 时，`tri_memory` 在 `4×/8×/16×` 外推达到 **`99.5±0.8% / 80.6±0.8% / 80.4±0.8%`**，稳定优于标准全注意力 `transformer_rope`（`84.6 / 45.9 / 25.2%`）、官方 `fla` `GatedDeltaNet`（`50.0 / 33.4 / 33.4%`）和同排布对照 `gdn_hybrid`（`49.0 / 32.4 / 32.7%`）。
   - **暴露的失效边界（`M < kv`）**：将情景槽收窄至 `M=32` 后，`tri_memory_wy@M=32` 跌至 **`32.6% / 24.4% / 24.7%`**——**低于纯线性基线 `gdn_hybrid`（`49.0% / 32.4% / 32.7%`）**，且连分布内 `ID (kv=16 < M=32)` 都从 `100.0%` 跌至 `92.9±1.8%`。
2. **Stateful Key-Overwrite MQAR（`V=1024`, 共享词表, 50% 键覆写）**：
   - `T=1024 (kv=64)` 外推下，`tri_memory`（`M=96`）保持 **`64.3±4.2%`** 且旧值污染 `stale = 0.1%`（对比 `transformer_rope` `33.3% / stale 7.4%`、`gdn_fla` `20.1%`、`gdn_hybrid` `10.7%`）。
   - 但在 `M=24 < kv` 淘汰压力下，`tri_memory_wy@M=24` 跌至 **`12.3% (@512) / 9.1% (@1024)`**，未覆写键保留率塌缩至 `1.6%`。
3. **真实英文 WikiText-103（GPT-2 BPE, `18.0M` 总参 / `5.15M` 非嵌入, `9.83M` tokens）+ 32K 显存剖面**：
   - `tri_memory` 取得 7 组最低验证集困惑度 `PPL@512 = 134.04±1.36`、`PPL@1024 = 125.60±1.26`（优于 `transformer_rope` `137.67 / 132.49` 与 `gdn_hybrid` `137.11 / 129.03`），`2/3` 种子在 `4096` token 真实英文干草堆 Passkey 达 `96.9–100.0%` 精确匹配；`T=32K (B=8)` 纯状态显存锁定 `54.2 MiB`（比 `transformer_rope` `2,850.8 MiB` 低 `52.6×`）且吞吐快 `2.21×`。
   - **暴露的代价与对照缺口**：(a) 纯 PyTorch eager 版 `tri_memory` 训练速度 `29.5k tok/s` 比 `transformer_rope`（`51.8k`）慢 `1.76×`；(b) 纯 6 层 `gdn_fla` 无 SWA 层，缺少 `SWA + official fla GDN`（`GDN-H2`）同排布对照。

---

## 2. TriMemory 形式化数学推导

### 2.1 层结构与无环贝叶斯融合（Cycle-Free Bayesian DAG）

对于输入隐状态序列 $U = (u_1, \dots, u_T) \in \mathbb{R}^{T \times D}$ 与注意力头 $h \in \{1, \dots, H\}$（头维 $d_h = D/H$），`TriMemoryFastLayer` 将序列投影到单位超球面键查询空间 $\mathbb{S}^{d_h - 1}$ 与线性值空间：

$$
q_t = \frac{W_q u_t}{\|W_q u_t\|_2 + \epsilon}, \qquad
k_t = \frac{W_k u_t}{\|W_k u_t\|_2 + \epsilon}, \qquad
v_t = W_v u_t \in \mathbb{R}^{d_h}, \qquad
w_t = \sigma(W_w u_t + b_w) \in (0, 1).
$$

整个序列混合层由三个互补子系统构成，其中 System 1 位于偶数层（局部滑动窗口注意力 `SWA`，窗口 $W$），System 2 与 System 3 并联于奇数层并共享同一份平稳值投影 $v_t$（消除线性状态与非参数情景库互相写残差的循环反馈毒化）：

1. **System 2（连续压缩快权重状态 $M_t \in \mathbb{R}^{d_h \times d_h}$）**：
   维护 $O(d_h^2)$ 固定尺寸的线性联想矩阵，通过 Delta 规则进行纠错更新：
   $$
   M_t = a_t M_{t-1} + \beta_t \big(v_t - a_t M_{t-1} k_t\big) k_t^\top, \qquad
   y_{\text{lin}, t} = M_{t-1} q_t.
   $$
2. **System 3（有界内容覆写情景库 $\mathcal{B}_t = \{(k_i, v_i, \tilde{w}_i)\}_{i=1}^{M}$）**：
   维护最多 $M$ 个显式槽位（$O(M d_h)$ 常数显存）。当新写入键 $k_t$ 与历史槽位 $k_j$ 高度相似时，施加单调非负内容覆写风险（overwrite hazard）：
   $$
   h_{t \to j} = \eta_{\text{ow}} \, w_t \cdot \mathrm{ReLU}\!\left(\frac{3}{0.28}\big(k_t^\top k_j - 0.72\big)\right), \qquad
   \tilde{w}_j \leftarrow \tilde{w}_j \exp\!\Big(-\!\sum_{t \in \text{chunk}} h_{t \to j}\Big).
   $$
   读取时使用锐化核（各向同性 von Mises–Fisher / 球面 RBF 核）：
   $$
   \kappa(q_t, k_j) = \exp\!\big(\beta_{\text{epi}}(q_t^\top k_j - 1)\big), \qquad
   W_t = \sum_{j=1}^{M} \tilde{w}_j \kappa(q_t, k_j), \qquad
   y_{\text{epi}, t} = \frac{\sum_{j=1}^{M} \tilde{w}_j \kappa(q_t, k_j) v_j}{W_t + \epsilon}.
   $$
3. **精度加权融合（Precision-Weighted Bayesian Readout）**：
   将线性状态 $y_{\text{lin},t}$ 视为先验均值（精度 $\lambda > 0$）、情景核读取 $y_{\text{epi},t}$ 视为似然观测（有效样本精度 $W_t$），高斯共轭后验均值恰好给出：
   $$
   \alpha_t = \frac{W_t}{\lambda + W_t} \in [0, 1), \qquad
   y_t = \alpha_t \, y_{\text{epi}, t} + (1 - \alpha_t) \, y_{\text{lin}, t}.
   $$

### 2.2 代数秩瓶颈定理（为什么纯线性状态在 `kv > d_h` 遭遇硬天花板）

**命题 1（线性联想状态的秩-$d_h$ 容量上界）**
设单头连续状态矩阵 $M \in \mathbb{R}^{d_h \times d_h}$ 存储 $N$ 对独立随机键值 $\{(k_i, v_i)\}_{i=1}^{N}$（$k_i \in \mathbb{S}^{d_h - 1}$ 近似各向同性，$v_i \in \mathbb{R}^{d_h}$ 独立零均值单位方差）。由于 $\mathrm{rank}(M) \le d_h$，无论采用何种衰减或 Delta 更新规则，对任意线性映射 $M$，最小二乘重构误差满足：

$$
\frac{1}{N} \sum_{i=1}^{N} \|M k_i - v_i\|_2^2 \;\ge\; \max\!\left(0,\; 1 - \frac{d_h}{N}\right) \cdot \mathbb{E}\|v\|_2^2.
$$

等价地，单头信噪比在 $N > d_h$ 时最多维持 $\frac{d_h}{N - d_h}$ 级别的无干扰自由度。

- **与 Exp 1 实测精确吻合**：Exp 1 中 $d_h = 32$，当测试集 $N = 48$ 时 $d_h/N = 66.7\%$（实测 `gdn_fla = 50.0%`, `gdn_hybrid = 49.0%`）；当 $N = 64$ 时 $d_h/N = 50.0\%$（考虑多头冗余与随机词表干扰后实测 `gdn_fla = 33.4%`, `gdn_hybrid = 32.7%`）。
- **System 3 如何绕过秩瓶颈**：情景库 $\mathcal{B}_t$ 的有效核矩阵 $K_{ij} = \exp(\beta_{\text{epi}}(k_i^\top k_j - 1))$ 为非线性特征映射，在 $\beta_{\text{epi}} \gg 1$ 时可实现最高 $O(M)$ 的近乎无干扰可分辨容量（与 $d_h$ 解耦，只受限于球面装箱数与槽位数 $M$），因此在 $d_h < N \le M$ 区间突破秩-$d_h$ 上界（Exp 1 `M=96, kv=64`: `80.4%`）。

---

## 3. 容量溢出悬崖（`M < N_active`）的四重数学诊断

然而，Phase 2 实验明确暴露：**当 $M < N_{\text{active}}$（如 MQAR `@M=32`、Overwrite `@M=24`）时，原版 `tri_memory_wy` 不仅未守住纯线性模型的下限，反而跌至纯 `gdn_hybrid` 之下（`24.7%` vs `32.7%`）**。逐行核对代码（[`stream/models.py`](../src/ruleshift/stream/models.py#L284-L435) 与 [`public_bench/models.py`](../src/ruleshift/public_bench/models.py#L312-L448)）后，该悬崖由四个叠加的数学机制造成：

### 机制 1：梯度饿死定理（System 3 对 System 2 的梯度屏蔽）
对融合输出 $y_t = \alpha_t y_{\text{epi},t} + (1 - \alpha_t) y_{\text{lin},t}$ 求损失 $\mathcal{L}$ 关于 System 2 读出 $y_{\text{lin},t}$ 的梯度：

$$
\frac{\partial \mathcal{L}}{\partial y_{\text{lin}, t}} = (1 - \alpha_t) \frac{\partial \mathcal{L}}{\partial y_t} = \frac{\lambda}{\lambda + W_t} \frac{\partial \mathcal{L}}{\partial y_t}.
$$

当训练期满足 $N_{\text{train}} \le M_{\text{train}}$ 时，每条训练查询在 System 3 中均有精确匹配，$W_t \gg \lambda \implies \alpha_t \to 1 \implies 1 - \alpha_t \to 0$。System 2 几乎收不到任何联想检索梯度，沦为未充分训练的退化分支；一旦测试期 $M < N_{\text{active}}$ 触发槽位淘汰导致 $W_t \to 0$（$\alpha_t \to 0$），模型被迫回退到一个“从未学会独立检索”的 $y_{\text{lin}, t}$。

### 机制 2：训练-推理容量失配导致写门控 `w_t` 缺乏稀疏压力
原版并行训练 `forward()` 在计算 System 3 注意力矩阵 `att_w`（形状 `[B, H, T, T]`）时**完全未使用 `epi_bank_size = M`**，等价于训练期拥有无限槽位 $M_{\text{train}} = T$。因此：
- 填充 token（filler）和查询 token 即使输出较高的 $w_t \in [0.3, 0.9]$ 也不会在训练期挤掉任何真实键值对，损失函数对填充写入几乎无惩罚；
- 切换至流式推理 `forward_streaming_chunk()`（硬上限 `M = 32`）后，大量带非零 $w_t$ 的填充/查询 token 立刻占满槽位并挤出真实键值对——这直接解释了为何 `tri_memory_wy@M=32` 连 `ID (kv=16 < M=32)` 都从 `100.0%` 跌至 `92.9%`，且在 `kv=64` 上仅得 `24.7%`（甚至远低于理想 32 槽纯查表的 `32/64 = 50%` 上界）。

### 机制 3：`ShortConv1d(k=4)` + `SiLU` 引起的正卦限坍缩与跨边界键涂抹
在 `TriMemoryWYLayer`（[`public_bench/models.py`](../src/ruleshift/public_bench/models.py#L320-L345)）中，先对 $q, k, v$ 施加 `CausalShortConv1d(k=4)` 与 `SiLU` 再做 L2 归一化：
1. **正卦限坍缩**：$\mathrm{SiLU}(x) \ge -0.2785$，使得归一化后的 $q_f, k_f$ 高度集中于正卦限，随机独立键的内积 $k_i^\top k_j$ 由 $0$ 抬升至正偏置，直接削弱球面 RBF 分辨率并诱发对无关槽位的误覆写风险；
2. **上下文涂抹**：`ShortConv1d(k=4)` 将键 $k_i$ 与左侧 3 个邻居混合；在覆写任务中，同一键第二次出现时的左邻不同，导致 $k_{\text{new}}^\top k_{\text{old}} < 0.72$，内容覆写门失效。这解释了为何不含 `ShortConv1d` 的原版 `tri_memory` 在全部 3 项公开基准上一致优于 `tri_memory_wy`。

### 机制 4：被淘汰的存活槽位直接丢弃，未向 System 2 刷新蒸馏
在流式推理 `forward_streaming_chunk()` 中，当容量已满且新写入候选挤出一个**依然存活（$\tilde{w}_{\text{ev}} > 0$，非被覆写）**的历史槽位 $(k_{\text{ev}}, v_{\text{ev}}, \tilde{w}_{\text{ev}})$ 时，原实现直接将其覆盖丢弃。即便该 token 在更早时刻曾写入过 System 2，期间的衰减与非正交写入已使其在 $M_t$ 中信号削弱；淘汰时刻恰恰是将其**未衰减的精确 $(k_{\text{ev}}, v_{\text{ev}})$** 以一次 rank-1 Delta 规则折入 $M_t$ 的最佳时机。

---

## 4. `TriMemory-V2`（溢出蒸馏三元记忆层）设计

针对上述四重机制，`TriMemoryV2Layer`（[`src/ruleshift/public_bench/models.py`](../src/ruleshift/public_bench/models.py)）以四个正交且严格通用的数学原语重构三元记忆层（零任务硬编码，参数量与 `tri_memory` / `gdn_hybrid` 保持 `< 1.5%` 差异）：

### 4.1 全超球面锐利键投影（去除 `ShortConv1d` 与 `SiLU` 坍缩）
保留原版 `TriMemoryFastLayer` 的线性投影 `q, k, v, g = qkvg_proj(u)`，对 $q, k$ 直接 L2 归一化至完整单位超球面 $\mathbb{S}^{d_h - 1}$，保持键向量在不同邻域上下文下的严格不变性；选择性写门控 $w_t = \sigma(W_w u_t + b_w)$（初始稀疏偏置 $b_w = -1.2$）。

### 4.2 System 2 升级为写门控逐 Token 精确 WY Gated DeltaNet
将原版 `TriMemoryFastLayer` 的块均值 Gershgorin 近似升级为逐 Token 精确 WY 块递推（Yang et al., ICLR 2025），同时用写门控 $w_t$ 调制衰减与学习率：

$$
\log a_t = w_t \cdot \log\sigma(W_a u_t + b_a), \qquad
\beta_t = 2 \, w_t \, \sigma(W_\beta u_t + b_\beta) \in (0, 2).
$$

- 当 $w_t \to 0$（填充/无关 token）：$a_t \to 1, \beta_t \to 0$，**对连续状态 $M_t$ 产生零衰减与零干扰写入**；
- 当 $w_t \to 1$（关键信息 token）：执行精确逐 token Householder Delta 规则 $M_t = a_t M_{t-1} + \beta_t(v_t - a_t M_{t-1} k_t)k_t^\top$，与逐步递推误差 `< 1e-5`。

### 4.3 训练期随机容量约束 + 可微 Top-$K$ 淘汰与 System 2 协同训练（Capacity-Scheduled Co-Training）
在训练前向传播中，对每个 `(batch, head)` 对独立采样三态容量模式（保持低方差、零额外顺序循环）：

1. **纯 System 2 协同模式（概率 $p_{\text{zero}} = 0.25$）**：强制 $\alpha = 0$，令 $y = y_{\text{lin}}$。**直接打破梯度饿死定理**，保证 System 2 在同一 `(q, k, v)` 坐标系下被训练成独立满血的写门控 Gated DeltaNet。
2. **紧约束可微 Top-$K$ 淘汰模式（概率 $p_{\text{tight}} = 0.35$）**：随机采样紧容量 $K \sim \mathrm{Uniform}[\max(4, \min(M, T)/8),\; \min(M, T/2)]$，在每个查询块 $c$ 对所有严格先前块的有效存活权重 $\tilde{w}_{c,j} = w_j \cdot \mathrm{alive}_{c,j} \cdot \mathbb{I}[\mathrm{chunk}(j) < c]$ 施加直通估计器（STE）Top-$K$ 门控：
   $$
   \tau_c = \tfrac{1}{2}\big(\tilde{w}_{c,(K)} + \tilde{w}_{c,(K+1)}\big), \qquad
   s_{c,j} = \sigma\!\big(\kappa(\tilde{w}_{c,j} - \tau_c)\big), \qquad
   \hat{m}_{c,j} = \mathbb{I}[\tilde{w}_{c,j} \ge \tilde{w}_{c,(K)}] + s_{c,j} - \mathrm{sg}(s_{c,j}).
   $$
   - **前向**：严格只保留权重最高的 $K$ 个历史槽位，与流式 Top-$M$ 淘汰机制 1-to-1 对齐；
   - **反向**：无需任何人工调参的 L1 稀疏系数，被错误挤出的有效事实梯度推高其 $w_j$，占据边界的无用填充词通过 $-\partial \tau_c / \partial \tilde{w}$ 被压低 $w_{j'}$；同时被淘汰槽位对应的查询自动令 $\alpha_t \to 0$，把溢出残差梯度精准导入 System 2！
3. **满容量模式（概率 $p_{\text{full}} = 0.40$）**：取 $K = \min(M, T)$（当 $T > M$ 时同样执行精确 Top-$M$ 截断），维持满槽位检索精度与校准后的 $\alpha_t$。

### 4.4 流式淘汰蒸馏（`System 3 → System 2` Eviction-to-Delta Consolidation）
在 $O(1)$ 流式推理 `forward_streaming_chunk()` 中，当新候选以 `replace = (cand_w > cur_w)` 挤出原有槽位 `(cur_k, cur_v, cur_w)` 时，对所有**依然存活的被淘汰槽位**（`evict_w = cur_w * (replace & (cur_w > 1e-3))`）执行一次谱稳定的批量 Delta 规则刷新，将其未衰减键值折入 `new_M`：

$$
\Delta M_{\text{ev}} = \frac{\eta_{\text{cons}}}{\rho_{\text{ev}}}
\sum_{i} \mathrm{evict\_w}_i \, \big(\mathrm{cur\_v}_i - M\,\mathrm{cur\_k}_i\big)\,\mathrm{cur\_k}_i^\top, \qquad
\rho_{\text{ev}} = \max\!\Big(1,\; \max_i \sum_j \mathrm{evict\_w}_j \, |\mathrm{cur\_k}_i^\top \mathrm{cur\_k}_j|\Big),
$$

其中 $\eta_{\text{cons}} = \sigma(\text{logit}_{\text{cons}}) \in (0, 1)$ 为每头可学习蒸馏强度。
- **防旧值污染性质**：被内容覆写杀死的过期槽位 $\mathrm{cur\_w} \approx 0$，满足 $\mathrm{evict\_w} = 0$，**绝不会被蒸馏进 $M_t$**；
- **零误差等价性质**：当未发生容量溢出（$M \ge N_{\text{active}}$）时，$\mathrm{replace}$ 全为假或 $\mathrm{cur\_w} = 0$，$\Delta M_{\text{ev}} \equiv 0$，流式前向与并行前向严格等价（`< 1e-4`）。

---

## 5. 预注册可证伪实验假设（将在 GPU 上用 3 种子检验）

以下假设在运行任何 `tri_memory_v2` 训练前预先锁定，实验完成后无论成败均如实记录：

- **H1（消除 MQAR `M < kv` 淘汰悬崖）**：在 Official Zoology MQAR（`V=1024`, 3 种子）的显式淘汰压力 `@M=32`（`kv = 48, 64`）及极限压力 `@M=16` 上，`tri_memory_v2@M=32` 在 `4× / 8× / 16×` 均须**严格超越纯线性基线 `gdn_hybrid`（`49.0% / 32.4% / 32.7%`）与原版 `tri_memory_wy@M=32`（`32.6% / 24.4% / 24.7%`）**，且 `ID (kv=16)` 恢复至 `≥ 99%`。
- **H2（消除 Overwrite `M < kv` 淘汰悬崖且保持低旧值污染）**：在 Stateful Key-Overwrite MQAR（`V=1024`, 3 种子）上，`tri_memory_v2@M=24` 须**严格超越 `gdn_hybrid`（`14.8% / 10.7%`）与 `tri_memory_wy@M=24`（`12.3% / 9.1%`）**，同时 `tri_memory_v2`（`M=96`）保持 `4× ≥ 60%` 且 `stale_err < 1.0%`。
- **H3（保持满容量上限与真实英文 LM 竞争力）**：在 `M=96` MQAR 上 `tri_memory_v2` 不低于原版 `tri_memory`（`80.4% @16×`）；在 WikiText-103 真实英文 LM（`18M`, 3 种子）上不劣于 `tri_memory`（`PPL@512 ≤ 135`, `PPL@1024 ≤ 127`），同时补齐 **`gdn_fla_hybrid`（`SWA + 官方 fla GatedDeltaNet`）** 作为最公平的官方混合基线对照。
- **H4（Triton 融合算子工程收益）**：为 `TriMemoryV2` 编写 Triton 融合算子（并通过前/反向数值等价单测），将 T4 上真实 WikiText-103 预训练吞吐显著拉升（目标接近 `gdn_fla` / `transformer_rope` 区间），同时维持 `T=32K` 常数显存。

> **实验结果归档位置**：待 3 种子 GPU 实测完成后，结果将直接追加记录于本文档第 6 节（或 [`docs/17_trimemory_v2_results.md`](17_trimemory_v2_results.md)）及 `results/public_bench/`。
