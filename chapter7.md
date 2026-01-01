# 第 7 章：MoE 极致吞吐：Qwen3-30B-A3B 与 DeepSeek 671B 的专家并行与路由开销

## 1. 开篇：MoE 的“稀疏计算，稠密通信”悖论

在 Dense（稠密）模型的优化中，我们习惯了将“显存带宽”或“Tensor Core 算力”视为瓶颈。然而，**Mixture-of-Experts (MoE)** 引入了一个致命的第三维度：**动态路由通信（Dynamic Routing Communication）**。

MoE 的核心承诺是：**用极少的激活参数（Active Params）实现极大的总参数量（Total Params）带来的模型容量**。这创造了一个极端的吞吐优化场景：
*   **计算极其稀疏**：单次前向传播的计算量很小（例如 Qwen3-30B-A3B 仅相当于 2.4B Dense 模型）。
*   **显存极其沉重**：权重占用却极巨大（30B 或 671B 级别），强迫你使用多卡甚至多机。
*   **通信极其频繁**：Token 需要在不同的 GPU 之间“飞来飞去”（Dispatch & Combine）。

**本章的核心冲突**：
在“只看吞吐”的前提下，**通信延迟（Latency）本身并不重要**，重要的是**通信是否阻塞了计算流水线**。我们的目标是通过极致的 **Batch Size** 和 **正确的拓扑策略**，将 All-to-All 通信彻底掩盖（Overlap）在计算之后，或者将其消除在单机内部。

---

## 7.1 MoE 推理的吞吐分解：Router → Dispatch → Expert → Combine

要优化 MoE，必须透视数据在 vLLM 内部的流动。MoE 层不仅仅是矩阵乘法，它是一个复杂的分布式系统。

**MoE 层的逻辑流程（ASCII 吞吐视角）：**

```text
[ Input Batch: 1000 Seqs, Total 50,000 Tokens ]
        |
        v
[ 1. Gating/Router ] (CPU/GPU)
        |  --> 计算每个 Token 去往 Top-K 个专家 (K=1, 2, or more)
        |  --> 此步骤计量小，但决定了数据分布的偏斜度 (Skewness)
        |
[ 2. All-to-All Dispatch ] (通信瓶颈 A)
        |  --> *关键点*：Token 被打散重组。
        |  --> 如果跨机 (IB/RoCE)：带宽 ~25-50 GB/s -> 极慢，阻塞流水线。
        |  --> 如果单机 (NVLink)：带宽 ~600-900 GB/s -> 极快，可被掩盖。
        |
+-------+-------+-------+-------+
| GPU 0 | GPU 1 | GPU 2 | GPU 3 |  <-- Expert Parallel (EP)
| Exp 1 | Exp 3 | Exp 5 | Exp 7 |
| Exp 2 | Exp 4 | Exp 6 | Exp 8 |
+-------+-------+-------+-------+
        |
[ 3. Expert Computation ] (计算瓶颈)
        |  --> 真正的矩阵乘法 (GEMM)。
        |  --> 只有这部分能吃到 Tensor Cores。
        |  --> 风险：负载不均 (Stragglers)。GPU 0 忙死，GPU 3 闲死。
        |
[ 4. All-to-All Combine ] (通信瓶颈 B)
        |  --> 结果汇聚回原始 Token 顺序。
        |
[ Output Tokens ]
```

**吞吐优化的第一性原理**：
1.  **消除跨机 Dispatch**：尽量让 All-to-All 发在 NVLink 域内。
2.  **暴力堆 Batch**：利用大数定律解决专家负载不均。
3.  **计算通信重叠**：vLLM 需要足够的 Token 数量来并行发射通信和计算 Kernel。

---

## 7.2 “30B 总参 / 3B 激活”的评测口径：Qwen3-30B-A3B

**Qwen3-30B-A3B** 是一个典型的“中小 MoE”。
*   **特征**：总参 ~30B，激活 ~2.4B。
*   **错觉**：很多人用跑 30B Dense 的配置（TP=2 或 TP=4）去跑它，结果发现 tokens/s 惨不忍睹。

**吞吐画像分析**：
*   它的计算量（FLOPs）极低，相当于一个 3B 小模型。
*   它的权重（Memory）很大，BF16 下需要 ~60GB。

**A100-80G 上的尴尬**：
*   **显存**：60GB 权重 + KV Cache + 激活。80GB 显存几乎被权重吃光，留给 KV Cache 的空间极小，无法支持大 Batch（prefill 阶段立刻 OOM）。
*   **算力**：A100 的算力对于 2.4B 的计算量来说是过剩的。

**极致吞吐解法：Quantization is All You Need**
> **Rule of Thumb**：对于 A100 上跑 Qwen3-30B MoE，**W4A16 (INT4 权重)** 或 **W8A16 (INT8 权重)** 是吞吐的救星。

*   **为什么要量化？** 不是为了计算更快（A100 INT4 核心加速有限），而是为了**省显存给 KV Cache**。
    *   W4A16 权重降至 ~16GB。
    *   A100-80G 剩余 ~60GB 给 KV Cache。
    *   你可以把 Batch Size 拉到极高（例如 256+），并发数拉满。
    *   **结果**：单卡吞吐量直接起飞，且无需任何 TP/EP 通信。

---

## 7.3 DeepSeek 671B：巨兽的解剖

**DeepSeek-V3/R1 (671B)** 是目前开源界 MoE 的巅峰。
*   **特征**：总参 671B，激活 37B (含 MLA 优化)。
*   **显存需求**：即使是 FP8 权重，也需要 ~640GB+。加上 KV Cache 和中间状态，**1TB 显存**是起步线。

**并行策略的生死抉择**：

在 vLLM 中，我们有三种切分方式，对吞吐影响截然不同：

1.  **Expert Parallel (EP)**：
    *   专家分布在不同卡。Token 需要跨卡移动。
    *   **吞吐影响**：对宽极度敏感。**严禁跨机 EP**（除非你有 H100/B200 NVL72 这种机架级 Switch）。在普通 IB 网络上跨机 EP 会导致 tokens/s 暴跌 80%。

2.  **Tensor Parallel (TP)**：
    *   切分每个专家内部的矩阵。
    *   **吞吐影响**：通信极为频繁（每层都有 All-Reduce），但每次通信量较小。适合节点内（NVLink）。

3.  **Pipeline Parallel (PP)**：
    *   层切分。0-10 层在 Node 1，11-20 层在 Node 2。
    *   **吞吐影响**：通信最少（只在切分点传输 Point-to-Point）。虽然有“气泡（Bubble）”，但在**无限 Batch、只看吞吐**的离线场景下，气泡占比可以被压缩到忽略不计。

---

## 7.4 拓扑感知：A100 vs B200 的架构差异

你的硬件拓扑直接决定了 `config.json` 怎么写。

### 场景 A：NVIDIA B200 (HGX / NVL72)
*   **特点**：拥有海量显存（192GB/卡）和变态带宽（NVLink 5.0 / NVL72 铜互连）。
*   **B200 吞吐打法**：**暴力 TP/EP**。
    *   于带宽过剩，你可以直接把 8 卡甚至更多卡视为一个巨型 GPU。
    *   推荐：`TP=8` 或 `TP=4, EP=2`。
    *   **FP8**：B200 原生支持 FP8 计算，务必开启。这能让计算吞吐翻倍。

### 场景 B：NVIDIA A100 (80G x 8, 两台机器通过 IB 相连)
*   **特点**：单机内 NVLink 快 (600GB/s)，跨机 IB 慢 (50GB/s)。
*   **A100 吞吐打法**：**分层治理**。
    *   **原则**：所有的 All-to-All (MoE Dispatch) 和 All-Reduce (TP) 必须锁在单机 NVLink 内部。
    *   **跨机**：只能走 Pipeline Parallel (PP)。
    *   **DeepSeek 671B 推荐配置**：`TP=8` (单机内) + `PP=2` (跨机)。
        *   机器 A 跑前 30 层，机器 B 跑后 31 层。
        *   这样没有任何 MoE 路由流量经过 IB 网卡。

---

## 7.5 负载均衡与 Straggler 问题：Batch Size 是解药

在 Dense 模型中，batch size 变大主要为了掩盖内存访问延迟。在 MoE 中，batch size 变大是为了**统计学上的负载均衡**。

**问题**：假设 prompt 是关于“写 Python 代码”。Router 可能会把 80% 的 token 发给“编程专家”，导致该专家所在的 GPU 爆满，而“文学专家”所在的 GPU 围观。整个推理速度取决于最慢的那个 GPU。

**解法**：
1.  **增加 `max_num_seqs`**：这是 vLLM 中最重要的 MoE 吞吐参数。
2.  **混合数据源**（生产环境技巧）：在推理服务入口，尽量将不同类型的请求（代码、聊天、数学）混合在一个 Batch 里。
3.  **vLLM 调度器**：vLLM 的 Continuous Batching 会自动填补空隙。如果你的队列足够深（Queue Depth > 1000），vLLM 就能凑出一个完美均衡的 Batch。

> **Rule of Thumb**：跑 MoE 时，如果你发现 GPU 利用率波动大（锯齿状），说明 Batch Size 不够大，或者 `max_num_seqs` 被显存限制住了。

---

## 7.6 实战配方：Qwen3-30B-A3B

### 方案 1：A100-80G x 8 (极致吞吐版 - 推荐)
我们放弃 TP，采用 **Data Parallel (DP)**，即每张卡一个独立实例。

*   **模型准备**：使用 AutoGPTQ 或 AWQ 将模型量化为 **INT4** (W4A16)。
*   **启动方式**：启动 8 个 vLLM server 进程，分别绑定卡 0-7。
*   **vLLM 参数**：
    ```bash
    # 关键参数示例
    --model /path/to/qwen-30b-int4
    --gpu-memory-utilization 0.95  # 量化后显存充裕，给 KV
    --max-model-len 32768          # 支持长文
    --max-num-seqs 256             # 拉高并发
    --enforce-eager                # MoE 有时 eager mode 调度更灵活，需实测 cuda graph
    ```
*   **预期效果**：8 张卡吞吐量完全线性叠加。无通信开销。

### 方案 2：B200 x 8 (原生 FP8 版)
B200 显存够大，不需要 INT4 量化。

*   **模型**：FP8 权重。
*   **拓扑**：依然推荐 **Data Parallel** (每卡一个实例)。
*   **理由**：3B 的激活计算量太小了，TP 的 kernel launch overhead 和通信 overhead 占比太高。除非单条请求 latency 要求极高，否则不要切分。

---

## 7.7 实战配方：DeepSeek 671B

### 方案 1：双机 A100 (2 Nodes x 8 GPUs)
必须使用 **Pipeline Parallel** 跨机。

*   **模型**：DeepSeek-V3-FP8 (A100 上作为 W8A16 运行)。
*   **ray 启动配置**：
    ```bash
    # 在 Head 节点运行
    vllm serve /path/to/deepseek-671b \
      --tensor-parallel-size 8 \   # 单机内 8 卡 TP
      --pipeline-parallel-size 2 \ # 跨机 2 组 PP
      --gpu-memory-utilization 0.90 \
      --max-num-seqs 512 \         # 需极大并发来填补 PP 气泡
      --trust-remote-code
    ```
*   **注意**：A100 不支持硬件 FP8 计算，vLLM 会加载 FP8 权重但解压成 BF16 计算。这会增加 Tensor Core 压力，但解决了显存容量问题。

### 方案 2：单机 B200 (8x HGX B200)
*   **模型**：DeepSeek-V3-FP8。
*   **vLLM 参数**：
    ```bash
    # 单机直接吞掉
    vllm serve /path/to/deepseek-671b \
      --tensor-parallel-size 8 \
      --pipeline-parallel-size 1 \
      --quantization fp8 \         # 开启原生 FP8 算引擎
      --kv-cache-dtype fp8 \       # KV Cache 也用 FP8，进一步做大 Batch
      --max-num-seqs 1024
    ```

---

## 7.8 关键参数微调表

针对 MoE，以下参数对吞吐影响最敏感：

| 参数 | 默认值 | 吞吐优先建议 | 原因 |
| :--- | :--- | :--- | :--- |
| `max_num_seqs` | 256 | **512 ~ 1024+** | 强制凑出大 Batch，解决 MoE 专家负载不均问题。 |
| `moe_gate_mode` | auto | **top_k** (如支持) | 某些 fuse 模式可能不稳定，显式指定有时更稳。 |
| `gpu_memory_utilization` | 0.90 | **0.85** (MoE专用) | **Gotcha!** MoE 的激活显存波动比 Dense 大，留多点余量防止 OOM 导致的服务重启。 |
| `quantization` | None | **fp8 / awq** | 显存容量是 MoE 的第一生产力。 |
| `disable_custom_all_reduce`| False | **False** | 必须开启 vLLM 的定制通信内核，MoE 对通信极敏感。 |

---

## 7.9 本章小结

1.  **通信即生死**：在 MoE 吞吐战役中，你的敌人不是 FLOPs，而是 **Interconnect（互连）**。
2.  **不要跨机 Shuffle**：严禁在 IB/RoCE 网络上跑 EP（Expert Parallel）。必须用 PP（Pipeline Parallel）跨越物理节点。
3.  **小 MoE 当小模型跑**：Qwen3-30B 这种，通过量化压进单卡跑 Data Parallel，是吞吐的终极答案。
4.  **B200 是 MoE 神器**：原生的 FP8 计算 + 巨大的显存 + NVLink 5.0，使得 DeepSeek 671B 可以在单机内实现类似 Dense 模型的吞吐体验。

---

## 7.10 练习题

### 基础题

**1. 显存瓶颈计算**
Qwen3-30B-A3B，权重 FP16 (60GB)。A100-80G。
你希望跑 batch size = 100，平均长度 4096 的请求。假设 KV Cache 也是 FP16，不开启 GQA（简化计算，双向 2 byte）。
KV Cache 总量 ≈ $2 \times 2 \text{ (layers)} \times 4096 \text{ (len)} \times 100 \text{ (batch)} \times \dots$ (简化为：每 token 占用 1MB 显存)。
请估算你需要多少显存？60GB 权重还剩多少？能否跑起来？

<details>
<summary>点击展开答案提示</summary>
<b>Hint:</b>
100 (seqs) * 4096 (len) = 409,600 tokens.
如果每 token 1MB KV，则需要 400GB 显存。
显卡只剩 20GB。
<b>结论：</b> 严重 OOM。必须使用 PagedAttention 的 Swap 机制（导致极慢）或 <b>量化权重 + 量化 KV (FP8)</b>。
</details>

**2. 拓扑陷阱**
你配置了 DeepSeek 671B 在两台 A100 机器上。你使用了 `TP=1, EP=16` (共 16 卡，每卡一个专家)。
请描述数据流会发生什么？为什么 `nvidia-smi` 显示 GPU 利用率只有 20%？

<details>
<summary>点击展开答案提示</summary>
<b>Hint:</b>
EP=16 意味着 All-to-All 通信涉及所有 16 张卡。
Token 需要在两台机器之间通过 IB 网络互飞。
计算时间很短，大部分时间都在等 IB 网络传输数据。
流水线被网络延迟阻塞，导致 GPU 空转。
</details>

### 挑战题

**3. 吞吐与延迟的博弈**
在 MoE 中，vLLM 的 `scheduler_delay_factor` (假设有此参数或类似机制) 允许调度器等待一小段时间以凑齐更多的 request。
在 Dense 模型中，我们通常设为 0 以减少 latency。
在 MoE 中，稍微增加等待时间（例如 10ms）可能会如何影响 **整体 Throughput (tokens/s)**？请结合“专家负载均衡”作答。

<details>
<summary>点击展开答案提示</summary>
<b>Hint:</b>
增加等待时间 -> 凑出的 Batch 更大 -> 包含的 Token 种类更丰富 -> 击中不同专家的概率分布更接近均匀 -> 减少了“单专家过载，其他专家围观”的现象 -> <b>提升整体 Throughput</b>。
这是典型的“用 Latency 换 Throughput”策略。
</details>

---

## 7.11 常见陷阱与错误 (Gotchas)

### 1. MoE 的 Prefill OOM 更加猛烈
*   **现象**：同样的 Context Length，Dense 模型能跑，MoE 却 OOM。
*   **原因**：MoE 的前馈网络（FFN）虽然激活参数少，但**中间 Logits（路由得分）** 和 **Dispatch 缓冲区** 需要额外的显存。
*   **Rule**：给 MoE 预留的 `gpu_memory_utilization` 要比 Dense 低 0.05。

### 2. 忽视了 CPU 瓶颈
*   **现象**：H100/B200 上跑小 MoE，GPU 没吃满，CPU 占用率 100%。
*   **原因**：vLLM 的某些 MoE 路由逻辑（如果不走 fused kernel）或者 Tokenizer 处理在极高吞吐下（例如 5000 tokens/s/gpu）会吃光 CPU 单核性能。
*   **对策**：检查 NUMA 绑定，确保 vLLM 进程独占物理核；尽量使用 C++ 实现的 Tokenizer。

### 3. "Auto" 并行策略的坑
*   **现象**：vLLM 默认策略可能是 TP 优先。在多机环境下，如果不显式指定 `pipeline-parallel-size`，vLLM 可能会尝试跨机 TP，导致速度慢如蜗牛。
*   **对策**：永远显式指定 `-tp` 和 `-pp`，不要相信 Auto。
