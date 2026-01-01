# 第 6 章：130B Dense 极致吞吐：多卡并行、通信压制与显存预算

## 1. 开篇段落

欢迎来到 **130B Dense** 模型的重型战场。如果说 3B 模型是巷战中的冲锋枪，那么 130B 模型（如 Llama-3-70B 扩展版、GLM-130B、Grok-1 等量级）就是必须依靠重型机械化部队协同作战的攻坚火炮。

在 NVIDIA A100/B200 平台上，130B 模型的一个核心特征是：**单卡显存绝对装不下（FP16）**。这意味着即使是“最小运行单元”也必须是多 GPU 甚至多节点。

本章的目标极其纯粹：**在必须使用多卡的前提下，如何通过压制通信开销（Communication Overhead）并最大化并行实例数（Data Parallelism），将 tokens/s 推向物理极限。** 我们将颠覆“TP 越大越好”的低延迟思维，转向“TP 越小越好”的吞吐优先思维，并深入探讨 B200 带来的架构性变革。

---

## 2. 核心论述

### 2.1 资源预算：显存是吞吐的入场券

在吞吐优先的景下，显存（HBM）被划分为三个严格的等级：
1.  **不可压缩的固定成本**：模型权重（Weights）。
2.  **吞吐的燃料**：KV Cache。燃料越多，并发（Batch Size）越大，计算核心的掩盖率（Latency Hiding）越好。
3.  **运行时开销**：Activation、Workspace、Temp Buffer。

**130B 模型的显存账本（以 FP16 为例）：**
*   **权重**：`130B * 2 Bytes = 260 GB`。
*   **KV Cache**：`2 * layers * hidden_dim * seq_len * batch_size * 2 Bytes`。对于 130B 模型，hidden_dim 通常很大（如 12288），KV 增长极快。

#### **A100 vs B200 的显存博弈**

让我们看两组典型的硬件配置：
*   **配置 A**：HGX A100 80GB x 8（总显存 640GB，NVLink 互联）
*   **配置 B**：HGX B200 192GB x 8（总显存 1536GB，NVLink 互联）

在 **FP16** 精度下，130B 模型需要 260GB 权重。

```ascii
【场景 1：A100 x 8 (FP16)】
需要 260GB 权重 -> 至少需要 4 张 A100 (4x80=320GB) 才能装下权重并留少量量。
拓扑选择：TP=4。
剩余显存：(320 - 260) / 4 = 每卡仅剩 15GB 用于 KV Cache。
结论：Batch Size 极受限，吞吐被 KV 容量锁死。

【场景 2：B200 x 8 (FP16)】
需要 260GB 权重 -> 只需要 2 张 B200 (2x192=384GB) 即可轻松装下。
拓扑选择：TP=2。
剩余显存：(384 - 260) / 2 = 每卡剩 62GB 用于 KV Cache！
结论：海量 KV 空间，可以开启超大 Batch，吞吐起飞。
```

> **Rule of Thumb (吞吐第一定律)**：在多卡推理中，**最小化 TP 大小（Minimum Viable TP）**，只要能装下模型并留出 30% 以上显存给 KV，就不要增加 TP。因为 **Data Parallelism (DP) 的吞吐收益永远大于 Tensor Parallelism (TP)**。

### 2.2 并行策略：TP, PP 与 DP 的吞吐优先级

在 vLLM 中，我们有三种并行维度。对于吞吐（Throughput）而言，优先级如下：

1.  **Data Parallelism (DP)**：**优先级最高**。即启动多个独立的 vLLM 实例（Replicas）。
    *   *原理*：无通信开。吞吐随实例数线性增加。
    *   *目标*：在显存允许的情况下，尽可能多地切分 GPU 组，跑多路 DP。

2.  **Tensor Parallelism (TP)**：**优先级中等（节点内）**。
    *   *原理*：切分算子，每层通过 NVLink 做 All-Reduce。
    *   *代价*：通信极为频繁。TP=8 的通信开销远大于 TP=2。
    *   *作用*：为了让模型能跑在显存里，或者为了利用多卡的聚合 HBM 带宽。

3.  **Pipeline Parallelism (PP)**：**优先级最低（除非跨节点）**。
    *   *原理*：层间切分。
    *   *代价*：流水线气泡（Bubbles）。显存空闲时算力在等待。
    *   *作用*：当 TP 扩展受限于 PCIe 或网络带宽时，作为最后的手段。

**决策矩阵：**

| 硬件环境 | 显存/模型比 | 推荐策略 (吞吐优先) | 理由 |
| :--- | :--- | :--- | :--- |
| **单机 A100** | 紧缺 | **TP=4 或 TP=8** | 必须用 TP 凑显存。如果 TP=4 能跑且 KV 够，跑 2 路 TP=4 的 DP。 |
| **单 B200** | 充裕 | **TP=1 或 TP=2** | 只要单卡/双卡能装下，就疯狂做 DP。TP=2 的 4 个实例吞吐远大于 TP=8 的 1 个实例。 |
| **多机 A100** | 紧缺 | **TP=8 (机内) + PP=x (跨机)** | 跨机千万别用 TP，带宽会把吞吐杀到 10% 以下。用 PP 串联机器。 |

### 2.3 量化：130B 的吞吐倍增器

对于 3B 模型，量化可能只带来 1.5x 提升；但对于 130B，量化是**质变**。

*   **权重压缩 -> 降低 TP 等级**：
    *   130B FP16 (260GB) -> 必须 TP=4 (A100)。
    *   130B INT4 (65GB) -> 可以 TP=1 (A100 80GB)！
    *   **结果**：你可以在 8 卡 A100 上跑 **8 个独立的 130B INT4 实例**。吞吐量可能是“1 个 TP=8 FP16 实例”的 **5-6 倍**。

*   **KV Cache 压缩**：
    *   启用 FP8 KV Cache (`--kv-cache-dtype fp8`) 可以让 Batch Size 翻倍。在 130B 这种 hidden_dim 巨大的模型上，收益极高。

### 2.4 通信压制与物理拓扑

**All-Reduce 是吞吐的隐形杀手。** 在 TP 模式下，每次前向传播需要进行 `Layers * 2` 次 All-Reduce。

*   **NUMA 陷阱**：在双路 CPU 服务器上，GPU 0-3 通常绑定 CPU Socket 0，GPU 4-7 绑定 CPU Socket 1。
    *   如果设置 TP=8，NVLink 负责 GPU 间通信，但 CPU 调度线程需要跨 Socket 访问内存，造成微秒级抖动。
    *   **优化**：如果显存允许，优先跑两组 TP=4，分别绑定 `0,1,2,3` 和 `4,5,6,7`。这不仅消除了跨 Socket 流量，还减少了 NCCL 通信环的长度。

*   **PCIe 瓶颈**：如果在没有 NVLink 的机器（如某些 PCIe A100 或 4090 集群）跑 130B：
    *   **TP 是禁区**。PCIe 的 P2P 带宽不足以支撑 TP 的高频通信。
    *   **必须用 PP**。或者使用极度量化版本跑单卡。

---

## 3. 本章小结

1.  **最小化 TP 原则**：在显存允许（能装下权重 + 30% KV）的前提下，TP 越小，总吞吐（Total System Throughput）越高。
2.  **DP 为王**：通过量化或大显存卡（B200），将计算资源切分为可能多的独立实例（Replicas）。
3.  **量化即架构**：在 130B 级别，INT4/FP8 不仅是加速，更是改变并行架构（从 TP 转 DP）的关键。
4.  **显存水位线**：始终保留 20-30% 显存给 KV Cache，否则计算单元将因 Batch Size 过小而饥饿。
5.  **跨机用 PP**：多机扩展 130B 时，节点间必须用 Pipeline Parallel，严禁跨节点 Tensor Parallel。

---

## 4. 练习题

### 基础题（熟悉材料）

1.  **显存填空**：一个 130B 参数的模型，量化为 **W8A16** (权重 8-bit，激活 16-bit)。在 4 张 A100-80GB 上运行。
    *   权重总大小约为多少 GB？
    *   如果设置 TP=4，每张卡权重占用多少？
    *   每张卡剩余多少显存给 KV Cache 和 Buffer？
    *   <details><summary>Hint</summary>130B * 1 Byte = ?</details>

2.  **拓扑计算**：你有 8 张 B200 (192GB)。目标是部署 130B FP16 模型（权重 260GB）。
    *   **方案 A**：1 个实例，TP=8。
    *   **方案 B**：2 个实，每个 TP=4。
    *   **方案 C**：4 个实例，每个 TP=2。
    *   请计算每个方案中，单卡剩余给 KV 的显存大小，并判断哪个方案理论吞吐最高。

3.  **通信估算**：130B 模型约有 80 层 Transformer Layer。每层 Attention 和 FFN 各做一次 All-Reduce（简化模型）。
    *   在 TP=8 模式下，生成 1 个 token 需要多少次 All-Reduce？
    *   如果网络延迟（Latency）是 10us，光通信延迟带来的**最小**时间开销是多少？

<details>
<summary>点击展开答案</summary>

1.  **答案**：
    *   权重总大小：130 * 10^9 * 1 Byte ≈ **130 GB**。
    *   TP=4 每卡权重：130 / 4 = **32.5 GB**。
    *   每卡剩余：80 - 32.5 = **47.5 GB**。
    *   *点评*：这是非常健康的显存配比，KV 空间充裕。

2.  **答案**：
    *   **方案 A (TP=8)**：总显存 1536GB。权重 260GB。每卡分摊 32.5GB。每卡剩 159.5GB。KV 极其充裕，但通信开销最大。
    *   **方案 B (2x TP=4)**每组显存 768GB。每卡分摊 65GB。每卡剩 127GB。
    *   **方案 C (4x TP=2)**：每组显存 384GB。每卡分摊 130GB。每卡剩 62GB。
    *   **吞吐判定**：**方案 C 最高**。
    *   *理由*：虽然方案 A/B 的 KV 空间更多，但 62GB 的 KV 空间对于 B200 的算力已经足够支撑很大的 Batch Size（例如 BS=128+）。在 KV 不成为瓶颈的前提下，**实例数越多（DP），总吞吐越高**，因为 TP=2 的通信开销远小于 TP=8。

3.  **答案**：
    *   通常每层 Forward 需要 2 次 All-Reduce（Attn 输出 + FFN 输出），Backward 也是 2 次（但在推理只需 Forward）。
    *   次数：80 层 * 2 = **160 次 All-Reduce / token**。
    *   延迟开销：160 * 10us = 1600us = **1.6ms**。
    *   *点评*：这只是纯延迟，还没算传输数据的时间。对于 tokens/s 来说，这 1.6ms 是无法消除的硬开销。如果有 8 张卡，这 1.6ms 是所有卡都要等的。
</details>

### 挑战题（深入思考）

4.  **跨节点陷阱**：你需要在两台机器（每台 8x A100）上运行一个超大模型，必须用到 16 卡。
    *   **策略 X**：TP=16（跨机 NVLink/IB）。
    *   **策略 Y**：TP=8（机内）+ PP=2（跨机）。
    *   请定量分析为什么策略 Y 的吞吐远高于策略 X？（提示：考虑带宽差异，NVLink ~600GB/s vs IB ~50GB/s）。

5.  **Prefill 的 OOM**：在 130B 模型 TP=4 运行时，Decode 阶段显存很稳，但在处理超长 Prompt（比如 8k tokens）的 Prefill 阶段突然 OOM。
    *   为什么 Prefill 比 Decode 更容易爆显存（除了 KV Cache 增加外）？
    *   vLLM 的哪个参数可以限制这种行为以保护吞吐稳定性？

6.  **B200 FP8 极限**：B200 支持原生 FP8 计算。如果你将 130B 模型转化为 FP8 权重 + FP8 KV Cache。
    *   单卡 B200 (192GB) 能否跑通 130B Dense？
    *   如果能，此时限制吞吐的瓶颈最可能是 Compute Bound 还是 Memory Bound？

7.  **Straggler (慢节点) 效应**：在 TP=8 模式下，如果 GPU 0-6 的利用率为 90%，但 GPU 7 的利用率只有 90% 且时钟频率低了 200MHz。
    *   这对整体 tokens/s 的影响是线性的（降低 1/8）还是木桶效应（由最慢的决定）？
    *   如何通过 vLLM 日志或 metrics 快速定位这个问题？

<details>
<summary>点击展开答案</summary>

4.  **答案**：
    *   **带宽鸿沟**：机内 NVLink 带宽 (600GB/s) 是机间 IB HDR/NDR (50-100GB/s) 的 **6-12 倍**。
    *   **TP 特性**：TP 的每次 All-Reduce 都要传输大量数据（Batch_size * Hidden_dim）。且是**同步阻塞**的。
    *   **策略 X**：跨机 TP 会导致所有计算卡在每次 Layer 传输时，都要等待慢速的 IB 网络。计算单元大部分时间在空转（Stall）。
    *   **策略 Y**：TP=8 都在机内高速完成。跨机走 PP，PP 只在切分点传输数据（点对点），且通信量远小于 All-Reduce。
    *   **结论**：策略 Y 获胜。

5.  **答案**：
    *   **原**：Prefill 阶段需要计算 Attention Matrix，其临时 Activation 大小与 `Sequence Length ^ 2` 成正比（如果不使用 FlashAttention 优化）或线性增长（FlashAttn）。但在 130B 这种大模型下，中间产生的 Activation Buffer（logits, intermediate states）在长序列下依然巨大。
    *   **参数**：`--max-num-batched-tokens` 或 `--max-model-len`。限制每次 Prefill 处理的 token 总量，强制进行 Chunked Prefill，防止瞬间 Activation 撑爆显存。

6.  **答案**：
    *   **能否跑通**：130B FP8 权重 ≈ 130GB。KV Cache FP8 也会占用空间。B200 有 192GB。剩余 ~60GB 给 KV 和 Buffer。**完全可以单卡跑通**。
    *   **瓶颈**：**Compute Bound (算力受限)**。
        *   FP8 下 HBM 带宽压力减半，且 B200 HBM 带宽极高（8TB/s）。
        *   但单卡要完成 130B 参数的计算，虽然 FP8 算力强，但计算量依然庞大。此时显存充足，Batch 可以开很大，主要瓶颈在于 Tensor Core 算不过来。

7.  **答案**：
    *   **影响**：**木桶效应（由最慢的决定）**。
    *   **原因**：TP 是同步并行的。每层的 All-Reduce 必须等所有卡到达 Barrier。GPU 7 慢，其他 7 张卡就得等它。整个系统的吞吐取决于最慢的那张卡。
    *   **定位**：查看 vLLM 的 `gpu_cache_usage_perc` 通常看不出来。需要用 `nvidia-smi dmon` 监控所有卡的功率和利用率。正常情况下 TP 所有卡应该是整齐划一的。如果 GPU 7 长期高负载而其他卡有周期性低负载（在等它），或者 GPU 7 频率/功率显著低，就是凶手。
</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 "显存利用率 90%" 的误读
*   **现象**：你设置 `gpu_memory_utilization=0.9`，但 `nvidia-smi` 显示显存没吃满，或者吞吐上不去。
*   **陷阱**：在多卡 TP 模式下，vLLM 会预分配显存。但如果你的 **Batch Size 被 Scheduler 限制了**（例如 `max_num_seqs` 设得太小），即使显存预分配了，实际有效的计算并发度也很低。
*   **修复**：在 130B 模型上，显存不再是唯一瓶颈，**计算并发度**往往是瓶颈。确保 `max_num_seqs` 足够大（如 256 或 512），逼迫 Scheduler 填满空闲的显存槽位。

### 5.2 盲目上 TP=8
*   **现象**：在 8 卡 A100 上跑 130B，直接无脑 TP=8。
*   **错误**：如前所述，如果做了量化（Int8/Int4），模型变小了。此时 TP=8 浪费了大量的通信带宽，且无法利用 Data Parallelism。
*   **修正**：**总是先计算权重大小**。如果量化后能装入 2 卡或 4 卡，请务必切分为多个实例（如 2 个 TP=4 实例）。

### 5.3 忽略 NCCL P2P Level
*   **现象**：多卡启动慢，且推理速度极慢，日志出现 "NCCL WARN: Uses socket/PCIe instead of NVLink"。
*   **原因**：IOMMU 设置、ACS 开启或者虚拟化环境导致 NVLink P2P 被禁用。
*   **排查**：运行 `nvidia-smi topo -m`。确认卡之间是 `NV` 或 `NV12` 等字。如果是 `PIX` 或 `PHB`，且你用的是 SXM/NVLink 机器，说明系统配置有误，TP 性能会极其低下。

### 5.4 CPU 瓶颈导致的 "GPU 偷懒"
*   **现象**：GPU 利用率波动大，平均只有 50%，但显存和队列都够。
*   **原因**：130B 模型的 TP 同步需要 CPU 参与协调（launch kernels）。如果 Python 进程（vLLM）被挤在一个繁忙的 CPU 核上，或者 CPU 主频低，**发令枪慢了**，运动员（GPU）自然就跑不快。
*   **修复**：检查 `top`。确保 vLLM 进程有独立的 CPU 核心（使用 `numactl` 绑核）。避免在同一台机器上运行高 CPU 负载的数据预处理任务。

---

## 6. 极致吞吐配置清单 (Recipes)

### 配方 A：A100-80GB x 8 (极致吞吐版)
*   **模型**：Llama-3-70B (或类似 130B 量级)
*   **量化**：**AWQ INT4** (关键！将权重压到 ~40GB 左右)
*   **拓扑**：**4 个实例，每个 TP=2** (DP 优先策略)
*   **命令**：
    ```bash
    # 启动第1个实例 (GPU 0,1)
    CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.api_server \
        --model <model_path> --quantization awq --tensor-parallel-size 2 \
        --port 8000 --max-num-seqs 256 &

    # 启动第2个实例 (GPU 2,3)
    CUDA_VISIBLE_DEVICES=2,3 python -m vllm.entrypoints.api_server ... --port 8001 &
    
    # ...以此类推启动4个实例
    ```
*   **说明**：通过 INT4 量化，我们将庞然大物缩小，从而利用 TP=2 的低通信优势，并并行跑 4 个实例，吞吐量将碾压单个 TP=8 FP16 实例。

### 配方 B：B200-192GB x 8 (核动力版)
*   **模型**：130B Dense FP16 (不量化)
*   **拓扑**：**4 个实例，每个 TP=2**
*   **配置重点**：
    *   B200 单卡 192GB，2 卡 384GB。权重 260GB。
    *   剩 124GB 给 KV。足够跑大 Batch。
*   **命令**：
    ```bash
    # 必须启用 FP8 KV Cache 以进一步压榨 B200 性能
    CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.api_server \
        --model <model_path> --tensor-parallel-size 2 \
        --kv-cache-dtype fp8 \
        --max-model-len 8192 --max-num-seqs 512
    ```

### 配方 C：跨节点 A100 (无路可退版)
*   **场景**：必须跑 130B FP16，单机只有 4 张卡，必须用两台机器。
*   **拓扑**：TP=4 (机内) + PP=2 (跨机)
*   **Ray 配置**：需要通过 Ray Cluster 启动。
*   **注意**：在 vLLM 中配置 PP 需要小心 `pipeline_parallel_size` 参数，并确保 Global Batch Size 足够大以掩盖 Pipeline Bubble。
