# 第 4 章：通用吞吐优化总览：从“能跑”到“吃满”再到“可扩展”

## 1. 开篇段落

在前面的章节中，我们确立了 **Tokens/s (Steady State)** 为唯一北极星指标。本章我们将揭开 vLLM 性能调优的黑盒，建立一套**通用的、极端的、数学导向的**调优方法论。

在 A100/B200 这种高性能硬件上，**默认配置是最大的敌人**。vLLM 的默认参数（如 `max_num_seqs=256`）通常是为了兼顾延迟敏感的在线服务而设。但在离线批处理或高并发场景下，这些参数会导致 GPU 算力闲置（Compute Bubbles）和显存带宽浪费。

本章不仅仅是告诉你“调大参数”，而是要教你如何计算硬件的物理极限，并根据**Roofline Model（屋顶线模型）**来判断当前是卡在显存带上，还是卡在 Tensor Core 算力上。我们将深入探讨 Batching 机制的第一性原理、并行策略的通信代价、以及如何通过“显存换算力”的策略，将 A100 和 B200 的每一滴性能榨干。

**学习目标**：
1.  **诊断能力**：能通过观察 GPU 指标，一针见血地指出瓶颈（显存容量 vs 带宽 vs 算力 vs 调度）。
2.  **核心参数掌控**：深度理解 `max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization` 及其相互制约关系。
3.  **并行策略决策**：能够计算 Tensor Parallel (TP) 带来的通信损耗，并在 TP 和 Data Parallel (DP) 之间做出符合“吞吐最大化”的选择。
4.  **架构感知**：针对 A100 (BF16/INT8) 和 B200 (FP8) 制定截然不同的优化路线。

---

## 2. 核心论述

### 4.1 先判瓶颈类型：基于 Roofline 的“望闻问切”

在调整任何参数之前，你必须知道你的系统卡在哪里。我们用一个简化版的 Roofline 模型来分类瓶颈。

```ascii
Perf (T/s)
   ^
   |           [Compute Bound: 算力受限]
   |          /--------------------------- (硬件峰值 TFLOPS)
   |         /  ^
   |        /   | 增加 Batch Size 收益递减
   |       /    | 需优化：量化 (W8A8/FP8)、算子融合
   |      /
   |     / [Memory Bandwidth Bound: 带宽受限]
   |    /   ^
   |   /    | 增加 Batch Size = 直接提升吞吐 (直到撞墙)
   |  /     | 需优化：KV Cache 压缩、GQA、增加 TP (增加总带宽)
   | /
   +------------------------------------------------> Arithmetic Intensity (Ops/Byte)
            (计算密度 ≈ Batch Size * Seq Len)
```

**吞吐优先视角的诊断表**：

| 瓶颈类型 | 关键指标表现 (nvtop / nsys / vllm logs) | 物理含义 | 吞吐优先的解决“药方” |
| :--- | :--- | :--- | :--- |
| **带宽受限** (Bandwidth Bound) | `SM Util` < 60%, `Mem Util` > 80% | 数据搬运太慢，Tensor Core 在等数据。常见于 Decode 阶段或 Batch Size 过小。 | **猛加 Batch Size** (增 `max_num_seqs`)；使用 GQA 模型；减少 TP (如果单卡能放下)。 |
| **算力受限** (Compute Bound) | `SM Util` > 90%, `Mem Util` 任意 | Tensor Core 冒烟了。常见于 Prefill 阶段或超大 Batch Size 的 Decode。 | **恭喜，这是理想状态**。若想更快：上 B200 FP8；使用 INT8/FP8 量化；减少模型层数。 |
| **显存容量受限** (Capacity Bound) | vLLM 频繁打印 evicted/swapped，KV Cache usage 长期 99.9% | 显存塞不下更多并发请求的 KV Cache，导致调度器无法合批。 | **启用 FP8 KV Cache**；增加 TP (用多卡显存拼凑)；降低 `max_num_seqs` (接受吞吐上限)。 |
| **调度/CPU受限** (Overhead Bound) | GPU 利用率呈锯齿状 (0% -> 100% -> 0%)，CPU 单核 100% | GPU 处理极快，但 Python 调度器或 Tokenizer 喂数据的速度跟不上。 | **Chunked Prefill**；启用 C++ Tokenizer；开启 Prefix Caching；增大 `max_model_len` 减少请求频次。 |
| **通信受限** (Communication Bound) | 多卡环境，NCCL Kernel 耗时占比 > 20% | TP 切分过细，计算时间 < 通信时间。 | **降级 TP，升级 DP** (如 8卡 TP 改为 2组 4卡 TP)；检查 NVLink 拓扑；换用多机 RDMA。 |

---

### 4.2 三段式调参法：稳态吞吐的爬坡曲线

不要试图“一步到位”。吞吐优化是一个逼近极限的过程。

#### 第一阶段：基线建立 (Baseline)
*   **目标**：不 OOM，不 Crash，能跑通。
*   **操作**：使用默认配置，仅调整 `tensor-parallel-size` 以适配显存。
*   **验证**：使用 `vllm benchmark_throughput` 跑通测试。此时吞吐量通常只有极限的 30%-50%。

#### 第二阶段：单机饱和 (Saturation) —— 最关键的步骤
*   **目标**：将 GPU 显存填满，强迫进入 Compute Bound 或 Bandwidth Bound 的边界。
*   **操作**：
    1.  **显存水位**：设置 `--gpu-memory-utilization 0.95` (甚至 0.98，如果是纯离线)。
    2.  **最大序列数**：从 256 开始，倍增测试 (512 -> 1024 -> 2048...)。
    3.  **Token 批处理**：`--max-num-batched-tokens` 设为 `max(16384, max_model_len)`。
*   **信号**：当继续增加 Batch Size 导致 OOM，或者 Tokens/s 不再增长（甚至微降）时，停止。

#### 第三阶段：扩展与量化 (Scaling)
*   **目标**：突破物理显存限制，利用低精度计算单元。
*   **操作**：
    *   **A100**：启用 `kv-cache-dtype=fp8` (如果支持) 或模型权重量化 (AWQ/GPTQ INT4/INT8)。
    *   **B200**：必须启用 `--quantization fp8` 和 `--kv-cache-dtype fp8`。B200 的 FP8 Tensor Core 性能是 BF16 的 2 倍，不用就是浪费。
    *   **拓扑**：调整 TP/PP 策略（详见 4.5 节）。

---

### 4.3 批处理的第一性原理：为什么 `max_num_batched_tokens` 很重要

vLLM 采用 **Continuous Batching (Orca)**，这意味着它不再像传统 HF 那样按“请求个数”来 Batch，而是按“Token 个数”来 Batch。

*   **`--max-num-seqs` (最大并发请求数)**：
    *   **直觉**：连接池大小。
    *   **吞吐影响**：决定了 KV Cache 的总开销上限。
    *   **配置策略**：**贪婪策略**。对于 7B/13B 小模型，A100 上可以轻松开到 **1024 或 2048**。对于 70B+ 大模型，受限于显存，可能只能开到 **128 或 256**。
    *   *Rule-of-Thumb*：只要不 OOM，越大越好。这是对抗 Memory Bandwidth Bound 的唯一武器。

*   **`--max-num-batched-tokens` (单次迭代最大 Token 数)**：
    *   **直觉**：GPU 一口能吃多少饭。
    *   **吞吐影响**：主要影响 **Prefill (首字生成)** 的吞吐。如果你的输入 Prompt 很长（如 10k），而该参数设为 2048，vLLM 会被迫把这个 Prompt 拆成 5 次前向传播（Chunked Prefill），增加了调度开销。
    *   **配置策略**：在 A100/B200 上，默认值通常太保守。**建议设为 16384 或 32768**（前提是显存够）。这能显著提升长文档处理的吞吐。

*   **Chunked Prefill (`--enable-chunked-prefill`)**：
    *   **机制**：将长的 Prefill 拆分，和 Decode 任务混合在一个 Batch 中执行。
    *   **吞吐视角**：虽然它主要是为了降低延迟（减少 Head-of-Line Blocking），但在高并发场景下，它能**平滑 GPU 负载**，避免 GPU 在 Prefill 阶段过载而在 Decode 阶段空闲，从而维持更高的平均 SM 利用率。**建议开启**。

---

### 4.4 显存水位策略：KV Cache 的寸土必争

显存是吞吐的燃料。公式如下：

$$ \text{KV Capacity (Tokens)} = \frac{\text{Total VRAM} \times \text{Util\%} - \text{Model Weights} - \text{Activation Buffer}}{\text{Size per Token (Bytes)}} $$

其中 `Size per Token` = `2 * layers * hidden_dim * sizeof(dtype)`.

*   **`--gpu-memory-utilization`**：
    *   **A100 80G**：设为 **0.95**。留 4GB 给 PyTorch Context 和 Activation 绰绰有余。
    *   **B200 180G**：设为 **0.98**。B200 显存巨大，2% 的余量就是 3.6GB，足够安全。
    *   **Gotcha**：如果你使用了很高的 TP（如 TP=8），每张卡的 Activation 开销会变小（切分了），但 NCCL buffer 会占用显存。此时 0.95 是安全线。

*   **KV Cache 量化 (`--kv-cache-dtype`)**：
    *   **fp16**：默认。稳妥。
    *   **fp8**：**吞吐神器**。KV Cache 显存占用减半 $\rightarrow$ Batch Size 翻倍 $\rightarrow$ 吞吐大幅提升。
    *   **auto**：vLLM 会根据模型配置自动决定。建议手动指定以确保预期行为。

---

### 4.5 并行策略：TP vs PP vs DP 的吞吐优先级

这是多卡/多机优化的核心。请背诵以下优先级：
**DP (Data Parallel) > TP (Tensor Parallel) > PP (Pipeline Parallel)**

1.  **Tensor Parallel (TP)**：
    *   **代价**：极高。每次 Matrix Multiply 后都需要 All-Reduce。PCIe (A100) 甚至 NVLink (A100 SXM) 都会成为瓶颈。
    *   **吞吐法则**：**最小化 TP**。
    *   *案例*：在 8x A100 上跑 Llama3-8B。
        *   ❌ TP=8：显存大量浪费，通信延迟极高，吞吐低。
        *   ✅ TP=1, Replicas=8：启动 8 个独立程。吞吐是 TP=8 的 5-6 倍。
    *   *例外*：当单卡显存不足以放下模型权重 + 最小 KV Cache 时，必须用 TP。

2.  **Pipeline Parallel (PP)**：
    *   **代价**：GPU 空转（Pipeline Bubble）。
    *   **吞吐法则**：**仅在 TP 无法扩展时使用**。
    *   *案例*：DeepSeek 671B。单机 8 卡放不下，必须跨机。此时 TP 跨机太慢，必须用 PP 跨机，TP 保持在机内。

3.  **Data Parallel (DP / Replicas)**：
    *   **代价**：无（除了显存冗余）。
    *   **吞吐法则**：**最大化 DP**。只要显存够，优先做 DP。

---

### 4.6 推荐配置模板 (A100 vs B200)

请直接复制以下模板作为起点。

#### 场景 A：A100-80G x8 (SXM4) - Llama3-70B Dense
*策略：TP=4 (2个实例)，榨干显存，避免 TP=8 的通信损耗。*

```bash
# 启动第一个实例 (卡 0-3)
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-70B-Instruct \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 512 \
    --max-num-batched-tokens 16384 \
    --enable-chunked-prefill \
    --port 8000 &

# 启动第二个实例 (卡 4-7)
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-70B-Instruct \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 512 \
    --max-num-batched-tokens 16384 \
    --enable-chunked-prefill \
    --port 8001 &
```

#### 场景 B：B200-180G x1 - Qwen2.5-72B Dense (FP8)
*策略：B200 单卡显存巨大且支持 FP8，单卡直接跑 72B，无需 TP，吞吐爆炸。*

```bash
# 假设模型已经是 FP8 格式，或者在线转换
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-72B-Instruct-FP8 \
    --quantization fp8 \
    --kv-cache-dtype fp8 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.98 \
    --max-num-seqs 1024 \             # B200 显存极大，并发拉满
    --max-num-batched-tokens 32768 \  # B200 算力强劲，Prefill 拉满
    --trust-remote-code
```

---

## 3. 本章小结

1.  **吞吐 = Batch Size = 显存**：所有优化的本质都是为了腾出显存来塞入更大的 Batch Size，直到算力跑满。
2.  **Roofline 意识**：A100 上 BF16 推理通常是 Memory Bound，B200 上 FP8 推理更容易达到 Compute Bound。
3.  **TP 的双刃剑**：TP 虽然增加了总显存带宽，但引入的通信延迟往往得不偿失。在吞吐优先场景下，能用 DP 就别用 TP。
4.  **参数三板斧**：
    *   `--max-num-seqs`：不仅要大，要极大。
    *   `--max-num-batched-tokens`：只要不 OOM，越大越好。
    *   `--gpu-memory-utilization`：0.95 是及格线。

---

## 4. 练习题

### 基础题

**Q1: 显存水位的精确计算**
假设使用 A100 80GB，加载 Llama-3-8B-Instruct (FP16)。参数量 8B。
1. 计算模型权重占用（不考虑 runtime overhead）。
2. 如果设置 `--gpu-memory-utilization 0.9`，剩余少显存给 KV Cache？
3. Llama-3 的 `hidden_size=4096`, `num_layers=32`, `num_heads=32`, `num_kv_heads=8` (GQA)。计算 1个 Token 的 KV Cache 大小。
4. 结合 (2) 和 (3)，计算理论上能容纳多少个 Token？

<details>
<summary>点击展开提示与答案</summary>

**答案**：
1.  **权重**：$8 \times 10^9 \times 2 \text{ Bytes} \approx 16 \text{ GB}$ (实际上约为 15GB，因部分参数不占满)。
2.  **可用显存**：$80 \times 0.9 = 72 \text{ GB}$。
    **KV 预算**：$72 - 16 = 56 \text{ GB}$。
3.  **单 Token KV 大小**：
    公式：$2 \times \text{layers} \times \text{num\_kv\_heads} \times \text{head\_dim} \times \text{sizeof(FP16)}$
    Head Dim = $4096 / 32 = 128$。
    Size = $2 \times 32 \times 8 \times 128 \times 2 = 131,072 \text{ Bytes} \approx 0.13 \text{ MB}$。
    *(注意：这里因为 GQA，KV heads 是 8 而不是 32，节省了 4倍显存)*
4.  **总 Token 容量**：
    $56 \text{ GB} / 131072 \text{ Bytes} \approx 458,752 \text{ Tokens}$。
    如果平均序列长度是 1000，并发量理论上限约为 458。
</details>

**Q2: 并行策略选择**
你有 4 张 A100 (80GB) 通过 PCIe 连接（无 NVLink）。你要部署 Qwen1.5-14B (FP16, 权重约 28GB)。
A) TP=4 (1个实例)
B) TP=2 (2个实例)
C) TP=1 (4个实例)
请按吞吐量从高到低排序，并解释原因。

<details>
<summary>点击展开提示与答案</summary>

**答案**：
**排序：C > B > A**
*   **C (TP=1, 4实例)**：单卡 28GB 权重，剩 50GB+ 给 KV。PCIe 带宽不参与推理计算，无通信开销。吞吐量 = 4倍单卡吞吐。
*   **B (TP=2, 2实例)**：跨卡 PCIe 通信带宽低 (~32GB/s)，TP 通信会显著拖慢推理。
*   **A (TP=4, 1实例)**：所有卡都要通过 PCIe 同步，速度最慢。
*   *结论*：在 PCIe 环境下，绝对要避免 TP，除非单卡放不下。14B 模型单卡随便放，所以 TP=1 最优。
</details>

### 挑战题

**Q3: 极限批处理的副作用**
在 B200 上，你将 `--max-num-seqs` 设为 4096，`--max-num-batched-tokens` 设为 65536。在稳态下，GPU 利用率达到了 98%。
但在监控中发现，**Average Generation Throughput (Decode Tokens/s)** 反而比参数较小时略有下降。请分析可能的原因（提示：考虑 Attention 计算特性和调度开销）。

<details>
<summary>点击展开提示与答案</summary>

**提示**：
1. 随着 Batch Size 增加，Attention 计算量是线性的吗？
2. 如果 KV Cache 过于分散，显存访问效率如何？

**答案**：
1.  **Attention 拖累**：虽然 Decode 阶段计算主要是矩阵乘向量（线性），但在超大 Batch 下，加载海量 KV Cache 到 SM 的开销变得巨大。
2.  **L2 Cache 抖动**：当 Batch Size 过大（4096），活跃的 KV Cache block 可能超过了 GPU L2 Cache 的容量，导致频繁的 L2 Cache Miss，回退到 HBM 读取，降低了有效带宽利用率。
3.  **调度开销**：CPU 遍历 4096 个请求的状态、采样 token、更新指针需要时间。如果 Python 层的调度时间超过了 GPU 执行一次 Step 的时间（在 B200 上极快），GPU 就会空转等待 CPU。这叫 **CPU-bound in disguise**。
</details>

**Q4: 预填充与解码的分离 (Advanced)**
为了极致吞吐，你决定手动将流量拆分为两类：Prefill 请求和 Decode 请求（假设架构支持）。
在 vLLM 中，如果一个实例专门只做 Prefill，另一个专门只做 Decode（通过 KV Cache 传输），哪一个阶段通常是 Compute Bound，哪一个是 Memory Bound？这如何影响你在两类实例上的 `--max-num-batched-tokens` 设置？

<details>
<summary>点击展开提示与答案</summary>

**答案**：
*   **Prefill 实例**：通常是 **Compute Bound**。因为 Prompt 处理是密集的矩阵乘法。
    *   优化：设置极大的 `--max-num-batched-tokens`，让 GPU 满载计算。
*   **Decode 实例**：通常是 **Memory Bound**。因为每次只生成 1 个 token，需要搬运整个 KV Cache。
    *   优化：需要极大的 `--max-num-seqs` (Batch Size) 来掩盖内存延迟。`--max-num-batched-tokens` 只要覆盖 Batch Size 即可。
*   *现实*：vLLM 的 Chunked Prefill 试图在同一个实例内平衡这两者，但在极致优化场景下，分离架构（如 Splitwise/DistServe）确实能进一步提升吞吐。
</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 "OOM at Steady State" (稳态 OOM)
*   **现象**：服务启动正常，运行 10 分钟后突然 Crash，报错 OOM。
*   **原因**：显存碎片化。虽然总剩余显存够，但申请不到连续的大块显存（PyTorch 分配器特性）。或者 PyTorch 内部的 Cache 没释放。
*   **吞吐优先修复**：
    1.  **不要** 降低 Batch Size（这是逃避）。
    2.  设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
    3.  稍微调低 `--gpu-memory-utilization` 从 0.95 到 0.92，给碎片留空间。

### 5.2 忽视了 Tokenizer 的 CPU 开销
*   **现象**：Qwen-72B 在 B200 上跑，GPU 利用率只有 60%，但显存没。
*   **原因**：Qwen 的 Tokenizer 词表很大，编解码慢。如果并发高，Python 线程卡在 Tokenizer 上。
*   **修正**：
    *   检查 vLLM 版本，确保使用了 `vllm-fast-tokenizer`。
    *   如果是 HTTP 服务，考虑在 Client 端做 Tokenization，发送 Token ID 给 Server（Payload 会变大，但省去了 Server CPU 开销）。

### 5.3 错误的量化格式
*   **错误**：在 B200 上使用了 AWQ (INT4) 格式的模型。
*   **后果**：B200 对 INT4 的支持不如 FP8 原生且高效。AWQ 需要解包 Kernel，可能导致计算受限。
*   **修正**：在 B200 上，**FP8 是唯一真神**。尽量寻找或转换模型为 FP8 格式。

### 5.4 NCCL Hang 与 PCIe P2P
*   **现象**：多卡 TP 推理时，偶尔卡死，必须重启。
*   **原因**：IOMMU 开启或者 PCIe ACS 导致 P2P 通信受阻或不稳定。
*   **修正**：在 BIOS 中关闭 ACS，或通过驱动参数开启 NVLink P2P。这在消费级主板插 A100/B200 PCIe 卡时尤为常。对于 SXM 机型，通常运维已配置好，但需检查 `nvidia-smi topo -m` 确认所有卡之间都是 NVLink 连接。
