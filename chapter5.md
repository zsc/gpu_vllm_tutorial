# 第 5 章：3B Dense 极致吞吐：单卡上限、KV 主导与批处理艺术

## 1. 开篇：在奥林匹克泳池里养金鱼

对于 Qwen2.5-3B、Llama-3.2-3B 或 MiniCPM 这样的 3B 级别模型，许多工程师最大的误区是**低估了硬件的“空虚”程度**。

在 NVIDIA A100 (80GB) 或 B200 (192GB) 面前，3B 模型小得可怜。权重文件加载后仅占用不到 6-7 GB 显存。如果你按照跑 70B 模型的习惯去配置（例如 Batch Size 设为 64 或 128），你的 GPU **计算单元（SM）利用率可能只有 10%**，而**显存带宽利用率可能不足 30%**。

本章的核心任务是**“填满”**。对于 3B 模型，吞吐优化的战场不在于“节省显存”，而在于**如何制造足够大的并发压力**，让 GPU 没时间喘息。我们将探讨极端的 Batch Size、激进的 KV Cache 策略、以及如何通过多实例切分（Multi-Instance）来绕过 vLLM 调度器的单核瓶颈。

---

## 2. 核心论述：从小模型特性到极致参数

### 2.1 性能画像：3B 模型的“富裕病”

在 LLM 推理中，瓶颈通常在 **Compute Bound（算力受限，如 Prefill）** 和 **Memory Bandwidth Bound（带宽受限，如 Decode）** 之间摆动。

但对于 3B 模型：
1.  **Decode 阶段**：虽然是带宽受限，但因为模型太小，单次读取权重的耗时极短（A100 上仅需约 3ms）。
2.  **Prefill 阶段**：计算量小，极快完成。
3.  **调度开销**：Python 写的调度器（Scheduler）、CPython 的 GIL、以及 Kernel Launch 的 CPU 开销，竟然变成了主要矛盾。

**现状可视化**：

```ascii
      [ A100 80GB Timeline with Default Settings (Small Batch) ]

      GPU SMs:  | Idle ... | Compute | Idle ... | Compute | ...
      Memory:   | Idle ... | Read W  | Idle ... | Read W  | ...
      CPU:      | Schedule | Wait    | Schedule | Wait    | ...
                <---------> <------->
                 CPU瓶颈     GPU工作极快
```

**目标可视化**：

```ascii
      [ A100 80GB Timeline with Extreme Optimization ]

      GPU SMs:  | Compute (Batch A) | Compute (Batch B) | Compute (Batch A) | ...
      Memory:   | Read W + KV       | Read W + KV       | Read W + KV       | ...
      CPU:      | Schedule A (Async)| Schedule B (Async)| ... (Hiding Latency)
```

### 2.2 核心策略一：Batch Size 的暴力美学

在 vLLM 中，`max_num_seqs`（最大并发序列数）是 3B 模型的吞吐命门。

*   **常规设定**：256。这对于 3B 来说是在“怠工”。
*   **极致设定**：**1024, 2048, 甚至 4096**。
*   **逻辑**：显存剩余巨大（70GB+）。每一个额外的 Sequence 只是增加一点 KV Cache 的占用。只要显存不溢出，Batch Size 越大，单次权重读取（Weight Read）所摊薄的 Token 生成数量就越多，**有效吞吐（Effective Throughput）** 就越高。

**参数建议**：
*   `--max-num-seqs 2048` （起步价
*   `--max-num-batched-tokens 16384` （允许一次迭代处理大量 token，特别是 prefill 阶段）

### 2.3 核心策略二：KV Cache 的主导地位

对于 3B 模型，**权重是配角，KV Cache 才是显存的主人**。
A100 80GB 上，权重占 ~6GB，剩下 ~74GB 全是 KV Cache 的地盘。

1.  **Block Size 选择**：
    *   vLLM 默认 `block_size=16`。
    *   **极致建议**：对于长 Context 场景，保持 16 或 32 均可。但在极高并发下，为了减少 Block Table 的元数据管理开销，**32** 有时比 16 表现更好（虽然会有少许显存碎片浪费，但 3B 模型显存富裕，不在乎这点浪费）。

2.  **KV Cache 精度**：
    *   **KV FP16**：默认。A100 上足够快。
    *   **KV FP8 (e5m2/e4m3)**：强烈推荐。这不仅节省显存，更重要的是减少了 Decode 阶段的数据搬运量。对于 3B 模型，这意味着你可以把 Batch Size 再翻一倍。
    *   **参数**：`--kv-cache-dtype fp8` (需硬件支持或特定 Kernel)。

### 2.4 核心策略三：一卡多实例 (Multi-Process / MPS)

这是 3B 模型吞吐优化的**杀手锏**。
当 Batch Size 增加到一定程度（如 2048），你会发现吞吐不再线性增长。此时瓶颈转移到了 vLLM 的 **Scheduler（单核 CPU 逻辑）** 或 **NCCL/CUDA Kernel Launch overhead**。

**解决方案**：在一张 GPU 上运行多个 vLLM Worker。
*   **方法**：启动两个 vLLM API Server 进程，指向同一张卡（通过 `CUDA_VISIBLE_DEVICES=0`），但通过 `--gpu-memory-utilization 0.45` 限制各自的显存使用。
*   **必要条件**：开启 `nvidia-cuda-mps-control -d` (Multi-Process Service) 以实现更高效的上下文切换和硬件事分复用。
*   **收益**：利用两个 CPU 核心进行调度，掩盖 Kernel Launch 延迟，SM 利用率从 60% 提升至 90%+。

### 2.5 硬件差异化：A100 vs B200

| 特性 | A100 (80GB) 策略 | B200 (192GB) 策略 |
| :--- | :--- | :--- |
| **权重精度** | **BF16/FP16**。INT8 (AWQ) 往往因为 Kernel 开销大而变慢，除非 Batch > 4096。 | **FP8** (W8A8)。Blackwell 原生支持极好，必须用。 |
| **KV 策略** | 尽量塞满 FP16 KV，若并发受限则切 FP8 KV。 | 显存极大，直接上 FP8 KV，目标是 Batch Size 5000+。 |
| **计算瓶颈** | 容易卡在 Memory Bandwidth。 | 带宽巨大，极易卡在 **CPU 调度**。必须用多实例或 C++ Scheduler。 |
| **推荐并发** | 单卡 2 实例，每实例 Batch 1024。 | 单卡 4 实例，每实例 Batch 2048。 |

### 2.6 避免 CPU/Tokenizer 拖后腿

在 3B 模型的极速生成下（>200 tokens/s/card），Python 的 Tokenizer 可能会成为瓶颈。

*   **Rule of Thumb**：如果 `top` 命令显示 vLLM 进程的 CPU 占用率长期 100%，你的 GPU 就在空转。
*   **优化**：
    1.  **Client 端 Tokenize**：不要发 Text，发 Token IDs 给 vLLM。让 Client 集群分担 Tokenize 压力。
    2.  **关闭 Log**：`--disable-log-stats`。每秒打印日志在极致吞吐下都是昂贵的。
    3.  **分离 Detokenizer**：vLLM 输出 Token IDs，由另外的服务转回文本。

---

## 3. 本章小结

1.  **3B 核心矛盾**：显存过剩，算力过剩，但调度和带宽利用率不足。
2.  **吞吐公式**：`Max Throughput` = `Max Batch Size` (直到显存耗尽或 Latency 无法接受)。
3.  **关键动作**：
    *   拉大 `max_num_seqs` 到 1024+。
    *   在 A100 上尽量不量化权重（BF16），但可量化 KV。
    *   在 B200 上全链路 FP8。
    *   使用 MPS / 多进程切分单卡，打破 CPU 调度墙。
4.  **水位线**：如果 A100 上跑 3B 模型的总吞吐低于 **4000 decode tokens/s** (纯 Decode 阶段)，说明优化还没做到位。

---

## 4. 练习题

### 基础题

1.  **[计算] 显存填充率**
    一张 A100 80GB。加载 Qwen2.5-3B-Instruct (FP16)，占用 6.5GB。预留 3.5GB 给 Activation。
    剩余 70GB 给 KV Cache。假设 Sequence Length 固定为 4096，KV Cache 为 FP16。
    请计算：理论上 vLLM 能支持的最大发数（Batch Size）是多少？
    （提示：KV cache per token = $2 \times L \times H \times 2$ Bytes. Qwen2.5-3B: L=36, H=2048, 但注意 GQA 对 KV 的影响，Qwen2.5-3B 的 KV head 数是 2，Q head 数是 16，所以 KV 大小是标准的 2/16）。
    <details>
    <summary>点击查看答案</summary>

    **步骤**：
    1.  **模型参数**：Qwen2.5-3B, Hidden Size=2048, Layers=36。
    2.  **GQA 因子**：KV Heads = 2, Q Heads = 16。Ratio = 1/8。
    3.  **单 Token KV 大小 (标准)**：$2 \times 36 \times 2048 \times 2 \text{ Bytes} = 294,912 \text{ Bytes}$。
    4.  **应用 GQA**：$294,912 / 8 = 36,864 \text{ Bytes} \approx 36 \text{ KB}$。
    5.  **单条序列 (4096 tokens) KV 大小**：$36 \text{ KB} \times 4096 \approx 147.45 \text{ MB}$。
    6.  **总容量**：70 GB = $70 \times 1024 \approx 71680 \text{ MB}$。
    7.  **最大并发**：$71680 / 147.45 \approx 486$。
    **结论**：在全长 4096 的情况下，最大并发约 486。如果平均长度只有 1024，并发可达 ~1900。
    </details>

2.  **[配置] 找错**
    以下 vLLM 启动命令用于 A100 上的 3B 模型吞吐测试，请指出**3 个**不利于吞吐的配置：
    `python -m vllm.entrypoints.api_server --model Qwen2.5-3B --max-num-seqs 128 --enforce-eager --gpu-memory-utilization 0.7`
    <details>
    <summary>点击查看答案</summary>

    1.  `--max-num-seqs 128`：对于 3B 模型太低，导致 GPU 无法饱和。应设为 1024+。
    2.  `--enforce-eager`：强制使用 PyTorch Eager 模式，禁用了 CUDA Graph。对于小模型，CUDA Graph 对减少 CPU Launch overhead 至关重要。应移除此项（vLLM 默认开启 CUDA Graph）。
    3.  `--gpu-memory-utilization 0.7`：浪费了 30% 的显存，这 30% 本可以用来存储更多的 KV Cache 以支持更大的 Batch。应设为 0.95。
    </details>

3.  **[概念] 填空**
    在 3B 模型的推理中，Decode 阶段通常受限于 \_\_\_\_\_\_\_\_，但在极高 Batch Size 下，瓶颈可能会转移到 \_\_\_\_\_\_\_\_。
    <details>
    <summary>点击查看答案</summary>

    显存带宽 (Memory Bandwidth)；计算能力 (Compute) 或 CPU 调度 (CPU Scheduling)。
    </details>

4.  **[策略] B200 优化**
    你拿到了一台 B200。为了最大化 3B 模型的吞吐，你应该优先尝试哪种精度格式？
    A. INT4 (AWQ)
    B. FP16
    C. FP8 (W8A8)
    D. FP32
    <details>
    <summary>点击查看答案</summary>

    **C. FP8 (W8A8)**。
    Blackwell 架构有原生的 FP8 Tensor Core 加速和 FP8 显存压缩，能同时提升计算吞吐和显存带宽利用率。
    </details>

### 挑战题

5.  **[架构] MPS 切分设计**
    假设你有一张 A100 80G，要在不修改 vLLM 源码的情况下，通过启动两个 vLLM 进程来提升 Qwen2.5-3B 的总吞吐。
    请写出：
    1. 两个进程的 `gpu_memory_utilization` 应该设为多少？
    2. 需要提前运行什么命令来开启 MPS？
    3. 这种方案相比单进程方案，潜在的风险是什么？
    <details>
    <summary>点击查看答案</summary>

    1.  **Utilization**：建议设为 `0.45` 左右（预留 10% 给 MPS 守护进程和系统开销）。$0.45 + 0.45 = 0.9$。
    2.  **命令**：
        `export CUDA_VISIBLE_DEVICES=0`
        `nvidia-cuda-mps-control -d`
    3.  **风险**：
        *   **显存碎片**：两个进程分割显存，可能导致大 Batch 的 KV Cache 空间不如单进程连续空间利用率高。
        *   **OOM 连锁反应**：如果一个进程 OOM 导致 GPU 状态异常，可能影响另一个进程。
        *   **争抢 PCIe/带宽**：虽然算力分开了，但显存带宽是共享的。如果两个进程都处于重度 Memory Bound 阶段，性能提升可能不如预期（但在 3B 模型上通常主要是为了解决 CPU 调度瓶颈，所以通常有效）。
    </details>

6.  **[分析] 吞吐与延迟的背离**
    在测试中，你发现将 Batch Size 从 512 增加到 1024：
    *   Tokens/s (Throughput) 增加了 40%。
    *   Latency (Time per token) 增加了 80%。
    作为“极致吞吐”优化的负责人，你应该接受这个改动吗？为什么？
    <details>
    <summary>点击查看答案</summary>

    **应该接受。**
    因为本教程的目标前提是 **“完全不管 Latency”**。
    只要 Throughput (Tokens/s) 增加了，哪怕 Latency 增加得更多，单位时间内处理的总 Token 数也是变多了。在离线批处理场景中，我们只关心“跑完 1 亿个 Token 需要多少个 GPU 小时”，而不关心“第一个 Token 什么时候出来”。
    当然，前提是 Latency 没有大到导致 HTTP 请求超时。
    </details>

7.  **[排障] 诡异的“变慢”**
    你使用了 `max_num_seqs=2048`，但发现 vLLM 输出的日志中，`running` 状态的请求数始终卡在 500 左右，从未达到 2048，显存也没满。这可能是什么参数限制了它？
    <details>
    <summary>点击查看答案</summary>

    可能是 **Block Size** 和 **Block Number** 的限制，或者是 **Scheduler 的预算限制**。
    1.  检查 `max_num_batched_tokens`：如果这个值设得太小（例如 2048），那么即使 `max_num_seqs` 很大，Scheduler 也不敢在一个 Batch 里塞入更多 Token。
    2.  检查 KV Cache 的 Block 分配：虽然显存没满，但可能预分配的 Block 数量受限于某些内部默认配置（较少见）。
    3.  最可能的是 **Prompt 很长**：如果平均 Prompt 长度是 1000，而 `max_num_batched_tokens` 是 8192，那么系统一次只能处理 8 个请求的 Prefill，或者 Decode 阶段受到总 Token 数限制。对于 Decode，需确保 `max_num_batched_tokens` >= `max_num_seqs`。
    </details>

8.  **[合成负载] 你的测试准吗？**
    使用 `vllm benchmark_throughput` 脚本测试 3B 模型。如果使用 `--input-len 10 --output-len 10` 和 `--input-len 1000 --output-len 1000`，哪一组测出的 Tokens/s 会更高？为什么？这告诉我们在报告吞吐时必须注明什么？
    <details>
    <summary>点击查看答案</summary>

    **10/10 会看起来更高（如果是看 Request/s），但 1000/1000 的 Tokens/s 通常更高。**
    *   **Prefill 效率**：Prefill 是 Compute Bound，对于 3B 模型效率很高。长 Input 意味着大量的 Tokens 是通过高效的矩阵乘法生成的。
    *   **Decode 效率**：长 Output 意味着更多的时间花在 Memory Bound 的 Decode 上。
    *   然而，对于 3B 模型，**Prefill Tokens/s** 远大于 **Decode Tokens/s**。因此，输入越长（Prefill 占比越高），总平均 Tokens/s 通常越高。
    *   **结论**：报告吞吐时，必须注明 **Input/Output Length 分布**。否则数据毫无横向对比价值。
    </details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 5.1 量化陷阱：AWQ/GPTQ 在小模型上的“负优化”
*   **现象**：在 A100 上给 3B 模型用了 INT4 AWQ，结果吞吐比 FP16 还低。
*   **原因**：INT4 虽然减少了显存读取，但需要 Kernel 在读取后实时解包De-quantize）成 FP16 进行计算。对于 3B 这种小权重模型，如果 Batch Size 不够大（比如 < 128），解包的计算开销（Compute Overhead）会超过节省下来的带宽时间。
*   **Debug**：只有当 Batch Size 极大（> 512）且显存带宽完全打满时，INT4 才有正收益。否则请坚持用 FP16/BF16。

### 5.2 `enforce_eager` 的误用
*   **现象**：为了调试方便开启了 Eager Mode，上线后忘了关。
*   **后果**：3B 模型的吞吐下降 30-50%。
*   **原因**：小模型推理非常依赖 CUDA Graph 来消除 CPU Launch Overhead。必须确保 `enforce_eager=False`（默认值）。

### 5.3 忽略了 HTTP Server 的开销
*   **现象**：压测显示 GPU 跑满了，但客户端收到的 TPS 很低。
*   **原因**：vLLM 默认使用 FastAPI/Uvicorn。在处理每秒数千个请求的 JSON 序列化/反序列化时，Python 的 HTTP 栈会爆掉。
*   **Fix**：
    1. 使用 `--disable-log-requests`。
    2. 在生产环境前置一个性能 Gateway（如 Nginx/Envoy）做缓冲。
    3. 考虑使用 vLLM 的 gRPC 接口（如果有）或特定的 Protocol Buffers 传输。

### 5.4 显存碎片导致的“假 OOM”
*   **现象**：`gpu_memory_utilization` 设为 0.95，理论上还有 4GB，但跑了一会就 OOM。
*   **原因**：PyTorch 的内存池碎片。虽然 vLLM 管理 KV Cache 很高效，但模型自身的 Activation 和临时 Tensor 仍由 PyTorch 管理。
*   **Fix**：保守一点，设为 0.90，或者设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 来缓解碎片问题。
