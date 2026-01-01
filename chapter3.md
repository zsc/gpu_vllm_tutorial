# 第 3 章：vLLM 吞吐核心：调度、KV 管理与关键路径

## 3.1 开篇：从“推理引擎”到“显存操作系统”

在追求极致吞吐（Throughput）的视角下，vLLM 不仅仅是一个运行 PyTorch 模型的脚本，它更像是一个**异构操作系统**。
*   **CPU** 是调度器（Kernel Launcher）。
*   **GPU HBM** 是内存资源（Page Pool）。
*   **GPU Tensor Cores** 是执行单元。
*   **Inference Request** 是待调度的进程。

**本章的核心冲突**：
A100/B200 的算力（FLOPS）极其庞大，但显存带宽（Bandwidth）和容量相对稀缺。vLLM 的一切调度策略——PagedAttention、Continuous Batching、Chunked Prefill——本质上都是为了**掩盖 IO 延**，确保 Tensor Cores 在每一纳秒都有矩阵可算。

如果你不理解本章的调度预算（Budgeting）逻辑，你的调参将永远在“OOM”和“GPU 空转”这两个极端之间震荡。

---

## 3.2 吞吐的物理限制：算力与带宽的博弈

### 3.2.1 算术强度（Arithmetic Intensity）视角
为了优化吞吐，必须区分 LLM 推理的两个阶段，因为它们的瓶颈完全相反：

#### A. Prefill 阶段（Prompt 处理）
*   **操作**：矩阵乘矩阵（GEMM）。输入是 `[Batch, Seq_Len, Hidden]`。
*   **特征**：**Compute-Bound（算力受限）**。
    *   算术强度高，数据搬进 GPU 后会被反复重用。
    *   **A100/B200 表现**：Tensor Core 容易吃满。此时吞吐量取决于你能不能尽快把计算指令发给 GPU。
    *   **优化目标**：减少 Kernel 启动开销，尽快算完。

#### B. Decode 阶段（Token 生成）
*   **操作**：矩阵乘向量（GEMV）。输入是 `[Batch, 1, Hidden]`。
*   **特征**：**Memory-Bound（带宽受限）**。
    *   算术强度极低。每次为了算 1 个 Token，需要把庞大的权重（Weights）和历史 KV Cache 从 HBM 搬到芯片上，算一下，然后扔掉。
    *   **A100/B200 表现**：Tensor Core 大部分时间在等数据（Memory Stall）。
    *   **优化目标**：**通过增加 Batch Size 强行提升算术强度**。一次读取权重，计算 200 个请求的 Token，比计算 1 个请求划算 200 倍。

> **Rule of Thumb 3.1（吞吐第一定律）**:
> 在 Decode 阶段，**Batch Size 就是吞吐**。直到显存耗尽或计算单元饱和之前，Batch Size 越大，总吞吐（tokens/s）越高。

---

## 3.3 显存管理：PagedAttention 的深层逻辑

传统的 LLM 推理要求 KV Cache 在显存中物理连续，这导致了两个致命的吞吐杀手：
1.  **预留浪费**：必须按 `max_model_len` 预留显存，即使请求只有 100 token。
2.  **碎片化**：显存里有空隙，但塞不进新的长请求。

### 3.3.1 虚拟内存机制
vLLM 引入了操作系统的分页思想：
*   **Logical KV Block**：请求视角下的连续 Token 块（如 Index 0-15）。
*   **Physical KV Block**：显存中散落在任意位置的存储单元。
*   **Block Table**：记录逻辑块到物理块的映射。

**ASCII 图解：KV Block 映射与吞吐的关系**

```text
[显存池 (HBM)] - 总共 10 个 Block
| B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 |

[Request A] (需要 3 Block): 映射 -> [B1, B5, B9]
[Request B] (需要 2 Block): 映射 -> [B2, B7]
[Request C] (需要 4 Block): 映射 -> [B3, B4, B8, B10]

剩余: Block B6 (Free) -> 可以立即服务一个短请求 Request D
```

### 3.3.2 块大小（Block Size）的抉择
`--block-size`（默认 16）是一个微妙的参数：
*   **太小（如 4）**：
    *   碎片率极低（最后一个块浪费少）。
    *   但在 GPU 内核中寻址开销变大（指针跳跃多），且 Block Table 变大占用显存。
*   **太大（如 64/128）**：
    *   寻址率高，Kernel 跑得快。
    *   **尾部碎片（Internal Fragmentation）严重**。如果有 1000 个请求，每个请求最后一个 Block 平均浪费 `BlockSize / 2`。
    *   Example: `Block=128`, 1000 个请求 -> 浪费 `1000 * 64 tokens` 的显存。对于 130B 模型，这可能意味着少跑好几个并发。

> **推荐配置**：
> 在 A100/B200 上，`block-size=16` 或 `32` 通常是吞吐的最佳平衡点。不要轻易改成 128，除非你的所有请求长度都正好是 128 的倍数。

---

## 3.4 调度循环：Continuous Batching (Orca 模式)

为了不让 GPU 停下来，vLLM 摒弃了“整批进、整批出”的模式，采用**迭代级调度（Iteration-level Scheduling）**。

### 3.4.1 调度器的生命周期
每一轮 `step()`，调度器都要做三件事：
1.  **收割（Reap）**：检查哪些请求生成了 EOS（结束符），释放它们的物理 Block。
2.  **调度（Schedule）**：
    *   **Running 队列**：继续给还没跑完的请求分配一个 Token 的计算槽位。
    *   **Waiting 队列**：如果当前 Batch 的 Token 数没超标，且显存还有空闲 Block，从队列头拉取新请求（Prefill）加入当前 Batch。
    *   **Swapped 队列**：如果显存不够了，把优先级低的请求 KV 搬到 CPU 内存（Swap out，极损吞吐，应避免）。
3.  **执行（Execute）**：下发 Kernel。

### 3.4.2 吞吐的关键：填缝
Continuous Batching 的魔力在于**Prefill 和 Decode 的混合**。

**ASCII 图解：稳态下的混合 Batch**

```text
Iteration N 的组成:
-----------------------------------------------------------
| Decode Req 1 (Gen Token #50) | -> 占用 1 个槽位
| Decode Req 2 (Gen Token #99) | -> 占用 1 个槽位
| ...                          |
| Decode Req 100               | -> 占用 1 个槽位
| Prefill Req 101 (New!)       | -> 占用 500 个槽位 (Prompt)
-----------------------------------------------------------
Total Tokens: 100 (Decode) + 500 (Prefill) = 600 Tokens
```

这混合模式保证了：
1.  显存利用率始终处于高位（Decode 撑大 Batch）。
2.  计算单元利用率有 Prefill 来填充（因为 Decode 计算密度低，混入一个 Prefill 可以让 Tensor Core 忙起来）。

---

## 3.5 预算模型：A100/B200 的油门控制

调度器如何决定“这一轮能不能再塞一个请求”？它依赖严格的预算模型。

### 3.5.1 三大硬约束
你必须根据硬件调整这三个参数：

1.  **`--max-num-seqs` (Max Batch Size)**
    *   **定义**：一轮中最多处理多少个 Sequence。
    *   **限制源**：KV Cache 的物理容量。
    *   **吞吐影响**：这是 Decode 吞吐的上限。
    *   **B200 策略**：B200 显存大，这个值要开得非常大（如 512, 1024）。

2.  **`--max-num-batched-tokens`**
    *   **定义**：一轮中所有请求的 Input + Output Token 总和的最大值。
    *   **限制源**：GPU 的计算能力或显存带宽。
    *   **吞吐影响**：
        *   设太小：A100 跑不满，浪费算力。
        *   设太大：导致单次迭代耗时过长（Latency 激增），甚至 OOM（中间激活值显存爆炸）。
    *   **经验值**：A100 上通常设为 `4096` 或 `8192`。B200 可以尝试更高。

3.  **`--max-model-len`**
    *   **限制源**：位置编码（RoPE）上限或显存。
    *   **吞吐影响**：直接决定了 KV Cache 预留（block table 映射表大小）的上限。**设得越小，能跑的并发越高**。不要设为默认的 32k，除非你真的需要。

### 3.5.2 Chunked Prefill：打破“排头兵阻塞”
如果来了一个 4096 长度的 Prompt，且 `max_num_batched_tokens=2048`，怎么办？
*   **不开启 Chunked Prefill**：调度器必须暂停所有 Decode 任务，强行扩充预算，或者等待（如果是 strict mode）。这会导致 Decode 任务出现巨大的延迟抖动。
*   **开启 Chunked Prefill (`--enable-chunked-prefill`)**：
    *   将 4096 的 Prompt 切成 2 个 2048 的块。
    *   第一轮：算 Prompt [0:2048]。
    *   第二轮：算 Prompt [2048:4096]。
    *   **吞吐收益**：虽然单个 Prompt 变慢了，但它允许**Decode 任务在每轮迭代中继续运行**（只要还有剩余 Token 预算）。这对于维持**稳态吞吐**至关重要。

---

## 3.6 高级特性：Prefix Caching 与 CUDA Graph

### 3.6.1 Automatic Prefix Caching (APC)
对于含有长 System Prompt 或 Few-shot examples 的场景：
*   vLLM 维护一个全局的 Block Hash 表。
*   当新请求进来，发现 Prompt 前 500 个 token 的 Hash 与已存在的 Block 匹配，直接指向该物理 Block，引用计数 +1。
*   **吞吐暴增**：这 500 个 token **不需要计算 Prefill，也不占用新的 KV 显存**。
*   **代价**：少量 CPU Hash 计算开销。对于 30B+ 模型，这几乎总是划算的。

### 3.6.2 CUDA Graph：拯救 CPU 瓶颈
在 Batch Size 较小或模型较小（如 3B）时，GPU 执行一次迭代可能只需 2ms，但 Python 循环发射 Kernel 需要 5ms。
*   **CUDA Graph**：vLLM 预先录制好不同 Batch Size 形状的 Kernel 启动序列（Graph）。
*   **运行时**：CPU 只需发一个指令“Replay Graph ID #5”，GPU 自动跑完一串 Kernel。
*   **约束**：CUDA Graph 要求输入 Tensor 形状固定。vLLM 通过 padding 到特定的 buckets 来解决这个问题。
*   **吞吐影响**：对于 3B 模型是**救命稻草**；对于 671B MoE，作用较小（因为 GPU 计算时间远超 CPU 调度时间）。

---

## 3.7 多卡执行模型：TP 与 PP 的调度影响

当模型分布在多张 A100/B200 上时：

1.  **Tensor Parallel (TP)**：
    *   每一层都要通信（All-Reduce）。
    *   **调度视角**：所有卡必须**完全同步**。如果卡 0 决定跑 Batch A，卡 1 也必须跑 Batch A。
    *   **吞吐瓶颈**：受限于**最慢的那张卡**和 PCIe/NVLink 延迟。
2.  **Pipeline Parallel (PP)**：
    *   层被切分，卡 0 跑第一层，卡 1 跑最后一层。
    *   **调度视角**：容易出现“气泡（Bubble）”。vLLM 对 PP 的支持不如 TP 成熟，通常在纯吞吐场景下，**优先使用 TP 直到 NVLink 上限**，再考虑 PP。

---

## 3.8 本章小结

1.  **显存即吞吐**：PagedAttention 将显存碎片化降至最低，直接转化为更大的 Max Batch Size。
2.  **填满时间片**：Continuous Batching + Chunked Prefill 的目标是让 Tensor Core 在每一毫秒都处于满载状态，没有“等待数据”或“等待其他请求结束”的空隙。
3.  **预算至关重要**：`max_num_batched_tokens` 是调节 A100/B200 负载的核心旋钮。
4.  **混合负载**：最佳的吞吐通常出现在“长 Prefill + 大量短 Decode”混合运行的时刻。

---

## 3.9 练习题

### 基础题

**Q1: Token 预算计算**
假设 `max_num_batched_tokens = 4096`。当前队列中有 100 个正在 Decode 的请求（每个请求产生 1 个 token）。
此时进来一个新请求，Prompt 长度为 5000。
如果**开启**了 Chunked Prefill，本轮迭代（Iteration）的成是怎样的？（忽略对齐/padding）
<details>
<summary>点击展开提示与答案</summary>
**提示**：Decode 优先还是 Prefill 优先？Token 总数不能超 4096。

**答案**：
vLLM 的调度策略通常会优先保证正在运行的 Decode 任务（避免饥饿）。
1.  Decode 消耗：100 tokens。
2.  剩余预算：4096 - 100 = 3996 tokens。
3.  Prefill 填充：新请求的 Prompt 有 5000 tokens，本轮只能处理前 3996 tokens（作为 Chunk）。
4.  **本轮构成**：100 个 Decode tokens + 3996 个 Prefill tokens。
</details>

**Q2: Block Size 权衡**
你的业务主要是处理代码补全，Prompt 长度通常在 100-200 之间，生成长度 50 左右。
如果在 A100 上将 `block_size` 从 16 改为 256，会发生什么？
<details>
<summary>点击展开提示与答案</summary>
**提示**：计算一下每个请求的显存浪费比例。

**答案**：
严重浪费显存，吞吐量下降。
总长度约 150-250 tokens。
如果 `block_size=256`：
*   每个请求都需要分配 1 或 2 个 Block。
*   大部分请求（如总长 150）分配 1 个 Block (256)，浪费 106 个 token 的显存。
*   极端情况（如总长 260）分配 2 个 Block (512)，浪费 252 个 token 的显存。
显存利用率极低，导致能并发的请求数（Batch Size）大幅减少。
</details>

**Q3: 130B 模型的显存占用**
Llama-3-130B (BF16) 模型权重本身约占 260GB。你有 4 张 A100-80G (总 320GB)。
如果不做量化，留给 KV Cache 的空间大概有多少？这限制了什么？
<details>
<summary>点击展开提示与答案</summary>
**提示**：总显存 - 权重 - 激活缓冲(Workspace)。

**答案**：
1.  权重占用：~260GB。
2.  其他开销（CUDA context, workspace, 库）：约 10-20GB。
3.  剩余给 KV Cache：320 - 260 - 20 ≈ 40GB。
4.  限制：对于 130B 模型，KV Cache 非常大（层数多、维度大）。40GB 可能只能支撑很小的 Batch Size 或很短的 Context。这会成为吞吐的绝对瓶颈（显存容受限）。
*这也是为什么大模型推理通常需要权重量化（W8A16）或 KV Cache 量化（FP8）。*
</details>

### 挑战题

**Q4: 虚假的吞吐 (Effective Throughput)**
你正在测试 DeepSeek 671B MoE。你观察到 GPU 利用率 100%，vLLM 报告 throughput 为 2000 tokens/s。
但是，你的请求大部分是 padding 很多的（例如为了对齐到 4096 长度）。
这对“真实业务吞吐”意味着什么？vLLM 报告的 tokens/s 包含 padding 吗？
<details>
<summary>点击展开提示与答案</summary>
**提示**：vLLM 内部计算时是否计算 padding？

**答案**：
1.  vLLM 使用 PagedAttention，本质上是 **No-Padding** 的（变长序列处理）。它不会像传统 HF 那样计算大量的 padding tokens。
2.  如果你的 Input Prompt 本身人为加了 padding 字符（如 `<pad>`），vLLM 会把它们当做真实 token 处理并计算 attention。
3.  **结论**：如果 padding 是你自己加在 Prompt 里的，这 2000 tokens/s 里包含了大量无用的计算。业务有效吞吐可能只有 500 tokens/s。
*优化：去除 Prompt 中的人工 Padding，让 vLLM 处理变长序列。*
</details>

**Q5: 调度器抖动 (Scheduling Jitter)**
在 8 卡 B200 运行 TP8 时，你发现每隔几秒种，所有 GPU 的利用率会突然掉到 0% 持续 10ms，然后恢复。日志显示此时正在处理大量请求完成（Request Finished）。
可能的原因是什么？
<details>
<summary>点击展开提示与答案</summary>
**提示**：Python 垃圾回收 (GC) 或 CPU 上的后处理。

**答案**：
可能是 **Python GC** 或 **Tokenizer/Detokenizer** 造成的 CPU 阻塞。
当大量请求同时完成时，Python 进程需要做大量的 Detokenization（转回字符串）、对象销毁和状态更新。
由于 Python 的 GIL（全局解释器锁），这会暂停主调度线程。导致 GPU 没收到新的 Kernel 指令，出现空转。
*优化：将 Detokenizer 移出主进程，或使用异步结果处理。*
</details>

**Q6: MoE 的 KV Cache 卸载 (Swap)**
DeepSeek 671B 显存极其紧张。如果 vLLM 频繁触发 "Swapping out KV cache to CPU"，对吞吐有什么影响？为什么这对 MoE 尤其致命？
<details>
<summary>点击展开提示与答案</summary>
**提示**：PCIe 带宽 vs NVLink 带宽。

**答案**：
1.  **影响**：灾难性的。Swap 涉及 HBM <-> CPU RAM 的 PCIe 传输。PCIe Gen4/5 带宽（64-128GB/s）远低于 HBM 带宽（A100 2TB/s, B200 8TB/s）。
2.  **MoE 致命点**：MoE 模型通常配合 Expert Parallel (EP) 或 Tensor Parallel (TP)。Swap 操作会阻塞所有卡（同步点）。只要有一张卡在 Swap，整个 8 卡或 16 卡集群的庞大算力全部停摆等待 PCIe 传输。
*Rule: 在追求极致吞吐时，绝不允许发生 Swap。宁可拒绝请求 (OOM) 也不要 Swap。*
</details>

---

## 3.10 常见陷阱与错误 (Gotchas)

### 1. 3B 模型死于 CPU Overhead
*   **现象**：在 B200 上跑 Qwen-3B，Batch Size 很大，但 GPU 利用率很低，tokens/s 甚至不如 13B 模型。
*   **原因**：模型太小，计算太快。Python 调度器发射 Kernel 的速度赶不上 GPU 执行的速度。
*   **调试**：查看 `gpu_utilization` 监控。如果波动剧烈（锯齿状），说明是 CPU 瓶颈。
*   **修复**：必须启用 CUDA Graph (`--enforce-cuda-graph`)，并尽可能调大 `--max-num-seqs`。

### 2. 忽略了 `max_model_len` 的默认值
*   **现象**：明明显存够，但能跑的并发数（Batch Size）上不去。
*   **原因**：vLLM 默认可能根据 `config.json` 将 `max_model_len` 设为 32k 甚至 128k。这导致 Block Manager 为每个请求的逻辑地址空间预留了过大的映射表（虽然物理块是按需的，但元数据有开销），或者受限于 RoPE 使得 vLLM 限制了 Slot 数量。
*   **修复**：显式设置 `--max-model-len` 为你业务实际需要的最大值（如 4096 或 8192）。

### 3. NCCL 通信阻塞调度
*   **现象**：多机推理时，吞吐远低于单机线性扩展。
*   **原因**：vLLM 的调度器默认是同步的。如果网络（IB/RoCE）有抖动，NCCL 操作会卡住 Python 进程，导致调度器无法处理下一个 Token，整个流水线停滞。
*   **注意**：这不是 vLLM 参数能直接解决的，属于基础设施层，但在 vLLM 层面表现为“莫名其妙的卡顿”。

### 4. 显存利用率 (`gpu_memory_utilization`) 设太满
*   **现象**：设为 0.99 想榨干显存，结果跑一会就 OOM 或 crash。
*   **原因**：除了 KV Cache，PyTorch 运行时、NCCL 缓冲、激活值（Activation）都需要显存。特别是使用了 Chunked Prefill 或大 Batch Decode 时，**激活值**的显存占用是动态波动的。
*   **建议**：A100 上建议 0.90 - 0.95。B200 上显存极大，0.90 通常足够，留点 buffer 给峰值激活值保平安。

### 5. 误解 `max_num_batched_tokens` 对 MoE 的意义
*   **陷阱**：MoE 模型参数量大（671B），但激活参数小（37B）。
*   **错误操作**：按照 671B Dense 模型的标准去置极小的 `max_num_batched_tokens`（如 2048），生怕 OOM。
*   **后果**：GPU 严重吃不饱。MoE 的计算/显存比完全不同。
*   **正确**：MoE 应该按照其**激活参数量**（Active Params）对应的 Dense 模型规模来设置 Token Budget。对于 DeepSeek 671B，你可以推得非常高（如 16k+，具体视 TP/EP 而定）。
