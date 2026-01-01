# 第 8 章：基准、监控、排障与成本：让吞吐长期稳定在“顶格”

## 8.1 基准报告模板：必须记录的“犯罪现场”

在追求极致吞吐的工程实践中，**不可复现的 benchmark 等于没有 benchmark**。很多时候，吞吐的波动并非来自模型本身，而是来自环境的微小差异。

一份合格的“吞吐优先”基准报告，必须像刑侦档案一样记录所有变量。以下是标准模板，缺失任何一都会导致结论失效。

### 8.1.1 核心审计字段表

| 类别 | 关键字段 (Key Fields) | 为什么这对吞吐至关重要？ |
| :--- | :--- | :--- |
| **硬件指纹** | GPU SKU (e.g., A100-SXM4-80GB 400W), CPU Arch, **NUMA Topology**, Memory Bandwidth, NIC Speed (IB/RoCE) | 400W 的 A100 比 300W 的 A100 吞吐高 15% 是常事；NUMA 配置错误会扼杀数据加载速度。 |
| **软件快照** | vLLM Commit SHA, PyTorch Ver, CUDA Ver, NCCL Ver, Driver Ver, Docker Image Hash | vLLM 的 scheduler 逻辑每周都在变；NCCL 版本直接决定 DeepSeek 671B 的跨机扩展性。 |
| **模型配置** | Model Name, Precision (W/KV/Act), Quantization Method, **Parallel Strategy (TP/PP/EP)** | 明确是 TP8 还是 TP4+PP2。DeepSeek 的 EP 策略必须显式记录（如 `expert_parallel_size`）。 |
| **负载特征** | Dataset Name, **Input Length (Mean/Std)**, **Output Length (Mean/Std)**, Arrival Rate (Poisson/Inf) | "Input 1K / Output 100" 和 "Input 100 / Output 1K" 的瓶颈完全不（前者算力，后者带宽）。 |
| **关键参数** | `max_num_seqs`, `max_model_len`, `gpu_memory_utilization`, `block_size`, `enforce_eager`, `swap_space` | 这些是决定 Batch Size 上限的基因。 |
| **环境底噪** | GPU Clock Speed (Locked?), GPU Temperature, Peer Interference | 记录测试时的 GPU 频率。如果未锁频，热降频会导致稳态吞吐缓慢下滑。 |

> **Rule of Thumb (可复现性法则)**：
> 在报告中附上 `pip freeze` 和 `env` 的输出快照，以及启动命令的完整 copy-paste。如果隔壁组的实习生不能在同样硬件上跑出误差 <3% 的结果，你的报告就是无效的。

---

## 8.2 吞吐三张图：解剖 vLLM 的性能心脏

不要只看一个总的 tokens/s。为了优化，必须将吞吐拆解为三个正交的维度。

### 8.2.1 图一：Prefill Throughput (Prompt Processing)
*   **定义**：单位时间内处理的 Input Tokens 数量。
*   **物理意义**：反映 **Tensor Core 计算能力 (Compute Bound)**。
*   **A100/B200 特征**：
    *   随着 Batch Size (Prompt 数量) 增加，该值应线性上升，直到触及 TFLOPS 墙。
    *   B200 上启用 FP8 后，此数值应接近 A100 的 2-3 倍。
*   **异常诊断**：如果曲线过早平缓，说明 CPU 调度慢或 Attention Kernel 未选中最优实现。

### 8.2.2 图二：Decode Throughput (Token Generation)
*   **定义**：单位时间内生成的 Output Tokens 数量。
*   **物理意义**：反映 **HBM 显存带宽利用率 (Memory Bound)**。
*   **吞吐优先策略**：
    *   这是最重要的指标。目标是让 `Total Token Size (Batch * Hidden)` 足够大，大到单次读取权重的开销被充分分摊。
    *   **极致打法**：只要显存不 OOM，疯狂增加 `max_num_seqs`。虽然单 token 延迟增加，但总吞吐会上升，直到显存带宽饱和。

### 8.2.3 图三：Effective System Throughput (End-to-End)
*   **定义**：$\frac{\sum(\text{Input Tokens} + \text{Output Tokens})}{\text{Total Elapsed Time}}$
*   **陷阱**：这个指标受 Input/Output 长度比影响极大。
    *   **IO 密集型 (Chat)**：Decode 占主导，吞吐低。
    *   **阅读理解型 (Analysis)**：Prefill 占主导，吞吐高（这是“假快”，因为 Prefill 本来就快）。
*   **规范**：报告此指标时，必须注明 I/O 长度比（例如 1:1, 10:1）。

---

## 8.3 解码策略与吞吐：贪婪是美德

采样参数（Sampling Parameters）不仅影响生成质量，更直接决定吞吐上限。

### 8.3.1 策略代价阶梯表

| 策略 | 参数示例 | 吞吐影响 | 显存代价 | 建议 (吞吐优先) |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy** | `temperature=0` | **基准** | 低 (1 slot/seq) | **默认首选** |
| **Stochastic** | `top_p=0.9, temp=0.8` | **极低** (<2%) | 低 (1 slot/seq) | 可接受，需注意随机数生成器的 CPU 开销 |
| **Beam Search** | `use_beam_search=True, n=4` | **毁灭性** (-75%+) | **极高** (4 slots/seq) | **绝对禁止** (除非业务强推) |
| **Best-of-N** | `best_of=4` | **中等** (+/-) | 中 (N slots/seq) | 并行生成 N 个，显存够大时吞吐可能反而高（算力利用更充分） |

> **关键机制**：
> Beam Search 为什么是吞吐杀手？因为它迫使你在 KV Cache 中为每个请求维护 `beam_width` 倍的 slot。这意味着你的 `max_num_seqs` 必须除以 `beam_width`，直接导致 Batch Size 缩水，GPU 从计算密集退化为带宽闲置。

---

## 8.4 Profiling 最小流程：只看吞吐

当吞吐未达预期时，不要盯着某行 CUDA 代码看。我们需要宏观的流水线视图。

### 8.4.1 工具：Nsight Systems (nsys)
我们不关心纳秒级的 kernel 优化，我们关心**流水线气泡 (Pipeline Bubbles)**。

**命令模板**：
```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cublas-verbose \
  --sample=cpu \
  --output=throughput_debug_%p \
  --duration=30 \
  python3 -m vllm.entrypoints.openai.api_server ...
```

### 8.4.2 吞吐诊断的三步走

1.  **看 GPU 占用条 (Timeline)**：
    *   **理想状态**：GPU 这一行是密不透风的实心颜色块（Blue/Green），没有一丝缝隙。
    *   **问题状态**：有很多微小的黑色缝隙（Gaps）。
        *   *Gap < 10us*：Kernel Launch 开销，通常正常。
        *   *Gap > 500us*：**CPU 瓶颈**。Python 调度器没跟上，或者 CPU 在做复杂的采样后处理。
        *   *Gap > 5ms*：**通信瓶颈** (NCCL)。多卡同步在等。

2.  **看 Kernel 名字**：
    *   如果是 **Prefill** 阶段，应该看到 `gemm` 占主导。
    *   如果是 **Decode** 阶段，应该看到 `attention` (FlashInfer/FlashAttn) 和 `gemv` 占主导。
    *   如果是 **MoE** (DeepSeek 671B)，检查 `ncclKernel` (All-to-All) 的占比。如果超过 30%，说明卡间互联带宽不足（如 PCIe P2P 没开，或跨节点带宽打满）。

3.  **看 CPU 线程**：
    *   检查 Tokenizer 线程是否跑满。如果 Tokenizer 是瓶颈，GPU 会周期性饥饿。

---

## 8.5 运行时监控：仪表盘上的生命线

在生产环境（Grafana/Prometheus）中，以下指标必须配置报警。

### 8.5.1 vLLM 核心指标详解

1.  **`vllm:num_requests_waiting` (排队数)**
    *   **期望值**：**> 0**。
    *   **解读**：在吞吐优先场景，队列**永远不能空**。队列空了意味着 GPU 在空转等待网络请求。必须时刻保持积压，让 Scheduler 每次都能拼出最大的 Batch。

2.  **`vllm:gpu_cache_usage_perc` (KV Cache 利用率)**
    *   **期望值**：**90% - 98%**。
    *   **解读**：这是 Batch Size 的晴雨表。
        *   *< 80%*：系统太闲，或者 `max_num_seqs` 设置太保守，显存被浪费了。
        *   *100%*：**危险**。触发了 Recomputation (Preemption)，性能会断崖式下跌。理想情况是贴着 98% 跑。

3.  **`vllm:num_requests_running` (并发数)**
    *   **期望值**：接近 `max_num_seqs`。
    *   **解读**：如果 Cache 利用率很低，但 Running 数卡住了，说明瓶颈在 `max_num_seqs` 限制，而不是显存。

### 8.5.2 硬件层监控 (DCGM)

*   **SM Active (Tensor Core)**:
    *   Prefill 阶段应接近 100%。
    *   Decode 阶段 A100 通常在 30%-60%（正常，因为受限于带宽）。B200 由于带宽暴涨，SM Active 可能会更高。
*   **PCIe RX/TX Throughput**:
    *   监控数据加载速度。如果是 130B+ 模型，还要监控权重加载速度（首次启动）。
*   **NVLink Bandwidth**:
    *   **DeepSeek MoE 命门**。监控 `nvlink_throughput_data_tx`。如果某张卡明显低于其他卡，可能是物理连线松动或 Lane 损坏。

---

## 8.6 vLLM 指标解读：Scheduler Wait 与 KV Block

**深入理解 `Scheduler` 的决策日志**（需开启 `VLLM_LOGGING_LEVEL=DEBUG`）：

*   **Waiting for blocks**: 表示显存不够了，新请求进不来。这是吞吐饱和的标志。
*   **Waiting for slots**: 表示并发数达到 `max_num_seqs` 上限，尽管显存还有空。这是配置不当的标志（应调大 `max_num_seqs`）。
*   **Swapped out**: 求被换出到 CPU 内存。**绝对要避免**。Swap 带来的 PCI-e 传输开销会瞬间摧毁吞吐。宁可排队，也不要 Swap。

---

## 8.7 OOM 与碎片：吞吐优先下的显存管理

为了吞吐，我们将 `gpu_memory_utilization` 设为 0.95 或更高，这就像在悬崖边开车。

### 8.7.1 碎片化陷阱
PyTorch 自身的显存分配器（Caching Allocator）在大 Batch 动态 Shape 变化时容易产生碎片。
*   **现象**：`nvidia-smi` 显示显存满了，但 vLLM 报错无法分配 20MB 的 activation buffer。
*   **对策**：
    1.  **设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**。这能显著减少碎片导致的 OOM。
    2.  **调大 `block_size`**：从默认 16 调至 32/64（针对长文本）。减少 Block 数量，减轻元数据压力。

### 8.7.2 兜底策略：重启
在离线批处理场景，如果发现显存碎片率（Allocated / Reserved）恶化：
*   **Rule of Thumb**：不要试图在运行时整理碎片。**直接重启 Worker**。设计系统时，必须容忍 Worker 随时重启，任务重新分发。这是保持全天候高吞吐的最廉价手段。

---

## 8.8 NCCL Hang / 通信抖动：多机吞吐的头号杀手

对于 **DeepSeek 671B** 或 **130B 多机**，NCCL 是最脆弱的环节。

### 8.8.1 故障树分析
*   **现象**：所有 GPU 利用率瞬间掉 0，进程不退，日志停滞。
*   **原因 1：Straggler (慢节点)**。某个 GPU 因为过热降频，导致全组 GPU 在 All-Reduce 处等待。
    *   *排查*：检查 `nvidia-smi dmon`，看是否有单卡时钟频率异常低。
*   **原因 2：网络丢包**。IB 网络拥塞导致重传。
    *   *排查*：检查 Switch 侧的端口 error count。
*   **原因 3：死锁**。vLLM 早期版本的 TCP Store 偶尔会死锁。

### 8.8.2 稳态配置建议
*   `NCCL_IB_TIMEOUT=22`: 增加超时容忍度。
*   `NCCL_ASYNC_ERROR_HANDLING=1`: 允许异步报错而不是直接卡死。
*   **物理绑定**：确保网卡和 GPU 在同一个 NUMA 点（见第2章）。跨 NUMA 的 NCCL 通信会导致吞吐折半。

---

## 8.9 性能回归治理 (Regression Testing)

如何防止“越调越慢”？

1.  **版本锁定**：一旦找到一组最高吞吐的（vLLM + PyTorch + Driver）组合，**锁死 Docker 镜像**。不要在生产环境做 `pip install --upgrade`。
2.  **每日构建基准**：
    *   每天凌晨在空闲机器上跑固定负载（Synthentic Benchmark）。
    *   如果 throughput 下跌 > 5%，自动报警并 bisect 代码。
3.  **A/B Test 灰度**：
    *   新参数（如开启 `Chunked Prefill`）上线前，先在 10% 的节点上跑，对比 **Token/s/GPU** 指标。

---

## 8.10 成本视角：$/Mtoken 与 能耗

在老板眼里，只有成本。

### 8.10.1 核心公式
$$ \text{Cost Efficiency} = \frac{\text{Instance Price per Hour (\$) + Power Cost (\$)}}{\text{Avg Steady-State Tokens per Hour}} $$

### 8.10.2 A100 vs B200 的决策
*   **B200 优势**：FP8 下的 GEMM 吞吐极其恐怖，且 HBM 带宽翻倍。
*   **决策点**：如果 B200 的租赁价格 < 2.5倍 A100，且你的业务能跑满 FP8，则 B200 的单 Token 成本更低。
*   **能耗墙**：B200 功耗巨大。如果是自建机房，需计算散热成本。有时将 GPU 功率限制在 80% (Power Capping)，吞吐仅下降 5%，但能效比大幅提升。

---

## 8.11 生产化建议（吞吐优先）

1.  **Global Batching Proxy**：在 vLLM 前面架设一个网关，专门负责攒批。将零散的 HTTP 请求积攒成大包再发给 vLLM，人为制造“高并发”场景。
2.  **存算分离 (Pre-filling)**：(高级玩法) 用一组机器专门做 Prefill (Compute bound)，把 KV Cache 传给另一组专门做 Decode (Memory bound) 的机器。
3.  **弹性伸缩**：基于 **Queue Depth** 而非 GPU Utilization 进行扩缩容。只要队列里还有任务，就不要缩容。

---

## 8.12 附录：命令速查

### 8.12.1 压力测试命令 (vLLM Benchmark)
```bash
# 位于 vllm/benchmarks 目录
# 模拟真实数据集，无限速率，测试极限吞吐
python3 benchmark_serving.py \
    --backend vllm \
    --model <model_path> \
    --dataset-name sharegpt \
    --dataset-path <path_to_json> \
    --num-prompts 2000 \
    --request-rate inf \
    --max-concurrency 512 # 确保只要显存够，并发就打满
```

### 8.12.2 排障环境变量
```bash
# 查看 NCCL 拓扑和错误
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=GRAPH

# 禁用 CUDA Graph 调试显存问题
export VLLM_ENFORCE_EAGER=1

# 强制指定 Attention 后端
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
```

---

## 8.13 本章小结

1.  **基准不可欺**：没有详细配置快照的 Benchmark 没有任何价值。
2.  **三张图**：分开看 Prefill (算力) 和 Decode (带宽)，才能对症下药。
3.  **监控**：盯着 `num_requests_waiting` 和 `gpu_cache_usage`，这是吞吐的脉搏。
4.  **排障**：Timeline 上的 Gaps 是 CPU/通信瓶颈，OOM 靠重启和碎片整理参数解决。
5.  **目标**：不仅要跑得快，还算得清账（Cost/Token）。

---

## 8.14 练习题

### 基础题

1.  **指标计算**：
    *   你跑了 1 小时的压力测试，总共完成了 10,000 个请求。每个请求 Input 500 tokens，Output 200 tokens。使用的机器每小时租金 $4。
    *   (a) 计算 Overall Throughput (tokens/s)。
    *   (b) 计算 $/1M tokens 的成本。
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> 总 token 数除以总秒数（3600）。
    <br><b>答案：</b>
    (a) Total Tokens = 10,000 * (500 + 200) = 7,000,000. Throughput = 7,000,000 / 3600 ≈ 1944.44 tokens/s.
    (b) 1 小时产出 7M tokens，花费 $4。 Cost = $4 / 7 = $0.57 per 1M tokens.
    </details>

2.  **瓶颈识别**：
    *   监控显示 A100 显存带宽占用 40%，但 SM 计算占用率 95%，且当前主要是生成阶段（Decode）。这是正常的吗？如果不是，问题出在哪？
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> Decode 该是 Memory Bound。
    <br><b>答案：</b>
    <b>不正常</b>。Decode 阶段通常是 Memory Bound (高带宽，低计算)。如果 SM 满了但带宽没满，说明可能用了极小的 Batch Size（没做 Continuous Batching），或者使用了极其昂贵的采样策略（如 Beam Search, Logprob 计算），导致计算成为了瓶颈。
    </details>

3.  **配置影响**：
    *   为什么调大 `max_model_len` 会导致 `vllm` 启动时预留的 KV Cache block 数量变少？这对吞吐有什么潜在负面影响？
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> 显存是有限的零和游戏。
    <br><b>答案：</b>
    vLLM 为了防止 OOM，会根据 `max_model_len` 预留一定的 slot。如果你设为 32K 但实际请求只有 1K，vLLM 也会按 32K 的最坏情况预估显存需求，从而大幅降低允许的最大并发数 (`max_num_seqs`)。并发数上不去，就无法掩盖读取延迟，吞吐下降。
    </details>

### 挑题

4.  **MoE 诊断**：
    *   在 DeepSeek 671B (EP 模式) 上，你发现当并发数增加时，Tokens/s 反而下降了，且 Nsight Systems 显示有大量的 NCCL Kernel 耗时增加。这可能是什么原因？（不考虑 OOM）
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> All-to-All 通信量与 Batch Size 的关系。
    <br><b>答案：</b>
    <b>All-to-All 通信拥塞</b>。在 MoE 中，EP 需要跨卡分发 Token。Batch Size 越大，瞬间爆发的跨节点通信量越大。如果网络带宽（IB/RoCE）不够，通信延迟的增长速度超过了计算收益，导致正收益变成负收益。此时应限制 `max_num_seqs` 或优化网络拓扑。
    </details>

5.  **回归测试设计**：
    *   你需要设计一个自动化流程，每天检测 vLLM 新版本的性能。你会选择什么样的 Prompt 数据集？为什么不能只用 "Hello World" 这种短 Prompt？
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> 覆盖 Prefill 和 Decode 两种负载。
    <br><b>答案：</b>
    必须使用<b>混合分布数据集</b>（如 ShareGPT 或合成的 Zipf 分布）。
    原因：
    1. 短 Prompt 测不出 Prefill 的计算瓶颈。
    2. 必须包含长 Context (e.g., 4K+) 以测试 KV Cache 管理和 PagedAttention 的开销。
    3. 必须包含长 Output 以测试 Decode 阶段的带宽压力。
    只测 "Hello World" 无法暴露显存碎片、Cache 命中率低等真实问题。
    </details>

6.  **成本陷阱**：
    *   为了追求极致吞吐，你把 `max_num_seqs` 设得非常大，导致请求排队时间（Queue Time）高达 30 秒，但 Tokens/s 确实最高。从系统整体 TCO（总拥有成本）角度看，这样做有什么隐性风险？
    <details>
    <summary>点击查看提示与答案</summary>
    <b>提示：</b> 客户端超时、重试风暴。
    <br><b>答案：</b>
    虽然服务端吞吐高了，但过高的排队延迟可能导致<b>客户端超时（Client Timeout）</b>。客户端一旦超时断开，GPU 算出来的结果就丢弃了（无效计算），或者客户端发起<b>重试（Retry）</b>，导致请求量翻倍，进一步压垮队列。
    <b>有效吞吐 (Goodput)</b> 可能会暴跌。必须设定合理的超时截断。
    </details>

---

## 8.15 常见陷阱与错误 (Gotchas)

*   **陷阱：看着 Latency 调 Throughput**
    *   *错误*：为了让首字延迟低一点，把 `max_num_seqs` 从 256 降到 64。
    *   *后果*：吞吐直接腰斩。在批处理任务中，只要不超时，Latency 增加是可以接受的，不要为了这一指标牺牲显存带宽利用率。
*   **陷阱：忽视了 Tokenizer 的 CPU 开销**
    *   *错误*：在 128 核的 CPU 上只开 1 个 Python 进程，导致 GPU 经常空转等待 CPU 把文本转成 Token。
    *   *解决*：使用异步 Tokenizer，或者在 Client 端做 Tokenization，直接发 Token ID 给 Server。
*   **陷阱：用 Chat 模版测 Base 模型**
    *   *错误*：Benchmark 时没加 Chat Template 里的特殊符号，导致 Token 数量统计偏差，或者模型生成停不下来（没遇到 EOS），测出的数据也是虚高的（生成了一堆乱码）。
    *   *解决*：确保 Benchmark 的结束条件（EOS/Stop Token）与生产环境一致。
