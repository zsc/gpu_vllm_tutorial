# 第 1 章：目标、指标与评测基线（吞吐优先方法论）

## 1.1 为什么“只看吞吐”会改变一切：从出租车到公交车

在 LLM 服务的常规语境中，**延迟（Latency）** 是王道。用户希望 Chatbot 像出租车一样：随叫随到，专车服务，速度越快越好。
但本教程的目标是 **极致吞吐（Throughput）**。我们要构建的是**公交车系统**，甚至是**货运列车**。

### 1.1.1 核心思维转变
当你把优化目标锁定为 **Tokens per Second (TPS)** 时，必须接受以下反直觉的设定：

1.  **排队是美德**：在这个世界里，GPU 显存里没有任何一个字节是为“突发流量”预留的。如果请求来了但显存满了，请求必须排队。我们宁愿让请求在 CPU 队列里等 5 秒，也要凑够一个巨大的 Batch 再送入 GPU。
2.  **单个请求变慢是正常的**：当 Batch Size 从 1 增加到 256，单个请求的生成速度（tokens/s/user）必然下降。只要总体的 **System Tokens/s** 在增加，这就是胜利。
3.  **显存是燃料，不是仓库**：显存不是用来存权重的（那是基本开销），显存是用来存 KV Cache 的。**剩余显存越少，说明你并行的 Batch 越大，吞吐越高**。如果你的 A100 还有 10GB 空闲显存，那就是犯罪。

### 1.1.2 适用场景
*   **离线数据处理**：大规模文档摘要、数据清洗、RAG 向量库构建。
*   **异步任务**：生成周报、代码库全量扫描。
*   **高并发 API**：当并发量远超 GPU 承载能力时，系统自动退化为吞吐优先模式。

> **Rule-of-Thumb (经验法则)**
> **吞吐 - 延迟交换律**：在 vLLM 中，通常你可以通过增加 Batch Size导致延迟增加 3-5 倍）来换取 2-10 倍的吞吐量提升。但在某一点（饱和点）之后，继续增加延迟将不再带来吞吐收益，反而会导致 OOM 或计算效率下降。找到这个“饱和点”就是本教程的核心任务。

---

## 1.2 吞吐的物理本质：Prefill 与 Decode 的二象性

Transformer 推理在硬件上的表现并非单一模式，而是两种截然不同的负载交替进行。理解这一点对于 A100/B200 的调优至关重要。

### 1.2.1 Prefill (预填充)：计算怪兽
*   **操作**：处理输入的 Prompt。
*   **数学特征**：Attention 矩阵计算量与序列长度成平方关系 $O(L^2)$。
*   **硬件瓶颈**：**Compute-Bound (算力受限)**。
    *   此时 A100/B200 的 **Tensor Core** 是主角。
    *   **B200 优势**：B200 恐怖的 FP8 算力在这里能瞬间吞噬超长 Prompt。
    *   **优化方向**：如何更快地把 Prompt 算完？（Chunked Prefill, FlashAttention）。

### 1.2.2 Decode (解码)：搬工的苦力
*   **操作**：逐个生成 Token。
*   **数学特征**：矩阵-向量乘法 (GEMV)。计算量很小，但每次都需要读取整个模型的权重和当前请求的 KV Cache。
*   **硬件瓶颈**：**Memory-Bound (带宽受限)**。
    *   此时 **HBM Bandwidth** (HBM2e/HBM3e) 是主角。
    *   **算术强度 (Arithmetic Intensity)** 极低：GPU 90% 的时间在等待数据从显存搬到计算单元，计算瞬间就结束了。
    *   **优化方向**：如何一次搬运数据供更多请求使用？（加大 Batch Size，让权重读取一次服务于 100 个请求）。

### 1.2.3 vLLM 的流水线视角
vLLM 的 Continuous Batching 技术让这两个过程交织在一起。

```ascii
时间轴 (Time) --->
[Req 1 Prefill] (高算力)
               [Req 1 Decode] (高带宽需求)
               [Req 1 Decode] ...
               
[Req 2 Prefill] (插入空隙?)
               [Req 2 Decode]
```

在“极致吞吐”场景下，我们的目标是让 GPU 始终处于 **算力打满”** (Prefill 阶段) 或 **“带宽打满”** (Decode 阶段) 的状态，绝不留空隙。

---

## 1.3 统一指标定义：建立度量衡

为了对比 3B Dense 和 671B MoE 的效率，我们需要精确的指标。

### 1.3.1 核心指标
1.  **System Throughput (tokens/s)**:
    $$ \frac{\text{Total Input Tokens} + \text{Total Output Tokens}}{\text{Total Elapsed Time}} $$
    *   这是最宏观的指标。
    *   *注意*：对于摘要任务（长输入短输出），这个数字会显著高于生成任务，因为 Prefill 速度通常远快于 Decode。

2.  **Decode Throughput (gen_tokens/s)**:
    *   仅计算生成阶段的吞吐。这是衡量 GPU 显存带宽利用率的最佳指标。

3.  **Normalized Throughput (tokens/s/GPU)**:
    *   用于对比不同拓扑。
    *   例如：8 卡 A100 跑 130B 模型总吞吐 4000 t/s，则归一化吞吐为 500 t/s/GPU。如果换成 4 卡 A100 跑，归一化吞吐升高了还是降低了？这能反映通信开销（Communication Overhead）。

### 1.3.2 有效吞吐 (Goodput) vs 无效吞吐
*   **Padding Tokens**：vLLM 使用 PagedAttention 消除了大部分 Padding，但在某些特定序列打包（Packing）策略下仍可能出现。必须扣除 Padding。
*   **Thinking Tokens**：对于像 DeepSeek-R1 这种带有思维链（CoT）的模型，思维链 token 算不算吞吐？
    *   **技术视角**：算。GPU 确实计算了它。
    *   **业务视角**：不算。用户只要最后结果。
    *   **本教程口径**：**算**。我们要测的是硬件和框架的极限，不关心 Token 内容的语义价值。

---

## 1.4 工作负载建模：四大金刚

不同的模型和输入分布，决定了吞吐瓶颈的位置。我们将重点测试以下四类场景：

### 1.4.1 3B Dense (如 Qwen2.5-3B)
*   **特征**：模型极小，计算极快。
*   **吞吐瓶颈**：往往不在 GPU，而在 **CPU 调度** 和 **Python 开销**。
*   **挑战**：GPU 经常因为等 CPU 发指令而空转。
*   **测重点**：Batch Size 能开多大？C++ Runtime 是否开启？

### 1.4.2 130B Dense (如 DeepSeek-V2-Lite / Llama-3-70B 升级版)
*   **特征**：由于显存限制，必须多卡运行 (TP/PP)。
*   **吞吐瓶颈**：**卡间通信 (NCCL)** 和 **显存容量**。
*   **挑战**：在 A100 上，通信可能吃掉 30% 的性能。在 B200 上，计算太快，导致通信占比相对更高。

### 1.4.3 30B 激活 3B MoE (如 Qwen2.5-30B-A3B)
*   **特征**：参数量中等，但计算量极小（每次只激活 3B）。
*   **吞吐瓶颈**：**显存带宽** (加载 30B 权重) 和 **MoE Router 开销**。
*   **挑战**：看起来是 3B 的计算量，但有着 30B 的显存占用，导致 Batch Size 开不大，带宽利用率低。

### 1.4.4 671B DeepSeek MoE
*   **特征**：巨无霸。权重巨大，KV Cache 层数多。
*   **吞吐瓶颈**：**显存容量 (OOM)**。
*   **挑战**：即便在 8x80G A100 上，留给 KV Cache 的空间也非常有限。优化的核心变成了“如在极小的显存空间里塞进哪怕多一个 Batch”。

---

## 1.5 合成负载 vs 真实负载

为了科学地调参，我们采用“先合成，后真实”的策略。

### 1.5.1 合成数据 (Synthetic Data)
使用 vLLM 自带的 `benchmarks/benchmark_throughput.py`。
*   **优点**：可复现，无网络 IO 干扰，数据长度精确可控。
*   **场景**：D1 (长入短出), D2 (短入长出), D3 (均衡)。
*   **用途**：寻找基线，调试 GPU 参数（TP, Block Size）。

### 1.5.2 真实回放 (Trace Replay)
*   **优点**：包含真实的长度分布，能测试 Prefix Caching (公共前缀) 的命中率。
*   **用途**：最终验收。
*   **注意**：在测试吞吐时，请**关闭**真实数据的“发送时间间隔”，采用“饱和式发送”（即所有请求 t=0 时刻到达）。

---

## 1.6 测量窗口：避开假象

严谨的测试必须遵循物理过程：

1.  **Warmup (热身期)**：
    *   **行为**：Python 库加载 -> 权重加载 -> CUDA Context 初始化 -> **KV Cache 预分配** -> **CUDA Graph 捕获**。
    *   **特征**：此时 FPS 极低甚至为 0。
    *   **时长**：前 30-60 秒。

2.  **Steady-state (稳态期)** - **只测这里！**
    *   **条件**：显存占用稳定在高位（如 90%），GPU SM 利用率无剧烈波动，Waiting Queue 中始终有请求。
    *   **持续时间**：建议至少运行 2-5 分钟，覆盖多次 GC (Python Garbage Collection) 周期。

3.  **Cooldown (冷却期)**
    *   **行为**：队列空了，最后几个请求在慢慢跑。Batch Size 逐渐归零。
    *   **特征**：吞吐急剧下降。
    *   **处理**：计算平均吞吐时，必须**切除**这段尾巴，否则数据会偏低。

---

## 1.7 采样/解码策略对吞吐的“降维打击”

在追求极致吞吐时，**Greedy Search (贪婪解码)** 是唯一真神。

*   **Greedy (top_k=1)**：最快。逻辑简单，显存读写确定。
*   **Top-P / Top-K**：还可以。增加了 softmax 后的排序/筛选操作，对 throughput 影响通常 < 5%。
*   **Beam Search (束搜索)**：**吞吐杀手**。
    *   Beam Width = 4 意味着 1 个请求要占用 4 份 KV Cache 空间。
    *   这会直接导致最大 Batch Size 缩水 4 倍。
    *   **结论**：除非业务强行要求，否则在吞吐测试中一律禁用 Beam Search。

---

## 1.8 实验脚手架与复现 Checklist

在开始后续章节的“炼丹”前，请建立以下目录结构：

```text
/throughput_optimization
  /configs
    /3b_dense_a100.yaml
    /130b_dense_b200.yaml
    ...
  /logs
    /run_20250101_baseline.json
    /run_20250101_optim1.json
  /scripts
    run_benchmark.sh
    plot_results.py
```

### 复现 Checklist (必须确认的 15 件事)

1.  [ ] **锁频**：GPU 时钟是否已锁定？(避免热降频干扰对比)
2.  [ ] **独占**：确认没有其他进程（如 Jupyter kernel）占用显存。
3.  [ ] **NUMA**：如果是双路 CPU，确认 GPU 与 CPU 的亲和性绑定。
4.  [ ] **版本**：记录 `vllm`, `torch`, `cuda` 的确切版本号。
5.  [ ] **电源**：A100/B200 的 Power Limit 是否已设为最大值？
6.  [ ] **散热**：风扇转速是否已拉满（针对自行组装的服务器）？
7.  [ ] **网络**：如果是多机，IB/RoCE 网卡状态是否 Active？
8.  [ ] **Docker**：是否使用了 `--ipc=host`？(这对多卡通信至关重要)
9.  [ ] **数据**：合成数据的随机种子 (seed) 是否固定？
10. [ ] **Metric**：是否明确区分了 Input/Output token 吞吐？
11. [ ] **采样**：是否关闭了 `logprobs` 输出？(这会增加 CPU-GPU 通信)
12. [ ] **长度**：`max_model_len` 是否设置得过大导致显存预分配浪费？
13. [ ] **AIGC 助手**：是否关闭了可能干扰显存的 IDE 插件？
14. [ ] **ECC**：显存 ECC 开启会损失部分带宽，但通常生产环境必须开。确认状态。
15. [ ] **基线**：是否跑了一次“出厂默认设置”作为对比基准？

---

## 1.9 本章小结

本章确立了“吞吐优先”的价观。
*   **Forget Latency**: 我们接受单个请求变慢，只要整体吞吐变快。
*   **Model Types**: 3B (CPU瓶颈), 130B (通信瓶颈), MoE (显存容量/带宽瓶颈) 需要不同的策略。
*   **Metrics**: 只有 **Steady-state Tokens/s** 才是唯一指标。
*   **Hardware**: A100 和 B200 在 Prefill 阶段的表现差异将远大于 Decode 阶段。

---

## 1.10 练习题

### 基础题

<details>
<summary><strong>1. 吞吐量计算与归一化 (点击展开)</strong></summary>

**题目**：
你的团队在两套硬件上测试 Llama-3-70B (130B class)。
*   **环境 A**：单机 4 卡 A100-80G，稳态总吞吐 2000 tokens/s。
*   **环境 B**：单机 8 卡 A100-80G，稳态总吞吐 3600 tokens/s。
请计算两者的 **Per-GPU Throughput**。为什么环境 B 的单卡效率反而降低了？这体现了什么现象？

**提示**：
Per-GPU = Total / Card_Count。考虑多卡通信开销。

**答案**：
*   **环境 A**: 2000 / 4 = **500 tokens/s/GPU**
*   **环境 B**: 3600 / 8 = **450 tokens/s/GPU**
*   **分析**：环境 B 的单卡效率下降了 10%。这体现了 **Parallelization Overhead (并行损耗)**。随着卡数增加，GPU 需要花更多时间等待 NCCL 通信（All-Reduce / All-Gather），导致计算单元不能 100% 满载。这就是为什么线性扩展（Linear Scaling）很难达到的原因。
</details>

<details>
<summary><strong>2. 负载类型识别 (点击展开)</strong></summary>

**题目**：
业务方发来两个需求：
1.  **需求甲**：对长达 100k tokens 的财报进行总结，输出 500 tokens。
2.  **需求乙**：用户输入 "帮我写一个贪吃蛇游戏"，输出 2k tokens 代码。
请判断哪个是 **Prefill-Heavy**，哪个是 **Decode-Heavy**？哪个更容易受 B200 的 FP8 算力加速？

**答案**：
*   **需求甲**：**Prefill-Heavy**。输入极长。这是 B200 FP8 的主场，因为 Prefill 是计算密集型，FP8 能显著加速 Tensor Core 的吞吐。
*   **需求乙**：**Decode-Heavy**。输入短，输出长。受限于显存带宽，B200 相比 A100 的提升主要来自 HBM 带宽的提升（HBM3e vs HBM2e），而非算力提升。
</details>

<details>
<summary><strong>3. 显存去哪了？(点击展开)</strong></summary>

**题目**：
启动 671B DeepSeek MoE 模型，加载权重用了 650GB 显存（分布在 8 卡 B200 上，每卡约 81GB used? 等等，B200 显存多大？假设是 192GB 版本）。
如果每卡总显存 192GB，权重占用 85GB（含 cache overhead）。剩余 100GB+ 显存。
为什么 vLLM 启动后，`nvidia-smi` 显示显存占用率直接飙升到 90% 以上，是内存泄漏吗？

**答案**：
**不是内存泄漏，这是 vLLM 的特性**。
vLLM 默认会预先申请几乎所有可用显存（默认 `gpu_memory_utilization=0.90`）用于 **KV Cache**。它会预先划分好内存块（Blocks），防止运行时频繁 `malloc` 导致碎片化和开销。
**Rule-of-Thumb**：如果你看到 vLLM 启动后显存没吃满，反而是配置出了问题（浪费了潜在的 Batch Size）。
</details>

### 挑战题

<details>
<summary><strong>4. 延迟与吞吐的极限博弈 (点击展开)</strong></summary>

**题目**：
假设一个 Batch 处理包含 Prefill 和 Decode。
Prefill 耗时 $T_p$，Decode 生成一个 token 耗时 $T_d$。
Batch Size 为 $B$。
简化模型下，假设 $T_p$ 随 $B$ 线性增长（因为计算量增加），$T_d$ 在 $B$ 较小时基本不变（带宽未吃满），在 $B$ 很大时随 $B$ 线性增长（带宽吃满）。
如果我们为了吞吐无限增大 $B$，会对用户的 "Time to First Token" (TTFT) 产生什么影响？
对于 "Inter-token Latency" (TPOT) 产生什么影响？
为什么存在一个 "Throughput 饱和点"？

**提示**：
TTFT 取决于这批请求的 Prefill 时间。TPOT 取决于 Decode 时间。

**答案**：
1.  **TTFT (首字延迟)**：随着 $B$ 增大，$T_p$ 显著增加。用户需要等很久才能看到第一个字。这是吞吐优先策略最大的副作用。
2.  **TPOT (字间延迟)**：在带宽吃满前，$T_d$ 几乎不变（免费的午餐）。一旦带宽吃满，$T_d$ 开始变长。
3.  **饱和点**：
    *   当显存带宽已经 100% 饱和时，再增加 $B$，Decode 阶段的总耗时会线性增加，此时 `Tokens / Time` 的比率不再提升（分子分母同时变大）。
    *   此时继续增加 $B$ 只会增加 KV Cache 占用，增加 OOM 风险，甚至因为 Cache Miss 导致性能倒退。
    *   **极致优化目标**：找到这个带宽刚刚吃满的 $B$ 值。
</details>

---

## 1.11 常见陷阱与错误 (Gotchas)

1.  **用 Chat 界面测吞吐**：
    *   错误：用 Web UI 这种前端工具发请求测吞吐。
    *   后果：瓶颈全在 HTTP 协议 overhead 和前端渲染上，根本压不到 GPU。必须用脚本直接打 API 或用 vLLM 内置 Benchmark。

2.  **忽略了 Tokenizer 的 CPU 开销**：
    *   现象：跑 3B 小模型时，GPU 利用率只有 40%，但显存也不满。
    *   原因：Python 的 Tokenizer 跑在 CPU 单核上，处理速度跟不上 GPU 生成速度。
    *   对策：开启 vLLM 的多进程 Tokenizer 或使用 C++ 实现的 Tokenizer。

3.  **盲目照抄参数**：
    *   错误：把网上针对 A100 的配置（如 `tensor_parallel_size=8`）直接用到 3B 模型上。
    *   后果：3B 模型太小，切成 8 份后，计算极少，全是通信开销，速度比单卡还慢。

4.  **混淆 Input/Output 吞吐**：
    *   错误：只汇报 "3000 tokens/s" 但不说明 Input/Output 比例。
    *   后果：如果是 2990 Input + 10 Output，这数据毫无意义（纯粹在测 Prefill 速度），无法代表生成任务的能力。
