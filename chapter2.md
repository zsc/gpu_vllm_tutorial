# 第 2 章：A100 vs B200 的吞吐敏感点：硬件、拓扑与系统调校

## 1. 开篇段落

在 vLLM 或任何推理框架接管 GPU 之前，硬件与操作系统层面的“地基”必须打牢。在极致吞吐（Throughput-First）的场景下，我们不再关心单个请求的毫秒级延迟，而是关注 **单位时间内硬件算力与显存带宽的利用率积分**。

很多性能瓶颈在 Python 代码运行之前就已经注定了：一张插在错误 PCIe 插槽上的网卡、一个未关闭的 NUMA 自动平衡设置、或者 B200 上未被激活的 FP8 Tensor Core，都可能导致吞吐量折损 30% 甚至更多。

本章将带你深入硬件底层，建立一个**“面向吞吐的系统视图”**。我们将 A100 与 B200 的物理特性差异出发，解析显存墙对 Batch Size 的硬约束，通过 ASCII 图解剖析 PCIe 与 NVLink 的拓扑陷阱，并提供一份经过实战验证的系统级调优清单。

**学习目标**：
1.  **硬件透视**：量化 A100 与 B200 在算力与带宽上的本质差异，理解为何 B200 的 FP8 是吞吐倍增器。
2.  **显存算账**：掌握 KV Cache 与 Batch Size 的精确换算关系，学会“压榨”每一 MB 显存。
3.  **拓扑避坑**：能够阅读 `nvidia-smi topo`，并据此决定是跑 TP（张量并行）还是 PP（流水线并行）。
4.  **系统排障**：识别 NUMA 跨节点访问、CPU 频率波动、PCIe ACS 等隐形吞吐杀手。
5.  **MIG 策略**：理解在小模型（如 3B）场景下，如何利用 MIG 将 A100 切分以获得更高总吞吐。

---

## 2. 文字论述

### 2.1 A100 vs B200：吞吐视角的物理天花板

在吞吐优先的场景（高并发、大 Batch、长队列）下，性能瓶颈通常表现为 **Memory Bound（显存带宽受限）** 或 **Compute Bound（算力受限）**。

| 核心指标 | A100 (80GB SXM4) | B200 (192GB) | 吞吐影响深度解析 (Rule of Thumb) |
| :--- | :--- | :--- | :--- |
| **FP16/BF16 算力** | 312 TFLOPS | ~4.5 PFLOPS | **Prefill 阶段决定性因素**。对于 130B Dense 模型，Prefill 极度依赖算力。B200 能瞬间处理超长 Prompt。 |
| **FP8 Tensor Core** | **无** (仅支持 INT8/FP16) | **原生支持** (9 PFLOPS) | **B200 吞吐核心**。若 B200 不开 FP8，相当于开着法拉利在限速区跑。FP8 将计算量减半，同时减少了 KV Cache 读写压力。 |
| **HBM 带宽** | 2.039 TB/s | ~8 TB/s | **Decode 阶段决定性因素**。Decode 是典型的 Memory Bound。B200 的 4x 带宽意味着在保持相同延迟下，理论最大并发数（Batch Size）可提升 4 倍。 |
| **HBM 容量** | 80 GB | 192 GB | **决定最大并发数 (Max Concurrency)**。192GB 允许在单卡通过 `max_num_seqs` 塞入惊人的并发量，大幅摊薄 Kernel 启动开销。 |

> **关键推论**：
> *   **A100 策略**：显存是稀缺资源。必须精打细算 KV Cache（使用 PagedAttention 的激进配置），对于 70B+ 模型必须跨卡 TP。
> *   **B200 策略**：**FP8 是必须选项**。由于显存巨大（192GB），对于 70B 以下模型，单卡运行（不切分）往往比多卡 TP 吞吐更高（避免了通信开销）。

### 2.2 HBM 与 KV Cache：吞吐的蓄水池

高吞吐的本质是 **Continuous Batching**（连续批处理）。能塞进 Batch 的请求越多，单位时间的 Tokens/s 越高。而 **KV Cache 是显存占用的最大变量**。

#### 显存占用公式（硬核版）

$$
M_{total} = M_{weights} + M_{KV\_cache} + M_{activation} + M_{buffer}
$$

为了最大化吞吐，我们要最大化 $M_{KV\_cache}$。

**KV Cache 估算公式（每层、每Token）：**
$$
Size_{KV\_per\_token} = 2 \times n_{layers} \times d_{head} \times n_{kv\_heads} \times Bytes_{dtype}
$$

*   **A100 典型场景**：70B 模型（FP16），权重占 ~130GB（需 2 卡）。剩余空间全部给 KV Cache。
*   **B200 典型场景**：使用 FP8 KV Cache，显存占用直接减半。这意味着同样的显存可以支撑 **2倍的序列长度** 或 **2倍的并发数**。

**ASCII 示意：显存挤压效应**

```text
+---------------------------------------------------------------+
|                 GPU Memory (A100 80GB)                        |
+--------------------------+-----------------------+------------+
|  Model Weights (FP16)    |      KV Cache         | Temporary  |
|      (Static)            |   (Dynamic Pool)      | Buffer/Act |
|       ~26 GB             |    ~50 GB Available   |   ~4 GB    |
|   (e.g., Llama-3-13B)    |                       |            |
+--------------------------+-----------------------+------------+
                            /                       \
                           /                         \
           Batch Size = 16 (Short Context)   Batch Size = 1 ? (Long Context)
           
           为了吞吐，我们希望紫色区域尽可能大，且碎片尽可能少。
```

### 2.3 物理拓扑：NVLink vs PCIe 的生死判决

在多卡推理中，**通信带宽决定了并行的上限**。

*   **NVLink (SXM)**：
    *   **带宽**：600GB/s (A100) / 1.8TB/s+ (B200，通过 NVSwitch)。
    *   **适用**：**Tensor Parallel (TP)**。TP 需要在每个 Transformer Layer 做 All-Reduce，只有 NVLink 能撑住这种高频通信。
*   **PCIe**：
    *   **带宽**：~32-64 GB/s (PCIe Gen4/Gen5)。
    *   **陷阱**：如果在 PCIe 机器上强开 TP，吞吐会比单卡还低（通信时间 > 计算时间）。
    *   **适用**：**Pipeline Parallel (PP)**。PP 只在切分点传输数据，通信量极小。

**ASCII 拓扑示意：常见的 8 卡 PCIe 服务器陷阱**

```text
[CPU 0] -- PCIe Switch A -- [GPU 0]
                         -- [GPU 1]  <-- GPU 0/1 之间可能有 NVLink Bridge (P2P)
                         -- [GPU 2]
                         -- [GPU 3]
                            |
                     (QPI/UPI Link: Slow!)
                            |
[CPU 1] -- PCIe Switch B -- [GPU 4]
                         -- [GPU 5]
                         -- [GPU 6]
                         -- [GPU 7]

高吞吐配置原则：
1. 尽量不要跨 CPU Socket 做 TP。
2. 如果 GPU 0 和 GPU 4 做 TP，数据要走 PCIe -> CPU -> QPI -> CPU -> PCIe，速度极慢。
3. PCIe 环境下推荐：DP (Data Parallel) 或 PP (Pipeline Parallel)。
```

### 2.4 CPU/NUMA 与内存带宽：隐形杀手

在 **3B 小模型** 或 **MoE 模型** 场景下，GPU 跑得太快，导致 CPU 喂数据（Tokenization, PyTorch Dispatch, vLLM Scheduler）成为瓶颈。

1.  **NUMA (Non-Uniform Memory Access)**：
    *   **现象**：GPU 0 挂在 CPU Node 0，但控制进程跑在 CPU Node 1。
    *   **后果**：内存访问延迟增加 30%，PCIe 传输带宽打折。
    *   **必须做的优化**：使用 `numactl` 绑定进程。
    *   *Rule of Thumb*：如果 `nvidia-smi topo -m` 示 GPU 与 CPU 亲和性为 `0-23`，则启动命令前必须加 `numactl -C 0-23 -m 0`。

2.  **IOMMU (Input-Output Memory Management Unit)**：
    *   **现象**：IOMMU 开启时，GPU 的 DMA 操作需要查页表（IOTLB）。
    *   **后果**：在高吞吐场景下消耗 CPU 周期，增加 PCIe 延迟。
    *   **操作**：在物理机 BIOS 或内核启动参数中关闭 IOMMU (`intel_iommu=off`)，除非你需要虚拟化透传。

### 2.5 MIG (Multi-Instance GPU)：小模型的吞吐神器

对于 **3B Dense** 这种小模型，A100 80GB 简直是浪费。单个流处理器（SM）可能都喂不饱。
此时，**MIG (多实例 GPU)** 是提升总吞吐（Aggregate Throughput）的关键。

*   **原理**：将一张 A100 切分成 7 个独立的小 GPU（如 `1g.10gb`）。
*   **场景**：3B 模型，权重 ~6GB。
*   **配置**：切成 7 个实例，启动 7 个 vLLM Server，前置一个 Nginx 做负载均衡。
*   **收益**：总吞吐通常是单实例不切分的 **3-4倍**。

### 2.6 系统层面的“吞吐准备状态”清单

在开始跑任何 vLLM 命令前，你的系统应该处于以下状态：

1.  **时钟锁定 (Clock Locking)**：
    *   防止 GPU 因热量或负载波动自动降频。
    *   `nvidia-smi -lgc <freq>` (A100 推荐 1410MHz 或更高稳定值)。
2.  **电源模式**：
    *   CPU Governor 设为 `performance`。
    *   `cpupower frequency-set -g performance`。
3.  **PCIe 设置**：
    *   检查 PCIe Max Payload Size (MPS)。两端不匹配会导致带宽下降。
    *   关闭 PCIe ASPM (Active State Power Management) 以避免进入省电模式增加延迟。
4.  **透明大页 (Transparent Huge Pages, THP)**：
    *   建议 `madvise` 或 `always`。vLLM 分配大块 KV Cache 显存时，大页能减少 TLB Miss，加快分配速度（主要影响 Prefill 启动瞬间）。

---

## 3. 本章小结

*   **硬件决定上限**：B200 的 FP8 + 8TB/s 带宽是降维打击，A100 需靠精细化管理生存。
*   **拓扑决定并行**NVLink 环境用 TP，PCIe 环境用 PP 或 DP，严禁跨 Socket 做 TP。
*   **NUMA 是必修课**：必须将 vLLM 进程绑定到 GPU 所在的 CPU Socket 和内存节点。
*   **MIG 救场小模型**：3B 模型在 A100 上必须切分（MIG）才能吃满吞吐。
*   **稳态维护**：锁频、高性能模式、关闭节能选项，保证长时间运行不掉速。

---

## 4. 练习题

### 基础题

**Q1: A100 80GB 的 KV Cache 极限**
你有一个 13B 模型（FP16），权重占用 26GB。你预留 4GB 给 Activation。
假设 `block_size=16`，每个 block 占用 1MB 显存（虚构简化值）。
*   问题：你的 GPU 最多能容纳多少个 KV blocks？
*   提示：$Capacity = Total - Weights - Reserved$。

<details>
<summary>点击查看参考答案</summary>

**答案**：
*   可用显存 = $80 - 26 - 4 = 50$ GB。
*   转换单位：$50 \text{ GB} = 50 \times 1024 = 51,200$ MB。
*   Block 数量 = $51,200 / 1 = 51,200$ blocks。
*   这意味着你可以在 `gpu_memory_utilization` 参数中设定相应比例，让 vLLM 分配这么多块。

</details>

**Q2: 识别 NUMA 配置**
执行 `lscpu` 看到：
```text
NUMA node0 CPU(s): 0-23, 48-71
NUMA node1 CPU(s): 24-47, 72-95
```
执行 `nvidia-smi` 看到 GPU 0 关联 `Affinity: 0-23, 48-71`。
*   问题：启动控制 GPU 0 的 vLLM 服务时，`numactl` 命令应该怎么写？
*   提示：绑定 CPU 核心和内存节点。

<details>
<summary>点击查看参考答案</summary>

**答案**：
*   `numactl --physcpubind=0-23,48-71 --membind=0 python3 -m vllm.entrypoints.api_server ...`
*   或者使用简写（依赖 cpunode 定义）：`numactl -C 0-23,48-71 -m 0 ...`
*   这确保进程只在 Node 0 的 CPU 上运行，并只分配 Node 0 的内存，避免跨 Socket 访问。

</details>

**Q3: 功耗与频率**
为什么在追求极致吞吐时，要把 A100 的频率锁定在 1410 MHz（举例），而不是让它自动 Boost 到更高？

<details>
<summary>点击查看参考答案</summary>

**答案**：
*   **稳定性优先**：自动 Boost 虽然峰值高，但会因温度墙（Thermal Throttling）或功耗墙（Power Limit）导致频率剧烈波动。
*   **吞吐一致性**：频率波动会导致 token 生成速度忽快忽慢，影响 Batch 调度器的预测准确性。
*   **避免多卡同步等待**：在 TP 模式下，如果一张卡降频了，其他卡都得等它，导致整体吞吐受限于最慢的那张卡（木桶效应）。

</details>

### 挑战题

**Q4: B200 吞吐估算与带宽墙**
假设某 MoE 模型在 Decode 阶段每次前向传递需要读取 100GB 的参数（由于稀疏性，不是所有参数）。
A100 带宽 2TB/s，B200 带宽 8TB/s。
*   问题：仅考虑内存加载时间，计算生成一个 Token 理论上的最小延迟（Latency）分别是多少？这对 Batch Size = 1 和 Batch Size = 100 的吞吐量意味着什么？
*   提示：Time = Data / Bandwidth。

<details>
<summary>点击查看参考答案</summary>

**答案**：
*   **A100 延迟**：$100 \text{ GB} / 2048 \text{ GB/s} \approx 48.8 \text{ ms}$。
*   **B200 延迟**：$100 \text{ GB} / 8192 \text{ GB/s} \approx 12.2 \text{ ms}$。
*   **对吞吐的影响**：
    *   对于 **Batch Size = 1**，B200 的 Tokens/s 是 A100 的 4 倍。
    *   对于 **Batch Size = 100**，如果是完全 Memory Bound（计算时间被内存读取时间掩盖），B200 的总吞吐（Tokens/s * Batch）也是 A100 的 4 倍。
    *   **关键点**：在 Memory Bound 场景下，吞吐量与带宽呈线性正比。

</details>

**Q5: 复杂的 PCIe 拓扑排障**
你有两台 4卡 A100 机器。
机器 A：`nvidia-smi topo` 显示 GPU 0-3 之间全是 `PIX` (PCIe Switch)。
机器 B：`nvidia-smi topo` 显示 GPU 0-3 之间全是 `NV4` (NVLink)。
你要跑一个 70B 模型（需 4 卡 TP）。
*   问题：如果你被迫在机器 A 上跑，你应该怎么调整并行策略来挽救吞吐？
*   提示：不能用 TP，那用什么？

<details>
<summary>点击查看参考答案</summary>

**答案**：
*   在机器 A (PCIe) 上跑 TP 是灾难性的，因为 All-Reduce 通信带宽太低。
*   **挽救策略**：改用 **Pipeline Parallelism (PP)**。
    *   将模型切分为 4 个阶段（Stages）。
    *   GPU 0 计算 Layer 0-20 -> 传给 GPU 1 计算 Layer 21-40 -> ...
*   虽然 PP 会引入 Bubble（流水线气泡），并且增加了 Latency，但在 PCIe 受限的环境下，PP 的**吞吐量**远高于 TP。
*   或者：如果显存允许，使用 **Data Parallel (DP)**，每张卡跑一个小的量化版本（如果放得下），或两两分组 PP。

</details>

---

## 5. 常见陷阱与错误 (Gotchas)

### 1. 僵尸进程占用显存
*   **现象**：vLLM 启动报错 OOM，但 `nvidia-smi` 看起来没跑什么大程序。
*   **原因**：上一次运行崩溃后，Python 进程没杀干净，或者某些 CUDA Context 挂在僵尸进程上。
*   **排查**：`fuser -v /dev/nvidia*` 查找占用者，然后 `kill -9`。

### 2. ACS (Access Control Services) 开启
*   **现象**：PCIe P2P 通性能极差（只有几 GB/s），尽管物理连接是 PCIe Gen4 x16。
*   **原因**：BIOS 或 OS 开启了 PCIe ACS，强制所有 P2P 流量必须经过 Root Complex（CPU），而不是直接经过 PCIe Switch。
*   **排查**：`lspci -vvv | grep ACSCtl`。
*   **修复**：需要在 BIOS 中关闭 ACS，或在 Linux cmdline 添加 `pci=disable_acs_redirect`（有风险，需谨慎）。

### 3. NCCL 自动检测错误
*   **现象**：多网卡环境（如 1个管理口 + 4个 RoCE 口），NCCL 默认走了千兆管理口做通信。
*   **后果**：多机吞吐直接归零。
*   **修复**：显式指定 NCCL 网卡。
    ```bash
    export NCCL_SOCKET_IFNAME=eth1,eth2,eth3,eth4  # 你的高速网卡名
    export NCCL_IB_HCA=mlx5_0,mlx5_1...
    ```

### 4. 忽略了 ECC 错误降速
*   **现象**：显存没坏，但是日志里有大量 ECC Correctable Errors。
*   **后果**：GPU 会因为频繁的错误校验和重传而从硬件层面降速。
*   **排查**：`nvidia-smi -q -d ECC`。如果计数持续增加，这块卡就是这一批次里的“短板”，会拖慢整个 TP 组。建议更换或隔离。

### 5. 容器内的 CPU 核心数欺骗
*   **现象**：Java 或 Python (vLLM) 看到宿主机有 128 核，于是开启了 128 个线程。
*   **事实**：K8s 只给了你 8 核 Quota。
*   **后果**：严重的 Context Switch，甚至导致死锁。
*   **修复**：在 vLLM 侧显式限制线程数（如 `OMP_NUM_THREADS`），不要依赖自动检测。
