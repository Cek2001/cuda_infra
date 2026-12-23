# GPGPU 与通用 DSA / NPU 架构对照与算子迁移指南

本文面向具备 C++ 与基础并行/加速器算子背景、希望系统迁移到 NVIDIA GPU（CUDA / Triton / CUTLASS）的开发者。内容基于公开硬件文档与通用体系结构原理，重点回答四个问题：图形 GPU、GPGPU 与 DSA / NPU 的边界是什么；NVIDIA 四代主力卡（A100 → L40S → H100 → B200）的核心演进是什么；哪些算子优化方法可以跨平台复用，哪些是 NVIDIA 专属知识；以及为什么专用加速器在「加小功能」和对齐通用生态时面临结构性约束。

核查日期：2026-12-23。文中 NVIDIA 规格基于官方公开白皮书与架构文档的典型稠密（Dense）标称值；实际算力与带宽随卡型（SXM / PCIe）、功耗墙与驱动版本变化，实验时以目标机器实测为准。

## 1. 图形 GPU、GPGPU 与 DSA / NPU 的关系

在 AI Infra 讨论中，以下三类硬件经常混用，按执行模型与硬件侧重点区分如下：

| 类别 | 全称与本质 | 硬件特征 | 典型代表 |
|---|---|---|---|
| 图形 GPU | Graphics Processing Unit | 保留完整图形渲染管线（光栅化、RT 光追单元、显示输出）与通用并行计算核 | RTX 4090、RTX 5090、L40S |
| GPGPU | General-Purpose GPU | 最初指「用 GPU 执行非图形通用计算」；在数据中心语境下也指砍掉图形显示模块、保留 SIMT 线程模型并集中堆叠矩阵单元、HBM 与高速互联的计算卡 | NVIDIA A100 / H100 / H200 / B200、AMD MI300X |
| DSA / NPU / ASIC | Domain-Specific Accelerator | 不走细粒度 SIMT 32 线程 Warp 路线，直接按 AI 矩阵与向量计算定制：显式软件管理片上存储（SRAM / Scratchpad）+ 粗粒度矩阵/向量单元 + 专用异步搬运引擎 | Google TPU、各类专用 AI NPU 加速器 |

两条技术路线正在明显合流：传统 GPU 靠海量 SIMT 线程切换隐藏访存延迟，DSA 靠显式片上缓冲与异步 DMA 流水隐藏延迟；从 NVIDIA Hopper（H100）和 Blackwell（B200）开始，GPU 主动引入了 TMA、Cluster 共享存储、专用张量内存（TMEM）和单线程异步矩阵发射（UMMA），其底层高性能 Kernel 范式已与显式流水型 DSA 高度趋同。

## 2. NVIDIA 四代主力卡架构对比与演进

下表对比四代典型卡型的公开规格与算存比（Roofline 拐点 ≈ 峰值计算吞吐 / 峰值显存带宽）：

| 维度 | A100 SXM（SM80，Ampere） | L40S / RTX 4090（SM89，Ada） | H100 SXM（SM90，Hopper） | B200（SM100，Blackwell） |
|---|---|---|---|---|
| 显存与带宽 | HBM2e，约 2.04 TB/s | GDDR6 / GDDR6X，约 0.86–1.0 TB/s | HBM3，约 3.35 TB/s（H200 HBM3e 约 4.8 TB/s） | HBM3e，约 8.0 TB/s |
| FP16 / BF16 稠密算力 | 约 312 TFLOPS | 约 330–362 TFLOPS | 约 989 TFLOPS | 约 2250 TFLOPS |
| TF32 稠密算力 | 约 156 TFLOPS | 约 183 TFLOPS | 约 495 TFLOPS | 约 1125 TFLOPS |
| 低比特原生支持 | INT8（约 624 TOPS）；无原生 FP8 / FP4 | 原生 FP8；无原生 FP4 | 原生 FP8（约 1979 TFLOPS）；无原生 FP4 | 原生 FP8（约 4500 TFLOPS）、FP4 / MXFP4（约 9000 TFLOPS） |
| FP16 Roofline 拐点 | 约 153 FLOPs/Byte | 约 360–420 FLOPs/Byte | 约 295 FLOPs/Byte（FP8 约 590） | 约 281 FLOPs/Byte（FP4 约 1125） |
| 片上存储特征 | SMEM 最高 164 KB/SM；L2 40 MB | SMEM 最高 100 KB/SM；L2 72–96 MB | SMEM 最高 228 KB/SM；L2 50 MB；支持 Cluster DSMEM | SMEM 228 KB/SM + 专用 **TMEM 256 KB/SM** |
| 瓶颈画像 | 相对均衡，适合建立经典 GEMM / Attention 基准 | 算存比极高，极易 Memory-Bound，高度依赖 L2 复用与融合 | 算力跃升，需要异步多级流水喂饱 Tensor Core | 超高算存比 + 低比特微缩放，依赖 TMEM 与跨 SM 协作 |

### 关键代际新单元拆解

1. **Ampere（SM80，A100）**：引入 TF32 与 `cp.async`（`LDGSTS`），支持 Global Memory 直接异步拷贝至 Shared Memory 而不经寄存器，开启多级软件流水。
2. **Hopper（SM90，H100 / H200）**：编程范式发生转折，核心新增四个硬件原语：
   - **TMA（Tensor Memory Accelerator）**：硬件多维张量异步搬运引擎，单线程发起一条指令即可搬运 1D–5D 子块并自动处理边界填充与 Swizzle。
   - **WGMMA（Warpgroup MMA）**：128 线程（4 个 Warp）协同发起异步矩阵乘，操作数可直接从 SMEM 读取，缓解寄存器压力。
   - **Warp Specialization + `mbarrier`**：将线程块内 Warp 拆分为 Producer（专职发 TMA 搬运）和 Consumer（专职发 WGMMA 计算），通过硬件异步屏障 `mbarrier` 握手。
   - **Thread Block Cluster + DSMEM**：相邻 SM 组成 Cluster，支持 TMA Multicast 广播加载，减少重复读取 HBM。
3. **Blackwell（SM100，B200 / B300）**：进一步向专用张量引擎收敛：
   - **TMEM（Tensor Memory，256 KB/SM）**：专为 Tensor Core 保留的片上累加器与操作数存储，彻底解放通用寄存器文件。
   - **UMMA（`tcgen05.mma` / CUTLASS `UMMA`）**：单线程异步发射整块矩阵乘，不再绑定 128 线程；并支持 **2-SM CTA Pair（`cta_group::2`）** 物理级联协作计算更大矩阵块。
   - **原生微缩放块量化（MXFP8 / MXFP4 / NVFP4）**：硬件在矩阵乘内部完成按块缩放因子的反量化与乘加。

> 注意架构差异：消费级 RTX 5090 属于 **SM120**，用于练习基础 CUDA 与 FP4 语义可行，但不具备数据中心 B200 / B300（**SM100**）完整的 TMEM 与 2-SM `tcgen05` UMMA 能力。

## 3. 通用 DSA / NPU 与 NVIDIA GPU 的抽象映射

如果此前有显式片上缓存 DSA / NPU 的算子开发经验，大部分核心概念可以直接映射到 Hopper / Blackwell GPU：

| 通用加速器抽象 | 显式片上缓存 DSA / NPU 常见形态 | NVIDIA GPU（Hopper / Blackwell）对应物 |
|---|---|---|
| 全局显存 | HBM / GDRAM | HBM / Global Memory |
| 集群共享片上缓存 | Cluster 共享 SRAM（多核共享输入/广播） | SMEM + Hopper Cluster DSMEM（TMA Multicast） |
| 单核私有片上缓存 | 私有激活缓存 + 专用权重缓存 | Register File + SMEM + Blackwell 专用 **TMEM** |
| 矩阵计算引擎 | 单发射粗粒度矩阵/卷积阵列 | Tensor Core（`mma` → `wgmma` → 单线程 **`UMMA`**） |
| 向量/标量单元 | 规则长向量核（逐元素/规约） | CUDA Core + SFU |
| 异步搬运与流水 | 专用搬运核 + 计算核 + Ping-Pong + 硬件 Barrier | **TMA（Producer Warp）+ WGMMA/UMMA（Consumer）+ `mbarrier`** |

### 跨平台迁移比例：80% 通用 + 20% N 卡专属

**80% 完全通用的核心能力**：
- **Roofline 性能建模**：计算 FLOPs、访存字节数与算术强度，判断 Compute-Bound 还是 Memory-Bound。
- **多级 Tiling 与片上容量账**：按片上存储上限确定分块尺寸，同时保证单次搬运宽度与数据复用率。
- **Wave Quantization（核间尾波均衡）**：避免总任务块数无法整除 SM 数 / 计算核数导致最后一波大量核心空转（例如 64 块分到 48 核会产生 1.33 波，32 核空转）。
- **多级异步流水与双缓冲**：用 Ping-Pong 缓冲和异步屏障将全局显存访存隐藏在矩阵计算之后。
- **算子融合与 Workspace 治理**：通过 Epilogue 融合减少 HBM 往返；确保 `getWorkspaceSize` 与实际 `launch` 选路优先级严格一致，避免多余峰值显存。
- **模板特化与体积/编译的权衡**：过多编译期模板会导致二进制膨胀与编译过慢，但盲目将编译期常量改为运行时分支，又会在热循环中引入额外分支与寄存器压力，跨代优化必须做好架构门控隔离。

**20% 需要定向补齐的 NVIDIA 专属知识**：
1. **SIMT 线程级机制**：32 线程 Warp、全局内存合并访问（Coalescing）、Shared Memory Bank Conflict、Warp 分化（Divergence）、寄存器占用与 Occupancy 权衡。
2. **卷积实现范式差异**：部分专用加速器提供原生硬件卷积指令，而 NVIDIA Tensor Core 只原生执行矩阵乘 `D = A × B + C`，因此 cuDNN 与 CUTLASS 的卷积几乎统一走 **Implicit GEMM**（在索引与搬运阶段隐式完成滑窗映射），辅以小核 Winograd / FFT。
3. **NVIDIA 工具链**：Triton（快速编写中等复杂度融合算子）、CUTLASS / CuTe（`Layout` / `TiledCopy` / `TiledMMA` 抽象）、Nsight Compute（`ncu` 指令级 Stall 与 Roofline 诊断）与 Compute Sanitizer。

## 4. 为什么专用 ASIC / NPU 在「加小功能」与长尾算子上更受限

理解这一点有助于在 AI Infra 选型与算子设计时做出正确判断：

1. **硬件电路固化 vs 通用线程能力**：GPGPU 的每个 SM 具备灵活的通用标量/线程分支、硬件 L1/L2 Cache 和高效原子操作，新增自定义激活融合、动态 Mask 或非常规步长往往只需改动少量 Kernel 或 Epilogue 代码；专用 ASIC 将硅片面积高度集中在固定形态的矩阵/卷积通路上，超出硬件指令预设的组合（如特定 dilation 步长、混合融合模式）通常需要软件绕路或等待下一代硬件新增指令。
2. **非规则访存与长尾算子的算法错配**：以 `histc` / `bincount` 为例，在具备高效随机写与原子加的 GPU 上，按输入元素做 `atomicAdd` 即可达到 `O(N)` 复杂度；而在缺乏细粒度片上原子加且片上缓存容量受限的向量/NPU 架构上，朴素按 bin 扫描会退化为 `O(bins × N)`，大 `bins` 场景必须切换算法范式——改为 **排序 + 游程归约（`Sort + Run-Length / Segment Reduce`，`O(N log N)`）** 或 **多趟基数分桶（Radix Partition）**。
3. **新硬件特性与老卡兼容边界**：纯软件/算法/选路优化（如 1×1 卷积切走 GEMM、分组卷积切走 BMM、改用排序算法实现大 bin 统计）所有代际硬件都能受益；依赖新电路的特性（如原生 FP8 / FP4 算力、新硬件搬运指令与放宽的硬件对齐粒度）无法下放到老卡，仅能在部分场景通过片上反量化（如 W4A16 / W8A16）换取显存与带宽收益。

## 5. 延伸阅读与下一步

- 想用云端 H100 / B200 实测 TMA、WGMMA 或 UMMA，见 [云端 GPU 租用、代码阅读方法与前沿学习路线](10-cloud-gpu-and-study-guide.md)。
- 想在本地 A100 上先打牢 SM80 基准与测量规范，见 [性能实验规范](05-performance-method.md) 与 [资源地图](06-source-map.md)。
