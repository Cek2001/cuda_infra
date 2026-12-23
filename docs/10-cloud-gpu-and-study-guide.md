# 云端 GPU 租用、代码阅读方法与前沿学习路线

本文整理个人在学习 CUDA、Triton、CUTLASS 以及 Hopper（H100）/ Blackwell（B200 / B300）算子优化时的实用工程方案，覆盖四个部分：云端 GPU 平台选型与独立机器限制、Modal 按秒跑测上手与支付注意事项、大型 C++ / Kernel 代码库阅读方法，以及按阶段排序的高质量公开教程。

核查日期：2026-12-23。云平台定价、库存与计费规则会动态调整，下单前请以各平台官网实时页面为准。

## 1. 云端 GPU 平台选型：容器模式 vs 独立机器模式

练习算子优化时，选平台首先要区分 **共享宿主机容器** 与 **独立虚拟机（VM）/ 裸机（Bare Metal）**，这直接决定能否使用 `ncu`（Nsight Compute）硬件性能计数器。

| 平台 | 运行模式 | 常见卡型（单卡可得性） | 参考计费方式 | 适用场景与主要限制 |
|---|---|---|---|---|
| **Modal** | Serverless 共享容器 | T4 / L4 / A100 / H100 / **B200 / B300**（支持单卡） | 按秒计费，运行结束自动缩容到 0；B200 折合约 $7.5/时，B300 约 $9.0/时 | **最适合个人零散跑 Kernel 正确性与耗时测试**；无空转挂机费，但默认无 `ncu` 硬件计数器权限 |
| **RunPod** | 共享宿主机容器（Pod） | 4090 / A100 / H100 / **B200 / B300**（支持单卡） | 按秒/分预充值；B200 约 $8–$9/时，B300 约 $9.3/时 | 交互式 SSH + 持久化卷顺手、预充值不易超支；共享内核容器通常限制 `ncu` 硬件计数器 |
| **Vast.ai** | 容器为主，支持筛选 **KVM VM** | 4090 / A100 / H100 / **B200**（支持单卡） | 集市浮动价预充值；B200 约 $6.8–$7.2/时 | 价格较低；需手动筛选 **Verified Datacenter + KVM VM** 才更稳并具备完整驱动/`ncu` 权限 |
| **Lambda Labs** | **独立 VM / 裸机** | A100 / H100（有单卡）；B200 多为 8 卡整机（偶有单卡） | 按分钟/小时开机计费；B200 单卡折合约 $7.7–$8.0/时 | 完整 root 与硬件计数器权限，适合跑 `ncu`；热门单卡常缺货，开机即持续计费 |
| **Prime Intellect** | 聚合多家机房的 VM / 裸机 / 容器 | H100 / H200 / B200 | 预充值 | 可横向比价；单卡与整机限制随底层供应商变化 |
| **Nebius / AWS / GCP / Azure** | 企业级 **独立 VM / 裸机** | H100 / H200 / B200（多为 **8 卡整机起租**） | 按小时开机计费（8×B200 约 $60–$90+/时） | 个人门槛最高：新账号默认 GPU Quota 为 0，B200 通常需企业认证与工单审批 |
| **Google Colab** | 托管 Notebook 容器 | T4 / L4 / A100 / H100（无常规 B200 下拉选项） | Compute Units（$9.99 / 100 units；H100 约 18+ units/时） | 适合轻量 Python / PyTorch 试验；不适合 C++/CUDA 工程开发，且通常无法运行 `ncu` |

### 获取国外独立机器与 B200 / B300 的 5 大现实限制

1. **8 卡整机最小粒度**：HGX B200 / B300 物理上为 8 卡 NVLink 一体互联，多数裸机与公有云不拆单卡，个人测试成本极高。
2. **新账号 Quota 为 0**：AWS、GCP、Azure、Nebius 等正规公有云对新号默认不给高端 GPU 配额，个人发工单较难批复。
3. **`ncu` 性能计数器权限（`ERR_NVGPUCTRPERM`）**：只有独立 PCIe 直通 VM 或裸机才能稳定开启完整硬件性能计数器；共享容器通常只能依赖 `cudaEvent` / `torch.profiler` 测耗时。
4. **开机持续计费风险**：独立 VM 不会像 Serverless 那样运行完自动停表，写代码发呆或忘记关机会持续按小时扣费，关机后持久化盘也可能继续计费。
5. **支付与风控门槛**：海外平台基本通过 Stripe 结算，仅支持国际 Visa / Mastercard 信用卡（不支持原生支付宝、微信或纯银联卡），部分平台会校验账单地址或触发 KYC 验证。

> 实用省钱策略：日常写 CUDA / Triton / CUTLASS 代码在本地或低价卡（如 4090 / A100 / H20）完成编译和基础逻辑调试；需要验证 SM100（B200 / B300）特性时，用 Modal 按秒提交跑测；需要看完整 `ncu` Roofline 与指令 Stall 报告时，再短时租用独立 KVM VM 或裸机。

## 2. Modal 按秒跑测 B200 / H100 快速上手

### 账号与支付注意项

1. **免费额度与绑卡**：Modal 的 Starter 计划通常提供每月 $30 免费算力额度，但**必须先绑定有效的 Visa / Mastercard 信用卡（Stripe）**才能激活 GPU 权限。多数国内银行发行的全币种/双标 Visa 或 Mastercard 实体信用卡可直接通过，避免使用不明来源的高手续费虚拟卡。
2. **必设消费上限**：绑卡后立即前往 Modal 控制台 `Settings → Billing` 设置 **Spending Limit**（例如设为 `$0` 或 `$10`），防止死循环脚本意外扣费。

### 3 步跑通远程 CUDA 编译与执行

第一步：本地安装 CLI 并登录。

```bash
pip install modal
modal setup
```

第二步：复用本仓库提供的模板 [templates/modal_cuda_lab.py](../templates/modal_cuda_lab.py)（使用官方 `nvidia/cuda:12.8.0-devel-ubuntu24.04` 镜像，内置完整 `nvcc` 工具链，镜像构建后会自动缓存）。

第三步：在本地终端一条命令提交运行，执行完毕立即释放容器停表：

```bash
# 运行模板中默认的 GPU 环境探测与最小 CUDA 编译测试
modal run templates/modal_cuda_lab.py --gpu H100

# 验证 Blackwell SM100（B200）环境
modal run templates/modal_cuda_lab.py --gpu B200
```

若需要临时进入交互式终端查看环境，可执行 `modal shell --gpu H100`，退出终端即停止计费。

## 3. 大型 C++ / Kernel 代码库高效阅读法

直接用裸 VS Code 从第 1 行向下滚动阅读大型算子库（如 CUTLASS、FlashAttention 或各类底层算子库）效率很低，因为大量宏定义、模板特化、跨架构 `#if` 分支和量化参数会掩盖核心数据流。推荐采用以下四步工作流：

1. **先走「去噪黄金路径」**：选定一条最核心路径（例如 `FP16 + 无量化 + 无额外融合 + 单一目标架构`），暂时忽略其余分支，将几百上千行代码浓缩为 50–100 行主干伪代码，再画三张图：
   - 调用链图（入口 → 选路 → Host Tiling → Device Launch）；
   - 片上内存布局图（SMEM / TMEM / 寄存器或片上 SRAM / Scratchpad 中各 Buffer 排布与 Ping-Pong 切分）；
   - 流水时序表（第 0、1、2、3 拍 Producer 与 Consumer 分别执行什么操作）。
2. **沿运行时日志与 Git Commit Diff 倒推**：先用具体小 shape 跑通并打印选路/切块日志，只读真正命中的函数；学习某个优化或排查回退时，优先用 `git show <commit>` 读单次变更 diff，比通读整文件更容易看清作者意图。
3. **代具体小数字手推两拍**：挑一个小维度输入（如 `M=256, N=256, K=128`），把 `block_m`、`block_n`、`total_blocks` 的具体数值标在草稿纸上，手推 3 轮流水循环和核间波次（`total_blocks / SM_num`）。
4. **搭配合适工具而非只靠裸编辑器**：
   - **VS Code + `CodeTour` 插件**：把复杂算子的执行顺序记录为 `Step 1 → Step N` 导览路线，跨文件跳转不迷路；
   - **Obsidian + Mermaid / Excalidraw**：沉淀带架构图、内存图和实验记录的本地 Markdown 笔记；
   - **CLion / SciTools Understand / Source Insight**：CLion 配合 `compile_commands.json` 支持一键展开复杂宏与查看 Call Hierarchy；Understand 适合生成大型 C++ 仓库的完整调用关系图；
   - **Perfetto UI / Nsight Compute（`ncu-ui`）**：分别用于看端到端时间轴空泡和单 Kernel 硬件级 Roofline / 内存流量图。

## 4. 按阶段排序的公开学习资源

以下资源全部为公开免费资料，按从基础到前沿的顺序推进（与 [资源地图](06-source-map.md) 互补）：

### 阶段 A：经典 CUDA GEMM 与融合算子基本功（A100 即可完成）
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance（Siboehm）](https://siboehm.com/articles/22/CUDA-MMM)：公认的 CUDA GEMM 入门神文，从朴素实现经 10 步迭代逼近 cuBLAS，完整演示 Coalescing、SMEM Tiling、1D/2D Blocktiling 与向量化。
- [Triton 官方 Tutorials](https://triton-lang.org/main/getting-started/tutorials/)：覆盖 Vector Add、Fused Softmax、Matrix Multiplication 与 FlashAttention，适合快速实践算子融合。

### 阶段 B：Hopper（H100）异步流水与现代 Kernel 范式
- [Outperforming cuBLAS on H100: a Worklog（Pranjal）](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100)：从零拆解 H100 的 TMA、WGMMA、Warp Specialization 与 Persistent Kernel，直接对应显式多级异步流水思想。
- [GPU MODE Lectures](https://github.com/gpu-mode/lectures)：开源 GPU Kernel 优化社区系列讲座，涵盖 CUDA、Triton、CUTLASS、`ncu` Profiling、Hopper 与 Blackwell 实战。

### 阶段 C：Blackwell（B200 / SM100）UMMA / TMEM 与 CuTe 抽象
- [NVIDIA CUTLASS 官方仓库](https://github.com/NVIDIA/cutlass)：重点阅读 `media/docs/cpp/cute/`（CuTe Layout / TiledCopy / TiledMMA）与 `examples/70_blackwell_*`（SM100 UMMA / TMEM / FP4 例程）。
- [Lei Mao 技术博客](https://leimao.github.io/)：系统整理了 CuTe、TMA、WGMMA、CUDA 卷积/矩阵乘与 Nsight Compute 指标解读。
- [Modal 官方 GPU 与 CUDA 指南](https://modal.com/docs/guide/gpu)：随时查最新镜像配置与卡型参数。

## 5. 建议推进节奏

1. 先用本仓库 [实验手册](03-experiments.md) 在 A100（或现有单卡）上走通正确性、计时与 `ncu` 基线，同时通读 Siboehm 的 GEMM 优化文章。
2. 掌握 SM80 的 Tiling 与 `cp.async` 流水后，精读 Pranjal 的 H100 文章与 GPU MODE 对应讲座，建立 TMA + WGMMA + Warp Specialization 的心智模型。
3. 需要验证 SM90 / SM100（H100 / B200）代码时，直接使用 [templates/modal_cuda_lab.py](../templates/modal_cuda_lab.py) 按秒跑测，并把每次实验的结论按 [实验模板](../templates/experiment.md) 沉淀进仓库。
