# 12 周求职主线与 20–24 周深入路线

## 时间与裁剪原则

每天 4 小时。每周 6 天按“读 / 写 / 测 / 解释”推进，另一天做复盘、补课、面试或休息机动。12 周满额 336 小时，其中核心工作约 288 小时。此处是规划估算，不是对熟练程度或求职结果的保证。

**三个检查点：W04 算子作品、W08 单卡推理作品、W12 两项可复现作品与多卡分析。** 从 W04 开始检查目标岗位要求与作品缺口，不必等“学完所有内容”再准备面试。

若落后：先取消手写完整 FlashAttention、完整 CUTLASS 模板体系、多节点和多个并行策略；不要取消正确性、baseline、复现或解释。

## 每周执行表

### W01：CUDA 最小闭环（L00 / L01）

- 第 1 天：自测、资源确认、固定环境、vector-add 走读。
- 第 2 天：grid-stride loop、边界检查、N=1 / 257 / 4097。
- 第 3 天：host/device 内存、CUDA API 错误处理、Sanitizer。
- 第 4 天：event 计时、warm-up、kernel 与端到端区分。
- 第 5 天：block size 128 / 256 / 512 对照；一次只改一个变量。
- 第 6 天：整理原始数据和 1 页说明，重跑复现。
- 第 7 天：补 Python 张量基础，或复盘与机动。

**验收**：独立解释启动配置与异步；非整齐输入正确；错误不静默；没有把合成示例数据当实测。

### W02：访存、transpose、reduce（L02）

- 读 coalescing、shared memory、bank conflict、warp / block 同步。
- 写 naive transpose → tiled transpose，验证矩形、非 tile 整数倍尺寸。
- 写分层 reduce；分别验证不同 block size 和非 2 的幂长度。
- 学会用 Nsight Systems 找执行与搬运时间；用 Nsight Compute 回答一个瓶颈问题。
- 做访存与算术强度估算，不把 occupancy 当最终目标。

**验收**：两种实现都正确；能解释 padding / 同步为什么可能改变性能；报告至少一个“优化没改善”的输入。

### W03：softmax / RMSNorm（L03）

- 首选 stable softmax：FP32 reference、最大值归约、sum 归约。
- 测短行 / 长行、不同 batch；再加入 FP16 / BF16 输入、FP32 累加。
- softmax 完成后选 RMSNorm 作为第二个算子，不同时追十几个算子。
- 记录寄存器、内存访问和 launch 开销中的一个主因。
- 设计 PyTorch wrapper / 对照测试，避免只测随机小数。

**验收**：给出数值阈值依据、极端值测试、warm-up 后测量与一次独立复现。

### W04：算子项目整理与第一次求职检查（P1）

- 把 L02 / L03 选成一个完整项目，补构建、测试、基准、说明。
- 做 shape sweep，不只展示最有利形状。
- 给出基线、一个有效改动、一个失败改动、适用边界。
- 整理 5 分钟 / 15 分钟讲述；核对目标岗位需要的 C++ / CUDA / Python 能力。
- 若项目仍未正确，暂停新算法，补齐当前闭环。

**验收**：另一人按 README 可以复现；简历表述只引用真实数据。

### W05：GEMM 与 CUTLASS（L04）

- naive FP32 → shared-memory tiled GEMM；解释 M/N/K 与布局。
- 建立 cuBLAS / PyTorch matmul 基线，写明精度与 TF32 设置。
- 跑一个固定 commit 的 CUTLASS SM80 例程；阅读一个 CuTe layout 示例。
- 比较小矩阵、方阵、长窄矩阵；区分启动、访存与计算受限。
- Tensor Core 的接口、布局和精度优先，完整模板体系延后。

**验收**：能解释为什么教学 GEMM 通常不如库；报告正确性与公平比较条件，不要求超越 cuBLAS。

### W06：Attention 与 KV cache（L05）

- 从 PyTorch 写小规模 causal attention，验证 mask、shape 和数值。
- 分开 prefill / decode，计算 KV cache 容量，考虑 GQA 的 KV head 数。
- 读 FlashAttention 的 IO / 分块思想，与本机支持的实现对照。
- 可选：小尺寸 CUDA fused attention；若时间紧，不做完整高性能实现。
- 读 LLM inference 请求生命周期，为服务实验准备固定负载。

**验收**：解释为什么两阶段瓶颈不同；KV 估算不把 Q heads 误当 KV heads；有数值对照。

### W07：vLLM 单卡运行与 benchmark（L06）

- 小模型 smoke test，随后选适合显存的公开模型并固定 revision。
- 固定 token 长度 / 并发 / request rate、缓存策略与输出长度。
- 测 TTFT、ITL / TPOT、端到端延迟、吞吐与峰值显存；区分定义。
- 做低负载与饱和负载，而不是只跑一次无限速测试。
- 检查负载发生器是否成为瓶颈，保存 CLI / 原始输出。

**验收**：100 个成功请求可闭环；失败率、实际 token 数、percentile 都有记录；没有把离线吞吐等同在线体验。

### W08：vLLM 源码路径与 cache / scheduler 实验（L07）

- 固定 commit，追踪请求进入、tokenization、scheduler、KV 管理、模型执行、流式输出。
- 不按目录逐文件通读，围绕一个问题找调用关系。
- 选择 prefix reuse、chunked prefill、batch token budget 中一个做受控实验。
- 分开冷前缀 / 热前缀；解释版本默认行为而非靠印象。
- 整理单卡报告，开始针对作品的模拟面试。

**验收**：有一张自己解释的调用图、一组可证伪假设和一条 profile / 日志证据。

### W09：NCCL 与同机拓扑（L08）

- 记录单机 8 卡拓扑、调度分配与可见设备映射。
- 用 nccl-tests 跑 1 / 2 / 4 / 8 卡，先小消息再大消息。
- 理解 all-reduce / all-gather / reduce-scatter，分清 algbw 和 busbw。
- 调查不同卡对 / 卡组的差异；不能在未授权时换用他人 GPU。
- 读通信时间在推理执行中的位置，准备 TP 对照。

**验收**：测试无数值错误，能解释小消息时延与大消息带宽；不把单机结果包装为多节点能力。

### W10：vLLM TP1 / 2 / 4 / 8（L09）

- 使用 TP1 可容纳且 head 数兼容的同一模型，先做公平扩展性对照。
- 运行 TP1 / 2 / 4；只有资源获批且问题值得才跑 TP8。
- 一组固定绝对负载，一组各自饱和负载；说明两者回答不同问题。
- 记录吞吐 / GPU、TTFT / TPOT、显存、通信占比、GPU-hour。
- 再单独研究“模型只有多卡才能放下”的容量问题，不与速度扩展混为一谈。

**验收**：解释为什么小模型 TP8 可能更慢；有同负载比较和成本归一化。

### W11：SGLang 对照与代码阅读（L10）

- 固定与驱动兼容的 SGLang 版本，在独立环境运行。
- 用相同模型 revision、tokenizer、精度、上下文、请求集与 cache 协议比较。
- 先对齐正确输出和实际 token 数，再看性能。
- 阅读调度与 prefix cache 相关路径，比较设计选择，不做“谁永远更快”的结论。
- 如果时间不足：只做单卡对照；把更深源码与贡献放到后续。

**验收**：至少一组公正对照、明确版本 / workload 边界、一次失败结果或反例。

### W12：作品交付与面试（P2）

- 两项作品：算子优化 + 推理 / 多卡评测，均可复现、有测试和原始证据。
- 准备系统设计：单机 8×A100 推理服务的容量、调度、缓存、监控与故障点。
- 准备 C++ / Python / CUDA 基础问答，至少两次录音模拟面试。
- 用真实实验数字写简历；“未测 / 未做”明确区分。
- 选择下一阶段：CUDA kernel 深入，或 serving / distributed inference 深入。

**验收**：一个 5 分钟项目介绍、一个 15 分钟技术深挖、一个 45 分钟设计题、干净环境复现说明。

## 继续到 W20–W24

| 周数 | 深入方向 | 交付与停止条件 |
|---|---|---|
| W13–W14 | SM80 GEMM、CuTe layout、Tensor Core pipeline | 精读一个支持 A100 的 kernel；解释数据布局与阶段化加载 |
| W15–W16 | Attention / KV cache、decode bottleneck | 一个小范围性能改进或明确的负面结果，测试覆盖不回退 |
| W17–W18 | vLLM 或 SGLang 选择一个深入 | 固定版本的端到端追踪、最小可复现 issue / 修复提案 |
| W19–W20 | 上游工程流程 | 本地测试与 benchmark 完整的补丁；提交 / 发 PR 前另行决定 |
| W21–W22 | 分布式与鲁棒性 | 单机故障 / OOM / backpressure 实验；多机仅在资源与权限具备时 |
| W23–W24 | DeepInfer 设计阅读与岗位定向 | 对照 SM80 与 SM100 / Ascend 假设，写设计笔记；不宣称 A100 复现 |

这时的“熟悉”应指：能定位关键路径、复现问题、提出并验证小改动。完整掌握大框架仍需要真实业务与长期工程实践。
