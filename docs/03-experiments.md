# 实验手册：从 CUDA 到推理系统

每个实验按同一顺序推进：**问题 → 参考实现 → 边界正确性 → 基线 → 一个改动 → 测量 → 解释 → 复现**。未通过正确性，不报告加速比。GPU 操作只在已分配资源中执行。

本仓库只提供 L01 的 CUDA starter；L02–L10 是有验收条件的待实现任务，**不是已完成代码或已复现结果**。建议在 `labs/02-memory/` 等目录逐步创建自己的实现，避免复制大量不理解的代码。

## L00：环境与测量闭环（2–4 小时，CPU + 1 GPU）

- 问题：当前环境能运行什么，测量包含什么？
- 操作：完成环境检查；跑 CPU tests；阅读 L01 中 event 的位置。
- 输出：环境快照、GPU 分配说明、工具版本、驱动 / runtime 兼容判断。
- 验收：能解释 CUDA 异步、区分 kernel / copy / end-to-end，明确未测部分。

## L01：vector-add 与 launch 开销（6–10 小时，1 GPU）

见 [可执行 starter](../labs/01-vector-add/README.md)。

- 假设：小 N 受启动开销影响，大 N 更接近带宽型任务；不是“block 越大越快”。
- 工作负载：N=1/31/32/33/255/256/257/4097/2^20，再有预算地增加到 2^24。
- 基线：固定 block=256；候选=128/512；不改变 dtype 或计时范围。
- 正确性：每个元素对 CPU reference，Sanitizer，非法参数拒绝，非整齐 N。
- 指标：event latency 原始样本、median/p95、有效 GB/s；另测包含 copy 的端到端耗时。
- 输出：三个 block 配置的 shape sweep，解释缓存对有效带宽的影响。
- 停止：至少一组重复运行可重现的趋势；不必追最高带宽数字。

## L02：transpose 与 reduce（16–24 小时，1 GPU）

- 问题：布局、共享内存与同步怎样影响性能？
- 实现 A：naive transpose → 32×32 tile → 带 padding 的 tile。
- 实现 B：naive reduce → block 内归约 → 多阶段归约；warp primitive 另作可选项。
- 形状：transpose `(31,33)`, `(1024,1024)`, `(4096,1024)`, `(1025,513)`；reduce N 从 1 到 2^24，含非 2 的幂。
- reference：transpose 逐元素精确比较；reduce 用 FP64 累加 reference，并解释浮点加法顺序变化。
- 检查：memcheck；使用 shared memory 时加 racecheck / synccheck；不能靠小随机测试证明无 race。
- 基线：同一 dtype 的 naive 版本与 PyTorch / 库实现；Python 调用开销单独说明。
- profile：选择 global access pattern、shared-memory 冲突或 barrier 中的一个问题，查对应计数器。
- 输出：每个优化前后的数值与 shape sweep、profile 证据、一个失效条件。
- 停止：能用证据解释性能，不以“更高 occupancy”本身作为成功。

```bash
# 例：先用很小输入运行你自己构建的程序，不是假定仓库已提供它。
# compute-sanitizer --tool racecheck --error-exitcode 1 ./build/your_reduce <small-case>
# compute-sanitizer --tool synccheck --error-exitcode 1 ./build/your_reduce <small-case>
```

## L03：stable softmax / RMSNorm（20–30 小时，1 GPU）

- 问题：融合、归约与数值稳定性如何权衡？
- 首选 softmax：每行减 max，FP32 累加；先 FP32，再 FP16 / BF16 输入。
- 形状：行数 1/32/1024，列数 31/128/1024/4097；先小范围再扩展。
- reference：PyTorch FP32 或 FP64 小规模计算；测试大正负数、相同值、接近零、mask 语义。
- 规定：包含全被 mask 的行时先定义预期行为，不能让 NaN 悄悄通过比较。
- 基线：分开 kernel 的版本、融合版、PyTorch；使用相同输入和精度。
- 指标：正确性、latency、有效带宽、寄存器 / occupancy 与实际瓶颈。
- 可选 RMSNorm：明确 epsilon、累加精度、gamma 的 shape；不要与 LayerNorm 混为一谈。
- 输出：测试矩阵、容差解释、性能范围与失败案例，组成 P1。
- 停止：可复现的小范围改进，或明确说明未超过库实现及原因。

## L04：GEMM / CUTLASS / CuTe（24–36 小时，1 GPU）

- 问题：tiling、复用、Tensor Core 与布局的收益在哪里？
- 阶段：naive FP32 GEMM → shared-memory tiled → cuBLAS / PyTorch baseline → 一个 CUTLASS SM80 示例。
- 形状：M/N/K = `(128,128,128)`, `(1024,1024,1024)`, `(4096,128,4096)`, `(513,257,129)`；不支持尾块时明确标记而不是越界。
- 数值：固定 FP16 / BF16 / FP32 输入与累加类型，写清 TF32 设置；不要跨精度直接比速度。
- 指标：约 `2*M*N*K / 秒` FLOP/s、kernel 时间、误差；定义是否包含 transpose / workspace / 初始化。
- CUTLASS：选择官方仓库固定 commit，检查该例程的 CMake target 与 GPU 支持。

```bash
# 在获准的软件环境中准备官方源码；固定实际选择的 commit，不留浮动 main。
# git clone https://github.com/NVIDIA/cutlass.git third_party/cutlass
# git -C third_party/cutlass checkout <reviewed-commit>
# 确认版本文档后：只配置 SM80，避免编译全部架构。
cmake -S third_party/cutlass -B build/cutlass -DCUTLASS_NVCC_ARCHS=80
cmake --build build/cutlass --target help
# 选择该 commit 实际存在的目标，不盲目复制别的版本 target。
```

推荐阅读 [官方 `sgemm_sm80.cu`](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/sgemm_sm80.cu)。`third_party/cutlass` 在手动准备前不存在，上述配置命令不是一键安装器。

- 输出：GEMM 性能 / 精度矩阵、一个 CuTe layout 图、一个数据搬运 pipeline 解释。
- 停止：能讲清库实现的价值，不要求手写 GEMM 击败 cuBLAS。

## L05：Attention 与 KV 容量（20–28 小时，1 GPU）

- 问题：prefill 与 decode 为什么不是同一类负载？
- 实现：PyTorch 小规模 causal attention，明确 shape、scale、mask、dtype；与可信参考对照。
- 输入：B=1/4，S=16/128/1024，head dim=64/128；小尺寸先手算与数值检查。
- 观察：固定 batch 改上下文，固定上下文改 batch；分别测 prefill / decode。
- KV 估算：`2 × layers × tokens × num_kv_heads × head_dim × bytes_per_element`，再乘同时保留的序列；仅是张量容量估算，不含 allocator、block rounding、权重和工作区。
- GQA / TP：KV heads 不等于 Q heads；分片 / 复制策略按具体实现确认，不能简单总量除 TP。
- baseline：朴素 attention 与本版本可用的 PyTorch SDPA / FlashAttention 路径；记录实际后端。
- 输出：容量估算与实测差异、prefill / decode 分析、分块 IO 思路。
- 停止：正确性、解释与可复现曲线；完整高性能 fused attention 可延后。

A100 可研究 FlashAttention-2 对应支持路径，不把 H100 / Blackwell 例程直接套入本机。依据 [FlashAttention 官方说明](https://github.com/Dao-AILab/flash-attention)。

## L06：vLLM 单卡服务与基准（16–24 小时，1 GPU）

先固定版本并检查 CLI。`MODEL` 是已授权、已下载或允许下载的模型路径 / ID；不要原样运行占位符。初次 smoke test 选择小模型，正式对照再选同一模型 revision。

```bash
vllm --version
vllm serve --help
vllm bench serve --help

# 仅在分配到的卡和隔离环境中执行。
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --tensor-parallel-size 1

# 另一个终端：先使用该版本文档检查服务健康，再跑少量请求。
vllm bench serve --backend openai --endpoint /v1/completions \
  --model "$MODEL" --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 100 --save-result --save-detailed
```

这只是当前官方 CLI 的起步形态；命令可能随固定版本变化。[vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)

- 负载矩阵：input/output = 128/128、1024/128、4096/256；每组先少量 smoke，再 100+ 请求。
- 第一轮固定有限并发 / request rate，第二轮探索饱和点。`--request-rate`、并发参数、EOS 行为以本版本 help 为准。
- 正确性：请求成功率、非空输出、tokenizer、实际输入 / 输出 token 数；需要语义质量时另设公开评测，不用吞吐代替质量。
- 指标：TTFT、TPOT / ITL、端到端 p50/p95、输出 tok/s、request/s、峰值显存、错误率。
- 缓存：至少分无共享前缀与有共享前缀，记录冷 / 热状态。
- 输出：环境、完整命令、负载配置、原始结果与一页瓶颈解释。
- 停止：能稳定重跑并解释吞吐 / 时延取舍，再进入多卡。

## L07：vLLM 调度 / KV cache 源码实验（16–24 小时，1 GPU）

- 固定源码 commit。围绕“一条请求如何从入口进入模型执行并返回”做调用链，不逐目录全文阅读。
- 选择一个变量：prefix reuse、chunked prefill、batch token budget；先查版本默认值和配置开关。
- A/B 保持模型、数据、精度、并行度、GPU 分配不变；用全新前缀隔离 cold cache。
- 保留一次未产生预期收益的结果，检查负载是否真正命中假设。
- 输出：关键函数路径 + commit 链接、一条 trace、至少一组反例。
- 停止：解释成立或被证伪都算完成；“看完某目录”不算验收。

## L08：NCCL 单机 collective（10–16 小时，2 → 4 → 8 GPU）

先记录分配与拓扑；使用官方 `nccl-tests`，固定 commit。若环境没有 NCCL 开发库，先用管理员镜像 / 官方安装说明，不自行改系统。

```bash
# 已手动准备 third_party/nccl-tests 后，按对应 README 配置 CUDA_HOME / NCCL_HOME。
make -C third_party/nccl-tests -j
# 单机多 GPU、非 MPI 起步；-g 为每线程 GPU 数。
./third_party/nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 1
./third_party/nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 2
# 仅在本次确已分配 4 / 8 卡时继续。
./third_party/nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 4
./third_party/nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

- 正确性：检查测试报告的错误计数；非零不能解释为“只是性能波动”。
- 指标：latency、algbw、busbw、卡数和消息大小；分别保存 in-place / out-of-place。
- 解读：1 卡只提供本地基线，不能等同跨 GPU 通信；algbw 与 busbw 是不同定义。
- 输出：消息大小曲线、拓扑与卡组、8 卡相对 2 卡的差异解释。
- 停止：单机结果可复现，能联系到 TP 的通信需求。

跨节点需要另外的 MPI 构建与多台机器，本实验不以多进程数量冒充多节点。[官方 nccl-tests](https://github.com/NVIDIA/nccl-tests)

## L09：Tensor Parallel 扩展性（16–24 小时，1 → 2 → 4 → 8 GPU）

- 基线：同一模型能在 TP1 放下；确认 attention / KV heads 与 TP 支持。若 TP1 放不下，容量实验单独报告。
- 执行：一次只启动一套服务，依次运行 `--tensor-parallel-size 1/2/4/8`；不要并行争抢同一批卡。
- 两类负载：固定绝对请求率 / 并发，以及各配置自身饱和吞吐；不要混在一张加速比表里。
- 公式：吞吐扩展比 `T_n/T_1`；相对每卡效率 `T_n/(n*T_1)`；GPU-hour=`n*wall_hours`。
- 正确性：请求成功、生成行为 / token 数符合协议；低精度或非确定性差异要说明。
- 观察：通信占比、TTFT/TPOT、GPU 利用率与显存；profile 只截代表性短窗口。
- 输出：性能 / 成本 / 容量三类结论，说明小模型 TP8 可能无收益。
- 停止：2/4 卡已能说明问题则不必为了“用满资源”跑 8 卡。

## L10：SGLang 等条件对照（16–24 小时，先 1 GPU）

新版本文档使用以下入口；旧版本可能是 `python -m sglang.launch_server` 和 `python -m sglang.bench_serving`。以已安装版本的 `--help` 为准，避免混用新文档与旧包。

```bash
sglang serve --help
python -m sglang.benchmark.serving --help
sglang serve "$MODEL" --host 127.0.0.1 --port 30000
python -m sglang.benchmark.serving --backend sglang --port 30000 \
  --dataset-name random --num-prompts 100
```

- 上面的默认 random benchmark **不能直接与 L06 比速度**。需在本版本设置相同 token 长度、请求率、并发、生成长度、精度与缓存协议，或用同一固定请求集 / 公共客户端驱动两者。
- model revision、tokenizer、TP、最大上下文、硬件分配与功率状态相同；记录各框架实际 kernel backend。
- cold cache：每轮重启或使用不重叠前缀并验证；warm/shared-prefix：使用明确相同的前缀分布。
- 官方 benchmark 提醒重复随机 seed 可能让前缀缓存热起来。不能把这类收益写成“框架普遍快多少”。
- 输出：同条件结果、默认行为差异、一个源码路径对比、限制说明。
- 停止：一个严谨比较胜过十个无法复现的数字。[SGLang benchmark](https://docs.sglang.io/cookbook/base/benchmarks/autoregressive_model_benchmark)

## DeepInfer：独立的后续阅读任务

当前官方支持 SM100 与 Ascend 950，并非 A100 / SM80 学习库。先读接口、算子边界、布局与调度假设，再写“哪些思想可迁移、哪些硬件原语不可迁移”的对照笔记。**不安排 A100 强行编译复现，不把阅读描述为移植完成。** [官方仓库](https://github.com/deepseek-ai/DeepInfer)
