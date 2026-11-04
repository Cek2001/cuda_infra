# 可复现性能实验规范

## 每次实验必须保存

1. 问题、可证伪假设、控制变量与唯一改动。
2. 代码 commit、dirty 状态、compiler / flags、驱动、runtime、库版本。
3. GPU 型号 / 数量 / 显存、已分配拓扑、其他负载是否存在；公开时脱敏。
4. 输入 shape / dtype / layout / seed、实际工作量、数值容差。
5. warm-up、样本数、重复运行次数、计时范围与统计方法。
6. baseline、reference、正确性结果、原始输出、失败与未测项。

本仓库 `capture_env.py` 只采集最小环境，不替代完整实验记录。它不保存 hostname、网络地址、GPU UUID 或全部环境变量。`git diff --quiet HEAD --` 覆盖 tracked 的 staged / 工作树差异；untracked 文件仍需手动记录。

## 正确性与公平性

- 先验证结果再计较速度；检查 NaN / Inf，不能让比较中的 NaN 绕过失败判断。
- 覆盖 N=1、非 tile 整数倍、极小 / 极大值、不同 shape；空输入行为单独定义。
- FP32、TF32、FP16、BF16 的输入与累加精度都要写清。不得拿降低精度后的结果直接归因于算法优化。
- PyTorch / cuBLAS / 自写 kernel 使用相同数学语义；layout、transpose、融合边界改变时明确拆分成本。
- 不把 CPU→GPU 搬运纳入一边，却排除在另一边。

## 计时与统计

- GPU kernel 使用同一 stream 上的 CUDA event 或框架支持的等价方法；端到端 CPU 计时在恰当边界等待完成。
- 先 warm-up，包括 JIT / autotuning；正式测量不含模型下载、首次编译和权重加载，除非专门测 cold start。
- 小 kernel 用足够重复和独立运行控制噪声；每样本单次 launch 与多次 launch 的平均时间必须注明，不能混为原始单次样本。
- 初期建议 20 次 warm-up、100 个样本、3 次独立运行，随负载调整；这是起步配置，不是统计显著性保证。
- 报 median 与 p95、原始样本数。小样本的 p95 粗糙，不为了好看删除慢样本。
- profiler 会扰动执行；基准与 profile 分开，保留同输入的非 profile 结果。

## 吞吐、带宽与模型边界

- vector-add 有效 GB/s = `12*N / (ms*1e6)`，不等同物理 DRAM 流量，缓存可能使有效带宽高于标称带宽。
- GEMM FLOP/s 通常按 `2*M*N*K / 秒`，说明是否含 epilogue / transpose / bias。
- 单卡到 N 卡：吞吐扩展比 `T_N/T_1`，相对每卡效率 `T_N/(N*T_1)`；固定绝对负载与饱和负载是两套实验。
- `GPU-hour=N*墙钟小时`，可比较成本，不能由吞吐自动推断费用，实际价格需另外查询。

## Serving 指标不要混用

- TTFT：客户端定义的请求发出到首 token 的时间，通常含队列与 prefill；必须写明客户端与服务端边界。
- ITL：相邻 token 到达间隔；TPOT：框架常按去掉首 token 后的平均生成时间定义。不同工具的聚合方式可能不同。
- end-to-end latency：请求发出到完整响应；吞吐区分输出 token/s、总 token/s、request/s。
- 记录成功请求数、失败 / 超时率、实际生成 token 数。提前 EOS 会改变工作量。
- 固定 seed 不等于保证公平：重复前缀可能使 cache 变热。
- 负载发生器 CPU / 网络 / tokenizer 可成为瓶颈，确认不是客户端拖慢服务。
- 对框架优劣只做“这个版本 + 这个模型 + 这个负载”的结论。

## 复现与发布

从干净 checkout 按 README 复建一次；记录耗时与人工步骤。必要的大型原始 trace 留在有权限的存储中，公开仓库只放脱敏摘要和可复现脚本。

发布前检查：`git status --short`、`git diff --cached`；确认无公司代码、请求、模型权重、token、私有地址或未经许可的数据。`.gitignore` 不会移除已经 tracked 的敏感文件。
