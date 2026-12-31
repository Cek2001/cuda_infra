# 初始化验证状态

本文件描述仓库创建时实际完成的检查，不是学习进度或 GPU 性能结果。

- 已执行：Python 单元测试、相对 Markdown 链接检查、合成 JSON 结果校验与汇总、Python 语法编译检查。
- 未执行：CUDA 编译、CUDA kernel、Compute Sanitizer、Nsight、CUTLASS、NCCL、vLLM、SGLang 或任何 GPU 性能测量。
- 原因：初始化环境没有 `nvcc` 与可用 GPU 工具。
- `benchmarks/examples` 的数据是合成示例，不可作为 A100 实测引用。
- 框架命令根据官方文档整理，必须对实际固定版本运行 `--help` 并在已授权 GPU 环境验证。
- 本地仓库不含模型权重、下载凭据、真实用户请求或公司资料。

首轮 GPU 验证顺序：编译 L01 → 小输入正确性 → Sanitizer → 普通基准 → profile。每完成一项，再把结果与环境记录到自己的实验笔记，不回填不存在的测量。

## 本地第一课准备（2026-11-04）

- 基于 `9c3c1a5` 拉取仓库，原有 12 项 CPU 单元测试全部通过。
- 新增第一课说明与 CPU 索引演示；文档相对链接检查、Python 语法检查、`git diff --check` 通过。
- 索引演示通过 6 组输入核对，包括空闲线程、不整齐长度和多轮 grid-stride；另有 4 组非法参数被拒绝。
- 本地环境快照存入忽略目录 `results/`；当前终端没有 `nvcc`、`nvidia-smi` 或 PyTorch。
- 未分配 GPU 实例，未执行 CUDA 编译、GPU 性能测量或推理服务；学习者自测与解释题仍待完成。

## CUDA 调试环境验证（2026-11-05）

已在 `cuda-a100` 的单卡 A100 80GB PCIe 上完成以下实际检查：

- 驱动 580.105.08、CUDA Toolkit/runtime 13.3、Python 3.12.3、PyTorch `2.13.0a0+8145d630e8.nv26.06`。
- release (`-O3 -lineinfo`) 与 debug (`-O0 -g -G`) 两种 SM80 编译均通过；`make cuda debug` 实际执行通过。
- N=1、31、32、33、255、256、257、4097、1048576：GPU 输出通过 CPU 参考值校验及结果 schema 校验。
- Compute Sanitizer memcheck 与 initcheck 均返回 `ERROR SUMMARY: 0 errors`。
- cuda-gdb 停在 GPU `vector_add` 内，列出 CUDA 线程，读取 `n=17` 后继续运行并正常退出。启动时出现过 CUDA context 诊断信息，随后断点和设备检查均成功；原始日志保留。
- PyTorch 在 CUDA 上执行张量运算，结果与 CPU 一致。
- ncu 2026.2.0.0 成功采集 kernel 性能计数器；nsys 2026.3.1 成功生成 CUDA 时间线报告（未启用 CPU sampling/context-switch tracing）。
- 容器内原有 12 项 CPU 测试及文档链接检查全部通过；验证完成后 GPU 计算进程列表为空，环境保持 Running 供使用。

本地原始记录位于 `results/cuda-verify.IzTAX4/`（Git 忽略），包含环境、编译参数、各尺寸结果、Sanitizer/debugger/profiler 日志和非敏感分配信息。可通过 `make verify-cuda` 重做核心验证。

本轮是工具链可用性与小算子正确性验证。5 个计时样本及 profiler 下的输出不构成优化结论；没有部署 vLLM/SGLang 或运行完整模型，也未执行停止/重建后的恢复测试。
