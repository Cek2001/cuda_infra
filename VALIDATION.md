# 初始化验证状态

本文件描述仓库创建时实际完成的检查，不是学习进度或 GPU 性能结果。

- 已执行：Python 单元测试、相对 Markdown 链接检查、合成 JSON 结果校验与汇总、Python 语法编译检查。
- 未执行：CUDA 编译、CUDA kernel、Compute Sanitizer、Nsight、CUTLASS、NCCL、vLLM、SGLang 或任何 GPU 性能测量。
- 原因：初始化环境没有 `nvcc` 与可用 GPU 工具。
- `benchmarks/examples` 的数据是合成示例，不可作为 A100 实测引用。
- 框架命令根据官方文档整理，必须对实际固定版本运行 `--help` 并在已授权 GPU 环境验证。
- 本地仓库不含模型权重、下载凭据、真实用户请求或公司资料。

首轮 GPU 验证顺序：编译 L01 → 小输入正确性 → Sanitizer → 普通基准 → profile。每完成一项，再把结果与环境记录到自己的实验笔记，不回填不存在的测量。
