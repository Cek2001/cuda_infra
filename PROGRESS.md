# 进度看板

首次初始化时全部未完成。只勾选有代码、记录或解释证据的事项。

## 当前起点

- [x] 拉取学习仓库，运行已有 12 项 CPU 测试和文档链接检查
- [ ] 完成 [第一课](docs/07-first-session.md) 的索引手算和四个解释题
- [ ] 完成自测并写下 Python / PyTorch / CUDA 缺口
- [ ] 确认 A100 型号、显存、拓扑、驱动与使用授权
- [x] 固定工作环境，完成第一个 CUDA 正确性测试（2026-11-05，自动验证通过；个人解释题仍待完成）

## 12 周里程碑

- [ ] W01：vector-add、小尺寸与边界输入、Sanitizer、正确计时
- [ ] W02：transpose / reduce；解释合并访存与同步
- [ ] W03：softmax 或 RMSNorm；数值稳定性与至少一项 profile 证据
- [ ] W04：算子优化项目初版、干净环境复现、5 分钟项目讲述
- [ ] W05：GEMM naive → tiled → cuBLAS 基线；CUTLASS SM80 实验
- [ ] W06：PyTorch 小 Attention 正确性；prefill / decode 与 KV cache 估算
- [ ] W07：vLLM 单卡闭环、冻结负载、有效 benchmark 记录
- [ ] W08：vLLM 源码路径笔记、调度 / cache 一个可证伪实验
- [ ] W09：NCCL 1 / 2 / 4 / 8 卡测量，单机拓扑解释
- [ ] W10：TP1 / 2 / 4 对比；在有意义时才增加 TP8
- [ ] W11：SGLang 等条件对照，或完成一个可复现上游问题分析
- [ ] W12：两项完整作品、模拟面试、简历证据与继续学习计划

## 下一步

- 本周目标：看懂 vector-add 的索引与数据流，完成首次 CUDA 正确性验证。
- 下一个最小实验：先手算 `N=17, blocks=2, threads=4`，再用 `trace_indices.py` 核对。
- 卡住的问题及证据：本地编辑终端不含 CUDA；请连接 `cuda-a100` 后执行 GPU 命令。环境验证结果在 `results/cuda-verify.IzTAX4/`。
- 需要别人提供的权限 / 资源：单卡环境已创建并测试；到期后重新启动，实际卡资源以调度结果为准。
- 已完成产物链接：[第一课](docs/07-first-session.md)、[索引演示](labs/01-vector-add/trace_indices.py)。工具检查通过不等于学习者已完成课程。
