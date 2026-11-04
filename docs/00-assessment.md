# 起点自测与补课分流

目标是找到最短路线，不用考试分数代替工程能力。用 60–90 分钟独立完成；不会的题写下假设，再查文档。

## 1. C++ / 系统基础：已有算子经验的迁移

- [ ] 解释连续内存、stride、alignment 与 row-major / column-major。
- [ ] 写 RAII 包装，说明异常 / 提前返回时如何释放资源。
- [ ] 能使用 CMake、Git 和 Linux shell；知道 debug 与 release 编译差别。
- [ ] 解释线程同步、数据竞争与内存可见性，知道 CPU 直觉不能直接当成 GPU 保证。
- [ ] 给一段越界代码写最小复现和测试，不只修改到“当前输入能过”。

已有其他平台的算子经验可迁移：张量布局、分块、流水、数值误差、性能实验。**不能直接迁移**：warp 的具体语义、CUDA barrier 的参与规则、SM 资源和 NVIDIA profiling 指标。用实验逐个确认，不按名词相似判断。

## 2. Python / PyTorch：推理框架前置

在 CPU 上先完成，之后用 GPU 重跑：

- [ ] 创建 `[B, H, S, D]` 张量，打印 shape / stride，做 transpose 后解释 contiguous。
- [ ] 写 stable softmax：先减去每行最大值，解释为何要这样做。
- [ ] 写 `Q @ K.T / sqrt(D)`、因果 mask 和 `softmax @ V`，使用小输入手算验证。
- [ ] 能用 argparse、pytest 或 unittest、JSON / CSV；知道如何固定随机种子。
- [ ] 区分 `model.eval()` 与关闭 autograd；解释 GPU 异步操作对 Python 计时的影响。
- [ ] 解释 FP32 / FP16 / BF16 的误差取舍，不用一个绝对阈值验证所有任务。

若 6 项有 3 项以上不会：先加 5–10 次、每次 4 小时的补课。不要同时追 vLLM 调度源码。具体版本安装以 [PyTorch 官方入口](https://pytorch.org/get-started/locally/) 为准。

## 3. CUDA 执行模型：第 1 周出口

- [ ] 画出 grid → block → warp → thread，并解释线程索引。
- [ ] 给任意 N 写有边界检查的 grid-stride loop。
- [ ] 说出 `__syncthreads()` 的作用范围和参与约束。
- [ ] 区分 host / device、global / shared / register、同步 / 异步。
- [ ] 用 CUDA event 计时，说明为什么只有 CPU 计时而不等待会低估耗时。
- [ ] 用 launch error 检查和同步检查捕获错误。
- [ ] 用 Compute Sanitizer 找一个越界问题；知道 racecheck 不是所有类型竞争的万能证明。

未达到这些项，不进入“优化数值”和多卡。

## 4. 数值与实验方法

- [ ] 为算子写参考实现，覆盖空输入策略、N=1、非整齐尺寸、极端值、不同精度。
- [ ] 知道相对误差在参考值接近零时有问题，能解释 `atol + rtol * |reference|`。
- [ ] 知道 warm-up、重复样本、median / p95 和重复独立运行分别解决什么。
- [ ] 能在报告中明确写“不知道”或“未测”，不把相关性写成原因。

## 分流

| 自测状态 | 前两周安排 |
|---|---|
| C++ 熟悉、Python 基础稳、CUDA 新手 | 按标准 12 周路线 |
| Python / 张量表达薄弱 | 加 20–40 小时前置补课，顺延后续 |
| 能写正确 CUDA，但不会 profile | 压缩 W01 的阅读，保留所有验收，时间转给 W03–W04 |
| 只有零散刷题、缺 Linux / 工程实践 | 先补构建、测试、Git；12 周只做单卡算子与单卡服务两个闭环 |

把你的答案、耗时与不确定项放在 `notes/assessment-YYYY-MM-DD.md`。这比“初级 / 中级”标签更有用。
