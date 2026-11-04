# 资源地图与阅读顺序

核查日期：2026-11-04。框架安装 / CLI / 硬件支持随版本变化；执行时固定 release / commit，并再次核对对应文档。这里是入口与使用方法，不是声称已读完或已运行。

## 知识地图

- [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/)：做目录与知识缺口检查，不按网页顺序全部读完。
- [AIInfraGuide CUDA](https://caomaolufei.github.io/AIInfraGuide/cuda/)：配合 W01–W05，每读一个概念对应一个实验。
- [AIInfraGuide inference](https://caomaolufei.github.io/AIInfraGuide/inference/)：配合 W06–W12，建立模型、算子、调度和通信之间的联系。

AIInfraGuide 是社区学习整理；行为、API 和兼容性以对应官方文档和实际固定版本为依据。

## CUDA 与工具：W01–W05

- [CUDA 文档入口](https://docs.nvidia.com/cuda/)：选择当前 toolkit 对应的 Programming Guide、API reference 和安装说明。旧版 Programming Guide 链接可能重定向或失效，优先从入口选择版本。
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)：性能方法、访存、测量与优化循环。
- [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)：A100 / SM80、Tensor Core、global-to-shared async copy；不要把其他架构原语套用过来。
- [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)：区分驱动、toolkit、runtime。
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)：memcheck、racecheck、initcheck、synccheck。
- [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)：看全局时间线、CPU / GPU 交互。
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：用具体问题解释 kernel 指标。

## GEMM 与 Attention：W05–W06 / 后续

- [CUTLASS 官方仓库](https://github.com/NVIDIA/cutlass)：选择支持 SM80 的固定版本与例程，学习从接口到 kernel 的路径。
- [CuTe quickstart](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/00_quickstart.html)：tensor / layout 语义；先画索引映射，再看模板。
- [SM80 SGEMM tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/sgemm_sm80.cu)：A100 对应例程，固定 commit 后再执行。
- [PyTorch 官方安装](https://pytorch.org/get-started/locally/)：选机器兼容的构建，不盲装最新包。
- [FlashAttention 官方仓库](https://github.com/Dao-AILab/flash-attention)：区分 A100 可用路径与新架构专用版本，重点读 IO / 分块与数值限制。

## Serving 与通信：W07–W12

- [vLLM 官方仓库](https://github.com/vllm-project/vllm)：固定 commit，再按请求生命周期追踪。
- [vLLM GPU 安装](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html)：环境与硬件要求。
- [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)：在线 benchmark、指标与输出。
- [vLLM parallelism / scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)：TP 及部署选择，不把 TP 视为免费加速。
- [SGLang 官方仓库](https://github.com/sgl-project/sglang)：与 vLLM 对照一个设计问题，不平行通读两套代码。
- [SGLang 安装](https://docs.sglang.io/docs/get-started/install)：根据驱动固定兼容 release，留意 CUDA 版本变化。
- [SGLang quickstart](https://docs.sglang.io/docs/get-started/quickstart)：核对当前启动入口。
- [SGLang benchmark](https://docs.sglang.io/cookbook/base/benchmarks/autoregressive_model_benchmark)：尤其注意随机 seed 与 prefix cache 的影响。
- [NCCL 官方仓库](https://github.com/NVIDIA/nccl) 与 [nccl-tests](https://github.com/NVIDIA/nccl-tests)：先跑小消息 / 少卡正确测试，再扩容。
- [NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)：collective 语义、环境配置、故障排查。

## 后续阅读，不是 A100 跑通任务

- [DeepInfer 官方仓库](https://github.com/deepseek-ai/DeepInfer)：核查时支持 NVIDIA SM100 与 Ascend 950；A100 是 SM80，因此仅放在后续设计阅读。确认讨论的是此官方项目，不将同名项目混为一谈。
- [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)：可选教学桥梁，帮助理解简化控制流；不是生产框架的兼容性或性能依据。

## 阅读输出格式

每次只回答四件事：解决什么问题、关键假设是什么、在本机如何验证、什么情况下不成立。给代码路径加 commit 链接，避免半年后只能找到已经改动的 `main`。
