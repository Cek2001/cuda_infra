# CUDA → AI Infra 学习仓库

面向已有 C++ / 基础并行编程经验、正在补 CUDA 与 PyTorch、希望转向 AI Infra / 推理工程的学习者。资源上限是 **同一台机器上的 8 张 A100**；路线默认从 **1 张卡** 开始，只有问题需要时才扩到 2 / 4 / 8 卡。

**主线：正确 CUDA 算子 → 可解释的性能优化 → GEMM / Attention → 单卡推理 → vLLM → NCCL / 多卡 → SGLang 对照 → 可复现作品。**

这不是“读完所有仓库”的书单。每一阶段都必须留下代码、原始测量、解释和下一步。AIInfraGuide 是知识地图，NVIDIA / 框架官方文档是实现与版本依据。[资源地图](docs/06-source-map.md)

## 先看结论

- 每天 4 小时，12 周名义投入 **336 小时**。按每周 6 天深度学习、1 天复盘与机动安排，核心学习约 **288 小时**，其余用于复盘、补课和求职准备。
- **12 周目标：达到可以讲清两项项目、独立测量和定位常见问题、开始投递与面试的状态。** 不把“熟悉整个 vLLM / SGLang”或找到工作当作保证。
- **20–24 周**更适合作为独立做常见 CUDA 优化、读懂推理框架核心路径、完成有深度工程贡献的规划；若每周只学 5 天，则同样 336 小时需约 17 周。
- 有 C++ / 算子背景可少花时间在语法，但 CUDA 的执行、同步、内存和数值模型仍要重新验证。Python / PyTorch 不熟则给第 1–2 周增加约 20–40 小时，顺延后续，不压缩验证。
- 求职窗口只有 3 个月时，选 **算子优化 + vLLM 推理评测** 两个主项目。SGLang 做严格对照；CUTLASS、NCCL 各做一个完整实验，不同时深挖三个大型代码库。

以上时长是针对本路线的工作量估计，不是行业普遍结论。[每周计划与退出条件](docs/02-weekly-plan.md)

## A100 能做什么，哪些先不做

| 方向 | A100 路线 | 本轮边界 |
|---|---|---|
| CUDA 基础 | warp、共享内存、归约、访存、stream / event | 先正确，再优化 |
| GEMM / CUTLASS | FP32 基线、FP16 / BF16、Tensor Core、SM80 路径 | 不把最新默认例程视为 A100 兼容 |
| Attention | stable softmax、小规模正确实现、分块与 IO 思路 | 不要求首轮复刻 FlashAttention 的全部工程细节 |
| vLLM / SGLang | KV cache、调度、吞吐与时延、单机 TP | 固定版本、模型、负载、精度再比较 |
| NCCL | 单机 1 / 2 / 4 / 8 卡 collective、拓扑与通信开销 | 8 卡不代表多节点；跨节点需另有机器和网络 |
| DeepInfer | 官方实现设计与架构假设的代码阅读 | 当前官方支持 SM100 / Ascend 950，**不把 A100 跑通列为任务** |
| Hopper / Blackwell 专属优化 | 概念与架构对照 | TMA、WGMMA、原生 FP8 / FP4 不是 A100 实验目标 |

硬件能力依据 [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)；DeepInfer 限制依据 [官方仓库](https://github.com/deepseek-ai/DeepInfer)。软件支持会变化，执行时以固定版本的官方说明为准。

## 今天就开始：第一次 4 小时

第一次接触 CUDA 可以先做 [第一课：线程索引与数据流](docs/07-first-session.md)。其中的 CPU 索引练习无需 GPU，完成后再接本节的编译、正确性和计时任务。

1. **0:00–0:35**：做 [起点自测](docs/00-assessment.md)，标出 Python、PyTorch、CUDA 缺口。
2. **0:35–1:05**：确认 A100 的显存、形态、拓扑、驱动和使用权限。参考 [环境与资源规则](docs/01-environment-and-safety.md)。
3. **1:05–2:25**：阅读并编译 [vector-add 入门实验](labs/01-vector-add/README.md)，运行小尺寸与不整齐尺寸；无 GPU 时先完成 CPU 检查和代码走读。
4. **2:25–3:20**：解释 kernel 时间与数据搬运时间的区别，做一次 Compute Sanitizer 检查；先不要追求加速比。
5. **3:20–4:00**：用 [实验模板](templates/experiment.md) 写一页记录，记下下一次只改变哪一个变量。

```bash
# CPU 即可运行，无第三方 Python 依赖，无网络写操作。
python3 -m unittest discover -s tests -v
python3 scripts/check_repo.py
python3 scripts/results.py validate benchmarks/examples/vector_add.synthetic.json
python3 scripts/results.py summarize benchmarks/examples/vector_add.synthetic.json

# 只读采集本机基本软件和 GPU 信息；文件不会上传。
python3 scripts/capture_env.py --output results/local-env.json
```

`benchmarks/examples` 是**合成示例数据**，用于测试工具，不是 A100 实测。2026-11-05 已在 A100 80GB PCIe 上通过 vector-add 编译、正确性、内存检查和 GPU 断点验证；尚未执行推理框架实验。详见 [CUDA 调试入口](docs/08-cuda-debug.md) 和 [验证记录](VALIDATION.md)。

## 导航

| 文档 / 目录 | 解决的问题 |
|---|---|
| [起点自测](docs/00-assessment.md) | 已有经验能迁移什么，还差什么 |
| [环境与资源规则](docs/01-environment-and-safety.md) | 驱动 / CUDA / 框架版本、8 卡使用和安全边界 |
| [12 周 + 后续计划](docs/02-weekly-plan.md) | 每周做什么、要交付什么、何时可以进入下一阶段 |
| [实验手册](docs/03-experiments.md) | 每个实验的假设、步骤、正确性、指标和停止条件 |
| [作品与面试](docs/04-projects-and-interviews.md) | 项目如何形成可验证的求职材料 |
| [性能实验规范](docs/05-performance-method.md) | 怎么避免虚假加速、怎么复现与比较 |
| [资源地图](docs/06-source-map.md) | AIInfraGuide、官方文档、CUTLASS / NCCL / DeepInfer 怎么用 |
| [GPU vs DSA 架构对照](docs/09-gpu-vs-dsa-architecture.md) | A100 / L40S / H100 / B200（TMA / WGMMA / UMMA）与通用加速器对照及迁移边界 |
| [云卡租用与学习指南](docs/10-cloud-gpu-and-study-guide.md) | Modal / RunPod / Vast.ai / Lambda 选型、独立 VM 与 `ncu` 限制、读码方法与公开教程 |
| [片上多级归约与对齐案例笔记](docs/11-scratchpad-reduction-and-tiling-case-study.md) | 多轮归约 Ping-Pong 消重、Workspace 预算单调性证明、128 B 搬运对齐及 CUDA 对照 |
| [实习全周期知识总复盘](docs/12-internship-knowledge-synthesis.md) | 2026 年 9–12 月底层算子、数值精度、片上存储、融合归因、架构对照与评测排障七大模块脱敏总汇 |
| [实习核心案例改动过程与叙事](docs/13-internship-case-narratives.md) | 六大主战案例的症状、弯路定位、具体改动、方案取舍、严格口径结果与高频追问纪律 |
| [返校两周：论文与知识消化方案](docs/14-two-week-thesis-and-digestion-plan.md) | 论文主线 70% + 每日 60–90 分钟知识消化与 CUDA 迁移计划（含 10 道闭卷自检题） |
| [进度看板](PROGRESS.md) | 勾选验收项，记录下一步 |
| `labs/` | 已提供的可执行 starter 与后续自己实现的实验 |
| `scripts/`, `tests/` | CPU 可测试的环境记录和结果校验工具 |
| `templates/` | 实验、每周复盘、面试讲述模板与 [Modal 远程 CUDA 模板](templates/modal_cuda_lab.py) |
| `notes/` | 个人笔记，默认不跟踪草稿 |
| `results/` | 本地原始输出，默认不进入 Git |
| `third_party/` | 本地拉取官方仓库，默认不进入 Git |

## 每天 4 小时的默认配比

- 35 分钟：读与当日实验直接相关的文档 / 代码。
- 120 分钟：实现、正确性测试、修复。
- 45 分钟：测量、profile、比较一个变量。
- 40 分钟：解释结果、整理提交 / 图表 / 面试要点。

卡在正确性时，把 profile 时间转给调试。每周至少一次从干净目录复现，至少一次 5 分钟口头解释。不要用占卡时间代替学习进度。

## 工作约定

1. 先用公开数据、合成输入与有权使用的模型；公司代码、权重、请求、日志和密钥不进入学习仓库。
2. 不盲目升级共享机器驱动，不擅自改 MIG、时钟、功率或系统网络。
3. 本仓库不自动安装环境、不拉模型、不启动服务、不占用 GPU。GPU 命令由你确认分配后执行。
4. 每条性能结论必须能追到 commit、环境、形状、精度、计时范围和原始样本。
5. 时间不够时砍广度，保留正确性、测量和解释。未完成项保留为未完成，不写成经历。

来源核查日期：2026-11-04。动态框架 API / 安装要求在真正执行前再次核对。
