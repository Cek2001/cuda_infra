# 返校两周：论文写作冲刺与实习知识消化方案

本方案专为 **接下来两周返校写论文** 设计（2027 年 1 月上旬）。核心原则是 **「论文主线绝对优先，每日固定小时间盒消化实习沉淀并桥接 CUDA / AI Infra」**——不新开大工程坑，不做消耗精力的无序刷题，而是把过去四个月「做过但还没彻底内化」的硬核知识、排查细节与完整叙事真正沉淀为长期心智模型。

> 配套阅读：知识体系总览见 [实习全周期知识总复盘](12-internship-knowledge-synthesis.md)；六大核心案例的完整改动过程、弯路与数字口径见 [实习核心案例改动过程与叙事](13-internship-case-narratives.md)；深度专题见 [GPU vs DSA 架构对照](09-gpu-vs-dsa-architecture.md) 与 [片上多级归约与对齐案例笔记](11-scratchpad-reduction-and-tiling-case-study.md)。

## 1. 两周总原则与时间配比

### 每日节奏（防分心、防透支）

| 时段 | 时长 | 任务定位 | 硬性纪律 |
|---|---:|---|---|
| **主力时段（上午 + 下午）** | 5–6 小时 | **硕士论文写作 / 开题答辩与实验收尾（主线 70%）** | 绝不让学习支线挤占论文时间；不临时立新研究方向 |
| **切换时段（晚间或午后）** | **60–90 分钟** | **实习知识消化 + CUDA 心智迁移（支线 30%）** | 严格计时到点即停；每天只攻克 1 个微主题 |

### 什么叫「真正消化了」（每日唯一验收标准）

不要只「用眼睛看一遍文档」。每天的 60–90 分钟固定按 **20 + 30 + 20 分钟** 执行：

1. **前 20 分钟（读）**：精读当天对应的 1 个知识模块 + 对应的 1 个实战案例过程。
2. **中 30 分钟（手推 / 画图 / 小验证）**：拿草稿纸或 Markdown 手算最小反例、画内存/流水图，或在 CPU 上跑通极简脚本验证直觉（全程**不依赖 GPU** 也能完成）。
3. **后 20 分钟（费曼口述 + 留 5 行笔记）**：合上所有资料，用 3 分钟讲清「症状 → 定位过程 → 方案取舍 → 验证口径与负面边界 → 换到 NVIDIA GPU 对应什么」，把卡壳点记进 `notes/` 里的当日 5 行复盘。

---

## 2. 第一周（Day 1–Day 7）：吃透实习知识与完整叙事

第一周的目标是把四个月实习踩过的坑、做过的改动和数字边界，从「隐性记忆」转成「合上笔记也能讲清楚起承转合的结构化叙事」。

| 天数 | 消化主题 | 对应资料 | 当日最小动作（60–90 分钟内可完） |
|---|---|---|---|
| **Day 1** | 张量布局、Stride 治理与视图边界 | [doc 12 模块一](12-internship-knowledge-synthesis.md#模块一张量内存布局stride-语义与视图内存安全)、[doc 13 案例 5B](13-internship-case-narratives.md#5b-stride--连续性公共抽象治理) | 用 Python 手造 6 个张量（`0-d`、空张量、`dim=1 & stride=0`、`expand` 广播、转置、步长切片），对照预测并验证 `is_contiguous()` 与 `is_non_overlapping_and_dense()`；顺手复核论文第 2/3 章的视图边界表述。 |
| **Day 2** | `bincount` & `histc` 数值精度与设备算术 | [doc 12 模块二](12-internship-knowledge-synthesis.md#模块二数值精度边界语义与设备端算术陷阱)、[doc 13 案例一/二](13-internship-case-narratives.md#案例一bincount-后端迁移与三大边界修复) | 手推 4 个经典反例：① `16777217` 转 `float32` 舍入；② `[NaN,2,3,4]` 掩码乘 vs 按位选择；③ `nextafter(1, 0)` 末桶漏计；④ 从零推导 $\lceil kR/B \rceil = kq + \lceil kr/B \rceil$ 并口述设备探针如何抓出 48 位标量除法。 |
| **Day 3** | 片上双缓冲、静态 UB、Workspace 守恒与 Cache Key | [doc 11](11-scratchpad-reduction-and-tiling-case-study.md)、[doc 13 案例 3B/4B](13-internship-case-narratives.md#3b-分组卷积峰值显存-2-虚报--cache-key-p0-漏洞--转置门控) | 合上文档，手画多轮归约 Ping-Pong 内存排布图，重推 `aux_query <= aux_exec` 方向；口述分组卷积怎么用净增 4 行同时修掉 66 MiB 虚报、Cache Key P0 漏洞和 40/40 回退。 |
| **Day 4** | 算法分域选型与「1×1 融合掉速 47%」归因 | [doc 12 模块四](12-internship-knowledge-synthesis.md#模块四硬件感知算法选型融合反模式与跨代维护)、[doc 13 案例二/3A](13-internship-case-narratives.md#3a-11-conv--reluleakyrelu-局部-nan-扩散修复与掉速深挖) | 在纸上画出 `histc` 四代算法在不同 `(N, B, 热点度)` 下的胜负区（含 6.81→0.51 ms 与 46.2→0.047 ms 口径）；复述三方对照如何证明 1×1 掉速根因是失去单指令融合 + 输出缓冲 2 B→4 B 导致分块砍半。 |
| **Day 5** | 跨代编译裁剪与 Clamped 激活边界 | [doc 13 案例 3C](13-internship-case-narratives.md#3c-折叠卷积wfold跨代回退修复v1--v2-演进)、[doc 13 案例 4A](13-internship-case-narratives.md#4a-clamped-swiglu-反向算子开发) | 复盘 `WFold v1→v2` 为什么汇编膨胀 3.7×（1429→3934 行）与栈帧暴涨（512→704 B）会拖垮旧架构，而编译期裁剪怎么做到 `.text` 降 71% 且 52 条反回退用例 0 变动；默写 Clamped SwiGLU 为什么必须保留未截断原输入。 |
| **Day 6** | 性能剖析、反作弊基准与 Autograd 排障 | [doc 12 模块六](12-internship-knowledge-synthesis.md#模块六性能剖析反作弊基准评测与系统排障)、[doc 13 案例 5A](13-internship-case-narratives.md#5a-pytorch-autograd-两类高频排障)、[性能实验规范](05-performance-method.md) | 梳理「1 页实验与排障清单」：ELF PC 符号映射、4-Pass AB/BA + LLC 冲刷、去水分审视（C++ vs Python 口径）、Autograd 6 进程基线对照、20 秒超时分阶段打点（15.25 s import vs 0.95 ms backward）。 |
| **Day 7** | **第一周复盘（不学新知识）** | [doc 13](13-internship-case-narratives.md) + 当周 5 行笔记 | 选 2 个主打案例（建议 `histc` 全栈演进 + 卷积族三改之一），用手机录音各做一次 **5 分钟不看稿口述**，回听检查是否说清了「反例、弯路、口径与边界」；复核本周论文进度。 |

---

## 3. 第二周（Day 8–Day 14）：跨平台迁移（DSA → CUDA / H100 / B200）与收口

第二周把第一周内化的底层能力「翻译」到 NVIDIA GPU 与主流 AI Infra 语境，全部可在无 GPU 的校园笔记本上完成（若想按秒实测云端 H100/B200，参考 [云端 GPU 与学习指南](10-cloud-gpu-and-study-guide.md)）。

| 天数 | 消化主题 | 对应资料 | 当日最小动作（60–90 分钟内可完） |
|---|---|---|---|
| **Day 8** | CUDA SIMT 模型复热（无 GPU 可做） | [第一课](07-first-session.md)、[trace_indices.py](../labs/01-vector-add/trace_indices.py) | 手算 `N=17, blocks=2, threads=4` 的 Grid-Stride 索引并用脚本核对；对比 DSA 显式向量核，写清 Warp、Coalescing、Bank Conflict、Divergence 四个 NVIDIA 专属差异点。 |
| **Day 9** | 经典 CUDA GEMM 演进（SM80 基础） | Siboehm *CUDA Matmul*（链接见 [doc 10 §4](10-cloud-gpu-and-study-guide.md#阶段-a经典-cuda-gemm-与融合算子基本功a100-即可完成)） | 精读前 5 个优化版本（Naive → Global Coalescing → SMEM Caching → 1D/2D Blocktiling），每步手算全局访存与共享内存读写比，把实习做过的 Tiling 与 Wave Quantization 经验映射到 CUDA。 |
| **Day 10** | 吃透 Hopper（H100）六大核心机制 | [doc 09 §2–3](09-gpu-vs-dsa-architecture.md)、[doc 12 模块五](12-internship-knowledge-synthesis.md#模块五异构-ai-加速器架构对照与异步双流水挑战) | 合上文档，自己画一张「H100 FlashAttention-3 / CUTLASS 3.x 异步流水图」，把 `TMA`、`WGMMA`、`mbarrier`、`Warp Specialization`、`setmaxnreg`、`Cluster Multicast` 六个模块串进同一个闭环，并标出对应的 DSA 机制。 |
| **Day 11** | Blackwell 演进 + 推理与多卡基础 | [doc 09 §2](09-gpu-vs-dsa-architecture.md)、[doc 02 W06/W09](02-weekly-plan.md)、[labs/02-nccl](../labs/02-nccl-eight-gpu/README.md) | 梳理 Blackwell `TMEM` + `UMMA` + `MXFP4` 的动机；手算一个 7B/32B 模型在 GQA 下单个请求的 KV Cache 大小，区分 Prefill（Compute-Bound）与 Decode（Memory-Bound），复习 NCCL `algbw` 与 `busbw` 换算公式。 |
| **Day 12** | AI-Native 工具链与 Fail-Closed 双盲评测 | [doc 12 模块七](12-internship-knowledge-synthesis.md#模块七ai-native-算子工具链与双盲评测工程)、[doc 13 案例六](13-internship-case-narratives.md#案例六ai-native-工具链与双盲评测工程) | 复盘「无头分析器四层渐进披露 + 只读安全护栏」与「Fail-Closed 4-Pass AB/BA 双盲评测」框架图，练习用 3 分钟讲清这套工程思路如何迁移到 `ncu / nsys` 自动化调优闭环。 |
| **Day 13** | 简历证据核对与 3 套面试卡片 | [doc 12 模块八](12-internship-knowledge-synthesis.md#模块八简历与面试故事切片按岗位复用)、[doc 13 结尾纪律](13-internship-case-narratives.md#面试高频追问四条保命叙事纪律)、[作品与面试](04-projects-and-interviews.md) | 用「症状 → 弯路与定位 → 改动与取舍 → 严格口径量化结果与边界」五段式，把 3 个最拿手的实习案例各写成 150 字卡片，剔除一切不可公开或未核实口径的数字。 |
| **Day 14** | **两周闭卷自检与下一阶段定锚** | 下方第 4 节「10 道闭卷自检题」 | 闭卷口答 10 道自检题（答出 8 道以上即算彻底消化）；更新 [进度看板](../PROGRESS.md)，明确返校写完论文后的下一阶段重点（回 [12 周计划](02-weekly-plan.md) 跑实机 CUDA/vLLM 实验）。 |

---

## 4. 两周收官：10 道闭卷自检题

两周结束时合上所有文档，能不看笔记流畅答出下面 10 题中的 **8 题以上**，说明这四个月的实习沉淀已经真正变成自己的底层内功：

1. **张量布局**：`shape=(4, 4), stride=(0, 1)` 的张量，`is_contiguous()` 和 `is_non_overlapping_and_dense()` 分别返回什么？如果 `shape=(1, 4), stride=(0, 1)` 呢？
   - *核对点*：前者 `dim > 1 && stride == 0` 存在广播重叠，均为 `false`；后者 `dim == 1` 的维度不造成重叠且跳过连续性检查，均为 `true`。
2. **浮点整数边界**：为什么整数索引在比较前不能统一转 `float32`？给出最小会出错的正整数。
   - *核对点*：$2^{24} + 1 = 16,777,217$，转 `float32` 舍入为 `16777216`，导致相邻桶合并或越界误计。
3. **NaN 传播**：为什么向量化掩码求和不能写 `mask * weight`？怎么改才能同时避免跨桶 `NaN` 污染又保留同桶 `+Inf + (-Inf) = NaN`？
   - *核对点*：`0.0 * NaN = NaN`；改用按位选择（未命中选 `+0.0`，命中保留原位模式）。
4. **防溢出与位宽**：如何避免计算 $\lceil kR/B \rceil$ 时中间乘积 $kR$ 溢出？当 Host 没溢出但设备算错时，怎么证明是设备标量位宽问题？
   - *核对点*：商余拆分 $R = qB + r \Rightarrow kq + \lceil kr/B \rceil$；写设备探针逐级回传中间量并对照 Python 任意精度整数。
5. **静态 UB 与双缓冲**：为什么片上归约 `dst == src` 重叠在当前卡黑盒测试能通过，却依然必须修？Ping-Pong 改造如何做到零额外末轮拷贝？
   - *核对点*：单代卡碰巧顺序读取领先写入属未定义行为，换代/乱序即错；复用已消费槽位作 `buf_a`、交替写 `buf_a/buf_b` 并直接返回结果指针。
6. **Workspace 守恒与 Cache Key**：在按行归约算子中，为什么片上单行预算常数 `aux` 越小，越倾向申请非零 `workspace`？分组卷积的 workspace 缓存键漏了指针模式会出什么 P0 问题？
   - *核对点*：`aux` 越小越容易装下整行 → 沿 M 切分多核 → 需跨核归约 workspace，故 `aux_query <= aux_exec`；缓存键漏指针模式会让小 workspace 与大 workspace 路径互相污染缓存导致越界。
7. **融合反模式**：为什么给 MatMul 挂上 ReLU 后，在大空间小通道的 FP16 形状上反而比原卷积慢 30%–47%？你怎么用控制变量法证明锅不在 MatMul 本体？
   - *核对点*：先测无 ReLU MatMul 比原卷积更快，锁定问题在融合分支——丢失单条硬件融合指令退化为 4 趟 FP32 向量读写，且片上输出从 2 B 涨到 4 B 导致分块砍半。
8. **跨代代码维护**：为什么给新架构加的运行期 `if (flag)` 分支会拖垮旧架构性能，哪怕旧架构在运行期永远走 `false`？
   - *核对点*：编译器仍须为运行期分支生成指令并预留寄存器/栈槽，导致 `.text` 膨胀（如 3.7×）与栈帧暴涨触发 Register Spill；必须用编译期宏/`constexpr` 裁剪。
9. **Hopper 闭环**：用 60 秒串讲 `TMA`、`WGMMA`、`mbarrier`、`Warp Specialization`、`setmaxnreg`、`Cluster Multicast` 如何协同跑满 H100，并指出每项在显式片上缓存 DSA 中的对应物。
   - *核对点*：DMA Producer 发 TMA（带 Multicast）填环形缓冲 → `mbarrier` 追踪 `expect_tx` → Math Consumer 靠 `setmaxnreg` 拿满寄存器发 WGMMA 并与向量计算 Ping-Pong。
10. **基准与归因**：对比两版算子性能时，为什么需要 4-Pass AB/BA + LLC 冲刷？遇到「C++ 算子比 PyTorch 入口快 3 倍」或「Autograd 20 秒超时」时你第一步怎么排查？
    - *核对点*：AB/BA 对冲热节流/漂移，冲刷 LLC 消除热缓存假象；算子快 3 倍先核对是否把 Python 调度与临时输出分配/清零算进了对方；超时先拆 `import/建图/backward/退出` 分段打点并开关自动加载对照。

---

## 5. 两周期间明确「先不做」的清单

为了确保论文按时高质量推进，以下事项全部推迟到**论文定稿之后**：

- 不在两周内从零手写大型 CUDA / CUTLASS 模板工程或完整 FlashAttention；
- 不在两周内折腾多机 NCCL、驱动升级或复杂服务部署；
- 不在两周内把「片上异步双流水验证」扩展成新的学术课题（保留好核心问题意识即可，详见 [doc 12 §5.3](12-internship-knowledge-synthesis.md#53-异步弱同步区的验证难点前沿认知)）。
