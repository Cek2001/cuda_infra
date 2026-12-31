# 环境、版本与 8 卡使用规则

## 先确认，不假设

学习路线以单机最多 8 张 A100 为规划上限；云平台规格可选、调度预检查通过，不等于已经分配到服务器。首次使用前还需确认以下信息：

- 是否有调度器？实际可分配几张卡、可用多久？
- A100 40 GB / 80 GB，PCIe / SXM，是否启用 MIG？
- GPU 间连接、NUMA、CPU / RAM / 本地磁盘、容器权限。
- 驱动、CUDA toolkit、框架运行时版本；是否有允许使用的现成镜像。
- 可占卡时段、允许的最长时长、模型下载规则、网络出口与存储配额。

这些会改变模型规模、TP 收益与 NCCL 结果。先记录，不因卡数推断 NVLink / NVSwitch 或跨节点网络。

```bash
# 只读。不要把完整硬件标识、主机名、网络地址直接公开。
nvidia-smi
nvidia-smi -L
nvidia-smi topo -m
nvcc --version
python3 --version
python3 scripts/capture_env.py --output results/local-env.json
```

`nvidia-smi` 中显示的 CUDA version 是驱动可支持的上限信息，不等于已安装的 toolkit 或框架自带 runtime。记录三者，不靠一行版本号判断兼容。参考 [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/) 与框架的对应版本安装文档。

## 版本策略

1. 优先使用管理员提供、已授权的隔离环境 / 容器。**不要在共享机器上盲目升级驱动。**
2. CUDA C++ 小实验、vLLM、SGLang 分开环境，避免升级一个框架损坏另一个。
3. 固定 Python、PyTorch、CUDA runtime、vLLM / SGLang、模型 revision；源码仓库固定 commit。
4. 安装命令从选定 release 的官方说明复制；先确认驱动兼容，再安装。不要把 `pip install -U` 当复现方案。
5. 运行 `--help` 保存当前 CLI，再执行手册中的示意命令。框架 CLI 改动不等于你理论理解错了。
6. 记录可复建依赖清单，但发布前检查私有包源、路径、token；不提交完整环境变量或原始认证配置。

核查时的 SGLang 官方文档存在 CUDA 13 安装路线，同时给出旧 CUDA 12 兼容版本说明。**这不是要求你升级驱动**；选择当前机器兼容的固定版本。安装依据：[SGLang install](https://docs.sglang.io/docs/get-started/install)、[vLLM GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html)。

## GPU 用量与资源礼仪

GPU-hour = GPU 数 × 墙钟小时。8 卡跑 30 分钟是 4 GPU-hour，而不是 0.5。

| 阶段 | 默认卡数 | 每次起步建议 | 扩容条件 |
|---|---:|---|---|
| W01–W06 算子 | 1 | 数秒到 5 分钟；profile 用更小输入 | 一个正确且稳定的单卡结果 |
| W07–W08 服务 | 1 | 小模型、少量请求、明确超时 | 服务与负载发生器可验证 |
| W09 NCCL | 1 → 2 → 4 → 8 | 先小 buffer 和短运行 | 每级无错误且拓扑有记录 |
| W10 TP | 1 → 2 → 4；8 可选 | 能放下一卡的模型做受控对照 | 有明确通信 / 容量问题，且卡已预约 |

建议学习预算而非硬件上限：前 6 周每周 2–6 GPU-hour；后 6 周每周 6–20 GPU-hour。模型下载、JIT 编译与调试可能超出，先估算再预约。大部分阅读、写测试、分析日志不需要持续占卡。

- 用集群分配到的 GPU，不以“看起来空闲”推定获得权限。
- 尊重调度器设置的 `CUDA_VISIBLE_DEVICES`。不要在作业内部改成其他物理卡号。
- 无调度器时，只有在管理员确认分配后才手动设置可见卡，例如 `CUDA_VISIBLE_DEVICES=2`。
- 不杀他人进程、不切换 MIG、不改时钟 / 功率、不关闭安全机制。
- 不将示例服务绑定公共地址，默认 `127.0.0.1`；跨机器访问另行明确授权与认证。
- 先短跑，再延长；记录自己的 PID / job ID，结束后退出自己的服务、释放 GPU。
- 长任务加超时和日志限制，不能把 `timeout` 当作“已释放全部子进程”的保证，结束后再检查自己的进程。
- OOM 先减少 batch / 上下文 / KV cache 占用并记录，不直接占用全部 8 卡。

## 单机与多机必须分开

本路线核心范围：**单机最多 8 卡**。本路线以同一台机器上的 8 张 A100 为资源上限；跨节点仅作未来扩展。

跨节点是后续可选路线，需要至少两台已分配机器、经授权的 MPI / launcher、网络接口、端口、防火墙策略、共享版本和调度方式。不要为了跑通而盲设 `NCCL_SOCKET_IFNAME`、禁用 IB 或修改系统网络。

同机 all-reduce 成功不证明跨节点正确；跨节点训练 / serving 的网络测试也不在本轮默认范围。后续再区分 Ethernet / InfiniBand / RoCE、RDMA、跨节点拓扑与故障定位。

## 模型与数据安全

- 首先使用合成请求与公开、已授权模型。模型许可和下载权限要单独确认。
- 初期优先 0.5B–3B 级公开模型验证闭环；需要真实负载特征时再用更大模型。能否装下取决于权重精度、KV cache、上下文和运行时开销。
- 不默认启用 `trust_remote_code`。若某模型需要执行仓库代码，先审查并遵循机器的安装授权流程。
- 不用真实用户请求、公司模型、访问 token 或内部指标做公开作品。
- 本地 `results/`、`notes/` 默认忽略，但 `.gitignore` 不是数据安全保证。发布前逐文件检查 `git diff --cached`。
