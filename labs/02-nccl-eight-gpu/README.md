# 八卡 NCCL 通信 demo

用 PyTorch 的 `torch.distributed` 调用真正的 NCCL 后端。一个进程对应一张 GPU，必须在同一节点上分配到 8 张可见 GPU；程序校验 GPU UUID 不重复，不用一张卡模拟多个 rank。

## 运行

在已分配的八卡环境、仓库根目录中执行：

```bash
bash labs/02-nccl-eight-gpu/run.sh
```

需要带 CUDA/NCCL 的 PyTorch 和 `torchrun`，不需要模型、训练数据或 MPI。脚本保存拓扑、版本、NCCL 初始化日志和每个 rank 的数值结果，最长等待 5 分钟。使用调度器给出的设备可见性，不覆盖 `CUDA_VISIBLE_DEVICES`。

## 先预测结果

| 通信 | 每个 rank 的输入 | 每张卡应得到什么 |
|---|---|---|
| AllReduce SUM | rank 0 输入 1，…，rank 7 输入 8 | 每个元素都为 36 |
| AllGather | 自己的 rank 编号 | `[0,1,2,3,4,5,6,7]` |
| ReduceScatter SUM | 第 j 个分块填 `100*j + rank + 1` | rank r 得到四个 `800*r + 36` |
| Broadcast | rank 0 输入 123，其他 rank 输入 0 | 所有 rank 都得到 123 |

另有每卡 4 MiB 的非均匀 FP32 张量 AllReduce，覆盖全部元素的精确比较。做 3 次预热和 10 次计时，报告每轮最慢 rank 耗时的中位数。计时包含 Python 调用与末尾 CUDA 同步，排除了输入复位和屏障；这是可用性演示，不等同于 `nccl-tests` 的带宽基准。

## 查看结果

运行会打印独立的 `results/nccl-eight.*` 目录：

- `result.json`：八个 rank 的数据、GPU 身份、版本和延迟。
- `run.log`：人可读的逐 rank PASS 输出。
- `topology.txt`：实际 GPU/CPU/NUMA 拓扑；不要仅凭 A100 型号推断 NVLink/NVSwitch。
- `nccl.*.log`：通信器建立和拓扑/通道选择日志。
- `source-sha256.txt`、`demo.py`：本次运行的源码证据。

结果目录含机器信息，默认不进入 Git。程序会销毁通信器，但不会替你停止云平台实例；确认结果保存后在平台停止环境释放资源。

阅读参考：[PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html)、[NCCL communicator](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)、[nccl-tests](https://github.com/NVIDIA/nccl-tests)。

2026-11-18 已在 8 张 A100-PCIE-40GB 上实测通过：8 个进程对应 8 个不同 GPU UUID，四种集合通信和每卡 4 MiB 的 AllReduce 全元素校验全部成功。本地记录位于 `results/nccl-eight.PiTJiO/`。运行后已停止 `cuda-a100-8`，并通过平台查询确认状态为 `Stopped`，归还八卡资源。
