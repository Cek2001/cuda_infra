# 第一课：把数组加法分给 GPU 线程

今天只完成一个目标：**解释 vector-add 的每个线程负责哪些元素，并说明数据如何从 CPU 到 GPU 再回来。**

沿用仓库现有的 CUDA → Attention → 推理框架路线。先完成这一课，再补 Python / PyTorch；SGLang 的缓存实验和 DeepInfer 的设计阅读保留在后续阶段。不需要今天就看懂整个推理框架。

## 1. 十分钟认识这段工作

输入两个同样长的数组，输出逐元素相加的结果：

```text
a = [1, 2, 3, 4]
b = [5, 6, 7, 8]
c = [6, 8, 10, 12]
```

CPU 版本可以用一个循环处理全部元素。CUDA 版本把索引分给许多线程；每个线程仍然执行 `c[index] = a[index] + b[index]`。

- host：这里指 CPU 侧。
- device：这里指 GPU 侧。
- kernel：在 GPU 上执行的函数；源码里的 `__global__` 标记这样的入口。
- block：一组线程；grid：这次 kernel 启动的所有 block。
- warp：NVIDIA GPU 的线程执行分组，通常为 32 个线程；本课先学索引分配，不模拟 warp 调度。

## 2. 先手算，再用 CPU 检查

在仓库根目录执行，不需要 CUDA、PyTorch 或模型权重：

```bash
python3 labs/01-vector-add/trace_indices.py --n 10 --blocks 2 --threads 4
```

先看 [vector_add.cu](../labs/01-vector-add/vector_add.cu) 中的 `vector_add` 函数，只关注这四行：

```cpp
first = blockIdx.x * blockDim.x + threadIdx.x;
stride = blockDim.x * gridDim.x;
for (index = first; index < n; index += stride)
    c[index] = a[index] + b[index];
```

上面省略了类型，仅解释索引。在这个例子里，一共 8 个线程，`stride=8`：第一个线程处理 0、8，第二个线程处理 1、9，其余线程各处理一个元素。`index < n` 让线程只处理有效元素。

输出按 block/thread 顺序打印，**不代表 GPU 实际按这个顺序运行**。程序的 PASS 只说明索引覆盖正确，不代表 CUDA 已编译或运行成功。

依次做三个练习，每次先写预测，再执行命令核对：

| 命令参数 | 运行前的问题 |
|---|---|
| `--n 3 --blocks 2 --threads 4` | 哪些线程没有元素可处理？ |
| `--n 17 --blocks 2 --threads 4` | 哪个线程处理三次？最后一个元素归谁？ |
| `--n 17 --blocks 1 --threads 4` | 只有四个线程，能否覆盖所有元素？ |

自己的答案写到 `notes/session01.md`；不会的地方写下猜测，不要求先记住全部 CUDA 术语。

## 3. 沿着源码走一次数据流

接下来从 `main` 开始读 [vector_add.cu](../labs/01-vector-add/vector_add.cu)：

| 源码位置 | 作用 | 你要弄明白的事 |
|---|---|---|
| `std::vector<float> a, b, c` | CPU 侧输入和结果空间 | 每个数组有多少字节？ |
| `DeviceBuffer` / `cudaMalloc` | GPU 侧分配空间 | CPU 数组和 GPU 数组不是同一份存储 |
| `cudaMemcpyHostToDevice` | 把输入传到 GPU | 输入必须先准备好，kernel 才能使用 |
| `vector_add<<<blocks, BLOCK_SIZE>>>` | 启动 GPU 工作 | 启动返回不等于 GPU 已经做完 |
| `cudaGetLastError` 与同步检查 | 报告启动和执行错误 | 为什么需要在不同位置检查错误？ |
| `cudaEventRecord` / `cudaEventSynchronize` | 给 GPU 工作计时并等待 | 目前计的是 kernel，没包括分配和拷贝 |
| `cudaMemcpyDeviceToHost` | 把结果取回 CPU | 接下来才能做 CPU 参考值比较 |

今天暂时跳过 JSON 输出格式、RAII 实现细节和性能优化，只需能画出：

```text
CPU 准备 a/b → GPU 分配 → 输入拷入 → kernel 计算 → 结果拷回 → CPU 校验
```

## 4. 有已分配的 A100 时，再做第一次真实运行

2026-11-05 已完成一次单卡 A100 环境验证，见 [CUDA 调试说明](08-cuda-debug.md)。自己动手时，先用 `nvidia-smi`、`nvcc --version` 确认当前终端确实连接到了 GPU 环境，然后在仓库根目录执行：

```bash
make cuda
mkdir -p results
# 唯一目录保留本次输出，不覆盖上次实验。
session_dir=$(mktemp -d results/session01.XXXXXX)
python3 scripts/capture_env.py --output "$session_dir/env.json"
./build/vector_add 17 2 5 session01 > "$session_dir/vector-add-n17.json"
python3 scripts/results.py validate "$session_dir/vector-add-n17.json"
python3 scripts/results.py summarize "$session_dir/vector-add-n17.json"
```

`17 2 5` 分别是元素数、预热次数、计时样本数。小输入用于验证理解，不用于声称 GPU 比 CPU 快。

随后按 [L01 手册](../labs/01-vector-add/README.md) 做边界输入和 Compute Sanitizer。本课不需要下载大模型、同时占用多张卡或修改 GPU 驱动。

## 5. 下次交流前，回答四个问题

1. `N=17, blocks=2, threads=4` 时，block 0 的 thread 0 处理哪些下标？
2. 去掉 `index < n` 会发生什么？为什么多分配的线程不一定都有活干？
3. 当前的 kernel 计时是否包含 CPU/GPU 数据传输？你从哪几行看出来？
4. 如果 kernel 输出数值正确，能否说明它性能好？还缺什么证据？

完成标准是你能用自己的话回答，并留下命令和输出。CPU 索引练习、CUDA 正确性和性能测量分开记录，未执行的部分保留为未完成。

下一课：根据 [起点自测](00-assessment.md) 补 Python / PyTorch 的 tensor、shape、stride，再继续 [每周计划](02-weekly-plan.md)。
