# L01：第一个正确的 CUDA 实验

目标：看懂执行与内存模型、可靠报错、分清 kernel 时间与端到端时间。这个 starter 不以“最优性能”为目标。

**状态：2026-11-05 已在 A100 80GB PCIe / CUDA 13.3 上通过 release/debug 编译、9 个尺寸正确性、memcheck/initcheck 和 GPU 断点验证。** 操作入口见 [CUDA 调试说明](../../docs/08-cuda-debug.md)；实际执行须在已分配的 CUDA 环境内完成。

初学者先看 [第一课](../../docs/07-first-session.md)，可运行 `python3 labs/01-vector-add/trace_indices.py` 在 CPU 上观察线程索引分配；它不执行 CUDA，也不测量性能。

## 编译与运行

在仓库根目录执行。A100 是 SM80；其他 GPU 请先查对应架构，不照抄。

```bash
mkdir -p build results
nvcc -O3 -lineinfo -std=c++17 -arch=sm_80 \
  labs/01-vector-add/vector_add.cu -o build/vector_add

# 在调度器已分配的 GPU 上运行；不要覆盖调度器的设备选择。
./build/vector_add 1048576 20 100 run01 > results/vector-add-run01.json
python3 scripts/results.py validate results/vector-add-run01.json
python3 scripts/results.py summarize results/vector-add-run01.json
python3 scripts/capture_env.py --output results/run01-env.json
```

位置参数依次为 N、warm-up 次数、采样次数、环境记录标识。N 限定为 1 到 2^27；每个 buffer 是 N 个 FP32 元素，host / device 各有三个 buffer。N=0 在本程序中明确拒绝，不启动零维 grid；后续算子需自行定义空张量语义。

## 正确性先行

```bash
for n in 1 31 32 33 255 256 257 4097 1048576; do
  ./build/vector_add "$n" 2 5 "correctness-n${n}" > "results/vector-add-n${n}.json" || exit 1
done
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/vector_add 4097 2 5 sanitizer
compute-sanitizer --tool initcheck --error-exitcode 1 ./build/vector_add 4097 2 5 sanitizer
```

reference 使用 CPU double 加法，输入来自确定性有界序列；FP32 输出容差为 1e-5。当前不是随机、NaN、Inf、aliasing 的完整测试集。扩展算子时补这些边界，不能把 starter 的容差复制到所有算子。

## profile 与对照

```bash
nsys profile --trace=cuda,nvtx,osrt --output=results/vector-add \
  ./build/vector_add 1048576 2 5 profile
ncu --set basic --launch-skip 2 --launch-count 1 \
  ./build/vector_add 1048576 2 5 profile

# 只改变 block size，再用独立运行检查结果稳定性。
nvcc -O3 -lineinfo -std=c++17 -arch=sm_80 -DBLOCK_SIZE=128 \
  labs/01-vector-add/vector_add.cu -o build/vector_add_b128
./build/vector_add_b128 1048576 20 100 run01 > results/vector-add-b128.json
python3 scripts/results.py compare results/vector-add-run01.json results/vector-add-b128.json
```

Profiling 需要工具权限；若性能计数器受限，记录限制并询问管理员，不更改系统安全设置。不要把 profiler 下的耗时与普通 benchmark 直接混用。

- 每个样本只计同一 stream 上一个 kernel，不含分配、H2D / D2H。
- 当前每次都等待 stop event，教学上容易解释，不代表生产并发执行方式。
- `12 × N / 时间` 是按两次读取、一次写入估算的**有效带宽**，不是实际 DRAM 流量。重复相同数组可能命中缓存，超过标称 DRAM 带宽不意味着硬件超规格。
- 小 N 可能由 launch / 事件测量开销主导。大 N 再比较带宽趋势，不只看 N=1。

## 必须回答的五个问题

1. 不整齐 N 为什么不会越界？grid-stride loop 覆盖是否重叠？
2. 为什么 launch 后检查一次，计时结束还要同步？
3. 数据搬运是否包含在当前结果里？怎样另测端到端？
4. 128 与 256 threads 谁更好，证据是否跨 shape / 独立运行成立？
5. 如何证明优化没有把工作量或精度变掉？

完成后复制 [实验模板](../../templates/experiment.md) 写一页结论。
