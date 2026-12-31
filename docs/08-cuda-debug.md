# CUDA 编译与调试环境

本页命令在已分配的 NVIDIA GPU 容器内执行。当前 A100 环境名为 `cuda-a100`；登录入口、自动到期时间和本地操作脚本记录在忽略目录 `notes/`，不把内网连接信息写入公开文档。

## 已验证的环境

2026-11-05 在 A100 80GB PCIe 上验证：驱动 580.105.08、CUDA Toolkit 13.3、Python 3.12.3。release/debug 编译、9 个尺寸的 CPU/GPU 结果比较、Compute Sanitizer memcheck/initcheck、GPU kernel 断点及参数读取均通过。详细边界见 [验证记录](../VALIDATION.md)。

代码和结果保存在持久化共享目录；容器停止后仍保留。容器自己的 `/tmp` 和系统目录不可当作持久化存储。再次启动可能需要调度和身份恢复，不能保证立即分配到机器。

## 常用命令

进入仓库根目录后：

```bash
# 发布构建：用于正常运行和计时。
make cuda
./build/vector_add 4097 2 5 manual

# 调试构建：保留 host/device 调试信息，关闭优化。
make debug
cuda-gdb --args ./build/vector_add_debug 17 2 5 manual-debug
```

在 `cuda-gdb` 提示符内逐条输入：

```text
break vector_add
run
info cuda threads
print n
next
print first
disable breakpoints
continue
quit
```

`break vector_add` 会在 kernel 中断下；`next` 执行当前源码行，随后观察计算出的索引。`disable breakpoints` 避免每次预热/计时启动都再次停住。调试构建和调试器内的耗时不用于性能比较。

## 内存检查与完整复测

```bash
compute-sanitizer --tool memcheck --error-exitcode 86 \
  ./build/vector_add_debug 4097 2 5 memcheck
compute-sanitizer --tool initcheck --error-exitcode 86 \
  ./build/vector_add_debug 4097 2 5 initcheck

# 独立构建 release/debug，检查边界输入、内存及 GPU 断点。
make verify-cuda
```

复测脚本会为每次运行生成独立的 `build/cuda-verify.*` 和 `results/cuda-verify.*` 目录，保留编译参数、环境、正确性 JSON 与调试日志，不覆盖前一次结果。需要 `nvcc`、`cuda-gdb`、`compute-sanitizer`、Python 3 和 `timeout`。

出现错误时，保留脚本打印的结果目录和具体日志。脚本通过只证明这些检查成立，不代表模型框架已安装、任何算子都正确或性能已经优化。

## ncu 与 nsys

当前容器已实测通过：Nsight Compute (`ncu`) 2026.2.0.0 可采集 GPU 性能计数器；Nsight Systems (`nsys`) 2026.3.1 可采集 CUDA 时间线并生成 `.nsys-rep`。

```bash
make cuda
# 跳过两次预热，只分析一个 kernel 启动。
ncu --set basic --launch-skip 2 --launch-count 1 \
  ./build/vector_add 1048576 2 5 ncu

# 时间线写入新的独立目录，避免覆盖上次结果。
trace_dir=$(mktemp -d results/nsys.XXXXXX)
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --output="$trace_dir/vector-add" ./build/vector_add 1048576 2 5 nsys
```

`ncu` 用于看单个 kernel 的访存、计算与 occupancy；`nsys` 用于看 kernel、拷贝及 CUDA API 的时间线。上述 nsys 命令没有采集 CPU 采样和上下文切换，因此不代表这些额外能力也已验证。profiler 会改变执行时间，不把它下面的程序计时与普通运行直接比较。
