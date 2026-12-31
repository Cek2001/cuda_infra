# 片上多级归约双缓冲、Workspace 预算守恒与搬运对齐案例笔记

本文围绕「融合 Bias + 激活 + GLU 反向算子（`bias_activation_glu_backward`）」的两类典型底层工程问题，拆解代码为什么这样写：一是多轮片上向量归约中的源/目标缓冲重叠（Undefined Behavior）与零冗余 Ping-Pong 改造，二是宿主侧（Host）`workspace` 查询与执行路径的预算一致性证明，三是新架构下搬运粒度从 64 B 放宽至 128 B 的对齐优化，并给出到 NVIDIA CUDA 的迁移对照。

> 说明：本文遵循本仓库安全约定，已做脱敏与抽象处理，仅保留通用体系结构原理、数学推导与教学用伪代码，不包含内部代码原文、路径、链接或具体机密规格。
>
> **术语一秒速记**：文中的「**单核片上缓冲**（`onchip_base` / 上限 `MAX_ONCHIP_BYTES`）」指单个计算核私有、由代码手动管理的高速片上内存（类比 CUDA 的 Shared Memory）；「**共享 SRAM**」指同簇多核共享的片上缓存（类比 Hopper Cluster DSMEM）；「**外存 / 主存**」指片外 HBM（类比 Global Memory）。

## 1. 背景：算子在算什么，为什么需要多轮归约

融合 `bias + activation + GLU` 反向算子接收前向输入（`t` / `gate` 或融合输入）、上游梯度 `grad_output` 以及可选偏置 `bias_t` / `bias_gate`，计算输入梯度 `grad_input`；当存在偏置（`has_bias == true`）时，还需要额外计算形状为 `[1, N]` 的偏置梯度 `grad_bias_t` 与 `grad_bias_gate`。

求 `grad_bias` 的数学本质非常简单：先把每个分块内形状为 `[m, n]` 的中间梯度沿 `m` 维求和压成 `[1, n]`，再跨所有 `m` 分块累加。

在显式管理片上内存的加速器架构上，单条向量归约指令（例如 `sumpool` 类池化求和原语）通常对单次归约窗口高度存在硬件上限 `kernel_limit`（本案例中常见为 `32` 行；当剩余行数不足 `32` 时常按 `4` 对齐或直接取剩余行数）。因此，只要块内行数 `m > 32`，一次归约吃不完，必须写一个递归/迭代循环，每轮把 `[h, n]` 压成 `[ceil(h / 32), n]`，直到 `h == 1` 为止：

```text
第 1 轮：[m, n]               ---> [ceil(m / 32), n]
第 2 轮：[ceil(m / 32), n]    ---> [ceil(m / 1024), n]
第 3 轮：[ceil(m / 1024), n]  ---> [1, n]
```

关键硬件契约：**向量归约指令明确禁止同一次调用中目标区间 `dst` 与源区间 `src` 发生内存重叠（no-overlap contract）。**

## 2. 根因拆解：为什么旧代码违规，又为什么实卡常常「看起来算对了」

### 2.1 旧实现的源/目标重叠机理

旧实现只准备了一块片上临时区 `scratch_a` 来存归约中间结果：

```cpp
// 示意伪代码：旧实现的问题模式
template <typename T>
void recursiveReduceBuggy(T *dst, const T *src, int high_dim, int low_dim, int kernel_limit) {
  bool first_loop = true;
  while (high_dim > 1) {
    const T *cur_src = first_loop ? src : dst;  // 第 2 轮起 cur_src == dst，违反不重叠约束
    // 调用 sumpool(dst, cur_src, ...)
    high_dim = (high_dim + kernel_limit - 1) / kernel_limit;
    first_loop = false;
  }
}
```

逐轮展开就能看出问题：

- **第 1 轮**：`cur_src` 是原始梯度槽，`dst` 是 `scratch_a`，两块片上地址分离，**安全**。
- **第 2 轮及以后**：`first_loop` 变为 `false`，`cur_src` 直接指向 `dst`（同一块 `scratch_a`），在单次 `sumpool` 调用里把输入和输出绑到同一片地址，**直接违反 no-overlap 契约**。
- **触发条件**：同时满足 `has_bias == true` 且单块行数 `m > 32`（需要 ≥ 2 轮归约）。无偏置或 `m <= 32` 时只执行 1 轮，不会触发。

### 2.2 为什么板上动态测试往往复现不出数值错误

这是底层算子排查里非常经典的一类现象：**静态契约违例在当前硬件上碰巧算对，但仍是未定义行为（UB）**。

原因在于归约操作是「多行收缩成少行」：输出第 `j` 行对应输入第 `32 * j` 到 `32 * j + 31` 行。如果某一代芯片硬件恰好按低地址到高地址严格顺序执行，**读指针（`32 * j`）始终大幅领先于写指针（`j`）**，写回第 `j` 行时对应的旧数据早已读出，因此表面上看不到错值。

但硬件指令手册并未对「重叠时的内部读写顺序」做出承诺：一旦更换编译器/汇编器调度策略、换代微架构、开启乱序/多发射，或遇到 `remain` / `repeat` 组合偏移，写指针超车读指针就会直接引发静默数值损坏。这也是此类问题不能以「当前板卡黑盒跑过」为由放过的根本原因。

## 3. 改法一：Ping-Pong 双缓冲交替归约为什么这样写

### 3.1 核心循环设计（兼顾整段、余段与奇偶轮次）

要彻底消除重叠，每一轮归约必须严格满足「只读 `cur_src`，只写 `cur_dst`，且 `cur_src` 与 `cur_dst` 指向两块不交的片上缓冲」。为了避免末轮额外的片上拷贝，直接让归约函数**返回最终结果所在的指针**：

```cpp
// 示意伪代码：Ping-Pong 交替归约
template <typename T>
T *recursiveReducePingPong(T *buf_a, T *buf_b, const T *src,
                           int high_dim, int low_dim, int kernel_limit) {
  if (high_dim == 1) {
    // 边界退化：单行直接拷贝到 buf_a（src 与 buf_a 不重叠），统一返回非 const 指针
    copyOnChip(buf_a, src, low_dim * sizeof(T));
    return buf_a;
  }

  T *cur_dst = buf_a;
  const T *cur_src = src;
  while (high_dim > 1) {
    int repeat_s = high_dim / kernel_limit;
    int remain_s = high_dim % kernel_limit;

    // 同一轮内：余段写 cur_dst[0]，整段紧接其后写 cur_dst[remain_s > 0 ? 1 : 0 ..]
    // 两段均严格只读 cur_src、只写 cur_dst 的不交区间，零重叠
    if (remain_s > 0) {
      sumpool(cur_dst, cur_src,
              /*c=*/low_dim, /*h=*/1, /*w=*/remain_s,
              /*kh=*/1, /*kw=*/remain_s, /*sw=*/1, /*sh=*/1);
    }
    if (repeat_s > 0) {
      T *repeat_dst = cur_dst + (remain_s > 0 ? low_dim : 0);
      const T *repeat_src = cur_src + remain_s * low_dim;
      sumpool(repeat_dst, repeat_src,
              /*c=*/low_dim, /*h=*/kernel_limit * repeat_s, /*w=*/1,
              /*kh=*/kernel_limit, /*kw=*/1, /*sw=*/1, /*sh=*/kernel_limit);
    }

    high_dim = repeat_s + (remain_s > 0 ? 1 : 0);
    if (high_dim <= 1) {
      break;  // 刚写完的结果就在 cur_dst，直接退出避免再次交换
    }
    cur_src = cur_dst;
    cur_dst = (cur_dst == buf_a) ? buf_b : buf_a;
  }
  return cur_dst;
}
```

这段代码的 4 个设计细节值得反复体会：

1. **为什么把 `remain_s` 放前面、`repeat_s` 放后面**：`remain_s` 只产出 1 行，写在 `cur_dst[0]`；`repeat_s` 从 `cur_src + remain_s * low_dim` 开始读整块、写到 `cur_dst + low_dim`。两者输入不交、输出也不交，合并成下一轮连续的 `repeat_s + (remain_s > 0)` 行。
2. **为什么在 `if (high_dim <= 1) break;` 之后才切换指针**：循环结束时刚刚写入的最终 1 行必然落在 `cur_dst`。如果在退出前先交换，返回值就得改成 `cur_src`，容易在单轮与多轮边界写错。
3. **为什么改为返回 `T *` 而不是强制拷回 `buf_a`**：结果落在 `buf_a` 还是 `buf_b` 取决于归约总轮数的奇偶性。返回指针后，上层调用方（第 1 个 `m` 块写入累加区，后续 `m` 块做 `add` 累加）直接消费返回值即可，**省掉一次无意义的拷贝**。
4. **为什么单轮热路径零性能损耗**：当 `m <= 32` 时，第 1 轮结束后 `high_dim == 1` 直接 `break`，执行序列与改前几乎一致，不会引入多余指令或访存。

### 3.2 两块缓冲从哪来：零冗余的片上内存布局

修改片上归约最怕的事情，是简单粗暴地把整个输入区翻倍，把单次分块行数 `m` 砍小导致外存（HBM / GDRAM）搬运次数飙升。这里的布局思路很干净：

- **`buf_a`（复用槽，0 增量）**：复用了 `grad_output` 在片上占用的槽位。执行 `grad_bias` 归约时，`grad_output` 已经被前一步的激活反向消费完毕，该槽位处于空闲状态，直接复用不增加任何片上预算。
- **`buf_b`（新增 1 块 `m * n` 归约临时缓冲）**：紧跟在主循环双缓冲（Ping-Pong）区之后，即 `reduce_aux_buf = onchip_base + 2 * pingpong_offset`。
- **容量充足性**：每轮归约输出最多 `ceil(h / 32)` 行，而 `ceil(h / 32) * n <= m * n`，因此 `buf_a` 与 `buf_b` 各占 1 个 `m * n` 块在所有轮次都绝对够装。

示意图如下：

```text
|<-------------- 主循环 Ping-Pong 区 (2 * pingpong_offset) -------------->|<-- buf_b -->|<-- 激活常数表 -->|
|  Ping 槽 (4*mn + 4*n，含可复用的 buf_a) |  Pong 槽 (4*mn + 4*n)           |   1 * mn    |   2~3 * mn      |
|                                                                         ^             ^                  |
|                                               onchip_base + 2*pp_off ---+             +-- 须确认不碰撞 ---+
```

> 核对要点（回看源码时重点验证）：确认激活常数表（2 块或 3 块 `mn`）是从片上尾部倒排，或者偏移在 `buf_b` 之后，确保 `buf_b` 与激活常数表地址绝不重叠，且全量满足 `(8 + aux) * mn + 8 * n <= MAX_ONCHIP_BYTES`（单核片上缓冲上限）。

## 4. 改法二：Host 侧 `workspace` 预算一致性怎么证明（最容易推反的坑）

这类算子通常分两个对外 API：

1. **查询接口（Query）**：`GetWorkspaceSize(...)`，告诉框架需要分配多少字节 `workspace`。
2. **执行接口（Exec）**：`Backward(...)`，按真实参数计算并执行。

### 4.1 先搞清 `checkSplitM` 的真实含义

很多时候直觉会误以为「内存不够就 split，split 就需要更多 workspace」。但对 `grad_bias`（按行沿 `M` 归约成 `[1, N]`）恰恰相反：

- **能放下一整行 `N`（`checkSplitM == true`）**：片上容得下完整宽度 `N`，因此把任务**沿 `M` 维切分到多核**。每个核算出局部 `[1, N]` 的偏置梯度，需要一块 **`workspace` 来做跨核归约**（`workspace > 0`）。
- **单行 `N` 太大放不下（`checkSplitM == false`）**：片上连一整行都放不下，只能改为**沿 `N` 维切分**。每个核独占互不重叠的列区间，各自算完直接写回输出，**不需要跨核归约**（`workspace == 0`）。

判定条件写成数学公式就是：

```text
onchip_need = (8 + aux) * n_bytes_align
checkSplitM = (onchip_need <= onchip_capacity)
```

从这个公式可以严格推出单调性：

- **`aux` 越小** → `onchip_need` 越小 → **越容易满足 `onchip_need <= onchip_capacity`** → **越倾向 `splitM`（越可能申请非零 `workspace`）**。
- **`aux` 越大** → `onchip_need` 越大 → **越不容易 `splitM`** → 越可能返回 `workspace = 0`。

### 4.2 Query 与 Exec 的取值与安全不等式

- **Exec 路径**知道完整的 `activation_mode` 和 `has_bias`：
  - `aux_exec = (mode == SILU ? 2 : 3) + (has_bias ? 1 : 0)`
  - 其中基础项是激活常数表占用块数（SwiGLU 为 2 块，GeGLU / ClampedSwiGLU 为 3 块）；`+1` 对应仅在 `has_bias` 时新增的 `buf_b`。
  - Host 侧总片上预算恒等式（`has_bias == true`）：
    `(8 + aux_exec) * mn + 8 * n = (8 * mn + 8 * n)[Ping-Pong 区] + 1 * mn[buf_b] + (2~3) * mn[激活表]`，与 Device 侧实际切分逐字节相等。
- **Query 路径**若接口拿不到 `activation_mode`（及 `has_bias`），需要选一个保守常量 `aux_query`：
  - 要保证**绝不少报 workspace**（即每当 Exec 进 `splitM` 需要 workspace 时，Query 必定也进 `splitM` 并报出足够大的 workspace），必须满足：
    **`aux_query <= aux_exec`**（对所有需要 workspace 的 Exec 路径成立）！
  - 在 `has_bias == true` 时，`aux_exec` 取值为 `3`（SILU）或 `4`（非 SILU），下界为 **`3`**，因此 `aux_query = 3 <= aux_exec` 恒成立：Query 永远至少和 Exec 一样倾向 `splitM`，只可能多报（安全无害），绝不会少报。

### 4.3 回看代码时务必额外核对的边界：`!has_bias && mode == SILU`

注意 `aux_exec` 的全部 4 种取值：

| `mode` | `has_bias` | `aux_exec` | 与 `aux_query = 3` 比较 | 安全性结论 |
|---|---|---|---|---|
| `SILU` | `true` | `3` | `3 <= 3` | 安全（精确匹配） |
| 非 `SILU` | `true` | `4` | `3 <= 4` | 安全（Query 更保守，只可能多报） |
| 非 `SILU` | `false` | `3` | `3 <= 3` | 安全 |
| **`SILU`** | **`false`** | **`2`** | **`3 > 2`** | **〔待核实〕仅当 `!has_bias` 路径完全无需 workspace 且不触发 workspace 校验时安全** |

回看红区源码时，只需花 10 秒核对执行入口的 workspace 硬校验行（如 `has_bias == false` 时是否跳过 workspace 校验且不使用 workspace）：

- 如果 `!has_bias` 完全不用也不校验 workspace，那么 `aux_query = 3` 逻辑 100% 闭环；
- 如果 `!has_bias` 在 `splitM` 下也会校验或使用 workspace，则在 `onchip_capacity / 11 < n_bytes_align <= onchip_capacity / 10` 区间会漏报，需要把 `aux_query` 保留为 `2`。

## 5. 改法三：搬运宽度 `n0` 从 64 B 提至 128 B 的对齐优化

新架构取消了非配表 `tiling` 指令单次连续宽度 `n0 <= 64 B` 的旧限制，并将指令打满吞吐的对齐粒度从 **64 B** 提升到 **128 B**。

- **改动极小但必须做架构门控**：仅在架构号 `> 600` 时将搬运宽度宏（例如 `ONE_LINE`）从 `64` 提为 `128`，旧架构保持 `64` 不变；主要作用于低精度加载并转 FP32 的「共享 SRAM → 单核片上缓冲」搬运路径（FP16→FP32、BF16→FP32），而原生 FP32 走普通异步拷贝不受影响。
- **为什么实测端到端变化不明显**：在 39 条大 shape 基准用例（约 763–1855 μs）上交错实测，0/39 回退、整体持平。原因是该算子的端到端时间以向量激活与乘加计算（Compute）为主，搬运（Tiling）指令级提速被计算段掩盖，属于典型的**非瓶颈段指令对齐适配**；而小功能用例（2–17 μs）本身受启动与噪声主导，必须在大 shape 上交错采样才能避免误判。

## 6. 迁移到 NVIDIA CUDA：哪些思维可以直接复用

这一套在显式片上缓存 DSA 上踩过的坑与解法，迁移到 NVIDIA GPU（A100 / H100 / B200）时几乎 1:1 对应：

| 本案例工程要点 | NVIDIA CUDA 对应机制与坑点 |
|---|---|
| `sumpool` 的 `dst/src` 不重叠契约（静态 UB 但单代卡碰巧对） | CUDA Shared Memory 块内归约漏掉 `__syncthreads()` 或依赖隐式 Warp 同步（`__syncwarp()`）：旧架构或小块可能碰巧算对，换 SM 架构或开编译器优化即静默错值 |
| Ping-Pong 双缓冲 + 复用已消费槽位 + 返回结果指针 | CUDA Kernel 内按生命周期复用同一块 `extern __shared__` 内存（例如 `grad_output` 消费完后复用为 block reduce scratch），用 `union` 或显式偏移并配齐 `__syncthreads()` |
| Host 侧 `GetWorkspaceSize` 与 `Launch` 的单调性证明 | PyTorch / cuBLAS / CUTLASS 中 `get_workspace_size` 与实际 kernel dispatch（如 Split-K vs 非 Split-K）条件必须同向保守，严禁查询走非 Split 报 0 而执行走 Split 越界 |
| `n0` 从 64 B 对齐提至 128 B 提升搬运吞吐 | CUDA 全局内存合并访问与向量化加载（`float4` 128-bit 对齐）、`cp.async` 16 B 对齐、Hopper/Blackwell TMA 的 16 B 地址与 128 B Swizzle 对齐要求 |
| 瓶颈判别（为何搬运翻倍但端到端持平） | 用 `ncu` 看 Roofline 与 Stall 分布：当算子本身处于 Compute-Bound 或被激活计算主导时，单改搬运粒度收益会被隐藏，需先确认瓶颈再投入优化 |

## 7. 回看代码自检清单

下次打开源码复盘时，可以按下面 5 步快速过一遍：

1. 追一遍 `recursiveSumpool` 的 `m = 1`、`m = 32`、`m = 33`、`m = 64`、`m = 1025` 五个输入，手算每轮 `repeat_s`、`remain_s`、`cur_src`、`cur_dst` 和最终返回指针。
2. 对照宿主侧实现里的片上需求计算（`onchip_need`）、`checkSplitM` 以及执行侧 workspace 硬校验，亲自确认 `!has_bias && mode == SILU` 是否真的无需 workspace。
3. 在 `biasActivationGluBackwardImpl` 里把 `pingpong` 区、`buf_b`（`reduce_aux_buf`）和尾部激活常数表的首尾字节偏移全部写到纸上，验证三段区间两两不交且总和 `<= MAX_ONCHIP_BYTES`（单核片上缓冲上限）。
4. 检查 `ONE_LINE`（64 vs 128）是否只影响了支持 128 B 的搬运路径，有没有顺带改变尾块判断或普通搬运指令的对齐假设。
5. 思考一个延伸问题：如果在 CUDA 上写同一个 `bias_activation_glu_backward`（输入 `[M, N]`），`N` 很大 vs `N` 很小时，你会怎么设计 `blockDim`、Shared Memory 复用和跨 Block 归约（`atomicAdd` vs 两阶段 Split-M Workspace）？
