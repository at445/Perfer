# OS compute input/writeback 报价偏差分析（待决策）

> 状态：**分析完成，未改动**。这是一份给你决策的依据文档，不是结论。
> 日期：2026-12-01。作者：calibration 深挖（host_issue PR #29 之后的后续）。

## TL;DR

对 Gemmini RTL 的逐条测量发现，OS compute 的两个报价组件都**系统性低估**，
且 `skewWindow = m+k-1` 的公式形态本身是错的。当前的 total-cycles 校准
（a1..a5 全在 ±3% 内）是靠 **per-case prior 硬补 + 一处 k 不一致的巧合**撑住
的。是否要改公式、重做全部校准，是个方向性决策，需要你拍板。

## 实测数据（RTL，Verilator GemminiRocketConfig，fence 隔离 + 同上下文对照）

### 1. input+stream 与 m/n/k 都无关（颠覆 skewWindow）

`compute_accumulated`（无写回，garbage 目标），同上下文重复测量：

| k (A_cols) | input+stream | skewWindow=m+k-1 |
|---|---|---|
| 16 | 46 | 31 |
| 12 | 46 | 27 |
| 8 | 48 | 23 |
| 4 | 48 | 19 |
| 2 | 49 | 17 |
| 1 | 49 | 16 |

| m (A_rows) | n (BD_rows) | input+stream |
|---|---|---|
| 16 | 16 | 47 |
| 8 | 16 | 48 |
| 4 | 16 | 48 |
| 16 | 8 | 49 |

**结论：input+stream 是 16×16 OS 阵列的固有常数 ≈ 47，与 m/n/k 全部无关。**
这是 systolic 阵列 fill+drain 的固定开销——把数据流建立起来再排空，和 tile
多大没关系。`skewWindow = m+k-1`（随 k 线性）在物理上是错的。

### 2. writeback 真实成本 ≈ 50，不是 19

同上下文对照（A=B=identity，DIM=16）：

| 测量 | RTL |
|---|---|
| c_nowb（compute_accumulated，无写回） | 46 |
| c_wb（compute_preloaded，含写回） | 96 |
| **writeback = c_wb − c_nowb** | **50** |

Perfer 报价 `max(n,bound) + acc_read_scale(2) + acc_read_act(1) = 19`。
**低估 ~31**。源码侧的原因（GemminiConfigs/Configs.scala）：
- `acc_scale_latency = 4`（AccumulatorScale 是 `Pipe(out, 4)`，int→浮点乘→转回，
  真浮点运算），Perfer 用 `acc_read_scale=2`；
- `acc_latency = 2`（acc 写路径 2 级流水）、`mesh_output_delay = 1`、activation
  查表——Perfer 全部没建模，压进了那两个小常数。

### 3. a1 的 k 不一致（重要，且是"compute 精确"的真相）

- a1 IR：`k = 32`（注释说 A/B 是 16×32 / 32×16，skewWindow = 16+32−1 = 47）。
- a1 探针：`A[DIM][DIM]`，`compute_preloaded` 是 16×16×16，**k = 16**。

Gemmini 单次 compute 的 k 上限是 `block_size = meshRows × tileRows = 16`，所以
**k=32 的单 compute 在硬件上根本不存在**（要拆成两次 k=16）。a1 的
"compute 零校准精确（66=66）"实际是：IR 的 k=32（skewWindow=47）**碰巧**撞上
了 k=16 的阵列固有地板（~47）。**这是 bug 掩盖 bug 的巧合，不是模型准。**

## 为什么 total 还是对的（以及为什么这是个隐患）

total_cycles 是端到端标量，DMA/store 的长串行段主导了关键路径，compute 的报价
误差被流水掩盖了一部分，剩下的被 per-case prior（extra_fill=30 / extra_writeback=18 /
extra_preload=32）硬补。所以 total 在 ±3% 内，但：

- **per-op 的 start/done、array occupancy 是失真的**（报价分解不对）；
- prior 数值的**物理含义是错的**（extra_fill=30 名义是"发射开销"，实际是
  "input 公式低估 + writeback 低估"的混合）；
- 换 workload（不同 k、更多 compute、更深 overlap）时，错误公式+凑巧校准会失稳。

## 修正选项（请你决策）

### 选项 A：改物理公式 + 重做全部校准（彻底，工作量大）

1. input 公式：`max(m+k-1, bound)` → 阵列固有地板，约 `m + n + mesh_depth`
   （与 k 无关），mesh_depth 作为 array 配置项（Gemmini: ~14）。
2. writeback：补 `mesh_output_delay` + `acc_latency` + 真实 `acc_scale_latency(4)`，
   或直接把 writeback 地板提到 ~50。
3. a1 IR：k=32 → k=16（匹配 Gemmini 单 compute 粒度）。
4. 重跑全部 anchor，重新标定 prior（extra_* 含义回归本真）。

风险：推翻现有 a1-a5 的 prior 数值；可能暴露 a2/a3/a4 之前被巧合掩盖的新偏差；
是一个大 PR。

### 选项 B：保持错误公式 + per-case 校准（务实，现状）

承认 input/writeback 公式是"一阶近似"，用 per-case prior 吸收误差。文档里写清
这是已知限制。优点是不动现有成果；缺点是 prior 物理含义继续错误，per-op 分解
继续失真，可推广性差。

### 选项 C：先修 k 不一致 + writeback 地板（折中）

只改两处**明确无争议**的：a1 IR 的 k 改 16（修 bug），writeback 报价补源码可证
的固定流水（mesh_output_delay + acc_latency + scale_latency=4）。input 的
skewWindow 公式暂不动（它的"常数地板"结论需要更多 m/n 数据坐实再改）。
校准重新标定。

## 建议

倾向 **C 先落地**（k 修正是纯 bug 修复；writeback 地板有源码直接证据），把
skewWindow 公式修正（选项 A 的第 1 条）留到收集更多 m/n/k 数据后单独做——因为
"input+stream 与 k 无关"目前只有 16×16 单一阵列的数据，换 m/n 是否仍是同一常数
还没验证（mfill 探针的 m/n 扫描因 PE 状态残留有噪声，需重测）。

## 附：原始探针

本次测量用的探针（fence 隔离 + 同上下文对照）在 chipyard
`gemmini-rocc-tests/bareMetalC/`（wb2.c / konly2.c / mfill.c / a1sep.c）。关键
可信锚点：**c_nowb=46, c_wb=96, writeback=50**（a1sep.c，同上下文，功能 PASS）。
