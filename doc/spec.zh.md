# perf Dialect 核心语义规范

本文档定义 `perf` dialect：IR 语义、验证规则、硬件配置模型、成本模型契约、仿真器执行语义。

全文约定：

- **必须（must）** 表示规范性要求，违反即为实现缺陷；**可（may）** 表示允许但不要求。
- IR 片段使用 dialect 的真实语法。属性参数内的名字（space 名、resource kind）是字符串，必须加引号。
- 单位：时间用 cycle，容量用 SRAM 行数，带宽用 bytes/cycle。

---

## 1. 概念与指导原则

### 1.1 指导原则

IR 的正确性只依赖偏序（partial order）；性能依赖调度（schedule）。调度可以替换而不需要重新生成 IR。

这条原则组织全文：第 2 章定义表达偏序的 IR，第 4 章定义验证它的规则，第 5 章定义如何在其上推导性能。

### 1.2 偏序

偏序 `≺` 由两类 SSA 边构成：普通数据值上的 use-def 边，以及 token 值上的 use-def 边。

$$
\prec = \text{transitive closure}(\text{SSA use-def} \cup \text{token use-def})
$$

只有在偏序下不可比（incomparable）的 op 才可以并行执行。若偏序退化为全序，则没有任何并行性可挖掘。

### 1.3 Token

`!perf.token` 承载 happens-before 关系，只表达真实的数据与内存依赖：

- 对不可变 tensor 和 scalar 的依赖用 SSA use-def 表达，不需要 token；
- 对可变 memref 和 bank 的 RAW、WAR、WAW 依赖必须用 token 补全；
- token 不表达调度偏好（比如"我想让它先跑"）；
- token 不表达资源争用顺序。资源顺序属于调度。

### 1.4 调度

调度是单一资源上各 op 的全序，由 `perf.schedule` 标注给出。它不是 token 语义的一部分，可以替换而不影响 IR 正确性。

当 module 不带 `perf.schedule` 时，`in_order` 资源上的默认调度取块内程序文本顺序。这个默认是规范的一部分：verifier 对未标注输入按此规则构造调度；编译器若需要任何非程序顺序，必须用 `perf.schedule` 显式声明。默认规则只决定同一资源内的相对顺序，不产生跨资源的 happens-before。

### 1.5 资源

资源是有能力随时间服务请求的对象。分三类：


| 类别      | 实例                  | 可被 IR placement 引用 | 作用                                |
| --------- | --------------------- | ---------------------- | ----------------------------------- |
| Executor  | DMA 通道、阵列        | 是                     | 在时间线上执行 op                   |
| Link      | DRAM bus、共享写端口  | 否                     | 只出现在成本模型的 demand 里        |
| Bank port | 每个 bank 的读/写端口 | 否                     | 引擎根据 memspace 声明创建的 ledger |

Placement 是 op 的属性，声明它绑定到哪个资源实例，写作 `#perf.res<kind, index>`。

资源之间的互斥通过成本模型的 phase 链和 demand 落在资源 ledger 上的方式表达（见 6.6），绝不用“槽位数”表达。

### 1.6 存储的双重语义

每个 memory space 同时承载空间和时间两种语义：

- **空间（容量与地址）。** 一个 buffer 占据本地行地址区间 `[base_row, base_row + rows)`。bank 归属通过配置中声明的映射从行地址推导，默认 `bank(row) = row / rows_per_bank`，所以一个逻辑 buffer 可能横跨多个 bank。容量是合法性问题，由 R5 按 bank 峰值检查，绝不进入仿真器的周期核算。
- **时间（端口争用）。** 每个访问沿其地址区间展开为对一个或多个 bank 的读/写行请求。映射到同一 bank 且同方向的并发请求按配置中声明的优先级仲裁；失败者被推迟，由此产生的 stall 由引擎归因到争用点（见 6.6）。

### 1.7 硬件配置的角色

硬件配置描述目标 NPU 的结构参数与校准修正。它不参与 IR 语义正确性，但决定性能预测中的数字：

- verifier 用它检查合法性（R1 连通性、R5 容量）；
- 成本模型用它计算每个 op 的 Quote；
- 仿真器用它推导资源时间线。

同一份 IR 对不同配置运行，语义不变、性能预测不同。verifier 和仿真器必须共享同一份配置，绝不允许在不同硬件假设下各自工作。

---

## 2. IR 语义

### 2.1 通用契约

带副作用的 op 遵守统一契约：

- 消费 0..N 个 `!perf.token`，token 依赖写在中括号内；
- 恰好产生一个完成 token；
- 携带 placement 属性 `resource = #perf.res<kind, index>`；
- 显式区分读、写 memref operand。

完成采用单 token 模型：一个 token 表示本 op 对每个相关内存的所有访问都已完成。这是保守模型。

### 2.2 `perf.alloc`

产生一个 root buffer，是别名分析（第 3 章）的根：

```mlir
%buf = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
```

`#perf.space<name, base_row, rows>` 声明 buffer 在名为 `name` 的 space 内占据本地行地址区间 `[base_row, base_row + rows)`。shape 和元素类型由 memref 类型携带，不作为属性重复声明。bank 不属于类型；bank 归属通过配置的 bank 映射从行地址推导。

verifier 检查两件事：`rows` 是否等于 memref shape × 元素宽度 ÷ 配置的 `row_width_bytes`（向上取整），以及区间是否超出该 space 的容量。

只接受静态行地址区间，即 `base_row` 和 `rows` 都是常量，这样 bank 归属可静态判定。

### 2.3 `perf.dma_load` 与 `perf.dma_store`

显式传输，方向由 op 名区分：

```mlir
%la = perf.dma_load %A, %spad_a [%free] {
  bytes = 512,
  resource = #perf.res<"dma_read", 0>
} : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

%st = perf.dma_store %acc_c, %C [%c0] {
  bytes = 1024,
  resource = #perf.res<"dma_write", 0>
} : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token
```

要求：

- `dma_load` 的 `dst` 必须是带 `#perf.space` 的片上 memref，`dma_store` 的 `src` 必须是片上 memref；
- `bytes` 喂给成本模型和校验，必须等于 memref shape × 元素宽度；
- 建模 burst、bank、strided 访问所需的 layout 信息从 memref 类型取；
- 传输是双侧的：`dma_load` 同时产生外部总线读 demand 和片上 bank 写 demand，`dma_store` 同时产生片上 bank 读 demand 和外部总线写 demand。两侧是并行瓶颈，绝不能串行相加（见 6.7）。

### 2.4 `perf.matmul`

把一条脉动阵列"指令对"融合成单个 op：preload 相位（把 B/D 灌进 PE 的权重/累加器槽），随后 compute 相位（让 A 流过驻留的权重，在 PE 寄存器里累加），以及可选的 writeback 相位（把 PE 寄存器 drain 到 SRAM）。本 op 取代旧的 `array_init` + `compute` 二元组——preload 和 compute 是一次阵列占用的两个相位，不是两次占用。

```mlir
// 完整形态：bias preload，写回 acc。
%c0 = perf.matmul %spad_a, %spad_b, %acc_d, %acc_c [%la, %lb, %ld] {
  m = 16, n = 16, k = 16,
  accumulate = "fresh",       // COMPUTE_AND_FLIP: acc 从 D 起步
  preload = "bias",           // D 从 SRAM 流入
  writeback = true,
  activation = "none",        // 输出变换模式: none/relu/igelu/softmax
  scale = 1.0,                 // scale 因子 (accType -> inputType)
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 32, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token

// zeros preload、不写回（K 链的中间切片）。
%c1 = perf.matmul %spad_a, %spad_b, %acc_c [%la, %lb, %c0] {
  m = 16, n = 16, k = 16,
  accumulate = "continue",    // COMPUTE_AND_STAY: 保留驻留的 acc
  preload = "zeros",          // 无 D operand，zeros 由硬件合成
  writeback = false,
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token
```

属性：

- `m`、`n`、`k`：本指令的真实执行粒度，三者都必须为正。在 per-instruction 目标（`k_mode = "per_instr"`）上，`k` 不得超过阵列的 `block_k`（= mesh_rows × tile_rows）；更大的逻辑 K 由编译器拆成一串 `matmul` K 链，仿真器绝不拆分。
- `accumulate`：`"fresh"`（驻留累加器由 preload 的 D 源播种）或 `"continue"`（驻留累加器沿 token 链继承自上一个 matmul）。
- `preload`：`"zeros"`（D 由硬件合成，不读 SRAM）或 `"bias"`（D operand 从 SRAM 流入，产生一次 bank 读）。
- `writeback`：本指令是否包含最终结果写回相位（PE 寄存器 → SRAM）。
- `activation`：可选，输出变换模式，`"none"`（默认）| `"relu"` | `"igelu"` | `"softmax"`。仅在 `writeback = true` 时生效；`relu` 是组合逻辑，`igelu`/`softmax` 是定点多项式/移位逼近的非线性电路（FFU），它们的延迟不同，由 target 参数 `activation_latency` 给出。
- `scale`：可选，accType → inputType 的缩放因子，默认 1.0。仅在 `writeback = true` 时生效。
- `dataflow`：可选。省略时取配置的固定 dataflow；显式给出时，值必须是配置的 `supported_dataflows` 之一。

operand：`A` 和 `B` 来自 spad space；`C` 结果来自 acc space。可选的 `D` operand（bias/preload 源）可来自任意已声明的 memory space——Gemmini 的 `preload(D, C)` 从 spad 读 int8 bias tile，而经典的部分和 preload 从 acc 读。bank 归属由 D 自己的 `#perf.space` 行区间推导，demand 按其 space 的几何生成。无 D operand 的形态（`preload = "zeros"`）不声明对 D 的 Read effect，也不产生 RAW 边。

执行语义：驻留的 PE 累加器先由 preload 相位播种（`zeros`，或 `preload = "bias"` 且 `accumulate = "fresh"` 时的 D operand），随后 compute 相位累加 `PE += A × B`。当 `accumulate = "continue"` 时，驻留累加器是 token 链上上一个 `matmul` 的结果，其来源必须可追溯（规则 R6）。

由此得到 C 的 SRAM 流量规则：**C 只被 bias preload 的 D operand 读、只被 writeback 写**。除 D operand 外，matmul 绝不产生对 C bank 的读。这是结构性事实，不是由属性驱动的特例。

writeback 的物理构成（发现二的收尾）：acc 值从 PE 流出后，要经过一条固定的处理流水——activation（FFU 定点逼近或 RELU 组合逻辑）→ scale（浮点缩放）→ clip（accType → inputType）→ acc SRAM 写路径。这些段不占资源、不产 token、没有独立生命周期，只是 acc 读出数据通路上的固有延迟。因此 writeback 相位的时间窗口为：

```
max(n, bound) + acc_scale_latency + activation_latency + acc_latency + mesh_output_delay
```

其中 `max(n, bound)` 是 n 行流出本身的下界，`acc_scale_latency`、`activation_latency`、`acc_latency`、`mesh_output_delay` 都是 target 的命名参数。activation 不作为独立 op 存在——它是 writeback 数据通路内的属性，不是一个可被 IR placement 引用、可被 demand 占用的资源。

A、B 的输入访问绑定到阵列输入窗口，D preload 绑定到 preload 窗口，C writeback 绑定到 writeback 窗口；三者都以 SRAM 行请求粒度表达（见 6.1）。

指令粒度是编译器的责任：仿真器绝不把 `k = 1024` 拆成 64 个 `k = block_k`。若目标 ISA 的指令粒度是 `block_k`，编译器必须发出那么多个 matmul。

### 2.5 `perf.token.init`

产生一个初始 token，无 operand。本 op 和 loop 携带的 token 不得被 DCE 删除。

---

## 3. 别名模型

### 3.1 Root Buffer 与 View

- **root buffer** 由 `perf.alloc` 产生，携带具体 memory space、行地址区间、alloc 位置。
- **view** 由 `memref.subview`、`reinterpret_cast` 等产生。它必须可静态追溯到唯一 root，且产生静态字节区间，再由配置的行宽换算成行区间。

硬约束：root 绝不合并；view 必须可追溯到唯一 root；当 root 或区间无法静态确定时，verifier 拒绝该程序。

### 3.2 冲突判定

给定两个访问 `u`、`v`：

```text
conflict(u, v) ⟺ root_u == root_v ∧ [a_u, b_u) ∩ [a_v, b_v) ≠ ∅
```

不同 root 绝不冲突；同一 root 内，判定退化为区间相交。

### 3.3 Bank 争用是独立维度

两个访问恰好当它们的行地址区间经配置映射后都覆盖 bank `b` 且方向一致，或该 bank 单端口（方向任意）时，才争用 bank `b`。

不同 root 的 buffer 完全可能映射到同一 bank。这不是冲突，因为它们之间没有数据依赖；这是性能维度上的争用，由引擎仲裁解决（见 6.6）。

### 3.4 与通用 MLIR pass 的对齐

顺序的真相是：不可变值用 SSA use-def，可变内存用 token。MemoryEffects 存在只是为了防止通用 pass 错误处理带副作用的 op，它们不是顺序真相。

因此携带 token 的 op 必须：

- 声明正确的读、写 MemoryEffects；
- 不被通用 canonicalize、CSE、DCE、LICM 按文本顺序或 effect 顺序重排；
- 只被本 dialect 自己的调度 pass 重排，且重排必须遵守偏序。

---

## 4. 验证规则

以下规则中，偏序 `≺` 是 SSA use-def 与 token use-def 的传递闭包（见 1.2）。

### R1 可达性

对每个 op，其每个 memref operand 所在的 memory space 必须落在该 op placement 资源的连通范围内。bank 从地址推导，不参与连通性判定。

### R2 无环

token 偏序必须无环，包括 `iter_args` 的携带边。

### R3 调度合法性

每个资源上的调度必须是偏序 `≺` 的线性扩张。无 `perf.schedule` 标注时，调度取 1.4 的默认规则；有标注时取标注。

违反会表现为 replay 死锁：按 6.5 的就绪条件，队首 op 等待一个前驱完成，而该前驱因不在队首永远无法发射。R3 把这类运行时挂死变成编译期拒绝。

本规则只约束有写参与的冲突。纯读冲突不携带数据依赖，其顺序纯属性能维度，留给调度作为搜索空间。端口和 bank 争用由引擎按优先级仲裁，同属该维度。

### R4 写冲突

若两个访问冲突（见 3.2）、至少一个是写、且在偏序下不可比，则拒绝该程序。

### R5 容量（按 bank 峰值）

两个 buffer 是否可同时存活，由偏序决定，与文本顺序无关。R5 必须对偏序的每一个合法线性扩张保守成立：偏序越松，可能同时存活的集合越大，检查越保守。

检查步骤：

1. 从偏序推导任意时刻可能存活的 buffer 集合的上界（最大反链，或区间重叠形式化）；
2. 把每个存活 buffer 按其行地址区间和配置的 bank 映射投影到逐 bank 行占用；
3. 对每个 memory 实例的**每个 bank** 验证：存活集合映射到该 bank 的行数之和不超过 `rows_per_bank`。

只检查 space 总容量是不够的。当总量放得下但某个 bank 的峰值放不下时，分 bank 的 scratchpad 无法实现该 buffer 方案。

### R6 阵列状态溯源

每个 `perf.matmul` 的驻留 PE 累加器状态必须有来源：

- `accumulate = "fresh"` 时，来源是它自己的 preload 相位（D operand 或合成的 zeros），自包含，永远合法；
- `accumulate = "continue"` 时，沿 token 链回溯必须到达同一阵列资源上的另一个 `perf.matmul`。不允许在来源未知的阵列寄存器状态上累加。

此外，`accumulate = "fresh"` 的 matmul 会覆写 PE 寄存器，因此同阵列上与之偏序不可比的任何其他 matmul 都构成 WAR 违例：对方的 writeback 尚未完成，preload 就冲掉了驻留状态。这一静态检查在 straight-line IR 下是精确的；对 `scf.for` 的 `iter_args` 携带边（K 链跨迭代回溯）的覆盖依赖动态 token 分析与稳态快进，作为专项后续完成。

### 规则与调度

R1、R2、R4、R5 只依赖偏序。替换 `perf.schedule` 不需要重新验证这四条，只需验证新调度仍是合法的线性扩张（R3）。

---

## 5. 硬件配置

### 5.1 硬件描述

配置只描述结构，不提供完整周期公式。它由一份 `perf.target_def`（`#perf.target`）承载，内含物理结构参数与校准修正两部分，全部内联——`memory_spaces`、`executors`、`links`、`prior` 并列在同一个 attr 里。

```mlir
perf.target_def @systolic_npu_v1 #perf.target<
  version = 4,
  target_name = "test_npu",
  frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<
      name = "spad",
      capacity_kib = 256, banks = 4,
      read_ports = 4, write_ports = 4,
      port_width_bytes = 16, row_width_bytes = 16, interleave = "low"
    >,
    #perf.sram<
      name = "acc",
      capacity_kib = 64, banks = 4,
      read_ports = 1, write_ports = 1,
      port_width_bytes = 64, row_width_bytes = 64, interleave = "low"
    >
  ],
  executors = [
    #perf.executor<
      kind = "array", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.array<
        topology = "systolic",
        mesh_rows = 16, mesh_cols = 16,
        tile_rows = 1, tile_cols = 1,
        pe_latency_cycles = 1,
        input_skew = true,
        inter_tile_pipelined = true,
        acc_scale_latency = 4,
        activation_latency = 1,
        acc_latency = 2,
        mesh_output_delay = 1
      >
    >,
    #perf.executor<
      kind = "dma_read", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 20,
        max_outstanding = 8, bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 20,
        max_outstanding = 8, bytes_per_burst = 64
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_bus", count = 1, bytes_per_cycle = 16>
  ],
  prior = #perf.calibration<
    extra_fill_cycles = 0,
    extra_drain_cycles = 0,
    extra_preload_cycles = 0,
    extra_writeback_cycles = 0,
    host_issue_cycles = 0
  >
>
```

说明：writeback 的四个物理延迟参数（`acc_scale_latency`、`activation_latency`、`acc_latency`、`mesh_output_delay`）是目标态命名。当前 fixture 仍以 `acc_read_scale_cycles`、`acc_read_act_cycles` 两个小常数近似它们，二者不等价——spec 以这四个命名参数为准。

### 5.2 派生契约

- executor、link、bank port 的词表不是手写，而是从目标定义（`#perf.target`，单层、内联 `executors`/`links`/`memory_spaces`/`prior`）派生。程序 IR 只引用 `#perf.res<kind, index>`。


- 同一份目标定义必须能确定唯一的一组资源及其参数——memory space 几何、link 带宽、executor 的展开与命名、两类 per-family config。配置必须只有一份；verifier 和仿真器绝不允许在不同硬件假设下各自工作。


- bank port 同理：每个 bank 的读、写端口各是一个可被仿真器建模**仲裁单元**，但不可作为 perf dialect IR中placement的引用，引用只能是offset + size的方式。比如：#perf.space<"spad", 0, 16>。
- 阵列本身也必须视为**两个独立的仲裁单元**，而不是一个。脉动阵列的占用按方向拆分：**fill** 通道（preload 的 B/D 流和 compute 的 A 流进入阵列）和 **drain** 通道（writeback 流离开阵列、朝向累加器）占用阵列的方向相反，彼此不互斥。互斥只在同一通道内成立：两个 matmul 不可同时占用 `fill`，但一个 matmul 的 writeback drain 可以与下一个 matmul 的 preload fill 重叠。正是这个拆分使指令流水重叠成为仲裁的自然涌现结果，而不是手工编码的修正项。

## 6. 仿真模型

### 6.1 申报-结算（demand-ledger）模型

仿真器只做一件事：**把所有 op 的 demand 按 token 就绪时间挂上时间线，让仲裁逐拍进行**。重叠是仲裁的涌现结果，不是特例。

- 成本模型是纯函数 `(op, target) -> Quote`，不含队列状态、不含仲裁知识；每个报出的周期数都是无争用的名义（nominal）值。
- demand 是成本模型交出的不可变数据；如何落在资源时间线上是资源自身的仲裁属性，与成本模型无关。

### 6.2 两种结算模式


| 结算模式 | 时机                       | 适用资源                                 | 语义                   |
| -------- | -------------------------- | ---------------------------------------- | ---------------------- |
| 队列独占 | 申报时结算，整段独占       | DMA 通道（`max_outstanding` 个并发槽位） | 先到先得，整段互斥     |
| 逐拍仲裁 | 申报时挂起，时间线逐拍结算 | bank port、`dram_bus`                    | 按优先级逐拍抢占式仲裁 |

占用以**被授予的片段**记录——被抢占的请求其占用被切分，绝不记成一个会高估周期的整段区间。

### 6.3 逐相位交错申报

仿真器按相位粒度交错推进：op 就绪 → 申报其首个相位；相位完成 → 申报下一个；末相位完成 → 标记 op 完成并唤醒后继。

申报不变式：相位的 `window_start` 绝不早于申报时刻；时间线绝不回写已结算历史（无回滚、无失效、无版本化）。

`actual_start = max(window_start, 队头服务时刻)`；排队等待不占用资源，从 `actual_start` 起才记账。

### 6.4 精确快进

`k = min(每个赢家的剩余 span, 距下一事件的拍数)`；窗口内赢家恒定，因此一次授予 k 拍等价于逐拍授予 k 拍。

### 6.5 就绪与调度

仿真器重放编译器给出的顺序，不引入自己的动态调度。无 `perf.schedule` 标注时，同一 in_order 资源上的 op 按块内程序文本顺序重放（1.4 的默认规则）；有标注时按标注（R3 已保证其为偏序的线性扩张）。

一个 op 就绪当且仅当：其全部 token 前驱已完成，且它位于所在资源队列的队首。就绪条件违反会导致 replay 死锁（见 R3）。

### 6.6 仲裁优先级

按 (优先级组, 申报序号) 判定，组小者优先；同组按申报序号。role 分组：`execute`(0) > `dma_load`/`dma_store`(1) > `zero_writer`(2)。

### 6.7 双侧传输

`dma_load`/`dma_store` 是双侧传输：总线侧与 bank 侧是并行瓶颈，分别作为逐拍仲裁的 demand 落在各自资源上争用，绝不串行相加。窗口取 `max(总线侧, bank 侧)`。

---

## 7. 验收标准

验收分三层：

1. **逐模块误差。** 对 DMA、阵列、bank 仲裁、气泡、writeback 分别与参考实现对比，而不是只比总周期数。
2. **声明覆盖范围内的误差。** 在声明的工作负载、dataflow、阵列规模、tile 规模范围内报告平均与最大误差。
3. **排序置信度。** 只有当两个调度的预测差异超过校准不确定度时，才承诺排序可靠。

目标是关键场景误差不超过 10%，且必须连同覆盖范围一起声明。规范不要求任意两个调度都能一致排序。

---

## 8. 支持范围

### 8.1 IR

`perf.alloc`、`perf.token.init`、`perf.dma_load`、`perf.dma_store`、`perf.matmul`、`perf.fence`。

### 8.2 硬件

一个脉动阵列；固定 OS dataflow；分 bank 的 scratchpad 和累加器，带行地址区间、bank 映射、端口优先级仲裁；一条 DMA 读通道；一条 DMA 写通道；固定 DRAM 延迟与带宽。

### 8.3 仿真

单个完成 token；通过 phase 链和四种 demand 落地模式表达互斥；按相位粒度交错申报；`start`、`free_at`、`done` 时间戳；逐实例事件驱动 replay；bank 端口逐拍优先级仲裁，带精确快进。

---

## 9. Gemmini 相关性研究

### 9.1 各参考工具的角色


| 工具            | 用途                                   |
| --------------- | -------------------------------------- |
| Spike           | 仅功能正确性，绝不作性能参考           |
| Verilator / VCS | 主要的周期精确校准来源                 |
| FireSim         | 更大端到端工作负载的周期精确对比       |
| Genus / Innovus | 面积、频率、功耗数据；超出本仿真器范围 |

Gemmini 的存储契约、仲裁规则、compute 访问流生成记录在 `gemmini-target-profile.md`，对配置实例具有权威效力。

### 9.2 相关性闭环

1. 选一个 kernel，从 64×64×64 matmul 起步。
2. 用本编译器生成 IR 和调度，跑本仿真器，得 `C_sim`。
3. 在 Gemmini 上构造等价计算，跑 Verilator、VCS 或 FireSim，得 `C_rtl`。
4. 分别对比 DMA、阵列、bank 仲裁、气泡、writeback。
5. 修正 Quote 和配置。
6. 在声明的覆盖范围内报告误差。

构造等价计算有两条路。端到端路线让本编译器发出 Gemmini RoCC 代码，在周期精确仿真器下运行；最严格也最费工。手写路线写 Gemmini C 代码，其 tile、DMA、compute 顺序镜像本 IR 的调度，适合快速校准。

### 9.3 误差归因顺序

1. DMA 固定延迟与带宽。
2. SRAM 行请求流与 bank/端口仲裁，含同一 bank 上 A/B/C 优先级及 DMA 对阵列。
3. matmul preload（bias D）与 writeback 流的字节数与端口。
4. 阵列流与发射间隔，及 `first_mac`/`last_mac` 节奏。
5. Transposer 与 OS 行序修正。
6. 跨资源气泡。

---

## 10. 原生 MLIR 实现的理由


| 理由                      | 说明                                                       |
| ------------------------- | ---------------------------------------------------------- |
| 仿真器需要 IR 结构        | `scf.for`、`iter_args`、token、schedule 都是原生 MLIR 信息 |
| verifier 与仿真器共享分析 | 偏序、buffer 溯源、资源 placement 不必写两遍               |
| 调度是 IR 属性            | 自调优新调度留在单进程内                                   |
| LoopRegion 分析可复用     | 稳态快进依赖结构化循环信息                                 |
| 成本模型以接口挂接        | `CostModelInterface` 直接绑定 op 和目标后端                |
| 契约与代码生成共享        | 一次编译结果既能下推到真实硬件，也能喂给仿真器             |

由此得出的实现形态：事件驱动 replay 在不规则区域保语义，结构化分析在规则区域快进求速度，编译器、verifier、仿真器共享一份 IR 和一份硬件模型。

---

## 附录 A. 完整示例

### A.1 硬件配置（target.mlir）

```mlir
perf.target_def @systolic_npu_v1 #perf.target<
  version = 4,
  target_name = "systolic_npu_v1",
  frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<
      name = "spad",
      capacity_kib = 256, banks = 4,
      read_ports = 4, write_ports = 4,
      port_width_bytes = 16, row_width_bytes = 16, interleave = "low"
    >,
    #perf.sram<
      name = "acc",
      capacity_kib = 64, banks = 4,
      read_ports = 1, write_ports = 1,
      port_width_bytes = 64, row_width_bytes = 64, interleave = "low"
    >
  ],
  executors = [
    #perf.executor<
      kind = "array", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.array<
        topology = "systolic",
        mesh_rows = 16, mesh_cols = 16,
        tile_rows = 1, tile_cols = 1,
        pe_latency_cycles = 1,
        input_skew = true,
        inter_tile_pipelined = true,
        acc_scale_latency = 4,
        activation_latency = 1,
        acc_latency = 2,
        mesh_output_delay = 1
      >
    >,
    #perf.executor<
      kind = "dma_read", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 20,
        max_outstanding = 8, bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 20,
        max_outstanding = 8, bytes_per_burst = 64
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_bus", count = 1, bytes_per_cycle = 16>
  ]
>
```

### A.2 程序（input.mlir）

```mlir
module {

  func.func @matmul_impl(%A: memref<512xi8>, %B: memref<512xi8>, %C: memref<256xi32>) {
    %free = perf.token.init

    // buffers
    // rows = ceil(shape * elem_bytes / row_width); spad row_width = 16B, acc row_width = 64B
    %spad_a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %spad_b  = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %acc_c0  = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    // DMA load A and B into spad
    %la = perf.dma_load %A, %spad_a0 [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

    %lb = perf.dma_load %B, %spad_b [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    // matmul: zeros preload, writeback to acc. k = 16 = block_k (one
    // instruction-pair, accumulate fresh from zeros).
    %c0 = perf.matmul %spad_a0, %spad_b, %acc_c0 [%la, %lb] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<256xi8, #perf.space<"spad", 0, 16>>,
         memref<256xi8, #perf.space<"spad", 16, 16>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // store result
    %st0 = perf.dma_store %acc_c0, %C [%c0] {
      bytes = 1024,
      resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token

    perf.fence [%st0]
    return
  }
}
```
