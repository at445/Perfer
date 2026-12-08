# Perfer 性能仿真器架构

## 1. 定位与范围

```text
编译器生成的执行方案（MLIR perf dialect）+ 硬件配置（#perf.target）
→ 指令/事件级性能仿真
→ cycles、资源占用、停顿归因
```

当前支持：直线路径（`OpInstance = Operation *`）；executor op `perf.dma_load`/`perf.dma_store`/`perf.matmul`；program-order 默认 schedule + `perf.schedule` 注解；fifo/priority 两类资源仲裁；calibration 修正（host_issue/tlb/addr_setup/bias_pour）；per-op 起止、per-resource 占用、停顿归因。

明确不做：自动 tiling/mapping、schedule 搜索、多核、sparsity、详细 DRAM、PPA。

---

## 2. 总体架构

```mermaid
flowchart TB
    subgraph 输入
        IR[MLIR module: perf dialect]
        CFG[#perf.target / config.json]
    end

    subgraph 前端["前端：验证与索引"]
        Verify["perf.verify R1–R6"]
        View[ExecutionView]
        Deps[DependencyGraph]
        Sched[ScheduleView]
    end

    subgraph 报价["报价：纯函数，不感知争用"]
        CM[CostModel]
        DmaCM[DmaCostModel]
        SysCM[SystolicOsCostModel]
    end

    subgraph 回放["回放：引擎与资源仲裁"]
        Eng[PlaybackEngine]
        F[FifoLedger]
        P[PriorityLedger]
        B[OccupancyBook]
    end

    subgraph 输出
        SR[SimReport]
        Dump[dumpReport 文本]
    end

    IR --> Verify --> View
    View --> Deps & Sched
    CFG --> CM
    CFG --> F & P
    Deps & Sched --> Eng
    CM --> Eng
    F & P --> Eng
    F & P --> B
    Eng --> SR --> Dump
    CM -.派发.-> DmaCM & SysCM
```

数据流主线：**输入 → 前端建索引 → CostModel 报价 → PlaybackEngine 结算 → SimReport → dumpReport**。

### 加工阶段


| 阶段          | 职责                               | 不负责               |
| ------------- | ---------------------------------- | -------------------- |
| IR            | 表达编译器生成的执行方案           | 决定硬件时序         |
| Verify        | 检查输入是否合法（R1–R6）         | 评估性能             |
| ExecutionView | 为已验证 IR 建轻量索引             | 复制一套新 IR        |
| Schedule      | 回放编译器确定的资源顺序           | 重新调度             |
| CostModel     | 组装 phase 链与 demand             | 决定 start/end       |
| Ledger 仲裁   | bank/端口/总线逐拍仲裁 + fifo 排队 | 决定请求流内容       |
| 回放          | 只回放，合成 SimReport             | 改编译结果、聚合报告 |
| dumpReport    | 文本渲染                           | 自动寻优             |

---

## 3. 前端：索引组件

```mermaid
classDiagram
    direction LR

    class ExecutionView {
        +ModuleOp module_
        +SmallVector~Operation*~ ops_
        +DenseMap~Operation*, OpId~ opToId_
        +DenseMap~Operation*, ResourceId~ placement_
        +DenseMap~Value, Operation*~ tokenProducer_
        +build(ModuleOp)$ ExecutionView
        +idOf(Operation*) OpId
        +placementOf(Operation*) ResourceId
    }

    class DependencyGraph {
        +SmallVector~SmallVector~OpId~~ preds_/succs_
        +DenseSet~OpId~ done_
        +DenseMap~OpId, uint64_t~ doneTime_
        +readyByDeps(OpId) bool
        +markDone(OpId, uint64_t) void
        +doneTime(OpId) uint64_t
        +build(ExecutionView)$ DependencyGraph
    }

    class ScheduleView {
        +map~ResourceId, vector~OpId~~ queues_
        +map~ResourceId, size_t~ headPtr_
        +head(ResourceId) OpId
        +advance(ResourceId) void
        +isExhausted(ResourceId) bool
        +build(ExecutionView)$ ScheduleView
    }

    ExecutionView ..> DependencyGraph : build
    ExecutionView ..> ScheduleView : build
```

### 3.1 ExecutionView

该类表达已验证 module 的轻量索引。其中：

- `OpId = uint32_t` 用于事件排序、报告输出用，不直接用在指针比较）；
- `ResourceId = pair<string, int64_t>`（`("dma_read", 0)` ≡ dma_read#0）用于索引 executor op（dma_load/dma_store/matmul）。

生命周期：仿真期间 module 不可变，pass 改写后必须重建。

### 3.2 DependencyGraph

由 token use-def 边构建前驱/后继列表，跨资源等待的落脚点就是这个数据结构。token use-def 只解决顺序；可变 buffer 的 RAW/WAR/WAW 合法性归 R4，不重复。

### 3.3 ScheduleView

per-resource 回放队列。op 携带 `order` 属性时按注解排序，否则按 block program order（spec 默认规则）。保证仿真器只回放编译器顺序。

---

## 4. 报价模型：CostModel

### 4.1 类图

```mermaid
classDiagram
    direction LR

    class CostModel {
        <<interface>>
        #const TargetModel& target_
        +CostModel(TargetModel)
        +evaluate(OpInstance) optional~Quote~
    }

    class DmaCostModel {
        +evaluate(OpInstance) optional~Quote~
    }

    class SystolicOsCostModel {
        +evaluate(OpInstance) optional~Quote~
        -evalMatmul(MatmulOp) optional~Quote~
    }

    class Quote {
        +SmallVector~Phase, 4~ phases
        +int64_t isolatedLowerBound
        +int lastInputPhase
        +str() string
    }

    class Phase {
        +string name
        +int64_t nominalWindow
        +SmallVector~unique_ptr~Demand~~ demands
        +str() string
    }

    class Demand {
        <<abstract>>
        +string resource
        +Direction direction
        +string tag
        +int64_t span
        +Kind kind
        +str() string
    }

    class BlockQueueDemand
    class HostIssueDemand
    class BlockFollowDemand
    class CycleDemand {
        +Role role
    }

    class Role {
        <<enumeration>>
        Execute
        DmaLoad
        DmaStore
        ZeroWriter
    }

    CostModel <|.. DmaCostModel
    CostModel <|.. SystolicOsCostModel
    CostModel --> TargetModel : 构造期注入
    CostModel ..> Quote : evaluate
    Quote *-- Phase
    Phase *-- Demand
    Demand <|-- BlockQueueDemand
    Demand <|-- HostIssueDemand
    Demand <|-- BlockFollowDemand
    Demand <|-- CycleDemand
    CycleDemand --> Role
```

### 4.2 Demand 类型层级：结算路径分派


| 类型                | 结算时机                       | 语义                                         | 典型资源            |
| ------------------- | ------------------------------ | -------------------------------------------- | ------------------- |
| `BlockQueueDemand`  | 申报时立即（FifoLedger，O(1)） | fifo 排队后整段独占 span 拍                  | DMA 通道控制器      |
| `HostIssueDemand`   | 申报时立即（FifoLedger，O(1)） | 像 BlockQueue 但**不计入完成窗口**，只抬起点 | host#0 issue 通道   |
| `BlockFollowDemand` | 挂起，phase 完成时回填         | 占用跟随`[actualStart, completion)`          | 阵列本身            |
| `CycleDemand`       | 挂时间轴，游标逐拍仲裁         | 唯一带`Role` 的类型                          | bank 端口、dram_bus |

`Demand` 字段：`resource`（ledger 键）/ `direction`（Read/Write）/ `tag`（争用归因标签："A"/"B"/"C"/"bus"/"bank"/"fill"/"issue"/"array"）/ `span` / `kind`。

### 4.3 接口纪律

TargetModel 构造期注入：一次仿真内 config 不可变，`evaluate` 的唯一变量是 op 实例（`OpInstance = Operation *`）。CostModel 不得持有随仿真进度变化的成员状态——**纯函数纪律**。`evaluateOp` 是派发入口：

```mermaid
flowchart LR
    Op[Operation*] --> TS{TypeSwitch}
    TS -->|DmaLoadOp / DmaStoreOp| Dma[DmaCostModel.evaluate]
    TS -->|MatmulOp| Sys[SystolicOsCostModel.evaluate]
    TS -->|other| Null[nullopt]
    Dma & Sys --> Q[Quote]
```

### 4.4 DmaCostModel 报价形状

`perf.dma_load` / `perf.dma_store` 的 phase 链（按序）：

```text
[host]      host_issue > 0 时：nominal=0，HostIssueDemand(host#0, host_issue)
            — issue 与执行并行，只抬起点，不计入完成窗口
[tlb]       tlb > 0 时：nominal=tlb，HostIssueDemand(host#0, tlb)
            — 地址翻译占用 host 通道，延迟 DMA 完成
issue       nominal=fixed_latency，BlockQueueDemand(placement 通道, fixed_latency)
transfer    nominal=max(busCycles, bankBound)
            CycleDemand("dram_bus#0", busDir, "bus", busCycles, role)
            per-bank CycleDemand(bank 端口, bankDir, "bank", span_i, role)
```

- load = 总线读 + bank 写；store = bank 读 + 总线写；两侧并行瓶颈，nominal 取大者不串行相加；
- bus span = `ceil(bytes/bytes_per_burst) × (bytes_per_burst / bytes_per_cycle)`——burst 对齐约束；
- bank span_i = `ceil(share_bytes_i / port_width)`，share 由 `#perf.space<…, base_row, rows>` 经 interleave 展开；DMA buffer 吸收 burst padding，bank 侧只见 port width；
- `dram_bus` 是 CycleDemand（共享串行通道逐拍分带宽），不是 fifo；
- 跨 bank buffer 在 `evaluate` 内展开为多条 per-bank CycleDemand，同 phase 内并行争用。

### 4.5 SystolicOsCostModel 报价形状

`perf.matmul` 的 phase 链（按序）：

```text
[host]       host_issue > 0：同上
[preload]    accumulate="fresh" 时存在：
             D 缺失（零合成）：BlockFollow(array) + 单一 CycleDemand("acc_bank#0.wr", Write, "fill",
                             ceil(ceil(m*n*4/row_width)/banks), ZeroWriter)
                             — zero 合成写 PE 寄存器，不读 SRAM；单一聚合写口
             D 存在（bias） ：BlockFollow(array) + per-bank CycleDemand(acc rd, Execute, "fill")
                             nominal = max(span_i) + bias_pour — 全 dialect 唯一的 C 读
[addr_setup] accumulate="continue" 且 addr_setup > 0 时存在：
             nominal=addr_setup，BlockFollow(array) — 阵列地址控制器占用，无 SRAM demand
input        nominal = max(skewWindow, boundA, boundB)
             skewWindow = inputSkew ? m+k-1 : max(m,k)
             BlockFollow(array) + per-bank A CycleDemands(spad rd, Execute)
                                + per-bank B CycleDemands(spad rd, Execute)
[writeback]  writeback=true 时存在：
             nominal = max(n, bound) + acc_read_scale + acc_read_act
             per-bank CycleDemand(acc wr, Execute, "C")
tail         纯时间尾巴，nominal=0，无 demand
```

`isolatedLowerBound = Σ nominalWindow`（host nominal=0 不计入）。matmul 除 D 存在（bias preload）外永不产生 C 读（结构性规则）。

### 4.6 共享 helper

`expandBankPorts(space, baseRow, rows, dir)` → per-bank `(portName, rowCount)`；端口名 `"<space>_bank#<i>.<rd|wr>"`。`bankOf(space, row)`：interleave 下的 bank 索引。`rowRangeOf(v)`：从 memref 的 `#perf.space` 取 `[base_row, rows)`。

---

## 5. 资源账本：ResourceLedger

### 5.1 类图

```mermaid
classDiagram
    direction LR

    class OccupancyBook {
        -string name_
        -SmallVector~Reservation~ reservations_
        +book(start, done, owner)
        +occupancy() int64_t
        +reservations() ArrayRef~Reservation~
    }

    class Reservation {
        +string resource
        +string owner
        +int64_t start
        +int64_t done
    }

    class CycleRequest {
        +string owner
        +Role role
        +int64_t span, start
        +uint32_t seq
        +int64_t progressed
        +SmallVector~pair~ grants
        +PhaseInstance* inst
        +addGrant(s, k)
    }

    class FifoLedger {
        -OccupancyBook book_
        -priority_queue freeSlots_
        -int64_t maxOutstanding_
        +earliestStart(t) int64_t
        +book(start, span, owner) int64_t
        +maxOutstanding() int64_t
    }

    class PriorityLedger {
        -OccupancyBook book_
        -SmallVector~CycleRequest*~ pending_
        -Losses* losses_
        +submit(CycleRequest*)
        +winner(now) CycleRequest*
        +grant(winner, k, start) optional~int64_t~
    }

    class Losses {
        StringMap~StringMap~int64_t~~
        losses[loser][winner] += cycles
    }

    OccupancyBook *-- Reservation
    FifoLedger *-- OccupancyBook : 组合
    PriorityLedger *-- OccupancyBook : 组合
    PriorityLedger --> CycleRequest : pending（非拥有指针）
    PriorityLedger --> Losses : 写入
    CycleRequest --> Role
```

### 5.2 Role 与仲裁键

```cpp
enum class Role { Execute, DmaLoad, DmaStore, ZeroWriter };
rolePriorityGroup: Execute=0, DmaLoad/DmaStore=1, ZeroWriter=2
```

胜者键 = `(rolePriorityGroup, seq)`，小者胜。`Execute` 最高（阵列读写）；`DmaLoad/DmaStore` 同组（落回申报序 `seq`）；`ZeroWriter` 最低（DMA store 可抢占 zero 填充）。

### 5.3 OccupancyBook

纯账本：记账以**授予片段**为单位——被抢占的请求碎片化其占用，永不用单一区间高估。`occupancy() = Σ(done − start)`，是报告的唯一原始材料。

### 5.4 CycleRequest

`CycleDemand` 挂在时间轴上的运行时实例。`owner = "op<id>:tag"`（报告/停顿归因身份）；`start` = phase 的 actualStart（有效下界）；`seq` 申报序（同优先级 tiebreak）；`grants` 授予片段（相邻合并）。

### 5.5 FifoLedger

fifo 资源（DMA 通道、阵列、host#0）。`freeSlots` 最小堆（每槽一个 free cycle），`maxOutstanding` 个并发槽（1 = 严格串行；N = DMA per-stream outstanding）。`earliestStart(t)` O(1) 申报时结算；排队序 = 申报序 = 程序序（非抢占下与逐拍结算等价）。

### 5.6 PriorityLedger

priority 资源（bank 端口、dram_bus）。申报仅挂起（pending），游标逐拍仲裁。`submit(req)` 挂时间轴；`winner(now)` 当前胜者；`grant(winner, k, start)` 胜者独占 k 拍，败者各计 k 拍停顿进 `Losses`，胜者满 span 则结账返回完成时刻。

---

## 6. 回放引擎：PlaybackEngine

内核 = **统一申报 + 策略表分派 + 时间轴游标**。申报是唯一入口，phase 级粒度。

### 6.1 引擎类图

```mermaid
classDiagram
    direction LR

    class PlaybackEngine {
        -SmallVector~ResourceId~ placement_
        -SmallVector~SmallVector~OpId~~ preds_
        -SmallVector~SmallVector~int~~ releasePhase_
        -SmallVector~Quote~ quotes_
        -DenseMap~OpId, int64_t~ doneTime_
        -DenseMap~OpId, DenseMap~int, int64_t~~ phaseDoneTime_
        -DenseSet~OpId~ doneSet_
        -SmallVector~ResourceId~ resources_
        -StringMap~SmallVector~OpId~~ queues_
        -StringMap~size_t~ headPtr_
        -StringMap~unique_ptr~FifoLedger~~ fifo_
        -StringMap~unique_ptr~PriorityLedger~~ prio_
        -Losses losses_
        -int64_t now_
        -priority_queue~Event~ events_
        +SimReport run()
        +declare(OpId)
        +declarePhase(OpId, idx, windowStart)
        +scheduleFinish(PhaseInstance*)
        +finishPhase(PhaseInstance*, t)
        +reqDone(CycleRequest*, t)
        +processDueEvents()
        +pumpDeclarations()
        -fastForward(winners)
        -awaitNextEvent()
        -currentWinners()
    }

    class PhaseInstance {
        +OpId op
        +int idx
        +int64_t windowStart
        +int64_t actualStart
        +int64_t completion
        +int pendingReqs
        +SmallVector follows
        +SmallVector~unique_ptr~CycleRequest~~ cycleReqs
    }

    class Event {
        +int64_t time
        +uint32_t seq
        +Kind kind
        +void* payload
    }

    class SimReport {
        +int64_t totalCycles
        +SmallVector~Reservation~ reservations
        +DenseMap~OpId, int64_t~ startTime
        +DenseMap~OpId, int64_t~ doneTime
        +Losses losses
        +StringMap~int64_t~ occupancy
    }

    class PlaybackSpec {
        +SmallVector~Op~ ops
        +SmallVector~Fifo~ fifo
        +SmallVector~string~ priority
    }

    PlaybackEngine ..> PhaseInstance : declare 创建并持有
    PhaseInstance *-- CycleRequest : cycleReqs（拥有）
    PlaybackEngine --> Event : events_（min-heap by time,seq）
    PlaybackEngine --> SimReport : run() 组装
    PlaybackEngine ..> PlaybackSpec : 合成构造
    PlaybackEngine --> DependencyGraph : 就绪判定（MLIR 构造）
    PlaybackEngine --> ScheduleView : 队列顺序（MLIR 构造）
```

### 6.2 DemandStrategy 分派

`Demand` 按 `Kind` 分派到无状态策略单例：

```mermaid
classDiagram
    direction LR

    class DemandStrategy {
        <<interface>>
        +raiseActual(eng, dm, windowStart, queued) int64_t
        +place(eng, dm, inst) void
    }

    class BlockQueueStrategy {
        raiseActual: FifoLedger.earliestStart 排队
    }
    class HostIssueStrategy {
        raiseActual: 同上但 countsForCompletion=false
    }
    class BlockFollowStrategy {
        place: 记录回填目标
    }
    class CycleStrategy {
        place: 创建 CycleRequest 挂 PriorityLedger
    }

    DemandStrategy <|.. BlockQueueStrategy
    DemandStrategy <|.. HostIssueStrategy
    DemandStrategy <|.. BlockFollowStrategy
    DemandStrategy <|.. CycleStrategy
    BlockFollowStrategy ..> FifoLedger : 回填
    CycleStrategy ..> PriorityLedger : submit
    BlockQueueStrategy ..> FifoLedger : earliestStart
    HostIssueStrategy ..> FifoLedger : earliestStart
```

`BlockOffset` 已退役：引擎只有 `raiseActual`（BlockQueue/HostIssue 排队）与 `place`（落账/挂起）两个非空阶段。

### 6.3 一次申报的运行时快照

```mermaid
classDiagram
    direction LR

    class eng["PlaybackEngine"] {
        now_
    }

    class inst["PhaseInstance (c0.input)"] {
        windowStart
        actualStart
        completion
        pendingReqs = 2
        follows = [(array#0, "array")]
    }

    class reqA["CycleRequest (c0:A)"] {
        span, start = actualStart
        role = Execute, progressed = 0
    }

    class reqB["CycleRequest (c0:B)"] {
        span, start = actualStart
        role = Execute, progressed = 0
    }

    class fq["FifoLedger (array#0)"] {
        freeSlots
    }

    class pp["PriorityLedger (spad_bank0.rd)"] {
        pending = [reqA, reqB]
    }

    class book["OccupancyBook (spad_bank0.rd)"] {
        reservations = []
    }

    class book2["OccupancyBook (array#0)"]

    eng --> inst : declare 创建
    inst --> reqA : cycleReqs（拥有）
    inst --> reqB : cycleReqs（拥有）
    reqA --> pp : pending（非拥有）
    reqB --> pp : pending（非拥有）
    pp --> book : 组合
    fq --> book2 : 组合
```

`CycleRequest.start` 来自 `actualStart`；`PriorityLedger.pending` 已挂两条 req，`OccupancyBook.reservations` 仍为空——仲裁未发生，`Reservation` 要等游标推进产生胜者后才写入。

### 6.4 申报三阶段

```text
Stage 1  windowStart = max(windowStart, now)                         // 申报不变式：不落回已结算历史
Stage 2  actualStart = max(windowStart, BlockQueue/HostIssue served) // 排他资源排队抬实际起点
Stage 3  completion  = max(actualStart + nominalWindow,              // 标称窗口
                           各 QueuedItem served+span（除 host）)       // BlockQueue 完成界限
```

然后：book queued items（queue-wait loss 归因 `queue:<resource>`）、place 每条 demand（BlockFollow 挂回填目标、CycleRequest 挂 PriorityLedger）。`pendingReqs==0` 则 inline 结算或推 PhaseDone stop point。

`CycleRequest` 完成时刻申报时算不出，挂时间轴由游标推进逐拍仲裁后回填（`reqDone` 抬 completion、递减 pendingReqs）。BlockFollow 占用 = `[actualStart, completion)`，phase 完成时回填。

### 6.5 申报与回放时序

```mermaid
sequenceDiagram
    participant E as PlaybackEngine
    participant S as Strategy
    participant F as FifoLedger
    participant P as PriorityLedger
    participant I as PhaseInstance

    Note over E: op ready（依赖 done 且为队首）
    E->>E: declarePhase(op, 0, windowStart)
    E->>S: raiseActual（BlockQueue/HostIssue 排队）
    S->>F: earliestStart(windowStart)
    F-->>S: served
    S-->>E: actualStart
    E->>E: completion = max(actualStart + nominal, queued served+span)
    E->>F: book(served, span, op)（queue-wait loss）
    E->>S: place 每条 demand
    S->>I: BlockFollow → follows；Cycle → CycleRequest
    S->>P: submit(CycleRequest)
    E->>E: scheduleFinish（pendingReqs==0 或推 PhaseDone）

    Note over E,P: run() 主循环
    loop 每轮
        E->>E: processDueEvents（到期 PhaseDone/ReqActive）
        E->>E: pumpDeclarations（就绪检查 → declare）
        E->>P: winner(now)
        P-->>E: 当前胜者
        E->>E: fastForward：k = min(胜者剩余 span, 距下一事件)
        E->>P: grant(winner, k, start)
        P-->>E: done?（满 span 结账）
        E->>I: reqDone（completion 抬、pendingReqs 递减）
        alt pendingReqs == 0
            E->>E: scheduleFinish → finishPhase
            Note over E: 回填 BlockFollow、申报下一 phase 或记 done
        end
    end
```

### 6.6 引擎要点

1. **统一申报，phase 级粒度**：op ready → 申报首个 phase；phase 完成 → 申报下一个；末 phase 完成 → 记 done、唤醒后继；
2. **phase 级 token 释放**：每条 token 边的释放点按生产者 Quote 推导——WAR 边（消费者只写不读，如 dma_load 覆写 matmul 的输入 buffer）释放于生产者的 lastInputPhase 完成时刻；携带真数据的边（读型消费者）仍等整个 op done。依赖就绪与申报窗口均以释放点相位完成时刻为准，而非一律 op done；
3. **申报不变式**：windowStart 不早于申报时刻；逐拍仲裁只在游标处 → 已结算历史不可变，无回滚、无失效传播；
4. **精确快进**：k = min(各胜者剩余 span, 距下一事件)；胜者在窗口内恒定，一次授予 k 拍等价于逐拍；
5. **fifo 与 bank 物理隔离**：fifo 结算在申报时刻，bank/总线仲裁在时间轴上——fifo 排队序永远是程序序；
6. **死锁兜底**：无 pending 事件但仍有未完成 op → `report_fatal_error`（R3 应在编译期拒绝）。

### 6.7 两种构造

```mermaid
flowchart LR
    subgraph MLIR 构造
        T[TargetModel] --> E1[PlaybackEngine]
        V[ExecutionView] --> E1
        S[ScheduleView] --> E1
        D[DependencyGraph] --> E1
    end
    subgraph 合成构造
        PS[PlaybackSpec] --> E1
    end
    E1 --> Run[run]
```

- MLIR 构造：预建所有 ledger（executor→fifo、link→priority、bank 端口→priority），缓存每 op 的 Quote，按 schedule 重建 per-resource 队列；
- `PlaybackSpec`：合成输入（测试/工具），手写 phase 链不经 MLIR，引擎独立可验证。

`host#0` FifoLedger 只在 host_issue > 0 或 tlb > 0 时物化；零校准目标行为与无 host 通道等价。

### 6.8 引擎状态机

```mermaid
stateDiagram-v2
    [*] --> ProcessEvents : run() 每轮
    ProcessEvents --> PumpDecls : processDueEvents
    PumpDecls --> Declare : 就绪 queue head
    Declare --> Settle : declarePhase 三阶段
    Settle --> FastFwd : pendingReqs>0，挂时间轴
    Settle --> Finish : pendingReqs==0
    Finish --> PumpDecls : finishPhase → 申报下一 phase
    Finish --> Done : 末 phase → markDone
    PumpDecls --> Winners : 无就绪 op
    Winners --> FastFwd : currentWinners 非空
    Winners --> Await : 无胜者 → awaitNextEvent
    Await --> ProcessEvents
    FastFwd --> ReqDone : grant done → reqDone
    FastFwd --> ProcessEvents : 继续推进
    ReqDone --> Finish : pendingReqs==0
    ReqDone --> ProcessEvents : 继续
    Done --> [*] : doneCount == n
```

---

## 7. 输出：SimReport 与 dumpReport

### 7.1 类图

```mermaid
classDiagram
    direction LR

    class SimReport {
        +int64_t totalCycles
        +SmallVector~Reservation~ reservations
        +DenseMap~OpId,int64_t~ startTime
        +DenseMap~OpId,int64_t~ doneTime
        +Losses losses
        +StringMap~int64_t~ occupancy
    }

    class Reservation {
        +string resource, owner
        +int64_t start, done
    }

    class Losses {
        StringMap~StringMap~int64_t~~
    }

    class dumpReport {
        dump(raw_ostream, SimReport, ExecutionView*)
    }

    PlaybackEngine --> SimReport : run() 组装
    SimReport *-- Reservation : 排序 (start,resource,owner)
    SimReport *-- Losses
    dumpReport ..> SimReport : 渲染
    dumpReport ..> ExecutionView : OpId → op 名+placement（可选）
```

`dumpReport` 是纯文本渲染（total_cycles → ops → resources → stalls → reservations），map 迭代归一化为排序键，同一回放永远输出同一字节序列。

停顿归因：

- 排队停顿：`losses[op]["queue:<resource>"] += served − windowStart`（申报时记录）；
- 争用停顿：`losses[loser][winner] += k`（`PriorityLedger::grant` 记录）。

---

## 8. 未实现 / 扩展点

早期设计文档中前瞻但当前**未实现**：


| 项                                                | 状态    | 说明                                                           |
| ------------------------------------------------- | ------- | -------------------------------------------------------------- |
| `EventTrace` 类型                                 | ❌      | 引擎直接产出`SimReport`，无独立 trace 制品                     |
| `TraceSummary`                                    | ❌      | 无纯投影聚合层                                                 |
| `SimulationReport`                                | ❌      | 无 schema_version、critical_path、phase breakdown、assumptions |
| CriticalPath                                      | ❌      | "out of scope for the first cut"                               |
| ModelAssumptions                                  | ❌      | 无假设清单输出                                                 |
| phase breakdown                                   | ❌      | dumpReport 只输出 per-op start/done                            |
| JSON 报告 schema                                  | ❌      | 只有文本 dump；golden.json 是测试自身格式                      |
| 资源视角组件（BankPortSpan/BusSpan/ArrayWindows） | ❌      | 报价公式内联，经`expandBankPorts` 共享                         |
| 循环展开 / OpInstance.iterations                  | ❌      | 直线路径                                                       |
| 多 outstanding DMA                                | 部分 ✅ | `FifoLedger.maxOutstanding`，`DmaConfig.maxOutstanding` 驱动   |
| 多核 / sparsity / 详细 DRAM / PPA                 | ❌      | 范围外                                                         |
| arena/对象池/trace 压缩                           | ❌      | 普通 SmallVector                                               |

预留接口：phase token 拆分；详细 DRAM 经 `dram_bus` link 接缝；`FifoLedger.maxOutstanding > 1`；多核多组 namespace；独立 `PowerModel`/`AreaModel`。

---

## 9. 确定性与并发

- 单线程执行，运行期不做优化性质的展开或压缩（构造期算好派生常量）；
- 事件按 `(time, seq)` 排序（`eventSeq_` 单调递增），排序键只用整数，不用指针；
- 仲裁结果由 `(rolePriorityGroup, seq)` 唯一决定——同拍同组落回申报序，不允许哈希遍历顺序影响裁决；
- per-resource 队列顺序明确固定（schedule 或 program order）；
- `dumpReport` 把 StringMap 迭代归一化为排序输出，报告字节级确定。

单次仿真内部不并行；多 schedule/config/workload 并行属于独立实例。

---

## 10. 验收状态


| 标准                                               | 状态                                                                   |
| -------------------------------------------------- | ---------------------------------------------------------------------- |
| IR parse/print round-trip                          | ✅                                                                     |
| op-local verifier + perf.verify 拒绝负例（R1–R6） | ✅                                                                     |
| 默认 program-order schedule 回放                   | ✅                                                                     |
| 输出 per-op start/end                              | ✅                                                                     |
| 输出 DMA 与阵列重叠                                | ✅                                                                     |
| golden = 360 cycles（无争用）                      | ❌ 已演进——gemmini_benchmark 用实际 golden（258/269/374/562/596 等） |
| bank 仲裁 golden 逐条对齐                          | ✅（test/acceptance/7_replay_engine）                                  |
| 仿真器内不做 tiling/mapping/schedule 选择          | ✅                                                                     |

---

## 11. 工具入口

```mermaid
flowchart LR
    CLI["perf --input --target/--config -o out"] --> Parse[parse]
    Parse --> Verify["op/attr verifier → perf.verify R1–R6"]
    Verify --> View[ExecutionView]
    View --> DS[DependencyGraph / ScheduleView]
    T[TargetModel] --> Eng[PlaybackEngine]
    View --> Eng
    DS --> Eng
    Eng --> SR[SimReport]
    SR --> Dump[dumpReport]
    JSON[config.json] -.JsonConfig.-> T
```

（[tools/perf/perf.cpp](../tools/perf/perf.cpp)）`--config` 经 `JsonConfig` 把 architect-level JSON 转成 `TargetAttr`。仿真器不隐式运行 tiling、mapping、bufferization 或 schedule search。

---

## 12. 设计结论（as-built）

```text
MLIR module (perf dialect) —— 静态程序模型，直接用，不复制
ExecutionView              —— 对已验证 IR 的轻量索引
DependencyGraph            —— token use-def，跨资源谁等谁
ScheduleView               —— 同资源按什么顺序
CostModel                  —— 每条指令的名义窗口 + 资源需求（纯函数）
FifoLedger                 —— fifo 资源排队与结算（含 maxOutstanding 槽位）
PriorityLedger             —— bank/端口/总线逐拍账本与优先级仲裁
PlaybackEngine             —— 只回放，合成 SimReport
SimReport                  —— 引擎产物（Reservation + 起止时刻 + 停顿归因）
dumpReport                 —— 文本渲染
```

MLIR 已经提供了 Operation、Value、use-def、verifier、location，代码量集中在**时序语义和报价模型**上，而不是重建一套 IR。
