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
        Verify["perf.verify R1–R6<br/>结构化 IR 上的格分析（§4）"]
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
| Verify        | 结构化 IR 上检查合法性（R1–R6）   | 评估性能             |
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

## 4. 控制流处理：符号偏序层与仿真两条路径

带 `scf.for` / `scf.if` 的输入分流到**两个层次**，各自独立的方法论：

```mermaid
flowchart TD
    A[输入 module 含 scf.for / scf.if] --> V[符号偏序层<br/>R1–R6 验证器]
    A --> S[仿真层<br/>march op 判定]
    V -->|格理论 + 不动点| VR[CarryResolver +<br/>reaching-defs + 距离标签]
    VR --> Verdict{合法?}
    Verdict -->|否| Reject[拒绝]
    Verdict -->|是| OK[验证通过]
    S -->|march op 成功：<br/>自包含同质循环| FF[稳态快进<br/>结构化外推]
    S -->|march op 失败：<br/>不规则 / 瞬态 ≥ N| EX[ExpandLoops 展开<br/>物理直线化]
    FF --> Sim[PlaybackEngine]
    EX --> Sim
```

两条路径的边界：**验证器不展开**——它直接在结构化 IR 上用格分析回答 R1–R6 的合法性问题；**仿真器才分流**——march op（逐 op 符号推进）成功走快进，失败退到展开 replay。spec §10 的"replay 兜底 / 快进加速"原则作用在仿真层；验证器层的对应原则是"符号分析覆盖直线 IR 的精确性，携带边按格上的来源集合构造，不静默丢边"。

### 4.1 符号偏序层：R1–R6 在结构化 IR 上做格分析（验证器侧，未实现）

验证器对循环语义无感知的前提是错的——R2 的无环性、R3 的调度合法性、R6 的 PE 状态溯源都依赖 iter_args 携带边的正确构造，而这些边在结构化 IR 上只能靠符号分析得到。做法分三步：

1. **CarryResolver**：对每个 `scf.for` 的每个 iter_arg 位置 k，解析携带边的来源集合。`arg_k⟨i⟩` 的来源：$i=0$ 是 `scf.for` 的第 k 个 init operand，$i≥1$ 是 `scf.yield` 的第 k 个 operand。这一步把 `DependencyGraph::build` 里"遇 block argument 直接丢边"的现状改成一次来源解析（详见 §4.4.2）。
2. **reaching-defs 格不动点**：在 token 值上跑 reaching-defs，迭代到不动点。状态有界（每个 iter_arg 的来源集合 ≤ {init, prev} 两个）→ 收敛；漏 $i=0$ 特判首轮即塌成只含 `%c_prev` → 误报环（详见 §4.4.3）。
3. **距离标签**：给每条携带边标依赖距离（loop-independent=0 / loop-carried≥1）。R2 判定：标 ≥1 的边删除后查 DAG；R3/R6 复用同一组带标签的偏序（详见 §4.4.4）。

```mermaid
flowchart LR
    subgraph 符号偏序层["符号偏序层三步格分析"]
        direction TB
        CR[CarryResolver<br/>iter_args 来源解析<br/>arg_k⟨i⟩ 的 def 集合]
        RD[reaching-defs<br/>格不动点迭代<br/>状态有界 → 收敛]
        DT[距离标签<br/>loop-independent=0<br/>loop-carried≥1]
        CR --> RD --> DT
    end

    R2[R2 无环] --> DT
    R3[R3 调度合法] --> DT
    R6[R6 PE 状态溯源] --> DT
    R1[R1 可达性] -.携带边无关.-> CR
    R4[R4 写冲突] -.携带边无关.-> CR
    R5[R5 容量] -.携带边无关.-> CR
```

R1/R4/R5 在结构化 IR 上的行为与直线 IR 一致（它们不依赖携带边）；R2/R3/R6 是携带边敏感的，由上述三步支撑。

### 4.2 ExpandLoops：仿真兜底路径

**这不是预处理**——它只在 march op 判定失败时被仿真层调用，把控制流物理展开成直线 IR，交给现有 replay 引擎处理。展开产物与现行 benchmark 的手工展开 fixture 形态一致，可用同一份 golden 做等价校验。

**展开规则**：

1. **准入判定**：`lowerBound`/`upperBound`/`step` 均为常量（可静态求出迭代数 N）。循环体内出现动态 `scf.if`、非常量 bound/step 的 `scf.for`、`scf.while` 等不规则控制流时**报错拒绝**，不静默丢边。
2. **克隆与携带边配对**：每次迭代克隆循环体 op（perf op 的 token result 自动获得新 SSA 值，等价于手工展开的 `%c_0..%c_3` 链条）。迭代 `i` 的 block argument 按位置 k 配对替换：`i=0` 接 `scf.for` 的 init operand，`i≥1` 接第 `i−1` 次迭代克隆出的 `scf.yield` operand。
3. **收尾**：`scf.yield` 与 `scf.for` 本身删除；循环外对 `scf.for` result 的引用替换为最后一次迭代的 yield operand。
4. **嵌套递归**：内层 `scf.for` 先展开，外层递归调用同一展开函数。外层/内层各自独立的 iter_args 按位置配对，互不串链。
5. **常量 `scf.if` 顺手消掉**（选 then/else 一支），动态 `scf.if` 触发拒绝。

**定位**：replay 兜底路径，永远正确，代价是 O(N) 膨胀。稳态快进上线后本 pass 不退化——march op 失败的区域仍退回本路径。它与符号偏序层（§4.1）独立：验证器从来不经展开，展开也不复用 CarryResolver（展开后携带边物理消掉了，没有解析的必要）。

### 4.3 稳态快进：march op

#### 4.3.1 理论框架

把循环体看作资源状态上的传递函数 $f_{body}$；稳态是它的不动点 $f(s^*) = s^*$。快进的关键是不物化 N 份迭代，而是对单个 $f_{body}$ 做符号分析。

总成本公式：

$$C_{total} = T_{pro} + (N - w) \times P + T_{epi}$$

其中三段：

- **prologue（瞬态）**：前 $w$ 个迭代逐拍 replay，资源状态从空到满。瞬态起点从第一批 load 进系统算起，不是从首个 compute 算起——流水线填充的源头就是 DMA load。
- **steady（稳态）**：剩余 $N - w$ 个迭代按实测周期 $P$ 外推，$O(1)$。
- **epilogue（排空）**：末尾排空实测。

$P$（per-iteration 增量，即 II）**必须实测**，不能取体孤立 cost：进稳态后量连续两个迭代的时间差。原因在 spec §5.2——阵列的 fill/drain 是两个独立仲裁单元，迭代 $i$ 的 writeback drain 与迭代 $i+1$ 的 preload fill 可重叠，所以 $P \neq$ 体孤立成本。

#### 4.3.2 适用性判定

快进作用于**最外层自包含同质循环张成的整个稳态区**，不是"挑某一层快进"。以 b1_k128（$128^3$，tile $16^3$，i/j/k 三层 `scf.for`）为例：

```mermaid
flowchart TB
    subgraph Prologue["prologue（漏在循环外）"]
        M0["fresh m0（驻留 PE 种子）"]
    end

    subgraph Ti["scf.for ti（64 tile，自包含同质）"]
        subgraph Tj["scf.for tj"]
            subgraph Tk["scf.for tk（k 链，不自包含）"]
                LA["dma_load A/B"]
                MM["matmul continue<br/>（只占 fill，无 writeback）"]
                LA --> MM
            end
        end
        WB["writeback / store<br/>（漏在 tk 外，本层内）"]
        Tk --> WB
    end

    subgraph Epilogue["epilogue（漏在循环外）"]
        ST["store 结果"]
    end

    Prologue --> Ti --> Epilogue
    M0 -.驻留 PE 种子漏在循环外，tk 不自包含.-> Tk
```

- tk 层循环体同质但**不自包含**（fresh m0 漏在循环外当 prologue，writeback/store 漏在外面当 epilogue），不适合单独快进；
- tj/ti 层体同质且**自包含**（一个 tile 从 load/fresh/compute 到 writeback/store 全程在内），整个 i×j 双重循环 = 一个稳态区；
- $C = T_{pro}(\text{tile}_0\text{ 填充}) + (64 - 1 - w) \times P_{tile} + T_{epi}(\text{末 tile 排空})$；$P_{tile}$ 实测：逐拍 replay 第一个完整 tile（内部 tk 循环逐拍跑），后续 tile 外推。

不能快进、退回展开 replay 的情况：体每迭代行为不同 / 瞬态迭代数 ≥ N / 资源状态无界。replay 永远兜底正确性。

#### 4.3.3 资源状态设计

状态 $s$ 必须**有界**，否则格上的不动点迭代退化成物化展开（见 §4.4.3）。阵列按 spec §5.2 拆成 fill/drain 两个独立资源：

$$s = (\text{array\_fill}, \text{array\_drain}, \text{dma\_read}, \text{dma\_write}, \text{dram\_bus}, \text{bank 端口})$$

continue 片只占 fill（无 writeback），drain 通道空闲，这是跨 tile fill/drain 重叠的来源。$P$ 用 **fill 起点差**量（continue 片无 drain，避开 op 级粒度陷阱）。

稳态判定即求 $f_{body}$ 在资源状态格上的不动点：

```mermaid
stateDiagram-v2
    [*] --> Transient : 空资源状态 s_0
    Transient : 瞬态迭代 i = 0 .. w-1\n逐拍 replay\ns_i = f_body(s_{i-1})
    Transient --> CheckConverge : 每迭代结束
    CheckConverge : 判定 f_body(s) == s ?
    CheckConverge --> Transient : s 仍在变（未收敛）
    CheckConverge --> Steady : f_body(s*) == s*\n不动点，w 确定
    Steady : 稳态外推\nC += (N-w) × P\nP = fill 起点差实测
    Steady --> Epilogue : 剩余迭代外推完
    Epilogue : 排空实测\n末迭代 drain 尾巴
    Epilogue --> [*] : C_total = T_pro + (N-w)×P + T_epi
```

环形 buffer（ring）是消 `scf.if` 的正解（借鉴 Triton local_alloc + 取模索引）：buffer = 单个 N 份连续 memref，slot = $s \bmod N$，subview 取模选中；WAR 距离 = N，token 移位寄存器长度 = N（iter_args 存最近 N 拍 matmul token）。

**待解决问题**：动态 offset subview 会丢 `#perf.space` 标签（strided layout offset 未知），perf 类型系统需支持 ring 基址 + 动态 slot；首拍 WAR 种子仍保守（slot 首次使用本不该等）。

#### 4.3.4 与现有组件的关系

| 现有组件 | 复用 / 新增 |
|---|---|
| `PlaybackEngine::fastForward` | **勿混**——它是周期内精确快进（§7.4 申报三阶段后的精确快进，窗口内胜者恒定时一次授予 k 拍），与循环稳态快进是两码事 |
| ExecutionView / DependencyGraph | 快进路径不展开，需要符号化的迭代视图替代物化 ops 列表 |
| CostModel / ResourceLedger | 原样复用：prologue/epilogue 逐拍 replay 与逐拍仲裁就是现有引擎 |
| 新增 CarryResolver | 共享内核：解析 iter_args 携带边的来源（init vs 上一迭代 yield），见 §4.4 |

### 4.4 验证器内核：CarryResolver 与动态 token（稳态快进复用，未实现）

稳态快进 ⊃ 动态 token（包含，非同构）。CarryResolver 是验证器层的内核——回答"iter_args 的第 k 位携带边从哪里来"：`arg_k⟨i⟩ = init_k\ (i=0) / yield_k⟨i−1⟩\ (i≥1)`。稳态快进做资源状态不动点迭代时复用它的解析结果建立跨迭代资源传递，但内核本身归验证器所有。

#### 4.4.1 静态 op vs 动态实例

物化（展开）视角下，循环体 op 每次迭代是一个独立动态实例 $\langle i \rangle$；符号视角下只有一个静态 op。依赖距离区分两类边：loop-independent（距离 0，同迭代内）与 loop-carried（距离 ≥ 1，跨迭代）。

```mermaid
classDiagram
    direction LR

    class StaticOp {
        <<符号视角>>
        Operation* op
        每循环体 1 个
    }

    class DynamicInstance {
        <<物化视角>>
        ⟨op, i⟩
        每迭代 1 个，共 N 个
    }

    class Edge {
        bool isLoopCarried
    }

    class LoopIndependentEdge {
        距离 = 0
        同迭代内：op_a⟨i⟩ → op_b⟨i⟩
    }

    class LoopCarriedEdge {
        距离 ≥ 1
        跨迭代：op_a⟨i⟩ → op_b⟨i+d⟩
        单向指向过去，按构造无环
    }

    StaticOp "1" -- "N" DynamicInstance : 物化展开产生
    Edge <|-- LoopIndependentEdge
    Edge <|-- LoopCarriedEdge
```

物化视角下 N 个动态实例的 token 链（手工展开的 `%c_0..%c_3` 形态）；符号视角下只有 1 个静态节点加一条带距离标签的自环边。

#### 4.4.2 携带边如何接入 DependencyGraph

现状：`DependencyGraph::build` 遇 block argument（iter_args 的迭代参数）时 `tokenProducer.find` 失败，**直接丢弃携带边**——这就是当前全部 fixture 靠手工展开的原因。CarryResolver 把这个丢弃改成一次来源解析：block argument → 按位置 k 找到 `scf.yield` 的第 k 个 operand（携带来源）或 `scf.for` 的第 k 个 init operand（$i=0$ 特例），把边接上去。

**$i=0$ 特判是成败关键**：漏掉它，reaching-defs 不动点会塌成只含 `%c_prev`，撑不起"距离 ≥ 1"的标签，最终误报环拒绝合法程序。

reaching-defs 在格上的不动点迭代：

```mermaid
sequenceDiagram
    participant Init as init_k（scf.for operand）
    participant Arg as arg_k（block argument）
    participant Yield as yield_k（scf.yield operand）
    participant RD as ReachingDefs 状态

    Note over Init,Yield: iter_args 的 SSA 三角：arg = phi(init, yield)
    Init->>Arg: i=0 时 arg_k⟨0⟩ = init_k
    Yield->>Arg: i≥1 时 arg_k⟨i⟩ = yield_k⟨i-1⟩
    Arg->>RD: 首轮：来源集合 = {init_k}
    Note over RD: 若漏 i=0 特判，来源集合首轮即塌为 {c_prev}
    Yield->>RD: 加入 yield_k 来源：{init_k, c_prev}
    RD->>RD: 迭代到不动点：来源集合不再增长
    Note over RD: 有界集合（≤2 来源）→ 收敛<br/>保留全历史 → 退化成物化展开
```

#### 4.4.3 两个"偏序"和两个"收敛"（易混淆点）

```mermaid
flowchart TB
    subgraph PO["token 偏序 ≺（R2/R3/R4/R6 工作层）"]
        POE["元素 = op"]
        POI["不可比 = 可并行"]
        POE --- POI
    end

    subgraph Lattice["格偏序 ⊑（reaching-defs / 稳态不动点工作层）"]
        LE["元素 = 分析状态"]
        LI["不可比 = 保守度无法比（与并行无关）"]
        LE --- LI
    end

    subgraph Converge["格收敛 vs O(N) 退化（状态设计决定成败）"]
        B["状态有界（ACC 驻留 PE 只记一个来源）<br/>→ 不动点收敛"]
        U["状态无界（保留全历史）<br/>→ 退化成物化展开，O(N)"]
    end

    Lattice --> Converge
```

- **token 偏序 $\prec$**：元素是 op，不可比 = 可并行。R2/R3/R4/R6 工作在它上面。
- **格偏序 $\sqsubseteq$**：元素是分析状态，不可比 = 保守度无法比（与并行无关）。reaching-defs / 稳态不动点工作在它上面。
- **格收敛 vs O(N) 退化**：状态有界（如 ACC 驻留 PE 只记一个来源）→ 不动点收敛；状态无界（保留全历史）→ 退化成物化展开。状态设计决定成败。

#### 4.4.4 R2 的环从哪来：物化 vs 符号视角

- **物化图**（展开后）：`%c`/`%la` 每迭代独立节点，左→右单向，永不成环，但 O(N)。
- **符号图**（R2 用）：`%c`/`%la` 各 1 节点，携带边靠**距离标签**决定删不删。标 ≥1 删掉 → DAG；漏 $i=0$ 特判塌成标 0 删不掉 → `%tok → %la → %c → %tok` 成环误报。

```mermaid
flowchart TD
    subgraph 物化图["物化图（展开后，O(N)，永无环）"]
        direction LR
        c0["%c_0 ⟨0⟩"] --> la1["%la ⟨1⟩"] --> c1["%c_1 ⟨1⟩"]
        c1 --> la2["%la ⟨2⟩"] --> c2["%c_2 ⟨2⟩"]
        c2 --> la3["%la ⟨3⟩"] --> c3["%c_3 ⟨3⟩"]
    end

    subgraph 符号图正确["符号图：距离标签 ≥1，删除携带边 → DAG"]
        tok1["%tok"] --> la4["%la"] --> c4["%c"]
        c4 -.->|距离=1，删除| tok1
    end

    subgraph 符号图错误["符号图：漏 i=0 特判，距离塌成 0，边删不掉 → 假环"]
        tok2["%tok"] --> la5["%la"] --> c5["%c"]
        c5 -->|距离=0，保留| tok2
    end

    物化图 -.对照.-> 符号图正确
```

动态 token 侧的实施顺序：格（reaching-defs）只定位来源 $\{init, \%c_{prev}\}$；"距离标签 0/1 + 删 ≥1 边后查 DAG"是格之外的符号步。收口在偏序层（R2/R3/R6），单迭代符号分析 + 携带回边，先不碰仿真器。

---

## 5. 报价模型：CostModel

### 5.1 类图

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

### 5.2 Demand 类型层级：结算路径分派


| 类型                | 结算时机                       | 语义                                         | 典型资源            |
| ------------------- | ------------------------------ | -------------------------------------------- | ------------------- |
| `BlockQueueDemand`  | 申报时立即（FifoLedger，O(1)） | fifo 排队后整段独占 span 拍                  | DMA 通道控制器      |
| `HostIssueDemand`   | 申报时立即（FifoLedger，O(1)） | 像 BlockQueue 但**不计入完成窗口**，只抬起点 | host#0 issue 通道   |
| `BlockFollowDemand` | 挂起，phase 完成时回填         | 占用跟随`[actualStart, completion)`          | 阵列本身            |
| `CycleDemand`       | 挂时间轴，游标逐拍仲裁         | 唯一带`Role` 的类型                          | bank 端口、dram_bus |

`Demand` 字段：`resource`（ledger 键）/ `direction`（Read/Write）/ `tag`（争用归因标签："A"/"B"/"C"/"bus"/"bank"/"fill"/"issue"/"array"）/ `span` / `kind`。

### 5.3 接口纪律

TargetModel 构造期注入：一次仿真内 config 不可变，`evaluate` 的唯一变量是 op 实例（`OpInstance = Operation *`）。CostModel 不得持有随仿真进度变化的成员状态——**纯函数纪律**。`evaluateOp` 是派发入口：

```mermaid
flowchart LR
    Op[Operation*] --> TS{TypeSwitch}
    TS -->|DmaLoadOp / DmaStoreOp| Dma[DmaCostModel.evaluate]
    TS -->|MatmulOp| Sys[SystolicOsCostModel.evaluate]
    TS -->|other| Null[nullopt]
    Dma & Sys --> Q[Quote]
```

### 5.4 DmaCostModel 报价形状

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

### 5.5 SystolicOsCostModel 报价形状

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

### 5.6 共享 helper

`expandBankPorts(space, baseRow, rows, dir)` → per-bank `(portName, rowCount)`；端口名 `"<space>_bank#<i>.<rd|wr>"`。`bankOf(space, row)`：interleave 下的 bank 索引。`rowRangeOf(v)`：从 memref 的 `#perf.space` 取 `[base_row, rows)`。

---

## 6. 资源账本：ResourceLedger

### 6.1 类图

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

### 6.2 Role 与仲裁键

```cpp
enum class Role { Execute, DmaLoad, DmaStore, ZeroWriter };
rolePriorityGroup: Execute=0, DmaLoad/DmaStore=1, ZeroWriter=2
```

胜者键 = `(rolePriorityGroup, seq)`，小者胜。`Execute` 最高（阵列读写）；`DmaLoad/DmaStore` 同组（落回申报序 `seq`）；`ZeroWriter` 最低（DMA store 可抢占 zero 填充）。

### 6.3 OccupancyBook

纯账本：记账以**授予片段**为单位——被抢占的请求碎片化其占用，永不用单一区间高估。`occupancy() = Σ(done − start)`，是报告的唯一原始材料。

### 6.4 CycleRequest

`CycleDemand` 挂在时间轴上的运行时实例。`owner = "op<id>:tag"`（报告/停顿归因身份）；`start` = phase 的 actualStart（有效下界）；`seq` 申报序（同优先级 tiebreak）；`grants` 授予片段（相邻合并）。

### 6.5 FifoLedger

fifo 资源（DMA 通道、阵列、host#0）。`freeSlots` 最小堆（每槽一个 free cycle），`maxOutstanding` 个并发槽（1 = 严格串行；N = DMA per-stream outstanding）。`earliestStart(t)` O(1) 申报时结算；排队序 = 申报序 = 程序序（非抢占下与逐拍结算等价）。

### 6.6 PriorityLedger

priority 资源（bank 端口、dram_bus）。申报仅挂起（pending），游标逐拍仲裁。`submit(req)` 挂时间轴；`winner(now)` 当前胜者；`grant(winner, k, start)` 胜者独占 k 拍，败者各计 k 拍停顿进 `Losses`，胜者满 span 则结账返回完成时刻。

---

## 7. 回放引擎：PlaybackEngine

内核 = **统一申报 + 策略表分派 + 时间轴游标**。申报是唯一入口，phase 级粒度。

### 7.1 引擎类图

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

### 7.2 DemandStrategy 分派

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

### 7.3 一次申报的运行时快照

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

### 7.4 申报三阶段

```text
Stage 1  windowStart = max(windowStart, now)                         // 申报不变式：不落回已结算历史
Stage 2  actualStart = max(windowStart, BlockQueue/HostIssue served) // 排他资源排队抬实际起点
Stage 3  completion  = max(actualStart + nominalWindow,              // 标称窗口
                           各 QueuedItem served+span（除 host）)       // BlockQueue 完成界限
```

然后：book queued items（queue-wait loss 归因 `queue:<resource>`）、place 每条 demand（BlockFollow 挂回填目标、CycleRequest 挂 PriorityLedger）。`pendingReqs==0` 则 inline 结算或推 PhaseDone stop point。

`CycleRequest` 完成时刻申报时算不出，挂时间轴由游标推进逐拍仲裁后回填（`reqDone` 抬 completion、递减 pendingReqs）。BlockFollow 占用 = `[actualStart, completion)`，phase 完成时回填。

### 7.5 申报与回放时序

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

### 7.6 引擎要点

1. **统一申报，phase 级粒度**：op ready → 申报首个 phase；phase 完成 → 申报下一个；末 phase 完成 → 记 done、唤醒后继；
2. **phase 级 token 释放**：每条 token 边的释放点按生产者 Quote 推导——WAR 边（消费者只写不读，如 dma_load 覆写 matmul 的输入 buffer）释放于生产者的 lastInputPhase 完成时刻；携带真数据的边（读型消费者）仍等整个 op done。依赖就绪与申报窗口均以释放点相位完成时刻为准，而非一律 op done；
3. **申报不变式**：windowStart 不早于申报时刻；逐拍仲裁只在游标处 → 已结算历史不可变，无回滚、无失效传播；
4. **精确快进**：k = min(各胜者剩余 span, 距下一事件)；胜者在窗口内恒定，一次授予 k 拍等价于逐拍；
5. **fifo 与 bank 物理隔离**：fifo 结算在申报时刻，bank/总线仲裁在时间轴上——fifo 排队序永远是程序序；
6. **死锁兜底**：无 pending 事件但仍有未完成 op → `report_fatal_error`（R3 应在编译期拒绝）。

### 7.7 两种构造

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

### 7.8 引擎状态机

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

## 8. 输出：SimReport 与 dumpReport

### 8.1 类图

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

## 9. 未实现 / 扩展点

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
| 循环展开 / OpInstance.iterations                  | 进行中 | ExpandLoops 仿真兜底 pass（§4.2）：march op 失败时物理直线化；稳态快进未实现 |
| 多 outstanding DMA                                | 部分 ✅ | `FifoLedger.maxOutstanding`，`DmaConfig.maxOutstanding` 驱动   |
| 多核 / sparsity / 详细 DRAM / PPA                 | ❌      | 范围外                                                         |
| arena/对象池/trace 压缩                           | ❌      | 普通 SmallVector                                               |

预留接口：phase token 拆分；详细 DRAM 经 `dram_bus` link 接缝；`FifoLedger.maxOutstanding > 1`；多核多组 namespace；独立 `PowerModel`/`AreaModel`。

---

## 10. 确定性与并发

- 单线程执行，运行期不做优化性质的展开或压缩（构造期算好派生常量）；
- 事件按 `(time, seq)` 排序（`eventSeq_` 单调递增），排序键只用整数，不用指针；
- 仲裁结果由 `(rolePriorityGroup, seq)` 唯一决定——同拍同组落回申报序，不允许哈希遍历顺序影响裁决；
- per-resource 队列顺序明确固定（schedule 或 program order）；
- `dumpReport` 把 StringMap 迭代归一化为排序输出，报告字节级确定。

单次仿真内部不并行；多 schedule/config/workload 并行属于独立实例。

---

## 11. 验收状态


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

## 12. 工具入口

```mermaid
flowchart LR
    CLI["perf --input --target/--config -o out"] --> Parse[parse]
    Parse --> Verify["op/attr verifier → perf.verify R1–R6（结构化 IR 格分析，§4.1）"]
    Verify --> View[ExecutionView]
    View --> DS[DependencyGraph / ScheduleView]
    T[TargetModel] --> Eng[PlaybackEngine]
    View --> Eng
    DS --> Eng
    subgraph 回放分流["仿真层 march op 分流（§4）"]
        Eng --> March{march op 成功？}
        March -->|是| FF["稳态快进外推（§4.3，未实现）"]
        March -->|否| Expand["ExpandLoops 展开 replay（§4.2，兜底）"]
    end
    FF & Expand --> SR[SimReport]
    SR --> Dump[dumpReport]
    JSON[config.json] -.JsonConfig.-> T
```

（[tools/perf/perf.cpp](../tools/perf/perf.cpp)）`--config` 经 `JsonConfig` 把 architect-level JSON 转成 `TargetAttr`。仿真器不隐式运行 tiling、mapping、bufferization 或 schedule search。

---

## 13. 设计结论（as-built）

```text
MLIR module (perf dialect) —— 静态程序模型，直接用，不复制
符号偏序层（CarryResolver）—— 结构化 IR 上的格分析，支撑 R1–R6（§4.1，未实现）
ExpandLoops              —— 仿真兜底：march op 失败时静态 scf.for 直线化（§4.2）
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
