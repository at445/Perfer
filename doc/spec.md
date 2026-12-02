# perf Dialect Core Semantics Specification

This document specifies the `perf` dialect: IR semantics, verification rules, the hardware configuration model, the cost model contract, and the simulator's execution semantics.

Conventions used throughout:

- "Must" states a normative requirement; violating it is an implementation defect. "May" marks something permitted but not required.
- IR fragments use the dialect's real syntax. Names inside attribute parameters (space names, resource kinds) are strings and must be quoted.
- Units: time in cycles, capacity in SRAM rows, bandwidth in bytes per cycle.

---

## 1. Concepts and Governing Principle

### 1.1 Governing Principle

IR correctness depends only on the partial order. Performance depends on the schedule. A schedule can be replaced without regenerating the IR.

This principle organizes the whole document: chapter 2 defines the IR that expresses the partial order, chapter 4 defines the rules that verify it, and chapter 5 defines how performance is derived on top of it.

### 1.2 Partial Order

The partial order `≺` is formed by two kinds of SSA edges: use-def edges on ordinary data values, and use-def edges on token values.

$$
\prec = \text{transitive closure}(\text{SSA use-def} \cup \text{token use-def})
$$

Only ops that are incomparable under the partial order may run in parallel. If the partial order degenerates into a total order, there is no parallelism left to exploit.

### 1.3 Tokens

`!perf.token` carries the happens-before relation and expresses only genuine data and memory dependencies:

- dependencies on immutable tensors and scalars are expressed by SSA use-def and need no token;
- RAW, WAR and WAW dependencies on mutable memrefs and banks must be completed by tokens;
- a token does not express a scheduling preference such as "I would like this to run first";
- a token does not express resource contention order. Resource order belongs to the schedule.

### 1.4 Schedule

A schedule is a total order over the ops on a single resource, supplied by the `perf.schedule` annotation. It is not part of token semantics and may be replaced without affecting IR correctness.

When a module carries no `perf.schedule`, the default schedule on an `in_order` resource is the program text order of the block. This default is part of the specification: the verifier constructs the schedule by this rule on unannotated input, and a compiler that needs any non-program order must state it explicitly with `perf.schedule`. The default rule decides only the relative order within one resource; it creates no cross-resource happens-before.

### 1.5 Resources

A resource is an object with the capacity to serve requests over time. There are three classes:

| Class | Instances | Referenceable by IR placement | Role |
|---|---|---|---|
| Executor | DMA channels, arrays | Yes | Executes ops on a timeline |
| Link | DRAM bus, shared write port | No | Appears only in cost model demands |
| Bank port | Read/write port of each bank | No | Ledger created by the engine from the memspace declaration |

Placement is an attribute of an op stating which resource instance it is bound to, written `#perf.res<kind, index>`.

Mutual exclusion between resources is expressed by how the cost model's phase chain and demands land on resource ledgers (see 6.6), never by a slot count.

### 1.6 Dual Semantics of Storage

Every memory space carries both spatial and temporal semantics:

- **Spatial (capacity and address).** A buffer occupies the local row-address interval `[base_row, base_row + rows)`. Bank membership is derived from the row address through the mapping declared in the configuration, by default `bank(row) = row / rows_per_bank`, so one logical buffer may span several banks. Capacity is a legality question, checked per bank at peak by rule R5, and never enters the simulator's cycle accounting.
- **Temporal (port contention).** Each access expands over its address interval into read or write row requests against one or more banks. Concurrent requests mapped to the same bank and the same direction are arbitrated by the priority declared in the configuration; losers are deferred, and the resulting stall is attributed by the engine to the point of contention (see 6.6).

### 1.7 Role of the Hardware Configuration

The hardware configuration describes the structural parameters and calibration corrections of the target NPU. It takes no part in IR semantic correctness, but it determines the numbers in a performance prediction:

- the verifier uses it to check legality (R1 connectivity, R5 capacity);
- the cost model uses it to compute each op's Quote;
- the simulator uses it to derive resource timelines.

Running the same IR against a different configuration leaves semantics unchanged and the performance prediction different. The verifier and the simulator must share one configuration; they must not operate on different hardware assumptions.

---

## 2. IR Semantics

### 2.1 Common Contract

Ops with side effects obey a common contract:

- consume 0..N `!perf.token` values, with token dependencies written inside brackets;
- produce exactly one completion token;
- carry the placement attribute `resource = #perf.res<kind, index>`;
- distinguish read and write memref operands explicitly.

Completion uses a single-token model: one token means every access this op makes to every relevant memory has completed. This is a conservative model.

### 2.2 `perf.alloc`

Produces a root buffer, which is the root of alias analysis (see chapter 3):

```mlir
%buf = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
```

`#perf.space<name, base_row, rows>` states that the buffer occupies the local row-address interval `[base_row, base_row + rows)` inside space `name`. Shape and element type are carried by the memref type and are not duplicated as attributes. Bank is not part of the type; bank membership is derived from the row address through the configuration's bank mapping.

The verifier checks two things: that `rows` agrees with memref shape × element width ÷ the configuration's `row_width_bytes` (rounded up), and that the interval does not exceed the capacity of the space.

Only static row-address intervals are accepted, with `base_row` and `rows` constant, which makes bank membership statically decidable.

### 2.3 `perf.dma_load` and `perf.dma_store`

Explicit transfers, with direction distinguished by the op name:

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

Requirements:

- the `dst` of `dma_load` must be an on-chip memref carrying `#perf.space`, and the `src` of `dma_store` must be on-chip;
- `bytes` feeds the cost model and validation, and must agree with memref shape × element width;
- layout information needed to model burst, bank and strided access is taken from the memref type;
- a transfer is two-sided: `dma_load` raises an external bus read demand together with an on-chip bank write demand, and `dma_store` raises an on-chip bank read demand together with an external bus write demand. The two sides are parallel bottlenecks and must never be summed serially (see 6.7).

### 2.4 `perf.matmul`

One systolic-array instruction-pair fused into a single op: the preload phase (fill B/D into the PE weight/accumulator slots) followed by the compute phase (stream A past the resident weights, accumulating into the PE registers), with an optional final writeback phase (drain the PE registers to SRAM). This op replaces the older `array_init` + `compute` pair; the two phases are one array occupancy, not two.

```mlir
// Full form: bias preload, writeback to acc.
%c0 = perf.matmul %spad_a, %spad_b, %acc_d, %acc_c [%la, %lb, %ld] {
  m = 16, n = 16, k = 16,
  accumulate = "fresh",       // COMPUTE_AND_FLIP: acc starts from D
  preload = "bias",           // D is streamed in from SRAM
  writeback = true,
  activation = "none",        // output transform: none/relu/igelu/softmax
  scale = 1.0,                 // scale factor (accType -> inputType)
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 32, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token

// Zeros preload, no writeback (an intermediate slice of a K-chain).
%c1 = perf.matmul %spad_a, %spad_b, %acc_c [%la, %lb, %c0] {
  m = 16, n = 16, k = 16,
  accumulate = "continue",    // COMPUTE_AND_STAY: keep the resident acc
  preload = "zeros",          // no D operand, zeros are synthesized
  writeback = false,
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token
```

Attributes:

- `m`, `n`, `k`: the true execution granularity of this instruction. All three must be positive. On a per-instruction target (`k_mode = "per_instr"`), `k` must not exceed the array's `block_k` (= mesh_rows x tile_rows); a larger logical K is emitted as a K-chain of `matmul`s by the compiler, never split by the simulator.
- `accumulate`: `"fresh"` (the resident accumulator is seeded from the preload D source) or `"continue"` (the resident accumulator carries over from the previous matmul along the token chain).
- `preload`: `"zeros"` (D is synthesized, no SRAM read) or `"bias"` (the D operand is streamed from SRAM, raising a bank read).
- `writeback`: whether this instruction includes the final result writeback stage (PE registers -> SRAM).
- `activation`: optional, the output transform mode, `"none"` (default) | `"relu"` | `"igelu"` | `"softmax"`. Only effective when `writeback = true`; `relu` is combinational, `igelu`/`softmax` are fixed-point polynomial/shift-approximation nonlinear circuits (an FFU), whose latencies differ and are given by the target parameter `activation_latency`.
- `scale`: optional, the accType -> inputType scale factor, default 1.0. Only effective when `writeback = true`.
- `dataflow`: optional. When omitted, the configuration's fixed dataflow applies; when given explicitly, the value must be one of the configuration's `supported_dataflows`.

Operands: `A` and `B` come from the spad space; the optional `D` operand (bias/preload source) and the `C` result come from the acc space. The operandless-D form (preload = "zeros") declares no Read effect on D and creates no RAW edge.

Execution semantics: the resident PE accumulator is seeded by the preload phase (`zeros`, or the D operand when `preload = "bias"` and `accumulate = "fresh"`), then the compute phase accumulates `PE += A x B`. When `accumulate = "continue"`, the resident accumulator is the result of the previous `matmul` on the token chain, and its origin must be traceable (rule R6).

This yields the rule governing C's SRAM traffic: **C is read only by a bias-preload D operand and written only by writeback.** A matmul never raises a C bank read outside its D operand. This is a structural fact,
not a special case driven by an attribute.

Physical composition of writeback (the resolution of Finding 2): after the acc values drain out of the PEs, they pass through a fixed processing pipeline — activation (an FFU fixed-point approximation, or combinational ReLU) → scale (floating-point scaling) → clip (accType → inputType) → the acc SRAM write path. These stages occupy no resource, produce no token, and have no independent lifecycle; they are intrinsic latencies on the acc read-out data path. The writeback phase window is therefore:

```
max(n, bound) + acc_scale_latency + activation_latency + acc_latency + mesh_output_delay
```

where `max(n, bound)` is the lower bound of the n-row drain itself, and `acc_scale_latency`, `activation_latency`, `acc_latency`, `mesh_output_delay` are all named target parameters. Activation is not an independent op — it is an attribute inside the writeback data path, not a resource that IR placement can reference or a demand can occupy.

A and B input accesses bind to the array input window, the D preload binds to the preload window, and the C writeback binds to the writeback window; all are expressed at SRAM row request granularity (see 6.1).

Instruction granularity is the compiler's responsibility: the simulator must not split `k = 1024` into 64 instances of `k = block_k`. If the target ISA has an instruction granularity of `block_k`, the compiler
must emit that many matmuls.

### 2.5 `perf.token.init`

Produces an initial token and takes no operands. This op and loop-carried tokens must not be removed by DCE.

---

## 3. Alias Model

### 3.1 Root Buffers and Views

- A **root buffer** is produced by `perf.alloc` and carries a concrete memory space, a row-address interval, and an alloc site.
- A **view** is produced by `memref.subview`, `reinterpret_cast` and similar ops. It must be statically traceable to a unique root and must yield a static byte interval, which the configuration's row width converts into a row interval.

Hard constraints: roots are never merged; a view must be traceable to a unique root; when the root or the interval cannot be determined statically, the verifier rejects the program.

### 3.2 Conflict Test

Given two accesses `u` and `v`:

```text
conflict(u, v) ⟺ root_u == root_v ∧ [a_u, b_u) ∩ [a_v, b_v) ≠ ∅
```

Distinct roots never conflict; within one root the test reduces to interval intersection.

### 3.3 Bank Contention Is a Separate Dimension

Two accesses contend for bank `b` exactly when both of their row-address intervals cover `b` after the configured mapping and the directions agree, or when the bank is single-ported and the directions are arbitrary.

Buffers with distinct roots may well map to the same bank. That is not a conflict, since they carry no data dependency; it is contention in the performance dimension, resolved by engine arbitration (see 6.6).

### 3.4 Alignment with Generic MLIR Passes

Ordering truth is: SSA use-def for immutable values, tokens for mutable memory. MemoryEffects exist only to keep generic passes from mishandling side-effecting ops; they are not the ordering truth.

An op carrying tokens must therefore:

- declare correct read and write MemoryEffects;
- not be reordered by generic canonicalize, CSE, DCE or LICM according to text order or effect order;
- be reordered only by the dialect's own scheduling passes, and only while respecting the partial order.

---

## 4. Verification Rules

In the rules below, the partial order `≺` is the transitive closure of SSA use-def and token use-def (see 1.2).

### R1 Reachability

For every op, the memory space holding each of its memref operands must lie within the connectivity of that op's placement resource. Bank is derived from the address and takes no part in the connectivity test.

### R2 Acyclicity

The token partial order must be acyclic, including `iter_args` carry edges.

### R3 Schedule Legality

The schedule on every resource must be a linear extension of the partial order `≺`. Without a `perf.schedule` annotation the schedule is taken from the default rule in 1.4; with an annotation it is taken from the annotation.

A violation manifests as replay deadlock: by the readiness condition in 6.5 the op at the queue head waits for a predecessor to complete, while that predecessor can never issue because it is not at a queue head. R3 turns this class of runtime hang into a compile-time rejection.

The rule constrains only conflicts in which a write participates. Pure read conflicts carry no data dependency, so their order is purely a performance dimension and is left as search space for the schedule. Port and bank contention is arbitrated by priority in the engine and belongs to the same dimension.

### R4 Write Conflict

If two accesses conflict (see 3.2), at least one is a write, and the two are incomparable under the partial order, the program is rejected.

### R5 Capacity (Per-Bank Peak)

Whether two buffers may be live at the same time is decided by the partial order, independent of text order. R5 must hold conservatively over every legal linear extension of the partial order: the looser the partial order, the larger the set that may be simultaneously live, and the more conservative the check.

The check proceeds as:

1. derive from the partial order an upper bound on the set of buffers that may be live at any instant (maximum antichain, or interval-overlap formulation);
2. project each live buffer onto per-bank row occupancy through its row-address interval and the configuration's bank mapping;
3. verify, for **every bank** of every memory instance, that the rows the live set maps onto that bank sum to no more than `rows_per_bank`.

Checking only the total capacity of a space is insufficient. When the total fits but the peak on one bank does not, a banked scratchpad cannot realize that buffer plan.

### R6 Array State Provenance

The resident PE accumulator state of every `perf.matmul` must have an origin:

- with `accumulate = "fresh"`, the origin is its own preload phase (the D operand, or synthesized zeros), which is self-contained and always legal;
- with `accumulate = "continue"`, walking back along the token chain must reach another `perf.matmul` on the same array resource. Accumulating onto array register state of unknown provenance is not allowed.

In addition, a `matmul` whose preload phase overwrites the PE register state (`accumulate = "fresh"`) must be ordered against the previous tile's writeback: that writeback must complete before the preload begins. This WAR dependency is carried by the token partial order, and its absence is a rejection. A K-chain (`accumulate = "continue"` slices) is exempt from this WAR check between its own slices, since the resident accumulator is the chain's whole point.

### Rules and the Schedule

R1, R2, R4 and R5 depend only on the partial order. Replacing `perf.schedule` does not require re-verifying those four; it requires only verifying that the new schedule is still a legal linear extension (R3).

---

## 5. Hardware Configuration

### 5.1 Hardware Description

The configuration describes structure only and supplies no complete cycle formula. It is carried by a single `perf.target_def` (`#perf.target`), holding the physical structural parameters and the calibration corrections inline — `memory_spaces`, `executors`, `links` and `prior` all sit in the same attribute.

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

Note: the four physical writeback latency parameters (`acc_scale_latency`, `activation_latency`, `acc_latency`, `mesh_output_delay`) are the target-state naming. Current fixtures still approximate them with the two small constants `acc_read_scale_cycles` and `acc_read_act_cycles`; the two are not equivalent — the spec takes these four named parameters as authoritative.

### 5.2 Deriving the Contract

- The vocabulary of executors, links and bank ports is not written by hand; it is derived from the target definition (`#perf.target`, single layer, with `executors`/`links`/`memory_spaces`/`prior` inline). Program IR refers only to `#perf.res<kind, index>`.
- A single target definition must determine exactly one set of resources and parameters — memory-space geometry, link bandwidth, executor expansion and naming, and both per-family configs. There must be exactly one configuration; the verifier and the simulator must not operate on different hardware assumptions.
- A bank port is likewise an arbitration unit that the simulator may model, but it may not be referenced by IR placement; references to storage must be in the offset+size form, for example `#perf.space<"spad", 0, 16>`.
- The array itself must likewise be treated as **two independent arbitration units**, not one. A systolic array's occupancy splits by direction: the **fill** channel (the preload B/D stream and the compute A stream entering the array) and the **drain** channel (the writeback stream leaving the array toward the accumulator) occupy the array in opposite directions and do not exclude each other. Mutual exclusion holds only within one channel: two matmuls may not occupy `fill` at once, but the writeback drain of one matmul may overlap the preload fill of the next. This split is what makes instruction-pipelining overlap an emergent result of arbitration, rather than a hand-coded correction.

## 6. Simulation Model

### 6.1 The Demand-Ledger Model

The simulator does one thing: **hang every op's demand onto the timeline by token-readiness time and let arbitration proceed cycle by cycle**. Overlap is an emergent result of arbitration, not a special case.

- The cost model is a pure function `(op, target) -> Quote`: no queueing state, no arbitration knowledge. Every quoted cycle count is a contention-free nominal.
- A demand is immutable hand-over data from the cost model; how it lands on a resource timeline is the resource's intrinsic arbitration, not the cost model's concern.

### 6.2 Two Settlement Modes

| Settlement mode | Timing | Applicable resources | Semantics |
|---|---|---|---|
| Queue-exclusive | Settled at declaration, whole-span exclusive | DMA channels (`max_outstanding` concurrent slots) | First-come-first-served, whole-span mutual exclusion |
| Cycle-by-cycle | Hung at declaration, settled on the timeline | bank ports, `dram_bus` | Preemptive arbitration by priority, cycle by cycle |

Occupancy is recorded as **granted fragments** — a preempted request fragments its occupancy, never a single interval that would over-count the cycles it was pushed out.

### 6.3 Interleaved Declaration at Phase Granularity

The simulator advances phase by phase: an op becomes ready → declare its first phase; a phase completes → declare the next; the last phase completes → mark the op done and wake successors.

Declaration invariant: a phase's `window_start` is never earlier than the declaration instant; the timeline never rewrites settled history (no rollback, no invalidation, no versioning).

`actual_start = max(window_start, queue-head service instant)`; queue wait does not occupy the resource — accounting starts only from `actual_start`.

### 6.4 Exact Fast-Forwarding

`k = min(each winner's remaining span, time to the next event)`; the winner is constant within the window, so granting k cycles at once is equivalent to granting cycle by cycle.

### 6.5 Readiness and Schedule

The simulator replays the compiler's order and introduces no dynamic scheduling of its own. Without a `perf.schedule` annotation, ops on the same in_order resource replay in block program order (the default rule in 1.4); with an annotation, the annotation is used (R3 already guarantees it is a linear extension of the partial order).

An op is ready exactly when all of its token predecessors have completed and it sits at the head of its resource queue. A violation of the readiness condition manifests as replay deadlock (see R3).

### 6.6 Arbitration Priority

Judged by (priority group, declaration sequence); the smaller group wins, ties broken by declaration sequence. Role groups: `execute`(0) > `dma_load`/`dma_store`(1) > `zero_writer`(2).

### 6.7 Two-Sided Transfers

`dma_load`/`dma_store` are two-sided transfers: the bus side and the bank side are parallel bottlenecks, each declared as a cycle-by-cycle demand landing on its own resource, never summed serially. The window is `max(bus side, bank side)`.

---

## 7. Acceptance Criteria

Acceptance has three levels:

1. **Per-module error.** Compare DMA, array, bank arbitration, bubbles and writeback against the reference implementation separately, rather than comparing only total cycles.
2. **Error across a stated coverage range.** Report mean and maximum error within a stated range of workloads, dataflows, array sizes and tile sizes.
3. **Ranking confidence.** Promise that a ranking is reliable only when the predicted difference between two schedules exceeds the calibration uncertainty.

The target is no more than 10% error on key scenarios, and it must always be stated together with its coverage range. The specification does not require that any two schedules be ranked consistently.

---

## 8. Supported Scope

### 8.1 IR

`perf.alloc`, `perf.token.init`, `perf.dma_load`, `perf.dma_store`, `perf.matmul`, `perf.fence`.

### 8.2 Hardware

One systolic array; a fixed OS dataflow; a banked scratchpad and accumulator, with row-address intervals, bank mapping and priority arbitration on ports; one DMA read channel; one DMA write channel; fixed DRAM latency and bandwidth.

### 8.3 Simulation

A single completion token; mutual exclusion expressed through phase chains and the four demand landing modes; interleaved declaration at phase granularity; the `start`, `free_at` and `done` timestamps; per-instance event-driven replay; cycle-by-cycle priority arbitration on bank ports with exact fast-forwarding.

---

## 9. Gemmini Correlation Study

### 9.1 Role of Each Reference Tool

| Tool | Use |
|---|---|
| Spike | Functional correctness only; never a performance reference |
| Verilator / VCS | Primary cycle-accurate calibration source |
| FireSim | Cycle-accurate comparison for larger end-to-end workloads |
| Genus / Innovus | Area, frequency and power data; outside this simulator's scope |

Gemmini's storage contract, arbitration rules and compute access-stream generation are documented in `gemmini-target-profile.md`, which is authoritative for configuration instances.

### 9.2 The Correlation Loop

1. Pick a kernel, starting from a 64×64×64 matmul.
2. Generate IR and a schedule with this compiler, run this simulator, and obtain `C_sim`.
3. Construct an equivalent computation on Gemmini, run Verilator, VCS or FireSim, and obtain `C_rtl`.
4. Compare DMA, array, bank arbitration, bubbles and writeback separately.
5. Correct the Quote and the configuration.
6. Report the error within a stated coverage range.

There are two ways to construct the equivalent computation. The end-to-end route has this compiler emit Gemmini RoCC code and run it under a cycle-accurate simulator; it is the strictest and the most work. The hand-written route writes Gemmini C code whose tile, DMA and compute order mirrors the schedule in this IR, which suits quick calibration.

### 9.3 Order of Error Attribution

1. DMA fixed latency and bandwidth.
2. SRAM row request streams and bank/port arbitration, including A/B/C priority on one bank and DMA against the array.
3. Byte counts and ports of the matmul preload (bias D) and writeback streams.
4. Array stream and initiation interval, and the `first_mac`/`last_mac` cadence.
5. Transposer and OS row-order corrections.
6. Cross-resource bubbles.

---

## 10. Rationale for a Native MLIR Implementation

| Rationale | Detail |
|---|---|
| The simulator needs IR structure | `scf.for`, `iter_args`, tokens and schedules are all native MLIR information |
| Verifier and simulator share analyses | Partial order, buffer provenance and resource placement need not be written twice |
| The schedule is an IR attribute | Autotuning a new schedule stays within one process |
| LoopRegion analysis is reusable | Steady-state fast-forwarding depends on structured loop information |
| The cost model attaches as an interface | `CostModelInterface` binds directly to ops and to the target backend |
| The contract is shared with code generation | One compilation result can lower to real hardware and also feed the simulator |

The implementation shape that follows: event-driven replay preserves semantics in irregular regions, structured analysis fast-forwards regular regions for speed, and compiler, verifier and simulator share one IR and one hardware model.

---

## Appendix A. Complete Example

### A.1 Hardware Configuration (target.mlir)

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

### A.2 Program (input.mlir)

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
