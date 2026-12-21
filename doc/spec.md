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

The partial order `≺` is the happens-before relation expressed by use-def edges on token-typed values:

$$
\prec = \text{transitive closure}(\text{token use-def})
$$

Only ops that are incomparable under the partial order may execute or be simulated in parallel.

### 1.3 Tokens

`!perf.token` is the unified representation of the happens-before relation. The simulator, verifier and scheduler derive happens-before exclusively from the token graph.

`!perf.token` expresses genuine data and memory dependencies:

- Immutable tensor and scalar values are still passed through SSA operands, but their data dependencies must be explicitly completed with token-typed use-def edges.
- RAW, WAR and WAW dependencies on mutable memrefs and banks must be completed by tokens.
- When a dependency crosses a region boundary, the token must be forwarded through a block argument, `iter_args`, or `scf.yield`; the happens-before relation carried by the token crosses the region boundary with it.
- A token does not express a scheduling preference, such as "I want this to run first."
- A token does not express resource contention order. Resource order belongs to the schedule.

### 1.4 Schedule

A schedule is a total order over the ops on a single resource, supplied by the `perf.schedule` annotation. It is not part of token semantics and may be replaced without affecting IR correctness.

When a module carries no `perf.schedule`, the default schedule on an `in_order` resource is the program text order of the block. This default is part of the specification: the verifier constructs the schedule by this rule on unannotated input, and a compiler that needs any non-program order must state it explicitly with `perf.schedule`. The default rule decides only the relative order within one resource; it creates no cross-resource happens-before.

### 1.5 Resources

A resource is an object with the capacity to serve requests over time. There are three classes:

| Class | Instances | Referenceable by IR placement | Role |
|---|---|---|---|
| Executor | DMA channels, arrays | Yes | Executes ops on a timeline |
| Link | DRAM bus, shared write port | No | Appears only in cost model demands |
| Bank port | Read/write port of each bank | No | Created by the simulator from the memspace declaration |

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

`rows` must agree with the buffer's byte size (converted by the configuration's row width), and the interval must not exceed the space's capacity. Both `base_row` and `rows` must be compile-time constants — only static intervals make bank membership statically decidable.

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

One complete array operation: an optional preload (seed the accumulators), a compute (stream the operands through, `PE += A x B`), and an optional writeback (read the results out to SRAM), all sharing a single array occupancy.

```mlir
// Full form: bias preload (D operand), writeback to acc.
%c0 = perf.matmul %spad_a, %spad_b, %acc_d, %acc_c [%la, %lb, %ld] {
  m = 16, n = 16, k = 16,
  accumulate = "fresh",
  writeback = true,
  activation = "none",        // output transform: none/relu/igelu/softmax
  scale = 1.0,                 // scale factor (accType -> inputType)
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 32, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token

// K-chain relay slice: no D operand, no writeback.
%c1 = perf.matmul %spad_a, %spad_b, %acc_c [%la, %lb, %c0] {
  m = 16, n = 16, k = 16,
  accumulate = "continue",
  writeback = false,
  resource = #perf.res<"array", 0>
} : (memref<256xi8,  #perf.space<"spad", 0, 16>>,
     memref<256xi8,  #perf.space<"spad", 16, 16>>,
     memref<256xi32, #perf.space<"acc", 0, 16>>,
     !perf.token, !perf.token, !perf.token) -> !perf.token
```

Attributes:

- `m`, `n`, `k`: the true execution granularity of this instruction; all three must be positive and must not exceed the target array's per-instruction execution limit; a larger logical problem is emitted by the compiler as multiple instructions (e.g. a K-chain), never split by the simulator.
- `accumulate`: `"fresh"` (the resident accumulator is reseeded) or `"continue"` (not reseeded; the resident value carries over from the previous matmul along the token chain).
- `writeback`: whether this instruction includes the final writeback phase (PE registers -> SRAM).
- `activation`: optional, the output transform applied during writeback, `"none"` (default) | `"relu"` | `"igelu"` | `"softmax"`; only meaningful when `writeback = true`.
- `scale`: optional, the accType -> inputType scale factor, default 1.0; only meaningful when `writeback = true`.
- `dataflow`: optional. When omitted, the configuration's fixed dataflow applies; when given explicitly, the value must be one of the configuration's `supported_dataflows`.

Operands: `A` and `B` come from the spad space, `C` from the acc space. `D` is optional, is the bias data source, and may live in any declared memory space.

Execution semantics: the instruction computes `PE = seed + A x B`. `accumulate` decides whether the PE registers are reseeded; the D operand decides the seed source:

| | D present | D absent |
|---|---|---|
| `"fresh"` | seed = D (bias preload, reads SRAM) | seed = 0 (synthesized by hardware, no SRAM read) |
| `"continue"` | illegal | seed = resident PE (carries over from the previous `matmul`; origin must be traceable, R6) |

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

Tokens are the source of truth for ordering; ordinary SSA operands only pass values. MemoryEffects exist solely to prevent generic passes from mishandling ops with side effects; they are not the source of truth for ordering.

Therefore, an op carrying tokens must:

- declare correct read and write MemoryEffects;
- not be reordered by generic canonicalize, CSE, DCE or LICM according to text order or effect order;
- be reordered only by the dialect's own scheduling passes, and any such reordering must respect the partial order.

---

## 4. Verification Rules

In the rules below, the partial order `≺` is the transitive closure of token use-def edges (see 1.2).

### R1 Reachability

For every op, the memory space holding each of its memref operands must lie within the connectivity of that op's placement resource. Bank is derived from the address and takes no part in the connectivity test.

### R2 Acyclicity and Dependency Coverage

The token partial order over dynamic op instances must be acyclic. For `scf.for`, the verifier distinguishes intra-iteration edges (distance 0) from loop-carried edges (distance ≥ 1); the latter constrain only different iterations. A lexical cycle formed by `iter_args` and `scf.yield` must not be rejected as a dependency cycle.

Every data dependency `p → c` on an immutable tensor or scalar must have a corresponding token path `p ≺ c`.

### R3 Schedule Legality

The schedule on every resource must be a linear extension of the partial order `≺`. Without a `perf.schedule` annotation the schedule is taken from the default rule in 1.4; with an annotation it is taken from the annotation.

A violation manifests as replay deadlock: by the readiness condition in 6.5 the op at the queue head waits for a predecessor to complete, while that predecessor can never issue because it is not at a queue head. R3 turns this class of runtime hang into a compile-time rejection.

The rule constrains only conflicts in which a write participates. Pure read conflicts carry no data dependency, so their order is purely a performance dimension and is left as search space for the schedule. Port and bank contention is arbitrated by priority in the engine and belongs to the same dimension.

### R4 Write Conflict

If two accesses conflict (see 3.2), at least one is a write, and the two are incomparable under the partial order, the program is rejected.

### R5 Capacity (Per-Bank Peak)

Whether two buffers may be live at the same time is decided by the partial order, independent of text order. R5 must hold conservatively over every legal linear extension of the partial order: the looser the partial order, the larger the set that may be simultaneously live, and the more conservative the check.

The check: derive from the partial order an upper bound on the set of buffers that may be live at any instant, project each live buffer onto per-bank row occupancy through its row-address interval, and verify for **every bank** of every memory instance that the rows the live set maps onto that bank sum to no more than the bank's capacity.

Checking only the total capacity of a space is insufficient. When the total fits but the peak on one bank does not, a banked scratchpad cannot realize that buffer plan.

### R6 Array State Provenance

The resident PE accumulator state of every `perf.matmul` must have an origin:

- With `accumulate = "fresh"`, the origin is its own preload phase (the D operand or synthesized zeros). It is self-contained and always legal.
- With `accumulate = "continue"`, walking back along the token chain must reach another `perf.matmul` on the same array resource. Accumulating onto array register state of unknown provenance is not allowed.

In addition, a `matmul` with `accumulate = "fresh"` overwrites the PE registers. Therefore, any other matmul on the same array that is incomparable with it under the partial order constitutes a WAR violation: the preload overwrites the resident state before the other matmul's writeback has completed. This static check is precise for straight-line IR. Coverage of edges carried by `iter_args` in `scf.for` (backtracking a K-chain across iterations) depends on dynamic token analysis and steady-state fast-forwarding, and will be completed as a dedicated follow-up.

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

Note: the latencies of the stages on the writeback path are named target parameters; the spec takes these physical parameters as authoritative.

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
| Queue-exclusive | Settled upon declaration; the entire span is exclusive | DMA channels (`max_outstanding` concurrent slots) | First come, first served; mutual exclusion for the entire span |
| Cycle-by-cycle arbitration | Suspended upon declaration and settled cycle by cycle on the timeline | Bank ports, `dram_bus` | Preemptive cycle-by-cycle arbitration by priority |

Occupancy is recorded as **granted fragments**: a preempted request has its occupancy split into fragments, rather than being recorded as one whole interval that would overestimate its cycles.

### 6.3 Interleaved Declaration at Phase Granularity

The simulator advances with phases interleaved: an op becomes ready → declare its first phase; a phase completes → declare the next; the last phase completes → mark the op complete and wake its successors.

Declaration invariant: a phase's `window_start` is never earlier than the declaration instant; the timeline never rewrites settled history (no rollback, no invalidation, no versioning).

`actual_start = max(window_start, queue-head service instant)`; queue wait does not occupy the resource — accounting starts only from `actual_start`.

### 6.4 Exact Fast-Forwarding

`k = min(each winner's remaining span, number of cycles until the next event)`; the winners remain constant within the window, so granting k cycles at once is equivalent to granting them cycle by cycle.

### 6.5 Readiness and Schedule

The simulator replays the order supplied by the compiler and introduces no dynamic scheduling of its own. Without a `perf.schedule` annotation, ops on the same in_order resource replay in block program order (the default rule in 1.4); with an annotation, the annotation is used (R3 already guarantees that it is a linear extension of the partial order).

`scf.for` preserves iteration semantics: block arguments bind tokens per iteration, and `scf.yield` forwards a token to the next iteration or to the loop result without producing an independent runtime event. Replay resolves predecessors by dynamic instance; it neither treats a lexical backedge as a self-dependency of the current iteration nor serializes all iterations by default.

An op is ready if and only if all of its token predecessors have *released* it and it is at the head of its resource queue (ordinary data dependencies are already covered by R2, so replay does not check them separately). A violation causes replay deadlock (see R3).

Token release occurs at phase granularity rather than op granularity. When a consumer only *writes* a buffer read by the producer (pure WAR reuse), the producer releases it as soon as it has finished reading its inputs; the writeback/drain tail does not delay reuse. When the consumer is a reader (RAW, potentially consuming the producer's output), it still waits for the producer op to complete. The release point is derived from the producer's cost quote. If early release cannot be proven, release occurs when the op completes, preserving conservative behavior.

```text
Example: m0 = matmul a_buf ... writeback = true   // phases: input -> writeback
         la = dma_load %A, a_buf [%m0]            // only writes a_buf (WAR)

  timeline:  |-- m0.input --|------ m0.writeback ------|
                            ^ la may issue here (a_buf fully read)
                                                       ^ not after all of m0 completes

  contrast:  st = dma_store acc_c [%m0]                // reads m0's output (RAW)
             must wait for m0.writeback to complete — the data lands in acc only then.
```

### 6.6 Arbitration Priority

Arbitration is determined by (priority group, declaration sequence): the lower-numbered group wins, and ties are broken by declaration order. The grouping principle is to prevent background traffic from interrupting an array execution already in progress. On Gemmini, this order is instantiated as: array execution > DMA > zero-synthesis write.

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

A single completion token; mutual exclusion expressed through phase chains and demand landing; interleaved declaration at phase granularity; event-driven replay; cycle-by-cycle priority arbitration on bank ports with exact fast-forwarding.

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
