# gemmini_benchmark — Gemmini calibration anchors + aggregated report

All Gemmini RTL calibration anchors live here, flat, one directory per workload. Each `aN_*` case replays a hand-unrolled Perf IR against an RTL golden record committed alongside it, sharing one hardware target
(`target.mlir` here, the `#perf.target` projection of Gemmini's default config: DIM=16 OS, 256 KiB spad / 4 banks, 64 KiB acc, 16 B/cyc DRAM).

Ground truth: chipyard 1.15.0 / GemminiRocketConfig / Verilator 5.020 / firtool-1.75.0. Loops are hand-unrolled (steady-state loop fast-forwarding is not yet supported).

## Coverage matrix

| Case | Workload | RTL golden | Perfer | Error | Calibration |
|---|---|---|---|---|---|
| a1_single_tile | single tile 16×16×32 | 269 | 264 | -1.86% | tlb_expectation=3 (shared prior) |
| a2_kchain | K-chain 16×16×64 (4 slices) | 562 | 567 | +0.89% | tlb_expectation=3 + addr_setup=38 |
| a3_multitile | 4 tiles 32×32×16 (bank pressure) | 596 | 611 | +2.52% | tlb_expectation=3 (shared prior) |
| a4_doublebuffer | 2-tile double buffer (overlap) | 374 | 369 | -1.34% | tlb_expectation=3 (shared prior) |
| a5_preload_bias | preload with bias operand | 326 | 324 | -0.61% | tlb_expectation=3 + bias_pour=24 |

The aggregated, regenerated report (with replay timing and speedup vs RTL) is [BENCHMARK.md](BENCHMARK.md); regenerate with:

```bash
BENCH_OUT=test/acceptance/gemmini_benchmark/BENCHMARK.md \
  bash test/acceptance/gemmini_benchmark/run_benchmark.sh
```

## The anchors

### a1_single_tile — calibration anchor

`mvin A → mvin B → preload_zeros → compute → mvout C`, one 16×16 tile. Establishes the base target: the systolic compute stream (66 cycles) matches RTL **exactly, with no correction**. The DMA-side correction has been split into two orthogonal parts: `fixed_latency_cycles=38` on the DMA executor (approximating DRAM-side fixed cost) and `tlb_expectation_cycles=3` in the shared family prior (the expected TLB translation cost per DMA op, charged on the host issue channel). The probe/evidence chain is in `probe/`.

### a2_kchain — K-accumulation chain

​	out[16×16] = A[16×64]·B[64×16] as four k=16 slices (`preload_zeros` + `compute_preloaded`, then three `compute_accumulated`, last with writeback).
​	The per-compute fixed cost that a single tile hides in the pipeline (the RTL `preload_zeros` instruction's array-address-controller occupancy before each `compute_accumulated`) is modelled structurally: `addr_setup_cycles=38` on the array executor, charged only on the three `accumulate="continue"` matmuls (slice 0 is `fresh` and seeds the PEs, so it carries no address setup). The value 38 derives from the residual: with `addr_setup=0` the case lands at 447 vs golden 562 (−115 cycles), and 115 / 3 continue slices ≈ 38.3, which rounds to 38 with a −1 cycle remainder (−0.18%). This is an ISA-semantic correction, not a per-case patch — a target whose compute instruction carries its own output address would set it to 0. Also shows that fenced probing breaks the PE accumulation chain, so only the pipelined run is used and per-op decomposition is approximate.

### a3_multitile — multi-tile bank pressure

out[32×32] = A[32×16]·B[16×32] as four independent tiles, one writeback compute each. The four tiles' DMA fills and array reads share the 4-bank scratchpad. With the shared prior (tlb=3) it lands at 611 vs golden 596 (+2.52%): this case has 8 DMA ops (4 loads + 4 stores), the highest DMA density of the five anchors, so the serial host-issue channel queues the most TLB phases here. The theoretical ceiling is +24 (8 × 3 fully serial); the actual +15 shows 9 cycles were absorbed by overlap with DMA transfers. The residual is the price of a machine-family-wide TLB expectation, not a per-case misfit: a3's DRAM addresses likely have better page locality than the expectation assumes, but there is no RTL TLB counter evidence to justify a workload-specific value, and giving it one would violate the prior's design contract (shared unchanged across design points).

### a4_doublebuffer — double-buffered overlap

Two independent tiles with tile-1 DMA loads issued independently of compute(t0), so `load(t1)` overlaps `compute(t0)`. The overlap model is structurally correct for free (load tokens depend only on `%free`). The residual -5 cycles (-1.34%) is within the Simple-ops tolerance. The earlier hypothesis that writeback contends with concurrent fills for acc bank ports is not falsified by this residual, but it is small enough that no separate correction is warranted at this level; it remains a candidate mechanism for the Complex-ops bubble work.

### a5_preload_bias — preload with bias

out = A·B + D, where `preload(D, C)` reads a bias tile into the PEs (operand-form `array_init`). The bias-preload fill path costs more than zero-synthesis: D must be read out of the accumulator SRAM and poured into the PE registers across the array's fill channel. This is modelled structurally as `bias_pour_cycles=24` on the array executor, charged only on `preload="bias"` fills. Together with the TLB correction on its two DMA ops (2×3=6), this replaces the earlier flat `extra_preload=32` patch with two physically attributed corrections; the residual -2 cycles (-0.61%) is within noise.

## Calibration parameters (orthogonal by mechanism)

| Correction | Scope | Physical meaning |
|---|---|---|
| fixed_latency=38 | global (DMA executors) | DRAM-side fixed cost approximation; will be retired by a Ramulator-grade DRAM model |
| tlb_expectation=3 | machine family (shared prior) | expected TLB translation cost per DMA op, on the host issue channel |
| addr_setup=38 | array executor, continue matmuls only | ISA semantic: RTL's preload instruction's address-controller occupancy before compute_accumulated |
| bias_pour=24 | array executor, bias preloads only | fill-channel pour cost of reading D from acc SRAM into the PE registers |

## Assumptions

- `fixed_latency` is specific to chipyard's simplified DRAM model, not a bare DRAM latency; the TLB component has been split out into the prior. A Ramulator-grade DRAM timing model is a separate, later effort and will not absorb the TLB correction (Ramulator sees physical addresses only).
- `tlb_expectation_cycles` models the *expectation* of a probabilistic TLB miss, not the miss itself. The expectation is necessarily wrong per-workload: it under-charges page-locality-poor cases (a1) and over-charges page-locality-rich ones (a3). The structural upgrade path is a page model (page_size + DMA address stride deriving hit/miss per op), which **would let a3's same-page accesses hit for free**; that requires DRAM addresses on DMA ops and RTL TLB counter evidence to validate, and is deferred until the Ramulator integration brings real address streams.
- Total cycles is the asserted metric at this level; per-op counter occupancy alignment is deferred to Complex ops.
