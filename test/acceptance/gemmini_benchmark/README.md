# gemmini_benchmark — Gemmini calibration anchors + aggregated report

All Gemmini RTL calibration anchors live here, flat, one directory per
workload. Each `aN_*` case replays a hand-unrolled Perf IR against an RTL
golden record committed alongside it, sharing one hardware target
(`target.mlir` here, the `#perf.target` projection of Gemmini's default
config: DIM=16 OS, 256 KiB spad / 4 banks, 64 KiB acc, 16 B/cyc DRAM).

Ground truth: chipyard 1.15.0 / GemminiRocketConfig / Verilator 5.020 /
firtool-1.75.0. Loops are hand-unrolled (steady-state loop fast-forwarding is
not yet supported).

## Coverage matrix

| Case | Workload | RTL golden | Perfer | Error | Calibration |
|---|---|---|---|---|---|
| a1_single_tile | single tile 16×16×32 | 269 | 270 | +0.37% | fixed_latency=38 |
| a2_kchain | K-chain 16×16×64 (4 slices) | 562 | 563 | +0.18% | + extra_fill=30 |
| a3_multitile | 4 tiles 32×32×16 (bank pressure) | 596 | 592 | -0.67% | none (base target) |
| a4_doublebuffer | 2-tile double buffer (overlap) | 374 | 374 | 0.00% | + extra_writeback=18 |
| a5_preload_bias | preload with bias operand | 326 | 326 | 0.00% | + extra_preload=32 |

The aggregated, regenerated report (with replay timing and speedup vs RTL) is
[BENCHMARK.md](BENCHMARK.md); regenerate with:

```bash
BENCH_OUT=test/acceptance/gemmini_benchmark/BENCHMARK.md \
  bash test/acceptance/gemmini_benchmark/run_benchmark.sh
```

## The anchors

### a1_single_tile — calibration anchor

`mvin A → mvin B → preload_zeros → compute → mvout C`, one 16×16 tile.
Establishes the base target: the systolic compute stream (66 cycles) matches
RTL **exactly, with no correction**; only `fixed_latency_cycles=38` is
calibrated (it absorbs DMA TLB/DRAM-model + RoCC host-issue overhead, see
assumptions in `a1_single_tile/golden.json`). The shared `target.mlir` lives
at this directory's top level; the probe/evidence chain is in `probe/`.

### a2_kchain — K-accumulation chain

out[16×16] = A[16×64]·B[64×16] as four k=16 slices (`preload_zeros` +
`compute_preloaded`, then three `compute_accumulated`, last with writeback).
Exposes the per-compute fixed cost a single tile hides in the pipeline
(base target: 446 vs golden 562, −21%), corrected with `extra_fill=30`. Also
shows that fenced probing breaks the PE accumulation chain, so only the
pipelined run is used and per-op decomposition is approximate.

### a3_multitile — multi-tile bank pressure

out[32×32] = A[32×16]·B[16×32] as four independent tiles, one writeback
compute each. The four tiles' DMA fills and array reads share the 4-bank
scratchpad. **No calibration needed** (592 vs 596, −0.67%): every compute
writes back, so the writeback phase covers the per-compute fixed cost the
K-chain had to add explicitly — cleanly separating the global DMA correction
from the K-chain-specific fill correction.

### a4_doublebuffer — double-buffered overlap

Two independent tiles with tile-1 DMA loads issued independently of
compute(t0), so `load(t1)` overlaps `compute(t0)`. The overlap model is
structurally correct for free (load tokens depend only on `%free`), but the
base target is optimistic about cross-resource bubbles (356 vs 374, −4.8%):
a compute's writeback contends with concurrent fills for acc bank ports.
`extra_writeback=18` absorbs it — the first genuinely cross-resource
correction, a small preview of the Complex-ops bubble problem.

### a5_preload_bias — preload with bias

out = A·B + D, where `preload(D, C)` reads a bias tile into the PEs
(operand-form `array_init`). This case **drove an R6 verifier fix**: R6 used to
reject any operand-form `array_init` that lacked a writeback-producing compute
ordered before it, which wrongly blocked first-use bias preloads (spec §148
explicitly allows a bias operand). R6 now only flags a genuinely *unordered*
compute — one that neither precedes the init nor consumes its fresh PE state
downstream — so a bias preload feeding its own compute is legal, while true
WAR violations are still caught (the `violations` fixture stays red). The
captured RTL golden (326) then calibrated with `extra_preload=32` (the
bias-read path costs more than zero-fill) to 0.00%.

## Calibration parameters (orthogonal by mechanism)

| Correction | Scope | Physical meaning |
|---|---|---|
| fixed_latency=38 | global | DMA TLB + DRAM-model + RoCC host-issue latency |
| extra_fill=30 | a2 only | per-compute fixed cost when writeback=false |
| extra_writeback=18 | a4 only | writeback vs concurrent-load acc-port contention |
| extra_preload=32 | a5 only | spad bias read + PE pour for operand-form array_init |

## Assumptions

- DMA fixed latency folds in DRAM-model + host-issue cost; it is specific to
  chipyard's simplified DRAM model, not a bare DRAM latency. (Ramulator-grade
  DRAM timing is a separate, later effort.)
- Total cycles is the asserted metric at this level; per-op counter occupancy
  alignment is deferred to Complex ops.
