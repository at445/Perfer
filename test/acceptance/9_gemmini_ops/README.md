# 9_gemmini_ops — extended Simple-ops anchors (beyond the single tile)

This group extends the Gemmini calibration beyond the single-tile anchor
([8_gemmini_simple](../8_gemmini_simple/)) to more workload shapes, still
straight-line IR (steady-state loop fast-forwarding is not yet supported, so
all loops are hand-unrolled). All cases share the same hardware target
(8_gemmini_simple/target.mlir) and calibrate against the same RTL setup
(chipyard 1.15.0 / GemminiRocketConfig / Verilator 5.020).

## Coverage matrix

| Case | Workload | RTL golden | Perfer | Error | Calibration |
|---|---|---|---|---|---|
| 8_gemmini_simple | single tile 16×16×32 | 269 | 270 | +0.37% | fixed_latency=38 |
| a1_kchain | K-chain 16×16×64 (4 slices) | 562 | 563 | +0.18% | + extra_fill=30 |

## A1: K-accumulation chain

`a1_kchain/` computes out[16×16] = A[16×64]·B[64×16] as four k=16 slices:
`preload_zeros → compute_preloaded`, then three `compute_accumulated`, the
last with writeback. This exercises the accumulate path — PE state carried
across compute ops (R6) and the `writeback=false` phase that a single tile
never uses.

### What it revealed

- **The single tile hides per-instruction fixed costs.** The base target
  (fixed_latency=38 alone) replays A1 at 446 cycles vs RTL 562 (-21%). The
  K-chain's four compute ops and longer DMA train expose a per-compute fixed
  overhead (RoCC issue + array fill/drain) that one tile's pipeline absorbs.
- **`host_issue_cycles` is a dead field.** It is declared in `PerfAttrs.td`
  but consumed nowhere in the cost model; sweeping it changed nothing. The
  overhead is therefore folded into `extra_fill_cycles=30` for now. Wiring
  `host_issue_cycles` into per-op issue is the cleaner long-term fix (it
  would spread the cost across all 14 instructions instead of just computes).
- **Fenced probing does not work for K-chains.** Inserting `gemmini_fence`
  between instructions flushes the PE accumulation state, so the fenced
  variant fails its functional check and its per-instruction timings are not
  meaningful. Only the pipelined run is used; per-op isolated decomposition
  is therefore approximate (the writeback cost RTL concentrates in the last
  slice is smeared across all four computes by the flat `extra_fill`).

### Honest assessment

Total cycles match to +0.18%, but the *per-op* timing decomposition is less
faithful than the single-tile case: `extra_fill` is a flat correction that
gets the right total without resolving where each cycle physically goes.
That is acceptable for the Simple-ops total-cycle target but is exactly the
kind of approximation the Complex-ops level (overlap/bubbles) must do better
on. See `a1_kchain/golden.json` for provenance and the calibration note.

## Reproducing

```bash
# A1 golden (requires built chipyard + Verilator, as in 8_gemmini_simple):
CHIPYARD_DIR=/path/to/chipyard bash probe/run_golden_a1.sh   # TODO if scripted
# Replay check:
./build/tools/perf/perf \
  --input=test/acceptance/9_gemmini_ops/a1_kchain/input.mlir \
  --target=test/acceptance/8_gemmini_simple/target.mlir \
  --prior=test/acceptance/9_gemmini_ops/a1_kchain/prior.mlir
# -> total_cycles: 563 (golden 562, +0.18%)
```

The probe source is `probe/perfer_probe_a1.c` (built by `probe/perfer_probe_a1.mk`).
