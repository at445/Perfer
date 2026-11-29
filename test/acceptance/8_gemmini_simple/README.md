# 8_gemmini_simple — Gemmini calibration anchor (Simple ops level)

This group is the calibration anchor for the README "Simple ops" accuracy
target (±3% on total cycles, golden per-op start/end alignment):

- `target.mlir` — `#perf.target` projection of Gemmini's default
  configuration (DIM=16, OS dataflow, 256 KiB spad / 64 KiB acc, 16 B/cycle
  DRAM bus). DMA `fixed_latency_cycles=38` is calibrated against RTL (see
  below).
- `input.mlir` — single-tile matmul as a straight-line RoCC sequence:
  `mvin A → mvin B → preload(zeros) → compute → mvout C`.
- `prior.mlir` — calibration corrections (currently all zero; the DMA/host
  offset is folded into `fixed_latency_cycles` instead).
- `golden.json` — RTL ground truth with provenance metadata.

## Result

| Metric | RTL golden | Perfer | Error |
|---|---|---|---|
| total_cycles (pipelined) | 269 | 270 | +0.37% |
| compute (c0) duration | 66 (fenced) | 66 | 0 |

Total cycles is within the ±3% Simple-ops target. The systolic-array stream
(compute) matches exactly with no correction.

## How the golden record was produced

RTL ground truth lives outside the build. The probe is
`bareMetalC/perfer_probe.c` in the gemmini-rocc-tests tree (chipyard
submodule), built by `bareMetalC/perfer_probe.mk` into two binaries:

1. **Fenced run** (`perfer_probe_fenced.riscv`): each RoCC instruction is
   fenced and timed with `rdcycle` in isolation (mvin_A=89, mvin_B=97,
   preload=33, compute=66, mvout=78). Used to sanity-check per-op cost.
2. **Unfenced run** (`perfer_probe.riscv`): the same sequence freely
   pipelined; total cycles via `rdcycle` (269) plus Gemmini counter CSRs
   (`LOAD_ACTIVE_CYCLE`=48, `EXE_ACTIVE_CYCLE`=30). This is the acceptance
   number written into `golden.json`.

`fixed_latency_cycles=38` was then chosen to make the replayed pipelined
total match 269 within ±3%.

## Assumptions

- **DMA fixed latency absorbs DRAM-model + host-issue cost.** The fenced
  probe cannot separate Gemmini's TLB/DRAM latency from the Rocket RoCC
  issue overhead, so both are folded into `fixed_latency_cycles`. The value
  is specific to chipyard's simplified DRAM model and is not the bare DRAM
  fixed latency.
- **compute requires no correction** at this level (single tile, no
  overlap); cross-resource bubbles are exercised at the Complex-ops level.

CI consumes `golden.json` only; it never builds Verilator. Regenerate when
the cost model or the Gemmini configuration changes.

## Status

CALIBRATED (Simple ops, single tile). `golden.json` generated from
chipyard 1.15.0 / GemminiRocketConfig / Verilator 5.020. See golden.json
`provenance` for exact commits.
