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
| a2_multitile | 4 tiles 32×32×16 (bank pressure) | 596 | 592 | -0.67% | none (base target) |
| a3_doublebuffer | 2-tile double buffer (overlap) | 374 | 374 | 0.00% | + extra_writeback=18 |
| a4_preload_bias | preload with bias operand | 326 | **blocked** | — | R6 expressiveness gap |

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

## A2: multi-tile (bank pressure)

`a2_multitile/` computes out[32×32] = A[32×16]·B[16×32] as four independent
16×16 output tiles, one `compute_preloaded` (k=16, writeback) each — no
K-chain, so the fenced probe stays functional. The four tiles' DMA fills and
array reads share the 4-bank scratchpad (low interleave), producing the
bank-port contention a single tile never sees.

### What it revealed

- **No calibration needed.** The base `gemmini16_os` target (fixed_latency=38
  alone, the same one the single tile uses) replays A2 at 592 vs golden 596
  (-0.67%). The A1 `extra_fill=30` correction is **specific to writeback=false
  intermediate computes** in a K-chain; here every compute writes back, and the
  writeback phase covers the per-compute fixed cost that A1 had to add
  explicitly. This cleanly separates the two corrections: DMA latency is global,
  the fill overhead is K-chain-specific.
- **R4 forces store ordering.** The four `dma_store`s write disjoint regions of
  one DRAM memref, so the IR serializes them with a token chain (`%s00 → %s01 →
  %s10 → %s11`). The four Gemmini `mvout`s are actually issued independently;
  the serialization is an artifact of R4's same-buffer rule, not of the
  hardware. The store tail dominates the end of the timeline either way.
## A3: double-buffered 2-tile pipeline (overlap)

`a3_doublebuffer/` runs two independent tiles with the tile-1 DMA loads issued
**without** depending on tile-0's compute, so `load(t1)` overlaps `compute(t0)`
in hardware. This is the first anchor with real cross-resource overlap and
bubbles — the thing the Complex-ops level is about, exercised here in
straight-line IR.

### What it revealed

- **The overlap model is structurally correct.** Expressing the tile-1 loads as
  depending only on `%free` (not on `%c0t`) makes the replay overlap them with
  compute0 for free: the loads start at cycle 0 in parallel with the array work.
  No special casing needed — token independence is the whole mechanism.
- **But the model is optimistic about cross-resource bubbles.** Base target
  lands at 356 vs golden 374 (-4.8%, outside the ±3% Simple-ops line). The gap:
  a compute's writeback contends with the concurrent tile-1 DMA fills for
  accumulator bank ports, and the cost model does not price that contention
  during overlap. `extra_writeback_cycles=18` absorbs it (374, +0.00%).
- **This is the first genuinely cross-resource correction** — unlike A1's
  extra_fill (a per-op fixed cost) or the global DMA latency, A3's correction
  only exists because two resources are active at once. It is the small-scale
  preview of the Complex-ops bubble problem.

## A4: preload with bias operand — BLOCKED (R6 gap)

`a4_preload_bias/` computes out = A·B + D where `preload(D, C)` reads a bias
tile into the PEs instead of synthesizing zeros. The RTL ground truth was
captured fine (pipelined total=326, functional-verified), but **the case
cannot be replayed**: R6 (`ArrayStateVerifier`) rejects it.

The gap, precisely: spec §148 allows an array_init operand to pour "existing
partial sums **or a bias**" into the PEs, but the R6 WAR check requires *every*
operand-form array_init to be ordered after a writeback-producing compute on
the token chain. A first-use bias preload has no preceding compute, so R6
rejects it — even seeding a zeros array_init first does not help (R6 wants a
compute, not an init). The fix is for R6 to distinguish *operand = previous
tile's partial sums* (needs the WAR ordering) from *operand = independent
bias* (does not). That is a compiler change, deliberately out of scope for a
calibration pass.

This is recorded as a **regression-pinned gap**, not silently dropped:
`fixture_gemmini_ops_a4_blocked_by_r6` is a negative test that passes only
while R6 still rejects the bias form. The day R6 is fixed, that test fails —
the explicit signal to add the real replay assertion against the captured
golden (326). See `a4_preload_bias/golden.json` → `blocking_gap`.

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
