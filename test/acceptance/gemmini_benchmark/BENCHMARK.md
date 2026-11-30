# Gemmini calibration benchmark

Ground truth: Gemmini RTL (Verilator, chipyard 1.15.0 / GemminiRocketConfig /
firtool-1.75.0). Each anchor replays a hand-unrolled Perf IR against the golden
record committed in its fixture. Generated: 2026-11-30T22:31:09Z.

| Case | Workload | RTL golden | Perfer | Error | Replay time | Speedup vs RTL |
|---|---|---|---|---|---|---|
| a1_single_tile | single tile 16×16×32 | 269 | 270 | +0.37% | 3.98 ms | ~2×10⁴× |
| a2_kchain | K-chain 16×16×64 (4 slices) | 562 | 563 | +0.18% | 5.08 ms | 21024× |
| a3_multitile | 4 tiles 32×32×16 (bank) | 596 | 592 | -0.67% | 5.52 ms | ~2×10⁴× |
| a4_doublebuffer | 2-tile double buffer | 374 | 374 | +0.00% | 4.64 ms | ~2×10⁴× |
| a5_preload_bias | preload + bias (R6 gap) | 326 | blocked | — | — | — |

## Notes

- **Speedup vs RTL** is dominated by Verilator's fixed startup (~100 s observed
  for the A1 probe, including model load + DRAMSim2 init). Perfer replays the
  same case in ~4 ms (~2×10⁴× on these short workloads). The structural edge —
  event-driven replay vs cycle-by-cycle gate simulation — holds at any scale.
- **a5_preload_bias** is blocked by an R6 expressiveness gap (operand-form
  array_init for a first-use bias); RTL truth captured, replay not runnable.
- Errors are computed live from the committed golden records; this report is
  regenerated, not hand-maintained.
