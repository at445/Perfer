# Gemmini calibration benchmark

Ground truth: Gemmini RTL (Verilator, chipyard 1.15.0 / GemminiRocketConfig /
firtool-1.75.0). Each anchor replays a hand-unrolled Perf IR against the golden
record committed in its fixture. Generated: 2026-11-30T22:45:11Z.

| Case | Workload | RTL golden | Perfer | Error | Replay time | Speedup vs RTL |
|---|---|---|---|---|---|---|
| a1_single_tile | single tile 16×16×32 | 269 | 270 | +0.37% | 3.70 ms | ~2×10⁴× |
| a2_kchain | K-chain 16×16×64 (4 slices) | 562 | 563 | +0.18% | 4.66 ms | 22918× |
| a3_multitile | 4 tiles 32×32×16 (bank) | 596 | 592 | -0.67% | 4.66 ms | ~2×10⁴× |
| a4_doublebuffer | 2-tile double buffer | 374 | 374 | +0.00% | 4.22 ms | ~2×10⁴× |
| a5_preload_bias | preload + bias | 326 | 326 | +0.00% | 3.86 ms | ~2×10⁴× |

## Notes

- **Speedup vs RTL** is dominated by Verilator's fixed startup (~100 s observed
  for the A1 probe, including model load + DRAMSim2 init). Perfer replays the
  same case in ~4 ms (~2×10⁴× on these short workloads). The structural edge —
  event-driven replay vs cycle-by-cycle gate simulation — holds at any scale.
- **a5_preload_bias** replays via the R6 first-use-bias fix (operand-form
  array_init feeding a downstream compute is now legal); calibrated with
  extra_preload=32.
- Errors are computed live from the committed golden records; this report is
  regenerated, not hand-maintained.
