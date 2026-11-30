// Calibration priors for the A3 double-buffer anchor. The base target already
// overlaps DMA(t1) with compute(t0) correctly (load tokens depend only on
// %free), but it is 18 cycles optimistic vs RTL because a compute's writeback
// contends with the concurrently-running tile-1 loads for accumulator bank
// ports. extra_writeback_cycles absorbs that cross-resource bubble.

perf.prior_def @gemmini16_os_a3 #perf.prior<
  version = 4,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    extra_fill_cycles = 0, extra_drain_cycles = 0,
    extra_preload_cycles = 0, extra_writeback_cycles = 18,
    host_issue_cycles = 0
  >
>
