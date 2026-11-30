// Calibration priors for the A1 K-chain anchor. The base gemmini16_os target
// reproduces single-tile total cycles with fixed_latency alone, but the
// K-chain exposes fixed per-instruction costs (RoCC issue + array fill/drain)
// that a single tile hides in the pipeline. These corrections are extracted
// from the RTL golden record (golden.json) and shared across the family.

perf.prior_def @gemmini16_os_a1 #perf.prior<
  version = 4,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    extra_fill_cycles = 30, extra_drain_cycles = 0,
    extra_preload_cycles = 0, extra_writeback_cycles = 0,
    host_issue_cycles = 0
  >
>
