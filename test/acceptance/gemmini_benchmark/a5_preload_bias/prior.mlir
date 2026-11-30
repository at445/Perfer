// Calibration priors for the A5 preload-with-bias anchor. Reading a bias tile
// from the scratchpad into the PEs (operand-form array_init) costs more than
// the zero-fill path: the 16-row spad read and PE pour are not free. The base
// target under-reports this (294 vs RTL 326); extra_preload_cycles=32 covers
// the bias-read path. Enabled once the R6 first-use-bias fix lets it replay.

perf.prior_def @gemmini16_os_a5 #perf.prior<
  version = 4,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    extra_fill_cycles = 0, extra_drain_cycles = 0,
    extra_preload_cycles = 32, extra_writeback_cycles = 0,
    host_issue_cycles = 0
  >
>
