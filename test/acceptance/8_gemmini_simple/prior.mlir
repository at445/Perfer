// Simulation priors for the gemmini16_os machine family: calibration
// corrections produced by aligning the simulator against Gemmini RTL ground
// truth (Verilator, GemminiRocketConfig). All corrections start at zero —
// they are filled in from fenced RTL runs (calibration/gemmini) and shared
// unchanged across design points of this family.

perf.prior_def @gemmini16_os_base #perf.prior<
  version = 4,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    extra_fill_cycles = 0, extra_drain_cycles = 0,
    extra_preload_cycles = 0, extra_writeback_cycles = 0,
    host_issue_cycles = 0
  >
>
