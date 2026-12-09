// Shared prior used by all TargetModel tests.
module attributes {perf.prior = #perf.prior<
  version = 4,
  target_name = "test_prior",
  calibration = #perf.calibration<
    host_issue_cycles = 0, tlb_miss_cycles = 0, page_size = 4096, tlb_entries = 4
  >
>} {}
