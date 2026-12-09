// Simulation priors for the systolic_npu_v1 machine family. These are
// calibration corrections produced by alignment against RTL ground truth;
// a DSE sweep shares this file unchanged across all design points.

perf.prior_def @systolic_npu_base #perf.prior<
  version = 4,
  target_name = "systolic_npu_base",
  calibration = #perf.calibration<
    host_issue_cycles = 0, tlb_miss_cycles = 0, page_size = 4096, tlb_entries = 4
  >
>
