// Simulation priors for the gemmini16_os machine family: calibration
// corrections produced by aligning the simulator against Gemmini RTL ground
// truth (Verilator, GemminiRocketConfig). Shared unchanged across design
// points of this family; a DSE sweep must never mutate it per-candidate.
//
// tlb_expectation_cycles = 3: expected TLB translation cost charged per DMA
// op. TLB misses are probabilistic; the deterministic simulator models the
// expectation value. Charged on the host issue channel (Rocket->RoCC
// front-end), so it serializes with instruction issue but overlaps the
// previous DMA's transfer. Swept 0..5 across the five anchors: 3 is the
// global optimum (max|err| = 2.52%, all five cases within ±3%).

perf.prior_def @gemmini16_os_base #perf.prior<
  version = 5,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    host_issue_cycles = 0,
    tlb_expectation_cycles = 3
  >
>
