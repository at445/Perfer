// Simulation priors for the gemmini16_os machine family: calibration
// corrections produced by aligning the simulator against Gemmini RTL ground
// truth (Verilator, GemminiRocketConfig). Shared unchanged across design
// points of this family; a DSE sweep must never mutate it per-candidate.
//
// TLB translation is modelled as a per-op expected cost on the host issue
// channel (Rocket->RoCC front-end), where the physical front-end TLB sits.
// Each DMA op pays tlb_miss_cycles x expected_misses, with
//   expected_misses = max(1, ceil(bytes/page_size) - tlb_entries)
// the floor of 1 is the compulsory first-touch miss on a cold translation.
// Measured from RTL (Verilator): a cold TLB miss costs ~41 cycles while a
// same-page warm hit is ~free (a1 mvin_A isolated 89 = warm 48 + miss 41;
// earlier 50 was the upper end of the 31-55 run-to-run band). A single
// Gemmini mvin/mvout is at most 256 B
// (< page_size), so each op spans one page and misses once on first touch;
// page_size/tlb_entries are carried so multi-page DMA generalises the formula.

perf.prior_def @gemmini16_os_base #perf.prior<
  version = 5,
  target_name = "gemmini16_os_base",
  calibration = #perf.calibration<
    host_issue_cycles = 0,
    tlb_miss_cycles = 41,
    page_size = 4096,
    tlb_entries = 4
  >
>
