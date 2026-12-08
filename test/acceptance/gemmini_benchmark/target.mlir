// Simulator-level target projected from Gemmini's default configuration
// (GemminiConfigs.scala): DIM=16 output-stationary systolic array, 256 KiB
// scratchpad (4 banks x 4096 rows x 16 B), 64 KiB accumulator (1024 rows x
// 64 B), single DMA read/write channel pair, 16 B/cycle DRAM bus.
//
// This is the calibration anchor for the "Simple ops" accuracy level
// (README: matmul with one or a few tiles, straight-line IR, ±3%): the same
// program replays against RTL ground truth (Verilator, GemminiRocketConfig)
// and every op's start/end cycle is aligned against the golden record.
//
// Parameter provenance:
//   - capacity/banks/row widths: Gemmini default config values (exact).
//   - fixed_latency_cycles = 38: DMA issue latency approximating DRAM-side
//     fixed cost under chipyard's simplified DRAM model. The TLB
//     translation component has been split out into the family prior
//     (prior.mlir: tlb_expectation_cycles=4), so this value no longer
//     absorbs TLB; it is NOT the bare DRAM fixed latency and will be
//     retired when a Ramulator-grade DRAM model lands.
//   - bias_pour_cycles = 24: fill-channel pour cost of reading D from the
//     accumulator SRAM into the PE registers on D-present (bias) preloads. Together
//     with the TLB correction on the case's two DMA ops (2x4=8) it replaces
//     the earlier flat extra_preload=32 patch with physically attributed
//     corrections (8 TLB + 24 pour).
perf.target_def @gemmini16_os #perf.target<
  version = 5,
  target_name = "gemmini16_os",
  frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<
      name = "spad",
      capacity_kib = 256, banks = 4,
      read_ports = 4, write_ports = 4,
      port_width_bytes = 16, row_width_bytes = 16, interleave = "low"
    >,
    #perf.sram<
      name = "acc",
      capacity_kib = 64, banks = 4,
      read_ports = 1, write_ports = 1,
      port_width_bytes = 64, row_width_bytes = 64, interleave = "low"
    >
  ],
  executors = [
    #perf.executor<
      kind = "dma_read", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 38,
        max_outstanding = 8,
        bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 38,
        max_outstanding = 8,
        bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "array", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.array<
        topology = "systolic",
        mesh_rows = 16, mesh_cols = 16,
        tile_rows = 1, tile_cols = 1,
        pe_latency_cycles = 1,
        input_skew = true,
        inter_tile_pipelined = true,
        acc_read_scale_cycles = 2,
        acc_read_act_cycles = 1,
        addr_setup_cycles = 38, 
        bias_pour_cycles = 24
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_bus", count = 1, bytes_per_cycle = 16>
  ]
>
