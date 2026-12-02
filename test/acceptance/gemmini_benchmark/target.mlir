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
//   - fixed_latency_cycles = 38: calibrated against RTL (Verilator,
//     GemminiRocketConfig, golden.json). Chosen so the pipelined total
//     matches the RTL golden total_cycles=269 within ±3% (actual: 270,
//     +0.37%). This value absorbs DMA TLB/DRAM-model latency and the RoCC
//     host-issue overhead that the fenced probe cannot separate (see
//     README.md "assumptions"); it is NOT the bare DRAM fixed latency.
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
        addr_setup_cycles = 38
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_bus", count = 1, bytes_per_cycle = 16>
  ]
>
