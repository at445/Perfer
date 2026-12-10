// Simulator-level target projected from Gemmini's default configuration
// (GemminiConfigs.scala): DIM=16 output-stationary systolic array, 256 KiB
// scratchpad (4 banks x 4096 rows x 16 B), 64 KiB accumulator (2 banks x
// 512 rows x 64 B), single DMA read/write channel pair, 16 B/cycle DRAM bus.
//
// This is the calibration anchor for the "Simple ops" accuracy level
// (README: matmul with one or a few tiles, straight-line IR, ±3%): the same
// program replays against RTL ground truth (Verilator, GemminiRocketConfig)
// and every op's start/end cycle is aligned against the golden record.
//
// Parameter provenance:
//   - capacity/banks/row widths: Gemmini default config values (exact):
//     sp_banks=4 (Configs.scala:44), acc_banks=2 (Configs.scala:45).
//   - dma_read fixed_latency_cycles = 33: warm read (mvin) issue latency
//     (TLB hit, no miss), measured from RTL: a 16 B mvin costs 33 cycles of
//     which only 1 is the bus transfer, so the fixed issue overhead is ~32.
//     The TLB miss component has been split out into the family prior
//     (prior.mlir: tlb_miss_cycles x expected_misses), so this value is the
//     bare DRAM-side fixed cost and will be retired when a Ramulator-grade
//     DRAM model lands.
//   - dma_write fixed_latency_cycles = 29: warm write (mvout) issue latency,
//     measured from RTL (perfer-study/probe/perfer_probe_dma_store_size.c):
//     a warm mvout costs 30/31/33/37 cycles for 16/32/64/128 B, i.e. a fixed
//     cost of ~29 plus a byte-exact 16 B/cycle transfer. Store is ~3 cycles
//     cheaper to issue than load (StreamWriter vs StreamReader startup), not
//     slower — the earlier "store is ~30 slower" reading conflated cold-TLB
//     stores (first write to a page) with warm loads.
//   - bias_pour_cycles = 24: fill-channel pour cost of reading D from the
//     accumulator SRAM into the PE registers on D-present (bias) preloads.
//     Together with the TLB correction on the case's two DMA ops it replaces
//     the earlier flat extra_preload=32 patch with physically attributed
//     corrections (TLB + 24 pour).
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
      capacity_kib = 64, banks = 2,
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
        fixed_latency_cycles = 33,
        max_outstanding = 8,
        bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 29,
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
    #perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 16>,
    #perf.link<kind = "dram_write_bus", count = 1, bytes_per_cycle = 16>
  ]
>
