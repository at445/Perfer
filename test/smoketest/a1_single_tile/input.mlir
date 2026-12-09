// Calibration program for the "Simple ops" level: a single-tile matmul
// mapped onto Gemmini's RoCC instruction sequence, straight-line IR:
//
//   mvin A -> mvin B -> preload(zeros) -> compute(OS) -> mvout C
//
// A/B are 16x32 / 32x16 int8 tiles (512 B each), C is 16x16 int8 (256 B,
// scaled+activated down from the int32 accumulator on mvout).
// There are no cycle numbers here; all timing comes from target.mlir and
// the cost model. The same instruction sequence is replayed on RTL
// (calibration/gemmini) to produce golden.json.
module {

  func.func @matmul_impl(%A: memref<512xi8>, %B: memref<512xi8>, %C: memref<256xi8>) {
    %free = perf.token.init

    // buffers
    // rows = ceil(shape * elem_bytes / row_width); spad row_width = 16B, acc row_width = 64B
    // A/B are 16x16 int8 tiles (256 B each, 16 rows); C is 16x16 int8 (256 B,
    // 16 rows): mvout emits elem_t (int8) after scale+activation, not the
    // raw int32 accumulator (StoreController len x inputType/8, gemmini.h
    // gemmini_config_st(DIM*sizeof(elem_t))).
    // k = 16 = block_k: single instruction, no K chain.
    // bytes = 256 matches the RTL probe's mvin transfer size: gemmini_mvin
    // (gemmini.h) issues cols=16, rows=16 of int8 = 16*16*8/8 = 256 B
    // (LoadController.scala bytes_to_read = cols*rows*inputType/8).
    %spad_a0 = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %spad_b  = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %acc_c0  = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    // DMA load A and B into spad
    %la = perf.dma_load %A, %spad_a0 [%free] {
      bytes = 256,
      page = 0,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token

    %lb = perf.dma_load %B, %spad_b [%free] {
      bytes = 256,
      page = 1,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token

    // matmul: preload zeros into the PE accumulators (no SRAM read) fused
    // with the A·B compute in a single array instruction. k = 16 = block_k.
    %c0 = perf.matmul %spad_a0, %spad_b, %acc_c0 [%la, %lb] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh",
      
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<256xi8, #perf.space<"spad", 0, 16>>,
         memref<256xi8, #perf.space<"spad", 16, 16>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // store result
    %st0 = perf.dma_store %acc_c0, %C [%c0] {
      bytes = 256,
      page = 2,
      resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi8>, !perf.token) -> !perf.token

    perf.fence [%st0]
    return
  }
}
