// A4 calibration program: preload with an operand (bias read path).
//   out[16x16] = A(16x16) * B(16x16) + D(16x16 bias)
//
// Gemmini RoCC sequence it mirrors (probe/perfer_probe_a4.c, pipelined run):
//   mvin A -> mvin B -> mvin D -> preload(D, C) -> compute_preloaded(A,B) -> mvout C
//
// Unlike preload_zeros, preload(D, C) reads the bias tile D from the
// scratchpad into the PEs. In Perfer this is perf.matmul with preload =
// "bias" and a D memref operand: it declares an spad read of D, as opposed
// to the zeros-preload path (no D operand) used by every other anchor.
module {

  func.func @preload_bias_impl(
      %A: memref<512xi8>,   // 16x16 int8
      %B: memref<512xi8>,
      %D: memref<512xi8>,   // 16x16 int8 bias
      %C: memref<256xi8>   // 16x16 int8 output
  ) {
    %free = perf.token.init

    // spad: a0[0,32) b0[32,64) d0[64,96); acc: c0[0,16)
    %a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %b0 = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %d0 = perf.alloc : memref<512xi8, #perf.space<"spad", 64, 32>>
    %c0 = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    %la = perf.dma_load %A, %a0 [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %lb = perf.dma_load %B, %b0 [%free] {bytes = 256, page = 1, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %ld = perf.dma_load %D, %d0 [%free] {bytes = 256, page = 2, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 64, 32>>, !perf.token) -> !perf.token

    // matmul WITH bias preload: reads bias tile D from spad into the PEs,
    // then computes A·B on top of it in one fused array instruction.
    // Operand order is a, b, c, d (D trailing, per the fused op's ODS).
    %c0t = perf.matmul %a0, %b0, %c0, %d0 [%la, %lb, %ld] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         memref<512xi8, #perf.space<"spad", 64, 32>>,
         !perf.token, !perf.token, !perf.token) -> !perf.token

    %st0 = perf.dma_store %c0, %C [%c0t] {bytes = 256, page = 3, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi8>, !perf.token) -> !perf.token

    perf.fence [%st0]
    return
  }
}
