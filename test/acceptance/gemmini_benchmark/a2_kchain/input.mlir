// A1 calibration program: K-accumulation chain, single output tile,
// fully unrolled (no scf.for — steady-state fast-forwarding is not yet
// supported, so the K loop is flattened by hand).
//
//   out[16x16] = A[16x64] * B[64x16]  =  sum over 4 k-slices of A_s(16x16)·B_s(16x16)
//
// Gemmini RoCC sequence it mirrors (probe/perfer_probe_a1.c, pipelined run):
//   mvin A0..A3, mvin B0..B3
//   preload_zeros -> compute_preloaded(A0,B0)      // slice 0 seeds the PEs
//   preload_zeros -> compute_accumulated(A1,B1)    // slice 1
//   preload_zeros -> compute_accumulated(A2,B2)    // slice 2
//   preload_zeros(C) -> compute_accumulated(A3,B3) // slice 3 writes C back
//   mvout C
//
// Perfer mapping: the PE accumulation state is carried along the token chain
// (R6). slice 0's matmul seeds the PEs with zeros (accumulate = "fresh");
// each later slice accumulates onto it (accumulate = "continue", PE += A·B).
// Intermediate slices use writeback=false (partial sum stays
// in the PEs, Gemmini's GARBAGE target); the last slice uses writeback=true.
module {

  func.func @kchain_impl(
      %A: memref<2048xi8>,   // 16x64 int8 = 4 slices of 512 B
      %B: memref<2048xi8>,   // 64x16 int8 = 4 slices of 512 B
      %C: memref<256xi8>    // 16x16 int8 output
  ) {
    %free = perf.token.init

    // spad buffers: 8 tiles of 32 rows each (row_width 16B, 512 B per tile).
    // A slices at rows [0,128), B slices at rows [128,256).
    %a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %a1 = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %a2 = perf.alloc : memref<512xi8, #perf.space<"spad", 64, 32>>
    %a3 = perf.alloc : memref<512xi8, #perf.space<"spad", 96, 32>>
    %b0 = perf.alloc : memref<512xi8, #perf.space<"spad", 128, 32>>
    %b1 = perf.alloc : memref<512xi8, #perf.space<"spad", 160, 32>>
    %b2 = perf.alloc : memref<512xi8, #perf.space<"spad", 192, 32>>
    %b3 = perf.alloc : memref<512xi8, #perf.space<"spad", 224, 32>>
    %c0 = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    // DMA all A and B slices in. The read channel serializes them on the
    // shared DRAM bus; issue order matches the probe's mvin order.
    %la0 = perf.dma_load %A, %a0 [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %la1 = perf.dma_load %A, %a1 [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %la2 = perf.dma_load %A, %a2 [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 64, 32>>, !perf.token) -> !perf.token
    %la3 = perf.dma_load %A, %a3 [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 96, 32>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %b0 [%free] {bytes = 256, page = 1, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 128, 32>>, !perf.token) -> !perf.token
    %lb1 = perf.dma_load %B, %b1 [%free] {bytes = 256, page = 1, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
    %lb2 = perf.dma_load %B, %b2 [%free] {bytes = 256, page = 1, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 192, 32>>, !perf.token) -> !perf.token
    %lb3 = perf.dma_load %B, %b3 [%free] {bytes = 256, page = 1, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 224, 32>>, !perf.token) -> !perf.token

    // Slice 0: seed the PEs with zeros, then A0·B0 (no writeback — partial sum
    // stays in the array, Gemmini's GARBAGE target).
    %c_0 = perf.matmul %a0, %b0, %c0 [%la0, %lb0] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 128, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // Slices 1..2: accumulate onto the PE state (token chain carries it, R6).
    %c_1 = perf.matmul %a1, %b1, %c0 [%la1, %lb1, %c_0] {
      m = 16, n = 16, k = 16,
      accumulate = "continue", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<512xi8, #perf.space<"spad", 160, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token, !perf.token) -> !perf.token

    %c_2 = perf.matmul %a2, %b2, %c0 [%la2, %lb2, %c_1] {
      m = 16, n = 16, k = 16,
      accumulate = "continue", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 64, 32>>,
         memref<512xi8, #perf.space<"spad", 192, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token, !perf.token) -> !perf.token

    // Slice 3: final accumulation with writeback to C.
    %c_3 = perf.matmul %a3, %b3, %c0 [%la3, %lb3, %c_2] {
      m = 16, n = 16, k = 16,
      accumulate = "continue", writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 96, 32>>,
         memref<512xi8, #perf.space<"spad", 224, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token, !perf.token) -> !perf.token

    // Store result
    %st0 = perf.dma_store %c0, %C [%c_3] {bytes = 256, page = 2, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi8>, !perf.token) -> !perf.token

    perf.fence [%st0]
    return
  }
}
