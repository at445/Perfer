// A2 calibration program: multi-tile straight-line matmul (bank pressure),
// fully unrolled. out[32x32] = A[32x16] * B[16x32] as four independent 16x16
// output tiles, C[i][j] = A_i(16x16) * B_j(16x16), one compute each (k=16).
//
// Gemmini RoCC sequence it mirrors (probe/perfer_probe_a2.c, pipelined run):
//   mvin A0 A1 B0 B1
//   for each (i,j) in {0,1}x{0,1}: preload_zeros(Cij) -> compute(Ai,Bj) -> mvout Cij
//
// Unlike the single tile, the four tiles' DMA fills and array reads share the
// 4-bank scratchpad (low interleave), so bank-port contention appears in the
// replay. Each compute writes its own C tile back (writeback=true).
module {

  func.func @multitile_impl(
      %A: memref<512xi8>,   // 32x16 int8 = 2 row-blocks of 16x16 (256B each? see below)
      %B: memref<512xi8>,   // 16x32 int8 = 2 col-blocks of 16x16
      %C: memref<1024xi32>  // 32x32 int32 output (4 tiles of 16x16)
  ) {
    %free = perf.token.init

    // spad input tiles (32 rows each, 512B, row_width 16B):
    //   a0 rows[0,32) a1 rows[32,64) b0 rows[64,96) b1 rows[96,128)
    %a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %a1 = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %b0 = perf.alloc : memref<512xi8, #perf.space<"spad", 64, 32>>
    %b1 = perf.alloc : memref<512xi8, #perf.space<"spad", 96, 32>>
    // acc output tiles (16 rows each, row_width 64B):
    %c00 = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>
    %c01 = perf.alloc : memref<256xi32, #perf.space<"acc", 16, 16>>
    %c10 = perf.alloc : memref<256xi32, #perf.space<"acc", 32, 16>>
    %c11 = perf.alloc : memref<256xi32, #perf.space<"acc", 48, 16>>

    // DMA in all four input tiles.
    %la0 = perf.dma_load %A, %a0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %la1 = perf.dma_load %A, %a1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %b0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 64, 32>>, !perf.token) -> !perf.token
    %lb1 = perf.dma_load %B, %b1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 96, 32>>, !perf.token) -> !perf.token

    // Tile (0,0)
    %p00 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c00t = perf.compute %a0, %b0, %c00 [%la0, %lb0, %p00] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 64, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token, !perf.token) -> !perf.token
    %s00 = perf.dma_store %c00, %C [%c00t] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<1024xi32>, !perf.token) -> !perf.token

    // Tile (0,1)
    %p01 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c01t = perf.compute %a0, %b1, %c01 [%la0, %lb1, %p01, %c00t] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 96, 32>>,
         memref<256xi32, #perf.space<"acc", 16, 16>>, !perf.token, !perf.token, !perf.token, !perf.token) -> !perf.token
    %s01 = perf.dma_store %c01, %C [%c01t, %s00] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 16, 16>>, memref<1024xi32>, !perf.token, !perf.token) -> !perf.token

    // Tile (1,0)
    %p10 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c10t = perf.compute %a1, %b0, %c10 [%la1, %lb0, %p10, %c01t] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 32, 32>>, memref<512xi8, #perf.space<"spad", 64, 32>>,
         memref<256xi32, #perf.space<"acc", 32, 16>>, !perf.token, !perf.token, !perf.token, !perf.token) -> !perf.token
    %s10 = perf.dma_store %c10, %C [%c10t, %s01] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 32, 16>>, memref<1024xi32>, !perf.token, !perf.token) -> !perf.token

    // Tile (1,1)
    %p11 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c11t = perf.compute %a1, %b1, %c11 [%la1, %lb1, %p11, %c10t] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 32, 32>>, memref<512xi8, #perf.space<"spad", 96, 32>>,
         memref<256xi32, #perf.space<"acc", 48, 16>>, !perf.token, !perf.token, !perf.token, !perf.token) -> !perf.token
    %s11 = perf.dma_store %c11, %C [%c11t, %s10] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 48, 16>>, memref<1024xi32>, !perf.token, !perf.token) -> !perf.token

    perf.fence [%s00, %s01, %s10, %s11]
    return
  }
}
