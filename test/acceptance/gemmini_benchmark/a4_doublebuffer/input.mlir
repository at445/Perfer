// A3 calibration program: double-buffered 2-tile pipeline (overlap),
// fully unrolled. Two independent 16x16 output tiles; the tile-1 DMA loads
// are issued without depending on tile-0's compute, so the replay overlaps
// DMA(t1) with compute(t0) — the first anchor with real cross-resource
// overlap and bubbles.
//
//   C[i] = A_i(16x16) * B_i(16x16), i in {0,1}, k=16 single compute per tile.
//
// Overlap is expressed purely through token dependencies (Perfer is
// replay-only): the tile-1 loads depend only on %free, NOT on %c0, so they
// are ready as soon as the read channel / DRAM bus frees up, concurrently
// with tile-0's array work. The array serializes the two computes; the DMA
// channel serializes the loads/stores; the two resources run in parallel.
module {

  func.func @doublebuffer_impl(
      %A: memref<512xi8>,   // 2 tiles of 16x16 int8
      %B: memref<512xi8>,
      %C: memref<512xi32>   // 2 tiles of 16x16 int32
  ) {
    %free = perf.token.init

    // spad: a0[0,32) b0[32,64) a1[64,96) b1[96,128); acc: c0[0,16) c1[16,32)
    %a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %b0 = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %a1 = perf.alloc : memref<512xi8, #perf.space<"spad", 64, 32>>
    %b1 = perf.alloc : memref<512xi8, #perf.space<"spad", 96, 32>>
    %c0 = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>
    %c1 = perf.alloc : memref<256xi32, #perf.space<"acc", 16, 16>>

    // Tile 0 loads.
    %la0 = perf.dma_load %A, %a0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %b0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    // Tile 0 compute.
    %p0 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c0t = perf.compute %a0, %b0, %c0 [%la0, %lb0, %p0] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token, !perf.token) -> !perf.token

    // Tile 1 loads: depend only on %free (not on %c0t) → overlap with compute0.
    %la1 = perf.dma_load %A, %a1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 64, 32>>, !perf.token) -> !perf.token
    %lb1 = perf.dma_load %B, %b1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 96, 32>>, !perf.token) -> !perf.token

    // Tile 1 compute: array is serialized after compute0 via %c0t.
    %p1 = perf.array_init {m = 16, n = 16, resource = #perf.res<"array", 0>} : () -> !perf.token
    %c1t = perf.compute %a1, %b1, %c1 [%la1, %lb1, %p1, %c0t] {
      m = 16, n = 16, k = 16, writeback = true, resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 64, 32>>, memref<512xi8, #perf.space<"spad", 96, 32>>,
         memref<256xi32, #perf.space<"acc", 16, 16>>, !perf.token, !perf.token, !perf.token, !perf.token) -> !perf.token

    // Stores (serialized on the write channel, disjoint DRAM regions).
    %s0 = perf.dma_store %c0, %C [%c0t] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<512xi32>, !perf.token) -> !perf.token
    %s1 = perf.dma_store %c1, %C [%c1t, %s0] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 16, 16>>, memref<512xi32>, !perf.token, !perf.token) -> !perf.token

    perf.fence [%s0, %s1]
    return
  }
}
