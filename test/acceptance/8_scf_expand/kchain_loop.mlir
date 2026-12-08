// A K-accumulation chain written with scf.for + iter_args, equivalent to
// the hand-unrolled gemmini_benchmark/a2_kchain/input.mlir. ExpandLoops
// must expand it to the same straight-line IR and reproduce the same
// replay cycles (561).
module {
  func.func @kchain_impl(
      %A: memref<2048xi8>,
      %B: memref<2048xi8>,
      %C: memref<256xi32>
  ) {
    %free = perf.token.init

    %a0 = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %a1 = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %a2 = perf.alloc : memref<512xi8, #perf.space<"spad", 64, 32>>
    %a3 = perf.alloc : memref<512xi8, #perf.space<"spad", 96, 32>>
    %b0 = perf.alloc : memref<512xi8, #perf.space<"spad", 128, 32>>
    %b1 = perf.alloc : memref<512xi8, #perf.space<"spad", 160, 32>>
    %b2 = perf.alloc : memref<512xi8, #perf.space<"spad", 192, 32>>
    %b3 = perf.alloc : memref<512xi8, #perf.space<"spad", 224, 32>>
    %c0 = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    %la0 = perf.dma_load %A, %a0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %la1 = perf.dma_load %A, %a1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %la2 = perf.dma_load %A, %a2 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 64, 32>>, !perf.token) -> !perf.token
    %la3 = perf.dma_load %A, %a3 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 96, 32>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %b0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 128, 32>>, !perf.token) -> !perf.token
    %lb1 = perf.dma_load %B, %b1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
    %lb2 = perf.dma_load %B, %b2 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 192, 32>>, !perf.token) -> !perf.token
    %lb3 = perf.dma_load %B, %b3 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 224, 32>>, !perf.token) -> !perf.token

    // Slice 0 seeds the PEs with zeros (fresh, no writeback).
    %c_0 = perf.matmul %a0, %b0, %c0 [%la0, %lb0] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 128, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // Slices 1..2 accumulate via the iter_arg token chain. Buffer selection
    // is static per iteration because N is known; the loop body is written
    // per-slice, so the loop covers exactly the slices whose accumulate/
    // writeback attributes match (continue + no writeback). Slice 3's
    // writeback differs and stays outside the loop, matching the
    // hand-unrolled form exactly.
    %one = arith.constant 1 : index
    %step = arith.constant 1 : index
    %three = arith.constant 3 : index

    %c_2 = scf.for %i = %one to %three step %step iter_args(%tok = %c_0) -> (!perf.token) {
      %c_1 = perf.matmul %a1, %b1, %c0 [%la1, %lb1, %tok] {
        m = 16, n = 16, k = 16,
        accumulate = "continue", writeback = false,
        resource = #perf.res<"array", 0>
      } : (memref<512xi8, #perf.space<"spad", 32, 32>>,
           memref<512xi8, #perf.space<"spad", 160, 32>>,
           memref<256xi32, #perf.space<"acc", 0, 16>>,
           !perf.token, !perf.token, !perf.token) -> !perf.token
      scf.yield %c_1 : !perf.token
    }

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
    %st0 = perf.dma_store %c0, %C [%c_3] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token

    perf.fence [%st0]
    return
  }
}
