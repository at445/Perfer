// Constant scf.if: the condition is a compile-time literal, so exactly one
// branch survives expansion. Then branch carries a dma_load; else branch
// carries a dma_store; the fence consumes whichever survives.
module {
  func.func @main(%A: memref<512xi8>, %C: memref<256xi32>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init
    %cond = arith.constant true

    %result = scf.if %cond -> (!perf.token) {
      %la = perf.dma_load %A, %SA [%free] {
        bytes = 512,
        resource = #perf.res<"dma_read", 0>
      } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
      scf.yield %la : !perf.token
    } else {
      %st = perf.dma_store %ACC, %C [%free] {
        bytes = 1024,
        resource = #perf.res<"dma_write", 0>
      } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token
      scf.yield %st : !perf.token
    }

    perf.fence [%result]
    return
  }
}
