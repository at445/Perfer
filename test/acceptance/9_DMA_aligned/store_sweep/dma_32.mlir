module {
  func.func @store_32(%C: memref<32xi8>, %acc: memref<32xi32, #perf.space<"acc", 0, 2>>) {
    %free = perf.token.init
    %st = perf.dma_store %acc, %C [%free] {
      bytes = 32, resource = #perf.res<"dma_write", 0>
    } : (memref<32xi32, #perf.space<"acc", 0, 2>>, memref<32xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
