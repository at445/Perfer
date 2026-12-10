module {
  func.func @store_16(%C: memref<16xi8>, %acc: memref<16xi32, #perf.space<"acc", 0, 1>>) {
    %free = perf.token.init
    %st = perf.dma_store %acc, %C [%free] {
      bytes = 16, resource = #perf.res<"dma_write", 0>
    } : (memref<16xi32, #perf.space<"acc", 0, 1>>, memref<16xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
