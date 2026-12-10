module {
  func.func @store_128(%C: memref<128xi8>, %acc: memref<128xi32, #perf.space<"acc", 0, 8>>) {
    %free = perf.token.init
    %st = perf.dma_store %acc, %C [%free] {
      bytes = 128, resource = #perf.res<"dma_write", 0>
    } : (memref<128xi32, #perf.space<"acc", 0, 8>>, memref<128xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
