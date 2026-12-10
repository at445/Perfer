module {
  func.func @store_64(%C: memref<64xi8>, %acc: memref<64xi32, #perf.space<"acc", 0, 4>>) {
    %free = perf.token.init
    %st = perf.dma_store %acc, %C [%free] {
      bytes = 64, resource = #perf.res<"dma_write", 0>
    } : (memref<64xi32, #perf.space<"acc", 0, 4>>, memref<64xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
