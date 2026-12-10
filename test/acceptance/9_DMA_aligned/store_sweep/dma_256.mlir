module {
  func.func @store_256(%C: memref<256xi8>, %acc: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init
    %st = perf.dma_store %acc, %C [%free] {
      bytes = 256, resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
