module {
  func.func @diff_page(%A: memref<256xi8>, %C: memref<256xi8>) {
    %free = perf.token.init
    %s = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %acc = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>
    %la = perf.dma_load %A, %s [%free] {bytes = 256, page = 0, resource = #perf.res<"dma_read", 0>}
      : (memref<256xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %st = perf.dma_store %acc, %C [%la] {bytes = 256, page = 1, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi8>, !perf.token) -> !perf.token
    perf.fence [%st]
    return
  }
}
