module {
  func.func @dma_256(%A: memref<256xi8>, %S: memref<256xi8, #perf.space<"spad", 0, 16>>) {
    %free = perf.token.init
    %la = perf.dma_load %A, %S [%free] {
      bytes = 256, resource = #perf.res<"dma_read", 0>
    } : (memref<256xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    perf.fence [%la]
    return
  }
}
