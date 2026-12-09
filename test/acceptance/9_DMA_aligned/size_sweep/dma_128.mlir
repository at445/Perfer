module {
  func.func @dma_128(%A: memref<128xi8>, %S: memref<128xi8, #perf.space<"spad", 0, 8>>) {
    %free = perf.token.init
    %la = perf.dma_load %A, %S [%free] {
      bytes = 128, resource = #perf.res<"dma_read", 0>
    } : (memref<128xi8>, memref<128xi8, #perf.space<"spad", 0, 8>>, !perf.token) -> !perf.token
    perf.fence [%la]
    return
  }
}
