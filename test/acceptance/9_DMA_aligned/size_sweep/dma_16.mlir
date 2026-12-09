module {
  func.func @dma_16(%A: memref<16xi8>, %S: memref<16xi8, #perf.space<"spad", 0, 1>>) {
    %free = perf.token.init
    %la = perf.dma_load %A, %S [%free] {
      bytes = 16, resource = #perf.res<"dma_read", 0>
    } : (memref<16xi8>, memref<16xi8, #perf.space<"spad", 0, 1>>, !perf.token) -> !perf.token
    perf.fence [%la]
    return
  }
}
