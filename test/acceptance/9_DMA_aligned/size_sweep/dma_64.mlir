module {
  func.func @dma_64(%A: memref<64xi8>, %S: memref<64xi8, #perf.space<"spad", 0, 4>>) {
    %free = perf.token.init
    %la = perf.dma_load %A, %S [%free] {
      bytes = 64, resource = #perf.res<"dma_read", 0>
    } : (memref<64xi8>, memref<64xi8, #perf.space<"spad", 0, 4>>, !perf.token) -> !perf.token
    perf.fence [%la]
    return
  }
}
