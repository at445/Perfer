module {
  func.func @dma_32(%A: memref<32xi8>, %S: memref<32xi8, #perf.space<"spad", 0, 2>>) {
    %free = perf.token.init
    %la = perf.dma_load %A, %S [%free] {
      bytes = 32, resource = #perf.res<"dma_read", 0>
    } : (memref<32xi8>, memref<32xi8, #perf.space<"spad", 0, 2>>, !perf.token) -> !perf.token
    perf.fence [%la]
    return
  }
}
