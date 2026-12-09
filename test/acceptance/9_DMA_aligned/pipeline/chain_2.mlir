module {
  func.func @chain_2(%A: memref<512xi8>) {
    %free = perf.token.init
    %s0 = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %s1 = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %l0 = perf.dma_load %A, %s0 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %l1 = perf.dma_load %A, %s1 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<512xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token
    perf.fence [%l0, %l1]
    return
  }
}
