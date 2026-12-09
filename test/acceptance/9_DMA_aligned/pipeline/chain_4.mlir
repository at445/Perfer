module {
  func.func @chain_4(%A: memref<1024xi8>) {
    %free = perf.token.init
    %s0 = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %s1 = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %s2 = perf.alloc : memref<256xi8, #perf.space<"spad", 32, 16>>
    %s3 = perf.alloc : memref<256xi8, #perf.space<"spad", 48, 16>>
    %l0 = perf.dma_load %A, %s0 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<1024xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %l1 = perf.dma_load %A, %s1 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<1024xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token
    %l2 = perf.dma_load %A, %s2 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<1024xi8>, memref<256xi8, #perf.space<"spad", 32, 16>>, !perf.token) -> !perf.token
    %l3 = perf.dma_load %A, %s3 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<1024xi8>, memref<256xi8, #perf.space<"spad", 48, 16>>, !perf.token) -> !perf.token
    perf.fence [%l0, %l1, %l2, %l3]
    return
  }
}
