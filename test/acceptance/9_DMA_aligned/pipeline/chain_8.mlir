module {
  func.func @chain_8(%A: memref<2048xi8>) {
    %free = perf.token.init
    %s0 = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %s1 = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %s2 = perf.alloc : memref<256xi8, #perf.space<"spad", 32, 16>>
    %s3 = perf.alloc : memref<256xi8, #perf.space<"spad", 48, 16>>
    %s4 = perf.alloc : memref<256xi8, #perf.space<"spad", 64, 16>>
    %s5 = perf.alloc : memref<256xi8, #perf.space<"spad", 80, 16>>
    %s6 = perf.alloc : memref<256xi8, #perf.space<"spad", 96, 16>>
    %s7 = perf.alloc : memref<256xi8, #perf.space<"spad", 112, 16>>
    %l0 = perf.dma_load %A, %s0 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %l1 = perf.dma_load %A, %s1 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token
    %l2 = perf.dma_load %A, %s2 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 32, 16>>, !perf.token) -> !perf.token
    %l3 = perf.dma_load %A, %s3 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 48, 16>>, !perf.token) -> !perf.token
    %l4 = perf.dma_load %A, %s4 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 64, 16>>, !perf.token) -> !perf.token
    %l5 = perf.dma_load %A, %s5 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 80, 16>>, !perf.token) -> !perf.token
    %l6 = perf.dma_load %A, %s6 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 96, 16>>, !perf.token) -> !perf.token
    %l7 = perf.dma_load %A, %s7 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<256xi8, #perf.space<"spad", 112, 16>>, !perf.token) -> !perf.token
    perf.fence [%l0, %l1, %l2, %l3, %l4, %l5, %l6, %l7]
    return
  }
}
