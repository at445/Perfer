module {
  func.func @chain_16(%A: memref<4096xi8>) {
    %free = perf.token.init
    %s0  = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %s1  = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %s2  = perf.alloc : memref<256xi8, #perf.space<"spad", 32, 16>>
    %s3  = perf.alloc : memref<256xi8, #perf.space<"spad", 48, 16>>
    %s4  = perf.alloc : memref<256xi8, #perf.space<"spad", 64, 16>>
    %s5  = perf.alloc : memref<256xi8, #perf.space<"spad", 80, 16>>
    %s6  = perf.alloc : memref<256xi8, #perf.space<"spad", 96, 16>>
    %s7  = perf.alloc : memref<256xi8, #perf.space<"spad", 112, 16>>
    %s8  = perf.alloc : memref<256xi8, #perf.space<"spad", 128, 16>>
    %s9  = perf.alloc : memref<256xi8, #perf.space<"spad", 144, 16>>
    %s10 = perf.alloc : memref<256xi8, #perf.space<"spad", 160, 16>>
    %s11 = perf.alloc : memref<256xi8, #perf.space<"spad", 176, 16>>
    %s12 = perf.alloc : memref<256xi8, #perf.space<"spad", 192, 16>>
    %s13 = perf.alloc : memref<256xi8, #perf.space<"spad", 208, 16>>
    %s14 = perf.alloc : memref<256xi8, #perf.space<"spad", 224, 16>>
    %s15 = perf.alloc : memref<256xi8, #perf.space<"spad", 240, 16>>
    %l0  = perf.dma_load %A, %s0  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %l1  = perf.dma_load %A, %s1  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token
    %l2  = perf.dma_load %A, %s2  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 32, 16>>, !perf.token) -> !perf.token
    %l3  = perf.dma_load %A, %s3  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 48, 16>>, !perf.token) -> !perf.token
    %l4  = perf.dma_load %A, %s4  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 64, 16>>, !perf.token) -> !perf.token
    %l5  = perf.dma_load %A, %s5  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 80, 16>>, !perf.token) -> !perf.token
    %l6  = perf.dma_load %A, %s6  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 96, 16>>, !perf.token) -> !perf.token
    %l7  = perf.dma_load %A, %s7  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 112, 16>>, !perf.token) -> !perf.token
    %l8  = perf.dma_load %A, %s8  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 128, 16>>, !perf.token) -> !perf.token
    %l9  = perf.dma_load %A, %s9  [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 144, 16>>, !perf.token) -> !perf.token
    %l10 = perf.dma_load %A, %s10 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 160, 16>>, !perf.token) -> !perf.token
    %l11 = perf.dma_load %A, %s11 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 176, 16>>, !perf.token) -> !perf.token
    %l12 = perf.dma_load %A, %s12 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 192, 16>>, !perf.token) -> !perf.token
    %l13 = perf.dma_load %A, %s13 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 208, 16>>, !perf.token) -> !perf.token
    %l14 = perf.dma_load %A, %s14 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 224, 16>>, !perf.token) -> !perf.token
    %l15 = perf.dma_load %A, %s15 [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>} : (memref<4096xi8>, memref<256xi8, #perf.space<"spad", 240, 16>>, !perf.token) -> !perf.token
    perf.fence [%l0, %l1, %l2, %l3, %l4, %l5, %l6, %l7, %l8, %l9, %l10, %l11, %l12, %l13, %l14, %l15]
    return
  }
}
