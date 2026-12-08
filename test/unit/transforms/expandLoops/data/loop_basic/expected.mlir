module {
  func.func @main(%arg0: memref<1536xi8>, %arg1: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %0 = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0_0 = arith.constant 0 : index
    %1 = perf.dma_load %arg0, %arg1[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<1536xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %c1_1 = arith.constant 1 : index
    %2 = perf.dma_load %arg0, %arg1[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<1536xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %c2 = arith.constant 2 : index
    %3 = perf.dma_load %arg0, %arg1[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<1536xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    return
  }
}

