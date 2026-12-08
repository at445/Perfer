module {
  func.func @main(%arg0: memref<512xi8>, %arg1: memref<256xi32>, %arg2: memref<512xi8, #perf.space<"spad", 0, 32>>, %arg3: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %0 = perf.token.init
    %true = arith.constant true
    %1 = perf.dma_load %arg0, %arg2[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    perf.fence[%1]
    return
  }
}

