module {
  func.func @main(%arg0: memref<512xi8>, %arg1: memref<512xi8>, %arg2: memref<512xi8, #perf.space<"spad", 0, 32>>, %arg3: memref<512xi8, #perf.space<"spad", 32, 32>>, %arg4: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %0 = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %true = arith.constant true
    %1 = perf.dma_load %arg0, %arg2[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %2 = perf.dma_load %arg1, %arg3[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %c0_0 = arith.constant 0 : index
    %3 = perf.matmul %arg2, %arg3, %arg4[%1, %2] {accumulate = "fresh", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 32, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token) -> !perf.token
    %c1_1 = arith.constant 1 : index
    %4 = perf.matmul %arg2, %arg3, %arg4[%3, %2] {accumulate = "fresh", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 32, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token) -> !perf.token
    perf.fence[%4]
    return
  }
}

