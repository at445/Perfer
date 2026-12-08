module {
  func.func @main(%arg0: memref<2048xi8>, %arg1: memref<2048xi8>, %arg2: memref<512xi8, #perf.space<"spad", 0, 32>>, %arg3: memref<512xi8, #perf.space<"spad", 32, 32>>, %arg4: memref<512xi8, #perf.space<"spad", 64, 32>>, %arg5: memref<512xi8, #perf.space<"spad", 96, 32>>, %arg6: memref<512xi8, #perf.space<"spad", 128, 32>>, %arg7: memref<512xi8, #perf.space<"spad", 160, 32>>, %arg8: memref<512xi8, #perf.space<"spad", 192, 32>>, %arg9: memref<512xi8, #perf.space<"spad", 224, 32>>, %arg10: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %0 = perf.token.init
    %1 = perf.dma_load %arg0, %arg2[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %2 = perf.dma_load %arg1, %arg6[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 128, 32>>, !perf.token) -> !perf.token
    %3 = perf.matmul %arg2, %arg6, %arg10[%1, %2] {accumulate = "fresh", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 0, 32>>, memref<512xi8, #perf.space<"spad", 128, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token) -> !perf.token
    %c1 = arith.constant 1 : index
    %c1_0 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c1_1 = arith.constant 1 : index
    %4 = perf.dma_load %arg0, %arg3[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %5 = perf.dma_load %arg1, %arg7[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
    %6 = perf.matmul %arg3, %arg7, %arg10[%4, %5, %3] {accumulate = "continue", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 32, 32>>, memref<512xi8, #perf.space<"spad", 160, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token, !perf.token) -> !perf.token
    %c2 = arith.constant 2 : index
    %7 = perf.dma_load %arg0, %arg3[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %8 = perf.dma_load %arg1, %arg7[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
    %9 = perf.matmul %arg3, %arg7, %arg10[%7, %8, %6] {accumulate = "continue", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 32, 32>>, memref<512xi8, #perf.space<"spad", 160, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token, !perf.token) -> !perf.token
    %c3 = arith.constant 3 : index
    %10 = perf.dma_load %arg0, %arg3[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
    %11 = perf.dma_load %arg1, %arg7[%0] {bytes = 512 : i64, resource = #perf.res<"dma_read", 0>} : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
    %12 = perf.matmul %arg3, %arg7, %arg10[%10, %11, %9] {accumulate = "continue", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = false} : (memref<512xi8, #perf.space<"spad", 32, 32>>, memref<512xi8, #perf.space<"spad", 160, 32>>, memref<256xi32, #perf.space<"acc", 0, 16>>, !perf.token, !perf.token, !perf.token) -> !perf.token
    perf.fence[%12]
    return
  }
}

