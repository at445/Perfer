// scf.for + scf.if mixed nesting: a 2-iteration loop whose body contains a
// constant scf.if selecting between two matmul variants. Expands to 2 loop
// body instances, each with the if's selected branch inlined.
module {
  func.func @main(%A: memref<512xi8>, %B: memref<512xi8>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cond = arith.constant true

    %la = perf.dma_load %A, %SA [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %lb = perf.dma_load %B, %SB [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%tok = %la) -> (!perf.token) {
      %mm = scf.if %cond -> (!perf.token) {
        %c_fresh = perf.matmul %SA, %SB, %ACC [%tok, %lb] {
          m = 16, n = 16, k = 16,
          accumulate = "fresh", writeback = false,
          resource = #perf.res<"array", 0>
        } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
             memref<512xi8, #perf.space<"spad", 32, 32>>,
             memref<256xi32, #perf.space<"acc", 0, 16>>,
             !perf.token, !perf.token) -> !perf.token
        scf.yield %c_fresh : !perf.token
      } else {
        %c_cont = perf.matmul %SA, %SB, %ACC [%tok, %lb] {
          m = 16, n = 16, k = 16,
          accumulate = "continue", writeback = false,
          resource = #perf.res<"array", 0>
        } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
             memref<512xi8, #perf.space<"spad", 32, 32>>,
             memref<256xi32, #perf.space<"acc", 0, 16>>,
             !perf.token, !perf.token) -> !perf.token
        scf.yield %c_cont : !perf.token
      }
      scf.yield %mm : !perf.token
    }

    perf.fence [%result]
    return
  }
}
