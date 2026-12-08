// Nested scf.for: outer 2 iterations, inner 2 iterations, each with an
// independent token iter_arg. Expands to 2×2 = 4 total body instances;
// outer and inner carry edges pair independently and must not cross.
module {
  func.func @main(%A: memref<2048xi8>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index

    %outer_seed = perf.dma_load %A, %SA [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

    %outer_result = scf.for %i = %c0 to %c2 step %c1 iter_args(%outer_tok = %outer_seed) -> (!perf.token) {
      %inner_seed = perf.dma_load %A, %SA [%free] {
        bytes = 512,
        resource = #perf.res<"dma_read", 0>
      } : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

      %inner_result = scf.for %j = %c0 to %c2 step %c1 iter_args(%inner_tok = %inner_seed) -> (!perf.token) {
        %body = perf.dma_load %A, %SA [%inner_tok] {
          bytes = 512,
          resource = #perf.res<"dma_read", 0>
        } : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
        scf.yield %body : !perf.token
      }
      scf.yield %inner_result : !perf.token
    }
    return
  }
}
