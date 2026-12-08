// A basic scf.for with no iter_args: a 3-iteration loop containing one
// dma_load. Expands to 3 independent dma_load ops with no token chain
// (each depends only on the same %free token.init).
module {
  func.func @main(%A: memref<1536xi8>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index

    scf.for %i = %c0 to %c3 step %c1 {
      %la = perf.dma_load %A, %SA [%free] {
        bytes = 512,
        resource = #perf.res<"dma_read", 0>
      } : (memref<1536xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    }
    return
  }
}
