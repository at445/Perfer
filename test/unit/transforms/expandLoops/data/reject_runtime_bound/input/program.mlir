// Non-constant loop bound: the upper bound is a func block argument, a
// runtime value. The loop is irregular and must be rejected explicitly.
module {
  func.func @main(%n: index, %A: memref<512xi8>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index

    scf.for %i = %c0 to %n step %c1 {
      %la = perf.dma_load %A, %SA [%free] {
        bytes = 512,
        resource = #perf.res<"dma_read", 0>
      } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    }
    return
  }
}
