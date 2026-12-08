// Dynamic scf.if: the condition is a func block argument, a runtime value.
// The branch cannot be statically selected and must be rejected explicitly.
module {
  func.func @main(%cond: i1, %A: memref<512xi8>,
                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %free = perf.token.init

    scf.if %cond {
      %la = perf.dma_load %A, %SA [%free] {
        bytes = 512,
        resource = #perf.res<"dma_read", 0>
      } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    }
    return
  }
}
