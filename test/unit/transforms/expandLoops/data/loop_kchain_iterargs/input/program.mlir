// K-chain relay with a token iter_arg: 4 slices accumulate onto one PE
// accumulator. Each iteration loads its own A/B slice and accumulates onto
// the PE state carried by the iter_arg token chain.
module {
  func.func @main(
      %A: memref<2048xi8>,
      %B: memref<2048xi8>,
      %SA0: memref<512xi8, #perf.space<"spad", 0, 32>>,
      %SA1: memref<512xi8, #perf.space<"spad", 32, 32>>,
      %SA2: memref<512xi8, #perf.space<"spad", 64, 32>>,
      %SA3: memref<512xi8, #perf.space<"spad", 96, 32>>,
      %SB0: memref<512xi8, #perf.space<"spad", 128, 32>>,
      %SB1: memref<512xi8, #perf.space<"spad", 160, 32>>,
      %SB2: memref<512xi8, #perf.space<"spad", 192, 32>>,
      %SB3: memref<512xi8, #perf.space<"spad", 224, 32>>,
      %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init

    // Slice 0's DMA loads and the fresh seed are outside the loop.
    %la0 = perf.dma_load %A, %SA0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %SB0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 128, 32>>, !perf.token) -> !perf.token

    %c_0 = perf.matmul %SA0, %SB0, %ACC [%la0, %lb0] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 128, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // Slices 1..3: each iteration loads its own A/B slice, then accumulates
    // onto the PE state via the iter_arg token chain.
    %one = arith.constant 1 : index
    %step = arith.constant 1 : index
    %four = arith.constant 4 : index

    %result = scf.for %i = %one to %four step %step iter_args(%tok = %c_0) -> (!perf.token) {
      %la = perf.dma_load %A, %SA1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
        : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token
      %lb = perf.dma_load %B, %SB1 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
        : (memref<2048xi8>, memref<512xi8, #perf.space<"spad", 160, 32>>, !perf.token) -> !perf.token
      %c_1 = perf.matmul %SA1, %SB1, %ACC [%la, %lb, %tok] {
        m = 16, n = 16, k = 16,
        accumulate = "continue", writeback = false,
        resource = #perf.res<"array", 0>
      } : (memref<512xi8, #perf.space<"spad", 32, 32>>,
           memref<512xi8, #perf.space<"spad", 160, 32>>,
           memref<256xi32, #perf.space<"acc", 0, 16>>,
           !perf.token, !perf.token, !perf.token) -> !perf.token
      scf.yield %c_1 : !perf.token
    }

    perf.fence [%result]
    return
  }
}
