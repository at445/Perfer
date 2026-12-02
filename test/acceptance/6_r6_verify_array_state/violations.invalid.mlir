// R6 negative fixture: PE-state provenance violations.
module {
  // matmul with accumulate = "continue" and no earlier matmul anywhere on
  // the token chain: the PE state it accumulates onto has unknown origin.
  func.func @matmul_without_provenance(%A: memref<512xi8>, %B: memref<512xi8>,
                                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init

    %la = perf.dma_load %A, %SA [%free] {
      bytes = 512, resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

    %lb = perf.dma_load %B, %SB [%free] {
      bytes = 512, resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    // No earlier matmul at all: c0's PE state has no provenance.
    %c0 = perf.matmul %SA, %SB, %ACC [%la, %lb] {
      m = 16, n = 16, k = 32,
      accumulate = "continue",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    perf.fence [%c0]
    return
  }
}

// Two matmuls with accumulate = "fresh" on the same array, unordered
// w.r.t. each other along the token chain: the second preload clobbers
// the resident PE state while the first's writeback may not have
// completed (WAR).
module {
  func.func @unordered_fresh_matmuls(%A: memref<512xi8>, %B: memref<512xi8>,
                                  %SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %free = perf.token.init

    %la = perf.dma_load %A, %SA [%free] {
      bytes = 512, resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

    %lb = perf.dma_load %B, %SB [%free] {
      bytes = 512, resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    // c0 seeds the PEs with zeros; c1 does the same on the same array
    // with no token ordering between them: unordered WAR violation.
    %c0 = perf.matmul %SA, %SB, %ACC [%la, %lb] {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    %c1 = perf.matmul %SA, %SB, %ACC [%la, %lb] {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    perf.fence [%c0, %c1]
    return
  }
}
