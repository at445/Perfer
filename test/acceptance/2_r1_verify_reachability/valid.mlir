// R1 positive fixture collection. Every function must pass reachability
// verification against test/fixtures/target.mlir.
//
// Coverage: one valid form per op kind, plus boundary cases that look
// similar to violations but are legal.
module {

  // Canonical matmul: dma_load / matmul / dma_store. This is the only
  // array#0 user in the module: R6's WAR check is per-array across the
  // whole module, so other funcs use array#1 below.
  func.func @matmul(%A: memref<512xi8>, %B: memref<512xi8>, %C: memref<256xi32>) {
    %free = perf.token.init

    %spad_a = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %spad_b = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    %acc_c  = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    %la = perf.dma_load %A, %spad_a [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token

    %lb = perf.dma_load %B, %spad_b [%free] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

    %c0 = perf.matmul %spad_a, %spad_b, %acc_c [%la, %lb] {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    %s0 = perf.dma_store %acc_c, %C [%c0] {
      bytes = 1024,
      resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token

    perf.fence [%s0]
    return
  }

  // matmul with preload = "bias": reads old partial sums from the acc
  // space as the D operand. The token orders it after the matmul that
  // produced them. Placed on array#1 to keep the module-level R6 WAR
  // check scoped per array.
  func.func @matmul_bias_preload(%acc: memref<256xi32, #perf.space<"acc", 0, 16>>,
                                     %spad: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %t = perf.token.init

    %c0 = perf.matmul %spad, %spad, %acc [%t] {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 1>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token) -> !perf.token

    // Reads c0's written-back partial sums via the D operand.
    %c1 = perf.matmul %spad, %spad, %acc, %acc [%c0] {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "bias",
      writeback = true,
      resource = #perf.res<"array", 1>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token) -> !perf.token

    perf.fence [%c1]
    return
  }

  // dma_store on its own: bridges the on-chip src and the host-side dst.
  func.func @dma_store_host_dst(%C: memref<256xi32>,
                                %acc: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %t = perf.token.init
    %s0 = perf.dma_store %acc, %C [%t] {
      bytes = 1024,
      resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token
    return
  }

  // Boundary: index 0 is the only valid instance of a single-port family.
  func.func @boundary_index_zero(%A: memref<512xi8>, %B: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %t = perf.token.init
    %l = perf.dma_load %A, %B [%t] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
    return
  }

  // Boundary: a window ending exactly at the space's last row is legal.
  // spad total rows = 16384; [16352, 16352+32) = 16384, the top edge.
  func.func @boundary_last_row(%A: memref<512xi8>, %B: memref<512xi8, #perf.space<"spad", 16352, 32>>) {
    %t = perf.token.init
    %l = perf.dma_load %A, %B [%t] {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 16352, 32>>, !perf.token) -> !perf.token
    return
  }
}
