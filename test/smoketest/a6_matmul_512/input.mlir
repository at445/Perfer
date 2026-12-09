// A6 calibration program: 512x512x512 double-buffered tiled matmul.
//
// out[512x512] = A[512x512] * B[512x512], tiled onto the DIM=16 array as
// 32 M-tiles x 32 N-tiles x 32 K-slices. The K dimension is double-buffered
// through a 2-slot ring (the canonical Gemmini software pipeline: load the
// next K-slice while the previous one computes), expressed with scf.for and
// iter_args. ExpandLoops expands the three constant-bound loops to straight
// line IR (32*32*32 = 32768 matmuls) before replay.
//
//   for m in 0..32:
//     for n in 0..32:
//       load A[m][0], B[0][n]                    (slot 0)
//       acc = A[m][0] . B[0][n]                  (fresh, seeds the PEs)
//       for k in 1..31:
//         load A[m][k], B[k][n]                  (slot k%2, overlaps compute)
//         acc += A[m][k] . B[k][n]               (continue, no writeback)
//       acc += A[m][31] . B[31][n] + writeback   (last slice drains to DRAM)
//
// Known modelling limits (see report): the A/B ring slots are dynamic-offset
// subviews, so the #perf.space bank-arbitration model degenerates to the ring's
// base rows (R4/R5/R6 bypass, --skip-verify). The DRAM `page` attribute is
// intentionally omitted: it is a static I64Attr that a scf.for expansion cannot
// vary per iteration, so per-page TLB amortization is not exercised here — a
// separate page-address extension is required to model 512-scale TLB misses.
module {
  func.func @matmul_512(
      %A: memref<512x512xi8>,
      %B: memref<512x512xi8>,
      %C: memref<512x512xi8>
  ) {
    %free = perf.token.init

    // A/B ring buffers: 2 slots x 256 B each (one 16x16 int8 K-slice = 16 rows).
    %ring_a = perf.alloc : memref<512xi8, #perf.space<"spad", 0, 32>>
    %ring_b = perf.alloc : memref<512xi8, #perf.space<"spad", 32, 32>>
    // Accumulator for the current output tile (16x16 int32 = 16 rows).
    %acc = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c31 = arith.constant 31 : index
    %c32 = arith.constant 32 : index
    %c256 = arith.constant 256 : index

    // Static slot-0 subviews (K=0 and the trailing writeback reference them).
    %slot_a0 = memref.subview %ring_a[0] [256] [1]
             : memref<512xi8, #perf.space<"spad", 0, 32>> to memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 32>>
    %slot_b0 = memref.subview %ring_b[0] [256] [1]
             : memref<512xi8, #perf.space<"spad", 32, 32>> to memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 32, 32>>

    // M loop over output tiles (32 x 16 rows).
    %m_result = scf.for %m = %c0 to %c32 step %c1 iter_args(%m_tok = %free) -> (!perf.token) {
      // N loop over output tiles (32 x 16 cols).
      %n_result = scf.for %n = %c0 to %c32 step %c1 iter_args(%n_tok = %m_tok) -> (!perf.token) {
        // K=0: seed the PEs with zeros (fresh). Slot 0.
        %la0 = perf.dma_load %A, %slot_a0 [%n_tok] {bytes = 256, resource = #perf.res<"dma_read", 0>}
          : (memref<512x512xi8>, memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
        %lb0 = perf.dma_load %B, %slot_b0 [%n_tok] {bytes = 256, resource = #perf.res<"dma_read", 0>}
          : (memref<512x512xi8>, memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

        %c_0 = perf.matmul %slot_a0, %slot_b0, %acc [%la0, %lb0] {
          m = 16, n = 16, k = 16,
          accumulate = "fresh", writeback = false,
          resource = #perf.res<"array", 0>
        } : (memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 32>>,
             memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 32, 32>>,
             memref<256xi32, #perf.space<"acc", 0, 16>>,
             !perf.token, !perf.token) -> !perf.token

        // K=1..30: accumulate onto the PE state. Each iteration selects its
        // ring slot via k%2 (dynamic offset), loads the next A/B slice, and
        // accumulates. The token chain carries the PE state (WAR: the load
        // overwrites the slot the previous compute has finished reading).
        %k_result = scf.for %k = %c1 to %c31 step %c1 iter_args(%k_tok = %c_0) -> (!perf.token) {
          %slot_idx = arith.remui %k, %c2 : index
          %a_off = arith.muli %slot_idx, %c256 : index
          %b_off = arith.muli %slot_idx, %c256 : index

          %slot_a = memref.subview %ring_a[%a_off] [256] [1]
                  : memref<512xi8, #perf.space<"spad", 0, 32>> to memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 32>>
          %slot_b = memref.subview %ring_b[%b_off] [256] [1]
                  : memref<512xi8, #perf.space<"spad", 32, 32>> to memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 32, 32>>

          %la = perf.dma_load %A, %slot_a [%k_tok] {bytes = 256, resource = #perf.res<"dma_read", 0>}
            : (memref<512x512xi8>, memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 32>>, !perf.token) -> !perf.token
          %lb = perf.dma_load %B, %slot_b [%k_tok] {bytes = 256, resource = #perf.res<"dma_read", 0>}
            : (memref<512x512xi8>, memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 32, 32>>, !perf.token) -> !perf.token

          %mm = perf.matmul %slot_a, %slot_b, %acc [%la, %lb, %k_tok] {
            m = 16, n = 16, k = 16,
            accumulate = "continue", writeback = false,
            resource = #perf.res<"array", 0>
          } : (memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 32>>,
               memref<256xi8, strided<[1], offset: ?>, #perf.space<"spad", 32, 32>>,
               memref<256xi32, #perf.space<"acc", 0, 16>>,
               !perf.token, !perf.token, !perf.token) -> !perf.token

          scf.yield %mm : !perf.token
        }

        // Last slice (K=31): accumulate + writeback to DRAM.
        %c_last = perf.matmul %slot_a0, %slot_b0, %acc [%k_result] {
          m = 16, n = 16, k = 16,
          accumulate = "continue", writeback = true,
          resource = #perf.res<"array", 0>
        } : (memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 32>>,
             memref<256xi8, strided<[1], offset: 0>, #perf.space<"spad", 32, 32>>,
             memref<256xi32, #perf.space<"acc", 0, 16>>,
             !perf.token) -> !perf.token

        %st = perf.dma_store %acc, %C [%c_last] {bytes = 256, resource = #perf.res<"dma_write", 0>}
          : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<512x512xi8>, !perf.token) -> !perf.token

        scf.yield %st : !perf.token
      }
      scf.yield %n_result : !perf.token
    }

    perf.fence [%m_result]
    return
  }
}
