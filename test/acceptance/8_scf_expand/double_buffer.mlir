// Double-buffered K-chain: the canonical double-buffering form. A and B
// each live in a 2-slot ring (static alloc); each iteration selects its
// slot via a dynamic-offset subview (i % 2). The token chain carries the
// PE accumulator state along iter_args.
//
// This is the smoke fixture for accepting legitimate double-buffered
// input: the verifier must not reject the dynamic-offset subview even
// though its #perf.space base_row is unknown (R4/R5 conflict/capacity
// checks are bypassed with a TODO; R1/R6 degrade to inheriting the space
// name from the parent buffer).
module {
  func.func @matmul_db(
      %A: memref<512x512xi8>,
      %B: memref<512x512xi8>,
      %C: memref<512x512xi32>
  ) {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c32 = arith.constant 32 : index
    %c512 = arith.constant 512 : index

    // A ring: 1024B contiguous, two 512B slots. Static alloc, base_row=0.
    %ring_a = perf.alloc : memref<1024xi8, #perf.space<"spad", 0, 64>>
    // B ring: same, in the next spad region.
    %ring_b = perf.alloc : memref<1024xi8, #perf.space<"spad", 64, 64>>
    // Accumulator output.
    %acc = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>

    // Slice 0 seeds the PEs with zeros (fresh). Slot 0 of each ring.
    // Static offset 0: the result preserves #perf.space with base_row = 0.
    %slot_a0 = memref.subview %ring_a[0] [512] [1]
             : memref<1024xi8, #perf.space<"spad", 0, 64>> to memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 64>>
    %slot_b0 = memref.subview %ring_b[0] [512] [1]
             : memref<1024xi8, #perf.space<"spad", 64, 64>> to memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 64, 64>>

    %la0 = perf.dma_load %A, %slot_a0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512x512xi8>, memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 64>>, !perf.token) -> !perf.token
    %lb0 = perf.dma_load %B, %slot_b0 [%free] {bytes = 512, resource = #perf.res<"dma_read", 0>}
      : (memref<512x512xi8>, memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 64, 64>>, !perf.token) -> !perf.token

    %c_0 = perf.matmul %slot_a0, %slot_b0, %acc [%la0, %lb0] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 64>>,
         memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 64, 64>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token

    // Slices 1..31: k-chain over the ring. Each iteration selects its slot
    // via i % 2 (dynamic offset), loads the next A/B slice into that slot,
    // and accumulates onto the PE state via the iter_arg token chain.
    %result = scf.for %i = %c1 to %c32 step %c1 iter_args(%tok = %c_0) -> (!perf.token) {
      // Slot selection: i % 2, then byte offset = slot_idx * 512. Dynamic
      // because it depends on the loop's block argument %i.
      %slot_idx = arith.remui %i, %c2 : index
      %a_off = arith.muli %slot_idx, %c512 : index
      %b_off = arith.muli %slot_idx, %c512 : index

      // Dynamic-offset subview: offset is unknown at compile time
      // (strided<[1], offset: ?>), but #perf.space is preserved in the
      // memorySpace position. resolve() fails on the dynamic offset, so
      // R4's conflict check is bypassed for this access (known defect,
      // tracked as TODO); R1 reads the parent buffer's #perf.space
      // interval, which is unaffected.
      %slot_a = memref.subview %ring_a[%a_off] [512] [1]
              : memref<1024xi8, #perf.space<"spad", 0, 64>> to memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 64>>
      %slot_b = memref.subview %ring_b[%b_off] [512] [1]
              : memref<1024xi8, #perf.space<"spad", 64, 64>> to memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 64, 64>>

      // WAR: this load overwrites the slot the previous iteration's matmul
      // has finished reading. R4 would normally check this conflict; it is
      // bypassed for dynamic-offset subviews (TODO).
      %la = perf.dma_load %A, %slot_a [%tok] {bytes = 512, resource = #perf.res<"dma_read", 0>}
        : (memref<512x512xi8>, memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 64>>, !perf.token) -> !perf.token
      %lb = perf.dma_load %B, %slot_b [%tok] {bytes = 512, resource = #perf.res<"dma_read", 0>}
        : (memref<512x512xi8>, memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 64, 64>>, !perf.token) -> !perf.token

      // Accumulate onto the resident PE state (continue, no writeback).
      // R6 traces provenance through the iter_arg chain; it only needs the
      // token chain and resource attribute, unaffected by the dynamic
      // subview's unknown byteOffset.
      %mm = perf.matmul %slot_a, %slot_b, %acc [%la, %lb, %tok] {
        m = 16, n = 16, k = 16,
        accumulate = "continue", writeback = false,
        resource = #perf.res<"array", 0>
      } : (memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 0, 64>>,
           memref<512xi8, strided<[1], offset: ?>, #perf.space<"spad", 64, 64>>,
           memref<256xi32, #perf.space<"acc", 0, 16>>,
           !perf.token, !perf.token, !perf.token) -> !perf.token

      scf.yield %mm : !perf.token
    }

    // Final slice writes the accumulator back to the acc buffer.
    %c_last = perf.matmul %slot_a0, %slot_b0, %acc [%result] {
      m = 16, n = 16, k = 16,
      accumulate = "continue", writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 0, 64>>,
         memref<512xi8, strided<[1], offset: 0>, #perf.space<"spad", 64, 64>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token) -> !perf.token

    %st = perf.dma_store %acc, %C [%c_last] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<512x512xi32>, !perf.token) -> !perf.token

    perf.fence [%st]
    return
  }
}
