// 10_arbitration_order - declaration order and priority-group tie-breaks at
// the engine level: multiple ready queue heads declare in OpId order (which
// assigns the cycle-request seq), and equal-priority roles (dma_load vs
// dma_store) are ordered by that seq, not by an implicit role ranking.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

// Two resource queues both have a ready head at t=0. The smaller OpId
// declares first, so its cycle request gets the smaller seq and wins the
// equal-priority bank arbitration.
TEST(ArbitrationOrder, OpIdOrderDecidesSeqTiebreak) {
  Quote a = Q()
                .ph("w", 10)
                .add(cy("bank#0", Direction::Write, "A", 10, Role::DmaLoad))
                .build();
  Quote b = Q()
                .ph("w", 10)
                .add(cy("bank#0", Direction::Write, "B", 10, Role::DmaLoad))
                .build();

  SimReport r = S()
                    .prio("bank#0")
                    .op("res_a", 0, {}, std::move(a)) // op0 declares first
                    .op("res_b", 0, {}, std::move(b)) // op1
                    .run();

  EXPECT_EQ(r.doneTime[0], 10); // op0: [0,10)
  EXPECT_EQ(r.doneTime[1], 20); // op1: [10,20) — later seq, same priority
}

// dma_load and dma_store share the dram_bus as equal-priority roles: the
// earlier-declared load occupies the bus first, and the store queues behind
// it (there is no load-over-store implicit priority).
TEST(ArbitrationOrder, LoadAndStoreShareBusBySeq) {
  Quote load = Q()
                   .ph("t", 30)
                   .add(cy("dram_bus#0", Direction::Read, "L", 30,
                           Role::DmaLoad))
                   .build();
  Quote store = Q()
                    .ph("t", 30)
                    .add(cy("dram_bus#0", Direction::Write, "S", 30,
                            Role::DmaStore))
                    .build();

  SimReport r = S()
                    .prio("dram_bus#0")
                    .op("dma_read", 0, {}, std::move(load))  // op0
                    .op("dma_write", 0, {}, std::move(store)) // op1
                    .run();

  EXPECT_EQ(r.doneTime[0], 30); // load [0,30)
  EXPECT_EQ(r.doneTime[1], 60); // store [30,60) — same group, later seq
}
