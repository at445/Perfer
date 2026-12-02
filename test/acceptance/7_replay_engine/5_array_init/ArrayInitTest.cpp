// 5_array_init - matmul preload's BlockFollow modeling: the partial-sum
// (bias) read stretches the array occupancy under contention; zero-fill
// does not.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(MatmulBiasPreloadBankReadStretch, ArrayFollowsTheStretchedWindow) {
  Quote init = Q()
                   .ph("init", 16)
                   .add(bf("array#0", "INIT"))
                   .add(cy("acc_bank#0", Direction::Read, "R", 16,
                           Role::DmaLoad))
                   .build();
  Quote gate = Q().ph("g", 5).build();
  Quote comp = Q()
                   .ph("writeback", 2)
                   .add(cy("acc_bank#0", Direction::Write, "C", 2,
                           Role::Execute))
                   .build();

  SimReport r = S()
                    .fifo("array#0")
                    .prio("acc_bank#0")
                    .op("array", 0, {}, std::move(init))
                    .op("dma_read", 0, {}, std::move(gate))
                    .op("array", 0, {1}, std::move(comp))
                    .run();

  EXPECT_EQ(r.doneTime[2], 7);  // gate[0,5) + writeback[5,7)
  EXPECT_EQ(r.doneTime[0], 18); // i1's read preempted 2 cycles
  EXPECT_EQ(r.losses.lookup("op0:R").lookup("op2:C"), 2);
}

TEST(MatmulZeroPreloadNoBankDemand, WindowIsExactlyNominal) {
  Quote init = Q().ph("init", 16).add(bf("array#0", "INIT")).build();
  SimReport r = S()
                    .fifo("array#0")
                    .op("array", 0, {}, std::move(init))
                    .run();
  EXPECT_EQ(r.doneTime[0], 16);
  EXPECT_TRUE(r.losses.empty());
}
