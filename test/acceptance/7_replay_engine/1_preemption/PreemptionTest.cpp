// 1_preemption - cycle-by-cycle priority preemption on a shared bank port.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(IntraOpContention, BTagPushedOutByATag) {
  // A and B on the same bank: B is pushed out by A (earlier seq, same role).
  Quote c = Q()
                .ph("input", 32)
                .add(bf("array#0", "ARR"))
                .add(cy("spad_bank#0.rd", Direction::Read, "A", 32,
                        Role::Execute))
                .add(cy("spad_bank#0.rd", Direction::Read, "B", 32,
                        Role::Execute))
                .build();
  SimReport r = S()
                    .fifo("array#0")
                    .prio("spad_bank#0.rd")
                    .op("array", 0, {}, std::move(c))
                    .run();
  EXPECT_EQ(r.doneTime[0], 64); // A reads [0,32), B pushed to [32,64)
}

TEST(CyclePreemptionMidway, HighPriorityTakesPortMidflight) {
  Quote slow = Q()
                   .ph("w", 100)
                   .add(cy("spad_bank#0", Direction::Write, "LO", 100,
                           Role::DmaLoad))
                   .build();
  Quote gate = Q().ph("g", 20).build();
  Quote fast = Q()
                   .ph("r", 10)
                   .add(cy("spad_bank#0", Direction::Read, "HI", 10,
                           Role::Execute))
                   .build();

  SimReport r = S()
                    .prio("spad_bank#0")
                    .op("dma_read", 0, {}, std::move(slow))
                    .op("array", 0, {}, std::move(gate))
                    .op("array", 0, {1}, std::move(fast))
                    .run();

  EXPECT_EQ(r.doneTime[2], 30);  // hi takes [20,30)
  EXPECT_EQ(r.doneTime[0], 110); // lo pushed out 10 cycles
  EXPECT_EQ(r.losses.lookup("op0:LO").lookup("op2:HI"), 10);
}
