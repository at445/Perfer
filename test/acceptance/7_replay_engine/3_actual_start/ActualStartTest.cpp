// 3_actual_start - queue wait is not occupancy: the phase's actual start is
// raised by BlockQueue queueing, but the queued wait never occupies the
// resource (BlockFollow books from actual_start; CycleDemand activates there).

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(BlockFollowExcludesQueueWait, BooksOnlyActualWindow) {
  Quote blocker = Q().ph("hold", 50).add(bq("array#0", "H", 50)).build();
  Quote comp = Q()
                   .ph("input", 10)
                   .add(bq("array#0", "Q", 10))
                   .add(bf("array#0", "ARR"))
                   .build();

  SimReport r = S()
                    .fifo("array#0")
                    .op("array", 0, {}, std::move(blocker))
                    .op("array", 0, {}, std::move(comp))
                    .run();

  EXPECT_EQ(r.doneTime[1], 60);
  EXPECT_EQ(r.startTime[1], 50);
  EXPECT_EQ(r.losses.lookup("op1").lookup("queue:array#0"), 50);
}

TEST(CycleDemandStartsAfterQueueWait, BankReadActivatesOnlyAfterService) {
  Quote blocker = Q().ph("hold", 50).add(bq("array#0", "H", 50)).build();
  Quote comp = Q()
                   .ph("input", 10)
                   .add(bq("array#0", "Q", 10))
                   .add(cy("spad_bank#0.rd", Direction::Read, "A", 10,
                           Role::Execute))
                   .build();

  SimReport r = S()
                    .fifo("array#0")
                    .prio("spad_bank#0.rd")
                    .op("array", 0, {}, std::move(blocker))
                    .op("array", 0, {}, std::move(comp))
                    .run();

  EXPECT_EQ(r.doneTime[1], 60);
  EXPECT_EQ(r.occupancy.lookup("spad_bank#0.rd"), 10);
}
