// 4_occupancy_fidelity - preempted occupancy is recorded as granted
// fragments, never a single interval that over-counts the pushed-out cycles.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(ReservationStartIsFirstGrant, OccupancyBeginsAtGrantNotWindow) {
  Quote hi = Q()
                 .ph("h", 50)
                 .add(cy("spad_bank#0", Direction::Read, "HI", 50,
                         Role::Execute))
                 .build();
  Quote lo = Q()
                 .ph("l", 10)
                 .add(cy("spad_bank#0", Direction::Write, "LO", 10,
                         Role::DmaLoad))
                 .build();

  SimReport r = S()
                    .prio("spad_bank#0")
                    .op("dma_read", 0, {}, std::move(hi))
                    .op("dma_write", 0, {}, std::move(lo))
                    .run();

  EXPECT_EQ(r.doneTime[0], 50);
  EXPECT_EQ(r.doneTime[1], 60);
  EXPECT_EQ(r.occupancy.lookup("spad_bank#0"), 60); // hi 50 + lo 10
}

TEST(ReservationFragmentsWhenPreempted, OccupancySplitsIntoFragments) {
  Quote lo = Q()
                 .ph("l", 40)
                 .add(cy("spad_bank#0", Direction::Write, "LO", 40,
                         Role::DmaLoad))
                 .build();
  Quote gate = Q().ph("g", 20).build();
  Quote hi = Q()
                 .ph("h", 10)
                 .add(cy("spad_bank#0", Direction::Read, "HI", 10,
                         Role::Execute))
                 .build();

  SimReport r = S()
                    .prio("spad_bank#0")
                    .op("dma_read", 0, {}, std::move(lo))
                    .op("array", 0, {}, std::move(gate))
                    .op("array", 0, {1}, std::move(hi))
                    .run();

  EXPECT_EQ(r.doneTime[0], 50);
  // lo's occupancy is 40 (not 50), as two fragments; + hi's 10 = 50.
  EXPECT_EQ(r.occupancy.lookup("spad_bank#0"), 50);
}

TEST(PortOccupancyNeverExceedsElapsed, SinglePortNeverServesTwice) {
  Quote lo = Q()
                 .ph("l", 40)
                 .add(cy("spad_bank#0", Direction::Write, "LO", 40,
                         Role::DmaLoad))
                 .build();
  Quote gate = Q().ph("g", 20).build();
  Quote hi = Q()
                 .ph("h", 10)
                 .add(cy("spad_bank#0", Direction::Read, "HI", 10,
                         Role::Execute))
                 .build();
  Quote mid = Q()
                  .ph("m", 15)
                  .add(cy("spad_bank#0", Direction::Read, "MID", 15,
                          Role::Execute))
                  .build();

  SimReport r = S()
                    .prio("spad_bank#0")
                    .op("dma_read", 0, {}, std::move(lo))
                    .op("array", 0, {}, std::move(gate))
                    .op("array", 0, {1}, std::move(hi))
                    .op("dma_write", 0, {1}, std::move(mid))
                    .run();

  EXPECT_EQ(r.occupancy.lookup("spad_bank#0"), 40 + 10 + 15);
  EXPECT_LE(r.occupancy.lookup("spad_bank#0"), r.totalCycles);
}
