// ResourceLedgerTest.cpp - Unit tests for FifoLedger and PriorityLedger.
//
// Pure component tests: the ledgers are exercised directly (no MLIR, no
// fixtures). These cover the basic-behavior and occupancy-fidelity cases,
// isolated to the ledger layer:
//
//   FifoLedger       free_at queueing + occupancy bookkeeping.
//   PriorityLedger   (priority group, seq) arbitration, preemption
//                    fragmentation, and stall attribution (losses).

#include "perf/Sim/ResourceLedger.h"

#include "gtest/gtest.h"

using namespace perf;

namespace {

//===----------------------------------------------------------------------===//
// FifoLedger
//===----------------------------------------------------------------------===//

TEST(ResourceLedgerTest, FifoEmptyEarliestStart) {
  FifoLedger ch("dma_read#0");
  EXPECT_EQ(ch.earliestStart(0), 0);
  EXPECT_EQ(ch.earliestStart(7), 7);
}

TEST(ResourceLedgerTest, FifoQueueSerializes) {
  // Two DMA loads on one channel: the second waits for the first's whole
  // exclusive span (free_at queueing), even though it is declared at t=0.
  FifoLedger ch("dma_read#0");
  EXPECT_EQ(ch.book(0, 4, "la:ISS"), 4);
  EXPECT_EQ(ch.earliestStart(0), 4); // la still holds it until 4
  EXPECT_EQ(ch.book(4, 4, "lb:ISS"), 8);
  EXPECT_EQ(ch.occupancy(), 8);
  ASSERT_EQ(ch.reservations().size(), 2u);
  EXPECT_EQ(ch.reservations()[0].owner, "la:ISS");
  EXPECT_EQ(ch.reservations()[0].start, 0);
  EXPECT_EQ(ch.reservations()[0].done, 4);
  EXPECT_EQ(ch.reservations()[1].owner, "lb:ISS");
  EXPECT_EQ(ch.reservations()[1].start, 4);
  EXPECT_EQ(ch.reservations()[1].done, 8);
}

TEST(ResourceLedgerTest, FifoConcurrentSlots) {
  // With max_outstanding=3, three requests serve concurrently (each holding
  // a distinct slot [0,4)); a fourth waits for the earliest slot to free.
  FifoLedger ch("dma_read#0", /*maxOutstanding=*/3);
  EXPECT_EQ(ch.maxOutstanding(), 3);

  EXPECT_EQ(ch.earliestStart(0), 0);
  EXPECT_EQ(ch.book(0, 4, "a"), 4); // slot 0 -> free at 4
  EXPECT_EQ(ch.earliestStart(0), 0); // slots 1,2 still free
  EXPECT_EQ(ch.book(0, 4, "b"), 4); // slot 1 -> free at 4
  EXPECT_EQ(ch.earliestStart(0), 0);
  EXPECT_EQ(ch.book(0, 4, "c"), 4); // slot 2 -> free at 4

  // All three slots now free at 4: the fourth request waits until 4.
  EXPECT_EQ(ch.earliestStart(0), 4);
  EXPECT_EQ(ch.book(4, 4, "d"), 8);
  EXPECT_EQ(ch.occupancy(), 16); // four spans of 4
}

TEST(ResourceLedgerTest, FifoSingleSlotEquivalentToSerial) {
  // max_outstanding=1 (the default) keeps strict serialization.
  FifoLedger ch("dma_read#0", /*maxOutstanding=*/1);
  EXPECT_EQ(ch.book(0, 4, "a"), 4);
  EXPECT_EQ(ch.earliestStart(0), 4);
  EXPECT_EQ(ch.book(4, 4, "b"), 8);
  EXPECT_EQ(ch.earliestStart(0), 8);
}

//===----------------------------------------------------------------------===//
// rolePriorityGroup / cycleLess
//===----------------------------------------------------------------------===//

TEST(ResourceLedgerTest, RolePriorityGroups) {
  EXPECT_EQ(rolePriorityGroup(Role::Execute), 0);
  EXPECT_EQ(rolePriorityGroup(Role::DmaLoad), 1);
  EXPECT_EQ(rolePriorityGroup(Role::DmaStore), 1); // DmaLoad == DmaStore
  EXPECT_EQ(rolePriorityGroup(Role::ZeroWriter), 2);
}

TEST(ResourceLedgerTest, CycleLessGroupBeforeSeq) {
  // Execute (group 0) beats DmaLoad (group 1) even with a later seq.
  CycleRequest a("a", Role::DmaLoad, 1, 0, 0, nullptr);
  CycleRequest b("b", Role::Execute, 1, 0, 5, nullptr);
  EXPECT_TRUE(cycleLess(b, a));
  EXPECT_FALSE(cycleLess(a, b));
}

TEST(ResourceLedgerTest, CycleLessSeqTiebreakWithinGroup) {
  // Same group (1): smaller declaration seq wins.
  CycleRequest c("c", Role::DmaLoad, 1, 0, 1, nullptr);
  CycleRequest d("d", Role::DmaStore, 1, 0, 2, nullptr);
  EXPECT_TRUE(cycleLess(c, d));
}

//===----------------------------------------------------------------------===//
// PriorityLedger: winner selection
//===----------------------------------------------------------------------===//

TEST(ResourceLedgerTest, PriorityWinnerByGroup) {
  Losses losses;
  PriorityLedger port("spad_bank0", losses);
  CycleRequest dma("dma", Role::DmaLoad, 8, 0, 0, nullptr);
  CycleRequest exe("exe", Role::Execute, 8, 0, 1, nullptr);
  port.submit(&dma);
  port.submit(&exe);
  EXPECT_EQ(port.winner(0), &exe);
}

TEST(ResourceLedgerTest, PriorityWinnerBySeq) {
  Losses losses;
  PriorityLedger port("dram_bus#0", losses);
  CycleRequest l1("l1", Role::DmaLoad, 8, 0, 0, nullptr);
  CycleRequest s1("s1", Role::DmaStore, 8, 0, 1, nullptr);
  port.submit(&l1);
  port.submit(&s1);
  // Same group (1): l1 (seq 0) wins over s1 (seq 1).
  EXPECT_EQ(port.winner(0), &l1);
}

TEST(ResourceLedgerTest, PriorityNoActiveWinnerBeforeStart) {
  Losses losses;
  PriorityLedger port("spad_bank0", losses);
  CycleRequest late("late", Role::DmaLoad, 8, 10, 0, nullptr);
  port.submit(&late);
  EXPECT_EQ(port.winner(5), nullptr); // start=10 > 5: not yet active
  EXPECT_EQ(port.winner(10), &late);  // active from its start
}

TEST(ResourceLedgerTest, DmaStorePreemptsZeroWriter) {
  // The zero-writer is the lowest group: a DMA store on the same bank port
  // preempts it (the reason array_init's fill is quote as ZeroWriter).
  Losses losses;
  PriorityLedger port("acc_bank0.wr", losses);
  CycleRequest zw("i0:fill", Role::ZeroWriter, 4, 0, 0, nullptr);
  CycleRequest st("st:C", Role::DmaStore, 2, 0, 1, nullptr);
  port.submit(&zw);
  port.submit(&st);
  EXPECT_EQ(port.winner(0), &st);
}

//===----------------------------------------------------------------------===//
// PriorityLedger: grant, preemption fragmentation, losses
//===----------------------------------------------------------------------===//

TEST(ResourceLedgerTest, PriorityPreemptionFragments) {
  // lo needs 40 cycles, preempted by hi for 10 cycles mid-flight. Its
  // occupancy must fragment into [0,20) + [30,50), never a single [0,50)
  // interval that would over-count the 10 cycles it was pushed out.
  Losses losses;
  PriorityLedger port("spad_bank0", losses);
  CycleRequest lo("lo:LO", Role::DmaLoad, 40, 0, 0, nullptr);
  CycleRequest hi("hi:HI", Role::Execute, 10, 20, 1, nullptr);
  port.submit(&lo);
  port.submit(&hi);

  // t=0: only lo is active (hi starts at 20).
  EXPECT_EQ(port.winner(0), &lo);
  EXPECT_FALSE(port.grant(&lo, 20, 0).has_value()); // 20/40, not finished

  // t=20: hi is active and higher group -> preempts lo.
  EXPECT_EQ(port.winner(20), &hi);
  auto hiDone = port.grant(&hi, 10, 20);
  ASSERT_TRUE(hiDone.has_value());
  EXPECT_EQ(*hiDone, 30);

  // t=30: lo resumes for its remaining 20 cycles.
  EXPECT_EQ(port.winner(30), &lo);
  auto loDone = port.grant(&lo, 20, 30);
  ASSERT_TRUE(loDone.has_value());
  EXPECT_EQ(*loDone, 50);

  // lo's occupancy fragments into two granted segments.
  ASSERT_EQ(lo.grants.size(), 2u);
  EXPECT_EQ(lo.grants[0].first, 0);
  EXPECT_EQ(lo.grants[0].second, 20);
  EXPECT_EQ(lo.grants[1].first, 30);
  EXPECT_EQ(lo.grants[1].second, 50);

  // Port total = lo's 40 granted + hi's 10 = 50 (not 50 + 10).
  EXPECT_EQ(port.occupancy(), 50);

  // Stall attribution: lo lost 10 cycles to hi.
  EXPECT_EQ(losses["lo:LO"]["hi:HI"], 10);
}

TEST(ResourceLedgerTest, PriorityGrantCoalescesAdjacent) {
  // An uninterrupted request granted in two windows with no gap coalesces
  // into a single fragment.
  Losses losses;
  PriorityLedger port("spad_bank0", losses);
  CycleRequest r("r:A", Role::Execute, 10, 0, 0, nullptr);
  port.submit(&r);
  EXPECT_FALSE(port.grant(&r, 4, 0).has_value());
  auto done = port.grant(&r, 6, 4);
  ASSERT_TRUE(done.has_value());
  EXPECT_EQ(*done, 10);
  ASSERT_EQ(r.grants.size(), 1u);
  EXPECT_EQ(r.grants[0].first, 0);
  EXPECT_EQ(r.grants[0].second, 10);
  EXPECT_EQ(port.occupancy(), 10);
}

} // namespace
