// 9_timeline - the timeline cursor: fast-forward must stop at the next event
// (so a request activated mid-window re-arbitrates immediately), multiple
// priority resources advance in parallel taking the minimum remaining span,
// and the ReqActive stop point plus awaitNextEvent jump handle a request
// whose effective start is still in the future.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

// A high-priority read is activated by a gate at t=30, mid-way through a
// low-priority write. The fast-forward window must be capped at the gate's
// completion event (30), so the read preempts at 30 instead of the write
// running unbroken to 100.
TEST(FastForward, CappedAtEventNotWinnerRemainingSpan) {
  Quote gate = Q().ph("g", 30).build();
  Quote hi = Q()
                 .ph("r", 10)
                 .add(cy("bank#0", Direction::Read, "HI", 10, Role::Execute))
                 .build();
  Quote lo = Q()
                 .ph("w", 100)
                 .add(cy("bank#0", Direction::Write, "LO", 100, Role::DmaLoad))
                 .build();

  SimReport r = S()
                    .prio("bank#0")
                    .op("array", 0, {}, std::move(gate))       // op0: gate 30
                    .op("array", 0, {0}, std::move(hi))        // op1: read @30
                    .op("dma_read", 0, {}, std::move(lo))      // op2: write @0
                    .run();

  EXPECT_EQ(r.doneTime[1], 40);  // read takes [30,40)
  EXPECT_EQ(r.doneTime[2], 110); // write [0,30) + [40,110)
  EXPECT_EQ(r.losses.lookup("op2:LO").lookup("op1:HI"), 10);
}

// Two priority resources each hold a winner: they advance in parallel, and
// the fast-forward window is the minimum of their remaining spans (not the
// sum, and not one blocking the other).
TEST(FastForward, MultiResourceTakesMinRemainingSpan) {
  Quote a = Q()
                .ph("w", 20)
                .add(cy("bank0", Direction::Write, "A", 20, Role::DmaLoad))
                .build();
  Quote b = Q()
                .ph("w", 50)
                .add(cy("bank1", Direction::Write, "B", 50, Role::DmaLoad))
                .build();

  SimReport r = S()
                    .prio("bank0")
                    .prio("bank1")
                    .op("dma_read", 0, {}, std::move(a))
                    .op("dma_write", 0, {}, std::move(b))
                    .run();

  EXPECT_EQ(r.doneTime[0], 20); // short one finishes first, unblocked
  EXPECT_EQ(r.doneTime[1], 50); // long one continues independently
}

// A request whose effective start is in the future (raised by queue wait):
// the engine parks a ReqActive stop point, then awaitNextEvent jumps to it,
// and the request only then participates in arbitration.
TEST(Timeline, CycleDemandActivatedAfterQueueWait) {
  Quote first = Q().ph("h", 50).add(bq("ch#0", "Q", 50)).build();
  Quote second = Q()
                     .ph("t", 10)
                     .add(bq("ch#0", "Q2", 10))
                     .add(cy("bank#0", Direction::Read, "R", 10, Role::Execute))
                     .build();

  SimReport r = S()
                    .fifo("ch#0")
                    .prio("bank#0")
                    .op("ch", 0, {}, std::move(first))  // holds ch#0 to 50
                    .op("ch", 0, {}, std::move(second)) // queued; bank read @50
                    .run();

  EXPECT_EQ(r.doneTime[0], 50);
  EXPECT_EQ(r.doneTime[1], 60); // bank read activates at 50, done at 60
  EXPECT_EQ(r.occupancy.lookup("bank#0"), 10);
}
