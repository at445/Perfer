// 8_phase_chaining - the phase-chain machinery inside declarePhase /
// finishPhase: interleaved declaration of the next phase, the window
// hand-off (next phase's window = this phase's completion), startTime taken
// from the first phase only, and completion raised by a BlockQueue's
// served+span rather than the nominal window.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

// A three-phase op with no demands: each phase's window starts where the
// previous phase finished, and startTime is the first phase's actual start.
TEST(PhaseChaining, MultiPhaseChainAdvancesWithWindowHandoff) {
  Quote q = Q().ph("p0", 10).ph("p1", 5).ph("p2", 3).build();

  SimReport r = S().op("array", 0, {}, std::move(q)).run();

  EXPECT_EQ(r.startTime[0], 0);  // first phase only
  EXPECT_EQ(r.doneTime[0], 18);  // 10 + 5 + 3, chained serially
}

// A BlockQueue span dominates the phase's completion: even with a tiny
// nominal window, the phase finishes at served+span (the exclusive queue
// occupancy), and a second op queues behind the first's full span.
TEST(PhaseChaining, CompletionBoundByQueueSpanNotNominal) {
  Quote hold = Q().ph("hold", 1).add(bq("ch#0", "Q", 100)).build();

  SimReport r = S()
                    .fifo("ch#0")
                    .op("res", 0, {}, std::move(hold))
                    .op("res", 0, {},
                        Q().ph("hold", 1).add(bq("ch#0", "Q", 100)).build())
                    .run();

  EXPECT_EQ(r.doneTime[0], 100); // nominal 1, but queue span 100
  EXPECT_EQ(r.doneTime[1], 200); // queued behind op0's full 100
  EXPECT_EQ(r.occupancy.lookup("ch#0"), 200);
}
