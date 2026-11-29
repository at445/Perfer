// 2_declaration_invariant - a phase's window must never roll back below its
// declaration instant (the engine never settles into the settled past).

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(DeclarationNotBackdated, NoDemandPhaseStillWaitsForItsGate) {
  // B's phase has no demand; its window must not roll back below its
  // declaration instant (which is gated by A's slow predecessor).
  Quote gateSlow = Q().ph("g", 100).build();
  Quote gateFast = Q().ph("g", 10).build();
  Quote a = Q().ph("a", 5).add(bq("array#0", "QA", 5)).build();
  Quote b = Q().ph("b", 5).build();

  SimReport r = S()
                    .fifo("array#0")
                    .op("dma_read", 0, {}, std::move(gateSlow))
                    .op("dma_write", 0, {}, std::move(gateFast))
                    .op("array", 0, {0}, std::move(a))
                    .op("array", 0, {1}, std::move(b))
                    .run();

  EXPECT_EQ(r.doneTime[2], 105);
  EXPECT_EQ(r.doneTime[3], 105); // B declared at 100, done at 105 (not 15)
  EXPECT_GE(r.startTime[3], 100);
}
