// 6_deadlock - the engine's backstop for a schedule that violates R3 (a
// cycle across resource queues). R3 rejects this at compile time; the engine
// reports it instead of hanging silently.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(DeadlockDetected, CycleAcrossOneQueueReportsFatal) {
  // a depends on b, but b sits behind a in the same resource queue: a never
  // becomes ready, so b never reaches the queue head.
  PlaybackSpec spec;
  spec.fifo.push_back({"array#0", 1});
  spec.ops.push_back(PlaybackSpec::Op{});
  spec.ops.back().placement = {"array", 0};
  spec.ops.back().preds = {1}; // a depends on b
  spec.ops.back().quote = Q().ph("p", 4).build();
  spec.ops.push_back(PlaybackSpec::Op{});
  spec.ops.back().placement = {"array", 0};
  spec.ops.back().quote = Q().ph("p", 4).build(); // b
  PlaybackEngine eng(std::move(spec));
  EXPECT_DEATH(eng.run(), "deadlock");
}
