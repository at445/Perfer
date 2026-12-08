// 12_war_release - phase-granular token release (WAR edges).
//
// Token partial order at op granularity over-serializes WAR edges: a
// successor that only needs to overwrite the predecessor's input buffers is
// forced to wait for the whole op (including its writeback/drain tail),
// even though the buffers are fully consumed once the input phase
// completes. The engine derives a per-edge release phase from the
// producer's Quote (its lastInputPhase): pure WAR edges release there;
// data-carrying edges (the producer's output lands in a trailing phase, or
// the producer is source-like / opaque) still release at op done.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

// WAR: the producer's inputs are consumed by its second phase; the
// successor (which overwrites those buffers) must start at the release
// phase's completion, not after the trailing writeback tail.
TEST(WarRelease, WarSuccessorStartsAfterInputPhaseNotOpDone) {
  // Producer: p0 (input stream, releases WAR) -> writeback tail.
  Quote prod = Q().ph("p0", 10).ph("input", 20).ph("writeback", 100).build();
  prod.lastInputPhase = 1;

  SimReport r = S()
                    .op("array", 0, {}, std::move(prod))
                    .op("dma_read", 0, {0}, Q().ph("transfer", 5).build())
                    .run();

  // Producer done only after the writeback tail ...
  EXPECT_EQ(r.doneTime[0], 130);
  // ... but the WAR successor starts as soon as the input phase completes.
  EXPECT_EQ(r.startTime[1], 30);
  EXPECT_EQ(r.doneTime[1], 35);
}

// RAW: a reading consumer (lastInputPhase >= 0, e.g. a matmul) cannot be
// distinguished from a WAR-only consumer by the quote structure alone —
// the same "I consume inputs" shape covers both "I read the producer's
// output" and "I only read my own inputs". The derivation stays
// conservative: a reading consumer still waits for op done. Only a
// write-only consumer (dma_load shape: no input-consumption point) is
// provably WAR and releases early.
TEST(WarRelease, ReadingConsumerStillWaitsForOpDone) {
  Quote prod = Q().ph("p0", 10).ph("input", 20).ph("writeback", 100).build();
  prod.lastInputPhase = 1; // trailing writeback tail

  Quote reader = Q().ph("input", 7).build();
  reader.lastInputPhase = 0; // a consumer that reads (e.g. matmul-like)

  SimReport r = S()
                    .op("array", 0, {}, std::move(prod))
                    .op("array", 0, {0}, std::move(reader))
                    .run();

  // The reading consumer is not provably WAR: it waits for op0 done.
  EXPECT_EQ(r.doneTime[0], 130);
  EXPECT_EQ(r.startTime[1], 130);
  EXPECT_EQ(r.doneTime[1], 137);
}

// Opaque quote (lastInputPhase = -1): no release point can be proven, so
// the successor conservatively waits for the whole op, exactly as the
// op-granular token order did before.
TEST(WarRelease, OpaqueProducerKeepsOpDoneRelease) {
  Quote opaque = Q().ph("p0", 10).ph("p1", 20).build();
  // lastInputPhase stays -1.

  SimReport r = S()
                    .op("array", 0, {}, std::move(opaque))
                    .op("dma_read", 0, {0}, Q().ph("transfer", 5).build())
                    .run();

  EXPECT_EQ(r.doneTime[0], 30);
  EXPECT_EQ(r.startTime[1], 30);
  EXPECT_EQ(r.doneTime[1], 35);
}
