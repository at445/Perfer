// 0_fifo_queue - the simplest engine behaviors: fifo queueing and fast
// forward on an uncontended bank, plus dependency gating.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

TEST(FifoQueue, SerializesChannelAndBus) {
  // Two DMA loads on one channel: the second's issue waits for the first to
  // release the channel; its transfer then waits for the first's bus span
  // (same role, later seq -> ordered after).
  SimReport r = S()
                    .fifo("dma_read#0")
                    .prio("dram_bus#0")
                    .prio("spad_bank#0.wr")
                    .op("dma_read", 0, {}, dmaLoadQuote())
                    .op("dma_read", 0, {}, dmaLoadQuote())
                    .run();

  EXPECT_EQ(r.doneTime[0], 36); // la: issue[0,4) + transfer[4,36)
  EXPECT_EQ(r.doneTime[1], 68); // lb: issue[4,8) + transfer[36,68)
}

TEST(BankNoContention, FastForwardWholeSpan) {
  // A single write settles its whole span with no stall.
  Quote w = Q()
                .ph("transfer", 32)
                .add(cy("spad_bank#0.wr", Direction::Write, "W", 32,
                        Role::DmaLoad))
                .build();
  SimReport r = S()
                    .prio("spad_bank#0.wr")
                    .op("dma_read", 0, {}, std::move(w))
                    .run();
  EXPECT_EQ(r.doneTime[0], 32);
  EXPECT_TRUE(r.losses.empty());
}

TEST(DependencyGating, WaitsForAllPredecessors) {
  Quote init = Q().ph("init", 16).add(bf("array#0", "INIT")).build();
  Quote comp = Q().ph("input", 4).add(bf("array#0", "ARR")).build();

  SimReport r = S()
                    .fifo("dma_read#0")
                    .fifo("array#0")
                    .prio("dram_bus#0")
                    .prio("spad_bank#0.wr")
                    .op("dma_read", 0, {}, dmaLoadQuote())
                    .op("dma_read", 0, {}, dmaLoadQuote())
                    .op("array", 0, {}, std::move(init))
                    .op("array", 0, {0, 1, 2}, std::move(comp))
                    .run();

  // c0 ready = max(la=36, lb=68, i0=16) = 68.
  EXPECT_EQ(r.startTime[3], 68);
}
