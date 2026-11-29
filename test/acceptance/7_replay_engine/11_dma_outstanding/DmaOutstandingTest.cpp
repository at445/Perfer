// 11_dma_outstanding - the DMA engine's per-stream outstanding-request limit
// (DmaAttr::max_outstanding) and the Reader/Writer stream separation. With N
// slots, up to N transfers issue concurrently on one channel; with 1 slot the
// channel serializes. A load and a store are independent streams (they issue
// concurrently on their own channels) but still contend on the shared dram_bus.

#include "SpecTestHelpers.h"

#include "gtest/gtest.h"

using namespace perf;
using namespace perf::replaytest;

// Eight issue-only requests on a channel with max_outstanding=8: they all
// issue concurrently (each slot held [0,4)), so every op finishes at 4.
TEST(DmaOutstanding, ConcurrentIssuesWithMaxOutstanding) {
  S s;
  s.fifo("dma_read#0", 8);
  for (int i = 0; i < 8; ++i)
    s.op("dma_read", 0, {},
         Q().ph("issue", 4).add(bq("dma_read#0", "ISS", 4)).build());
  SimReport r = s.run();

  for (OpId i = 0; i < 8; ++i)
    EXPECT_EQ(r.doneTime[i], 4) << "op " << i;
}

// The same eight requests on a single slot (max_outstanding=1) serialize:
// each issue waits for the previous one to release the channel.
TEST(DmaOutstanding, SingleSlotSerializesIssues) {
  S s;
  s.fifo("dma_read#0", 1);
  for (int i = 0; i < 8; ++i)
    s.op("dma_read", 0, {},
         Q().ph("issue", 4).add(bq("dma_read#0", "ISS", 4)).build());
  SimReport r = s.run();

  for (OpId i = 0; i < 8; ++i)
    EXPECT_EQ(r.doneTime[i], (i + 1) * 4) << "op " << i;
}

// A load and a store are independent streams: their issue phases overlap
// (each on its own channel), but their transfers contend on the shared
// dram_bus by equal-priority seq.
TEST(DmaOutstanding, LoadAndStoreOverlapOnIndependentStreams) {
  Quote load = Q()
                   .ph("issue", 4).add(bq("dma_read#0", "ISS", 4))
                   .ph("transfer", 32)
                   .add(cy("dram_bus#0", Direction::Read, "BUS", 32,
                           Role::DmaLoad))
                   .build();
  Quote store = Q()
                    .ph("issue", 4).add(bq("dma_write#0", "ISS", 4))
                    .ph("transfer", 32)
                    .add(cy("dram_bus#0", Direction::Write, "BUS", 32,
                            Role::DmaStore))
                    .build();

  SimReport r = S()
                    .fifo("dma_read#0")
                    .fifo("dma_write#0")
                    .prio("dram_bus#0")
                    .op("dma_read", 0, {}, std::move(load))
                    .op("dma_write", 0, {}, std::move(store))
                    .run();

  // Both issue at t=0 on independent channels; the bus serializes the
  // transfers: load [4,36), store [36,68).
  EXPECT_EQ(r.doneTime[0], 36);
  EXPECT_EQ(r.doneTime[1], 68);
}
