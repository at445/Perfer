// CostModelDmaTest.cpp - Unit tests for DmaCostModel.
//
// Covers the DMA quote shape and nominal numbers on the flat target
// (spad: 4 banks x 16 B rows, low interleave; dma fixed_latency 20,
// burst 64 B; dram_read/write bus 16 B/cycle). The base fixture keeps calibration
// zero; host_issue/tlb overrides are exercised through
// buildTargetWithCalib.

#include "CostModelFixture.hpp"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

using CostModelDmaTest = CostModelTestBase;

// dma_load: 512 B into spad rows [0,32).
constexpr const char *kDmaLoadText = R"mlir(
module {
  func.func @main(%A: memref<512xi8>,
                  %S: memref<512xi8, #perf.space<"spad", 0, 32>>) {
    %la = perf.dma_load %A, %S {
      bytes = 512,
      resource = #perf.res<"dma_read", 0>
    } : (memref<512xi8>, memref<512xi8, #perf.space<"spad", 0, 32>>) -> !perf.token
    perf.fence [%la]
    return
  }
}
)mlir";

// dma_store: 1024 B out of acc rows [0,16).
constexpr const char *kDmaStoreText = R"mlir(
module {
  func.func @main(%C: memref<1024xi8>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %st = perf.dma_store %ACC, %C {
      bytes = 1024,
      resource = #perf.res<"dma_write", 0>
    } : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<1024xi8>) -> !perf.token
    perf.fence [%st]
    return
  }
}
)mlir";

} // namespace

TEST_F(CostModelDmaTest, DmaLoadQuote) {
  Operation *op = firstOpOf(kDmaLoadText);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // Two phases: issue (fixed latency, channel BlockQueue) + transfer
  // (bus CycleDemand parallel with per-bank CycleDemands).
  //
  // nominal(transfer) = max(bus span, bank span). The transfer moves
  // 512 B into the buffer #perf.space<"spad", 0, 32> (32 rows); the bus
  // side and the bank side are costed independently and the slower wins.
  //
  // Bus side (link: #perf.link<dram_read_bus, bytes_per_cycle = 16>,
  //           burst: #perf.dma<bytes_per_burst = 64>):
  //   step 1  n_bursts         = ceil(bytes / bytes_per_burst)
  //                            = ceil(512 / 64)          = 8
  //   step 2  cycles_per_burst = ceil(bytes_per_burst / bytes_per_cycle)
  //                            = ceil(64 / 16)           = 4
  //   step 3  bus span         = n_bursts x cycles_per_burst
  //                            = 8 x 4                   = 32
  //
  // Bank side (sram: #perf.sram<"spad", banks = 4, row_width_bytes = 16,
  //            port_width_bytes = 16, interleave = "low">). "rows" = 32 is
  // the third field of the operand type #perf.space<"spad", 0, 32>:
  //   step 1  share_rows  = rows / banks    = 32 / 4  = 8   (per bank)
  //   step 2  share_bytes = share_rows x row_width_bytes = 8 x 16 = 128
  //   step 3  bank span   = ceil(share_bytes / port_width_bytes)
  //                       = ceil(128 / 16)  = 8  (per bank, 4 banks parallel)
  //
  // nominal = max(bus 32, bank 8) = 32; lower bound = 20 + 32 = 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_read_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

TEST_F(CostModelDmaTest, DmaStoreQuote) {
  Operation *op = firstOpOf(kDmaStoreText);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // Mirror of DmaLoadQuote with the directions flipped (bus Write, bank
  // Read) and the acc space instead of spad. The store drains 1024 B out
  // of the buffer #perf.space<"acc", 0, 16> (16 rows).
  //
  // Bus side: n_bursts = ceil(1024/64) = 16; cycles_per_burst = 4;
  //           bus span = 16 x 4 = 64.
  // Bank side (sram "acc": banks = 4, row_width = 64, port_width = 64):
  //   share_rows = 16/4 = 4; share_bytes = 4 x 64 = 256;
  //   bank span = ceil(256/64) = 4.
  //
  // nominal = max(bus 64, bank 4) = 64; lower bound = 20 + 64 = 84.
  const std::string expected =
      "quote lower_bound=84\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_write#0 read span=20 tag=issue\n"
      "  phase transfer nominal=64\n"
      "    cycle dram_write_bus#0 write span=64 tag=bus role=dma_store\n"
      "    cycle acc_bank#0.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#1.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#2.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#3.rd read span=4 tag=bank role=dma_store\n";
  EXPECT_EQ(est->str(), expected);
}

// A buffer spanning multiple banks expands into one CycleDemand per bank.
TEST_F(CostModelDmaTest, DmaLoadMultiBankExpansion) {
  constexpr const char *text = R"mlir(
module {
  func.func @main(%A: memref<1024xi8>,
                  %S: memref<1024xi8, #perf.space<"spad", 0, 64>>) {
    %la = perf.dma_load %A, %S {
      bytes = 1024,
      resource = #perf.res<"dma_read", 0>
    } : (memref<1024xi8>, memref<1024xi8, #perf.space<"spad", 0, 64>>) -> !perf.token
    perf.fence [%la]
    return
  }
}
)mlir";
  Operation *op = firstOpOf(text);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // "low" interleave: 64 rows spread evenly over 4 banks -> 16 rows per
  // bank, share = 16 x 16 B = 256 B at the 16 B spad port = 16 cycles.
  // bus: ceil(1024/64) = 16 bursts x 4 = 64; bank max 16 -> nominal 64.
  const std::string expected =
      "quote lower_bound=84\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=64\n"
      "    cycle dram_read_bus#0 read span=64 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=16 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=16 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=16 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=16 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

// A transfer whose size is not a burst multiple pays for a whole extra
// burst on the bus: 65 B costs 2 bursts x (64 B / 16 B-per-cycle) = 8
// cycles, not the byte-exact ceil(65/16) = 5. The bank side still sees
// only the port width (no burst), and the DMA buffer absorbs the padding.
TEST_F(CostModelDmaTest, DmaLoadBurstPaddingOnBus) {
  constexpr const char *text = R"mlir(
module {
  func.func @main(%A: memref<65xi8>,
                  %S: memref<65xi8, #perf.space<"spad", 0, 5>>) {
    %la = perf.dma_load %A, %S {
      bytes = 65,
      resource = #perf.res<"dma_read", 0>
    } : (memref<65xi8>, memref<65xi8, #perf.space<"spad", 0, 5>>) -> !perf.token
    perf.fence [%la]
    return
  }
}
)mlir";
  Operation *op = firstOpOf(text);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // bus: ceil(65/64) = 2 bursts x (64/16 = 4) = 8, not the byte-exact
  // ceil(65/16) = 5. bank side: 65 B over 5 rows, low interleave -> banks
  // get (2,1,1,1) rows = (32,16,16,16) B at the 16 B port -> spans
  // (2,1,1,1); the burst padding never reaches the bank.
  const std::string expected =
      "quote lower_bound=28\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=8\n"
      "    cycle dram_read_bus#0 read span=8 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=2 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=1 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=1 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=1 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

// tlb_expectation > 0 inserts a `tlb` phase before `issue`, occupying the
// host channel for the expectation window and delaying completion.
TEST_F(CostModelDmaTest, DmaQuoteWithTlbExpectation) {
  auto tlbTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/5,
                                        /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(tlbTarget, nullptr);
  Operation *op = firstOpOf(kDmaLoadText);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*tlbTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // tlb phase (nominal 5 on the host channel), then the unchanged
  // issue(20) + transfer(32). The tlb phase is a start delay, not part of
  // the completion window, so the lower bound is 20 + 32 = 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase tlb nominal=5\n"
      "    host_issue host#0 span=5 tag=issue\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_read_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

// host_issue > 0 prepends a `host` phase (nominal 0) modelling the serial
// RoCC issue channel; it delays the op's start but is not part of the
// completion window.
TEST_F(CostModelDmaTest, DmaQuoteWithHostIssue) {
  auto hostTarget = buildTargetWithCalib(/*hostIssue=*/7, /*tlb=*/0,
                                         /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(hostTarget, nullptr);
  Operation *op = firstOpOf(kDmaLoadText);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*hostTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // host phase first (nominal 0, host channel span 7), then issue(20) +
  // transfer(32). The lower bound excludes the host phase: 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase host nominal=0\n"
      "    host_issue host#0 span=7 tag=issue\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_read_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

// host_issue and tlb together: both a `host` and a `tlb` phase ahead of
// `issue`, occupying the shared host#0 channel.
TEST_F(CostModelDmaTest, DmaQuoteWithHostAndTlb) {
  auto htTarget = buildTargetWithCalib(/*hostIssue=*/3, /*tlb=*/5,
                                       /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(htTarget, nullptr);
  Operation *op = firstOpOf(kDmaLoadText);
  ASSERT_NE(op, nullptr);
  DmaCostModel model(*htTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // host(0) + tlb(5) + issue(20) + transfer(32); the DMA lower bound is
  // fixed_latency + transfer nominal (host/tlb are start delays), so
  // 20 + 32 = 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase host nominal=0\n"
      "    host_issue host#0 span=3 tag=issue\n"
      "  phase tlb nominal=5\n"
      "    host_issue host#0 span=5 tag=issue\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_read_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}
