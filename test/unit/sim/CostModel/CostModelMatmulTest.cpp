// CostModelMatmulTest.cpp - Unit tests for SystolicOsCostModel.
//
// Covers the matmul quote shape and nominal numbers on the flat target
// (spad: 4 banks x 16 B rows; acc: 4 banks x 64 B rows; array 16x16,
// input_skew, pipelined, acc_read_scale 2 + acc_read_act 1). The base
// fixture keeps calibration zero; host_issue/addr_setup/bias_pour
// overrides are exercised through buildTargetWithCalib.

#include "CostModelFixture.hpp"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

using CostModelMatmulTest = CostModelTestBase;

// matmul: fresh/zeros, m=n=16, k=32, writeback.
constexpr const char *kMatmulZeroWbText = R"mlir(
module {
  func.func @main(%SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %c0 = perf.matmul %SA, %SB, %ACC {
      m = 16, n = 16, k = 32,
      accumulate = "fresh",
      preload = "zeros",
      writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>) -> !perf.token
    perf.fence [%c0]
    return
  }
}
)mlir";

// matmul: fresh/bias, m=n=k=16, no writeback (reads D operand).
constexpr const char *kMatmulBiasText = R"mlir(
module {
  func.func @main(%SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %c0 = perf.matmul %SA, %SB, %ACC, %ACC {
      m = 16, n = 16, k = 16,
      accumulate = "fresh",
      preload = "bias",
      writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>) -> !perf.token
    perf.fence [%c0]
    return
  }
}
)mlir";

// matmul: continue, m=n=k=16, no writeback.
constexpr const char *kMatmulContinueText = R"mlir(
module {
  func.func @main(%SA: memref<512xi8, #perf.space<"spad", 0, 32>>,
                  %SB: memref<512xi8, #perf.space<"spad", 32, 32>>,
                  %ACC: memref<256xi32, #perf.space<"acc", 0, 16>>) {
    %c0 = perf.matmul %SA, %SB, %ACC {
      m = 16, n = 16, k = 16,
      accumulate = "continue",
      preload = "zeros",
      writeback = false,
      resource = #perf.res<"array", 0>
    } : (memref<512xi8, #perf.space<"spad", 0, 32>>,
         memref<512xi8, #perf.space<"spad", 32, 32>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>) -> !perf.token
    perf.fence [%c0]
    return
  }
}
)mlir";

} // namespace

TEST_F(CostModelMatmulTest, MatmulQuoteZeroPreloadWriteback) {
  Operation *op = firstOpOf(kMatmulZeroWbText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // preload: zero synthesis writes the PE accumulators through the
  //         zero-writer path: 16x16 i32 partial sums = 16 acc rows (64 B
  //         each) / 4 banks = 4 rows/bank -> span 4. A single acc write
  //         CycleDemand (Role::ZeroWriter so a DMA store can preempt it),
  //         no SRAM read.
  // input:  A(0,32) + B(32,32), each 32 rows / 4 banks = 8 rows/bank at
  //         the 16 B spad port -> span 8 per bank. All four A ports come
  //         first, then all four B ports (the cost model emits A then B).
  //         skew window m + k - 1 = 16 + 32 - 1 = 47 -> nominal 47.
  // writeback: 16 acc rows / 4 banks = 4 rows/bank at the 64 B port ->
  //         span 4 per bank; nominal = max(n=16, 4) + acc_read_scale(2) +
  //         acc_read_act(1) = 19.
  // tail:   pure time tail, calibration zero -> nominal 0, no demands.
  // lower bound = 4 + 47 + 19 + 0 = 70.
  const std::string expected =
      "quote lower_bound=70\n"
      "  phase prefill nominal=4\n"
      "    block_follow array#0 tag=array\n"
      "    cycle acc_bank#0.wr write span=4 tag=fill role=zero_writer\n"
      "  phase input nominal=47\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase writeback nominal=19\n"
      "    cycle acc_bank#0.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#1.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#2.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#3.wr write span=4 tag=C role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}

// preload = "bias" pours partial sums: reads the acc bank as "execute",
// one row-request per m row, and is the only C read in the dialect.
TEST_F(CostModelMatmulTest, MatmulBiasPreloadReadsAcc) {
  Operation *op = firstOpOf(kMatmulBiasText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // preload: bias pours the D operand from acc; m = 16 rows over 4 banks
  //         = 4 rows/bank at 64 B port width -> span 4 per bank; banks
  //         serve in parallel, nominal = 4. demands[0] is the array the
  //         fill rides on, then one acc read per bank (Role::Execute, the
  //         only C read in the dialect).
  // input:  k = 16 -> skew window m + k - 1 = 31 -> nominal 31.
  // writeback = false drops the writeback phase.
  // lower bound = 4 + 31 + 0 = 35.
  const std::string expected =
      "quote lower_bound=35\n"
      "  phase prefill nominal=4\n"
      "    block_follow array#0 tag=array\n"
      "    cycle acc_bank#0.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#1.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#2.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#3.rd read span=4 tag=fill role=execute\n"
      "  phase input nominal=31\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}

// accumulate = "continue" skips the preload phase (addr_setup is zero on
// this target); writeback = false drops the writeback phase.
TEST_F(CostModelMatmulTest, MatmulContinueWithoutWriteback) {
  Operation *op = firstOpOf(kMatmulContinueText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*target);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // continue skips the preload phase; writeback = false drops the
  // writeback phase: only input + tail. k = 16 -> each A/B operand is 32
  // rows / 4 banks = 8 rows/bank, span 8; skew window m + k - 1 =
  // 16 + 16 - 1 = 31 -> nominal 31.
  const std::string expected =
      "quote lower_bound=31\n"
      "  phase input nominal=31\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}

// host_issue > 0 prepends a `host` phase (nominal 0) to every op,
// modelling the serial RoCC issue channel.
TEST_F(CostModelMatmulTest, MatmulQuoteWithHostIssue) {
  auto hostTarget = buildTargetWithCalib(/*hostIssue=*/7, /*tlb=*/0,
                                         /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(hostTarget, nullptr);
  Operation *op = firstOpOf(kMatmulZeroWbText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*hostTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // host phase first (nominal 0, host channel span 7), then the base
  // preload(4) + input(47) + writeback(19) + tail(0). lower bound
  // excludes the host phase: 4 + 47 + 19 = 70.
  const std::string expected =
      "quote lower_bound=70\n"
      "  phase host nominal=0\n"
      "    host_issue host#0 span=7 tag=issue\n"
      "  phase prefill nominal=4\n"
      "    block_follow array#0 tag=array\n"
      "    cycle acc_bank#0.wr write span=4 tag=fill role=zero_writer\n"
      "  phase input nominal=47\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase writeback nominal=19\n"
      "    cycle acc_bank#0.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#1.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#2.wr write span=4 tag=C role=execute\n"
      "    cycle acc_bank#3.wr write span=4 tag=C role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}

// accumulate = "continue" on a target with addr_setup > 0 inserts an
// addr_setup phase between the (skipped) preload and the input phase,
// occupying the array's fill channel without any SRAM demand.
TEST_F(CostModelMatmulTest, MatmulContinueWithAddrSetup) {
  auto asTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/0,
                                       /*addrSetup=*/10, /*biasPour=*/0);
  ASSERT_NE(asTarget, nullptr);
  Operation *op = firstOpOf(kMatmulContinueText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*asTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // addr_setup(10) before input(31); no preload (continue), no writeback.
  // lower bound = 10 + 31 = 41.
  const std::string expected =
      "quote lower_bound=41\n"
      "  phase addr_setup nominal=10\n"
      "    block_follow array#0 tag=array\n"
      "  phase input nominal=31\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}

// preload = "bias" on a target with bias_pour > 0 widens the preload
// nominal window by the pour cost on top of the acc bank read span,
// without adding any new demand.
TEST_F(CostModelMatmulTest, MatmulBiasPreloadWithPour) {
  auto pourTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/0,
                                         /*addrSetup=*/0, /*biasPour=*/6);
  ASSERT_NE(pourTarget, nullptr);
  Operation *op = firstOpOf(kMatmulBiasText);
  ASSERT_NE(op, nullptr);
  SystolicOsCostModel model(*pourTarget);
  auto est = model.evaluate(op);
  ASSERT_TRUE(est.has_value());

  // preload: bank read span 4 + bias_pour 6 = nominal 10; the four acc
  // read demands are unchanged. input 31 (k=16), no writeback.
  // lower bound = 10 + 31 = 41.
  const std::string expected =
      "quote lower_bound=41\n"
      "  phase prefill nominal=10\n"
      "    block_follow array#0 tag=array\n"
      "    cycle acc_bank#0.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#1.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#2.rd read span=4 tag=fill role=execute\n"
      "    cycle acc_bank#3.rd read span=4 tag=fill role=execute\n"
      "  phase input nominal=31\n"
      "    block_follow array#0 tag=array\n"
      "    cycle spad_bank#0.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=A role=execute\n"
      "    cycle spad_bank#0.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#1.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#2.rd read span=8 tag=B role=execute\n"
      "    cycle spad_bank#3.rd read span=8 tag=B role=execute\n"
      "  phase tail nominal=0\n";
  EXPECT_EQ(est->str(), expected);
}
