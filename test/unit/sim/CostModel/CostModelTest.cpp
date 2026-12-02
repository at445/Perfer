// CostModelTest.cpp - Unit tests for DmaCostModel and SystolicOsCostModel.
//
// Covers the quote shape and the nominal numbers of each executor op, on
// the flat target (spad: 4 banks x 16 B rows, low interleave; acc:
// 4 banks x 64 B rows; dma fixed_latency 20, burst 64 B; dram_bus
// 16 B/cycle; calibration all zero; array 16x16, input_skew, pipelined,
// acc_read_scale 2 + acc_read_act 1).

#include "TestUtils.hpp"

#include "perf/Sim/CostModel.h"
#include "perf/Sim/ExecutionView.h"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

class CostModelTest : public TargetModelTestBase {
protected:
  void SetUp() override {
    TargetModelTestBase::SetUp();
    context.loadDialect<func::FuncDialect>();
    context.loadDialect<memref::MemRefDialect>();
    auto model = buildFromText(readFile(dataDir + "/target.mlir"));
    ASSERT_TRUE(succeeded(model));
    target = std::make_unique<TargetModel>(std::move(*model));

    module = std::make_unique<OwningOpRef<ModuleOp>>(
        parseSourceString<ModuleOp>(
            readFile(dataDir + "/program.mlir"), &context));
    ASSERT_TRUE(module && module->get());
    ExecutionView built = ExecutionView::build(**module);
    // token_chain fixture: la(0) lb(1) c0(2) st(3).
    ops = llvm::to_vector(built.ops());
    ASSERT_EQ(ops.size(), 4u);
  }

  // Build a TargetModel from the shared target fixture with calibration
  // values overridden, so individual tests can exercise non-zero
  // host_issue / tlb / addr_setup / bias_pour paths without touching the
  // shared fixture (which keeps all corrections at zero for the other
  // tests).
  std::unique_ptr<TargetModel>
  buildTargetWithCalib(int64_t hostIssue, int64_t tlb, int64_t addrSetup,
                       int64_t biasPour) {
    auto mod = parseModule(readFile(dataDir + "/target.mlir"));
    if (!mod)
      return nullptr;
    auto targetAttr = llvm::dyn_cast_if_present<perf::TargetAttr>(
        mod->getAttr("perf.target"));
    if (!targetAttr)
      return nullptr;

    // Rebuild the array executor attr with the requested addr_setup /
    // bias_pour, leaving every other parameter untouched.
    llvm::SmallVector<Attribute, 4> newExecutors;
    for (auto ex : targetAttr.getExecutors()) {
      auto family = cast<perf::ExecutorFamilyAttr>(ex);
      if (family.getKind() == "array") {
        auto a = cast<perf::ArrayAttr>(family.getConfig());
        auto rebuilt = perf::ArrayAttr::get(
            &context, a.getTopology(), a.getMeshRows(), a.getMeshCols(),
            a.getTileRows(), a.getTileCols(), a.getPeLatencyCycles(),
            a.getInputSkew(), a.getInterTilePipelined(),
            a.getAccReadScaleCycles(), a.getAccReadActCycles(), addrSetup,
            biasPour);
        newExecutors.push_back(perf::ExecutorFamilyAttr::get(
            &context, family.getKind(), family.getCount(),
            family.getSpaces(), rebuilt));
      } else {
        newExecutors.push_back(ex);
      }
    }
    auto newTarget = perf::TargetAttr::get(
        &context, targetAttr.getVersion(), targetAttr.getTargetName(),
        targetAttr.getFrequencyMhz(), targetAttr.getMemorySpaces(),
        mlir::ArrayAttr::get(&context, newExecutors),
        targetAttr.getLinks());

    auto calib = perf::CalibrationAttr::get(&context, hostIssue, tlb);
    auto prior = perf::PriorAttr::get(&context, targetAttr.getVersion(),
                                      "test_prior_override", calib);
    auto model = perf::TargetModel::build(newTarget, prior);
    if (failed(model))
      return nullptr;
    return std::make_unique<TargetModel>(std::move(*model));
  }

  std::unique_ptr<TargetModel> target;
  std::unique_ptr<OwningOpRef<ModuleOp>> module;
  SmallVector<Operation *> ops;
};

} // namespace

//===----------------------------------------------------------------------===//
// DmaCostModel
//===----------------------------------------------------------------------===//

TEST_F(CostModelTest, DmaLoadQuote) {
  DmaCostModel model(*target);
  auto est = model.evaluate(ops[0]); // la: 512 B into spad rows [0,32)
  ASSERT_TRUE(est.has_value());

  // Two phases: issue (fixed latency, channel BlockQueue) + transfer
  // (bus CycleDemand parallel with per-bank CycleDemands).
  //
  // nominal(transfer) = max(bus span, bank span). The transfer moves
  // 512 B into the buffer #perf.space<"spad", 0, 32> (32 rows); the bus
  // side and the bank side are costed independently and the slower wins.
  //
  // Bus side (link: #perf.link<dram_bus, bytes_per_cycle = 16>,
  //           burst: #perf.dma<bytes_per_burst = 64>):
  //   step 1  n_bursts         = ceil(bytes / bytes_per_burst)
  //                            = ceil(512 / 64)          = 8
  //   step 2  cycles_per_burst = ceil(bytes_per_burst / bytes_per_cycle)
  //                            = ceil(64 / 16)           = 4
  //   step 3  bus span         = n_bursts x cycles_per_burst
  //                            = 8 x 4                   = 32
  //
  // Bank side (sram: #perf.sram<"spad", banks = 4, row_width_bytes = 16,
  //            port_width_bytes = 16, interleave = "low">). The bank side
  // is NOT costed from the 512 B; "rows" = 32 is the third field of the
  // operand type #perf.space<"spad", base_row = 0, rows = 32>
  // (SpaceAttr::getRows):
  //   step 1  share_rows  = rows / banks   (low interleave spreads the 32 rows
  //                       = 32 / 4 = 8      evenly, 8 per bank)
  //   step 2  share_bytes = share_rows x row_width_bytes
  //                       = 8 x 16          = 128
  //   step 3  bank span   = ceil(share_bytes / port_width_bytes)
  //                       = ceil(128 / 16)  = 8  (per bank, 4 banks parallel)
  //
  // nominal = max(bus 32, bank 8) = 32; lower bound = 20 + 32 = 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

TEST_F(CostModelTest, DmaStoreQuote) {
  DmaCostModel model(*target);
  auto est = model.evaluate(ops[3]); // st: 1024 B from acc rows [0,16)
  ASSERT_TRUE(est.has_value());

  // Mirror of DmaLoadQuote with the directions flipped (bus Write, bank
  // Read) and the acc space instead of spad. The store drains 1024 B out
  // of the buffer #perf.space<"acc", 0, 16> (16 rows).
  //
  // Bus side (link bytes_per_cycle = 16, burst bytes_per_burst = 64):
  //   n_bursts         = ceil(1024 / 64)         = 16
  //   cycles_per_burst = ceil(64 / 16)           = 4
  //   bus span         = 16 x 4                  = 64
  //
  // Bank side (sram "acc": banks = 4, row_width = 64, port_width = 64).
  // "rows" = 16 is the third field of #perf.space<"acc", 0, 16>, not the
  // 1024 B:
  //   share_rows  = 16 / 4 = 4        (low interleave, 4 rows per bank)
  //   share_bytes = 4 x 64  = 256
  //   bank span   = ceil(256 / 64) = 4
  //
  // nominal = max(bus 64, bank 4) = 64; lower bound = 20 + 64 = 84.
  const std::string expected =
      "quote lower_bound=84\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_write#0 read span=20 tag=issue\n"
      "  phase transfer nominal=64\n"
      "    cycle dram_bus#0 write span=64 tag=bus role=dma_store\n"
      "    cycle acc_bank#0.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#1.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#2.rd read span=4 tag=bank role=dma_store\n"
      "    cycle acc_bank#3.rd read span=4 tag=bank role=dma_store\n";
  EXPECT_EQ(est->str(), expected);
}

// A buffer spanning multiple banks expands into one CycleDemand per bank.
TEST_F(CostModelTest, DmaLoadMultiBankExpansion) {
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func = cast<func::FuncOp>(
      *mod->getBody()->getOperations().begin());
  Operation *op = &func.getBody().front().front();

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
      "    cycle dram_bus#0 read span=64 tag=bus role=dma_load\n"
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
TEST_F(CostModelTest, DmaLoadBurstPaddingOnBus) {
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func = cast<func::FuncOp>(
      *mod->getBody()->getOperations().begin());
  Operation *op = &func.getBody().front().front();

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
      "    cycle dram_bus#0 read span=8 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=2 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=1 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=1 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=1 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

//===----------------------------------------------------------------------===//
// SystolicOsCostModel: matmul
//===----------------------------------------------------------------------===//

TEST_F(CostModelTest, MatmulQuoteZeroPreloadWriteback) {
  SystolicOsCostModel model(*target);
  auto est = model.evaluate(ops[2]); // c0: fresh/zeros, m=n=16, k=32, writeback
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
      "  phase preload nominal=4\n"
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
TEST_F(CostModelTest, MatmulBiasPreloadReadsAcc) {
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func2 = cast<func::FuncOp>(
      *mod->getBody()->getOperations().begin());
  auto matmulOp = cast<MatmulOp>(&func2.getBody().front().front());

  SystolicOsCostModel model(*target);
  auto est = model.evaluate(matmulOp.getOperation());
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
      "  phase preload nominal=4\n"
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
TEST_F(CostModelTest, MatmulContinueWithoutWriteback) {
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func3 = cast<func::FuncOp>(
      *mod->getBody()->getOperations().begin());
  auto matmulOp = cast<MatmulOp>(&func3.getBody().front().front());

  SystolicOsCostModel model(*target);
  auto est = model.evaluate(matmulOp.getOperation());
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

//===----------------------------------------------------------------------===//
// Dispatch and role names
//===----------------------------------------------------------------------===//

TEST_F(CostModelTest, EvaluateOpDispatch) {
  EXPECT_EQ(evaluateOp(ops[0], *target)->phases[0].name, "issue");
  EXPECT_EQ(evaluateOp(ops[2], *target)->phases[0].name, "preload");
}

TEST_F(CostModelTest, RoleNames) {
  EXPECT_EQ(roleName(Role::Execute), "execute");
  EXPECT_EQ(roleName(Role::DmaLoad), "dma_load");
  EXPECT_EQ(roleName(Role::DmaStore), "dma_store");
  EXPECT_EQ(roleName(Role::ZeroWriter), "zero_writer");
}

TEST_F(CostModelTest, DirectionNames) {
  EXPECT_EQ(directionName(Direction::Read), "read");
  EXPECT_EQ(directionName(Direction::Write), "write");
}

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

TEST_F(CostModelTest, BankInterleaveLow) {
  const auto space = target->findMemSpace("spad");
  ASSERT_TRUE(space.has_value());
  EXPECT_EQ(bankOf(*space, 0), 0);
  EXPECT_EQ(bankOf(*space, 1), 1);
  EXPECT_EQ(bankOf(*space, 4), 0);
  // Rows [0,32): banks 0..3 get 8 each, then 0..3 again -> 16 each.
  auto ports = expandBankPorts(*space, 0, 32, Direction::Read);
  ASSERT_EQ(ports.size(), 4u);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(ports[i].first, "spad_bank#" + std::to_string(i) + ".rd");
    EXPECT_EQ(ports[i].second, 8);
  }
}

//===----------------------------------------------------------------------===//
// Calibration-driven phases (tlb / host_issue / addr_setup / bias_pour)
//===----------------------------------------------------------------------===//

// A DMA op with tlb_expectation > 0 gains a `tlb` phase before `issue`,
// occupying the host channel for the expectation window and delaying the
// DMA's completion by the same amount.
TEST_F(CostModelTest, DmaQuoteWithTlbExpectation) {
  auto tlbTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/5,
                                        /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(tlbTarget, nullptr);
  DmaCostModel model(*tlbTarget);
  auto est = model.evaluate(ops[0]); // la: 512 B into spad rows [0,32)
  ASSERT_TRUE(est.has_value());

  // tlb phase: nominal 5 on the host channel, then the unchanged issue(20)
  // + transfer(32) from the base target. The tlb phase is a start delay,
  // not part of the completion window, so the lower bound is 20 + 32 = 52.
  const std::string expected =
      "quote lower_bound=52\n"
      "  phase tlb nominal=5\n"
      "    host_issue host#0 span=5 tag=issue\n"
      "  phase issue nominal=20\n"
      "    block_queue dma_read#0 read span=20 tag=issue\n"
      "  phase transfer nominal=32\n"
      "    cycle dram_bus#0 read span=32 tag=bus role=dma_load\n"
      "    cycle spad_bank#0.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#1.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#2.wr write span=8 tag=bank role=dma_load\n"
      "    cycle spad_bank#3.wr write span=8 tag=bank role=dma_load\n";
  EXPECT_EQ(est->str(), expected);
}

// host_issue > 0 adds a `host` phase to every op (DMA and matmul alike),
// modelling the serial RoCC issue channel. Like the tlb phase it delays
// the op's start but is not part of the completion window.
TEST_F(CostModelTest, MatmulQuoteWithHostIssue) {
  auto hostTarget = buildTargetWithCalib(/*hostIssue=*/7, /*tlb=*/0,
                                         /*addrSetup=*/0, /*biasPour=*/0);
  ASSERT_NE(hostTarget, nullptr);
  SystolicOsCostModel model(*hostTarget);
  auto est = model.evaluate(ops[2]); // c0: fresh/zeros, writeback
  ASSERT_TRUE(est.has_value());

  // host phase first (nominal 0, host channel span 7), then the base
  // preload(4) + input(47) + writeback(19) + tail(0). lower bound
  // excludes the host phase: 4 + 47 + 19 = 70.
  const std::string expected =
      "quote lower_bound=70\n"
      "  phase host nominal=0\n"
      "    host_issue host#0 span=7 tag=issue\n"
      "  phase preload nominal=4\n"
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
TEST_F(CostModelTest, MatmulContinueWithAddrSetup) {
  auto asTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/0,
                                       /*addrSetup=*/10, /*biasPour=*/0);
  ASSERT_NE(asTarget, nullptr);
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func = cast<func::FuncOp>(*mod->getBody()->getOperations().begin());
  auto matmulOp = cast<MatmulOp>(&func.getBody().front().front());

  SystolicOsCostModel model(*asTarget);
  auto est = model.evaluate(matmulOp.getOperation());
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
TEST_F(CostModelTest, MatmulBiasPreloadWithPour) {
  auto pourTarget = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/0,
                                         /*addrSetup=*/0, /*biasPour=*/6);
  ASSERT_NE(pourTarget, nullptr);
  const char *text = R"mlir(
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
  auto mod = parseSourceString<ModuleOp>(text, &context);
  ASSERT_TRUE(mod);
  auto func = cast<func::FuncOp>(*mod->getBody()->getOperations().begin());
  auto matmulOp = cast<MatmulOp>(&func.getBody().front().front());

  SystolicOsCostModel model(*pourTarget);
  auto est = model.evaluate(matmulOp.getOperation());
  ASSERT_TRUE(est.has_value());

  // preload: bank read span 4 + bias_pour 6 = nominal 10; the four acc
  // read demands are unchanged. input 31 (k=16), no writeback.
  // lower bound = 10 + 31 = 41.
  const std::string expected =
      "quote lower_bound=41\n"
      "  phase preload nominal=10\n"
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
