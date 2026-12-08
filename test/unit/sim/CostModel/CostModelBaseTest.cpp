// CostModelBaseTest.cpp - Dispatch, name mapping and shared helpers.
//
// Base target: zero calibration, so no host/tlb phase is prepended.

#include "CostModelFixture.hpp"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

using CostModelBaseTest = CostModelTestBase;

// A minimal dma_load input.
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

// A minimal matmul input (fresh/zeros, writeback).
constexpr const char *kMatmulText = R"mlir(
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

} // namespace

TEST_F(CostModelBaseTest, EvaluateOpDispatch) {
  // evaluateOp dispatches on the op kind: dma_load -> DmaCostModel (first
  // phase "issue"), matmul -> SystolicOsCostModel (first phase "prefill").
  // Zero calibration, so no host phase is prepended. Each input lives in
  // its own OwningOpRef so both op pointers stay alive.
  auto dmaModule = parseSourceString<ModuleOp>(kDmaLoadText, &context);
  Operation *dma = &cast<func::FuncOp>(
                        *dmaModule->getBody()->getOperations().begin())
                        .getBody()
                        .front()
                        .front();
  EXPECT_EQ(evaluateOp(dma, *target)->phases[0].name, "issue");

  auto mmModule = parseSourceString<ModuleOp>(kMatmulText, &context);
  Operation *mm = &cast<func::FuncOp>(
                       *mmModule->getBody()->getOperations().begin())
                       .getBody()
                       .front()
                       .front();
  EXPECT_EQ(evaluateOp(mm, *target)->phases[0].name, "prefill");
}

TEST_F(CostModelBaseTest, RoleNames) {
  EXPECT_EQ(roleName(Role::Execute), "execute");
  EXPECT_EQ(roleName(Role::DmaLoad), "dma_load");
  EXPECT_EQ(roleName(Role::DmaStore), "dma_store");
  EXPECT_EQ(roleName(Role::ZeroWriter), "zero_writer");
}

TEST_F(CostModelBaseTest, DirectionNames) {
  EXPECT_EQ(directionName(Direction::Read), "read");
  EXPECT_EQ(directionName(Direction::Write), "write");
}

TEST_F(CostModelBaseTest, BankInterleaveLow) {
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
