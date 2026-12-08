// ExpandLoopsTest.cpp - Unit tests for the ExpandLoops transformation.
//
// Programs under test are fixtures: data/<feature>/input/program.mlir.
// Assertions check the expanded module's structure: op counts, SSA token
// chains, and explicit rejection diagnostics for irregular control flow.

#include "TestUtils.hpp"

#include "perf/Transforms/ExpandLoops.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

class ExpandLoopsTest : public SimViewTestBase {
protected:
  void SetUp() override {
    SimViewTestBase::SetUp();
    context.loadDialect<scf::SCFDialect>();
    context.loadDialect<arith::ArithDialect>();
  }

  // Count ops of a given type in the module (walk-based).
  template <typename OpTy> size_t countOps(ModuleOp mod) {
    size_t n = 0;
    mod.walk([&](OpTy) { ++n; });
    return n;
  }
};

} // namespace

// ---------------------------------------------------------------------------
// Positive: static control flow expands to straight-line IR. Each positive
// case asserts the expanded module matches the feature's expected.mlir
// golden (SSA names normalized to %v_N placeholders, comparison is
// structural: op sequence + use-def relations).
// ---------------------------------------------------------------------------

// A basic scf.for with no iter_args expands to N independent clones of the
// loop body. The for op is gone; each clone's token result is a fresh SSA
// value; all clones share the same token.init dependency (no chain).
TEST_F(ExpandLoopsTest, BasicLoopExpandsToNIndependentBodies) {
  auto mod = parseProgram("loop_basic");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  ASSERT_TRUE(succeeded(result));

  EXPECT_EQ(countOps<scf::ForOp>(*mod), 0u);
  EXPECT_TRUE(matchesGolden(*mod, "loop_basic"));
}

// A K-chain loop with a token iter_arg: the block argument in iteration i
// maps to the yield operand of iteration i-1 (i>=1) or the for's init
// operand (i=0). The result of the for is replaced by the last iteration's
// yield operand.
TEST_F(ExpandLoopsTest, KChainIterArgsChainExpandsToLinearChain) {
  auto mod = parseProgram("loop_kchain_iterargs");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  ASSERT_TRUE(succeeded(result));

  EXPECT_EQ(countOps<scf::ForOp>(*mod), 0u);
  EXPECT_TRUE(matchesGolden(*mod, "loop_kchain_iterargs"));
}

// Nested scf.for with independent iter_args: outer 2 x inner 2 = 4 body
// instances. Outer and inner carry edges pair independently and must not
// cross.
TEST_F(ExpandLoopsTest, NestedLoopsExpandToProductWithIndependentChains) {
  auto mod = parseProgram("loop_nested");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  ASSERT_TRUE(succeeded(result));

  EXPECT_EQ(countOps<scf::ForOp>(*mod), 0u);
  EXPECT_TRUE(matchesGolden(*mod, "loop_nested"));
}

// A constant scf.if: exactly one branch survives. The if op is eliminated;
// the selected branch's ops are inlined at the if's position; the fence
// consumes the selected branch's yield value.
TEST_F(ExpandLoopsTest, ConstantIfExpandsToSelectedBranch) {
  auto mod = parseProgram("if_constant");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  ASSERT_TRUE(succeeded(result));

  EXPECT_EQ(countOps<scf::IfOp>(*mod), 0u);
  EXPECT_TRUE(matchesGolden(*mod, "if_constant"));
}

// scf.for + scf.if mixed nesting: the loop expands, and within each body
// clone the constant if is resolved to its selected branch.
TEST_F(ExpandLoopsTest, LoopIfMixedExpandsLoopThenResolvesIf) {
  auto mod = parseProgram("loop_if_mixed");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  ASSERT_TRUE(succeeded(result));

  EXPECT_EQ(countOps<scf::ForOp>(*mod), 0u);
  EXPECT_EQ(countOps<scf::IfOp>(*mod), 0u);
  EXPECT_TRUE(matchesGolden(*mod, "loop_if_mixed"));
}

// ---------------------------------------------------------------------------
// Negative: irregular control flow is rejected explicitly, never silently.
// ---------------------------------------------------------------------------

// A loop whose bound is a runtime value (func block argument) is rejected.
TEST_F(ExpandLoopsTest, RuntimeBoundIsRejected) {
  auto mod = parseProgram("reject_runtime_bound");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  EXPECT_TRUE(failed(result));
}

// A dynamic scf.if (condition is a runtime value) is rejected.
TEST_F(ExpandLoopsTest, DynamicIfIsRejected) {
  auto mod = parseProgram("reject_dynamic_if");
  ASSERT_TRUE(mod);

  auto result = expandScfLoops(*mod);
  EXPECT_TRUE(failed(result));
}
