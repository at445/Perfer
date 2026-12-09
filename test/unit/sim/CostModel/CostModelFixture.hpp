// CostModelFixture.hpp - Shared fixture and helpers for the CostModel
// unit tests (base / DMA / matmul).
//
// The only fixture file is data/target.mlir; the prior is built inline
// (zero calibration for the base target, overridden per test through
// buildTargetWithCalib), so no prior.mlir is read from disk. Executor op
// inputs are inline MLIR snippets — one helper per op kind — so no
// program.mlir either.

#ifndef PERF_TEST_COSTMODELFIXTURE_HPP
#define PERF_TEST_COSTMODELFIXTURE_HPP

#include "TestUtils.hpp"

#include "perf/Sim/CostModel.h"
#include "perf/Sim/ExecutionView.h"

namespace perftest {

/// Base for CostModel tests: loads the dialects and builds the base
/// target (zero calibration) from data/target.mlir. Individual tests
/// override calibration through buildTargetWithCalib.
class CostModelTestBase : public TargetModelTestBase {
protected:
  void SetUp() override {
    TargetModelTestBase::SetUp();
    context.loadDialect<mlir::func::FuncDialect>();
    context.loadDialect<mlir::memref::MemRefDialect>();
    auto model = buildTargetWithCalib(/*hostIssue=*/0, /*tlb=*/0,
                                      /*addrSetup=*/0, /*biasPour=*/0);
    ASSERT_NE(model, nullptr);
    target = std::move(model);
  }

  /// Build a TargetModel from the shared target fixture with calibration
  /// values overridden, so individual tests can exercise non-zero
  /// host_issue / tlb / addr_setup / bias_pour paths. The base fixture
  /// keeps all corrections at zero.
  std::unique_ptr<perf::TargetModel>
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
    llvm::SmallVector<mlir::Attribute, 4> newExecutors;
    for (auto ex : targetAttr.getExecutors()) {
      auto family = mlir::cast<perf::ExecutorFamilyAttr>(ex);
      if (family.getKind() == "array") {
        auto a = mlir::cast<perf::ArrayAttr>(family.getConfig());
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

    auto calib = perf::CalibrationAttr::get(&context, hostIssue, tlb,
                                            /*page_size=*/4096,
                                            /*tlb_entries=*/4);
    auto prior = perf::PriorAttr::get(&context, targetAttr.getVersion(),
                                      "test_prior_override", calib);
    auto model = perf::TargetModel::build(newTarget, prior);
    if (mlir::failed(model))
      return nullptr;
    return std::make_unique<perf::TargetModel>(std::move(*model));
  }

  std::unique_ptr<perf::TargetModel> target;

  /// Parse a full module text and return the first op of its function
  /// body. Keeps each test's input self-contained. The module is held by
  /// an OwningOpRef member so the returned op stays alive for the test.
  mlir::Operation *firstOpOf(llvm::StringRef text) {
    moduleRef = std::make_unique<mlir::OwningOpRef<mlir::ModuleOp>>(
        mlir::parseSourceString<mlir::ModuleOp>(text, &context));
    if (!moduleRef || !moduleRef->get())
      return nullptr;
    auto func = mlir::cast<mlir::func::FuncOp>(
        *moduleRef->get().getBody()->getOperations().begin());
    return &func.getBody().front().front();
  }

private:
  std::unique_ptr<mlir::OwningOpRef<mlir::ModuleOp>> moduleRef;
};

} // namespace perftest

#endif // PERF_TEST_COSTMODELFIXTURE_HPP
