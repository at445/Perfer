// 7_end_to_end - replay a real MLIR program (5 executor ops) against the
// flat target, and check the full timeline, queue-wait attribution, and
// per-resource occupancy. This is the engine's end-to-end acceptance.

#include "TestUtils.hpp"

#include "perf/Sim/PlaybackEngine.h"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

class EndToEndTest : public TargetModelTestBase {
protected:
  void SetUp() override {
    TargetModelTestBase::SetUp();
    context.loadDialect<func::FuncDialect>();
    context.loadDialect<memref::MemRefDialect>();

    auto model = buildFromText(readFile(dataDir + "/target.mlir"));
    ASSERT_TRUE(succeeded(model));
    target = std::make_unique<TargetModel>(std::move(*model));

    module = std::make_unique<OwningOpRef<ModuleOp>>(
        parseSourceString<ModuleOp>(readFile(dataDir + "/program.mlir"),
                                    &context));
    ASSERT_TRUE(module && module->get());
    view = ExecutionView::build(**module);
  }

  SimReport run() {
    auto schedule = ScheduleView::build(view);
    auto deps = DependencyGraph::build(view);
    PlaybackEngine engine(*target, view, std::move(schedule), std::move(deps));
    return engine.run();
  }

  std::unique_ptr<TargetModel> target;
  std::unique_ptr<OwningOpRef<ModuleOp>> module;
  ExecutionView view;
};

// The four-op chain replays as (see CostModelTest for each op's quote):
//   la(0): issue[0,20) + transfer bus[20,52) + 4 banks[20,28)  -> done 52
//   lb(1): issue concurrent with la (max_outstanding=8 -> start 0)
//          transfer bus waits for la's bus -> [52,84)          -> done 84
//   c0(2): gated on max(la=52, lb=84) = 84. The fused op's
//          preload[84,88) + input[88,135) + writeback[135,154) -> done 154
//   st(3): issue[154,174) + transfer bus[174,238)              -> done 238
TEST_F(EndToEndTest, FiveOpChainTimeline) {
  SimReport r = run();

  EXPECT_EQ(r.totalCycles, 238);

  EXPECT_EQ(r.startTime[0], 0);   // la
  EXPECT_EQ(r.doneTime[0], 52);
  EXPECT_EQ(r.startTime[1], 0);   // lb: issues concurrently (8 outstanding slots)
  EXPECT_EQ(r.doneTime[1], 84);
  EXPECT_EQ(r.startTime[2], 84);  // c0 gated on lb
  EXPECT_EQ(r.doneTime[2], 154);
  EXPECT_EQ(r.startTime[3], 154); // st gated on c0
  EXPECT_EQ(r.doneTime[3], 238);
}

TEST_F(EndToEndTest, ConcurrentDmaIssueNoQueueWait) {
  SimReport r = run();
  // max_outstanding=8 lets lb issue concurrently with la: no channel queue
  // wait is attributed to lb.
  EXPECT_EQ(r.losses.lookup("op1").lookup("queue:dma_read#0"), 0);
}

TEST_F(EndToEndTest, ResourceOccupancy) {
  SimReport r = run();
  // dma_read held la's issue (20) + lb's issue (20); dram_read_bus held la
  // (32) + lb (32), dram_write_bus held st (64); array held c0's preload
  // BlockFollow (4) + input BlockFollow (47) = 51.
  EXPECT_EQ(r.occupancy.lookup("dma_read#0"), 40);
  EXPECT_EQ(r.occupancy.lookup("dram_read_bus#0"), 64);
  EXPECT_EQ(r.occupancy.lookup("dram_write_bus#0"), 64);
  EXPECT_EQ(r.occupancy.lookup("array#0"), 51);
}

} // namespace
