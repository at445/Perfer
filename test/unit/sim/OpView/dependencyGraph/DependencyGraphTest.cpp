// DependencyGraphTest.cpp - Unit tests for DependencyGraph.
//
// The token dependencies of the token_chain program.

#include "TestUtils.hpp"

#include "perf/Sim/ExecutionView.h"
#include "perf/Sim/DependencyGraph.h"

using namespace mlir;
using namespace perf;
using namespace perftest;

namespace {

class DependencyGraphTest : public SimViewTestBase {
protected:
  void SetUp() override {
    SimViewTestBase::SetUp();
    module = parseProgram("token_chain");
    ASSERT_TRUE(module);
    view = ExecutionView::build(*module);
  }

  OwningOpRef<ModuleOp> module;
  ExecutionView view;
};

} // namespace

TEST_F(DependencyGraphTest, TokenEdgesFormExpectedGraph) {
  auto deps = DependencyGraph::build(view);

  // Program order ids: la(0) lb(1) c0(2) st(3).
  // Edges: la -> c0, lb -> c0, c0 -> st.
  EXPECT_TRUE(deps.predecessors(0).empty()); // la:  source
  EXPECT_TRUE(deps.predecessors(1).empty()); // lb:  source

  ASSERT_EQ(deps.predecessors(2).size(), 2u); // c0 <- {la, lb}
  EXPECT_EQ(deps.predecessors(3).size(), 1u); // st <- c0
  EXPECT_EQ(deps.predecessors(3)[0], 2u);

  EXPECT_EQ(deps.successors(0).size(), 1u); // la -> c0
  EXPECT_EQ(deps.successors(2).size(), 1u); // c0 -> st
}

TEST_F(DependencyGraphTest, ReadyTracksDoneMarks) {
  auto deps = DependencyGraph::build(view);

  EXPECT_TRUE(deps.readyByDeps(0));
  EXPECT_TRUE(deps.readyByDeps(1));
  EXPECT_FALSE(deps.readyByDeps(2)); // needs la, lb
  EXPECT_FALSE(deps.readyByDeps(3)); // needs c0

  deps.markDone(0, 36);
  deps.markDone(1, 68);
  EXPECT_TRUE(deps.readyByDeps(2));
  EXPECT_FALSE(deps.readyByDeps(3));

  deps.markDone(2, 100);
  EXPECT_TRUE(deps.readyByDeps(3));
  EXPECT_EQ(deps.doneTime(2), 100u);
}
