// ArrayStateVerifier.cpp - R6 array PE-state provenance verifier.

#include "perf/Analysis/ArrayStateVerifier.h"

#include "perf/Dialect/PerfAttrs.h"
#include "perf/Dialect/PerfOps.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace perf {

namespace {

/// Collect the token values an op depends on.
void collectTokenDeps(Operation *op, SmallVectorImpl<Value> &deps) {
  for (Value operand : op->getOperands()) {
    if (isa<TokenType>(operand.getType()))
      deps.push_back(operand);
  }
}

/// Find the nearest PE-state-defining ancestor (another perf.matmul)
/// reachable from `op` along the token chain, per array resource.
/// Returns the defining op, or nullptr when the chain runs out at a source
/// (token.init / block arg) without ever establishing PE state.
///
/// The search is bounded to the same array resource as `op`: PE state is
/// per-array, so a matmul on a different array does not count.
Operation *peStateSource(Operation *op, StringRef arrayKind, int64_t arrayIndex,
                         const DenseMap<Value, Operation *> &tokenProducer) {
  SmallVector<Value> worklist;
  collectTokenDeps(op, worklist);
  DenseSet<Value> visited;
  DenseSet<Operation *> visitedOps;

  // BFS/DFS backwards; the nearest state-defining op on ANY path is the
  // provenance. Because the token order is a partial order, a matmul's
  // PE state is well-defined only if EVERY backward path either hits a
  // state source first or never establishes one — but for a single array
  // resource the chain is expected to be linear through it, so we report
  // the first source found.
  while (!worklist.empty()) {
    Value tok = worklist.pop_back_val();
    if (!visited.insert(tok).second)
      continue;
    auto it = tokenProducer.find(tok);
    if (it == tokenProducer.end())
      continue; // token.init / block arg: a source, no PE state upstream
    Operation *producer = it->second;
    if (!visitedOps.insert(producer).second)
      continue;

    if (auto matmul = dyn_cast<MatmulOp>(producer)) {
      if (matmul.getResource().getKind() == arrayKind &&
          matmul.getResource().getIndex() == arrayIndex)
        return producer;
    }
    collectTokenDeps(producer, worklist);
  }
  return nullptr;
}

/// Is `ancestor`'s result token reachable from `op` along the token chain,
/// i.e. is `ancestor` ordered before `op`?
bool isTokenAncestor(Operation *ancestor, Operation *op,
                     const DenseMap<Value, Operation *> &tokenProducer) {
  SmallVector<Value> worklist;
  collectTokenDeps(op, worklist);
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value tok = worklist.pop_back_val();
    if (!visited.insert(tok).second)
      continue;
    auto it = tokenProducer.find(tok);
    if (it == tokenProducer.end())
      continue; // token.init / block arg: chain source
    Operation *producer = it->second;
    if (producer == ancestor)
      return true;
    collectTokenDeps(producer, worklist);
  }
  return false;
}

} // namespace

llvm::LogicalResult verifyArrayState(ModuleOp module) {
  bool failed = false;

  DenseMap<Value, Operation *> tokenProducer;
  module.walk([&](Operation *op) {
    if (isa<DmaLoadOp, DmaStoreOp, MatmulOp>(op))
      tokenProducer[op->getResult(0)] = op;
  });

  // R6 provenance: accumulate = "continue" must trace back to another
  // matmul on the same array resource along the token chain.
  module.walk([&](MatmulOp matmul) {
    if (matmul.getAccumulate() != "continue")
      return;

    StringRef kind = matmul.getResource().getKind();
    int64_t index = matmul.getResource().getIndex();

    Operation *source = peStateSource(matmul, kind, index, tokenProducer);
    if (!source) {
      failed = true;
      matmul.emitError()
          << "R6: matmul accumulates onto PE state of unknown origin on '"
          << kind << "#" << index
          << "': no earlier matmul is reachable along the token chain";
    }
  });

  // R6 WAR: a matmul with accumulate = "fresh" overwrites the PE
  // registers. Any other matmul on the same array that is unordered w.r.t.
  // this one (neither a token ancestor nor a token descendant) is a WAR
  // violation: its writeback may not have completed when this preload
  // clobbers the resident state. accumulate = "continue" slices are
  // exempt — carrying the resident accumulator is the point of the K chain.
  module.walk([&](MatmulOp matmul) {
    if (matmul.getAccumulate() != "fresh")
      return;

    StringRef kind = matmul.getResource().getKind();
    int64_t index = matmul.getResource().getIndex();

    module.walk([&](MatmulOp other) {
      if (other == matmul)
        return;
      if (other.getResource().getKind() != kind ||
          other.getResource().getIndex() != index)
        return;
      if (isTokenAncestor(other, matmul, tokenProducer))
        return; // other is ordered before this preload: safe
      if (isTokenAncestor(matmul, other, tokenProducer))
        return; // other consumes our freshly seeded state: safe
      failed = true;
      matmul.emitError()
          << "R6: matmul with accumulate = 'fresh' overwrites PE state on '"
          << kind << "#" << index
          << "' but another matmul on that array is not ordered w.r.t. it "
             "along the token chain (WAR: the previous writeback must "
             "complete first)";
    });
  });

  return failed ? failure() : success();
}

} // namespace perf
