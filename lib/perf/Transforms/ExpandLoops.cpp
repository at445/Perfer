// ExpandLoops.cpp - Static control-flow linearization.

#include "perf/Transforms/ExpandLoops.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;

namespace perf {

namespace {

/// Extract a compile-time integer constant from a Value, when it is a direct
/// arith::ConstantOp result. Returns nullopt otherwise (runtime values and
/// indirectly-computed constants are rejected by design).
std::optional<int64_t> getConstantIndex(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return std::nullopt;
  // IntegerAttr covers both index and signless-integer constants.
  if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue()))
    return intAttr.getInt();
  return std::nullopt;
}

/// Expand one scf.for with constant bounds/step into N cloned body instances.
/// The for op and its region are erased; block arguments (induction var and
/// iter_args) are replaced per iteration:
///   - induction var -> arith.constant of the current index;
///   - iter_arg k (i=0) -> the for's k-th init operand;
///   - iter_arg k (i>=1) -> the (i-1)-th clone of scf.yield's k-th operand.
/// The for's results are replaced by the last iteration's yield operands.
LogicalResult expandForOp(scf::ForOp forOp) {
  auto lb = getConstantIndex(forOp.getLowerBound());
  auto ub = getConstantIndex(forOp.getUpperBound());
  auto step = getConstantIndex(forOp.getStep());
  if (!lb || !ub || !step) {
    return forOp.emitError()
           << "scf.for has a non-constant bound or step: irregular control "
              "flow is rejected, not silently dropped";
  }
  if (*step <= 0) {
    return forOp.emitError() << "scf.for step must be positive";
  }

  // Trip count: half-open [lb, ub) with positive step.
  int64_t tripCount = (*ub - *lb + *step - 1) / *step;
  if (tripCount < 0)
    tripCount = 0;

  Block *body = forOp.getBody();
  auto yieldOp = cast<scf::YieldOp>(body->getTerminator());
  ValueRange inits = forOp.getInitArgs();
  Value inductionVar = forOp.getInductionVar();

  OpBuilder builder(forOp);
  // prevYield[k] tracks the previous iteration's yield operand for iter_arg
  // position k; initialized to the for's init operands for iteration 0.
  SmallVector<Value> prevYield(inits.begin(), inits.end());

  // Clone the body N times, splicing each clone at the for's position.
  for (int64_t i = 0; i < tripCount; ++i) {
    IRMapping mapping;
    // Induction var maps to a constant of the current index value.
    Value idxVal = arith::ConstantOp::create(
        builder, forOp.getLoc(),
        IntegerAttr::get(inductionVar.getType(), *lb + i * *step));
    mapping.map(inductionVar, idxVal);
    // iter_arg k maps to the previous iteration's yield operand (i>=1) or
    // the for's init operand (i=0).
    for (unsigned k = 0; k < inits.size(); ++k) {
      mapping.map(forOp.getRegionIterArg(k), prevYield[k]);
    }

    // Clone every op except the terminator; record the yield's operands.
    for (Operation &op : body->getOperations()) {
      if (isa<scf::YieldOp>(op))
        continue;
      Operation *cloned = builder.clone(op, mapping);
      // Materialize the per-iteration DRAM address for dma ops that carry
      // base_addr + stride: addr = base_addr + idx * stride, where idx is the
      // induction variable's value this iteration. This lets a constant-bound
      // loop compute each iteration's page number for TLB amortization (the
      // stateless CostModel then derives page = addr / page_size) instead of
      // every iteration sharing one static address. Only the directly-cloned
      // dma ops are materialized; a dma nested in a deeper loop is handled
      // when that inner loop is expanded.
      if (auto base = cloned->getAttrOfType<IntegerAttr>("base_addr")) {
        if (auto stride = cloned->getAttrOfType<IntegerAttr>("stride")) {
          const int64_t idx = *lb + i * *step;
          cloned->setAttr("base_addr", builder.getI64IntegerAttr(
                                          base.getInt() + idx * stride.getInt()));
        }
      }
    }
    // The clone's yield operands become the next iteration's iter_arg
    // sources. Map them through the same IRMapping so intra-iteration
    // use-def edges (e.g. matmul -> yield) point at the cloned producer.
    for (unsigned k = 0; k < inits.size(); ++k) {
      Value yv = yieldOp.getOperand(k);
      prevYield[k] = mapping.lookupOrDefault(yv);
    }
  }

  // Replace the for's results with the last iteration's yield operands.
  for (unsigned k = 0; k < inits.size(); ++k) {
    forOp.getResult(k).replaceAllUsesWith(prevYield[k]);
  }

  // Erase the for op (its region and the yield inside go with it).
  forOp.erase();
  return success();
}

/// Resolve one constant-condition scf.if to its selected branch. The if op
/// is erased; the selected branch's ops are inlined at the if's position;
/// the if's results are replaced by the selected branch's yield operands.
LogicalResult resolveIfOp(scf::IfOp ifOp) {
  auto condCst = ifOp.getCondition().getDefiningOp<arith::ConstantOp>();
  if (!condCst) {
    return ifOp.emitError()
           << "scf.if has a non-constant condition: irregular control flow "
              "is rejected, not silently dropped";
  }
  auto boolAttr = dyn_cast<BoolAttr>(condCst.getValue());
  if (!boolAttr) {
    return ifOp.emitError() << "scf.if condition must be a boolean constant";
  }
  bool takeThen = boolAttr.getValue();

  Region &selected = takeThen ? ifOp.getThenRegion() : ifOp.getElseRegion();
  auto yieldOp = cast<scf::YieldOp>(selected.front().getTerminator());

  OpBuilder builder(ifOp);
  // Inline the selected branch's ops (except the terminator), mapping each
  // original op to its clone so the if's results can be replaced with the
  // cloned values, not the originals (which are erased below).
  IRMapping mapping;
  for (Operation &op : selected.front().getOperations()) {
    if (isa<scf::YieldOp>(op))
      continue;
    builder.clone(op, mapping);
  }
  // Replace the if's results with the selected branch's yield operands,
  // mapped to their clones so the replacement survives the if's erasure.
  for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
    Value yv = yieldOp.getOperand(k);
    ifOp.getResult(k).replaceAllUsesWith(mapping.lookupOrDefault(yv));
  }
  ifOp.erase();
  return success();
}

} // namespace

llvm::LogicalResult expandScfLoops(ModuleOp module) {
  // Expand in a fixpoint loop: expanding a for may expose nested fors or
  // ifs inside the cloned body, so walk until no more expandable ops exist.
  // Each iteration handles at least one op, so termination is guaranteed.
  bool changed = true;
  while (changed) {
    changed = false;
    // Handle one scf.for per iteration (erasing it may expose nested fors).
    scf::ForOp forOp;
    module.walk([&](scf::ForOp op) {
      if (!forOp)
        forOp = op;
    });
    if (forOp) {
      if (failed(expandForOp(forOp)))
        return failure();
      changed = true;
      continue;
    }
    // No more fors: resolve one constant scf.if per iteration.
    scf::IfOp ifOp;
    module.walk([&](scf::IfOp op) {
      if (!ifOp)
        ifOp = op;
    });
    if (ifOp) {
      if (failed(resolveIfOp(ifOp)))
        return failure();
      changed = true;
    }
  }
  return success();
}

} // namespace perf
