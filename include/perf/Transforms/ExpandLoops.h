// ExpandLoops.h - Static control-flow linearization for the perf dialect.
//
// Expands statically-decidable structured control flow (scf.for with
// constant bounds/step, constant-condition scf.if) into straight-line IR
// before verification and replay. Irregular control flow (non-constant
// bounds, dynamic scf.if, scf.while) is rejected explicitly with an error
// diagnostic, never silently dropped.
//
// This is the simulation fallback path: when steady-state fast-forwarding
// (march op) is not applicable, the region is physically expanded and the
// replay engine processes the resulting straight-line IR. The verifiers
// (R1-R6) do not run on the unexpanded IR; they operate on the expanded
// form or on the symbolic partial order (see architecture doc §4).

#ifndef PERF_TRANSFORMS_EXPANDLOOPS_H
#define PERF_TRANSFORMS_EXPANDLOOPS_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/LogicalResult.h"

namespace perf {

/// Expand all statically-decidable scf.for and constant scf.if in the
/// module into straight-line IR.
///
/// Returns success when every structured control-flow op was expanded.
/// Returns failure (with an emitted diagnostic) when an irregular
/// control-flow op is encountered:
///   - scf.for with a non-constant lower bound, upper bound, or step;
///   - scf.if with a non-constant condition;
///   - any other unstructured control flow (scf.while, etc.).
llvm::LogicalResult expandScfLoops(mlir::ModuleOp module);

} // namespace perf

#endif // PERF_TRANSFORMS_EXPANDLOOPS_H
