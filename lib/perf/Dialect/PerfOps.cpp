// PerfOps.cpp - perf dialect op implementations (verifiers + MemoryEffects)

#include "perf/Dialect/PerfOps.h"
#include "perf/Dialect/PerfAttrs.h"
#include "perf/Dialect/PerfDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace perf;

#define GET_TYPEDEF_CLASSES
#include "perf/Dialect/PerfOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "perf/Dialect/PerfOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Helper: check memref space
//===----------------------------------------------------------------------===//

static LogicalResult verifyPerfSpaceMemref(Operation *op, Type type,
                                           StringRef name) {
  auto memrefTy = dyn_cast<MemRefType>(type);
  if (!memrefTy)
    return op->emitOpError("expected a memref type for ") << name;
  if (!memrefTy.hasStaticShape())
    return op->emitOpError("expected static shape for ") << name;
  auto spaceAttr = dyn_cast_if_present<perf::SpaceAttr>(memrefTy.getMemorySpace());
  if (!spaceAttr)
    return op->emitOpError("expected #perf.space memory space for ") << name;
  return success();
}

//===----------------------------------------------------------------------===//
// perf.target_def verifier
//===----------------------------------------------------------------------===//

LogicalResult TargetDefOp::verify() {
  // Structural checks of the config itself (resource families, capacities,
  // ports...) are enforced when TargetModel::build() consumes the attribute;
  // here we only ensure it exists and is well-typed (enforced by ODS).
  return success();
}

LogicalResult PriorDefOp::verify() {
  // Same discipline as TargetDefOp: ODS enforces the attr type; semantic
  // checks belong to the model builder.
  return success();
}

LogicalResult ScheduleOp::verify() {
  // Entries are well-typed by ODS; the legality of the declared order
  // against the token partial order is R3, checked separately in
  // ScheduleLegalityVerifier.
  return success();
}

//===----------------------------------------------------------------------===//
// perf.alloc verifier
//===----------------------------------------------------------------------===//

LogicalResult AllocOp::verify() {
  return verifyPerfSpaceMemref(getOperation(), getResult().getType(), "result");
}

//===----------------------------------------------------------------------===//
// perf.dma_load / perf.dma_store verifier
//===----------------------------------------------------------------------===//

static LogicalResult verifyDmaBytes(Operation *op, int64_t bytes) {
  if (bytes <= 0)
    return op->emitOpError("expected bytes > 0");
  return success();
}

static LogicalResult verifyDmaPage(Operation *op) {
  // `page` is the optional DRAM 4 KiB page index this DMA touches, used only
  // for TLB amortization; when present it must be non-negative.
  if (auto page = op->getAttrOfType<IntegerAttr>("page"))
    if (page.getInt() < 0)
      return op->emitOpError("expected page >= 0");
  return success();
}

static LogicalResult verifyDmaAddr(Operation *op) {
  // `base_addr` is the DRAM virtual address (bytes) this DMA touches and
  // `stride` is the per-iteration address step the scf.for expansion applies.
  // Both feed page-granular TLB amortization; when present they must be
  // non-negative.
  if (auto base = op->getAttrOfType<IntegerAttr>("base_addr"))
    if (base.getInt() < 0)
      return op->emitOpError("expected base_addr >= 0");
  if (auto stride = op->getAttrOfType<IntegerAttr>("stride"))
    if (stride.getInt() < 0)
      return op->emitOpError("expected stride >= 0");
  return success();
}

LogicalResult DmaLoadOp::verify() {
  if (failed(verifyDmaBytes(getOperation(), getBytes())))
    return failure();
  if (failed(verifyDmaPage(getOperation())))
    return failure();
  if (failed(verifyDmaAddr(getOperation())))
    return failure();
  // dst is the on-chip buffer
  return verifyPerfSpaceMemref(getOperation(), getDst().getType(), "dst");
}

LogicalResult DmaStoreOp::verify() {
  if (failed(verifyDmaBytes(getOperation(), getBytes())))
    return failure();
  if (failed(verifyDmaPage(getOperation())))
    return failure();
  if (failed(verifyDmaAddr(getOperation())))
    return failure();
  // src is the on-chip buffer
  return verifyPerfSpaceMemref(getOperation(), getSrc().getType(), "src");
}

//===----------------------------------------------------------------------===//
// perf.matmul verifier
//===----------------------------------------------------------------------===//

LogicalResult MatmulOp::verify() {
  if (getM() <= 0 || getN() <= 0 || getK() <= 0)
    return emitOpError("expected m > 0, n > 0, k > 0");

  if (failed(verifyPerfSpaceMemref(getOperation(), getA().getType(), "a")))
    return failure();
  if (failed(verifyPerfSpaceMemref(getOperation(), getB().getType(), "b")))
    return failure();

  // accumulate must be "fresh" or "continue"
  if (getAccumulate() != "fresh" && getAccumulate() != "continue")
    return emitOpError("expected accumulate to be 'fresh' or 'continue'");

  // The D operand decides the seed source (spec section 2.4):
  // "continue" + D is illegal; "fresh" + D means seed = D (bias
  // preload), "fresh" without D means seed = 0 (hardware-synthesized).
  if (getAccumulate() == "continue" && getD())
    return emitOpError("expected no d operand when accumulate = 'continue'");

  if (Value d = getD())
    if (failed(verifyPerfSpaceMemref(getOperation(), d.getType(), "d")))
      return failure();

  // C is always required: it is the accumulate target, whether or not this
  // instruction carries the writeback phase.
  if (failed(verifyPerfSpaceMemref(getOperation(), getC().getType(), "c")))
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// MemoryEffectsOpInterface
//===----------------------------------------------------------------------===//

void DmaLoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(0));
  effects.emplace_back(MemoryEffects::Write::get(), &getOperation()->getOpOperand(1));
}

void DmaStoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(0));
  effects.emplace_back(MemoryEffects::Write::get(), &getOperation()->getOpOperand(1));
}

void MatmulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // Read on a (operand 0)
  effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(0));
  // Read on b (operand 1)
  effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(1));
  // Write on c (operand 2, always present)
  effects.emplace_back(MemoryEffects::Write::get(), &getOperation()->getOpOperand(2));
  // Read on d when present (operand 3)
  if (getD())
    effects.emplace_back(MemoryEffects::Read::get(), &getOperation()->getOpOperand(3));
}

void FenceOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // fence is a synchronization join: it observes every input token. A
  // conservative Read on each operand keeps generic passes from
  // reordering or deleting it.
  for (auto &operand : getOperation()->getOpOperands())
    effects.emplace_back(MemoryEffects::Read::get(), &operand);
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

void PerfDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "perf/Dialect/PerfOpsTypes.cpp.inc"
      >();
}


