// CostModel.h - Per-op timing quotes: nominal windows + resource demands.
//
// A CostModel answers "which windows this op passes through and which
// resource demands it raises" — never "when it starts", and never aware of
// any queueing state. The Quote is a pure function of (op instance,
// TargetModel): the target is injected at construction, so the only
// variable of evaluate() is the op.
//
// The quote shape is the phase chain (v0.5): each Phase carries a nominal
// window plus a list of Demands. Demand is a type hierarchy — the type
// decides the settlement path in the engine, it is not a field switch:
//
//   BlockQueueDemand   settle at declaration: fifo queue, then exclusive
//                      span (DMA channel controller).
//   BlockFollowDemand  suspended; booked afterwards onto the phase's actual
//                      window (the array itself).
//   CycleDemand        suspended onto the timeline; arbitrated cycle by
//                      cycle by priority (bank ports, and the shared
//                      dram_bus). The only kind that carries a priority
//                      role.
//
// Roles ("execute", "dma_load", "dma_store", "zero_writer") are client
// classes of the target contract (core spec section 5.3): the cost model
// assigns one when quoting a CycleDemand and the engine judges by the
// table. The cost model itself holds no table and no arbitration state.

#ifndef PERF_SIM_COSTMODEL_H
#define PERF_SIM_COSTMODEL_H

#include "perf/Sim/ExecutionView.h"
#include "perf/Sim/TargetModel.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace perf {

//===----------------------------------------------------------------------===//
// OpInstance
//===----------------------------------------------------------------------===//

/// A dynamic execution instance of a static IR node. The MVP handles
/// straight-line code only, so one `Operation *` is one instance; the
/// alias keeps the "static node vs
/// runtime instance" distinction visible in signatures without paying for
/// a wrapper type. When loop support lands, this becomes
/// `struct OpInstance { Operation *op; IterationVector iterations; }` and
/// dynamic instances are still never materialized as new MLIR ops.
using OpInstance = mlir::Operation *;

//===----------------------------------------------------------------------===//
// Arbitration roles (core spec section 5.3 client classes)
//===----------------------------------------------------------------------===//

enum class Role { Execute, DmaLoad, DmaStore, ZeroWriter };

/// String form used in reports and contention attribution, e.g. "dma_load".
llvm::StringRef roleName(Role role);

//===----------------------------------------------------------------------===//
// Demand type hierarchy
//===----------------------------------------------------------------------===//

enum class Direction { Read, Write };

/// String form of a transfer direction: "read" | "write".
llvm::StringRef directionName(Direction d);

/// Base of the demand hierarchy: the immutable hand-over data from cost
/// model to engine. `resource` is the ledger key (an executor instance name
/// like "dma_read#0", a link like "dram_bus#0", or a derived bank port like
/// "spad_bank#0.wr"). `tag` labels the sub-stream for contention
/// attribution (e.g. "A", "B", "C"). `kind` is the llvm casting
/// discriminator; the settlement path is keyed off the concrete type.
struct Demand {
  enum class Kind { BlockQueue, BlockFollow, Cycle, HostIssue };

  std::string resource;
  Direction direction = Direction::Read;
  std::string tag;
  int64_t span = 0; // requested cycles (Cycle) or occupied/booked span (Block*)
  Kind kind;

  Demand(Kind kind, std::string resource, Direction dir, std::string tag,
         int64_t span)
      : resource(std::move(resource)), direction(dir), tag(std::move(tag)),
        span(span), kind(kind) {}
  // Out-of-line: the key function that anchors the vtable / typeinfo under
  // -fno-rtti (an inline `= default` here would leave `typeinfo for Demand`
  // undefined for translation units that construct a concrete Demand).
  virtual ~Demand();

  /// A single-line, stable rendering of this demand for tests and dumps,
  /// e.g. `cycle dram_bus#0 read tag=bus span=32 role=dma_load`. The lead
  /// token is the demand kind; every field carries its name so the string
  /// is self-describing and order-stable.
  virtual std::string str() const;
};

/// Fifo queue then exclusive span (DMA channel controller).
struct BlockQueueDemand : Demand {
  using Demand::Demand;

  BlockQueueDemand(std::string resource, Direction dir, std::string tag,
                   int64_t span)
      : Demand(Kind::BlockQueue, std::move(resource), dir, std::move(tag),
               span) {}
  ~BlockQueueDemand() override; // key function (anchors vtable under -fno-rtti)

  static bool classof(const Demand *d) { return d->kind == Kind::BlockQueue; }
};

/// Occupancy follows the phase's actual window; booked at finish time
/// (the array executor itself).
struct BlockFollowDemand : Demand {
  BlockFollowDemand(std::string resource, std::string tag)
      : Demand(Kind::BlockFollow, std::move(resource), Direction::Read,
               std::move(tag), 0) {}
  ~BlockFollowDemand() override; // key function (anchors vtable under -fno-rtti)

  static bool classof(const Demand *d) { return d->kind == Kind::BlockFollow; }
};

/// Host issue: a global serial channel every RoCC instruction must be issued
/// through. Unlike BlockQueue, the issue cost is NOT part of the op's
/// completion window — the host issues the next instruction while the
/// previous one is still executing, so the cost only ever shows up as a
/// *start* delay for an instruction whose token/resource is ready before the
/// host gets to it (an issue stall); otherwise it is hidden by the pipeline.
struct HostIssueDemand : Demand {
  HostIssueDemand(std::string resource, int64_t span)
      : Demand(Kind::HostIssue, std::move(resource), Direction::Read, "issue",
               span) {}
  ~HostIssueDemand() override; // key function (anchors vtable under -fno-rtti)

  static bool classof(const Demand *d) { return d->kind == Kind::HostIssue; }
};

/// Cycle-by-cycle priority contention on a bank port or the shared
/// dram_bus. The only demand kind carrying an arbitration role.
struct CycleDemand : Demand {
  Role role;

  CycleDemand(std::string resource, Direction dir, std::string tag,
              int64_t span, Role role)
      : Demand(Kind::Cycle, std::move(resource), dir, std::move(tag), span),
        role(role) {}

  static bool classof(const Demand *d) { return d->kind == Kind::Cycle; }

  std::string str() const override;
};

//===----------------------------------------------------------------------===//
// Phase / Quote
//===----------------------------------------------------------------------===//

/// One stage of an op's life: a nominal window (isolated, contention-free
/// cycle count) plus the demands that land inside it.
struct Phase {
  std::string name; // "issue" | "transfer" | "init" | "input" | "writeback" | "tail"
  int64_t nominalWindow = 0;
  llvm::SmallVector<std::unique_ptr<Demand>, 4> demands;
  /// TLB-amortization key: the DRAM 4 KiB page this op touches ("page:N"),
  /// or the DRAM memref's stable SSA identity as a fallback when `page` is
  /// unset. Empty = not deduplicated (hand-built PlaybackSpec tlb phases
  /// degrade to a single global warm bit). Only DmaCostModel's "tlb" phase
  /// sets it; the engine dedups warm on this key.
  std::string tlbKey;

  /// Multi-line rendering: a `phase` header line with name and nominal
  /// window, then each demand indented on its own line. Stable order (the
  /// demand order the cost model emitted), so tests can match the whole
  /// block.
  std::string str() const;
};

/// The full quote: an ordered phase chain plus the isolated lower bound
/// (all demands served with zero queueing). `lastInputPhase` indexes the
/// phase after which the op's SRAM inputs (and, for matmul, the resident
/// array output) have been consumed — the earliest safe moment for a
/// successor to overwrite the sources. Token predecessors that carry a
/// pure WAR meaning (no true data flows along the edge) release at this
/// phase rather than at op done, so a writeback/drain tail never
/// over-serializes a buffer reuse. Derived reporting quantities
/// (per-op duration = done - start, per-resource busy) are projected by the
/// engine and report layers; they never steer the quote itself.
struct Quote {
  llvm::SmallVector<Phase, 4> phases;
  int64_t isolatedLowerBound = 0;
  /// Index of the last input-consuming phase; -1 when the quote is opaque
  /// (conservative: WAR successors wait for the whole op).
  int lastInputPhase = -1;

  /// Full rendering of the quote: every phase block in order, then a final
  /// `isolated_lower_bound=N` line. This is the canonical shape tests
  /// assert against.
  std::string str() const;
};

//===----------------------------------------------------------------------===//
// CostModel
//===----------------------------------------------------------------------===//

/// Abstract per-op timing model. The target snapshot is injected at
/// construction: within one simulation the config is immutable, and derived
/// constants (bank splits, burst counts) are
/// computed once here rather than per op. A CostModel must not hold any
/// state that varies with simulation progress; evaluate() is a pure
/// function of the op instance.
class CostModel {
public:
  explicit CostModel(const TargetModel &target) : target_(target) {}
  virtual ~CostModel() = default;

  virtual std::optional<Quote>
  evaluate(OpInstance op) const = 0;

protected:
  const TargetModel &target_; // lifetime: outlives the model (request scope)
};

//===----------------------------------------------------------------------===//
// DmaCostModel
//===----------------------------------------------------------------------===//

/// Quotes dma_load / dma_store:
///
///   Phase "issue":    nominal = fixed_latency_cycles, holding the channel
///                     controller (BlockQueue on the placement executor).
///   Phase "transfer": nominal = max(bus transfer cycles, bank port
///                     cycles); raises two-sided demands in parallel —
///                     dma_load = dram bus Read + dst bank port Write,
///                     dma_store = src bank port Read + dram bus Write.
///
/// The bus side is a CycleDemand on dram_bus#0 spanning the bus transfer
/// cycles (the shared serial channel contends cycle by cycle); the bank
/// side is one CycleDemand per covered bank (row range expanded through
/// the space's interleave policy), each spanning the burst count of that
/// bank's share. The two sides are parallel bottlenecks and are never
/// summed serially.
class DmaCostModel : public CostModel {
public:
  using CostModel::CostModel;

  std::optional<Quote> evaluate(OpInstance op) const override;
};

//===----------------------------------------------------------------------===//
// SystolicOsCostModel
//===----------------------------------------------------------------------===//

/// Quotes matmul (fused preload+compute+optional writeback), at SRAM
/// row-request granularity.
///
/// matmul, accumulate = "fresh" without D (zero synthesis):
///   Phase "preload": the zero-writer CycleDemand on the acc bank port
///                    fills the PE registers. No SRAM read is raised.
///
/// matmul, accumulate = "fresh" with D (bias preload, pour partial sums):
///   Phase "preload": reads the D bank via an "execute" CycleDemand.
///                    This is the only C-family read in the whole dialect.
///
/// matmul, accumulate = "continue": no preload phase; the resident
/// accumulator is inherited from the previous matmul along the token
/// chain.
///
/// compute phase (all forms):
///   Phase "input":     nominal = m + k - 1 skewed input window; demands =
///                      BlockFollow on the array + A and B CycleDemands on
///                      the spad bank ports ("execute", k rows per bank,
///                      split by interleave).
///   Phase "writeback": only when writeback = true; nominal = n +
///                      acc_read_scale + acc_read_act; an "execute"
///                      CycleDemand of n rows on the acc bank port.
///   Phase "tail":      pure time tail, no resource.
///
/// A matmul never raises a C bank read outside of the D-present preload
/// form — C is written only by writeback (structural rule, core spec
/// section 2.4).
class SystolicOsCostModel : public CostModel {
public:
  using CostModel::CostModel;

  std::optional<Quote> evaluate(OpInstance op) const override;

private:
  std::optional<Quote> evalMatmul(class MatmulOp op) const;
};

//===----------------------------------------------------------------------===//
// Dispatch
//===----------------------------------------------------------------------===//

/// Evaluate any executor op through its kind's model. Returns nullopt for
/// ops with no timing semantics (or when the placement's config is absent —
/// a malformed target the verifier should have rejected).
std::optional<Quote> evaluateOp(OpInstance op,
                                const TargetModel &target);

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

/// A contiguous row range [baseRow, baseRow + rows) expanded into per-bank
/// (portName, rowCount) shares through the space's interleave policy:
/// "low" (bank = row % banks) or "high" (bank = row / rowsPerBank). Port
/// names are derived as "<space>_bank#<i>.<rd|wr>" (core spec section 5.2);
/// shares are returned in ascending bank order.
llvm::SmallVector<std::pair<std::string, int64_t>, 4>
expandBankPorts(const SRAMConfig &space, int64_t baseRow, int64_t rows,
                Direction dir);

/// The bank index of a row under the space's interleave policy.
int64_t bankOf(const SRAMConfig &space, int64_t row);

/// Extract the on-chip row range of a memref-typed value's #perf.space.
/// Returns nullopt when the value carries no perf space attribute (a
/// malformed program the verifier should have rejected).
std::optional<std::pair<int64_t, int64_t>> rowRangeOf(mlir::Value v);

} // namespace perf

#endif // PERF_SIM_COSTMODEL_H
