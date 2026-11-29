// CostModel.h - Per-op timing quotes: nominal windows + resource demands.
//
// Architecture doc section 4.6 / 3.2: a CostModel answers "which windows
// this op passes through and which resource demands it raises" — never
// "when it starts", and never aware of any queueing state. The Quote is a
// pure function of (op instance, TargetModel): the target is injected at
// construction (v0.4.1), so the only variable of evaluate() is the op.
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

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace perf {

//===----------------------------------------------------------------------===//
// OpInstance
//===----------------------------------------------------------------------===//

/// A dynamic execution instance of a static IR node (architecture doc
/// section 4.3). The MVP handles straight-line code only, so one
/// `Operation *` is one instance; the alias keeps the "static node vs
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
  enum class Kind { BlockQueue, BlockFollow, Cycle };

  std::string resource;
  Direction direction = Direction::Read;
  std::string tag;
  int64_t span = 0; // requested cycles (Cycle) or occupied/booked span (Block*)
  Kind kind;

  Demand(Kind kind, std::string resource, Direction dir, std::string tag,
         int64_t span)
      : resource(std::move(resource)), direction(dir), tag(std::move(tag)),
        span(span), kind(kind) {}
  virtual ~Demand() = default;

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

  static bool classof(const Demand *d) { return d->kind == Kind::BlockQueue; }
};

/// Occupancy follows the phase's actual window; booked at finish time
/// (the array executor itself).
struct BlockFollowDemand : Demand {
  BlockFollowDemand(std::string resource, std::string tag)
      : Demand(Kind::BlockFollow, std::move(resource), Direction::Read,
               std::move(tag), 0) {}

  static bool classof(const Demand *d) { return d->kind == Kind::BlockFollow; }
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

  /// Multi-line rendering: a `phase` header line with name and nominal
  /// window, then each demand indented on its own line. Stable order (the
  /// demand order the cost model emitted), so tests can match the whole
  /// block.
  std::string str() const;
};

/// The full quote: an ordered phase chain plus the isolated lower bound
/// (all demands served with zero queueing). Derived reporting quantities
/// (per-op duration = done - start, per-resource busy) are projected by the
/// engine and report layers; they never steer the quote itself.
struct Quote {
  llvm::SmallVector<Phase, 4> phases;
  int64_t isolatedLowerBound = 0;

  /// Full rendering of the quote: every phase block in order, then a final
  /// `isolated_lower_bound=N` line. This is the canonical shape tests
  /// assert against.
  std::string str() const;
};

//===----------------------------------------------------------------------===//
// QuoteBuilder
//===----------------------------------------------------------------------===//

/// Assembles a Quote phase by phase and derives `isolatedLowerBound` from
/// the sum of the phase nominal windows. The lower bound is a pure derived
/// quantity (a serialized sum) — it is never maintained separately — so the
/// builder computes it in build() rather than asking the caller to set it.
///
/// CostModel::evaluate stays a pure function that computes nominal windows
/// and demands; the builder is only the assembler that keeps phase order and
/// removes the "declare an empty Quote, then fill its fields" pattern.
/// Demands attach to the most recently added phase.
class QuoteBuilder {
public:
  /// Start a new phase (name + nominal window); subsequent demands attach
  /// to it until the next addPhase.
  QuoteBuilder &addPhase(llvm::StringRef name, int64_t nominal) {
    phases_.push_back(Phase{name.str(), nominal, {}});
    return *this;
  }

  /// Attach a pre-built demand to the current phase (must follow addPhase).
  QuoteBuilder &addDemand(std::unique_ptr<Demand> demand) {
    assert(!phases_.empty() && "addDemand requires a phase");
    phases_.back().demands.push_back(std::move(demand));
    return *this;
  }

  /// Emplace a concrete Demand type T onto the current phase, forwarding the
  /// arguments straight to T's constructor.
  template <typename T, typename... Args>
  QuoteBuilder &emplace(Args &&...args) {
    return addDemand(std::make_unique<T>(std::forward<Args>(args)...));
  }

  /// Finalize: move out the phase chain and derive the isolated lower bound.
  Quote build() {
    Quote q;
    int64_t bound = 0;
    for (const auto &p : phases_)
      bound += p.nominalWindow;
    q.phases = std::move(phases_);
    q.isolatedLowerBound = bound;
    return q;
  }

private:
  llvm::SmallVector<Phase, 4> phases_;
};

//===----------------------------------------------------------------------===//
// CostModel
//===----------------------------------------------------------------------===//

/// Abstract per-op timing model. The target snapshot is injected at
/// construction (architecture doc v0.4.1): within one simulation the config
/// is immutable, and derived constants (bank splits, burst counts) are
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

/// Quotes dma_load / dma_store (architecture doc section 7.1):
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

/// Quotes array_init and systolic OS compute (architecture doc section
/// 7.2), at SRAM row-request granularity.
///
/// array_init, operandless (zero synthesis): a single "init" phase holding
/// the array; the cycle count comes from a zero-writer CycleDemand on the
/// acc bank port (the writes that fill the PE registers), so a DMA store on
/// the same bank can preempt it. No SRAM read is raised.
///
/// array_init, with operand (pour partial sums): the same phase, but the
/// fill reads the acc bank instead: an "execute" CycleDemand of m rows per
/// bank. This is the only op that ever reads C.
///
/// compute (OS):
///   Phase "input":     nominal = m + k - 1 skewed input window; demands =
///                       BlockFollow on the array + A and B CycleDemands on
///                       the spad bank ports ("execute", k rows per bank,
///                       split by interleave).
///   Phase "writeback": only when writeback = true; nominal = n +
///                       acc_read_scale + acc_read_act; an "execute"
///                       CycleDemand of n rows on the acc bank port.
///   Phase "tail":      pure time tail, no resource.
///
/// A compute never raises a C bank read — C is read only by array_init and
/// written only by writeback (structural rule, core spec section 2.5).
class SystolicOsCostModel : public CostModel {
public:
  using CostModel::CostModel;

  std::optional<Quote> evaluate(OpInstance op) const override;

private:
  std::optional<Quote> evalArrayInit(class ArrayInitOp op) const;
  std::optional<Quote> evalCompute(class ComputeOp op) const;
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
