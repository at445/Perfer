// PlaybackEngine.h - Discrete-event replay of executor ops against ledgers.
//
// Core spec section 7.3 (simulation semantics): the engine replays the
// compiler's order and introduces no scheduling of its own. Declaration is
// the only entry point; the timeline cursor is the only place arbitration
// happens.
//
//   - interleaved declaration at phase granularity: op ready -> declare its
//     first phase; phase done -> declare the next; last phase done -> mark
//     the op done and wake successors.
//   - declaration invariant: a phase's window_start is never earlier than
//     the declaration instant; the timeline never rewrites settled history
//     (no rollback, no invalidation, no versioning).
//   - actual_start = max(window_start, BlockQueue served); queue wait does
//     not occupy the resource — BlockFollow books from actual_start and a
//     CycleRequest's effective lower bound is actual_start.
//   - exact fast-forward: k = min(each winner's remaining span, time to the
//     next event); the winner is constant within the window, so granting k
//     cycles at once is equivalent to granting cycle by cycle.
//
// The engine owns every runtime object it hands out (PhaseInstance,
// CycleRequest); ledgers and event payloads hold non-owning pointers into
// that store, so no pointer dangles for the duration of a run().

#ifndef PERF_SIM_PLAYBACKENGINE_H
#define PERF_SIM_PLAYBACKENGINE_H

#include "perf/Sim/CostModel.h"
#include "perf/Sim/DependencyGraph.h"
#include "perf/Sim/ExecutionView.h"
#include "perf/Sim/ResourceLedger.h"
#include "perf/Sim/ScheduleView.h"
#include "perf/Sim/TargetModel.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <cstdint>
#include <memory>
#include <queue>
#include <string>
#include <utility>

namespace perf {

/// Stable op identity string for report/stall keys: "op<id>".
inline std::string opName(OpId id) { return "op" + std::to_string(id); }

/// ResourceId -> ledger/queue name ("kind#index").
inline std::string resourceName(const ResourceId &id) {
  return id.first + "#" + std::to_string(id.second);
}

//===----------------------------------------------------------------------===//
// PlaybackSpec
//===----------------------------------------------------------------------===//

/// Synthetic replay input, decoupled from MLIR. The engine loop needs only
/// each op's placement, token predecessors and phase chain, plus the
/// resource inventory. Production goes through the MLIR constructor; tests
/// use this to feed hand-written phase chains (synthetic ops with no MLIR
/// form), which is what makes the engine independently verifiable against a
/// self-contained set of timing scenarios.
struct PlaybackSpec {
  struct Op {
    ResourceId placement;
    llvm::SmallVector<OpId, 4> preds;
    Quote quote;
  };
  /// A fifo-ledger resource with its concurrency (1 = strict serialization;
  /// N = N concurrent transaction slots, the DMA max_outstanding).
  struct Fifo {
    std::string name;
    int64_t maxOutstanding = 1;
  };
  llvm::SmallVector<Op, 8> ops;               // indexed by OpId
  llvm::SmallVector<Fifo, 8> fifo;            // fifo-ledger resources
  llvm::SmallVector<std::string, 8> priority; // priority-ledger resource names
};

//===----------------------------------------------------------------------===//
// SimReport
//===----------------------------------------------------------------------===//

/// The engine's output. Minimal set: total cycles, per-op start/done,
/// reservations, stall attribution, and per-resource occupancy. The critical
/// path is derived later from doneTime + DependencyGraph (it needs no engine
/// internal state), so it is out of scope for the first cut.
struct SimReport {
  int64_t totalCycles = 0;
  llvm::SmallVector<Reservation> reservations; // sorted by (start, resource, owner)
  llvm::DenseMap<OpId, int64_t> startTime;
  llvm::DenseMap<OpId, int64_t> doneTime;
  Losses losses;
  llvm::StringMap<int64_t> occupancy; // resource -> occupied cycles
};

//===----------------------------------------------------------------------===//
// Event
//===----------------------------------------------------------------------===//

/// A timeline event: the cursor's only stop points. PhaseDone carries the
/// PhaseInstance whose completion lower bound is due; ReqActive carries the
/// CycleRequest whose effective start is reached (a stop point only — the
/// request participates via start <= now, not via the event payload).
struct Event {
  enum class Kind { PhaseDone, ReqActive };
  int64_t time;
  uint32_t seq; // declaration/scheduling tiebreak within one cycle
  Kind kind;
  void *payload;

  // std::priority_queue is a max-heap; invert so the smallest (time, seq)
  // sorts to the top.
  bool operator<(const Event &o) const {
    if (time != o.time)
      return time > o.time;
    return seq > o.seq;
  }
};

//===----------------------------------------------------------------------===//
// PhaseInstance
//===----------------------------------------------------------------------===//

/// A phase's runtime instance: the "unsettled balance sheet" declared at its
/// declaration instant. Its mutable fields (completion, pendingReqs) are a
/// lower bound until scheduleFinish() freezes them at the fixpoint; after
/// that the instance is read-only.
class PhaseInstance {
public:
  PhaseInstance(OpId op, int idx, int64_t windowStart)
      : op(op), idx(idx), windowStart(windowStart), actualStart(windowStart),
        completion(windowStart) {}

  OpId op;
  int idx; // position in the phase chain
  int64_t windowStart; // dependency / schedule / BlockOffset lower bound
  int64_t actualStart; // windowStart, further raised by BlockQueue queueing
  int64_t completion;  // lower bound raised as requests settle; frozen at finish
  int pendingReqs = 0; // unsettled CycleRequests; zero is the fixpoint gate

  // BlockFollow backfill targets: (ledger, demand), booked at finish time
  // over the phase's actual window.
  llvm::SmallVector<std::pair<FifoLedger *, const BlockFollowDemand *>, 4>
      follows;
  // CycleRequests this phase declared (owned; the ledger holds non-owning
  // pointers while pending).
  llvm::SmallVector<std::unique_ptr<CycleRequest>, 4> cycleReqs;
};

//===----------------------------------------------------------------------===//
// PlaybackEngine
//===----------------------------------------------------------------------===//

class PlaybackEngine {
public:
  /// Build from a verified MLIR module: pre-builds every ledger from the
  /// target (executors -> fifo, links and bank ports -> priority), caches
  /// each op's Quote, and indexes the per-resource playback queues. `view`,
  /// `schedule` and `deps` come from the same verified module.
  PlaybackEngine(const TargetModel &target, const ExecutionView &view,
                 ScheduleView schedule, DependencyGraph deps);

  /// Build from a synthetic spec (tests / tooling): ledgers come from the
  /// spec's fifo/priority name lists, and the per-resource queue order is
  /// the spec's program order. No MLIR involved.
  explicit PlaybackEngine(PlaybackSpec spec);

  /// Replay everything; returns the assembled report.
  SimReport run();

  // ---- observability (report raw material) ----
  int64_t now() const { return now_; }
  const Losses &losses() const { return losses_; }
  /// Allocate the next CycleRequest declaration sequence (tie-break).
  uint32_t nextReqSeq() { return reqSeq_++; }
  int64_t occupancy(llvm::StringRef resource) const;
  int64_t startTime(OpId op) const;
  int64_t doneTime(OpId op) const;
  /// The completion time of phase `idx` of `op` (0 while not yet done).
  /// Used by token release points that fire mid-op (WAR edges release the
  /// predecessor as soon as its inputs are consumed, not at op done).
  int64_t phaseDoneTime(OpId op, int idx) const;
  /// Every op's phase counts, indexed by OpId (for tests / verification).
  llvm::ArrayRef<int> numPhases() const { return numPhases_; }

  FifoLedger *fifoLedger(llvm::StringRef name) const;
  PriorityLedger *priorityLedger(llvm::StringRef name) const;

  // ---- declaration (the only entry point) ----
  void declare(OpId op);
  void declarePhase(OpId op, int idx, int64_t windowStart);

  // ---- phase fixpoint ----
  void scheduleFinish(PhaseInstance *inst);
  void finishPhase(PhaseInstance *inst, int64_t t);
  void reqDone(CycleRequest *req, int64_t t);

  // ---- timeline ----
  void pushEvent(int64_t time, Event::Kind kind, void *payload);
  void processDueEvents();
  void pumpDeclarations();

private:
  /// Shared body of both construction paths: fills the input data after the
  /// ledgers are open.
  void buildInput(llvm::SmallVector<ResourceId, 8> placement,
                  llvm::SmallVector<llvm::SmallVector<OpId>, 8> preds,
                  llvm::SmallVector<Quote, 8> quotes);

  /// Token release points (core spec 6.5): for each token predecessor of
  /// each op, the phase of the predecessor whose completion releases the
  /// edge. Raw / data-carrying edges release at the producer's last phase
  /// (op done); pure WAR edges — no true data flows along the token —
  /// release at the producer's lastInputPhase (its SRAM inputs and resident
  /// array state are consumed by then; a writeback/drain tail must not
  /// delay a buffer overwrite). releasePhase_[op] is parallel to preds_[op];
  /// kUnknownRelease marks an unanalyzable (opaque) producer, which falls
  /// back to op-done.
  void deriveReleasePhases();
  static constexpr int kUnknownRelease = -1;

  llvm::SmallVector<std::pair<PriorityLedger *, CycleRequest *>, 8>
  currentWinners() const;
  void awaitNextEvent();
  void fastForward(
      llvm::ArrayRef<std::pair<PriorityLedger *, CycleRequest *>> winners);

  // Per-op input, indexed by OpId.
  llvm::SmallVector<ResourceId, 8> placement_;
  llvm::SmallVector<llvm::SmallVector<OpId>, 8> preds_;
  llvm::SmallVector<llvm::SmallVector<int>, 8> releasePhase_;
  llvm::SmallVector<int, 8> numPhases_;
  llvm::SmallVector<Quote, 8> quotes_;

  // Done tracking (the engine's own DependencyGraph state).
  llvm::DenseMap<OpId, int64_t> doneTime_;
  llvm::DenseMap<OpId, llvm::DenseMap<int, int64_t>> phaseDoneTime_;
  llvm::DenseSet<OpId> doneSet_;

  // Distinct placement resources and their per-resource playback queues.
  llvm::SmallVector<ResourceId, 8> resources_;
  llvm::StringMap<llvm::SmallVector<OpId>> queues_;
  llvm::StringMap<std::size_t> headPtr_;

  llvm::StringMap<std::unique_ptr<FifoLedger>> fifo_;
  llvm::StringMap<std::unique_ptr<PriorityLedger>> prio_;

  Losses losses_;
  int64_t now_ = 0;
  // TLB amortization (page-granular): the DMA front-end is a shared TLB
  // (L0 filter + 4-entry PLRU), so a 4 KiB page misses once on first touch
  // and then hits. The stateless CostModel emits a `tlb` phase per DMA op;
  // the stateful engine dedups here on phase.tlbKey (the touched DRAM page):
  // a key's first occurrence pays the full miss and marks the page warm,
  // later hits are skipped (nominal=0, no host-channel occupancy). An empty
  // key (hand-built test phases) degrades to a single global warm bit.
  llvm::StringSet<> tlbWarmKeys_;
  std::size_t doneCount_ = 0;
  llvm::DenseMap<OpId, int64_t> startTime_;

  // Runtime object store: owned here; ledgers/events hold non-owning pointers.
  llvm::SmallVector<std::unique_ptr<PhaseInstance>, 8> instances_;

  std::priority_queue<Event> events_;
  uint32_t eventSeq_ = 0;
  uint32_t reqSeq_ = 0;
};

} // namespace perf

#endif // PERF_SIM_PLAYBACKENGINE_H
