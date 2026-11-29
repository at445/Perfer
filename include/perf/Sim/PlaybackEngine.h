// PlaybackEngine.h - Discrete-event replay of executor ops against ledgers.
//
// Architecture doc section 4.6 / 5.3 and the reference prototype
// (perf-design/simulator.py): the engine replays the compiler's order and
// introduces no scheduling of its own. Declaration is the only entry point;
// the timeline cursor is the only place arbitration happens.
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
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <cstdint>
#include <memory>
#include <queue>
#include <utility>

namespace perf {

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
  /// Pre-builds every ledger from the target (executors -> fifo, links and
  /// bank ports -> priority), caches the per-op Quote, and indexes the
  /// per-resource playback queues. `view`, `schedule` and `deps` come from
  /// the same verified module; `target` must outlive the engine.
  PlaybackEngine(const TargetModel &target, const ExecutionView &view,
                 ScheduleView schedule, DependencyGraph deps);

  /// Replay everything; returns the assembled report.
  SimReport run();

  // ---- observability (report raw material) ----
  uint64_t now() const { return now_; }
  const Losses &losses() const { return losses_; }
  int64_t occupancy(llvm::StringRef resource) const;
  int64_t startTime(OpId op) const;
  int64_t doneTime(OpId op) const { return deps_.doneTime(op); }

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
  llvm::SmallVector<std::pair<PriorityLedger *, CycleRequest *>, 8>
  currentWinners() const;
  void awaitNextEvent();
  void fastForward(
      llvm::ArrayRef<std::pair<PriorityLedger *, CycleRequest *>> winners);

  const TargetModel &target_;
  const ExecutionView &view_;
  ScheduleView schedule_;
  DependencyGraph deps_;

  // Per-op Quote cache, indexed by OpId (= index into view.ops()).
  llvm::SmallVector<Quote, 8> quotes_;
  // Distinct placement resources (declaration queues), in first-seen order.
  llvm::SmallVector<ResourceId, 8> resources_;

  llvm::StringMap<std::unique_ptr<FifoLedger>> fifo_;
  llvm::StringMap<std::unique_ptr<PriorityLedger>> prio_;

  Losses losses_;
  uint64_t now_ = 0;
  llvm::DenseMap<OpId, int64_t> startTime_;

  // Runtime object store: owned here; ledgers/events hold non-owning pointers.
  llvm::SmallVector<std::unique_ptr<PhaseInstance>, 8> instances_;

  std::priority_queue<Event> events_;
  uint32_t eventSeq_ = 0;
  uint32_t reqSeq_ = 0;
};

} // namespace perf

#endif // PERF_SIM_PLAYBACKENGINE_H
