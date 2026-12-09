// PlaybackEngine.cpp - Discrete-event replay of executor ops.

#include "perf/Sim/PlaybackEngine.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <limits>

using namespace mlir;

namespace perf {

namespace {
/// Derive the per-bank read/write port names opened by the engine (core spec
/// section 5.2). One PriorityLedger per bank per direction.
void openBankPorts(const SRAMConfig &space,
                   llvm::StringMap<std::unique_ptr<PriorityLedger>> &prio,
                   Losses &losses) {
  for (int64_t bank = 0; bank < space.banks; ++bank) {
    const std::string prefix = space.name + "_bank#" + std::to_string(bank);
    prio[prefix + ".rd"] =
        std::make_unique<PriorityLedger>(prefix + ".rd", losses);
    prio[prefix + ".wr"] =
        std::make_unique<PriorityLedger>(prefix + ".wr", losses);
  }
}

/// A BlockQueue demand settled at declaration: (served cycle, resource, span)
/// held by the phase builder between raiseActual and build. `countsForCompletion`
/// is false for the host-issue channel: issuing runs beside execution, so the
/// slot delays the op's start (and books the channel) but never extends its
/// completion window.
struct QueuedItem {
  int64_t served;
  std::string resource;
  int64_t span;
  bool countsForCompletion = true;
};

/// Demand landing strategy (core spec 5.3): the immutable hand-over data
/// (Demand) is consumed per its Kind. Strategies are stateless singletons;
/// the phase builder dispatches on the Demand's Kind discriminator. With
/// BlockOffset retired, only raiseActual (BlockQueue queueing) and place
/// (booking / hanging) are non-identity.
class DemandStrategy {
public:
  virtual ~DemandStrategy() = default;

  /// Stage 2: raise the actual start. Identity except for BlockQueue, which
  /// returns the fifo's earliestStart and records the queued item.
  virtual int64_t raiseActual(PlaybackEngine &eng, const Demand &dm,
                              int64_t windowStart,
                              llvm::SmallVectorImpl<QueuedItem> &queued) const {
    (void)eng;
    (void)dm;
    (void)windowStart;
    (void)queued;
    return windowStart;
  }

  /// Stage 4: place — the only stage with side effects (booking / hanging).
  virtual void place(PlaybackEngine &eng, const Demand &dm,
                     PhaseInstance &inst) const {
    (void)eng;
    (void)dm;
    (void)inst;
  }
};

/// Fifo queue then exclusive span (DMA channel): the served cycle is the
/// ledger's earliestStart; booking happens in the builder's queued-item loop.
class BlockQueueStrategy : public DemandStrategy {
  int64_t raiseActual(PlaybackEngine &eng, const Demand &dm, int64_t windowStart,
                      llvm::SmallVectorImpl<QueuedItem> &queued) const override {
    const int64_t served = eng.fifoLedger(dm.resource)->earliestStart(windowStart);
    queued.push_back({served, dm.resource, dm.span});
    return served;
  }
};

/// Occupancy follows the phase's actual window (the array); booked at finish.
class BlockFollowStrategy : public DemandStrategy {
  void place(PlaybackEngine &eng, const Demand &dm,
             PhaseInstance &inst) const override {
    const auto &follow = static_cast<const BlockFollowDemand &>(dm);
    inst.follows.push_back({eng.fifoLedger(dm.resource), &follow});
  }
};

/// Cycle-by-cycle priority contention (bank ports, dram_bus): hang a
/// CycleRequest on the timeline; a ReqActive stop point is pushed when its
/// effective start is still in the future so fast-forward re-arbitrates there.
class CycleStrategy : public DemandStrategy {
  void place(PlaybackEngine &eng, const Demand &dm,
             PhaseInstance &inst) const override {
    const auto &cycle = static_cast<const CycleDemand &>(dm);
    auto *ledger = eng.priorityLedger(dm.resource);
    auto req = std::make_unique<CycleRequest>(
        opName(inst.op) + ":" + dm.tag, cycle.role, cycle.span,
        inst.actualStart, eng.nextReqSeq(), &inst);
    CycleRequest *raw = req.get();
    inst.cycleReqs.push_back(std::move(req));
    ++inst.pendingReqs;
    ledger->submit(raw);
    if (raw->start > eng.now())
      eng.pushEvent(raw->start, Event::Kind::ReqActive, raw);
  }
};

/// Host issue (global serial issue channel): the op's start is raised to the
/// host fifo's earliest free cycle, and the issue slot is booked so the next
/// instruction queues behind it. Crucially the slot is NOT pushed to `queued`,
/// so it does not extend the op's completion window — the host issues the next
/// instruction while this one is still executing. The cost appears only when
/// the host is the bottleneck (issue stall), otherwise it is hidden.
class HostIssueStrategy : public DemandStrategy {
  int64_t raiseActual(PlaybackEngine &eng, const Demand &dm, int64_t windowStart,
                      llvm::SmallVectorImpl<QueuedItem> &queued) const override {
    auto *fifo = eng.fifoLedger(dm.resource);
    const int64_t served = fifo->earliestStart(windowStart);
    // Book the channel like a queue (so the next instruction queues behind and
    // the wait is attributed), but flag it out of the completion window.
    queued.push_back({served, dm.resource, dm.span, /*countsForCompletion=*/false});
    return served;
  }
};

/// Dispatch a Demand to its stateless strategy by Kind.
const DemandStrategy &strategyFor(const Demand &dm) {
  static const BlockQueueStrategy blockQueue;
  static const BlockFollowStrategy blockFollow;
  static const CycleStrategy cycle;
  static const HostIssueStrategy hostIssue;
  switch (dm.kind) {
  case Demand::Kind::BlockQueue:
    return blockQueue;
  case Demand::Kind::BlockFollow:
    return blockFollow;
  case Demand::Kind::Cycle:
    return cycle;
  case Demand::Kind::HostIssue:
    return hostIssue;
  }
  llvm_unreachable("unknown demand kind");
}
} // namespace

PlaybackEngine::PlaybackEngine(const TargetModel &target,
                               const ExecutionView &view,
                               ScheduleView schedule,
                               DependencyGraph deps) {
  // Pre-build every ledger from the target (no lazy creation). DMA executors
  // get their per-stream outstanding slots; other fifo resources are serial.
  for (const auto &ex : target.executors()) {
    const int64_t slots = ex.dma ? ex.dma->maxOutstanding : 1;
    fifo_[ex.name()] = std::make_unique<FifoLedger>(ex.name(), slots);
  }
  // The host issue channel: a single serial resource shared by every RoCC
  // instruction. Only materialized when a calibration correction needs it,
  // so a target without host-side corrections behaves exactly as before.
  const auto calib = target.getPriorAttr().getCalibration();
  if (calib.getHostIssueCycles() > 0 || calib.getTlbMissCycles() > 0)
    fifo_["host#0"] = std::make_unique<FifoLedger>("host#0", 1);
  for (const auto &ln : target.links())
    prio_[ln.name()] = std::make_unique<PriorityLedger>(ln.name(), losses_);
  for (const auto &space : target.memSpaces())
    openBankPorts(space, prio_, losses_);

  // Extract placement, predecessors and quotes from the MLIR views.
  const std::size_t n = view.ops().size();
  llvm::SmallVector<ResourceId, 8> placement;
  llvm::SmallVector<llvm::SmallVector<OpId>, 8> preds(n);
  llvm::SmallVector<Quote, 8> quotes;
  placement.reserve(n);
  quotes.reserve(n);
  for (Operation *op : view.ops()) {
    placement.push_back(view.placementOf(op));
    auto q = evaluateOp(op, target);
    assert(q.has_value() && "executor op must yield a Quote");
    quotes.push_back(std::move(*q));
  }
  for (OpId id = 0; id < n; ++id)
    preds[id] = llvm::to_vector(deps.predecessors(id));

  buildInput(std::move(placement), std::move(preds), std::move(quotes));

  // Override the default program-order queues with the schedule's (possibly
  // `order`-annotated) per-resource order.
  for (const ResourceId &res : resources_) {
    auto &q = queues_[resourceName(res)];
    q.clear();
    while (true) {
      const OpId h = schedule.head(res);
      if (h == ExecutionView::kInvalidOpId)
        break;
      q.push_back(h);
      schedule.advance(res);
    }
    headPtr_[resourceName(res)] = 0;
  }
}

PlaybackEngine::PlaybackEngine(PlaybackSpec spec) {
  for (const auto &f : spec.fifo)
    fifo_[f.name] = std::make_unique<FifoLedger>(f.name, f.maxOutstanding);
  for (const std::string &name : spec.priority)
    prio_[name] = std::make_unique<PriorityLedger>(name, losses_);

  const std::size_t n = spec.ops.size();
  llvm::SmallVector<ResourceId, 8> placement;
  llvm::SmallVector<llvm::SmallVector<OpId>, 8> preds(n);
  llvm::SmallVector<Quote, 8> quotes;
  placement.reserve(n);
  quotes.reserve(n);
  for (OpId id = 0; id < n; ++id) {
    placement.push_back(spec.ops[id].placement);
    preds[id] = std::move(spec.ops[id].preds);
    quotes.push_back(std::move(spec.ops[id].quote));
  }
  buildInput(std::move(placement), std::move(preds), std::move(quotes));
}

void PlaybackEngine::buildInput(
    llvm::SmallVector<ResourceId, 8> placement,
    llvm::SmallVector<llvm::SmallVector<OpId>, 8> preds,
    llvm::SmallVector<Quote, 8> quotes) {
  placement_ = std::move(placement);
  preds_ = std::move(preds);
  quotes_ = std::move(quotes);

  numPhases_.reserve(quotes_.size());
  for (const auto &q : quotes_)
    numPhases_.push_back(static_cast<int>(q.phases.size()));

  deriveReleasePhases();

  // Distinct placements in first-seen order; default per-resource queues are
  // the program order (the spec default), later overridden by the schedule.
  for (OpId id = 0; id < placement_.size(); ++id) {
    const ResourceId &res = placement_[id];
    if (llvm::find(resources_, res) == resources_.end())
      resources_.push_back(res);
    queues_[resourceName(res)].push_back(id);
    headPtr_[resourceName(res)] = 0;
  }
}

void PlaybackEngine::deriveReleasePhases() {
  releasePhase_.resize(preds_.size());
  for (OpId id = 0; id < preds_.size(); ++id) {
    auto &rel = releasePhase_[id];
    rel.resize(preds_[id].size(), kUnknownRelease);
    for (std::size_t i = 0; i < preds_[id].size(); ++i) {
      const OpId p = preds_[id][i];
      const Quote &pq = quotes_[p];
      if (pq.lastInputPhase < 0)
        continue; // opaque quote: keep the op-done release
      const int last = static_cast<int>(pq.phases.size()) - 1;
      if (pq.lastInputPhase >= last)
        continue; // release point is the op's last phase anyway: op-done
      // The token carries true data only when the consumer reads what the
      // producer writes in its trailing (post-input) phases; a writeback/
      // drain tail is exactly such a phase. A consumer that writes (e.g. a
      // dma_load overwriting the producer's input buffers) cannot be the
      // data destination — the edge exists only to order the buffer reuse
      // (WAR), and it is released as soon as the producer's inputs are
      // consumed. For a synthetic quote the producer's role is unknown, so
      // the conservative signal is purely structural: a writeback tail
      // present -> the edge may carry data -> op done.
      const Quote &cq = quotes_[id];
      const bool consumerWrites =
          cq.lastInputPhase < 0; // no input-consumption point: writer-only
      rel[i] = consumerWrites ? pq.lastInputPhase : kUnknownRelease;
    }
  }
}

//===----------------------------------------------------------------------===//
// Observability
//===----------------------------------------------------------------------===//

int64_t PlaybackEngine::occupancy(llvm::StringRef resource) const {
  if (auto it = fifo_.find(resource.str()); it != fifo_.end())
    return it->second->occupancy();
  if (auto it = prio_.find(resource.str()); it != prio_.end())
    return it->second->occupancy();
  return 0;
}

int64_t PlaybackEngine::startTime(OpId op) const {
  auto it = startTime_.find(op);
  return it == startTime_.end() ? 0 : it->second;
}

int64_t PlaybackEngine::doneTime(OpId op) const {
  auto it = doneTime_.find(op);
  return it == doneTime_.end() ? 0 : it->second;
}

int64_t PlaybackEngine::phaseDoneTime(OpId op, int idx) const {
  auto opIt = phaseDoneTime_.find(op);
  if (opIt == phaseDoneTime_.end())
    return 0;
  auto it = opIt->second.find(idx);
  return it == opIt->second.end() ? 0 : it->second;
}

FifoLedger *PlaybackEngine::fifoLedger(llvm::StringRef name) const {
  auto it = fifo_.find(name.str());
  return it == fifo_.end() ? nullptr : it->second.get();
}

PriorityLedger *PlaybackEngine::priorityLedger(llvm::StringRef name) const {
  auto it = prio_.find(name.str());
  return it == prio_.end() ? nullptr : it->second.get();
}

//===----------------------------------------------------------------------===//
// Declaration / phase fixpoint / timeline
//===----------------------------------------------------------------------===//

void PlaybackEngine::declare(OpId op) {
  // Pop the op from its resource's playback queue; deps are all released
  // (the caller — pumpDeclarations — only declares ready queue heads).
  const ResourceId res = placement_[op];
  ++headPtr_[resourceName(res)];

  // window lower bound = max over each token predecessor's release time
  // (its releasing phase's completion, or op done for data-carrying edges).
  int64_t t = 0;
  for (std::size_t i = 0; i < preds_[op].size(); ++i) {
    const OpId p = preds_[op][i];
    const int rel = releasePhase_[op][i];
    if (rel == kUnknownRelease)
      t = std::max(t, doneTime_[p]);
    else
      t = std::max(t, phaseDoneTime(p, rel));
  }
  declarePhase(op, 0, t);
}

void PlaybackEngine::declarePhase(OpId op, int idx, int64_t windowStart) {
  const Phase &phase = quotes_[op].phases[idx];

  // TLB amortization (page-granular): see the tlbWarmKeys_ comment in
  // PlaybackEngine.h. A key's first occurrence pays the full miss and marks
  // the page warm; later hits are skipped (nominal=0, no host occupancy).
  const bool isTlbPhase = phase.name == "tlb";
  const bool tlbHit = isTlbPhase && tlbWarmKeys_.count(phase.tlbKey);
  if (isTlbPhase && !tlbHit)
    tlbWarmKeys_.insert(phase.tlbKey);
  const int64_t nominalWindow = tlbHit ? 0 : phase.nominalWindow;

  // Stage 1 — declaration invariant: never settle into the settled past.
  windowStart = std::max<int64_t>(windowStart, now_);

  // Stage 2 — actual start: BlockQueue queueing raises it above window.
  int64_t actualStart = windowStart;
  llvm::SmallVector<QueuedItem, 4> queued;
  for (const auto &dm : phase.demands) {
    if (tlbHit && dm->kind == Demand::Kind::HostIssue)
      continue; // warm 命中：不发 TLB 请求，不占 host 通道
    actualStart = std::max(
        actualStart, strategyFor(*dm).raiseActual(*this, *dm, windowStart, queued));
  }

  // Stage 3 — completion lower bound: nominal + BlockQueue completion bounds.
  // Host-issue slots (countsForCompletion=false) delay the start and book the
  // channel, but issuing runs beside execution so they never extend completion.
  int64_t completion = std::max(windowStart, actualStart + nominalWindow);
  for (const QueuedItem &q : queued)
    if (q.countsForCompletion)
      completion = std::max(completion, q.served + q.span);

  // Build the instance: book queued items (queue-wait loss + exclusive span),
  // then place every demand (BlockFollow backfill targets, Cycle requests).
  auto inst = std::make_unique<PhaseInstance>(op, idx, windowStart);
  inst->actualStart = actualStart;
  inst->completion = completion;

  for (const QueuedItem &q : queued) {
    if (q.served > windowStart)
      losses_[opName(op)]["queue:" + q.resource] += q.served - windowStart;
    fifoLedger(q.resource)->book(q.served, q.span, opName(op));
  }
  for (const auto &dm : phase.demands) {
    if (tlbHit && dm->kind == Demand::Kind::HostIssue)
      continue;
    strategyFor(*dm).place(*this, *dm, *inst);
  }

  PhaseInstance *raw = inst.get();
  instances_.push_back(std::move(inst));

  if (raw->pendingReqs == 0)
    scheduleFinish(raw);
}

void PlaybackEngine::scheduleFinish(PhaseInstance *inst) {
  // Fixpoint: every CycleRequest settled; completion is final. Settle inline
  // when the completion is already due, else park a PhaseDone stop point.
  if (inst->completion <= now_)
    finishPhase(inst, inst->completion);
  else
    pushEvent(inst->completion, Event::Kind::PhaseDone, inst);
}

void PlaybackEngine::finishPhase(PhaseInstance *inst, int64_t t) {
  const OpId op = inst->op;
  const int64_t start = inst->actualStart;

  // BlockFollow: book the phase's actual window (queue wait excluded).
  for (auto &[ledger, follow] : inst->follows)
    ledger->book(start, t - start, opName(op) + ":" + follow->tag);

  phaseDoneTime_[op][inst->idx] = t;

  if (inst->idx == 0)
    startTime_[op] = start;

  if (inst->idx + 1 < static_cast<int>(quotes_[op].phases.size()))
    declarePhase(op, inst->idx + 1, t); // interleaved: declare next phase
  else {
    doneSet_.insert(op);
    doneTime_[op] = t;
    ++doneCount_;
  }
}

void PlaybackEngine::reqDone(CycleRequest *req, int64_t t) {
  PhaseInstance *inst = req->inst;
  inst->completion = std::max(inst->completion, t);
  if (--inst->pendingReqs == 0)
    scheduleFinish(inst);
}

//===----------------------------------------------------------------------===//
// Timeline
//===----------------------------------------------------------------------===//

void PlaybackEngine::pushEvent(int64_t time, Event::Kind kind, void *payload) {
  events_.push(Event{time, eventSeq_++, kind, payload});
}

void PlaybackEngine::processDueEvents() {
  while (!events_.empty() && events_.top().time <= now_) {
    Event e = events_.top();
    events_.pop();
    if (e.kind == Event::Kind::PhaseDone)
      scheduleFinish(static_cast<PhaseInstance *>(e.payload));
    // ReqActive: activation only via start <= now; the event is a stop point.
  }
}

void PlaybackEngine::pumpDeclarations() {
  while (true) {
    OpId best = ExecutionView::kInvalidOpId;
    for (const ResourceId &res : resources_) {
      const std::string name = resourceName(res);
      const auto qIt = queues_.find(name);
      if (qIt == queues_.end())
        continue;
      const auto hIt = headPtr_.find(name);
      if (hIt == headPtr_.end() || hIt->second >= qIt->second.size())
        continue;
      const OpId head = qIt->second[hIt->second];
      bool ready = true;
      for (std::size_t i = 0; i < preds_[head].size(); ++i) {
        const OpId p = preds_[head][i];
        const int rel = releasePhase_[head][i];
        const bool released = rel == kUnknownRelease
                                  ? doneSet_.contains(p)
                                  : phaseDoneTime(p, rel) > 0;
        if (!released) {
          ready = false;
          break;
        }
      }
      if (ready && (best == ExecutionView::kInvalidOpId || head < best))
        best = head;
    }
    if (best == ExecutionView::kInvalidOpId)
      return;
    declare(best);
  }
}

llvm::SmallVector<std::pair<PriorityLedger *, CycleRequest *>, 8>
PlaybackEngine::currentWinners() const {
  llvm::SmallVector<std::pair<PriorityLedger *, CycleRequest *>, 8> out;
  for (const auto &[name, ledger] : prio_) {
    (void)name;
    if (CycleRequest *w = ledger->winner(now_))
      out.push_back({ledger.get(), w});
  }
  return out;
}

void PlaybackEngine::awaitNextEvent() {
  // No pending event but ops remain undone: a schedule that violates R3 (a
  // cycle across resource queues). R3 rejects this at compile time; this is
  // the engine's backstop.
  if (events_.empty())
    llvm::report_fatal_error("replay deadlock: no pending event and ops remain undone");
  now_ = events_.top().time;
}

void PlaybackEngine::fastForward(
    llvm::ArrayRef<std::pair<PriorityLedger *, CycleRequest *>> winners) {
  // k = min(each winner's remaining span, time to the next stop point); the
  // winner is constant within the window, so granting k at once is exact.
  int64_t k = std::numeric_limits<int64_t>::max();
  for (auto &[ledger, w] : winners) {
    (void)ledger;
    k = std::min(k, w->span - w->progressed);
  }
  if (!events_.empty())
    k = std::min(k, events_.top().time - now_);
  assert(k > 0 && "fast-forward window must be positive");

  const int64_t start = now_;
  now_ += k;
  for (auto &[ledger, w] : winners) {
    const auto done = ledger->grant(w, k, start);
    if (done)
      reqDone(w, *done);
  }
}

//===----------------------------------------------------------------------===//
// Main loop
//===----------------------------------------------------------------------===//

SimReport PlaybackEngine::run() {
  const std::size_t n = quotes_.size();
  while (doneCount_ < n) {
    processDueEvents();
    pumpDeclarations();
    if (doneCount_ >= n)
      break;
    auto winners = currentWinners();
    if (winners.empty()) {
      awaitNextEvent();
      continue;
    }
    fastForward(winners);
  }

  // Assemble the report from the ledgers and the engine's tracked state.
  SimReport report;
  report.totalCycles = 0;
  for (OpId id = 0; id < n; ++id) {
    report.startTime[id] = startTime(id);
    report.doneTime[id] = doneTime(id);
    report.totalCycles =
        std::max<int64_t>(report.totalCycles, report.doneTime[id]);
  }

  llvm::SmallVector<Reservation, 32> resv;
  for (const auto &[name, f] : fifo_) {
    (void)name;
    resv.append(f->reservations().begin(), f->reservations().end());
  }
  for (const auto &[name, p] : prio_) {
    (void)name;
    resv.append(p->reservations().begin(), p->reservations().end());
  }
  llvm::sort(resv, [](const Reservation &a, const Reservation &b) {
    if (a.start != b.start)
      return a.start < b.start;
    if (a.resource != b.resource)
      return a.resource < b.resource;
    return a.owner < b.owner;
  });
  report.reservations = std::move(resv);
  report.losses = losses_;

  for (const auto &[name, f] : fifo_)
    report.occupancy[name] = f->occupancy();
  for (const auto &[name, p] : prio_)
    report.occupancy[name] = p->occupancy();

  return report;
}

} // namespace perf
