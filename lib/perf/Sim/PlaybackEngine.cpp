// PlaybackEngine.cpp - Discrete-event replay of executor ops.

#include "perf/Sim/PlaybackEngine.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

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
} // namespace

PlaybackEngine::PlaybackEngine(const TargetModel &target,
                               const ExecutionView &view,
                               ScheduleView schedule,
                               DependencyGraph deps)
    : target_(target), view_(view), schedule_(std::move(schedule)),
      deps_(std::move(deps)) {
  // Pre-build every ledger from the target (alignment: no lazy creation).
  for (const auto &ex : target_.executors())
    fifo_[ex.name()] = std::make_unique<FifoLedger>(ex.name());
  for (const auto &ln : target_.links())
    prio_[ln.name()] = std::make_unique<PriorityLedger>(ln.name(), losses_);
  for (const auto &space : target_.memSpaces())
    openBankPorts(space, prio_, losses_);

  // Index the distinct placement resources for declaration traversal.
  for (Operation *op : view_.ops()) {
    const ResourceId res = view_.placementOf(op);
    if (llvm::find(resources_, res) == resources_.end())
      resources_.push_back(res);
  }

  // Cache each executor op's Quote once; every indexed op yields one.
  for (Operation *op : view_.ops()) {
    auto q = evaluateOp(op, target_);
    assert(q.has_value() && "executor op must yield a Quote");
    quotes_.push_back(std::move(*q));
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

FifoLedger *PlaybackEngine::fifoLedger(llvm::StringRef name) const {
  auto it = fifo_.find(name.str());
  return it == fifo_.end() ? nullptr : it->second.get();
}

PriorityLedger *PlaybackEngine::priorityLedger(llvm::StringRef name) const {
  auto it = prio_.find(name.str());
  return it == prio_.end() ? nullptr : it->second.get();
}

//===----------------------------------------------------------------------===//
// Declaration / phase fixpoint / timeline (S5-S6 fill these in)
//===----------------------------------------------------------------------===//

SimReport PlaybackEngine::run() {
  // TODO(S6): the main loop — processDueEvents -> pumpDeclarations ->
  // currentWinners -> fastForward / awaitNextEvent (deadlock) -> report.
  llvm_unreachable("run() implemented in S6");
}

void PlaybackEngine::declare(OpId op) {
  // TODO(S6)
  llvm_unreachable("declare() implemented in S6");
}

void PlaybackEngine::declarePhase(OpId op, int idx, int64_t windowStart) {
  // TODO(S5)
  llvm_unreachable("declarePhase() implemented in S5");
}

void PlaybackEngine::scheduleFinish(PhaseInstance *inst) {
  // TODO(S5)
  llvm_unreachable("scheduleFinish() implemented in S5");
}

void PlaybackEngine::finishPhase(PhaseInstance *inst, int64_t t) {
  // TODO(S5)
  llvm_unreachable("finishPhase() implemented in S5");
}

void PlaybackEngine::reqDone(CycleRequest *req, int64_t t) {
  // TODO(S5)
  llvm_unreachable("reqDone() implemented in S5");
}

void PlaybackEngine::pushEvent(int64_t time, Event::Kind kind, void *payload) {
  events_.push(Event{time, eventSeq_++, kind, payload});
}

void PlaybackEngine::processDueEvents() {
  // TODO(S6)
  llvm_unreachable("processDueEvents() implemented in S6");
}

void PlaybackEngine::pumpDeclarations() {
  // TODO(S6)
  llvm_unreachable("pumpDeclarations() implemented in S6");
}

llvm::SmallVector<std::pair<PriorityLedger *, CycleRequest *>, 8>
PlaybackEngine::currentWinners() const {
  // TODO(S6)
  llvm_unreachable("currentWinners() implemented in S6");
}

void PlaybackEngine::awaitNextEvent() {
  // TODO(S6)
  llvm_unreachable("awaitNextEvent() implemented in S6");
}

void PlaybackEngine::fastForward(
    llvm::ArrayRef<std::pair<PriorityLedger *, CycleRequest *>> winners) {
  // TODO(S6)
  llvm_unreachable("fastForward() implemented in S6");
}

} // namespace perf
