// ResourceLedger.cpp - PriorityLedger cycle-by-cycle arbitration.

#include "perf/Sim/ResourceLedger.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace perf {

CycleRequest *PriorityLedger::winner(int64_t now) const {
  CycleRequest *best = nullptr;
  for (CycleRequest *r : pending_) {
    if (r->start > now)
      continue;
    if (best == nullptr || cycleLess(*r, *best))
      best = r;
  }
  return best;
}

std::optional<int64_t> PriorityLedger::grant(CycleRequest *winner, int64_t k,
                                             int64_t start) {
  winner->addGrant(start, k);
  // Losers active at `start` are preempted for k cycles by the winner.
  for (CycleRequest *r : pending_) {
    if (r != winner && r->start <= start)
      (*losses_)[r->owner][winner->owner] += k;
  }
  if (winner->progressed != winner->span)
    return std::nullopt;
  pending_.erase(llvm::find(pending_, winner));
  for (auto [s, e] : winner->grants)
    book_.book(s, e, winner->owner);
  return start + k;
}

} // namespace perf
