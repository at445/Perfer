// ResourceLedger.h - Occupancy ledgers and their arbitration strategies.
//
// The engine side of the "landing mode" contract (core spec section 5.3):
// a Demand is immutable hand-over data from the cost model; how it lands on
// a resource timeline is the resource's intrinsic arbitration, split across
// two ledger kinds:
//
//   FifoLedger      a fifo resource: free_at queueing, whole-span exclusive
//                   settlement at declaration time (DMA channels).
//   PriorityLedger  a priority resource: cycle-by-cycle preemptive
//                   arbitration on the timeline (bank ports, dram_bus).
//
// Both ledgers write into an OccupancyBook, which is the only raw material
// of the report: reservations are recorded as *granted fragments* — a
// preempted request fragments its occupancy, never a single interval that
// would over-count the cycles it was pushed out.

#ifndef PERF_SIM_RESOURCELEDGER_H
#define PERF_SIM_RESOURCELEDGER_H

#include "perf/Sim/CostModel.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <vector>

namespace perf {

class PhaseInstance;

/// Stall attribution: losses[loser][winner] += cycles. The loser key is the
/// runtime request identity ("op:tag"), the winner key is the request that
/// preempted it.
using Losses = llvm::StringMap<llvm::StringMap<int64_t>>;

//===----------------------------------------------------------------------===//
// Reservation / OccupancyBook
//===----------------------------------------------------------------------===//

/// One occupancy fragment: owner held [start, done) on `resource`.
struct Reservation {
  std::string resource;
  std::string owner;
  int64_t start;
  int64_t done;
};

/// A pure ledger: which owner occupied which intervals, plus the occupancy
/// total (the report's only raw material). Carries "accounts", not
/// arbitration — arbitration is the resource's intrinsic property and lives
/// in FifoLedger / PriorityLedger, which compose this book.
class OccupancyBook {
public:
  explicit OccupancyBook(std::string name) : name_(std::move(name)) {}

  llvm::StringRef name() const { return name_; }

  void book(int64_t start, int64_t done, llvm::StringRef owner) {
    reservations_.push_back(
        Reservation{name_, owner.str(), start, done});
  }

  llvm::ArrayRef<Reservation> reservations() const { return reservations_; }

  /// Total occupied cycles (report metric): Σ(done - start).
  int64_t occupancy() const {
    int64_t total = 0;
    for (const auto &r : reservations_)
      total += r.done - r.start;
    return total;
  }

private:
  std::string name_;
  llvm::SmallVector<Reservation, 8> reservations_;
};

//===----------------------------------------------------------------------===//
// CycleRequest
//===----------------------------------------------------------------------===//

/// The runtime instance of a CycleDemand hung on the timeline: cycle-by-cycle
/// preemptive contention, each request recording its own granted fragments.
/// Owned by the PhaseInstance that declared it; the PriorityLedger holds a
/// non-owning pointer while it is pending.
struct CycleRequest {
  std::string owner; // "op:tag" — the report/stall-attribution identity
  Role role;
  int64_t span;
  int64_t start; // effective lower bound = the phase's actualStart
  uint32_t seq;  // declaration sequence: tie-break among equal priority
  int64_t progressed = 0;
  // Granted fragments [[start, done), ...]; adjacent grants coalesce.
  llvm::SmallVector<std::pair<int64_t, int64_t>, 4> grants;
  PhaseInstance *inst = nullptr; // completion callback target (non-owning)

  CycleRequest(std::string owner, Role role, int64_t span, int64_t start,
               uint32_t seq, PhaseInstance *inst)
      : owner(std::move(owner)), role(role), span(span), start(start),
        seq(seq), inst(inst) {}

  void addGrant(int64_t s, int64_t k) {
    if (!grants.empty() && grants.back().second == s)
      grants.back().second = s + k;
    else
      grants.push_back({s, s + k});
    progressed += k;
  }

  int64_t firstGrant() const { return grants.empty() ? -1 : grants.front().first; }
};

/// Arbitration priority group of a role (core spec section 5.3). The group
/// is the first comparison key; equal-priority roles (DmaLoad vs DmaStore)
/// fall through to the declaration sequence.
inline int rolePriorityGroup(Role role) {
  switch (role) {
  case Role::Execute:
    return 0;
  case Role::DmaLoad:
  case Role::DmaStore:
    return 1;
  case Role::ZeroWriter:
    return 2;
  }
  llvm_unreachable("unknown role");
}

/// The winner key: (priority group, declaration seq). Smaller wins.
inline bool cycleLess(const CycleRequest &a, const CycleRequest &b) {
  const int ga = rolePriorityGroup(a.role);
  const int gb = rolePriorityGroup(b.role);
  return ga != gb ? ga < gb : a.seq < b.seq;
}

//===----------------------------------------------------------------------===//
// FifoLedger
//===----------------------------------------------------------------------===//

/// A fifo resource: free_at queueing settled O(1) at declaration time. The
/// queue order is the declaration order (= program order), which is provably
/// equivalent to timeline settlement given non-preemption and the
/// declaration invariant (window_start never before now).
///
/// `maxOutstanding` is the number of concurrent transaction slots. With 1
/// slot this is strict serialization (the prior single `free_at` behavior);
/// with N slots up to N requests can be in flight at once — the DMA engine's
/// per-stream outstanding-request limit (core spec / DmaAttr::max_outstanding).
/// Each slot is held from its serve cycle until `start + span`.
class FifoLedger {
public:
  explicit FifoLedger(std::string name, int64_t maxOutstanding = 1)
      : book_(std::move(name)),
        maxOutstanding_(std::max<int64_t>(1, maxOutstanding)) {
    for (int64_t i = 0; i < maxOutstanding_; ++i)
      freeSlots_.push(0); // every slot free at t=0
  }

  llvm::StringRef name() const { return book_.name(); }

  int64_t maxOutstanding() const { return maxOutstanding_; }

  /// Earliest cycle a request declared at time t is served: the earliest
  /// freed slot, never earlier than t.
  int64_t earliestStart(int64_t t) const {
    return std::max(t, freeSlots_.top());
  }

  /// Settle an exclusive span [start, start+span) on the earliest freed
  /// slot: that slot becomes free at start+span, the occupancy is booked,
  /// and the service completion cycle is returned.
  int64_t book(int64_t start, int64_t span, llvm::StringRef owner) {
    freeSlots_.pop();
    freeSlots_.push(start + span);
    book_.book(start, start + span, owner);
    return start + span;
  }

  llvm::ArrayRef<Reservation> reservations() const {
    return book_.reservations();
  }

  int64_t occupancy() const { return book_.occupancy(); }

private:
  OccupancyBook book_;
  // Min-heap of per-slot free cycles: top() is the earliest freed slot.
  std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>
      freeSlots_;
  int64_t maxOutstanding_;
};

//===----------------------------------------------------------------------===//
// PriorityLedger
//===----------------------------------------------------------------------===//

/// A priority resource: declaration only hangs the request (pending); the
/// timeline cursor arbitrates cycle by cycle by (priority group, seq). The
/// winner is exclusive for each granted window; losers accruing stalls are
/// recorded into the shared losses table.
class PriorityLedger {
public:
  PriorityLedger(std::string name, Losses &losses)
      : book_(std::move(name)), losses_(&losses) {}

  llvm::StringRef name() const { return book_.name(); }

  /// Declare: hang the request on the timeline; no ledger write yet — the
  /// history is settled by the cursor, cycle by cycle.
  void submit(CycleRequest *req) { pending_.push_back(req); }

  /// The current cycle's (and fast-forward window's) winner: the pending
  /// request with the smallest (priority group, seq) whose start <= now.
  /// nullptr when no request is active.
  CycleRequest *winner(int64_t now) const;

  /// Grant the winner an exclusive [start, start+k) window. Losers active at
  /// `start` each accrue k stall cycles against the winner. When the winner
  /// reaches its span, its granted fragments are booked and the service
  /// completion cycle is returned; otherwise nullopt.
  std::optional<int64_t> grant(CycleRequest *winner, int64_t k, int64_t start);

  llvm::ArrayRef<Reservation> reservations() const {
    return book_.reservations();
  }

  int64_t occupancy() const { return book_.occupancy(); }

private:
  OccupancyBook book_;
  llvm::SmallVector<CycleRequest *, 8> pending_;
  Losses *losses_;
};

} // namespace perf

#endif // PERF_SIM_RESOURCELEDGER_H
