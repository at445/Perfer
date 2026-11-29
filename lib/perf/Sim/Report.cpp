// Report.cpp - Stable text rendering of a SimReport.

#include "perf/Sim/Report.h"

#include "perf/Sim/ExecutionView.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <string>

using namespace mlir;

namespace perf {

void dumpReport(llvm::raw_ostream &os, const SimReport &report,
                const ExecutionView *view) {
  os << "total_cycles: " << report.totalCycles << "\n";

  // Per-op start/done/duration, in OpId order (deterministic).
  llvm::SmallVector<OpId, 8> opIds;
  for (const auto &kv : report.doneTime)
    opIds.push_back(kv.first);
  llvm::sort(opIds);

  os << "ops:\n";
  for (OpId id : opIds) {
    const int64_t start = report.startTime.lookup(id);
    const int64_t done = report.doneTime.lookup(id);
    os << "  op" << id;
    if (view) {
      Operation *op = view->opOf(id);
      llvm::StringRef name = op->getName().getStringRef();
      name.consume_front("perf.");
      const ResourceId res = view->placementOf(op);
      os << ' ' << name << '@' << res.first << '#' << res.second;
    }
    os << ": start=" << start << " done=" << done
       << " duration=" << (done - start) << "\n";
  }

  // Per-resource occupancy, sorted by resource name.
  llvm::SmallVector<llvm::StringRef, 8> resNames;
  for (const auto &kv : report.occupancy)
    resNames.push_back(kv.getKey());
  llvm::sort(resNames);
  os << "resources:\n";
  for (llvm::StringRef name : resNames)
    os << "  " << name << ": occupancy=" << report.occupancy.lookup(name)
       << "\n";

  // Stall attribution losses[loser][winner], sorted by (loser, winner).
  struct Stall {
    std::string loser;
    std::string winner;
    int64_t cycles;
  };
  llvm::SmallVector<Stall, 8> stalls;
  for (const auto &loser : report.losses)
    for (const auto &winner : loser.second)
      stalls.push_back(
          {loser.first().str(), winner.first().str(), winner.second});
  llvm::sort(stalls, [](const Stall &a, const Stall &b) {
    if (a.loser != b.loser)
      return a.loser < b.loser;
    return a.winner < b.winner;
  });
  if (!stalls.empty()) {
    os << "stalls:\n";
    for (const Stall &s : stalls)
      os << "  " << s.loser << " <- " << s.winner << ": " << s.cycles << "\n";
  }

  // Reservation timeline (already sorted by start/resource/owner in run()).
  os << "reservations:\n";
  for (const Reservation &r : report.reservations)
    os << "  " << r.resource << " " << r.owner << " [" << r.start << ","
       << r.done << ")\n";
}

} // namespace perf
