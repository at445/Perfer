// Report.h - Stable text rendering of a SimReport.
//
// The engine produces a SimReport (pure data); rendering it for the command
// line is a separate concern. The format is stable and deterministic — map
// iteration order is normalized to sorted keys so the same replay always
// prints the same bytes (the simulator's replay determinism carries through
// to its report).

#ifndef PERF_SIM_REPORT_H
#define PERF_SIM_REPORT_H

#include "perf/Sim/PlaybackEngine.h"

#include "llvm/Support/raw_ostream.h"

namespace perf {

class ExecutionView;

/// Render a simulation report as a stable, human-readable text block: total
/// cycles, per-op start/done/duration, per-resource occupancy, stall
/// attribution, and the reservation timeline. `view` (optional) maps each
/// OpId to its op name and placement; when null, raw op ids are shown.
void dumpReport(llvm::raw_ostream &os, const SimReport &report,
                const ExecutionView *view = nullptr);

} // namespace perf

#endif // PERF_SIM_REPORT_H
