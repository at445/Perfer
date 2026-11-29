// SpecTestHelpers.h - Shared builders for hand-written PlaybackSpec tests.
//
// The replay-engine timing scenarios are expressed directly as PlaybackSpecs
// (placement + token preds + phase chains + the resource inventory), which
// lets each test construct a synthetic op with no MLIR form. These helpers
// keep that construction terse: demand factories (bq/bf/cy), a Quote builder
// (Q), and a Spec builder (S) that runs the engine.

#ifndef PERF_TEST_ACCEPTANCE_REPLAY_SPEC_TEST_HELPERS_H
#define PERF_TEST_ACCEPTANCE_REPLAY_SPEC_TEST_HELPERS_H

#include "perf/Sim/PlaybackEngine.h"

#include <string>
#include <utility>
#include <vector>

namespace perf {
namespace replaytest {

// ---- Demand factories (owning unique_ptr) ----

inline std::unique_ptr<Demand> bq(std::string res, std::string tag,
                                  int64_t span) {
  return std::make_unique<BlockQueueDemand>(res, Direction::Read, tag, span);
}

inline std::unique_ptr<Demand> bf(std::string res, std::string tag) {
  return std::make_unique<BlockFollowDemand>(res, tag);
}

inline std::unique_ptr<Demand> cy(std::string res, Direction dir,
                                  std::string tag, int64_t span, Role role) {
  return std::make_unique<CycleDemand>(res, dir, tag, span, role);
}

// ---- Quote builder (Phase / Quote own unique_ptr, so build by move) ----

struct Q {
  Quote q;
  Q &ph(const char *name, int64_t nominal) {
    Phase p;
    p.name = name;
    p.nominalWindow = nominal;
    q.isolatedLowerBound += nominal;
    q.phases.push_back(std::move(p));
    return *this;
  }
  Q &add(std::unique_ptr<Demand> d) {
    q.phases.back().demands.push_back(std::move(d));
    return *this;
  }
  Quote build() { return std::move(q); }
};

// ---- Spec builder (resources + ops, then run) ----

struct S {
  PlaybackSpec spec;
  S &fifo(std::string n, int64_t slots = 1) {
    spec.fifo.push_back({std::move(n), slots});
    return *this;
  }
  S &prio(std::string n) {
    spec.priority.push_back(std::move(n));
    return *this;
  }
  S &op(std::string kind, int64_t index, std::vector<OpId> preds, Quote q) {
    PlaybackSpec::Op o;
    o.placement = {std::move(kind), index};
    o.preds.assign(preds.begin(), preds.end());
    o.quote = std::move(q);
    spec.ops.push_back(std::move(o));
    return *this;
  }
  SimReport run() {
    PlaybackEngine eng(std::move(spec));
    return eng.run();
  }
};

// A DMA-load quote: issue (channel queue) + transfer (bus + bank).
inline Quote dmaLoadQuote() {
  return Q()
      .ph("issue", 4).add(bq("dma_read#0", "ISS", 4))
      .ph("transfer", 32)
      .add(cy("dram_bus#0", Direction::Read, "BUS", 32, Role::DmaLoad))
      .add(cy("spad_bank#0.wr", Direction::Write, "W", 32, Role::DmaLoad))
      .build();
}

} // namespace replaytest
} // namespace perf

#endif // PERF_TEST_ACCEPTANCE_REPLAY_SPEC_TEST_HELPERS_H
