// CostModel.cpp - Demand helpers, DmaCostModel and SystolicOsCostModel.
//
// The cost models are pure functions (op, target) -> Quote: no
// queueing state, no arbitration knowledge. Every quoted cycle count is a
// *nominal* (contention-free) bound; the engine's ledgers and arbiters
// produce the actual windows.

#include "perf/Sim/CostModel.h"

#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace perf {

llvm::StringRef roleName(Role role) {
  switch (role) {
  case Role::Execute:
    return "execute";
  case Role::DmaLoad:
    return "dma_load";
  case Role::DmaStore:
    return "dma_store";
  case Role::ZeroWriter:
    return "zero_writer";
  }
  llvm_unreachable("unknown role");
}

llvm::StringRef directionName(Direction d) {
  return d == Direction::Read ? "read" : "write";
}

// Anchors Demand's vtable / typeinfo (the class's key function).
Demand::~Demand() = default;

// Key functions for the subclasses without an overridden str(): anchoring
// them keeps their vtables strongly defined in this TU, so cross-TU
// construction (e.g. tests) never references an undefined typeinfo.
BlockQueueDemand::~BlockQueueDemand() = default;
BlockFollowDemand::~BlockFollowDemand() = default;
HostIssueDemand::~HostIssueDemand() = default;

//===----------------------------------------------------------------------===//
// Dump / str()
//===----------------------------------------------------------------------===//

std::string Demand::str() const {
  const char *lead = kind == Kind::BlockQueue    ? "block_queue"
                     : kind == Kind::BlockFollow ? "block_follow"
                     : kind == Kind::HostIssue   ? "host_issue"
                                                 : "cycle";
  std::string out;
  llvm::raw_string_ostream os(out);
  os << lead << ' ' << resource;
  // BlockFollow has no meaningful direction/span (occupancy follows the
  // phase window); keep its line to just the identity + tag. HostIssue
  // books the channel but is not a data transfer, so no direction.
  if (kind != Kind::BlockFollow && kind != Kind::HostIssue)
    os << ' ' << directionName(direction) << " span=" << span;
  else if (kind == Kind::HostIssue)
    os << " span=" << span;
  if (!tag.empty())
    os << " tag=" << tag;
  return os.str();
}

std::string CycleDemand::str() const {
  return Demand::str() + " role=" + roleName(role).str();
}

std::string Phase::str() const {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "phase " << name << " nominal=" << nominalWindow << '\n';
  for (const auto &d : demands)
    os << "  " << d->str() << '\n';
  return os.str();
}

std::string Quote::str() const {
  // Render as a three-level tree so the Quote -> Phase -> Demand hierarchy
  // is visible by indentation: the quote root, each phase one level in,
  // each demand two levels in.
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "quote lower_bound=" << isolatedLowerBound << '\n';
  for (const auto &p : phases) {
    // Indent the whole phase block (its header line + its demand lines)
    // by one more level under the quote root. Hold the rendered phase in a
    // named local: a StringRef over a temporary p.str() would dangle.
    const std::string block = p.str();
    llvm::SmallVector<llvm::StringRef, 8> lines;
    llvm::StringRef(block).split(lines, '\n');
    for (llvm::StringRef line : lines) {
      if (line.empty())
        continue; // trailing split artifact after the final '\n'
      os << "  " << line << '\n';
    }
  }
  return os.str();
}

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

int64_t bankOf(const SRAMConfig &space, int64_t row) {
  if (space.interleave == "low")
    return row % space.banks;
  // "high": consecutive rows packed into one bank.
  return row / space.rowsPerBank();
}

llvm::SmallVector<std::pair<std::string, int64_t>, 4>
expandBankPorts(const SRAMConfig &space, int64_t baseRow, int64_t rows,
                Direction dir) {
  const llvm::StringRef suffix =
      dir == Direction::Read ? ".rd" : ".wr";
  // Accumulate per bank (interleave policies revisit banks many times),
  // emitted in ascending bank order for deterministic demand lists.
  llvm::SmallVector<int64_t, 8> share(space.banks, 0);
  llvm::SmallVector<bool, 8> touched(space.banks, false);
  for (int64_t row = baseRow; row < baseRow + rows; ++row) {
    const int64_t bank = bankOf(space, row);
    share[bank] += 1;
    touched[bank] = true;
  }
  llvm::SmallVector<std::pair<std::string, int64_t>, 4> ports;
  for (int64_t bank = 0; bank < space.banks; ++bank) {
    if (!touched[bank])
      continue;
    ports.emplace_back(
        space.name + "_bank#" + std::to_string(bank) + suffix.str(),
        share[bank]);
  }
  return ports;
}

std::optional<std::pair<int64_t, int64_t>> rowRangeOf(Value v) {
  auto memrefTy = dyn_cast<MemRefType>(v.getType());
  if (!memrefTy)
    return std::nullopt;
  auto space =
      dyn_cast<SpaceAttr>(memrefTy.getMemorySpace());
  if (!space)
    return std::nullopt;
  return std::make_pair(space.getBaseRow(), space.getRows());
}

namespace {

/// Expand an on-chip buffer's row range into per-bank CycleDemands. The
/// per-bank span is the port-width request count of that bank's share:
/// the bank port serves one port_width_bytes request per cycle, so
/// span = ceil(share_bytes / port_width_bytes). The DMA burst granularity
/// does not enter here — the DMA engine's internal buffer decouples the
/// DRAM-side burst from the bank port, which only ever sees its own width.
llvm::SmallVector<std::unique_ptr<Demand>, 4>
bankDemands(const SRAMConfig &space, int64_t baseRow, int64_t rows,
            Direction dir, llvm::StringRef tag, Role role) {
  llvm::SmallVector<std::unique_ptr<Demand>, 4> out;
  for (auto &[port, shareRows] : expandBankPorts(space, baseRow, rows, dir)) {
    const int64_t shareBytes = shareRows * space.rowWidthBytes;
    const int64_t span =
        llvm::divideCeil(shareBytes, space.portWidthBytes);
    out.push_back(std::make_unique<CycleDemand>(port, dir, tag.str(), span,
                                                role));
  }
  return out;
}

} // namespace

//===----------------------------------------------------------------------===//
// DmaCostModel
//===----------------------------------------------------------------------===//

std::optional<Quote>
DmaCostModel::evaluate(OpInstance op) const {
  const bool isLoad = isa<DmaLoadOp>(op);
  if (!isLoad && !isa<DmaStoreOp>(op))
    return std::nullopt;

  const Value onchip = isLoad ? op->getOperand(1) : op->getOperand(0);
  const auto range = rowRangeOf(onchip);
  if (!range)
    return std::nullopt;
  auto memrefTy = cast<MemRefType>(onchip.getType());
  auto spaceAttr = cast<SpaceAttr>(memrefTy.getMemorySpace());
  const auto space = target_.findMemSpace(spaceAttr.getName());
  if (!space)
    return std::nullopt;

  const auto dma = target_.dmaConfig(
      op->getAttrOfType<ResRefAttr>("resource").getKind());
  if (!dma)
    return std::nullopt;

  const int64_t bytes =
      op->getAttrOfType<IntegerAttr>("bytes").getInt();
  const ResourceId placement{
      op->getAttrOfType<ResRefAttr>("resource").getKind().str(),
      op->getAttrOfType<ResRefAttr>("resource").getIndex()};

  const Role role = isLoad ? Role::DmaLoad : Role::DmaStore;
  const Direction busDir = isLoad ? Direction::Read : Direction::Write;
  const Direction bankDir = isLoad ? Direction::Write : Direction::Read;

  // Bus side (dram_bus CycleDemand): the DRAM interface supplies data in
  // units of `bytes_per_burst`, never byte-exact — a 65 B load costs 2 full
  // bursts. Each burst occupies the bus for bytes_per_burst /
  // bytes_per_cycle cycles, so the bus span is:
  //
  //   bursts = ceil(bytes / bytes_per_burst)                    (65 / 64 -> 2)
  //   span   = bursts * (bytes_per_burst / bytes_per_cycle) (2 x 4 = 8)
  //
  // This is the DRAM protocol's alignment constraint, not a bandwidth
  // artifact: byte-exact accounting (ceil(65/16) = 5) would under-count
  // the padding the final partial burst forces onto the wire. Concurrent
  // transfers split bandwidth cycle by cycle.
  const int64_t busCycles =
      llvm::divideCeil(bytes, dma->bytesPerBurst) *
      dma->transferCycles(dma->bytesPerBurst, target_.dramBytesPerCycle());

  // Bank side (per-bank CycleDemands): models port arbitration on the
  // on-chip SRAM. The bank port serves one port_width_bytes request per
  // cycle, so each bank's span is its share of the transfer at the port's
  // own width:
  //
  //   share_bytes = share_rows * row_width_bytes   (16 rows x 16 B
  //                                                = 256 B per bank)
  //   span        = ceil(share_bytes / port_width)  (256 / 16 = 16)
  //
  // The DMA burst granularity does not appear on the bank side: the
  // engine's internal buffer decouples the DRAM-side burst from the bank
  // port, which only ever sees its own width. The bus only supplies
  // 16 B/cycle, so in practice the bank side outpaces the feed and the
  // bus is the bottleneck; the span here is the port-occupancy lower
  // bound used for arbitration, not the transfer's critical path.
  llvm::SmallVector<std::unique_ptr<Demand>, 4> bankSide;
  int64_t bankBound = 0;
  for (auto &[port, shareRows] :
       expandBankPorts(*space, range->first, range->second, bankDir)) {
    const int64_t shareBytes = shareRows * space->rowWidthBytes;
    const int64_t span =
        llvm::divideCeil(shareBytes, space->portWidthBytes);
    bankBound = std::max(bankBound, span);
    bankSide.push_back(
        std::make_unique<CycleDemand>(port, bankDir, "bank", span, role));
  }

  const std::string channel =
      placement.first + "#" + std::to_string(placement.second);

  const auto calib = target_.getPriorAttr().getCalibration();

  Quote est;
  // Host issue: every RoCC instruction is issued serially by the host core,
  // so it first occupies the shared host issue channel for
  // host_issue_cycles. This is what makes a long straight-line sequence's
  // later instructions start later than their token-ready cycle.
  if (calib.getHostIssueCycles() > 0) {
    Phase host;
    host.name = "host";
    host.nominalWindow = 0; // issue cost is not part of the completion window
    host.demands.push_back(std::make_unique<HostIssueDemand>(
        "host#0", calib.getHostIssueCycles()));
    est.phases.push_back(std::move(host));
  }

  // TLB translation: every DMA op pays an expected address-translation
  // cost before issue. Charged as a windowed phase occupying the host
  // channel (physical TLB sits on the Rocket->RoCC front-end): it delays
  // the DMA's completion, which propagates through the token chain.
  if (calib.getTlbExpectationCycles() > 0) {
    Phase tlb;
    tlb.name = "tlb";
    tlb.nominalWindow = calib.getTlbExpectationCycles();
    tlb.demands.push_back(std::make_unique<HostIssueDemand>(
        "host#0", calib.getTlbExpectationCycles()));
    est.phases.push_back(std::move(tlb));
  }

  Phase issue;
  issue.name = "issue";
  issue.nominalWindow = dma->fixedLatencyCycles;
  issue.demands.push_back(std::make_unique<BlockQueueDemand>(
      channel, Direction::Read, "issue", dma->fixedLatencyCycles));
  est.phases.push_back(std::move(issue));

  Phase transfer;
  transfer.name = "transfer";
  transfer.nominalWindow = std::max(busCycles, bankBound);
  // The bus is a shared, serial channel: it serves at most
  // bytes_per_cycle per cycle, so concurrent transfers contend for it
  // cycle by cycle, just like the bank ports. Quote it as a CycleDemand so
  // the engine's priority arbiter splits bandwidth among overlapping
  // transfers rather than letting each assume full rate (the causal error
  // a non-exclusive demand would allow).
  transfer.demands.push_back(std::make_unique<CycleDemand>(
      "dram_bus#0", busDir, "bus", busCycles, role));
  for (auto &d : bankSide)
    transfer.demands.push_back(std::move(d));
  est.phases.push_back(std::move(transfer));

  // WAR release point: a dma_load only writes its destination (no input
  // buffer), so keep it opaque; a dma_store has fully read its source SRAM
  // once the transfer phase completes — the store may still be in flight
  // on the bus, but the source buffer can be overwritten.
  if (!isLoad)
    est.lastInputPhase = static_cast<int>(est.phases.size()) - 1;

  est.isolatedLowerBound =
      dma->fixedLatencyCycles + transfer.nominalWindow;
  return est;
}

//===----------------------------------------------------------------------===//
// SystolicOsCostModel
//===----------------------------------------------------------------------===//

std::optional<Quote>
SystolicOsCostModel::evalMatmul(MatmulOp op) const {
  const auto array = target_.arrayConfig(
      op.getResource().getKind());
  if (!array)
    return std::nullopt;

  const std::string channel =
      op.getResource().getKind().str() + "#" +
      std::to_string(op.getResource().getIndex());
  const int64_t m = op.getM();
  const int64_t n = op.getN();
  const int64_t k = op.getK();
  const auto calib = target_.getPriorAttr().getCalibration();

  auto spaceOf = [&](Value v) -> OptCRef<SRAMConfig> {
    auto spaceAttr = cast<SpaceAttr>(
        cast<MemRefType>(v.getType()).getMemorySpace());
    return target_.findMemSpace(spaceAttr.getName());
  };

  Quote est;
  if (calib.getHostIssueCycles() > 0) {
    Phase host;
    host.name = "host";
    host.nominalWindow = 0; // issue cost is not part of the completion window
    host.demands.push_back(std::make_unique<HostIssueDemand>(
        "host#0", calib.getHostIssueCycles()));
    est.phases.push_back(std::move(host));
  }

  // Phase 1: prefill (only when accumulate = "fresh")
  if (op.getAccumulate() == "fresh") {
    Phase prefill;
    prefill.name = "prefill";
    prefill.demands.push_back(
        std::make_unique<BlockFollowDemand>(channel, "array"));

    if (op.getD()) {
      // Bias preload (D present): read D operand from its SRAM bank, then
      // pour it into the
      // PE registers across the array's fill channel. The pour cost is a
      // structural parameter of the array (the zero-synthesis path does
      // not cross this channel), charged on top of the SRAM read span.
      const auto range = rowRangeOf(op.getD());
      if (!range)
        return std::nullopt;
      const auto accSpace = spaceOf(op.getD());
      if (!accSpace)
        return std::nullopt;
      int64_t bound = 0;
      for (auto &d : bankDemands(*accSpace, range->first, range->second,
                                 Direction::Read, "fill", Role::Execute)) {
        bound = std::max(bound, d->span);
        prefill.demands.push_back(std::move(d));
      }
      prefill.nominalWindow = bound + array->biasPourCycles;
    } else {
      // Zeros preload: synthesize zeros via zero-writer path.
      const auto space = target_.findMemSpace("acc");
      if (!space)
        return std::nullopt;
      const int64_t rowsPerC = llvm::divideCeil(
          m * n * 4, space->rowWidthBytes); // i32 partial sums
      const int64_t span = llvm::divideCeil(rowsPerC, space->banks);
      prefill.demands.push_back(std::make_unique<CycleDemand>(
          "acc_bank#0.wr", Direction::Write, "fill", span, Role::ZeroWriter));
      prefill.nominalWindow = span;
    }
    est.phases.push_back(std::move(prefill));
  }

  // Phase 1b: address setup for continue slices. Models the RTL preload
  // instruction's array-address-controller occupancy (Gemmini issues a
  // preload_zeros(GARBAGE_ADDR) before each compute_accumulated to set the
  // output address; the fused op folds this away but must still charge the
  // array time). Occupies the fill channel, blocking the next matmul's
  // preload, but carries no SRAM demand.
  if (op.getAccumulate() == "continue" && array->addrSetupCycles > 0) {
    Phase addrSetup;
    addrSetup.name = "addr_setup";
    addrSetup.nominalWindow = array->addrSetupCycles;
    addrSetup.demands.push_back(
        std::make_unique<BlockFollowDemand>(channel, "array"));
    est.phases.push_back(std::move(addrSetup));
  }

  // Phase 2: compute (input stream)
  const auto rangeA = rowRangeOf(op.getA());
  const auto rangeB = rowRangeOf(op.getB());
  if (!rangeA || !rangeB)
    return std::nullopt;
  const auto spadA = spaceOf(op.getA());
  const auto spadB = spaceOf(op.getB());
  if (!spadA || !spadB)
    return std::nullopt;

  auto inputDemands = [&](Value v, OptCRef<SRAMConfig> space,
                          std::pair<int64_t, int64_t> range,
                          llvm::StringRef tag,
                          llvm::SmallVector<std::unique_ptr<Demand>, 4> &out) {
    int64_t bound = 0;
    for (auto &[port, shareRows] :
         expandBankPorts(*space, range.first, range.second,
                         Direction::Read)) {
      const int64_t span =
          llvm::divideCeil(shareRows * space->rowWidthBytes,
                           space->portWidthBytes);
      bound = std::max(bound, span);
      out.push_back(std::make_unique<CycleDemand>(port, Direction::Read,
                                                  tag.str(), span,
                                                  Role::Execute));
    }
    return bound;
  };

  Phase input;
  input.name = "input";
  input.demands.push_back(
      std::make_unique<BlockFollowDemand>(channel, "array"));
  const int64_t boundA = inputDemands(op.getA(), spadA, *rangeA, "A",
                                      input.demands);
  const int64_t boundB = inputDemands(op.getB(), spadB, *rangeB, "B",
                                      input.demands);
  const int64_t skewWindow =
      array->inputSkew ? m + k - 1 : std::max(m, k);
  input.nominalWindow =
      std::max(skewWindow, std::max(boundA, boundB));
  // WAR release point: once the input stream completes, the A/B SRAM
  // buffers have been fully read and the resident array output (if any)
  // consumed — a successor may overwrite all of them. A trailing
  // writeback (drain) phase must not delay that reuse.
  est.lastInputPhase = static_cast<int>(est.phases.size());
  est.phases.push_back(std::move(input));

  // Phase 3: writeback (only when writeback = true)
  if (op.getWriteback()) {
    const auto rangeC = rowRangeOf(op.getC());
    if (!rangeC)
      return std::nullopt;
    const auto accSpace = spaceOf(op.getC());
    if (!accSpace)
      return std::nullopt;

    Phase writeback;
    writeback.name = "writeback";
    int64_t bound = 0;
    for (auto &d : bankDemands(*accSpace, rangeC->first, rangeC->second,
                               Direction::Write, "C", Role::Execute)) {
      bound = std::max(bound, d->span);
      writeback.demands.push_back(std::move(d));
    }
    writeback.nominalWindow =
        std::max(n, bound) + array->accReadScaleCycles +
        array->accReadActCycles;
    est.phases.push_back(std::move(writeback));
  }

  // Phase 4: tail
  Phase tail;
  tail.name = "tail";
  tail.nominalWindow = 0;
  est.phases.push_back(std::move(tail));

  int64_t bound = 0;
  for (const auto &p : est.phases)
    bound += p.nominalWindow;
  est.isolatedLowerBound = bound;
  return est;
}

std::optional<Quote>
SystolicOsCostModel::evaluate(OpInstance op) const {
  if (auto matmul = dyn_cast<MatmulOp>(op))
    return evalMatmul(matmul);
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Dispatch
//===----------------------------------------------------------------------===//

std::optional<Quote> evaluateOp(OpInstance op,
                                const TargetModel &target) {
  if (isa<DmaLoadOp, DmaStoreOp>(op))
    return DmaCostModel(target).evaluate(op);
  if (isa<MatmulOp>(op))
    return SystolicOsCostModel(target).evaluate(op);
  return std::nullopt;
}

} // namespace perf
