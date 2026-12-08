// TestUtils.h - Shared helpers for file-driven perf unit tests.
//
// Most perf UTs follow one pattern: parse fixture files (a #perf.target
// and/or a program input.mlir), build some structure, then compare either
// against an expected fixture or against another construction path. This
// header centralizes the boilerplate — MLIR context ownership, fixture file
// parsing, TargetModel construction, and dump capture — so each test file
// only carries the logic it actually varies.
//
// Fixture layout convention (PERF_UNIT_TEST_DATA_DIR points at the test's
// data root):
//   data/<feature>/target.mlir    simulator-level #perf.target
//   data/<feature>/config.json    architect-level config (lowers to target)
//   data/<feature>/input/         program .mlir files the feature consumes

#ifndef PERF_TEST_UNIT_TESTUTILS_HPP
#define PERF_TEST_UNIT_TESTUTILS_HPP

#include "perf/Dialect/PerfDialect.h"
#include "perf/Sim/JsonConfig.h"
#include "perf/Sim/TargetModel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "gtest/gtest.h"

#include <string>

namespace perftest {

// Owning MLIR context with the perf dialect loaded. Tests that need extra
// dialects (func, memref, ...) load them in their own SetUp.
class PerfTestBase : public ::testing::Test {
protected:
  void SetUp() override { context.loadDialect<perf::PerfDialect>(); }

  mlir::MLIRContext context;

  // Parse an MLIR module from inline text.
  mlir::ModuleOp parseModule(llvm::StringRef text) {
    return mlir::parseSourceString<mlir::ModuleOp>(text, &context).get();
  }

  // Parse an MLIR module from a fixture file; nullptr when unreadable.
  mlir::ModuleOp parseModuleFile(llvm::StringRef path) {
    auto bufferOr = llvm::MemoryBuffer::getFile(path);
    if (!bufferOr)
      return nullptr;
    return mlir::parseSourceString<mlir::ModuleOp>((*bufferOr)->getBuffer(),
                                                   &context)
        .get();
  }
};

// Read an entire fixture file into a string ("" on failure).
inline std::string readFile(llvm::StringRef path) {
  auto bufferOr = llvm::MemoryBuffer::getFile(path);
  if (!bufferOr)
    return "";
  return (*bufferOr)->getBuffer().str();
}

// Capture a model's dump() into a std::string for comparison.
inline std::string dumpToString(const perf::TargetModel &model) {
  std::string text;
  llvm::raw_string_ostream os(text);
  model.dump(os);
  return text;
}

// TargetModel-specific fixture helpers. The shared prior lives at the data
// root; each feature directory carries its own target.mlir / config.json.
class TargetModelTestBase : public PerfTestBase {
protected:
  // PERF_UNIT_TEST_DATA_DIR names the data root via CMake.
  const std::string dataDir = PERF_UNIT_TEST_DATA_DIR;

  std::string priorPath() const { return dataDir + "/prior.mlir"; }
  std::string featureDir(llvm::StringRef feature) const {
    return dataDir + "/" + feature.str();
  }
  std::string targetPath(llvm::StringRef feature) const {
    return featureDir(feature) + "/target.mlir";
  }
  std::string configPath(llvm::StringRef feature) const {
    return featureDir(feature) + "/config.json";
  }

  perf::PriorAttr loadPrior() {
    auto mod = parseModuleFile(priorPath());
    if (!mod)
      return nullptr;
    return llvm::dyn_cast_if_present<perf::PriorAttr>(
        mod->getAttr("perf.prior"));
  }

  // Build a TargetModel from a #perf.target attribute + the shared prior.
  llvm::FailureOr<perf::TargetModel>
  buildFromTargetAttr(perf::TargetAttr target) {
    auto prior = loadPrior();
    if (!prior)
      return llvm::failure();
    return perf::TargetModel::build(target, prior);
  }

  // Build from a feature directory's target.mlir.
  llvm::FailureOr<perf::TargetModel>
  buildFromFeatureTarget(llvm::StringRef feature) {
    auto mod = parseModuleFile(targetPath(feature));
    if (!mod)
      return llvm::failure();
    auto target = llvm::dyn_cast_if_present<perf::TargetAttr>(
        mod->getAttr("perf.target"));
    if (!target)
      return llvm::failure();
    return buildFromTargetAttr(target);
  }

  // Build from a feature directory's config.json (via the json projection).
  llvm::FailureOr<perf::TargetModel>
  buildFromFeatureConfig(llvm::StringRef feature) {
    auto attr = perf::targetAttrFromJsonConfig(configPath(feature),
                                                     context);
    if (mlir::failed(attr))
      return llvm::failure();
    return buildFromTargetAttr(*attr);
  }

  // Build from inline target text + the shared file-based prior.
  llvm::FailureOr<perf::TargetModel>
  buildFromText(llvm::StringRef targetText) {
    auto mod = parseModule(targetText);
    if (!mod)
      return llvm::failure();
    auto target = llvm::dyn_cast_if_present<perf::TargetAttr>(
        mod->getAttr("perf.target"));
    if (!target)
      return llvm::failure();
    return buildFromTargetAttr(target);
  }
};

// Op-view test base: programs under test are fixtures at
// data/<feature>/input/program.mlir. Loads the func/memref dialects the
// executor ops' operands require.
class SimViewTestBase : public PerfTestBase {
protected:
  void SetUp() override {
    PerfTestBase::SetUp();
    context.loadDialect<mlir::func::FuncDialect>();
    context.loadDialect<mlir::memref::MemRefDialect>();
  }

  // PERF_UNIT_TEST_DATA_DIR names this test's data root via CMake.
  const std::string dataDir = PERF_UNIT_TEST_DATA_DIR;

  std::string programPath(llvm::StringRef feature) const {
    return dataDir + "/" + feature.str() + "/input/program.mlir";
  }

  std::string expectedPath(llvm::StringRef feature) const {
    return dataDir + "/" + feature.str() + "/expected.mlir";
  }

  // Parse a feature's input program; null ref when unreadable/invalid.
  mlir::OwningOpRef<mlir::ModuleOp> parseProgram(llvm::StringRef feature) {
    auto bufferOr = llvm::MemoryBuffer::getFile(programPath(feature));
    if (!bufferOr)
      return nullptr;
    return mlir::parseSourceString<mlir::ModuleOp>((*bufferOr)->getBuffer(),
                                                   &context);
  }

  // Read a feature's expected.mlir golden; "" on failure.
  std::string readExpected(llvm::StringRef feature) const {
    return readFile(expectedPath(feature));
  }

  // Dump a module to text and compare against the feature's expected.mlir
  // golden. SSA value names on both sides are normalized to positional
  // placeholders (%v_0, %v_1, ...) by first-occurrence order, so the golden
  // is not coupled to the IRPrinter's auto-numbering and the comparison is
  // structural (op sequence + use-def relations), not name-based.
  //
  // Returns true when the normalized dump equals the normalized golden.
  bool matchesGolden(mlir::ModuleOp mod, llvm::StringRef feature) const {
    std::string actual = dumpNormalized(mod);
    std::string expected = normalizeText(readExpected(feature));
    return actual == expected;
  }

  // Dump a module to normalized text (SSA names -> %v_N placeholders).
  // Appends the trailing newline that --dump-expanded emits after the
  // module, so the dump and the golden file terminate identically.
  std::string dumpNormalized(mlir::ModuleOp mod) const {
    std::string text;
    llvm::raw_string_ostream os(text);
    mod.print(os);
    os << "\n";
    os.flush();
    return normalizeText(text);
  }

private:
  // Normalize SSA names in MLIR text: every %<word> token is renumbered by
  // first-occurrence order to %v_0, %v_1, ...
  static std::string normalizeText(llvm::StringRef text) {
    std::string out;
    llvm::raw_string_ostream norm(out);
    llvm::StringMap<int> nameToIdx;
    int next = 0;
    llvm::StringRef buf = text;
    while (!buf.empty()) {
      auto pos = buf.find('%');
      if (pos == llvm::StringRef::npos) {
        norm << buf;
        break;
      }
      norm << buf.take_front(pos);
      buf = buf.drop_front(pos);
      // Consume the '%' itself, then scan the SSA name characters.
      buf = buf.drop_front(1); // skip '%'
      size_t len = 0;
      while (len < buf.size() &&
             (llvm::isAlnum(buf[len]) || buf[len] == '_' || buf[len] == '.' ||
              buf[len] == '$' || buf[len] == '-')) {
        ++len;
      }
      std::string name = buf.take_front(len).str();
      buf = buf.drop_front(len);
      // A '%' not followed by a valid SSA-name character (e.g. in a comment
      // like "100%") is not an SSA value: emit it literally and continue.
      if (len == 0) {
        norm << "%";
        continue;
      }
      auto it = nameToIdx.find(name);
      int idx;
      if (it == nameToIdx.end()) {
        idx = next++;
        nameToIdx[name] = idx;
      } else {
        idx = it->second;
      }
      norm << "%v_" << idx;
    }
    return out;
  }
};

} // namespace perftest

#endif // PERF_TEST_UNIT_TESTUTILS_HPP
