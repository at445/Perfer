#!/usr/bin/env bash
# Reproduce the Gemmini RTL golden record for the Perfer Simple-ops anchor.
#
# This script assumes an already-built chipyard + Verilator tree (building
# chipyard is a one-time, hours-long step and is intentionally NOT automated
# here; see "Prerequisites" in the README). It compiles the probe against the
# checked-out gemmini-rocc-tests and runs both variants on the Verilator
# simulator, then writes golden.json next to this script's parent.
#
# Usage:
#   CHIPYARD_DIR=/path/to/chipyard bash probe/run_golden.sh
#
# Required env (or defaults under $HOME/tools are used):
#   CHIPYARD_DIR   chipyard checkout with sims/verilator/simulator-...-GemminiRocketConfig built
#   RISCV_BIN      dir containing riscv64-unknown-elf-gcc   (default ~/tools/riscv-bin)
#   FIRTOOL/bin etc are only needed for the simulator build, not for this script.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIXTURE_DIR="$(dirname "$HERE")/a1_single_tile"
CHIPYARD_DIR="${CHIPYARD_DIR:-$HOME/chipyard}"
RISCV_BIN="${RISCV_BIN:-$HOME/tools/riscv-bin}"

ROCC_TESTS="$CHIPYARD_DIR/generators/gemmini/software/gemmini-rocc-tests"
SIM="$CHIPYARD_DIR/sims/verilator/simulator-chipyard.harness-GemminiRocketConfig"
PROBEDIR="$ROCC_TESTS/bareMetalC"

[ -x "$SIM" ] || { echo "ERROR: simulator not found: $SIM" >&2; echo "Build it: cd \$CHIPYARD_DIR/sims/verilator && make CONFIG=GemminiRocketConfig" >&2; exit 1; }
[ -d "$PROBEDIR" ] || { echo "ERROR: gemmini-rocc-tests not found at $PROBEDIR" >&2; exit 1; }

export PATH="$RISCV_BIN:$PATH"
command -v riscv64-unknown-elf-gcc >/dev/null || { echo "ERROR: riscv64-unknown-elf-gcc not on PATH (RISCV_BIN=$RISCV_BIN)" >&2; exit 1; }

echo "==> Installing probe sources into $PROBEDIR"
cp "$HERE/perfer_probe.c" "$HERE/perfer_malloc_stub.c" "$HERE/perfer_probe.mk" "$PROBEDIR/"
# rocc-software/xcustom.h is provided by a copy shipped inside gemmini
# (onnxruntime-riscv) because github.com/ibm/rocc-software no longer exists.
if [ ! -f "$PROBEDIR/rocc-software/src/xcustom.h" ]; then
  mkdir -p "$PROBEDIR/rocc-software/src"
  cp "$CHIPYARD_DIR/generators/gemmini/software/onnxruntime-riscv/onnxruntime/core/mlas/lib/systolic/xcustom.h" \
     "$PROBEDIR/rocc-software/src/xcustom.h"
fi

echo "==> Building probe (pipelined + fenced)"
make -C "$PROBEDIR" -f perfer_probe.mk

run() {  # run <binary> ; echoes PROBE lines
  "$SIM" "$1" 2>/dev/null | grep '^PROBE'
}

echo "==> Running pipelined probe (acceptance)"
PIPE=$(run "$PROBEDIR/perfer_probe.riscv")
echo "$PIPE"
echo "==> Running fenced probe (per-instruction isolation)"
FENCE=$(run "$PROBEDIR/perfer_probe_fenced.riscv")
echo "$PIPE" | grep -q 'functional_ok=1' || { echo "ERROR: pipelined functional check failed" >&2; exit 1; }
echo "$FENCE" | grep -q 'functional_ok=1' || { echo "ERROR: fenced functional check failed" >&2; exit 1; }

get() { echo "$1" | grep "$2" | grep -oE '[0-9]+' | head -1; }

TOTAL=$(get "$PIPE" total_cycles)
CTR_LOAD=$(get "$PIPE" ctr_load_active)
CTR_EXE=$(get "$PIPE" ctr_exe_active)
CTR_RS=$(get "$PIPE" ctr_rs_active)
F_MVIN_A=$(get "$FENCE" 'mvin_A')
F_MVIN_B=$(get "$FENCE" 'mvin_B')
F_PRELOAD=$(get "$FENCE" 'preload')
F_COMPUTE=$(get "$FENCE" 'compute')
F_MVOUT=$(get "$FENCE" 'mvout_C')

META_CHIPYARD=$(git -C "$CHIPYARD_DIR" rev-parse HEAD)
META_CHIPYARD_VER=$(git -C "$CHIPYARD_DIR" describe --tags 2>/dev/null || echo unknown)
META_GEMMINI=$(git -C "$CHIPYARD_DIR/generators/gemmini" rev-parse HEAD)
META_ROCC=$(git -C "$ROCC_TESTS" rev-parse HEAD)
META_FIRTOOL=$(firtool --version 2>/dev/null | tail -1 || echo unknown)
META_VERILATOR=$(verilator --version 2>/dev/null | awk '{print $2}' || echo unknown)
META_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)

OUT="$FIXTURE_DIR/golden.json"
cat > "$OUT" <<EOF
{
  "schema": "perfer.golden/v1",
  "level": "simple_ops",
  "workload": "single-tile OS matmul (mvin A -> mvin B -> preload_zeros -> compute_preloaded -> mvout C), DIM=16",
  "provenance": {
    "chipyard_commit": "$META_CHIPYARD",
    "chipyard_version": "$META_CHIPYARD_VER",
    "chipyard_config": "GemminiRocketConfig",
    "gemmini_commit": "$META_GEMMINI",
    "gemmini_rocc_tests_commit": "$META_ROCC",
    "firtool_version": "$META_FIRTOOL",
    "verilator_version": "$META_VERILATOR",
    "generated_at": "$META_DATE",
    "note": "DRAM timing is chipyard's simplified DRAMSim2-backed model; DMA fixed latency absorbs it. Regenerate if the cost model or the target config changes."
  },
  "pipelined_run": {
    "total_cycles": $TOTAL,
    "counter_load_active_cycles": $CTR_LOAD,
    "counter_exe_active_cycles": $CTR_EXE,
    "counter_rs_active_cycles": $CTR_RS,
    "functional_ok": true
  },
  "fenced_isolated_cycles": {
    "mvin_A": $F_MVIN_A,
    "mvin_B": $F_MVIN_B,
    "preload_zeros": $F_PRELOAD,
    "compute_preloaded": $F_COMPUTE,
    "mvout_C": $F_MVOUT
  },
  "acceptance": {
    "total_cycles_tolerance_pct": 3,
    "per_op_alignment": "cycle-by-cycle against pipelined run + counter occupancy"
  }
}
EOF

echo "==> Wrote $OUT"
echo "==> golden total_cycles=$TOTAL (Perfer must replay within ±3%)"
