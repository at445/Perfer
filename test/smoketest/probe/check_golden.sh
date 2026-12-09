#!/usr/bin/env bash
# Compare Perfer's replayed total_cycles against the RTL golden record and
# report the error percentage. Exits non-zero if outside the tolerance.
#
# Usage: check_golden.sh <perf-binary> <fixture-dir> <target.mlir>
set -euo pipefail

PERF="${1:?perf binary path}"
FIXTURE_DIR="${2:?fixture dir}"
TARGET="${3:?target.mlir}"
GOLDEN="$FIXTURE_DIR/golden.json"

[ -f "$GOLDEN" ] || { echo "ERROR: golden.json not found at $GOLDEN" >&2; exit 2; }
command -v jq >/dev/null || { echo "ERROR: jq required" >&2; exit 2; }

GOLDEN_TOTAL=$(jq -r '.pipelined_run.total_cycles' "$GOLDEN")
TOL_PCT=$(jq -r '.acceptance.total_cycles_tolerance_pct' "$GOLDEN")

PERF_TOTAL=$("$PERF" --input="$FIXTURE_DIR/input.mlir" --target="$TARGET" \
              | grep '^total_cycles:' | grep -oE '[0-9]+')

ERR=$(awk "BEGIN{printf \"%.3f\", ($PERF_TOTAL-$GOLDEN_TOTAL)*100.0/$GOLDEN_TOTAL}")
ABS_ERR=$(awk "BEGIN{e=($PERF_TOTAL-$GOLDEN_TOTAL)*100.0/$GOLDEN_TOTAL; printf \"%.3f\", (e<0?-e:e)}")
PASS=$(awk "BEGIN{print ($ABS_ERR<=$TOL_PCT)?1:0}")

echo "golden_total=$GOLDEN_TOTAL perfer_total=$PERF_TOTAL error=${ERR}% tolerance=±${TOL_PCT}%"
if [ "$PASS" = "1" ]; then
  echo "GOLDEN CHECK PASS (within ±${TOL_PCT}%)"
else
  echo "GOLDEN CHECK FAIL (|${ERR}%| > ${TOL_PCT}%)" >&2
  exit 1
fi
