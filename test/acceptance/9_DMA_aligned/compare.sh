#!/usr/bin/env bash
# DMA alignment: replay each DMA-only fixture through Perfer and compare
# against the RTL golden recorded in the fixture's golden.txt. Emits a
# Markdown table to stdout.
#
# order/ and tlb_cross/ differ from the warm-DMA groups: order/ is still
# warm (no prior), while tlb_cross/ replays WITH the family prior so the
# TLB dedup path is exercised.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../../.." && pwd)"
PERF="${PERF:-$REPO/build/tools/perf/perf}"
TARGET="$ROOT/../../smoketest/target.mlir"
PRIOR="$ROOT/../../smoketest/prior.mlir"

[ -x "$PERF" ] || { echo "ERROR: perf binary not found: $PERF" >&2; exit 2; }

emit() { echo -e "$1"; }

emit "# DMA alignment benchmark"
emit ""
emit "Ground truth: chipyard Verilator DMA probes. Perfer replays warm groups"
emit "without --prior (identity prior, TLB off); tlb_cross/ replays WITH the"
emit "family prior (TLB dedup on)."
emit ""
emit "| Case | RTL golden | Perfer | Error |"
emit "|---|---|---|---|"

run_case() {
  local mlir="$1" rtl="$2" prior="${3:-}"
  local name
  name="${mlir#$ROOT/}"
  name="${name%.mlir}"
  local total
  local args=(--input="$mlir" --target="$TARGET")
  [ -n "$prior" ] && args+=(--prior="$prior")
  total="$("$PERF" "${args[@]}" 2>/dev/null \
           | grep '^total_cycles:' | grep -oE '[0-9]+' | head -1)"
  if [ -z "$total" ]; then
    emit "| $name | $rtl | ERROR | — |"
    return
  fi
  local err
  err=$(awk "BEGIN{printf \"%+.2f\", ($total-$rtl)*100.0/$rtl}")
  emit "| $name | $rtl | $total | ${err}% |"
}

for f in "$ROOT"/size_sweep/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")"
done
for f in "$ROOT"/pipeline/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")"
done
for f in "$ROOT"/concurrent/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")"
done
for f in "$ROOT"/store_sweep/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")"
done
for f in "$ROOT"/order/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")"
done
for f in "$ROOT"/tlb_cross/*.mlir; do
  [ -f "$f" ] || continue
  g="${f%.mlir}.txt"
  [ -f "$g" ] || continue
  run_case "$f" "$(cat "$g")" "$PRIOR"
done
