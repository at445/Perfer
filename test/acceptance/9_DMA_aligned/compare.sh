#!/usr/bin/env bash
# DMA alignment: replay each DMA-only fixture through Perfer (no --prior, so
# TLB is off) and compare against the RTL golden recorded in the fixture's
# golden.txt. Emits a Markdown table to stdout.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../../.." && pwd)"
PERF="${PERF:-$REPO/build/tools/perf/perf}"
TARGET="$ROOT/../../smoketest/target.mlir"

[ -x "$PERF" ] || { echo "ERROR: perf binary not found: $PERF" >&2; exit 2; }

emit() { echo -e "$1"; }

emit "# DMA alignment benchmark"
emit ""
emit "Ground truth: chipyard Verilator warm-DMA probes (no TLB miss). Perfer"
emit "replays without --prior (identity prior, TLB off)."
emit ""
emit "| Case | RTL golden | Perfer | Error |"
emit "|---|---|---|---|"

run_case() {
  local mlir="$1" rtl="$2"
  local name
  name="${mlir#$ROOT/}"
  name="${name%.mlir}"
  local total
  total="$("$PERF" --input="$mlir" --target="$TARGET" 2>/dev/null \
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
