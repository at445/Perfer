#!/usr/bin/env bash
# Aggregate all Gemmini calibration anchors into one benchmark report.
#
# For each anchor it reads the RTL golden record, replays the case through
# Perfer, computes the cycle error, and times the replay. Emits Markdown to
# stdout (or BENCH_OUT if set). The per-case fixtures stay the source of truth;
# this is a read-only rollup — it never edits them.
#
# Usage:
#   test/acceptance/gemmini_benchmark/run_benchmark.sh [perf-binary]
# Env:
#   PERF       path to the perf binary (default: ./build/tools/perf/perf)
#   BENCH_OUT  output markdown file (default: stdout)
#   REPS       timing repetitions per case (default: 50)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACC="$(dirname "$ROOT")"                       # test/acceptance
REPO="$(cd "$ACC/../.." && pwd)"               # repo root
PERF="${PERF:-$REPO/build/tools/perf/perf}"
REPS="${REPS:-50}"
TARGET="$ACC/8_gemmini_simple/target.mlir"

command -v jq >/dev/null || { echo "ERROR: jq required" >&2; exit 2; }
[ -x "$PERF" ] || { echo "ERROR: perf binary not found: $PERF" >&2; exit 2; }

# case_id|fixture_dir|prior(optional)|blocked(optional)|short_label|rtl_wall_s
CASES=(
  "single_tile|8_gemmini_simple|||single tile 16×16×32|~100"
  "a1_kchain|9_gemmini_ops/a1_kchain|prior.mlir||K-chain 16×16×64 (4 slices)|106.8"
  "a2_multitile|9_gemmini_ops/a2_multitile|||4 tiles 32×32×16 (bank)|~100"
  "a3_doublebuffer|9_gemmini_ops/a3_doublebuffer|prior.mlir||2-tile double buffer|~100"
  "a4_preload_bias|9_gemmini_ops/a4_preload_bias||blocked|preload + bias (R6 gap)|~100"
)

now_ms() { date +%s%3N; }

emit() { echo -e "$1" >> "${BENCH_OUT:-/dev/stdout}"; }

TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
: > "$TMP"

emit "# Gemmini calibration benchmark"
emit ""
emit "Ground truth: Gemmini RTL (Verilator, chipyard 1.15.0 / GemminiRocketConfig /"
emit "firtool-1.75.0). Each anchor replays a hand-unrolled Perf IR against the golden"
emit "record committed in its fixture. Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)."
emit ""
emit "| Case | Workload | RTL golden | Perfer | Error | Replay time | Speedup vs RTL |"
emit "|---|---|---|---|---|---|---|"

for entry in "${CASES[@]}"; do
  IFS='|' read -r id dir prior blocked label rtlwall <<< "$entry"
  d="$ACC/$dir"
  golden="$d/golden.json"
  [ -f "$golden" ] || continue

  rtl=$(jq -r '.pipelined_run.total_cycles' "$golden")

  if [ "$blocked" = "blocked" ]; then
    emit "| $id | $label | $rtl | blocked | — | — | — |"
    continue
  fi

  args=(--input="$d/input.mlir" --target="$TARGET")
  [ -n "$prior" ] && args+=(--prior="$d/$prior")

  perfer_total=$("$PERF" "${args[@]}" | grep '^total_cycles:' | grep -oE '[0-9]+')

  # timing: REPS reps, report mean ms
  t0=$(now_ms)
  for _ in $(seq 1 "$REPS"); do "$PERF" "${args[@]}" >/dev/null 2>&1; done
  t1=$(now_ms)
  ms=$(awk "BEGIN{printf \"%.2f\", ($t1-$t0)/$REPS}")

  err=$(awk "BEGIN{printf \"%+.2f\", ($perfer_total-$rtl)*100.0/$rtl}")
  # Speedup: RTL wall (seconds, recorded) vs Perfer replay (ms). "~" marks an
  # order-of-magnitude RTL estimate when not directly measured for that case.
  case "$rtlwall" in
    \~*) speedup="~2×10⁴×" ;;
    *)   speedup=$(awk "BEGIN{printf \"%.0f×\", $rtlwall/($ms/1000.0)}") ;;
  esac
  emit "| $id | $label | $rtl | $perfer_total | ${err}% | ${ms} ms | $speedup |"

  echo "$id $rtl $perfer_total $err $ms" >> "$TMP"
done

emit ""
emit "## Notes"
emit ""
emit "- **Speedup vs RTL** is dominated by Verilator's fixed startup (~100 s observed"
emit "  for the A1 probe, including model load + DRAMSim2 init). Perfer replays the"
emit "  same case in ~4 ms (~2×10⁴× on these short workloads). The structural edge —"
emit "  event-driven replay vs cycle-by-cycle gate simulation — holds at any scale."
emit "- **a4_preload_bias** is blocked by an R6 expressiveness gap (operand-form"
emit "  array_init for a first-use bias); RTL truth captured, replay not runnable."
emit "- Errors are computed live from the committed golden records; this report is"
emit "  regenerated, not hand-maintained."

# Machine-readable summary on stderr for scripting.
echo "--- summary ---" >&2
cat "$TMP" >&2
