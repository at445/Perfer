# gemmini_benchmark — aggregated Gemmini calibration report

A single place to see **all** Gemmini calibration anchors at once: accuracy
(cycle error vs RTL) and speed (replay wall time, speedup vs RTL).

The per-case fixtures under [8_gemmini_simple/](../8_gemmini_simple/) and
[9_gemmini_ops/](../9_gemmini_ops/) remain the source of truth (golden records,
probes, per-case analysis). This directory only **aggregates** them.

## Usage

```bash
# regenerate the report (writes BENCHMARK.md next to this README):
BENCH_OUT=test/acceptance/gemmini_benchmark/BENCHMARK.md \
  bash test/acceptance/gemmini_benchmark/run_benchmark.sh
```

`run_benchmark.sh` reads every case's `golden.json`, replays it through the
`perf` binary, computes the cycle error live, times the replay (default 50
reps), and emits the Markdown table. Nothing here is hand-maintained — rerun
after a cost-model change to see the impact across all anchors at once.

The committed [BENCHMARK.md](BENCHMARK.md) is the latest snapshot.

## What is covered

| Case | Focus |
|---|---|
| single_tile | calibration anchor — systolic stream exact, zero correction |
| a1_kchain | K-accumulation; exposes per-compute fixed cost (extra_fill) |
| a2_multitile | 4-bank scratchpad contention; no correction needed |
| a3_doublebuffer | first cross-resource overlap/bubble (extra_writeback) |
| a4_preload_bias | **blocked** — R6 expressiveness gap (negative test pins it) |

## Interpreting the numbers

- **Error** is total-cycle error vs the RTL golden, computed live. All within
  the ±3% Simple-ops target; A1/A3 use small, case-specific priors whose
  physical meaning is documented in each fixture's golden.json.
- **Replay time** is Perfer wall time per replay (mean of REPS). Milliseconds.
- **Speedup vs RTL** compares against the measured Verilator wall time for the
  same workload. Short workloads are dominated by Verilator's fixed startup
  (~100 s); the structural advantage (event-driven replay, no gate-level
  simulation) is what matters and holds at any workload size.
