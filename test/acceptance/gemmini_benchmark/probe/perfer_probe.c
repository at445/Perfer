// Perfer calibration probe: single-tile OS matmul with per-instruction cycle
// probes. Mirrors test/acceptance/gemmini_benchmark/a1_single_tile/input.mlir exactly:
//   mvin A -> mvin B -> preload_zeros -> compute_preloaded -> mvout
//
// Two modes (compile-time):
//   FENCED   : gemmini_fence() between every instruction -> per-instruction
//              isolated latency (for extracting cost-model parameters).
//   default  : no fences, free pipelining -> total cycles + counter CSR
//              (the acceptance ground truth).
//
// Build (from gemmini-rocc-tests dir, riscv toolchain on PATH):
//   riscv-none-elf-gcc -DPREALLOCATE=1 -mcmodel=medany -static -std=gnu99 -O2 \
//     -ffast-math -fno-common -fno-builtin-printf -fno-builtin-memcpy \
//     -march=rv64gc -mabi=lp64d -DBAREMETAL=1 [-DFENCED=1] \
//     -I./include -I./riscv-tests/env \
//     perfer_probe.c ./riscv-tests/env/p/entry.S ... -o perfer_probe.riscv
// (the bareMetalC Makefile does this; see README in a1_single_tile)

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"
#include "include/gemmini_counter.h"

#ifndef BAREMETAL
#error "perfer_probe is baremetal-only"
#endif

// Probe helper: dump one instruction's isolated window.
#define STAMP(tag, expr)                          \
  do {                                            \
    uint64_t _s = read_cycles();                  \
    expr;                                         \
    gemmini_fence();                              \
    uint64_t _e = read_cycles();                  \
    printf("PROBE %-12s cycles=%llu\n", tag,      \
           (unsigned long long)(_e - _s));        \
  } while (0)

int main() {
  gemmini_flush(0);

  // Single tile: DIM x DIM. Scratchpad is row-addressed (one row per addr).
  static elem_t A[DIM][DIM] row_align(1);
  static elem_t B[DIM][DIM] row_align(1);
  static elem_t C[DIM][DIM] row_align(1);

  for (size_t i = 0; i < DIM; i++)
    for (size_t j = 0; j < DIM; j++) {
      A[i][j] = (elem_t)(i == j);   // identity
      B[i][j] = (elem_t)(i + j);
      C[i][j] = 0;
    }

  size_t A_sp = 0;
  size_t B_sp = DIM;
  size_t C_sp = 2 * DIM;

  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));

#ifdef FENCED
  // ---- Parameter-extraction pass: isolate each instruction ----
  STAMP("mvin_A",   gemmini_mvin(A, A_sp));
  STAMP("mvin_B",   gemmini_mvin(B, B_sp));
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
  STAMP("preload",  gemmini_preload_zeros(C_sp));
  STAMP("compute",  gemmini_compute_preloaded(A_sp, B_sp));
  STAMP("mvout_C",  gemmini_mvout(C, C_sp));
  gemmini_fence();
#else
  // ---- Acceptance pass: free pipeline, total cycles + counter CSR ----
  counter_reset();
  counter_configure(0, LOAD_ACTIVE_CYCLE);
  counter_configure(1, EXE_ACTIVE_CYCLE);
  counter_configure(2, RESERVATION_STATION_ACTIVE_CYCLES);

  uint64_t t0 = read_cycles();
  gemmini_mvin(A, A_sp);
  gemmini_mvin(B, B_sp);
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
  gemmini_preload_zeros(C_sp);
  gemmini_compute_preloaded(A_sp, B_sp);
  gemmini_mvout(C, C_sp);
  gemmini_fence();
  uint64_t t1 = read_cycles();

  printf("PROBE total_cycles cycles=%llu\n", (unsigned long long)(t1 - t0));
  printf("PROBE ctr_load_active  =%u\n", counter_read(0));
  printf("PROBE ctr_exe_active   =%u\n", counter_read(1));
  printf("PROBE ctr_rs_active    =%u\n", counter_read(2));
#endif

  // Functional check: C = A * B. A is identity so C must equal B.
  if (!is_equal(B, C)) {
    printf("FAIL: C != B (functional mismatch)\n");
    printMatrix(C);
    exit(1);
  }
  printf("PROBE PASS functional_ok=1\n");
  exit(0);
}
