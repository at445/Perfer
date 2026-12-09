// Perfer calibration probe A4: preload with an operand (bias read path).
//   out[16x16] = A(16x16) * B(16x16) + D(16x16 bias), where preload reads D
//   from the scratchpad into the PEs instead of synthesizing zeros:
//     preload(D, C)  ->  compute_preloaded(A, B)  ->  mvout C
//   This exercises the array_init-with-operand path (acc/spad read of old
//   partial sums / bias, Role=Execute) that preload_zeros never touches.
//
// Mirrors test/acceptance/gemmini_benchmark/a5_preload_bias/input.mlir exactly.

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
#error "perfer_probe_a4 is baremetal-only"
#endif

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

  static elem_t A[DIM][DIM] row_align(1);
  static elem_t B[DIM][DIM] row_align(1);
  static elem_t D[DIM][DIM] row_align(1);
  static elem_t C[DIM][DIM] row_align(1);
  static elem_t GOLD[DIM][DIM] row_align(1);

  // A = identity so A·B = B; C = B + D.
  for (size_t i = 0; i < DIM; i++)
    for (size_t j = 0; j < DIM; j++) {
      A[i][j] = (elem_t)(i == j);
      B[i][j] = (elem_t)(i + j);
      D[i][j] = (elem_t)(2);
      C[i][j] = 0;
      GOLD[i][j] = (elem_t)(i + j + 2);
    }

  // spad layout: A B D at rows [0,3*DIM), C at [3*DIM,4*DIM).
  uint32_t a_sp = 0 * DIM, b_sp = 1 * DIM, d_sp = 2 * DIM, c_sp = 3 * DIM;

  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);

#ifdef FENCED
  STAMP("mvin_A",   gemmini_mvin(A, a_sp));
  STAMP("mvin_B",   gemmini_mvin(B, b_sp));
  STAMP("mvin_D",   gemmini_mvin(D, d_sp));
  STAMP("preloadD", gemmini_preload(d_sp, c_sp));
  STAMP("compute",  gemmini_compute_preloaded(a_sp, b_sp));
  STAMP("mvout_C",  gemmini_mvout(C, c_sp));
  gemmini_fence();
#else
  counter_reset();
  counter_configure(0, LOAD_ACTIVE_CYCLE);
  counter_configure(1, EXE_ACTIVE_CYCLE);
  counter_configure(2, RESERVATION_STATION_ACTIVE_CYCLES);

  uint64_t t0 = read_cycles();
  gemmini_mvin(A, a_sp);
  gemmini_mvin(B, b_sp);
  gemmini_mvin(D, d_sp);
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
  gemmini_preload(d_sp, c_sp);
  gemmini_compute_preloaded(a_sp, b_sp);
  gemmini_mvout(C, c_sp);
  gemmini_fence();
  uint64_t t1 = read_cycles();

  printf("PROBE total_cycles cycles=%llu\n", (unsigned long long)(t1 - t0));
  printf("PROBE ctr_load_active  =%u\n", counter_read(0));
  printf("PROBE ctr_exe_active   =%u\n", counter_read(1));
  printf("PROBE ctr_rs_active    =%u\n", counter_read(2));
#endif

  if (!is_equal(GOLD, C)) {
    printf("FAIL: C != GOLD\n");
    printMatrix(C);
    printMatrix(GOLD);
    exit(1);
  }
  printf("PROBE PASS functional_ok=1\n");
  exit(0);
}
