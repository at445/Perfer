// Perfer calibration probe A2: multi-tile straight-line matmul (bank pressure).
//   out[32x32] = A[32x16] * B[16x32] as 4 independent 16x16 output tiles:
//     C[i][j] = A_i(16x16) * B_j(16x16),  i,j in {0,1}, k=16 single compute.
//   Each tile is ONE compute_preloaded (no K-chain), so the fenced variant
//   stays functionally valid. Four tiles share the 4-bank scratchpad
//   (low interleave: bank = row % 4), so concurrent DMA fills and array reads
//   contend for bank ports — cross-resource pressure a single tile never has.
//
// Mirrors test/acceptance/gemmini_benchmark/a3_multitile/input.mlir exactly.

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
#error "perfer_probe_a2 is baremetal-only"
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

  static elem_t A[2][DIM][DIM] row_align(1);   // A row-blocks A0, A1 (16x16)
  static elem_t B[2][DIM][DIM] row_align(1);   // B col-blocks B0, B1 (16x16)
  static elem_t C[2][2][DIM][DIM] row_align(1);
  static elem_t GOLD[2][2][DIM][DIM] row_align(1);

  // A[i] = identity so C[i][j] = B[j].
  for (int rb = 0; rb < 2; rb++)
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++)
        A[rb][i][j] = (elem_t)(i == j);
  // B[cb][i][j] = cb + i + j.
  for (int cb = 0; cb < 2; cb++)
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++)
        B[cb][i][j] = (elem_t)(cb + i + j);
  for (int rb = 0; rb < 2; rb++)
    for (int cb = 0; cb < 2; cb++)
      for (size_t i = 0; i < DIM; i++)
        for (size_t j = 0; j < DIM; j++) {
          C[rb][cb][i][j] = 0;
          GOLD[rb][cb][i][j] = (elem_t)(cb + i + j);  // = B[cb], independent of rb
        }

  // spad layout (row-addressed, 16B/row; each 16x16 int8 tile = DIM rows):
  // A0 A1 B0 B1 at rows [0,4*DIM), C00 C01 C10 C11 at rows [4*DIM,8*DIM).
  uint32_t a_sp[2], b_sp[2], c_sp[2][2];
  int t = 0;
  for (int rb = 0; rb < 2; rb++) a_sp[rb] = (t++) * DIM;
  for (int cb = 0; cb < 2; cb++) b_sp[cb] = (t++) * DIM;
  for (int rb = 0; rb < 2; rb++) for (int cb = 0; cb < 2; cb++) c_sp[rb][cb] = (t++) * DIM;

  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);

#ifdef FENCED
  for (int rb = 0; rb < 2; rb++) STAMP("mvin_A", gemmini_mvin(A[rb], a_sp[rb]));
  for (int cb = 0; cb < 2; cb++) STAMP("mvin_B", gemmini_mvin(B[cb], b_sp[cb]));
  for (int rb = 0; rb < 2; rb++) for (int cb = 0; cb < 2; cb++) {
    STAMP("preload", gemmini_preload_zeros(c_sp[rb][cb]));
    STAMP("compute", gemmini_compute_preloaded(a_sp[rb], b_sp[cb]));
    STAMP("mvout",   gemmini_mvout(C[rb][cb], c_sp[rb][cb]));
  }
  gemmini_fence();
#else
  counter_reset();
  counter_configure(0, LOAD_ACTIVE_CYCLE);
  counter_configure(1, EXE_ACTIVE_CYCLE);
  counter_configure(2, RESERVATION_STATION_ACTIVE_CYCLES);

  uint64_t t0 = read_cycles();
  for (int rb = 0; rb < 2; rb++) gemmini_mvin(A[rb], a_sp[rb]);
  for (int cb = 0; cb < 2; cb++) gemmini_mvin(B[cb], b_sp[cb]);
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
  for (int rb = 0; rb < 2; rb++) for (int cb = 0; cb < 2; cb++) {
    gemmini_preload_zeros(c_sp[rb][cb]);
    gemmini_compute_preloaded(a_sp[rb], b_sp[cb]);
    gemmini_mvout(C[rb][cb], c_sp[rb][cb]);
  }
  gemmini_fence();
  uint64_t t1 = read_cycles();

  printf("PROBE total_cycles cycles=%llu\n", (unsigned long long)(t1 - t0));
  printf("PROBE ctr_load_active  =%u\n", counter_read(0));
  printf("PROBE ctr_exe_active   =%u\n", counter_read(1));
  printf("PROBE ctr_rs_active    =%u\n", counter_read(2));
#endif

  for (int rb = 0; rb < 2; rb++) for (int cb = 0; cb < 2; cb++)
    if (!is_equal(GOLD[rb][cb], C[rb][cb])) {
      printf("FAIL: C[%d][%d] != GOLD\n", rb, cb);
      printMatrix(C[rb][cb]);
      printMatrix(GOLD[rb][cb]);
      exit(1);
    }
  printf("PROBE PASS functional_ok=1\n");
  exit(0);
}
