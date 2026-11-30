// Perfer calibration probe A3: double-buffered 2-tile pipeline (overlap).
//   Two independent 16x16 output tiles; the tile-1 DMA loads are issued right
//   after tile-0's compute without waiting for it, so Gemmini's load and
//   execute controllers overlap DMA(t1) with compute(t0). This is the first
//   anchor that produces real cross-resource overlap/bubbles.
//
//   C[i] = A_i(16x16) * B_i(16x16), i in {0,1}, k=16 single compute per tile.
//
// Mirrors test/acceptance/gemmini_benchmark/a4_doublebuffer/input.mlir exactly.
// Pipelined run only (the overlap IS the point; fencing would serialize it).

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
#error "perfer_probe_a3 is baremetal-only"
#endif

int main() {
  gemmini_flush(0);

  static elem_t A[2][DIM][DIM] row_align(1);
  static elem_t B[2][DIM][DIM] row_align(1);
  static elem_t C[2][DIM][DIM] row_align(1);
  static elem_t GOLD[2][DIM][DIM] row_align(1);

  // A[i] = identity so C[i] = B[i].
  for (int t = 0; t < 2; t++)
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++) {
        A[t][i][j] = (elem_t)(i == j);
        B[t][i][j] = (elem_t)(t + i + j);
        C[t][i][j] = 0;
        GOLD[t][i][j] = (elem_t)(t + i + j);
      }

  // spad layout (16B/row, 16x16 int8 tile = DIM rows): A0 B0 A1 B1 C0 C1.
  uint32_t a_sp[2], b_sp[2], c_sp[2];
  a_sp[0] = 0 * DIM; b_sp[0] = 1 * DIM;
  a_sp[1] = 2 * DIM; b_sp[1] = 3 * DIM;
  c_sp[0] = 4 * DIM; c_sp[1] = 5 * DIM;

  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);

  counter_reset();
  counter_configure(0, LOAD_ACTIVE_CYCLE);
  counter_configure(1, EXE_ACTIVE_CYCLE);
  counter_configure(2, RESERVATION_STATION_ACTIVE_CYCLES);

  uint64_t t0 = read_cycles();
  // Tile 0 data, then tile 0 compute issued, then tile 1 data issued WITHOUT
  // waiting for compute0 — the DMA(t1) overlaps compute(t0) in hardware.
  gemmini_mvin(A[0], a_sp[0]);
  gemmini_mvin(B[0], b_sp[0]);
  gemmini_preload_zeros(c_sp[0]);
  gemmini_compute_preloaded(a_sp[0], b_sp[0]);
  // Tile 1 loads issued while compute(t0) is still draining through the array.
  gemmini_mvin(A[1], a_sp[1]);
  gemmini_mvin(B[1], b_sp[1]);
  gemmini_preload_zeros(c_sp[1]);
  gemmini_compute_preloaded(a_sp[1], b_sp[1]);
  gemmini_mvout(C[0], c_sp[0]);
  gemmini_mvout(C[1], c_sp[1]);
  gemmini_fence();
  uint64_t t1 = read_cycles();

  printf("PROBE total_cycles cycles=%llu\n", (unsigned long long)(t1 - t0));
  printf("PROBE ctr_load_active  =%u\n", counter_read(0));
  printf("PROBE ctr_exe_active   =%u\n", counter_read(1));
  printf("PROBE ctr_rs_active    =%u\n", counter_read(2));

  for (int t = 0; t < 2; t++)
    if (!is_equal(GOLD[t], C[t])) {
      printf("FAIL: C[%d] != GOLD\n", t);
      printMatrix(C[t]);
      printMatrix(GOLD[t]);
      exit(1);
    }
  printf("PROBE PASS functional_ok=1\n");
  exit(0);
}
