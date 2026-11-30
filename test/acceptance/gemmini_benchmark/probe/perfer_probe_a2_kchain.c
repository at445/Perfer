// Perfer calibration probe A1: K-accumulation chain, single output tile.
//   out[16x16] = A[16x64] * B[64x16], computed as 4 k-slices of k=16:
//     preload_zeros(C)
//     C += A0·B0 ; C += A1·B1 ; C += A2·B2 ; C += A3·B3   (compute_accumulated)
//   This exercises the accumulate path (PE state carried across compute ops)
//   that Perfer's R6 array-state rule and compute cost model must reproduce.
//
// Mirrors test/acceptance/gemmini_benchmark/a2_kchain/input.mlir exactly.
// Two build modes (see perfer_probe.c): FENCED isolates each instruction;
// default runs the free pipeline and reads total cycles + counter CSRs.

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
#error "perfer_probe_a1 is baremetal-only"
#endif

#define KSLICE 4  // k=64 = 4 slices of k=16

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

  static elem_t A[KSLICE][DIM][DIM] row_align(1);  // 4 k-slices of A (16x16 each)
  static elem_t B[KSLICE][DIM][DIM] row_align(1);
  static elem_t C[DIM][DIM] row_align(1);
  static elem_t GOLD[DIM][DIM] row_align(1);

  // A[i][j] = (i==j) for every slice (identity) so GOLD = B0+B1+B2+B3.
  for (int s = 0; s < KSLICE; s++)
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++) {
        A[s][i][j] = (elem_t)(i == j);
        B[s][i][j] = (elem_t)(s + i + j);
      }
  for (size_t i = 0; i < DIM; i++)
    for (size_t j = 0; j < DIM; j++) {
      C[i][j] = 0;
      GOLD[i][j] = (elem_t)(4*i + 4*j + 0 + 1 + 2 + 3);  // sum of B slices
    }

  // Scratchpad layout (row-addressed, one 16B row per addr): each 16x16 int8
  // tile occupies DIM rows. A slices at [0..4*DIM), B slices at [4*DIM..8*DIM),
  // and the output tile C follows at [8*DIM..9*DIM). preload_zeros(C) sets the
  // output address once; the 4 compute_accumulated ops all accumulate into it
  // (Gemmini writes OS results to the preload-specified address, spad here).
  uint32_t A_sp = 0;
  uint32_t B_sp = KSLICE * DIM;
  uint32_t C_sp = 2 * KSLICE * DIM;

  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);

#ifdef FENCED
  STAMP("mvin_A0",  gemmini_mvin(A[0], A_sp + 0 * DIM));
  STAMP("mvin_A1",  gemmini_mvin(A[1], A_sp + 1 * DIM));
  STAMP("mvin_A2",  gemmini_mvin(A[2], A_sp + 2 * DIM));
  STAMP("mvin_A3",  gemmini_mvin(A[3], A_sp + 3 * DIM));
  STAMP("mvin_B0",  gemmini_mvin(B[0], B_sp + 0 * DIM));
  // K-chain (gemmini.h tiled pattern): every slice preloads, but intermediate
  // slices target GARBAGE_ADDR so the partial sum stays in the PEs; only the
  // last slice targets C_sp to write the accumulated result back. Slice 0 uses
  // compute_preloaded (seeds the PEs), the rest compute_accumulated.
  STAMP("preload_0", gemmini_preload_zeros(GARBAGE_ADDR));
  STAMP("cp_0",      gemmini_compute_preloaded(A_sp + 0 * DIM, B_sp + 0 * DIM));
  STAMP("preload_1", gemmini_preload_zeros(GARBAGE_ADDR));
  STAMP("acc_1",     gemmini_compute_accumulated(A_sp + 1 * DIM, B_sp + 1 * DIM));
  STAMP("preload_2", gemmini_preload_zeros(GARBAGE_ADDR));
  STAMP("acc_2",     gemmini_compute_accumulated(A_sp + 2 * DIM, B_sp + 2 * DIM));
  STAMP("preload_3", gemmini_preload_zeros(C_sp));
  STAMP("acc_3",     gemmini_compute_accumulated(A_sp + 3 * DIM, B_sp + 3 * DIM));
  STAMP("mvout_C",   gemmini_mvout(C, C_sp));
  gemmini_fence();
#else
  counter_reset();
  counter_configure(0, LOAD_ACTIVE_CYCLE);
  counter_configure(1, EXE_ACTIVE_CYCLE);
  counter_configure(2, RESERVATION_STATION_ACTIVE_CYCLES);

  uint64_t t0 = read_cycles();
  for (int s = 0; s < KSLICE; s++) gemmini_mvin(A[s], A_sp + s * DIM);
  for (int s = 0; s < KSLICE; s++) gemmini_mvin(B[s], B_sp + s * DIM);
  gemmini_config_ex(OUTPUT_STATIONARY, NO_ACTIVATION, 0);
  gemmini_preload_zeros(GARBAGE_ADDR);
  gemmini_compute_preloaded(A_sp + 0 * DIM, B_sp + 0 * DIM);
  for (int s = 1; s < KSLICE - 1; s++) {
    gemmini_preload_zeros(GARBAGE_ADDR);
    gemmini_compute_accumulated(A_sp + s * DIM, B_sp + s * DIM);
  }
  gemmini_preload_zeros(C_sp);  // last slice writes the accumulated sum back
  gemmini_compute_accumulated(A_sp + (KSLICE - 1) * DIM, B_sp + (KSLICE - 1) * DIM);
  gemmini_mvout(C, C_sp);
  gemmini_fence();
  uint64_t t1 = read_cycles();

  printf("PROBE total_cycles cycles=%llu\n", (unsigned long long)(t1 - t0));
  printf("PROBE ctr_load_active  =%u\n", counter_read(0));
  printf("PROBE ctr_exe_active   =%u\n", counter_read(1));
  printf("PROBE ctr_rs_active    =%u\n", counter_read(2));
#endif

  if (!is_equal(GOLD, C)) {
    printf("FAIL: C != GOLD (functional mismatch)\n");
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++)
        if (C[i][j] != GOLD[i][j]) {
          printf("first mismatch at [%u][%u]: C=%d GOLD=%d\n",
                 (unsigned)i, (unsigned)j, (int)C[i][j], (int)GOLD[i][j]);
          goto done;
        }
  done:
    printf("C[0][0..7]=   %d %d %d %d %d %d %d %d\n", (int)C[0][0], (int)C[0][1], (int)C[0][2], (int)C[0][3], (int)C[0][4], (int)C[0][5], (int)C[0][6], (int)C[0][7]);
    printf("GOLD[0][0..7]=%d %d %d %d %d %d %d %d\n", (int)GOLD[0][0], (int)GOLD[0][1], (int)GOLD[0][2], (int)GOLD[0][3], (int)GOLD[0][4], (int)GOLD[0][5], (int)GOLD[0][6], (int)GOLD[0][7]);
    printf("B0[0][0..7]=  %d %d %d %d %d %d %d %d\n", (int)B[0][0][0], (int)B[0][0][1], (int)B[0][0][2], (int)B[0][0][3], (int)B[0][0][4], (int)B[0][0][5], (int)B[0][0][6], (int)B[0][0][7]);
    printf("B1[0][0..7]=  %d %d %d %d %d %d %d %d\n", (int)B[1][0][0], (int)B[1][0][1], (int)B[1][0][2], (int)B[1][0][3], (int)B[1][0][4], (int)B[1][0][5], (int)B[1][0][6], (int)B[1][0][7]);
    exit(1);
  }
  printf("PROBE PASS functional_ok=1\n");
  exit(0);
}
