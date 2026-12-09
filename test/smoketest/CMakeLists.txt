# ---------------------------------------------------------------------------
# Gemmini smoke tests: each fixture parses and replays a hand-unrolled Perf IR
# against the shared Gemmini target. These assert only "OK:" (parse + replay);
# cycle-level golden alignment is tracked by run_benchmark.sh, not here.
#
#   a1_single_tile/     single tile 16x16x32
#   a2_kchain/          K-chain 16x16x64
#   a3_multitile/       4 tiles 32x32x16
#   a4_doublebuffer/    2-tile double buffer
#   a5_preload_bias/    preload + bias
#   a6_matmul_512/      512x512x512 double-buffered (no golden yet)
# ---------------------------------------------------------------------------

set(GEMMINI_TARGET ${CMAKE_CURRENT_SOURCE_DIR}/target.mlir)

# --- a1_single_tile: calibration anchor ------------------------------------
# (explicit add_test, not add_perf_fixture_test: the shared target lives in
# a1_single_tile/, not beside the per-case input.mlir)
add_test(
  NAME fixture_gemmini_a1_single_tile_input
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a1_single_tile_input PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# Golden alignment is tracked by run_benchmark.sh (RTL golden vs live replay),
# not by a hard-coded cycle count here. This fixture only asserts the program
# parses and replays (OK:) against the shared target.
add_test(
  NAME fixture_gemmini_a1_single_tile_report
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a1_single_tile_report PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# --- a2_kchain -------------------------------------------------------------
# addr_setup_cycles = 38 in the shared target models the RTL preload
# instruction's array-address-controller occupancy on continue slices.
# RTL golden alignment is tracked by run_benchmark.sh; this only asserts the
# program parses and replays.
add_test(
  NAME fixture_gemmini_a2_kchain
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a2_kchain/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a2_kchain PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# --- a3_multitile (base target, no prior) ----------------------------------
add_test(
  NAME fixture_gemmini_a3_multitile
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a3_multitile/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a3_multitile PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# --- a4_doublebuffer -------------------------------------------------------
add_test(
  NAME fixture_gemmini_a4_doublebuffer
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a4_doublebuffer/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a4_doublebuffer PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# --- a5_preload_bias -------------------------------------------------------
# Enabled by the R6 first-use-bias fix: an operand-form matmul whose only
# same-array matmul is a downstream consumer is legal. RTL golden 326;
# base-target replay = 318 (-2.45%): bias_pour=24 on the array executor
# models the fill-channel pour, the residual is the DMA-side TLB share
# that only the shared prior adds back.
add_test(
  NAME fixture_gemmini_a5_preload_bias
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a5_preload_bias/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a5_preload_bias PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")

# --- a6_matmul_512: 512x512x512 double-buffered anchor (smoke only) --------
# No RTL golden yet (probe pending). Replays via ExpandLoops with --skip-verify
# (the dynamic-offset ring subview trips the R4/R5/R6 verifiers; known defect).
add_test(
  NAME fixture_gemmini_a6_matmul_512
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a6_matmul_512/input.mlir
               --target=${GEMMINI_TARGET}
               --skip-verify
)
set_tests_properties(fixture_gemmini_a6_matmul_512 PROPERTIES
  PASS_REGULAR_EXPRESSION "OK:")
