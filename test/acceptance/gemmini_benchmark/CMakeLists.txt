# ---------------------------------------------------------------------------
# Gemmini calibration anchors (Simple ops level) + aggregated benchmark.
#
# All cases share one hardware target (a1_single_tile/target.mlir) and replay
# a hand-unrolled Perf IR against an RTL golden record committed per case.
# run_benchmark.sh aggregates them into BENCHMARK.md (not a ctest).
#
#   a1_single_tile/     single-tile calibration anchor (+ shared HW target)
#   a2_kchain/          K-accumulation chain
#   a3_multitile/       multi-tile bank pressure
#   a4_doublebuffer/    double-buffered overlap
#   a5_preload_bias/    preload-with-bias (blocked by an R6 gap; negative test)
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

# Golden alignment: base target reproduces RTL golden 269 within ±5%.
add_test(
  NAME fixture_gemmini_a1_single_tile_report
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a1_single_tile_report PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 258.*op3 dma_store@dma_write#0: start=156 done=258")

# --- a2_kchain -------------------------------------------------------------
# addr_setup_cycles = 38 in the shared target models the RTL preload
# instruction's array-address-controller occupancy on continue slices.
add_test(
  NAME fixture_gemmini_a2_kchain
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a2_kchain/input.mlir
               --target=${GEMMINI_TARGET}
)
# RTL golden 562; replay = 561 (-0.18%).
set_tests_properties(fixture_gemmini_a2_kchain PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 561")

# --- a3_multitile (base target, no prior) ----------------------------------
add_test(
  NAME fixture_gemmini_a3_multitile
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a3_multitile/input.mlir
               --target=${GEMMINI_TARGET}
)
# RTL golden 596; base-target replay = 596 (0.00%).
set_tests_properties(fixture_gemmini_a3_multitile PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 596")

# --- a4_doublebuffer -------------------------------------------------------
add_test(
  NAME fixture_gemmini_a4_doublebuffer
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a4_doublebuffer/input.mlir
               --target=${GEMMINI_TARGET}
)
# RTL golden 374; replay = 360 (-3.74%).
set_tests_properties(fixture_gemmini_a4_doublebuffer PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 360")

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
  PASS_REGULAR_EXPRESSION "total_cycles: 318")
