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

add_test(
  NAME fixture_gemmini_a1_single_tile_with_prior
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/prior.mlir
)
set_tests_properties(fixture_gemmini_a1_single_tile_with_prior PROPERTIES
  PASS_REGULAR_EXPRESSION "with prior: gemmini16_os_base.*OK:")

# Golden alignment: calibrated target reproduces RTL golden 269 (actual 270).
add_test(
  NAME fixture_gemmini_a1_single_tile_report
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_single_tile/input.mlir
               --target=${GEMMINI_TARGET}
)
set_tests_properties(fixture_gemmini_a1_single_tile_report PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 270.*op4 dma_store@dma_write#0: start=168 done=270")

# --- a2_kchain -------------------------------------------------------------
add_test(
  NAME fixture_gemmini_a2_kchain
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a2_kchain/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a2_kchain/prior.mlir
)
# RTL golden 562; calibrated replay = 563 (+0.18%).
set_tests_properties(fixture_gemmini_a2_kchain PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 563")

# --- a3_multitile (base target, no prior) ----------------------------------
add_test(
  NAME fixture_gemmini_a3_multitile
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a3_multitile/input.mlir
               --target=${GEMMINI_TARGET}
)
# RTL golden 596; base-target replay = 592 (-0.67%).
set_tests_properties(fixture_gemmini_a3_multitile PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 592")

# --- a4_doublebuffer -------------------------------------------------------
add_test(
  NAME fixture_gemmini_a4_doublebuffer
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a4_doublebuffer/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a4_doublebuffer/prior.mlir
)
# RTL golden 374; calibrated replay = 374 (0.00%).
set_tests_properties(fixture_gemmini_a4_doublebuffer PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 374")

# --- a5_preload_bias -------------------------------------------------------
# Enabled by the R6 first-use-bias fix: an operand-form array_init whose only
# same-array compute is a downstream consumer is now legal. RTL golden 326;
# calibrated replay (extra_preload=32) = 326 (0.00%).
add_test(
  NAME fixture_gemmini_a5_preload_bias
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a5_preload_bias/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a5_preload_bias/prior.mlir
)
set_tests_properties(fixture_gemmini_a5_preload_bias PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 326")
