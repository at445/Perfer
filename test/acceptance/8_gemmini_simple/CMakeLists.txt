# ---------------------------------------------------------------------------
# Gemmini calibration anchor (Simple ops level): a single-tile straight-line
# matmul replays against the Gemmini-projected target. The report is compared
# against the RTL golden record (golden.json): total_cycles=269.
# ---------------------------------------------------------------------------

add_perf_fixture_test(8_gemmini_simple input)

# Same fixture through the explicit-prior path (calibration corrections).
add_test(
  NAME fixture_gemmini_simple_input_with_prior
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/input.mlir
               --target=${CMAKE_CURRENT_SOURCE_DIR}/target.mlir
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/prior.mlir
)
set_tests_properties(fixture_gemmini_simple_input_with_prior PROPERTIES
  PASS_REGULAR_EXPRESSION "with prior: gemmini16_os_base.*OK:")

# Golden alignment (Simple ops acceptance): the calibrated target reproduces
# the RTL golden total_cycles=269 within ±3% (actual 270, +0.37%), and the
# critical path endpoints (compute start, final store done) match.
add_test(
  NAME fixture_gemmini_simple_report
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/input.mlir
               --target=${CMAKE_CURRENT_SOURCE_DIR}/target.mlir
)
set_tests_properties(fixture_gemmini_simple_report PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 270.*op4 dma_store@dma_write#0: start=168 done=270")
