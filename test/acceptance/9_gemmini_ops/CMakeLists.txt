# ---------------------------------------------------------------------------
# Gemmini extended ops anchors (Simple ops level, beyond the single tile).
# Each subdirectory is one workload shape replayed against RTL golden truth.
# All use the shared Gemmini target from 8_gemmini_simple (same hardware) and
# a per-case prior carrying the calibration for that shape.
# ---------------------------------------------------------------------------

set(GEMMINI_TARGET ${CMAKE_SOURCE_DIR}/test/acceptance/8_gemmini_simple/target.mlir)

# A1: K-accumulation chain (4 k-slices), fully unrolled.
add_test(
  NAME fixture_gemmini_ops_a1_kchain
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a1_kchain/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a1_kchain/prior.mlir
)
# RTL golden total_cycles=562; calibrated replay = 563 (+0.18%).
set_tests_properties(fixture_gemmini_ops_a1_kchain PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 563")

# A2: multi-tile (4 output tiles), bank pressure, base target (no prior).
add_test(
  NAME fixture_gemmini_ops_a2_multitile
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a2_multitile/input.mlir
               --target=${GEMMINI_TARGET}
)
# RTL golden total_cycles=596; base-target replay = 592 (-0.67%).
set_tests_properties(fixture_gemmini_ops_a2_multitile PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 592")

# A3: double-buffered 2-tile pipeline (overlap), with prior.
add_test(
  NAME fixture_gemmini_ops_a3_doublebuffer
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/a3_doublebuffer/input.mlir
               --target=${GEMMINI_TARGET}
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/a3_doublebuffer/prior.mlir
)
# RTL golden total_cycles=374; calibrated replay = 374 (0.00%).
set_tests_properties(fixture_gemmini_ops_a3_doublebuffer PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 374")
