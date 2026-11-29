# ---------------------------------------------------------------------------
# Base acceptance: canonical end-to-end run of the perf pipeline. The
# canonical design point + canonical program must parse, verify, and produce
# the verified module. This is the smoke test every other group builds on.
# ---------------------------------------------------------------------------

add_perf_fixture_test(0_base input)

# Same positive fixture through the explicit-prior path.
add_test(
  NAME fixture_base_input_with_prior
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/input.mlir
               --target=${CMAKE_CURRENT_SOURCE_DIR}/target.mlir
               --prior=${CMAKE_CURRENT_SOURCE_DIR}/prior.mlir
)
set_tests_properties(fixture_base_input_with_prior PROPERTIES
  PASS_REGULAR_EXPRESSION "with prior: systolic_npu_base.*OK:")

# Replay report: the verified program must produce the canonical cycle count
# (la=52, lb=84, compute=150, store=234) surfaced through the report block.
add_test(
  NAME fixture_base_report
  COMMAND perf --input=${CMAKE_CURRENT_SOURCE_DIR}/input.mlir
               --target=${CMAKE_CURRENT_SOURCE_DIR}/target.mlir
)
set_tests_properties(fixture_base_report PROPERTIES
  PASS_REGULAR_EXPRESSION "total_cycles: 234.*op4 dma_store@dma_write#0: start=150 done=234")
