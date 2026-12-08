add_perf_unittest(ExpandLoopsTest
  ExpandLoopsTest.cpp
)

target_link_libraries(ExpandLoopsTest PRIVATE
  MLIRPerfTransforms
  MLIRPerfDialect
  MLIRParser
  MLIRIR
  MLIRMemRefDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRArithDialect
)

# Shared file-driven test helpers (test/unit/TestUtils.hpp).
target_include_directories(ExpandLoopsTest PRIVATE
  ${CMAKE_SOURCE_DIR}/test/unit
)

# Fixture root: data/<feature>/input/program.mlir.
target_compile_definitions(ExpandLoopsTest PRIVATE
  PERF_UNIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
