add_perf_unittest(CostModelTest
  CostModelTest.cpp
)

target_link_libraries(CostModelTest PRIVATE
  MLIRPerfSim
  MLIRPerfDialect
  MLIRParser
  MLIRIR
  MLIRMemRefDialect
  MLIRFuncDialect
)

# Shared file-driven test helpers (test/unit/TestUtils.hpp).
target_include_directories(CostModelTest PRIVATE
  ${CMAKE_SOURCE_DIR}/test/unit
)

# Fixture root: data/ is self-contained (target.mlir, prior.mlir copied
# from the TargetModel fixtures, plus program.mlir).
target_compile_definitions(CostModelTest PRIVATE
  PERF_UNIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
