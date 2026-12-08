add_perf_unittest(CostModelBaseTest
  CostModelBaseTest.cpp
)

add_perf_unittest(CostModelDmaTest
  CostModelDmaTest.cpp
)

add_perf_unittest(CostModelMatmulTest
  CostModelMatmulTest.cpp
)

foreach(test CostModelBaseTest CostModelDmaTest CostModelMatmulTest)
  target_link_libraries(${test} PRIVATE
    MLIRPerfSim
    MLIRPerfDialect
    MLIRParser
    MLIRIR
    MLIRMemRefDialect
    MLIRFuncDialect
  )

  # Shared file-driven test helpers (test/unit/TestUtils.hpp) plus the
  # CostModel fixture header.
  target_include_directories(${test} PRIVATE
    ${CMAKE_SOURCE_DIR}/test/unit
    ${CMAKE_CURRENT_SOURCE_DIR}
  )

  # Fixture root: data/ holds only target.mlir; the prior is built inline
  # (zero calibration base, overridden per test via buildTargetWithCalib).
  target_compile_definitions(${test} PRIVATE
    PERF_UNIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
  )
endforeach()
