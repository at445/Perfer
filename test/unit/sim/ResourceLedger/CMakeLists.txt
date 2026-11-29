add_perf_unittest(ResourceLedgerTest
  ResourceLedgerTest.cpp
)

target_link_libraries(ResourceLedgerTest PRIVATE
  MLIRPerfSim
)
