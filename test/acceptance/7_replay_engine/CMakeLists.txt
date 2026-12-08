# ---------------------------------------------------------------------------
# Replay engine acceptance: the PlaybackEngine's timing semantics, from the
# simplest fifo queueing up to a full MLIR-program replay. These are gtest
# (not perf-tool fixtures) because they assert exact cycle numbers — start/
# done/occupancy/stall attribution — which a PASS_REGULAR_EXPRESSION cannot
# express.
#
# Ordering is by difficulty:
#   0_fifo_queue            fifo queueing, uncontended fast-forward, gating
#   1_preemption            cycle-by-cycle priority preemption
#   2_declaration_invariant window never rolls back below declaration instant
#   3_actual_start          queue wait is not occupancy
#   4_occupancy_fidelity    preemption fragments occupancy, no over-count
#   5_array_init            BlockFollow stretching + zero-fill
#   6_deadlock              R3-violation backstop
#   7_end_to_end            real MLIR program replay
#   8_phase_chaining        phase-chain machinery (white-box)
#   9_timeline              fast-forward / ReqActive / awaitNextEvent (white-box)
#   10_arbitration_order    declaration order + role tie-breaks (white-box)
#   11_dma_outstanding      max_outstanding slots + Reader/Writer stream split
#
# The spec tests (0..6, 8..11) build hand-written PlaybackSpecs; the
# end-to-end test (7) drives the MLIR path with data/{target,prior,program}.mlir.
# ---------------------------------------------------------------------------

add_perf_unittest(ReplayFifoQueue 0_fifo_queue/FifoQueueTest.cpp)
add_perf_unittest(ReplayPreemption 1_preemption/PreemptionTest.cpp)
add_perf_unittest(ReplayDeclaration 2_declaration_invariant/DeclarationTest.cpp)
add_perf_unittest(ReplayActualStart 3_actual_start/ActualStartTest.cpp)
add_perf_unittest(ReplayOccupancy 4_occupancy_fidelity/OccupancyTest.cpp)
add_perf_unittest(ReplayArrayInit 5_array_init/ArrayInitTest.cpp)
add_perf_unittest(ReplayDeadlock 6_deadlock/DeadlockTest.cpp)
add_perf_unittest(ReplayPhaseChaining 8_phase_chaining/PhaseChainingTest.cpp)
add_perf_unittest(ReplayTimeline 9_timeline/TimelineTest.cpp)
add_perf_unittest(ReplayArbitrationOrder 10_arbitration_order/ArbitrationOrderTest.cpp)
add_perf_unittest(ReplayDmaOutstanding 11_dma_outstanding/DmaOutstandingTest.cpp)
add_perf_unittest(ReplayWarRelease 12_war_release/WarReleaseTest.cpp)

# End-to-end needs the MLIR front-end and the shared test helpers.
add_perf_unittest(ReplayEndToEnd 7_end_to_end/EndToEndTest.cpp)
target_link_libraries(ReplayEndToEnd PRIVATE
  MLIRPerfSim
  MLIRPerfDialect
  MLIRParser
  MLIRIR
  MLIRMemRefDialect
  MLIRFuncDialect
)
target_include_directories(ReplayEndToEnd PRIVATE ${CMAKE_SOURCE_DIR}/test/unit)
target_compile_definitions(ReplayEndToEnd PRIVATE
  PERF_UNIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)

# All replay tests link MLIRPerfSim and see the shared spec helpers.
foreach(t
    ReplayFifoQueue ReplayPreemption ReplayDeclaration ReplayActualStart
    ReplayOccupancy ReplayArrayInit ReplayDeadlock ReplayEndToEnd
    ReplayPhaseChaining ReplayTimeline ReplayArbitrationOrder
    ReplayDmaOutstanding ReplayWarRelease)
  target_link_libraries(${t} PRIVATE MLIRPerfSim)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
