add_mlir_library(MLIRPerfSim
  CostModel.cpp
  DependencyGraph.cpp
  ExecutionView.cpp
  JsonConfig.cpp
  PlaybackEngine.cpp
  Report.cpp
  ResourceLedger.cpp
  ScheduleView.cpp
  TargetModel.cpp

  LINK_LIBS PUBLIC
  MLIRPerfDialect
  MLIRIR
)