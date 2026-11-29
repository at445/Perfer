# sim UTs are split by concern:
#   TargetModel/  TargetModel construction + dump (fixture-driven)
#   OpView/       op-level views (ExecutionView / DependencyGraph / ScheduleView)
#   CostModel/    per-op timing quotes (DmaCostModel / SystolicOsCostModel)
add_subdirectory(TargetModel)
add_subdirectory(OpView)
add_subdirectory(CostModel)
