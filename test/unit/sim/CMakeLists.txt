# sim UTs are split by concern:
#   TargetModel/  TargetModel construction + dump (fixture-driven)
#   OpView/       op-level views (ExecutionView / DependencyGraph / ScheduleView)
#   CostModel/    per-op timing quotes (DmaCostModel / SystolicOsCostModel)
#   ResourceLedger/ occupancy ledgers (FifoLedger / PriorityLedger)
add_subdirectory(TargetModel)
add_subdirectory(OpView)
add_subdirectory(CostModel)
add_subdirectory(ResourceLedger)
