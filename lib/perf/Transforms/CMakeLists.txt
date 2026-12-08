add_mlir_library(MLIRPerfTransforms
  ExpandLoops.cpp

  LINK_LIBS PUBLIC
  MLIRPerfDialect
  MLIRIR
  MLIRSCFDialect
  MLIRArithDialect
)
