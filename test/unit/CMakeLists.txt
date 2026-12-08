# googletest is fetched by the project itself (top-level CMake), NOT taken
# from LLVM's build tree: `llvm_gtest` is an internal build-tree-only target
# and is absent from an installed LLVM, which is what CI consumes.
# `add_perf_unittest` is defined in test/CMakeLists.txt (shared with the
# acceptance tree).

add_subdirectory(analysis)
add_subdirectory(sim)
add_subdirectory(transforms)
