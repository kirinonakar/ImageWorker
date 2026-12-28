# GGML enables ASM in project(). Use the assembler supplied by vcvars64.
if(POLICY CMP0194)
    cmake_policy(SET CMP0194 NEW)
endif()

# Probe optional dependencies quietly before GGML sets its default options.
find_program(GGML_CCACHE_FOUND ccache)
find_program(GGML_SCCACHE_FOUND sccache)
if(NOT GGML_CCACHE_FOUND AND NOT GGML_SCCACHE_FOUND)
    set(GGML_CCACHE OFF)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(NCCL QUIET)
if(NOT NCCL_FOUND)
    set(GGML_CUDA_NCCL OFF)
endif()
