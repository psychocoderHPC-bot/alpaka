#
# Copyright 2026 René Widera
# SPDX-License-Identifier: ISC
#
cmake_minimum_required(VERSION 3.25)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
project(blake3 LANGUAGES CXX)

enable_testing()

if(NOT TARGET alpaka::alpaka)
    option(alpaka_USE_SOURCE_TREE "Use alpaka's source tree instead of an alpaka installation" OFF)
    if(alpaka_USE_SOURCE_TREE)
        # Don't build the benchmarks recursively
        set(alpaka_BUILD_BENCHMARKS OFF)
        add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../.." "${CMAKE_BINARY_DIR}/alpaka")
    else()
        find_package(alpaka REQUIRED)
    endif()
endif()

# The benchmark uses a plain main() and does not depend on Catch2, so standalone in-tree
# configure also works without alpaka_install_catch2() in a parent scope.
add_executable(blake3_alpaka "src/main.cpp")
target_include_directories(blake3_alpaka PRIVATE "src")
target_link_libraries(blake3_alpaka PUBLIC alpaka::alpaka)
alpaka_finalize(blake3_alpaka)
set_target_properties(blake3_alpaka PROPERTIES FOLDER benchmarks/blake3)

add_test(NAME blake3_alpaka_validate COMMAND blake3_alpaka --validate)
add_test(NAME blake3_alpaka_validate_simd_packed COMMAND blake3_alpaka --validate-simd)
add_test(
    NAME blake3_alpaka_benchmark_smoke
    COMMAND blake3_alpaka --message-size=16384 --num-messages=16 --runs=2 --warmup=1 --verify
)
