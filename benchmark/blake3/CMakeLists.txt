#
# Copyright 2026 René Widera
# SPDX-License-Identifier: ISC
#
cmake_minimum_required(VERSION 3.25)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
project(blake3 LANGUAGES CXX)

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

add_executable(blake3_alpaka "src/main.cpp")
target_include_directories(blake3_alpaka PRIVATE "src")
target_link_libraries(blake3_alpaka PUBLIC alpaka::alpaka)
target_link_libraries(blake3_alpaka PRIVATE Catch2::Catch2WithMain Catch2::Catch2)
alpaka_finalize(blake3_alpaka)
set_target_properties(blake3_alpaka PROPERTIES FOLDER benchmarks/blake3)

add_test(NAME blake3_alpaka_validate COMMAND blake3_alpaka --validate)
