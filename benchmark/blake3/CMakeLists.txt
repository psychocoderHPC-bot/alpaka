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
option(
    BLAKE3_PORTABLE_BUILD
    "Disable -march=native so the blake3 benchmark binary is portable across host CPUs"
    OFF
)
option(
    BLAKE3_FORCE_BITCAST_ROTATE
    "Force bitCast byte-shuffle rotates instead of the measured shift selection (testing/measurement)"
    OFF
)
if(BLAKE3_FORCE_BITCAST_ROTATE)
    target_compile_definitions(blake3_alpaka PRIVATE BLAKE3_FORCE_BITCAST_ROTATE=1)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE AND NOT BLAKE3_PORTABLE_BUILD)
    # Match the reference benchmark's native CPU code generation so the portable SIMD path can
    # select the widest vector width supported by the build/run host. Note that -march=native
    # makes the resulting binary host-specific; configure with -DBLAKE3_PORTABLE_BUILD=ON for a
    # portable build.
    target_compile_options(blake3_alpaka PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
    )
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC's default inlining budget outlines the std::simd shuffle constructor when the
    # 16x16 transpose network is fully inlined; raise the limits so it lowers to shuffle ops.
    target_compile_options(blake3_alpaka PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:--param=max-inline-insns-auto=10000>
        $<$<COMPILE_LANGUAGE:CXX>:--param=max-inline-insns-single=100000>
        $<$<COMPILE_LANGUAGE:CXX>:--param=inline-unit-growth=10000>
        $<$<COMPILE_LANGUAGE:CXX>:--param=large-function-growth=10000>
        $<$<COMPILE_LANGUAGE:CXX>:--param=large-function-insns=1000000>
    )
endif()
alpaka_finalize(blake3_alpaka)
set_target_properties(blake3_alpaka PROPERTIES FOLDER benchmarks/blake3)

add_test(NAME blake3_alpaka_validate COMMAND blake3_alpaka --validate)
add_test(NAME blake3_alpaka_validate_simd_packed COMMAND blake3_alpaka --validate-simd)
add_test(
    NAME blake3_alpaka_validate_tree_fused
    COMMAND blake3_alpaka --validate-simd --tree-fuse-height=5
)
# GPU-gated W2 coverage: runs only GPU backends and CTest skips when none executed.
add_test(
    NAME blake3_alpaka_validate_simd_gpu_w2
    COMMAND blake3_alpaka --validate-simd --pack-budget=2 --backend=Gpu
)
add_test(
    NAME blake3_alpaka_validate_simd_w4
    COMMAND blake3_alpaka --validate-simd --pack-budget=4
)
add_test(
    NAME blake3_alpaka_validate_pack_budget_w2
    COMMAND blake3_alpaka --validate --pack-budget=2
)
add_test(
    NAME blake3_alpaka_validate_tree_fused_scalar
    COMMAND blake3_alpaka --validate --tree-fuse-height=5 --force-scalar
)
add_test(
    NAME blake3_alpaka_pack_budget_unsupported
    COMMAND blake3_alpaka --validate --pack-budget=32
)
add_test(
    NAME blake3_alpaka_validate_shared_input_rejected
    COMMAND blake3_alpaka --validate --shared-input
)
add_test(
    NAME blake3_alpaka_validate_simd_pack_budget_1_rejected
    COMMAND blake3_alpaka --validate-simd --pack-budget=1
)
add_test(
    NAME blake3_alpaka_queue_invalid_rejected
    COMMAND blake3_alpaka --validate --queue=bogus
)
add_test(
    NAME blake3_alpaka_benchmark_smoke
    COMMAND blake3_alpaka --message-size=16384 --num-messages=16 --runs=2 --warmup=1 --verify
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_smoke
    COMMAND blake3_alpaka --message-size=16384 --num-messages=16 --runs=2 --warmup=1 --verify --shared-input
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_packed_smoke
    COMMAND blake3_alpaka --message-size=16384 --num-messages=16 --runs=2 --warmup=1 --verify --shared-input --pack-budget=4
)
add_test(
    NAME blake3_alpaka_benchmark_verify_fallback_smoke
    COMMAND blake3_alpaka --message-size=20480 --num-messages=8 --runs=1 --verify
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_verify
    COMMAND blake3_alpaka --message-size=20480 --num-messages=8 --runs=1 --verify --shared-input --pack-budget=4
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_verify_3chunks
    COMMAND blake3_alpaka --message-size=3072 --num-messages=64 --runs=1 --verify --shared-input
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_verify_3chunks_forced_scalar
    COMMAND blake3_alpaka --message-size=3072 --num-messages=64 --runs=1 --verify --shared-input --force-scalar
)
add_test(
    NAME blake3_alpaka_benchmark_shared_input_verify_20chunks_forced_scalar
    COMMAND blake3_alpaka --message-size=20480 --num-messages=8 --runs=1 --verify --shared-input --force-scalar
)
add_test(
    NAME blake3_alpaka_benchmark_blocking_queue_smoke
    COMMAND blake3_alpaka --message-size=16384 --num-messages=16 --runs=2 --warmup=1 --verify --queue=blocking --backend=Cpu
)

set_tests_properties(
    blake3_alpaka_validate
    blake3_alpaka_validate_simd_packed
    blake3_alpaka_validate_tree_fused
    blake3_alpaka_validate_simd_gpu_w2
    blake3_alpaka_validate_simd_w4
    blake3_alpaka_validate_pack_budget_w2
    blake3_alpaka_validate_tree_fused_scalar
    PROPERTIES
        TIMEOUT 300
)
set_tests_properties(
    blake3_alpaka_validate_simd_packed
    blake3_alpaka_validate_tree_fused
    blake3_alpaka_validate_simd_gpu_w2
    blake3_alpaka_validate_simd_w4
    PROPERTIES SKIP_RETURN_CODE 77
)
set_tests_properties(
    blake3_alpaka_validate_simd_gpu_w2
    PROPERTIES SKIP_REGULAR_EXPRESSION "Executed backends \\(0\\)|validation ran zero cases"
)
set_tests_properties(
    blake3_alpaka_pack_budget_unsupported
    blake3_alpaka_validate_shared_input_rejected
    blake3_alpaka_validate_simd_pack_budget_1_rejected
    blake3_alpaka_queue_invalid_rejected
    PROPERTIES
        WILL_FAIL TRUE
        TIMEOUT 30
        FAIL_REGULAR_EXPRESSION "terminate called|Uncaught exception|what\\(\\)"
)
set_tests_properties(
    blake3_alpaka_benchmark_smoke
    blake3_alpaka_benchmark_shared_input_smoke
    blake3_alpaka_benchmark_shared_input_packed_smoke
    blake3_alpaka_benchmark_verify_fallback_smoke
    blake3_alpaka_benchmark_shared_input_verify
    blake3_alpaka_benchmark_shared_input_verify_3chunks
    blake3_alpaka_benchmark_shared_input_verify_3chunks_forced_scalar
    blake3_alpaka_benchmark_shared_input_verify_20chunks_forced_scalar
    blake3_alpaka_benchmark_blocking_queue_smoke
    PROPERTIES TIMEOUT 120
)
