/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/onHost/algo/internal/transformHeuristic.hpp>

#include <catch2/catch_test_macros.hpp>

using namespace alpaka;

namespace heuristic = alpaka::onHost::internal;

// This target is compiled with -DALPAKA_TRANSFORM_FRAME_FACTOR=7 by test/CMakeLists.txt.
TEST_CASE("ALPAKA_TRANSFORM_FRAME_FACTOR macro sets cpu and gpu factor", "[transform][heuristic][macro]")
{
#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    SKIP("compile this target with -DALPAKA_TRANSFORM_FRAME_FACTOR=7");
#else
    STATIC_REQUIRE(ALPAKA_TRANSFORM_FRAME_FACTOR == 7);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(32u) == 7u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(32u) == 7u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(64u) == 7u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(32u) == 7u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::AmdGpu>(32u) == 7u);

    CHECK(heuristic::transformFrameFactor<deviceKind::Cpu>(32u) == 7u);
    CHECK(heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(32u) == 7u);
#endif
}
