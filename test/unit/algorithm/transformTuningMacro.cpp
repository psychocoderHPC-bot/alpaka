/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/onHost/algo/internal/transformHeuristic.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

namespace heuristic = alpaka::onHost::internal;

// This target is compiled with -DALPAKA_TRANSFORM_TUNING by test/CMakeLists.txt. The two helpers below are
// otherwise compiled out, so this file is the only place their environment parsing is covered.
TEST_CASE("transformEnvUint64 parses the override value", "[transform][heuristic][tuning][macro]")
{
#if !defined(ALPAKA_TRANSFORM_TUNING)
    SKIP("compile this target with -DALPAKA_TRANSFORM_TUNING");
#else
    // Unset variable: no override.
    unsetenv("ALPAKA_TUNE_TEST_VALUE");
    CHECK_FALSE(heuristic::transformEnvUint64("ALPAKA_TUNE_TEST_VALUE").has_value());

    // Empty variable: no override.
    setenv("ALPAKA_TUNE_TEST_VALUE", "", 1);
    CHECK_FALSE(heuristic::transformEnvUint64("ALPAKA_TUNE_TEST_VALUE").has_value());

    // A valid value is parsed as an unsigned integer.
    setenv("ALPAKA_TUNE_TEST_VALUE", "1234", 1);
    auto const parsed = heuristic::transformEnvUint64("ALPAKA_TUNE_TEST_VALUE");
    REQUIRE(parsed.has_value());
    CHECK(*parsed == 1234u);

    // A value with a non-numeric prefix still parses the leading digits (strtoull behaviour).
    setenv("ALPAKA_TUNE_TEST_VALUE", "42abc", 1);
    auto const partial = heuristic::transformEnvUint64("ALPAKA_TUNE_TEST_VALUE");
    REQUIRE(partial.has_value());
    CHECK(*partial == 42u);

    // No digits at all: no override, rather than a bogus zero.
    setenv("ALPAKA_TUNE_TEST_VALUE", "abc", 1);
    CHECK_FALSE(heuristic::transformEnvUint64("ALPAKA_TUNE_TEST_VALUE").has_value());

    unsetenv("ALPAKA_TUNE_TEST_VALUE");
#endif
}

TEST_CASE("readTransformTuning reads the experiment overrides", "[transform][heuristic][tuning][macro]")
{
#if !defined(ALPAKA_TRANSFORM_TUNING)
    SKIP("compile this target with -DALPAKA_TRANSFORM_TUNING");
#else
    char const* const names[] = {
        "ALPAKA_TRANSFORM_FORCE_WIDTH",
        "ALPAKA_TRANSFORM_FORCE_PIPES",
        "ALPAKA_TRANSFORM_FRAME_FACTOR",
        "ALPAKA_TRANSFORM_SCHEDULE_FACTOR",
    };

    // Clear the environment: no override is set.
    for(char const* name : names)
        unsetenv(name);
    auto const clear = heuristic::readTransformTuning();
    CHECK_FALSE(clear.forceWidth.has_value());
    CHECK_FALSE(clear.forcePipes.has_value());
    CHECK_FALSE(clear.frameFactor.has_value());
    CHECK_FALSE(clear.scheduleFactor.has_value());

    // Only the variables that are set are populated; the rest stay empty.
    setenv("ALPAKA_TRANSFORM_FORCE_WIDTH", "4", 1);
    setenv("ALPAKA_TRANSFORM_FORCE_PIPES", "2", 1);
    auto const two = heuristic::readTransformTuning();
    REQUIRE(two.forceWidth.has_value());
    REQUIRE(two.forcePipes.has_value());
    CHECK(*two.forceWidth == 4u);
    CHECK(*two.forcePipes == 2u);
    CHECK_FALSE(two.frameFactor.has_value());
    CHECK_FALSE(two.scheduleFactor.has_value());

    // Set every override: all four fields carry the parsed value.
    setenv("ALPAKA_TRANSFORM_FRAME_FACTOR", "16", 1);
    setenv("ALPAKA_TRANSFORM_SCHEDULE_FACTOR", "32", 1);
    auto const all = heuristic::readTransformTuning();
    REQUIRE(all.forceWidth.has_value());
    REQUIRE(all.forcePipes.has_value());
    REQUIRE(all.frameFactor.has_value());
    REQUIRE(all.scheduleFactor.has_value());
    CHECK(*all.forceWidth == 4u);
    CHECK(*all.forcePipes == 2u);
    CHECK(*all.frameFactor == 16u);
    CHECK(*all.scheduleFactor == 32u);

    for(char const* name : names)
        unsetenv(name);
#endif
}
