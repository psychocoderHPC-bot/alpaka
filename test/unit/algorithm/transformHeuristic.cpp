/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/onHost/algo/internal/transformHeuristic.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using namespace alpaka;

namespace
{
    using Vec1u = Vec<uint32_t, 1>;
    using Vec2u = Vec<uint32_t, 2>;
    using Vec3u = Vec<uint32_t, 3>;
    using Vec1u64 = Vec<uint64_t, 1>;
    using Vec2u64 = Vec<uint64_t, 2>;
    using Vec3u64 = Vec<uint64_t, 3>;

    namespace heuristic = alpaka::onHost::internal;

    template<typename T_ExtentVec>
    auto planFor(
        T_ExtentVec const& extentMd,
        uint32_t fullSimdWidth,
        uint32_t typeSize,
        uint32_t warpSize,
        uint32_t multiProcessorCount,
        uint32_t maxThreadsPerBlock,
        uint64_t frameFactor,
        uint32_t availablePipelines,
        heuristic::TransformTuning const& tuning = {},
        uint64_t scheduleFrameFactor = 0u,
        uint32_t maxSimdWidth = 0u,
        uint32_t preferredElementsPerThread = 0u,
        uint64_t minPreferredFrames = 0u,
        uint32_t fallbackElementsPerThread = 0u,
        uint64_t fallbackMinFrames = 0u)
    {
        return heuristic::makeTransformPlan(
            extentMd,
            fullSimdWidth,
            typeSize,
            warpSize,
            multiProcessorCount,
            maxThreadsPerBlock,
            frameFactor,
            availablePipelines,
            tuning,
            scheduleFrameFactor,
            maxSimdWidth,
            preferredElementsPerThread,
            minPreferredFrames,
            fallbackElementsPerThread,
            fallbackMinFrames);
    }

    template<uint32_t... T_bytes>
    std::vector<uint32_t> collectBytes(std::integer_sequence<uint32_t, T_bytes...>)
    {
        return {T_bytes...};
    }
} // namespace

TEST_CASE("transform frame factor is compile-time device kind based", "[transform][heuristic]")
{
    // The runtime tuning knobs never change this compile-time map; only the macro does.
#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    // AVX2-sized CPU vectors keep one frame per scheduling unit.
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(32u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(32u) == 1u);
    // The CPU factor is one for any vector width between 17 and 63 bytes (AVX2-sized, not AVX-512).
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(17u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(63u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(17u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(63u) == 1u);
    // AVX-512-sized CPU vectors use the high target as well.
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(64u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(64u) == 16u);
    // The boundary is inclusive: exactly 64 bytes is the high target, 63 is not.
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(63u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(64u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(15u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(16u) == 16u);
    // Narrow 16-byte CPU vectors (NEON, SSE) use the high target too.
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::Cpu>(16u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NumaCpu>(16u) == 16u);
    // GPUs always use the high target.
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::AmdGpu>(32u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(32u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactor<deviceKind::IntelGpu>(32u) == 16u);
#else
    STATIC_REQUIRE(
        heuristic::transformFrameFactor<deviceKind::Cpu>(32u)
        == heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(32u));
    STATIC_REQUIRE(
        heuristic::transformFrameFactor<deviceKind::Cpu>(64u)
        == heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(64u));
#endif
}

TEST_CASE("transform CPU factor is guarded by problem size and SIMD width", "[transform][heuristic]")
{
#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    // AVX2 CPU vectors never use a high target.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(32u, 65536u, 28u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(32u, 2048u, 72u) == 1u);
    // Narrow 16-byte CPU vectors keep one frame below 2048 elements.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 1024u, 72u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 2047u, 72u) == 1u);
    // 72-core GH200 NEON: n/256 -> 8, 16, 32, 64, 64, 64.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 2048u, 72u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 4096u, 72u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 8192u, 72u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 16384u, 72u) == 64u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 32768u, 72u) == 64u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 65536u, 72u) == 64u);
    // 14-core SSE host caps at 32: n/256 -> 8, 16, 32, 32, 32, 32.
    // 2047/256 = 7, so the 2048-element guard is observable on the narrow path: one below, eight at.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 2047u, 14u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 2048u, 14u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 4096u, 14u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 8192u, 14u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 16384u, 14u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 65536u, 14u) == 32u);
    // The 32-scheduling-unit threshold is the exact boundary where the narrow-vector cap switches from 32 to 64.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 32768u, 31u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 32768u, 32u) == 64u);
    // The 31/32 cap switch is independent of n: at 16384 elements, 31 units cap the scaled 64 to 32 and 32 units
    // keep 64.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 16384u, 31u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(16u, 16384u, 32u) == 64u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::NumaCpu>(16u, 65536u, 72u) == 64u);
    // AVX-512 CPU vectors keep one frame below 2048 elements.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 512u, 28u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 1024u, 28u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 1792u, 28u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 2047u, 28u) == 1u);
    // 28-core Xeon W-2175: 2048/224 -> 8, 4096/224 -> 16, 8192/224 -> 32.
    // 32768/224 -> 128 and 65536/224 -> 256, capped at 64 from 32768 elements.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 2048u, 28u) == 8u);
    // The workPerCore power-of-two boundary at MP=28: 3360/224=15 -> 8, 3584/224=16 -> 16.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 3360u, 28u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 3584u, 28u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 4096u, 28u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 8192u, 28u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 16384u, 28u) == 32u);
    // The 32768-element threshold is the exact boundary where the cap switches from 32 to 64.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32767u, 28u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32768u, 28u) == 64u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 65536u, 28u) == 64u);
    // 48-core Gold 6136: 2048/384 -> 4, 4096/384 -> 8, 8192/384 -> 16, 16384/384 -> 32.
    // 32768/384 -> 64 and 65536/384 -> 128, capped at 64 from 32768 elements.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 2048u, 48u) == 4u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 3072u, 48u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 4096u, 48u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 8192u, 48u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 16384u, 48u) == 32u);
    // At 48 cores the 32768-element cap switch is observable: work per core is 85 at both
    // 32767 and 32768 (scaled 64), so only the cap changes the result from 32 to 64.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32767u, 48u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32768u, 48u) == 64u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 65536u, 48u) == 64u);
    // 144-thread Sapphire Rapids: work per core is one at n=2048, so the factor is one, not four.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 2048u, 144u) == 1u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 4096u, 144u) == 2u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 8192u, 144u) == 4u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 16384u, 144u) == 8u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32768u, 144u) == 16u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 65536u, 144u) == 32u);
    // NumaCpu follows the same rule.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::NumaCpu>(64u, 4096u, 28u) == 16u);
    // GPUs ignore the work guard.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::NvidiaGpu>(32u, 256u, 80u) == 16u);
#endif
}

TEST_CASE("transform CPU frame factor 64-byte clamp boundary at 384 elements per core", "[transform][heuristic]")
{
    // simdBytes=64, 48 cores -> 384 elements per workPerCore step (8*48).
    // workPerCore 85 (32640 elements, below 32768) scales to 64 but the maxFactor cap is 32;
    // workPerCore 86 (33024 elements, above 32768) scales to 64 and the cap allows it.
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 32640u, 48u) == 32u);
    STATIC_REQUIRE(heuristic::transformFrameFactorForExtent<deviceKind::Cpu>(64u, 33024u, 48u) == 64u);
}

TEST_CASE("transform pipeline ladder follows the available pipeline count", "[transform][heuristic]")
{
    auto const checkLadder = [](uint32_t available, std::vector<uint32_t> const& expected)
    {
        auto const ladder = heuristic::makeTransformPipeLadder(available);
        REQUIRE(ladder.size == static_cast<uint32_t>(expected.size()));
        for(std::size_t i = 0u; i < expected.size(); ++i)
            CHECK(ladder.values[i] == expected[i]);
    };

    checkLadder(1u, {1u});
    checkLadder(2u, {1u, 2u});
    checkLadder(3u, {1u, 2u, 3u});
    checkLadder(4u, {1u, 2u, 4u});
    checkLadder(8u, {1u, 2u, 4u, 8u});
    checkLadder(12u, {1u, 2u, 4u, 8u, 12u});
    checkLadder(64u, {1u, 2u, 4u, 8u, 16u, 32u, 64u});
}

TEST_CASE("transform pipeline clamp keeps the ladder range", "[transform][heuristic]")
{
    STATIC_REQUIRE(heuristic::clampTransformPipelines(0u) == 1u);
    STATIC_REQUIRE(heuristic::clampTransformPipelines(1u) == 1u);
    // The upper clamp is inclusive: 64 passes through, 65 is clamped down.
    STATIC_REQUIRE(heuristic::clampTransformPipelines(64u) == 64u);
    STATIC_REQUIRE(heuristic::clampTransformPipelines(65u) == heuristic::transformMaxPipelines);
    STATIC_REQUIRE(
        heuristic::clampTransformPipelines(std::numeric_limits<uint32_t>::max()) == heuristic::transformMaxPipelines);
    CHECK(heuristic::transformMaxPipelines == 64u);
}

TEST_CASE("transform schedule frame factor decouples the GPU block shape", "[transform][heuristic]")
{
#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::Cpu>(8192u, 1u) == 1u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::Cpu>(65536u, 16u) == 16u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::NvidiaGpu>(65536u, 16u) == 4u);
#endif
    // E=2 is selected with the 16x target, but the frame schedule uses the separate 4x target.
    auto const plan = heuristic::makeTransformPlan(
        Vec1u{65536u},
        4u,
        4u,
        32u,
        80u,
        1024u,
        16u,
        2u,
        heuristic::TransformTuning{},
        4u);
    auto const& candidate = plan.candidates[plan.selected];
    CHECK(candidate.elementsPerThread == 2u);
    CHECK(plan.scheduleTargetFrames == 4u * 80u);

    auto const expected = heuristic::computeSimdFrameSchedule(
        Vec1u{65536u},
        candidate.elementsPerThread,
        32u,
        plan.scheduleTargetFrames,
        1024u);
    CHECK(plan.frameExtents == expected.frameExtents);
    CHECK(plan.numFrames == expected.numFrames);
}

TEST_CASE("transform clamps frame extents to per-dimension device limits", "[transform][heuristic]")
{
    using V3 = Vec<uint32_t, 3>;
    heuristic::TransformPlan<V3> plan{};
    plan.frameExtents = V3{256u, 1u, 1u};
    plan.numFrames = V3{1u, 1u, 1u};
    heuristic::clampFrameExtentsToDeviceLimits(plan, V3{64u, 1024u, 1024u}, V3{65535u, 65535u, 2'147'483'647u});
    CHECK(plan.frameExtents == V3{64u, 1u, 1u});
    CHECK(plan.numFrames == V3{4u, 1u, 1u});

    plan.frameExtents = V3{32u, 1u, 1u};
    plan.numFrames = V3{8u, 1u, 1u};
    heuristic::clampFrameExtentsToDeviceLimits(plan, V3{64u, 1024u, 1024u}, V3{65535u, 65535u, 2'147'483'647u});
    CHECK(plan.frameExtents == V3{32u, 1u, 1u});
    CHECK(plan.numFrames == V3{8u, 1u, 1u});
}

TEST_CASE("transform frame extent is capped at 512 on every backend", "[transform][heuristic]")
{
    STATIC_REQUIRE(heuristic::frameExtentUpperLimit == 512u);
    using V3 = Vec<uint32_t, 3>;
    heuristic::TransformPlan<V3> plan{};
    plan.frameExtents = V3{1024u, 1u, 1u};
    plan.numFrames = V3{1u, 1u, 1u};
    heuristic::clampFrameExtentsToDeviceLimits(plan, V3{4096u, 4096u, 4096u}, V3{65535u, 65535u, 2'147'483'647u});
    CHECK(plan.frameExtents == V3{512u, 1u, 1u});
    CHECK(plan.numFrames == V3{2u, 1u, 1u});
}

TEST_CASE("transform selects the width-one rung for oneAPI Intel GPUs", "[transform][heuristic]")
{
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::IntelGpu>(4u) == 1u);
    // Intel caps every full width to one, not only the rung above one.
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::IntelGpu>(16u) == 1u);
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::NvidiaGpu>(4u) == 4u);
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::AmdGpu>(4u) == 4u);
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::Cpu>(16u) == 16u);
    STATIC_REQUIRE(heuristic::transformMaxSelectedSimdWidth<deviceKind::NumaCpu>(16u) == 16u);

    auto const plan = heuristic::makeTransformPlan(
        Vec1u{65536u},
        4u,
        4u,
        32u,
        32u,
        1024u,
        16u,
        4u,
        heuristic::TransformTuning{},
        4u,
        1u);
    auto const& candidate = plan.candidates[plan.selected];
    CHECK(candidate.simdWidth == 1u);
    CHECK(candidate.elementsPerThread == 1u);
}

TEST_CASE("transform saturation arithmetic does not wrap", "[transform][heuristic]")
{
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();

    STATIC_REQUIRE(heuristic::saturatingMul(0u, max) == 0u);
    STATIC_REQUIRE(heuristic::saturatingMul(2u, 3u) == 6u);
    STATIC_REQUIRE(heuristic::saturatingMul(max, 2u) == max);
    STATIC_REQUIRE(heuristic::saturatingMul(max, max) == max);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(0u) == 1u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(1u) == 1u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(80u) == 64u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(max) == (uint64_t{1u} << 63u));

    Vec3u64 const huge{max, 2u, 3u};
    CHECK(heuristic::totalFrameCount(huge) == max);
}

TEST_CASE("largestPowerOfTwo and saturatingMul hold at the boundaries", "[transform][heuristic]")
{
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();

    // A value that is itself a power of two is returned unchanged.
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(2u) == 2u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(4u) == 4u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(8u) == 8u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(64u) == 64u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(1024u) == 1024u);

    // One above a power of two rounds down to it.
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(3u) == 2u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(5u) == 4u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(65u) == 64u);
    STATIC_REQUIRE(heuristic::largestPowerOfTwo(255u) == 128u);

    // A product that is just under max is returned exactly (max-1 is the largest even number below max).
    STATIC_REQUIRE(heuristic::saturatingMul(max / 2u, 2u) == max - 1u);
    // The product just above max overflows and saturates to max.
    STATIC_REQUIRE(heuristic::saturatingMul(max / 2u + 1u, 2u) == max);
    // A power-of-two times one stays exact.
    STATIC_REQUIRE(heuristic::saturatingMul(1024u, 1u) == 1024u);
    // Zero dominates.
    STATIC_REQUIRE(heuristic::saturatingMul(0u, 1u) == 0u);
}

TEST_CASE("transform candidate enumeration covers width one and every dispatch byte", "[transform][heuristic]")
{
    auto const checkCoverage = [&]<uint32_t T_width, uint32_t T_typeSize, uint32_t T_pipelines>()
    {
        using Sequence = typename heuristic::MakeConcurrencyBytes<T_width, T_typeSize, T_pipelines>::type;
        auto const emitted = collectBytes(Sequence{});
        auto const ladder = heuristic::makeTransformPipeLadder(T_pipelines);
        auto const plan = planFor(Vec1u{262144u}, T_width, T_typeSize, 32u, 80u, 1024u, 8u, T_pipelines);

        // Equal width*pipeline products are identical kernels and are enumerated once.
        std::vector<uint32_t> expectedElements;
        for(uint32_t width = T_width;; width /= 2u)
        {
            for(uint32_t pi = 0u; pi < ladder.size; ++pi)
            {
                uint32_t const elementsPerThread = width * ladder.values[pi];
                if(std::find(expectedElements.begin(), expectedElements.end(), elementsPerThread)
                   == expectedElements.end())
                    expectedElements.push_back(elementsPerThread);
            }
            if(width == 1u)
                break;
        }
        CHECK(plan.numCandidates == expectedElements.size());

        std::vector<uint32_t> seenElements;
        bool hasWidthOne = false;
        for(auto const& candidate : plan.candidatesView())
        {
            CHECK(candidate.elementsPerThread == candidate.simdWidth * candidate.numPipelines);
            CHECK(candidate.concurrencyBytes == candidate.elementsPerThread * T_typeSize);
            CHECK(std::find(emitted.begin(), emitted.end(), candidate.concurrencyBytes) != emitted.end());
            CHECK(
                std::find(seenElements.begin(), seenElements.end(), candidate.elementsPerThread)
                == seenElements.end());
            seenElements.push_back(candidate.elementsPerThread);
            if(candidate.simdWidth == 1u)
                hasWidthOne = true;
        }
        CHECK(hasWidthOne);
        CHECK(seenElements.size() == expectedElements.size());
    };

    checkCoverage.template operator()<8u, 4u, 4u>();
    checkCoverage.template operator()<4u, 4u, 2u>();
    checkCoverage.template operator()<2u, 8u, 1u>();
    checkCoverage.template operator()<8u, 4u, 3u>();
    checkCoverage.template operator()<8u, 8u, 8u>();
    checkCoverage.template operator()<8u, 4u, 12u>();
    checkCoverage.template operator()<4u, 4u, 64u>();
}

TEST_CASE("CPU instantiation budget excludes four-pipeline kernels", "[transform][heuristic]")
{
    // CPU selection prefers the wider width and then the smaller pipeline count. With the one- and two-pipeline
    // rungs always present, a four-pipeline candidate can never win, so CPU dispatch instantiates only the
    // one- and two-pipeline byte budgets. This keeps the 3D transform codegen stable.
    auto const bytes = collectBytes(heuristic::MakeConcurrencyBytes<16u, 4u, 2u>::type{});
    CHECK(std::find(bytes.begin(), bytes.end(), 256u) == bytes.end());
    CHECK(std::find(bytes.begin(), bytes.end(), 128u) != bytes.end());

    auto const checkBudget = [&]<uint32_t T_width, uint32_t T_typeSize>()
    {
        INFO("width=" << T_width << " typeSize=" << T_typeSize);
        auto const emitted = collectBytes(typename heuristic::MakeConcurrencyBytes<T_width, T_typeSize, 2u>::type{});
        bool ok = true;
        auto const checkPlan = [&](auto const& extent, uint64_t factor, uint32_t availablePipelines)
        {
            auto const plan = planFor(extent, T_width, T_typeSize, 1u, 64u, 1024u, factor, availablePipelines);
            auto const& candidate = plan.candidates[plan.selected];
            ok = ok && candidate.numPipelines <= 2u
                 && std::find(emitted.begin(), emitted.end(), candidate.concurrencyBytes) != emitted.end();
        };
        for(uint32_t availablePipelines : {3u, 4u, 5u})
        {
            for(uint64_t factor : {1ull, 4ull, 16ull, 64ull})
            {
                checkPlan(Vec1u{2048u}, factor, availablePipelines);
                checkPlan(Vec1u{65536u}, factor, availablePipelines);
                checkPlan(Vec3u{512u, 512u, 64u}, factor, availablePipelines);
                checkPlan(Vec3u{2u, 2u, 64u}, factor, availablePipelines);
            }
        }
        CHECK(ok);
    };
    checkBudget.template operator()<16u, 1u>();
    checkBudget.template operator()<16u, 2u>();
    checkBudget.template operator()<16u, 4u>();
    checkBudget.template operator()<16u, 8u>();
    checkBudget.template operator()<8u, 1u>();
    checkBudget.template operator()<8u, 2u>();
    checkBudget.template operator()<8u, 4u>();
    checkBudget.template operator()<8u, 8u>();
    checkBudget.template operator()<4u, 1u>();
    checkBudget.template operator()<4u, 2u>();
    checkBudget.template operator()<4u, 4u>();
    checkBudget.template operator()<4u, 8u>();
    checkBudget.template operator()<2u, 1u>();
    checkBudget.template operator()<2u, 2u>();
    checkBudget.template operator()<2u, 4u>();
    checkBudget.template operator()<2u, 8u>();
    checkBudget.template operator()<1u, 1u>();
    checkBudget.template operator()<1u, 2u>();
    checkBudget.template operator()<1u, 4u>();
    checkBudget.template operator()<1u, 8u>();

    /* Tuning-forced path: a forcePipes above the CPU budget is clamped to the budget before the scan,
     * so the selected candidate never exceeds the instantiation range. The clamp lives in
     * clampTransformTuningToPipelines, the same function the dispatch path applies in transform.hpp,
     * so a removed or wrong clamp changes the value this test feeds to planFor and the selected
     * candidate, not just the fallback. */
    auto const checkForced = [&]<uint32_t T_width, uint32_t T_typeSize>()
    {
        INFO("forced width=" << T_width << " typeSize=" << T_typeSize);
        auto const emitted = collectBytes(typename heuristic::MakeConcurrencyBytes<T_width, T_typeSize, 2u>::type{});
        heuristic::TransformTuning tuning{};
        tuning.forcePipes = 4u; // exists in the CPU ladder but is above the instantiation budget of 2
        tuning = heuristic::clampTransformTuningToPipelines(tuning, 2u);
        CHECK(tuning.forcePipes.has_value());
        CHECK(*tuning.forcePipes == 2u);
        auto const plan = planFor(Vec1u{65536u}, T_width, T_typeSize, 1u, 64u, 1024u, 16u, 4u, tuning);
        auto const& candidate = plan.candidates[plan.selected];
        CHECK(candidate.numPipelines <= 2u);
        CHECK(std::find(emitted.begin(), emitted.end(), candidate.concurrencyBytes) != emitted.end());
        // A forced count at or below the budget is left untouched.
        heuristic::TransformTuning keepOne{};
        keepOne.forcePipes = 1u;
        CHECK(heuristic::clampTransformTuningToPipelines(keepOne, 2u).forcePipes == 1u);
        // Direct selection check: the CPU ladder at availablePipelines=4 contains a four-pipeline
        // candidate, so a forced four-pipeline scan could select one. The clamp is what keeps the
        // selected candidate inside the instantiation budget: with the clamped tuning the scan never
        // returns more than two pipelines, while the unclamped forcePipes=4 would select the four-pipe
        // candidate. This is the assertion that fails if the clamp is removed, independent of planFor.
        bool hasFourPipe = false;
        for(auto const& c : plan.candidatesView())
            hasFourPipe = hasFourPipe || c.numPipelines == 4u;
        CHECK(hasFourPipe);
        auto const clampedSelectedIndex = heuristic::selectTransformCandidate(plan.candidatesView(), tuning);
        CHECK(plan.candidates[clampedSelectedIndex].numPipelines <= 2u);
        heuristic::TransformTuning rawFour{};
        rawFour.forcePipes = 4u;
        auto const rawSelectedIndex = heuristic::selectTransformCandidate(plan.candidatesView(), rawFour);
        CHECK(plan.candidates[rawSelectedIndex].numPipelines == 4u);
    };
    checkForced.template operator()<16u, 4u>();
    checkForced.template operator()<8u, 4u>();
    checkForced.template operator()<4u, 4u>();
    checkForced.template operator()<2u, 4u>();
    checkForced.template operator()<1u, 4u>();
}

TEST_CASE("transform selection prefers the widest saturating configuration", "[transform][heuristic]")
{
    // CUDA-like device: SIMD 4, two pipelines, 32-wide warp, 80 SMs, factor 8.
    auto const gpu = planFor(Vec1u{262144u}, 4u, 4u, 32u, 80u, 1024u, 8u, 2u);
    CHECK(gpu.targetFrames == 640u);
    CHECK(gpu.saturationTarget == 512u);
    auto const& gpuCandidate = gpu.candidates[gpu.selected];
    CHECK(gpuCandidate.saturates);
    CHECK(gpuCandidate.simdWidth == 4u);
    CHECK(gpuCandidate.numPipelines == 1u);
    CHECK(gpuCandidate.totalFrames >= gpu.saturationTarget);

    // CPU-like device: warp 1, eight cores, factor 1. One frame per core is reachable.
    auto const cpu = planFor(Vec1u{8192u}, 8u, 4u, 1u, 8u, 1024u, 1u, 4u);
    CHECK(cpu.targetFrames == 8u);
    CHECK(cpu.saturationTarget == 8u);
    auto const& cpuCandidate = cpu.candidates[cpu.selected];
    CHECK(cpuCandidate.saturates);
    CHECK(cpuCandidate.simdWidth == 8u);
    CHECK(cpuCandidate.numPipelines == 1u);
    CHECK(cpuCandidate.totalFrames >= cpu.saturationTarget);
}

TEST_CASE("transform width-one fallback when the target is unreachable", "[transform][heuristic]")
{
    // Extent below one SIMD width: no wider configuration can produce enough frames.
    auto const tiny = planFor(Vec1u{3u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
    auto const& candidate = tiny.candidates[tiny.selected];
    CHECK_FALSE(candidate.saturates);
    CHECK(candidate.simdWidth == 1u);
    CHECK(candidate.numPipelines == 1u);
    CHECK(candidate.elementsPerThread == 1u);
}

TEST_CASE("transform CPU and GPU frame factors change the target", "[transform][heuristic]")
{
    // Reaching the target must not force a wider width or a higher pipeline count when it is impossible.
    auto const cpuTarget = heuristic::transformFrameFactor<deviceKind::Cpu>(32u);
    auto const gpuTarget = heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(16u);

#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    CHECK(cpuTarget == 1u);
    CHECK(gpuTarget == 16u);
#endif

    auto const cpu = planFor(Vec1u{8192u}, 8u, 4u, 1u, 12u, 1024u, cpuTarget, 4u);
    auto const gpu = planFor(Vec1u{8192u}, 8u, 4u, 1u, 12u, 1024u, gpuTarget, 4u);

    CHECK(cpu.targetFrames == heuristic::saturatingMul(cpuTarget, 12u));
    CHECK(gpu.targetFrames == heuristic::saturatingMul(gpuTarget, 12u));
    CHECK(cpu.saturationTarget == heuristic::largestPowerOfTwo(cpu.targetFrames));
    CHECK(gpu.saturationTarget == heuristic::largestPowerOfTwo(gpu.targetFrames));
}

TEST_CASE("transform target arithmetic saturates on overflow", "[transform][heuristic]")
{
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();

    auto const plan = planFor(Vec1u{8192u}, 8u, 4u, 1u, 1000u, 1024u, max, 4u);
    CHECK(plan.targetFrames == max);
    CHECK(plan.saturationTarget == (uint64_t{1u} << 63u));
    CHECK_FALSE((plan.numCandidates == 0u));
}

TEST_CASE("transform handles large N-D extents without wrapping", "[transform][heuristic]")
{
    Vec3u64 const extent{40000u, 40000u, 40000u};
    auto const plan = planFor(extent, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
    REQUIRE_FALSE((plan.numCandidates == 0u));
    for(auto const& candidate : plan.candidatesView())
        CHECK(candidate.totalFrames > 0u);
}

TEST_CASE("transform tuning overrides restrict the candidate scan", "[transform][heuristic]")
{
    heuristic::TransformTuning tuning{};
    tuning.forceWidth = 2u;
    tuning.forcePipes = 1u;
    auto const forced = planFor(Vec1u{262144u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u, tuning);
    auto const& forcedCandidate = forced.candidates[forced.selected];
    CHECK(forcedCandidate.simdWidth == 2u);
    CHECK(forcedCandidate.numPipelines == 1u);

    heuristic::TransformTuning factorTuning{};
    factorTuning.frameFactor = 16u;
    auto const factored = planFor(Vec1u{262144u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u, factorTuning);
    CHECK(factored.targetFrames == 16u * 80u);

    // A forced combination that does not exist must fall back to the whole scan.
    heuristic::TransformTuning bogus{};
    bogus.forcePipes = 7u;
    auto const fallback = planFor(Vec1u{262144u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u, bogus);
    CHECK(fallback.selected < fallback.numCandidates);
}

TEST_CASE("transform saturation boundary includes the target exactly", "[transform][heuristic]")
{
    // extent 8 with one pipeline and warp one: the width-one candidate produces exactly eight frames,
    // which equals the saturation target. Saturation is inclusive of the target.
    auto const plan = planFor(Vec1u{8u}, 8u, 4u, 1u, 8u, 1024u, 1u, 1u);
    CHECK(plan.targetFrames == 8u);
    CHECK(plan.saturationTarget == 8u);

    bool foundBoundary = false;
    for(auto const& candidate : plan.candidatesView())
    {
        CHECK(candidate.saturates == (candidate.totalFrames >= plan.saturationTarget));
        if(candidate.totalFrames == plan.saturationTarget)
        {
            foundBoundary = true;
            CHECK(candidate.saturates);
        }
    }
    CHECK(foundBoundary);
}

TEST_CASE("transform non power of two multiprocessor counts reach saturation", "[transform][heuristic]")
{
    for(uint32_t const multiProcessorCount : {12u, 68u})
    {
        CAPTURE(multiProcessorCount);
        auto const plan = planFor(Vec1u{262144u}, 8u, 4u, 32u, multiProcessorCount, 1024u, 16u, 4u);
        REQUIRE_FALSE((plan.numCandidates == 0u));
        CHECK(plan.selected < plan.numCandidates);
        CHECK(plan.saturationTarget == heuristic::largestPowerOfTwo(plan.targetFrames));

        auto const& candidate = plan.candidates[plan.selected];
        CHECK(candidate.saturates);
        CHECK(candidate.totalFrames >= plan.saturationTarget);
    }
}

TEST_CASE("transform production default selects a deterministic GPU configuration", "[transform][heuristic]")
{
    // GH200-like property vector with the production frame factor for GPU-like devices.
    auto const factor = heuristic::transformFrameFactor<deviceKind::NvidiaGpu>(16u);
    auto const makePlan = [&] { return planFor(Vec1u{262144u}, 4u, 4u, 32u, 132u, 1024u, factor, 2u); };

    auto const plan = makePlan();
    CHECK(plan.targetFrames == heuristic::saturatingMul(factor, 132u));
    auto const& candidate = plan.candidates[plan.selected];
    CHECK(candidate.saturates);
    CHECK(candidate.simdWidth == 4u);
    CHECK(candidate.numPipelines == 1u);
    CHECK(candidate.elementsPerThread == 4u);
    CHECK(candidate.totalFrames == plan.saturationTarget);

    auto const repeat = makePlan();
    CHECK(repeat.selected == plan.selected);
    CHECK(repeat.candidates[repeat.selected].simdWidth == candidate.simdWidth);
    CHECK(repeat.candidates[repeat.selected].numPipelines == candidate.numPipelines);
    CHECK(repeat.candidates[repeat.selected].elementsPerThread == candidate.elementsPerThread);
}

TEST_CASE("transform selection is deterministic", "[transform][heuristic]")
{
    auto const first = planFor(Vec3u{93u, 7u, 4111u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
    for(uint32_t repeat = 0u; repeat < 3u; ++repeat)
    {
        auto const plan = planFor(Vec3u{93u, 7u, 4111u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
        CHECK(plan.selected == first.selected);
        CHECK(
            heuristic::selectTransformCandidate(plan.candidatesView())
            == heuristic::selectTransformCandidate(plan.candidatesView()));
        // The whole plan, not just the selected index, must be reproducible: every candidate field and the
        // frame schedule are a pure function of the inputs, so hidden state or non-determinism changes them.
        CHECK(plan.numCandidates == first.numCandidates);
        CHECK(plan.targetFrames == first.targetFrames);
        CHECK(plan.scheduleTargetFrames == first.scheduleTargetFrames);
        CHECK(plan.saturationTarget == first.saturationTarget);
        CHECK(plan.frameExtents == first.frameExtents);
        CHECK(plan.numFrames == first.numFrames);
        for(std::size_t i = 0u; i < plan.numCandidates; ++i)
        {
            CHECK(plan.candidates[i].simdWidth == first.candidates[i].simdWidth);
            CHECK(plan.candidates[i].numPipelines == first.candidates[i].numPipelines);
            CHECK(plan.candidates[i].elementsPerThread == first.candidates[i].elementsPerThread);
            CHECK(plan.candidates[i].concurrencyBytes == first.candidates[i].concurrencyBytes);
            CHECK(plan.candidates[i].totalFrames == first.candidates[i].totalFrames);
            CHECK(plan.candidates[i].saturates == first.candidates[i].saturates);
            CHECK(plan.candidates[i].frameExtents == first.candidates[i].frameExtents);
            CHECK(plan.candidates[i].numFrames == first.candidates[i].numFrames);
        }
    }
}

TEST_CASE("transform preferred elements per thread follows device concurrency", "[transform][heuristic]")
{
    // MI250X: 110 CUs x wave64. Radeon VII: 60 CUs x wave64.
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 110u) == 4u);
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 60u) == 2u);
    // GH200: 132 SMs x warp32. H100 PCIe: 114 SMs x warp32. V100: 80 SMs x warp32.
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 132u) == 2u);
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 114u) == 2u);
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 80u) == 2u);
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 68u) == 2u);
    // The rounding threshold for result=2 is residentThreads > 6144 (2*3*2048/2). At warpSize 32,
    // 192 CUs give exactly 6144 (no round-up), 193 give 6176 (round-up to 4).
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 192u) == 2u);
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 193u) == 4u);
    // The same rounding threshold at wave64: 96 CUs give 6144 (no round-up), 97 give 6208 (round-up to 4).
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 96u) == 2u);
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 97u) == 4u);
    // The rounding threshold for result=4 is residentThreads > 12288 (4*3*2048/2). At warpSize 64,
    // 192 CUs give exactly 12288 (no round-up), 193 give 12352 (round-up to 8).
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 192u) == 4u);
    CHECK(heuristic::transformPreferredElementsPerThread(64u, 193u) == 8u);
    CHECK(heuristic::transformPreferredElementsPerThread(0u, 0u) == 1u);
}

TEST_CASE("transform preferred elements per thread round-up threshold at warpSize 32", "[transform][heuristic]")
{
    // The rounding threshold for result=4 is residentThreads > 12288 (4*3*2048/2). At warpSize 32,
    // the ratio band for result=4 is MP in [256, 511]. 384 CUs give 12288 (no round-up), 385 give
    // 12320 (round-up to 8).
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 384u) == 4u);
    CHECK(heuristic::transformPreferredElementsPerThread(32u, 385u) == 8u);
}

TEST_CASE("transform raises elements per thread only while frames stay wide", "[transform][heuristic]")
{
    // MI250X-like device at n=65536: the old scan falls back to elements per thread one, the device preference
    // raises it to four because 256 frames stay above 2*MP.
    auto const miDefault = planFor(Vec1u{65536u}, 4u, 4u, 64u, 110u, 1024u, 16u, 2u, {}, 4u, 4u);
    CHECK(miDefault.candidates[miDefault.selected].elementsPerThread == 1u);

    auto const miPreferred = planFor(Vec1u{65536u}, 4u, 4u, 64u, 110u, 1024u, 16u, 2u, {}, 4u, 4u, 4u, 220u);
    CHECK(miPreferred.candidates[miPreferred.selected].elementsPerThread == 4u);
    CHECK(miPreferred.candidates[miPreferred.selected].totalFrames >= 220u);

    // MI250X-like at n=16384: four elements per thread would leave only 64 frames, so without a fallback the
    // selection stays at one element per thread.
    auto const miSmall = planFor(Vec1u{16384u}, 4u, 4u, 64u, 110u, 1024u, 16u, 2u, {}, 4u, 4u, 4u, 220u);
    CHECK(miSmall.candidates[miSmall.selected].elementsPerThread == 1u);

    // The wide-wave fallback allows two elements per thread when 128 frames still cover every CU.
    auto const miSmallFallback
        = planFor(Vec1u{16384u}, 4u, 4u, 64u, 110u, 1024u, 16u, 2u, {}, 4u, 4u, 4u, 220u, 2u, 110u);
    CHECK(miSmallFallback.candidates[miSmallFallback.selected].elementsPerThread == 2u);
    CHECK(miSmallFallback.candidates[miSmallFallback.selected].totalFrames >= 110u);

    // The fallback never drops below one frame per CU: at n=8192 two elements per thread leave 64 frames.
    auto const miTinyFallback
        = planFor(Vec1u{8192u}, 4u, 4u, 64u, 110u, 1024u, 16u, 2u, {}, 4u, 4u, 4u, 220u, 2u, 110u);
    CHECK(miTinyFallback.candidates[miTinyFallback.selected].elementsPerThread == 1u);

    // GH200-like at n=65536: one element per thread is the saturation fallback, two is faster.
    auto const ghPreferred = planFor(Vec1u{65536u}, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 1024u);
    CHECK(ghPreferred.candidates[ghPreferred.selected].elementsPerThread == 2u);
    CHECK(ghPreferred.candidates[ghPreferred.selected].totalFrames >= 1024u);

    // GH200-like at n=32768: two elements per thread leave 512 frames, below the narrow-warp floor of 1024.
    auto const ghMedium = planFor(Vec1u{32768u}, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 1024u);
    CHECK(ghMedium.candidates[ghMedium.selected].elementsPerThread == 1u);

    // GH200-like at n=16384: two elements per thread leave 256 frames, below the narrow-warp floor.
    auto const ghSmall = planFor(Vec1u{16384u}, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 1024u);
    CHECK(ghSmall.candidates[ghSmall.selected].elementsPerThread == 1u);

    // Radeon VII-like at n=4096: two elements per thread leave 32 frames, below 2*MP, so one element stays.
    auto const radeonSmall = planFor(Vec1u{4096u}, 4u, 4u, 64u, 60u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 120u);
    CHECK(radeonSmall.candidates[radeonSmall.selected].elementsPerThread == 1u);

    // Radeon VII-like at n=16384: two elements per thread leave 128 frames, above 2*MP, so it is selected.
    auto const radeonMedium = planFor(Vec1u{16384u}, 4u, 4u, 64u, 60u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 120u);
    CHECK(radeonMedium.candidates[radeonMedium.selected].elementsPerThread == 2u);

    // The preference never lowers a wider selection: at n=262144 the old scan already picks four on GH200.
    auto const ghLargeDefault = planFor(Vec1u{262144u}, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u, 4u);
    CHECK(ghLargeDefault.candidates[ghLargeDefault.selected].elementsPerThread == 4u);
    auto const ghLargePreferred = planFor(Vec1u{262144u}, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u, 4u, 2u, 1024u);
    CHECK(ghLargePreferred.candidates[ghLargePreferred.selected].elementsPerThread == 4u);
}

TEST_CASE("transform Intel GPU schedule factor uses small blocks", "[transform][heuristic]")
{
#if !defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
    // The Intel schedule factor doubles per doubling of the work above 8192 elements, capped at 32.
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(1024u, 16u) == 4u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(8192u, 16u) == 4u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(12288u, 16u) == 4u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(16384u, 16u) == 8u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(24576u, 16u) == 8u);
    // The 32768-element boundary is where the chunk count goes from 3 to 4, doubling the factor from 8 to 16.
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(32767u, 16u) == 8u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(32768u, 16u) == 16u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(49152u, 16u) == 16u);
    // The 65536-element boundary is where the chunk count reaches 8 and the factor hits the 32 cap.
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(65535u, 16u) == 16u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(65536u, 16u) == 32u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::IntelGpu>(262144u, 16u) == 32u);
    STATIC_REQUIRE(heuristic::transformScheduleFrameFactorForExtent<deviceKind::NvidiaGpu>(65536u, 16u) == 4u);
#endif
}

TEST_CASE("clampFrameExtentsToDeviceLimits splits the frame extent", "[transform][heuristic]")
{
    // 3D extent with a frame extent that exceeds the device limit in one dimension.
    // The split path caps frameExtents[d] at the limit and multiplies numFrames[d] by the split factor.
    auto plan = heuristic::TransformPlan<Vec3u>{};
    plan.frameExtents = Vec3u{64u, 32u, 16u};
    plan.numFrames = Vec3u{4u, 8u, 16u};

    // Device limits: max 32 threads per block, max 128 blocks per grid (all dimensions).
    Vec3u const maxThreads{32u, 32u, 32u};
    Vec3u const maxBlocks{128u, 128u, 128u};

    heuristic::clampFrameExtentsToDeviceLimits(plan, maxThreads, maxBlocks);

    // Dimension 0: frameExtent 64 > limit 32, split = 2.
    //   frameExtents[0] = 32, numFrames[0] = min(128, 4*2) = 8.
    CHECK(plan.frameExtents[0] == 32u);
    CHECK(plan.numFrames[0] == 8u);
    // Dimension 1: frameExtent 32 <= limit 32, no change.
    CHECK(plan.frameExtents[1] == 32u);
    CHECK(plan.numFrames[1] == 8u);
    // Dimension 2: frameExtent 16 <= limit 32, no change.
    CHECK(plan.frameExtents[2] == 16u);
    CHECK(plan.numFrames[2] == 16u);

    // The covered element product is preserved: the split factor exactly compensates for the reduced
    // frame extent. 64*32*16 * 4*8*16 = 32*32*16 * 8*8*16 = 16,777,216.
    uint64_t const beforeProduct = 64u * 32u * 16u * 4u * 8u * 16u;
    uint64_t const afterProduct = 32u * 32u * 16u * 8u * 8u * 16u;
    CHECK(afterProduct == beforeProduct);
}

TEST_CASE("clampFrameExtentsToDeviceLimits caps numFrames at maxBlocksPerGrid", "[transform][heuristic]")
{
    auto plan = heuristic::TransformPlan<Vec3u>{};
    plan.frameExtents = Vec3u{64u, 64u, 64u};
    plan.numFrames = Vec3u{64u, 64u, 64u};

    Vec3u const maxThreads{32u, 32u, 32u};
    Vec3u const maxBlocks{8u, 8u, 8u};

    heuristic::clampFrameExtentsToDeviceLimits(plan, maxThreads, maxBlocks);

    // Each dimension: frameExtent 64 > limit 32, split = 2.
    //   numFrames = min(8, 64*2) = 8 (capped by maxBlocksPerGrid).
    for(uint32_t d = 0u; d < 3u; ++d)
    {
        CHECK(plan.frameExtents[d] == 32u);
        CHECK(plan.numFrames[d] == 8u);
    }
}

TEST_CASE("clampFrameExtentsToDeviceLimits caps numFrames at exactly maxBlocksPerGrid", "[transform][heuristic]")
{
    // The exact boundary where numFramesAfter == maxBlocksPerGrid.
    // frameExtent 64, limit 32, split = 2, numFrames 1, maxBlocks 2.
    // numFramesAfter = min(2, 1*2) = 2, exactly at the cap.
    auto plan = heuristic::TransformPlan<Vec3u>{};
    plan.frameExtents = Vec3u{64u, 64u, 64u};
    plan.numFrames = Vec3u{1u, 1u, 1u};

    Vec3u const maxThreads{32u, 32u, 32u};
    Vec3u const maxBlocks{2u, 2u, 2u};

    heuristic::clampFrameExtentsToDeviceLimits(plan, maxThreads, maxBlocks);

    for(uint32_t d = 0u; d < 3u; ++d)
    {
        CHECK(plan.frameExtents[d] == 32u);
        CHECK(plan.numFrames[d] == 2u);
    }
}

TEST_CASE("CPU plan reuses the cached frame schedule when the schedule target matches", "[transform][heuristic]")
{
    // CPU default: scheduleFactor == factor, so scheduleTargetFrames == targetFrames.
    // The plan must reuse the cached schedule from the selected candidate instead of recomputing.
    auto const plan = planFor(Vec1u{65536u}, 16u, 4u, 1u, 64u, 1024u, 16u, 4u);
    CHECK(plan.scheduleTargetFrames == plan.targetFrames);
    auto const& selected = plan.candidates[plan.selected];
    for(uint32_t d = 0u; d < 1u; ++d)
    {
        CHECK(plan.frameExtents[d] == selected.frameExtents[d]);
        CHECK(plan.numFrames[d] == selected.numFrames[d]);
    }
    for(std::size_t i = 0u; i < plan.numCandidates; ++i)
    {
        bool anyNonZero = false;
        for(uint32_t d = 0u; d < 1u; ++d)
        {
            if(plan.candidates[i].frameExtents[d] != 0u || plan.candidates[i].numFrames[d] != 0u)
                anyNonZero = true;
        }
        CHECK(anyNonZero);
    }
}

TEST_CASE("GPU plan recomputes the frame schedule when the schedule target differs", "[transform][heuristic]")
{
    // GPU: scheduleFrameFactor=4 differs from frameFactor=16, so scheduleTargetFrames != targetFrames.
    // The plan must recompute the schedule with the schedule target, not reuse the cached one.
    auto const plan = planFor(Vec1u{65536u}, 16u, 4u, 32u, 80u, 1024u, 16u, 4u, {}, 4u);
    CHECK(plan.scheduleTargetFrames != plan.targetFrames);
    auto const& selected = plan.candidates[plan.selected];
    bool differs = false;
    for(uint32_t d = 0u; d < 1u; ++d)
    {
        if(plan.frameExtents[d] != selected.frameExtents[d] || plan.numFrames[d] != selected.numFrames[d])
            differs = true;
    }
    CHECK(differs);
}

TEST_CASE("transform scan handles non-power-of-two SIMD widths", "[transform][heuristic]")
{
    // A non-power-of-two fullSimdWidth (12, as on some oneAPI builds) descends
    // 12 -> 6 -> 3 -> 1 (4 rungs). The scan must produce candidates for every
    // rung and select a valid one. The elementsPerThread values are
    // 12*p, 6*p, 3*p, p for each pipeline p.
    auto const plan = planFor(Vec1u{65536u}, 12u, 4u, 1u, 64u, 1024u, 16u, 4u);
    CHECK(plan.numCandidates > 0u);
    auto const& selected = plan.candidates[plan.selected];
    CHECK(selected.simdWidth <= 12u);
    CHECK(selected.numPipelines >= 1u);
    // The width-one rung must be present (the final fallback).
    bool hasWidthOne = false;
    for(std::size_t i = 0u; i < plan.numCandidates; ++i)
        hasWidthOne = hasWidthOne || plan.candidates[i].simdWidth == 1u;
    CHECK(hasWidthOne);
    // The widest rung must be present.
    bool hasMaxWidth = false;
    for(std::size_t i = 0u; i < plan.numCandidates; ++i)
        hasMaxWidth = hasMaxWidth || plan.candidates[i].simdWidth == 12u;
    CHECK(hasMaxWidth);
    // maxSimdWidthRungs(12) must be 4 (12, 6, 3, 1).
    CHECK(heuristic::maxSimdWidthRungs(12u) == 4u);
    // And the guard must hold for this width.
    static_assert(
        heuristic::maxSimdWidthRungs(12u) * heuristic::transformMaxPipelineRungs <= heuristic::transformMaxCandidates);
}

TEST_CASE("forceWidth falls back to the full scan when no rung matches", "[transform][heuristic]")
{
    // The width ladder descends by halving from fullSimdWidth. A forceWidth that is not a rung of the
    // ladder (e.g. 5 for a fullSimdWidth of 8, whose rungs are 8, 4, 2, 1) matches no candidate.
    // The scan must fall back to the full candidate set and select a valid candidate.
    heuristic::TransformTuning tuning{};
    tuning.forceWidth = 5u;
    auto const plan = planFor(Vec1u{65536u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u, tuning);
    CHECK(plan.numCandidates > 0u);
    auto const& selected = plan.candidates[plan.selected];
    // The selected candidate must be a valid rung of the width ladder.
    CHECK(selected.simdWidth <= 8u);
    CHECK(selected.simdWidth >= 1u);
    // Width 5 is not a rung, so it must not have been selected.
    CHECK(selected.simdWidth != 5u);
}

TEST_CASE("transformIsCpuKind classifies device kinds", "[transform][heuristic]")
{
    CHECK(heuristic::transformIsCpuKind<alpaka::deviceKind::Cpu>());
    CHECK(heuristic::transformIsCpuKind<alpaka::deviceKind::NumaCpu>());
    CHECK(!heuristic::transformIsCpuKind<alpaka::deviceKind::NvidiaGpu>());
    CHECK(!heuristic::transformIsCpuKind<alpaka::deviceKind::AmdGpu>());
    CHECK(!heuristic::transformIsCpuKind<alpaka::deviceKind::IntelGpu>());
}

TEST_CASE("matchesTransformTuning enforces forced width and pipes", "[transform][heuristic]")
{
    auto const plan = planFor(Vec1u{65536u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
    auto const& candidate = plan.candidates[plan.selected];

    // No tuning: every candidate matches.
    heuristic::TransformTuning none{};
    CHECK(heuristic::matchesTransformTuning(candidate, none));

    // Forced width matching the candidate: match.
    heuristic::TransformTuning widthMatch{};
    widthMatch.forceWidth = candidate.simdWidth;
    CHECK(heuristic::matchesTransformTuning(candidate, widthMatch));

    // Forced width not matching: no match.
    heuristic::TransformTuning widthMismatch{};
    widthMismatch.forceWidth = candidate.simdWidth + 1u;
    CHECK(!heuristic::matchesTransformTuning(candidate, widthMismatch));

    // Forced pipes matching the candidate: match.
    heuristic::TransformTuning pipesMatch{};
    pipesMatch.forcePipes = candidate.numPipelines;
    CHECK(heuristic::matchesTransformTuning(candidate, pipesMatch));

    // Forced pipes not matching: no match.
    heuristic::TransformTuning pipesMismatch{};
    pipesMismatch.forcePipes = candidate.numPipelines + 1u;
    CHECK(!heuristic::matchesTransformTuning(candidate, pipesMismatch));

    // Both forced and both matching: match.
    heuristic::TransformTuning bothMatch{};
    bothMatch.forceWidth = candidate.simdWidth;
    bothMatch.forcePipes = candidate.numPipelines;
    CHECK(heuristic::matchesTransformTuning(candidate, bothMatch));

    // Both forced, width matches but pipes does not: no match.
    heuristic::TransformTuning bothMismatch{};
    bothMismatch.forceWidth = candidate.simdWidth;
    bothMismatch.forcePipes = candidate.numPipelines + 1u;
    CHECK(!heuristic::matchesTransformTuning(candidate, bothMismatch));
}

TEST_CASE("selectTransformCandidate falls back to the full scan for a mistyped override", "[transform][heuristic]")
{
    using C = heuristic::TransformCandidate<Vec1u>;

    // A non-empty scan where the unrestricted best is unambiguous.
    auto const plan = planFor(Vec1u{65536u}, 8u, 4u, 32u, 80u, 1024u, 8u, 4u);
    auto const unrestricted = heuristic::selectTransformCandidate(plan.candidatesView());
    REQUIRE(unrestricted < plan.numCandidates);

    // A mistyped override that matches no candidate (width 5 is not a rung of the 8/4/2/1 ladder).
    // The scan must fall back to the full candidate set and pick the same unrestricted best, so a
    // mistyped experiment value cannot disable or distort dispatch.
    heuristic::TransformTuning bogusWidth{};
    bogusWidth.forceWidth = 5u;
    auto const fallbackWidth = heuristic::selectTransformCandidate(plan.candidatesView(), bogusWidth);
    CHECK(fallbackWidth == unrestricted);

    // A mistyped pipe override that matches no candidate (7 is not a CPU pipe). Same fallback rule.
    heuristic::TransformTuning bogusPipes{};
    bogusPipes.forcePipes = 7u;
    auto const fallbackPipes = heuristic::selectTransformCandidate(plan.candidatesView(), bogusPipes);
    CHECK(fallbackPipes == unrestricted);

    // A matching override selects within the restricted set, which is a subset, so it stays valid.
    heuristic::TransformTuning matching{};
    matching.forceWidth = plan.candidates[unrestricted].simdWidth;
    matching.forcePipes = plan.candidates[unrestricted].numPipelines;
    auto const matched = heuristic::selectTransformCandidate(plan.candidatesView(), matching);
    CHECK(matched < plan.numCandidates);

    // Empty scan: the guard returns the first index instead of dereferencing nothing.
    std::span<C const> empty{};
    CHECK(heuristic::selectTransformCandidate(empty) == 0u);
}

TEST_CASE("transform candidate scan works with 3D extents", "[transform][heuristic]")
{
    // The production 3D transform uses 3D extents. The scan must produce valid
    // candidates for multi-dimensional problems and the frame schedule must
    // produce valid frame extents and counts in every dimension.
    Vec3u const extent{64u, 128u, 256u};
    auto const plan = planFor(extent, 8u, 4u, 1u, 64u, 1024u, 1u, 4u);
    CHECK(plan.numCandidates > 0u);
    auto const& selected = plan.candidates[plan.selected];
    CHECK(selected.simdWidth <= 8u);
    CHECK(selected.numPipelines >= 1u);

    // The frame schedule must produce valid frame extents in every dimension:
    // each is a power of two, at least one, and does not exceed the extent.
    for(uint32_t d = 0u; d < 3u; ++d)
    {
        uint32_t const fe = plan.frameExtents[d];
        uint32_t const nf = plan.numFrames[d];
        CHECK(fe >= 1u);
        CHECK(nf >= 1u);
        CHECK(fe <= extent[d]);
        CHECK((fe & (fe - 1u)) == 0u);
    }

    // The GPU path with a schedule factor different from the selection factor
    // must also produce a valid 3D schedule.
    auto const gpuPlan = planFor(extent, 4u, 4u, 32u, 132u, 1024u, 16u, 2u, {}, 4u);
    CHECK(gpuPlan.numCandidates > 0u);
    for(uint32_t d = 0u; d < 3u; ++d)
    {
        uint32_t const fe = gpuPlan.frameExtents[d];
        uint32_t const nf = gpuPlan.numFrames[d];
        CHECK(fe >= 1u);
        CHECK(nf >= 1u);
        CHECK(fe <= extent[d]);
        CHECK((fe & (fe - 1u)) == 0u);
    }
}

TEST_CASE("transform scan handles single-width and single-pipeline configurations", "[transform][heuristic]")
{
    // fullSimdWidth=1: the width ladder is just {1}. Every candidate must be width 1.
    auto const narrow = planFor(Vec1u{65536u}, 1u, 4u, 32u, 80u, 1024u, 8u, 4u);
    CHECK(narrow.numCandidates > 0u);
    for(std::size_t i = 0u; i < narrow.numCandidates; ++i)
        CHECK(narrow.candidates[i].simdWidth == 1u);
    auto const& narrowSel = narrow.candidates[narrow.selected];
    CHECK(narrowSel.simdWidth == 1u);
    CHECK(narrowSel.numPipelines >= 1u);

    // availablePipelines=1: the pipeline ladder is just {1}. Every candidate must be 1 pipeline.
    auto const singlePipe = planFor(Vec1u{65536u}, 8u, 4u, 32u, 80u, 1024u, 8u, 1u);
    CHECK(singlePipe.numCandidates > 0u);
    for(std::size_t i = 0u; i < singlePipe.numCandidates; ++i)
        CHECK(singlePipe.candidates[i].numPipelines == 1u);
    auto const& pipeSel = singlePipe.candidates[singlePipe.selected];
    CHECK(pipeSel.numPipelines == 1u);
    CHECK(pipeSel.simdWidth <= 8u);

    // Both at once: width 1 and one pipeline. The scan must still produce a valid plan.
    auto const minimal = planFor(Vec1u{65536u}, 1u, 4u, 32u, 80u, 1024u, 8u, 1u);
    CHECK(minimal.numCandidates > 0u);
    auto const& minSel = minimal.candidates[minimal.selected];
    CHECK(minSel.simdWidth == 1u);
    CHECK(minSel.numPipelines == 1u);
    CHECK(minSel.elementsPerThread == 1u);
}

TEST_CASE("totalElementCount saturates instead of wrapping", "[transform][heuristic]")
{
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();

    // 1D: exact product.
    CHECK(heuristic::totalElementCount(Vec1u{1024u}) == 1024u);
    // 2D: exact product.
    CHECK(heuristic::totalElementCount(Vec2u{64u, 256u}) == 16384u);
    // 3D: exact product.
    CHECK(heuristic::totalElementCount(Vec3u{64u, 128u, 256u}) == 2'097'152u);

    // Overflow: the product must saturate at max, not wrap to zero.
    CHECK(heuristic::totalElementCount(Vec1u64{max}) == max);
    CHECK(heuristic::totalElementCount(Vec2u64{max, 2u}) == max);
    CHECK(heuristic::totalElementCount(Vec3u64{max, 2u, 3u}) == max);
    // A dimension of one leaves the product unchanged.
    CHECK(heuristic::totalElementCount(Vec2u{1u, 4096u}) == 4096u);
}

TEST_CASE("preferTransformCandidate orders candidates correctly", "[transform][heuristic]")
{
    using C = heuristic::TransformCandidate<Vec1u>;

    // Saturating candidate always beats non-saturating.
    C sat{};
    sat.saturates = true;
    sat.simdWidth = 1u;
    sat.numPipelines = 1u;
    sat.elementsPerThread = 1u;
    C nonSat{};
    nonSat.saturates = false;
    nonSat.simdWidth = 16u;
    nonSat.numPipelines = 4u;
    nonSat.elementsPerThread = 64u;
    CHECK(heuristic::preferTransformCandidate(sat, nonSat));
    CHECK_FALSE(heuristic::preferTransformCandidate(nonSat, sat));

    // Among saturating: wider SIMD width wins.
    C satWide{};
    satWide.saturates = true;
    satWide.simdWidth = 8u;
    satWide.numPipelines = 1u;
    C satNarrow{};
    satNarrow.saturates = true;
    satNarrow.simdWidth = 4u;
    satNarrow.numPipelines = 1u;
    CHECK(heuristic::preferTransformCandidate(satWide, satNarrow));
    CHECK_FALSE(heuristic::preferTransformCandidate(satNarrow, satWide));

    // Among saturating, same width: fewer pipelines wins.
    C satFewPipes{};
    satFewPipes.saturates = true;
    satFewPipes.simdWidth = 8u;
    satFewPipes.numPipelines = 1u;
    C satManyPipes{};
    satManyPipes.saturates = true;
    satManyPipes.simdWidth = 8u;
    satManyPipes.numPipelines = 2u;
    CHECK(heuristic::preferTransformCandidate(satFewPipes, satManyPipes));
    CHECK_FALSE(heuristic::preferTransformCandidate(satManyPipes, satFewPipes));

    // Among non-saturating: fewer elements per thread wins.
    C nonSatFew{};
    nonSatFew.saturates = false;
    nonSatFew.simdWidth = 4u;
    nonSatFew.numPipelines = 1u;
    nonSatFew.elementsPerThread = 4u;
    C nonSatMany{};
    nonSatMany.saturates = false;
    nonSatMany.simdWidth = 8u;
    nonSatMany.numPipelines = 1u;
    nonSatMany.elementsPerThread = 8u;
    CHECK(heuristic::preferTransformCandidate(nonSatFew, nonSatMany));
    CHECK_FALSE(heuristic::preferTransformCandidate(nonSatMany, nonSatFew));

    // Among non-saturating, same elements: narrower SIMD width wins.
    C nonSatNarrow{};
    nonSatNarrow.saturates = false;
    nonSatNarrow.simdWidth = 4u;
    nonSatNarrow.numPipelines = 1u;
    nonSatNarrow.elementsPerThread = 4u;
    C nonSatWide{};
    nonSatWide.saturates = false;
    nonSatWide.simdWidth = 8u;
    nonSatWide.numPipelines = 1u;
    nonSatWide.elementsPerThread = 4u;
    CHECK(heuristic::preferTransformCandidate(nonSatNarrow, nonSatWide));
    CHECK_FALSE(heuristic::preferTransformCandidate(nonSatWide, nonSatNarrow));

    // Among non-saturating, same elements and width: fewer pipelines wins.
    C nonSatFewP{};
    nonSatFewP.saturates = false;
    nonSatFewP.simdWidth = 4u;
    nonSatFewP.numPipelines = 1u;
    nonSatFewP.elementsPerThread = 4u;
    C nonSatManyP{};
    nonSatManyP.saturates = false;
    nonSatManyP.simdWidth = 4u;
    nonSatManyP.numPipelines = 2u;
    nonSatManyP.elementsPerThread = 4u;
    CHECK(heuristic::preferTransformCandidate(nonSatFewP, nonSatManyP));
    CHECK_FALSE(heuristic::preferTransformCandidate(nonSatManyP, nonSatFewP));
}

TEST_CASE("selectPreferredTransformCandidate raises elements per thread", "[transform][heuristic]")
{
    using C = heuristic::TransformCandidate<Vec1u>;

    // Three candidates: 1, 2, and 4 elements per thread.
    C c1{};
    c1.simdWidth = 1u;
    c1.numPipelines = 1u;
    c1.elementsPerThread = 1u;
    c1.totalFrames = 256u;
    C c2{};
    c2.simdWidth = 2u;
    c2.numPipelines = 1u;
    c2.elementsPerThread = 2u;
    c2.totalFrames = 128u;
    C c4{};
    c4.simdWidth = 4u;
    c4.numPipelines = 1u;
    c4.elementsPerThread = 4u;
    c4.totalFrames = 64u;
    std::array<C, 3> candidates{c1, c2, c4};

    // Preferred limit 4, min frames 64: raises from 1 to 4.
    auto const sel1 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 4u, 64u);
    CHECK(sel1.has_value());
    CHECK(candidates[*sel1].elementsPerThread == 4u);

    // Preferred limit 2, min frames 64: raises from 1 to 2.
    auto const sel2 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 2u, 64u);
    CHECK(sel2.has_value());
    CHECK(candidates[*sel2].elementsPerThread == 2u);

    // Preferred limit 4, min frames 128: 4 would leave 64 frames, below 128.
    // 2 has 128 frames >= 128, so it raises to 2.
    auto const sel3 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 4u, 128u);
    CHECK(sel3.has_value());
    CHECK(candidates[*sel3].elementsPerThread == 2u);

    // Already at the best: current is c4, preferred 4, min frames 64.
    // No candidate has more elements per thread, so no raise.
    auto const sel4 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 2u, 4u, 64u);
    CHECK_FALSE(sel4.has_value());

    // Preferred limit 0: disabled, no raise.
    auto const sel5 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 0u, 0u);
    CHECK_FALSE(sel5.has_value());

    // Fallback: preferred limit 4 fails (min frames 128), fallback limit 2, min frames 32.
    // 2 has 128 frames >= 32, so the fallback raises to 2.
    auto const sel6
        = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 4u, 128u, 2u, 32u);
    CHECK(sel6.has_value());
    CHECK(candidates[*sel6].elementsPerThread == 2u);

    // Fallback disabled (limit 0): preferred 4 with min 128 still raises to 2.
    auto const sel7
        = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 0u, 4u, 128u, 0u, 0u);
    CHECK(sel7.has_value());
    CHECK(candidates[*sel7].elementsPerThread == 2u);

    // Empty candidates: no raise.
    std::span<C const> empty{};
    auto const sel8 = heuristic::selectPreferredTransformCandidate(empty, 0u, 4u, 64u);
    CHECK_FALSE(sel8.has_value());

    // Out-of-range current: no raise.
    auto const sel9 = heuristic::selectPreferredTransformCandidate(std::span<C const>{candidates}, 99u, 4u, 64u);
    CHECK_FALSE(sel9.has_value());
}

TEST_CASE("makeTransformPipeLadder appends non-power-of-two available count", "[transform][heuristic]")
{
    // The ladder appends the available count as the final rung when it is not a power of two.
    // 13 = 8 (last power of two) + 13 (appended). 7 = 4 (last power of two) + 7 (appended).
    // 9 = 8 (last power of two) + 9 (appended). 10 = 8 (last power of two) + 10 (appended).
    // 11 = 8 (last power of two) + 11 (appended). 12 = 8 (last power of two) + 12 (appended).
    // 14 = 8 (last power of two) + 14 (appended). 15 = 8 (last power of two) + 15 (appended).
    auto const checkLadder = [](uint32_t available, std::vector<uint32_t> const& expected)
    {
        auto const ladder = heuristic::makeTransformPipeLadder(available);
        REQUIRE(ladder.size == static_cast<uint32_t>(expected.size()));
        for(std::size_t i = 0u; i < expected.size(); ++i)
            CHECK(ladder.values[i] == expected[i]);
    };

    checkLadder(7u, {1u, 2u, 4u, 7u});
    checkLadder(9u, {1u, 2u, 4u, 8u, 9u});
    checkLadder(10u, {1u, 2u, 4u, 8u, 10u});
    checkLadder(11u, {1u, 2u, 4u, 8u, 11u});
    checkLadder(12u, {1u, 2u, 4u, 8u, 12u});
    checkLadder(13u, {1u, 2u, 4u, 8u, 13u});
    checkLadder(14u, {1u, 2u, 4u, 8u, 14u});
    checkLadder(15u, {1u, 2u, 4u, 8u, 15u});
}
