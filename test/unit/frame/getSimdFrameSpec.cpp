/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <tuple>
#include <type_traits>

using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

namespace
{
    struct DeviceLimits
    {
        uint64_t elementsPerThread;
        uint64_t warpSize;
        uint64_t multiProcessorCount;
        uint64_t maxThreadsPerBlock;
    };

    // CUDA-like float device: SIMD width 4 * 2 pipelines, warp 32, 80 SMs, 1024 threads per block.
    constexpr DeviceLimits cudaLikeFloat{8u, 32u, 80u, 1024u};
    // Same device with 68 SMs; the power-of-two SM count is identical to 80.
    constexpr DeviceLimits cudaLikeFloat68Sms{8u, 32u, 68u, 1024u};
    // Same device with 132 SMs, to exercise a multiprocessor count that is not a power of two.
    constexpr DeviceLimits cudaLikeFloatMoreSms{8u, 32u, 132u, 1024u};
    // H100-like device with 114 SMs.
    constexpr DeviceLimits h100LikeFloat{8u, 32u, 114u, 1024u};
    // HIP-like float device: SIMD width 4 * 4 pipelines, wavefront 64, 60 or 96 CUs, 1024 threads per block.
    constexpr DeviceLimits hipLikeFloat{16u, 64u, 60u, 1024u};
    constexpr DeviceLimits hipLikeFloat96Cus{16u, 64u, 96u, 1024u};
    // Intel Arc-like device: SIMD width 4 * 4 pipelines, subgroup 32, 32 Xe-cores.
    constexpr DeviceLimits arcLikeFloat{16u, 32u, 32u, 1024u};
    // CPU-like device: warp size 1, configurable pipeline width and core count.
    constexpr DeviceLimits cpuFloatE32M32{32u, 1u, 32u, 1024u};
    constexpr DeviceLimits cpuFloatE64M24{64u, 1u, 24u, 1024u};
    constexpr DeviceLimits cpuFloatE64M28{64u, 1u, 28u, 1024u};
    constexpr DeviceLimits cpuFloatE32M64{32u, 1u, 64u, 1024u};

    template<typename T_ExtentVec>
    constexpr uint32_t fastDimOf()
    {
        return T_ExtentVec::dim() - 1u;
    }

    /** Fully covered work items of one dimension (floor for the fast SIMD dimension). */
    template<typename T_ExtentVec>
    constexpr uint64_t coveredItemCount(T_ExtentVec const& extentMd, uint64_t elementsPerThread, uint32_t dim)
    {
        if(dim == fastDimOf<T_ExtentVec>())
            return static_cast<uint64_t>(extentMd[dim]) / elementsPerThread;
        return static_cast<uint64_t>(extentMd[dim]);
    }

    /** Work items needed to cover the whole extent of one dimension (ceil for the fast SIMD dimension). */
    template<typename T_ExtentVec>
    constexpr uint64_t neededItemCount(T_ExtentVec const& extentMd, uint64_t elementsPerThread, uint32_t dim)
    {
        if(dim == fastDimOf<T_ExtentVec>())
            return (static_cast<uint64_t>(extentMd[dim]) + elementsPerThread - 1u) / elementsPerThread;
        return static_cast<uint64_t>(extentMd[dim]);
    }

    template<typename T_ExtentVec>
    auto scheduleFor(T_ExtentVec const& extentMd, DeviceLimits const& limits)
    {
        return onHost::internal::computeSimdFrameSchedule(
            extentMd,
            limits.elementsPerThread,
            limits.warpSize,
            limits.multiProcessorCount,
            limits.maxThreadsPerBlock);
    }

    void setFrameHeuristicEnv(char const* value)
    {
#if defined(_WIN32)
        _putenv_s("ALPAKA_FRAME_HEURISTIC", value);
#else
        setenv("ALPAKA_FRAME_HEURISTIC", value, 1);
#endif
    }

    void clearFrameHeuristicEnv()
    {
#if defined(_WIN32)
        _putenv_s("ALPAKA_FRAME_HEURISTIC", "");
#else
        unsetenv("ALPAKA_FRAME_HEURISTIC");
#endif
    }

    /** Check the coverage contract of the schedule.
     *
     * The frame-extent product is always bounded by the block cap. For a normal or large domain every dimension
     * satisfies frameExtent * numFrames <= covered items, so the covered element product cannot exceed the extent.
     * A tiny domain (fewer than two warps of work) may over-cover instead.
     */
    template<typename T_ExtentVec>
    void checkSchedule(
        T_ExtentVec const& extentMd,
        DeviceLimits const& limits,
        bool expectExactCoverage,
        bool expectFastExtentAtLeastWarp)
    {
        auto const schedule = scheduleFor(extentMd, limits);

        using IndexType = GetValueType_t<T_ExtentVec>;
        constexpr uint32_t dim = T_ExtentVec::dim();
        constexpr uint32_t fastDim = fastDimOf<T_ExtentVec>();
        uint64_t const cap = std::min<uint64_t>(512u, limits.maxThreadsPerBlock);

        uint64_t product = 1u;
        uint64_t neededProduct = 1u;
        for(uint32_t d = 0u; d < dim; ++d)
        {
            CHECK(schedule.frameExtents[d] > IndexType{0});
            CHECK(schedule.numFrames[d] > IndexType{0});
            CHECK(static_cast<uint64_t>(schedule.frameExtents[d]) <= cap);
            product *= static_cast<uint64_t>(schedule.frameExtents[d]);
            neededProduct *= neededItemCount(extentMd, limits.elementsPerThread, d);
        }
        CHECK(product <= cap);

        bool const tinyDomain = neededProduct < 2u * limits.warpSize;
        if(!tinyDomain)
        {
            for(uint32_t d = 0u; d < dim; ++d)
            {
                uint64_t const covered = coveredItemCount(extentMd, limits.elementsPerThread, d);
                // A fast extent shorter than one SIMD item cannot be covered exactly; skip that dimension.
                if(covered == 0u)
                    continue;
                CHECK(
                    static_cast<uint64_t>(schedule.frameExtents[d]) * static_cast<uint64_t>(schedule.numFrames[d])
                    <= covered);
            }
        }

        if(expectExactCoverage)
        {
            for(uint32_t d = 0u; d < dim; ++d)
            {
                uint64_t const covered = coveredItemCount(extentMd, limits.elementsPerThread, d);
                CHECK(
                    static_cast<uint64_t>(schedule.frameExtents[d]) * static_cast<uint64_t>(schedule.numFrames[d])
                    == covered);
            }
        }

        if(expectFastExtentAtLeastWarp)
        {
            uint64_t const fastCovered = coveredItemCount(extentMd, limits.elementsPerThread, fastDim);
            if(fastCovered >= limits.warpSize)
                CHECK(static_cast<uint64_t>(schedule.frameExtents[fastDim]) >= limits.warpSize);
        }
    }

    template<typename T_ExtentVec, typename T_ExpectedVec>
    void checkExpected(
        T_ExtentVec const& extentMd,
        DeviceLimits const& limits,
        T_ExpectedVec const& expectedExtents,
        T_ExpectedVec const& expectedNumFrames)
    {
        static_assert(T_ExtentVec::dim() == T_ExpectedVec::dim());
        auto const schedule = scheduleFor(extentMd, limits);
        for(uint32_t d = 0u; d < T_ExtentVec::dim(); ++d)
        {
            CHECK(static_cast<uint64_t>(schedule.frameExtents[d]) == static_cast<uint64_t>(expectedExtents[d]));
            CHECK(static_cast<uint64_t>(schedule.numFrames[d]) == static_cast<uint64_t>(expectedNumFrames[d]));
        }
    }
} // namespace

TEST_CASE("getSimdFrameSpec scheduling with CUDA-like constants", "[frame]")
{
    using Vec1 = Vec<uint32_t, 1>;
    using Vec2 = Vec<uint32_t, 2>;
    using Vec3 = Vec<uint32_t, 3>;

    // 1D power-of-two: exact coverage with at least one warp in the frame.
    checkSchedule(Vec1{8192u}, cudaLikeFloat, true, true);
    checkSchedule(Vec1{65536u}, cudaLikeFloat, true, true);
    checkSchedule(Vec1{262144u}, cudaLikeFloat, true, true);

    // A non power-of-two multiprocessor count only changes the target frame count.
    checkSchedule(Vec1{262144u}, cudaLikeFloatMoreSms, true, true);

    // Odd item count 8072 / 8 = 1009 (prime): the frame stays within the extent, the remainder loop covers the rest.
    checkSchedule(Vec1{8072u}, cudaLikeFloat, false, true);
    checkExpected(Vec1{8072u}, cudaLikeFloat, Vec1{32u}, Vec1{31u});

    // 2D shapes: exact coverage with a fast extent of at least one warp where the fast extent holds one.
    checkSchedule(Vec2{1024u, 1024u}, cudaLikeFloat, true, true);
    checkSchedule(Vec2{4096u, 4096u}, cudaLikeFloat, true, true);
    checkSchedule(Vec2{15u, 1024u}, cudaLikeFloat, true, true);

    // 3D: one shape needs the remainder loop, the other is exact.
    checkSchedule(Vec3{93u, 7u, 4111u}, cudaLikeFloat, false, true);
    checkSchedule(Vec3{256u, 256u, 256u}, cudaLikeFloat, true, true);

    // Non-multiple-of-E shapes and tiny domains. Tiny domains may over-cover.
    checkSchedule(Vec2{1000u, 1000u}, cudaLikeFloat, false, true);
    checkSchedule(Vec2{1u, 100u}, cudaLikeFloat, false, false);
    checkSchedule(Vec2{1u, 8u}, cudaLikeFloat, false, false);
}

TEST_CASE("getSimdFrameSpec scheduling with HIP-like constants", "[frame]")
{
    using Vec1 = Vec<uint32_t, 1>;
    using Vec2 = Vec<uint32_t, 2>;

    checkSchedule(Vec1{8192u}, hipLikeFloat, true, true);
    checkSchedule(Vec1{65536u}, hipLikeFloat, true, true);
    checkSchedule(Vec1{65536u}, hipLikeFloat96Cus, true, true);
    checkSchedule(Vec2{1024u, 1024u}, hipLikeFloat, true, true);
    checkSchedule(Vec2{4096u, 4096u}, hipLikeFloat, true, true);
}

TEST_CASE("getSimdFrameSpec matches the measured benchmark framespecs", "[frame]")
{
    using Vec1 = Vec<uint32_t, 1>;
    auto const e8192 = Vec1{8192u};
    auto const e65536 = Vec1{65536u};
    auto const e262144 = Vec1{262144u};

    // CUDA E8 W32, 80 and 68 SMs.
    checkExpected(e8192, cudaLikeFloat, Vec1{32u}, Vec1{32u});
    checkExpected(e65536, cudaLikeFloat, Vec1{128u}, Vec1{64u});
    checkExpected(e262144, cudaLikeFloat, Vec1{512u}, Vec1{64u});
    checkExpected(e8192, cudaLikeFloat68Sms, Vec1{32u}, Vec1{32u});
    checkExpected(e65536, cudaLikeFloat68Sms, Vec1{128u}, Vec1{64u});
    checkExpected(e262144, cudaLikeFloat68Sms, Vec1{512u}, Vec1{64u});

    // H100 E8 W32, 114 SMs.
    checkExpected(e8192, h100LikeFloat, Vec1{32u}, Vec1{32u});
    checkExpected(e65536, h100LikeFloat, Vec1{128u}, Vec1{64u});
    checkExpected(e262144, h100LikeFloat, Vec1{512u}, Vec1{64u});

    // HIP E16 W64, 96 and 60 CUs.
    checkExpected(e8192, hipLikeFloat96Cus, Vec1{64u}, Vec1{8u});
    checkExpected(e65536, hipLikeFloat96Cus, Vec1{64u}, Vec1{64u});
    checkExpected(e262144, hipLikeFloat96Cus, Vec1{256u}, Vec1{64u});
    checkExpected(e8192, hipLikeFloat, Vec1{64u}, Vec1{8u});
    checkExpected(e65536, hipLikeFloat, Vec1{128u}, Vec1{32u});
    checkExpected(e262144, hipLikeFloat, Vec1{512u}, Vec1{32u});

    // Intel Arc E16 W32, 32 Xe-cores.
    checkExpected(e8192, arcLikeFloat, Vec1{32u}, Vec1{16u});
    checkExpected(e65536, arcLikeFloat, Vec1{128u}, Vec1{32u});
    checkExpected(e262144, arcLikeFloat, Vec1{512u}, Vec1{32u});

    // CPU E32 M32 (warp size 1).
    checkExpected(e8192, cpuFloatE32M32, Vec1{8u}, Vec1{32u});
    checkExpected(e65536, cpuFloatE32M32, Vec1{64u}, Vec1{32u});
    checkExpected(e262144, cpuFloatE32M32, Vec1{256u}, Vec1{32u});
    // CPU E64 M24 / M28.
    checkExpected(e8192, cpuFloatE64M24, Vec1{8u}, Vec1{16u});
    checkExpected(e65536, cpuFloatE64M24, Vec1{64u}, Vec1{16u});
    checkExpected(e262144, cpuFloatE64M24, Vec1{256u}, Vec1{16u});
    checkExpected(e8192, cpuFloatE64M28, Vec1{8u}, Vec1{16u});
    checkExpected(e65536, cpuFloatE64M28, Vec1{64u}, Vec1{16u});
    checkExpected(e262144, cpuFloatE64M28, Vec1{256u}, Vec1{16u});
    // CPU E32 M64.
    checkExpected(e8192, cpuFloatE32M64, Vec1{4u}, Vec1{64u});
    checkExpected(e65536, cpuFloatE32M64, Vec1{32u}, Vec1{64u});
    checkExpected(e262144, cpuFloatE32M64, Vec1{128u}, Vec1{64u});

    // 8072 elements: CUDA 32 * 31 * 8 = 7936 <= 8072, CPU 4 * 63 * 32 = 8064 <= 8072.
    checkExpected(Vec1{8072u}, cudaLikeFloat, Vec1{32u}, Vec1{31u});
    checkExpected(Vec1{8072u}, cpuFloatE32M32, Vec1{4u}, Vec1{63u});
}

TEMPLATE_LIST_TEST_CASE("getSimdFrameSpec is bounded and keeps legacy parity", "[frame]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device computeDev = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    auto const props = computeDev.getDeviceProperties();
    uint64_t const cap = std::min<uint64_t>(512u, std::max<uint64_t>(1u, props.maxThreadsPerBlock));

    auto checkBounded = [&](auto const& extents)
    {
        auto const frameSpec = onHost::getSimdFrameSpec<float>(computeDev, exec, extents);
        auto const& frameExtents = frameSpec.getFrameExtents();
        auto const& numFrames = frameSpec.getNumFrames();
        uint64_t product = 1u;
        for(uint32_t d = 0u; d < ALPAKA_TYPEOF(frameExtents)::dim(); ++d)
        {
            CHECK(frameExtents[d] > 0);
            CHECK(numFrames[d] > 0);
            CHECK(static_cast<uint64_t>(frameExtents[d]) <= cap);
            product *= static_cast<uint64_t>(frameExtents[d]);
        }
        CHECK(product <= cap);
    };

    checkBounded(Vec<uint32_t, 1>{8192u});
    checkBounded(Vec<uint32_t, 1>{8072u});
    checkBounded(Vec<uint32_t, 2>{1024u, 1024u});
    checkBounded(Vec<uint32_t, 2>{4096u, 4096u});
    checkBounded(Vec<uint32_t, 2>{15u, 1024u});
    checkBounded(Vec<uint32_t, 3>{93u, 7u, 4111u});
    checkBounded(Vec<uint32_t, 3>{256u, 256u, 256u});
    checkBounded(Vec<uint32_t, 2>{1000u, 1000u});
    checkBounded(Vec<uint32_t, 2>{1u, 100u});
    checkBounded(Vec<uint32_t, 2>{1u, 8u});

    // ALPAKA_FRAME_HEURISTIC=old must remain the historical getFrameSpec() computation.
    auto const elementsPerFrameItem
        = static_cast<uint64_t>(alpaka::getNumElemPerThread<float>(computeDev.getApi(), computeDev.getDeviceKind()));

    char const* const previousValue = std::getenv("ALPAKA_FRAME_HEURISTIC");
    std::string const previous = previousValue != nullptr ? previousValue : "";

    auto checkLegacyParity = [&](auto const& extents)
    {
        Vec extentMd = extents;
        using IndexType = GetValueType_t<ALPAKA_TYPEOF(extentMd)>;

        setFrameHeuristicEnv("old");
        auto const legacySpec = onHost::getSimdFrameSpec<float>(computeDev, exec, extents);
        clearFrameHeuristicEnv();

        auto const expectedExtents = onHost::getFrameSpec(computeDev, exec, extents).getFrameExtents();
        auto const expectedNumFrames = divExZero(
            extentMd,
            expectedExtents * expectedExtents.fill(1).rAssign(static_cast<IndexType>(elementsPerFrameItem)));

        CHECK(legacySpec.getFrameExtents() == expectedExtents);
        CHECK(legacySpec.getNumFrames() == expectedNumFrames);
    };

    checkLegacyParity(Vec<uint32_t, 1>{8192u});
    checkLegacyParity(Vec<uint32_t, 2>{1024u, 1024u});
    checkLegacyParity(Vec<uint32_t, 2>{1000u, 1000u});
    checkLegacyParity(Vec<uint32_t, 3>{93u, 7u, 4111u});

    if(previousValue != nullptr)
        setFrameHeuristicEnv(previous.c_str());
    else
        clearFrameHeuristicEnv();
}
