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
    // Same device with 132 SMs, to exercise a multiprocessor count that is not a power of two.
    constexpr DeviceLimits cudaLikeFloatMoreSms{8u, 32u, 132u, 1024u};
    // HIP-like float device: SIMD width 4 * 4 pipelines, wavefront 64, 60 CUs, 1024 threads per block.
    constexpr DeviceLimits hipLikeFloat{16u, 64u, 60u, 1024u};

    template<typename T_ExtentVec>
    constexpr uint64_t fastItemCount(T_ExtentVec const& extentMd, uint64_t elementsPerThread)
    {
        return (static_cast<uint64_t>(extentMd.back()) + elementsPerThread - 1u) / elementsPerThread;
    }

    /** Local copy of the getFrameSpec() frame-extent arithmetic.
     *
     * getFrameSpec() only reads the device warp size, so this lets the pure scheduling helper be tested with
     * GPU-like constants on a host build.
     */
    template<typename T_ExtentVec>
    T_ExtentVec legacyFrameExtentsFor(T_ExtentVec const& extentMd, uint64_t warpSizeIn)
    {
        using IndexType = GetValueType_t<T_ExtentVec>;
        constexpr uint32_t dim = T_ExtentVec::dim();

        IndexType const warpSize = static_cast<IndexType>(std::max<uint64_t>(1u, warpSizeIn));
        IndexType const fastDimensionInput = std::min(warpSize, extentMd.x());
        auto const roundDownToPowerOfTwo = [](IndexType value) -> IndexType
        {
            IndexType result = 1;
            while(result <= value / IndexType{2})
                result *= IndexType{2};
            return result;
        };
        T_ExtentVec frameExtents = T_ExtentVec::fill(1).rAssign(roundDownToPowerOfTwo(fastDimensionInput));
        IndexType numFrameElements = IndexType{512} / frameExtents.x();

        while(numFrameElements > IndexType{1})
        {
            uint32_t maxIdx = dim - 1u;
            IndexType maxValue = 0;
            for(uint32_t i = 0u; i < dim; ++i)
            {
                auto const value = extentMd[i] / frameExtents[i] / IndexType{2};
                if(maxValue < value)
                {
                    maxIdx = i;
                    maxValue = value;
                }
            }
            auto const canGrow = extentMd[maxIdx] / frameExtents[maxIdx] / IndexType{2};
            if(canGrow < IndexType{1})
                break;
            frameExtents[maxIdx] *= IndexType{2};
            numFrameElements /= IndexType{2};
        }
        return frameExtents;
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

    template<typename T_ExtentVec>
    void checkSchedule(
        T_ExtentVec const& extentMd,
        DeviceLimits const& limits,
        bool expectExactCoverage,
        bool expectFastExtentAtLeastWarp)
    {
        auto const legacy = legacyFrameExtentsFor(extentMd, limits.warpSize);
        auto const schedule = onHost::internal::computeSimdFrameSchedule(
            extentMd,
            legacy,
            limits.elementsPerThread,
            limits.warpSize,
            limits.multiProcessorCount,
            limits.maxThreadsPerBlock);

        using IndexType = GetValueType_t<T_ExtentVec>;
        constexpr uint32_t dim = T_ExtentVec::dim();
        constexpr uint32_t fastDim = dim - 1u;
        uint64_t const cap = std::min<uint64_t>(512u, limits.maxThreadsPerBlock);

        uint64_t product = 1u;
        for(uint32_t d = 0u; d < dim; ++d)
        {
            CHECK(schedule.frameExtents[d] > IndexType{0});
            CHECK(schedule.numFrames[d] > IndexType{0});
            CHECK(static_cast<uint64_t>(schedule.frameExtents[d]) <= cap);
            product *= static_cast<uint64_t>(schedule.frameExtents[d]);
        }
        CHECK(product <= cap);

        if(expectExactCoverage)
        {
            for(uint32_t d = 0u; d < dim; ++d)
            {
                uint64_t const items = (d == fastDim) ? fastItemCount(extentMd, limits.elementsPerThread)
                                                      : static_cast<uint64_t>(extentMd[d]);
                CHECK(
                    static_cast<uint64_t>(schedule.frameExtents[d]) * static_cast<uint64_t>(schedule.numFrames[d])
                    == items);
            }
        }

        if(expectFastExtentAtLeastWarp && fastItemCount(extentMd, limits.elementsPerThread) >= limits.warpSize)
            CHECK(static_cast<uint64_t>(schedule.frameExtents[fastDim]) >= limits.warpSize);
    }
} // namespace

TEST_CASE("getSimdFrameSpec scheduling with CUDA-like constants", "[frame]")
{
    using Vec1 = Vec<uint32_t, 1>;
    using Vec2 = Vec<uint32_t, 2>;
    using Vec3 = Vec<uint32_t, 3>;

    // 1D power-of-two: exact coverage with at least one warp in the frame.
    checkSchedule(Vec1{8192u}, cudaLikeFloat, true, true);

    // Odd item count 8072 / 8 = 1009 (prime): exact growth is impossible, bounded legacy fallback.
    checkSchedule(Vec1{8072u}, cudaLikeFloat, false, true);

    // 2D shapes: the frame-extent product must stay within the block/shared-memory cap.
    checkSchedule(Vec2{1024u, 1024u}, cudaLikeFloat, true, true);
    checkSchedule(Vec2{4096u, 4096u}, cudaLikeFloat, true, true);
    // Documented limitation: frames are consumed by the slow dimension first, so the fast extent can fall
    // below the warp size even when the fast dimension holds four warps. Exact coverage and the product
    // bound still hold.
    checkSchedule(Vec2{15u, 1024u}, cudaLikeFloat, true, false);

    // 3D: one shape uses exact-divisor growth, the other needs the bounded fallback.
    checkSchedule(Vec3{93u, 7u, 4111u}, cudaLikeFloat, false, true);
    checkSchedule(Vec3{256u, 256u, 256u}, cudaLikeFloat, true, true);

    // Non-multiple-of-E shapes and tiny domains.
    checkSchedule(Vec2{1000u, 1000u}, cudaLikeFloat, false, true);
    checkSchedule(Vec2{1u, 100u}, cudaLikeFloat, true, false);
    checkSchedule(Vec2{1u, 8u}, cudaLikeFloat, true, false);

    // A non power-of-two multiprocessor count only changes the target frame count.
    checkSchedule(Vec1{262144u}, cudaLikeFloatMoreSms, true, true);
}

TEST_CASE("getSimdFrameSpec scheduling with HIP-like constants", "[frame]")
{
    using Vec1 = Vec<uint32_t, 1>;
    using Vec2 = Vec<uint32_t, 2>;

    checkSchedule(Vec1{65536u}, hipLikeFloat, true, true);
    checkSchedule(Vec2{1024u, 1024u}, hipLikeFloat, true, true);
    checkSchedule(Vec2{4096u, 4096u}, hipLikeFloat, true, true);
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
