/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Assert.hpp"
#include "alpaka/onHost/internal/interface.hpp"
#include "alpaka/tag.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

#if defined(ALPAKA_TRANSFORM_TUNING)
#    include <cstdlib>
#endif

namespace alpaka::onHost::internal
{
    /** Upper bound for the compile-time pipeline ladder.
     *
     * The real backend pipeline counts are small (1, 2, 4 or 8). The bound keeps the template recursion that
     * builds the concurrency-byte list finite even for a hostile override of a backend pipeline count.
     */
    inline constexpr uint32_t transformMaxPipelines = 64u;
    inline constexpr std::size_t transformMaxPipeLadderLength = 40u;

    /** Compile-time bounds for the candidate scan.
     *
     * The width ladder has at most one rung per bit of the SIMD element count, the pipeline ladder at most one rung
     * per supported power of two. Both bounds are compile-time constants, so the scan uses a fixed array instead of
     * a heap allocation in the per-call planning path.
     */
    inline constexpr std::size_t transformMaxWidthRungs = 16u;
    inline constexpr std::size_t transformMaxPipelineRungs = 8u;
    inline constexpr std::size_t transformMaxCandidates = transformMaxWidthRungs * transformMaxPipelineRungs;
    static_assert(transformMaxPipelineRungs <= transformMaxPipeLadderLength);

    /** Count the width ladder rungs from fullSimdWidth down to 1 by halving.
     *
     * The scan descends the width ladder by halving from fullSimdWidth to 1, giving log2(fullSimdWidth) + 1
     * rungs for a power-of-two width. This bound ensures the fixed candidate array is large enough for the
     * widest configuration the dispatch can instantiate.
     */
    inline constexpr std::size_t maxSimdWidthRungs(uint32_t fullSimdWidth)
    {
        std::size_t rungs = 0u;
        for(uint32_t w = std::max<uint32_t>(1u, fullSimdWidth);; w /= 2u)
        {
            ++rungs;
            if(w == 1u)
                break;
        }
        return rungs;
    }

    /* The widest SIMD width the dispatch can instantiate is 32 (AVX-512 float). At that width the ladder has
     * 6 rungs (32, 16, 8, 4, 2, 1) and the pipeline ladder has at most 8, giving 48 candidates. The fixed
     * array holds 128, so the scan can never overflow.
     *
     * The second assert generalizes the bound: for any SIMD width, the rung count times the pipeline ladder
     * must fit in the array. At the maximum supported width (transformMaxPipelines = 64, 7 rungs) the product
     * is 56, still below 128. A future width of 4096 (13 rungs) would give 104, and 8192 (14 rungs) would
     * give 112, both still below 128; 16384 (15 rungs) would give 120, and 32768 (16 rungs) would hit the
     * limit. The static_assert catches any such change at compile time.
     */
    static_assert(maxSimdWidthRungs(32u) * transformMaxPipelineRungs <= transformMaxCandidates);
    static_assert(maxSimdWidthRungs(transformMaxPipelines) * transformMaxPipelineRungs <= transformMaxCandidates);

    /** Clamp a backend pipeline count into the supported ladder range. */
    constexpr uint32_t clampTransformPipelines(uint32_t availablePipelines)
    {
        return std::min<uint32_t>(std::max<uint32_t>(1u, availablePipelines), transformMaxPipelines);
    }

    /** Multiply two unsigned 64-bit values and saturate at the maximum instead of wrapping. */
    constexpr uint64_t saturatingMul(uint64_t lhs, uint64_t rhs)
    {
        if(lhs != 0u && rhs > std::numeric_limits<uint64_t>::max() / lhs)
            return std::numeric_limits<uint64_t>::max();
        return lhs * rhs;
    }

    /** Whether a device kind is a CPU-like target.
     *
     * Kept in one place because both the frame factor and the transform dispatch depend on the same classification.
     */
    template<typename T_DeviceKind>
    constexpr bool transformIsCpuKind()
    {
        using DeviceKind = std::decay_t<T_DeviceKind>;
        return std::is_same_v<DeviceKind, alpaka::deviceKind::Cpu>
               || std::is_same_v<DeviceKind, alpaka::deviceKind::NumaCpu>;
    }

    /** Largest power of two that is not larger than @p value, at least one. */
    constexpr uint64_t largestPowerOfTwo(uint64_t value)
    {
        uint64_t result = 1u;
        while(result <= value / 2u)
            result <<= 1u;
        return result;
    }

    /** Saturating product of the frame counts of a frame schedule.
     *
     * The frame counts are stored in the extent vector, so the dimension is known at compile time. A product that
     * would overflow is saturated instead of wrapping.
     */
    template<typename T_ExtentVec>
    constexpr uint64_t totalFrameCount(T_ExtentVec const& numFrames)
    {
        uint64_t result = 1u;
        for(uint32_t d = 0u; d < T_ExtentVec::dim(); ++d)
            result = saturatingMul(result, static_cast<uint64_t>(numFrames[d]));
        return result;
    }

    /** Saturating product of the problem extents.
     *
     * The work size decides whether the CPU AVX-512 frame target is worth its extra frames.
     */
    template<typename T_ExtentVec>
    constexpr uint64_t totalElementCount(T_ExtentVec const& extentMd)
    {
        uint64_t result = 1u;
        for(uint32_t d = 0u; d < T_ExtentVec::dim(); ++d)
            result = saturatingMul(result, static_cast<uint64_t>(extentMd[d]));
        return result;
    }

    /** Ladder of pipeline counts derived from the backend's available count.
     *
     * The ladder contains the powers of two 1, 2, 4, ... up to the available count. If the available count is not a
     * power of two, it is appended as the final rung. The value one is always present, so the single-pipeline
     * configuration is always a candidate.
     */
    struct TransformPipeLadder
    {
        std::array<uint32_t, transformMaxPipeLadderLength> values{};
        uint32_t size{};
    };

    constexpr TransformPipeLadder makeTransformPipeLadder(uint32_t availablePipelines)
    {
        TransformPipeLadder ladder{};
        uint32_t const available = std::max<uint32_t>(1u, availablePipelines);

        uint32_t pipe = 1u;
        while(pipe <= available && ladder.size < transformMaxPipeLadderLength)
        {
            ladder.values[ladder.size] = pipe;
            ++ladder.size;
            if(pipe > available / 2u)
                break;
            pipe *= 2u;
        }

        if(ladder.size == 0u)
        {
            ladder.values[0] = 1u;
            ladder.size = 1u;
        }
        else if(ladder.values[ladder.size - 1u] != available && ladder.size < transformMaxPipeLadderLength)
        {
            ladder.values[ladder.size] = available;
            ++ladder.size;
        }
        return ladder;
    }

    template<typename T_Sequence, uint32_t T_width, uint32_t T_typeSize, uint32_t T_availablePipelines>
    struct ContinueTransformConcurrencyWidths;

    /** Compile-time list of the concurrency byte budgets that the transform dispatch may instantiate.
     *
     * For every SIMD width from @p T_width down to one, the byte budget @c width * typeSize * pipelines is emitted
     * for every rung of the pipeline ladder. The enumeration matches makeTransformPlan() exactly, so the runtime
     * selection can never dispatch a byte budget that was not instantiated.
     */
    template<
        uint32_t T_width,
        uint32_t T_typeSize,
        uint32_t T_availablePipelines,
        uint32_t T_pipe = 1u,
        uint32_t... T_bytes>
    struct MakeConcurrencyBytes;

    template<
        uint32_t T_width,
        uint32_t T_typeSize,
        uint32_t T_availablePipelines,
        uint32_t T_pipe,
        uint32_t... T_bytes>
    requires(T_width != 0u && T_pipe <= T_availablePipelines)
    struct MakeConcurrencyBytes<T_width, T_typeSize, T_availablePipelines, T_pipe, T_bytes...>
    {
        using type = typename MakeConcurrencyBytes<
            T_width,
            T_typeSize,
            T_availablePipelines,
            T_pipe * 2u,
            T_bytes...,
            static_cast<uint32_t>(static_cast<uint64_t>(T_width) * T_typeSize * T_pipe)>::type;
    };

    template<
        uint32_t T_width,
        uint32_t T_typeSize,
        uint32_t T_availablePipelines,
        uint32_t T_pipe,
        uint32_t... T_bytes>
    requires(T_width != 0u && T_pipe > T_availablePipelines)
    struct MakeConcurrencyBytes<T_width, T_typeSize, T_availablePipelines, T_pipe, T_bytes...>
    {
    private:
        /* The last emitted rung is either the available count itself (a power of two) or the previous power of two
         * that is smaller than the available count. Only the latter case still needs the available value.
         * At this terminal call T_pipe == 2 * T_availablePipelines; both are powers of two after
         * clampTransformPipelines(), so the division recovers the available count exactly. */
        static constexpr bool terminalAlreadyEmitted = (T_pipe / 2u == T_availablePipelines);
        using accumulated = std::conditional_t<
            terminalAlreadyEmitted,
            std::integer_sequence<uint32_t, T_bytes...>,
            std::integer_sequence<
                uint32_t,
                T_bytes...,
                static_cast<uint32_t>(static_cast<uint64_t>(T_width) * T_typeSize * T_availablePipelines)>>;

    public:
        using type =
            typename ContinueTransformConcurrencyWidths<accumulated, T_width, T_typeSize, T_availablePipelines>::type;
    };

    template<uint32_t T_typeSize, uint32_t T_availablePipelines, uint32_t T_pipe, uint32_t... T_bytes>
    struct MakeConcurrencyBytes<0u, T_typeSize, T_availablePipelines, T_pipe, T_bytes...>
    {
        using type = std::integer_sequence<uint32_t, T_bytes...>;
    };

    template<uint32_t... T_bytes, uint32_t T_width, uint32_t T_typeSize, uint32_t T_availablePipelines>
    struct ContinueTransformConcurrencyWidths<
        std::integer_sequence<uint32_t, T_bytes...>,
        T_width,
        T_typeSize,
        T_availablePipelines>
    {
        using type =
            typename MakeConcurrencyBytes<T_width / 2u, T_typeSize, T_availablePipelines, 1u, T_bytes...>::type;
    };

    /** Compile-time frame-count factor for a device kind and SIMD register width.
     *
     * GPU-like devices multiply the scheduling unit count by sixteen to keep enough independent frames in flight.
     * The value sixteen comes from a cross-device scan (GH200, 2080 Ti, GV100, V100, Radeon VII, Arc) and does not
     * depend on the vendor. CPU-like devices use one frame per scheduling unit for AVX2-sized (32-byte) vectors.
     * AVX-512-sized and narrow (16-byte, for example NEON or SSE) vectors need the same high target to reach the
     * frame count where load balance pays off; the caller guards the CPU case by the amount of work. The factor can
     * be overridden for experiments with the ALPAKA_TRANSFORM_FRAME_FACTOR compile-time macro.
     */
    template<typename T_DeviceKind>
    constexpr uint64_t transformFrameFactor(uint32_t simdBytes)
    {
        static_cast<void>(simdBytes);
#if defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
        return static_cast<uint64_t>(ALPAKA_TRANSFORM_FRAME_FACTOR);
#else
        if constexpr(transformIsCpuKind<T_DeviceKind>())
            return (simdBytes >= 64u || simdBytes <= 16u) ? 16u : 1u;
        else
            return 16u;
#endif
    }

    /** Frame factor for a concrete problem.
     *
     * AVX2-sized CPU vectors keep one frame per scheduling unit at every size. AVX-512-sized CPU vectors start at
     * one frame for small problems and then scale with the work per core: one doubling per doubling of
     * `totalElements / (8 * MP)`, with no floor above one. The upper clamp is 32 below 32768 elements and 64 from
     * 32768. On the 28-core Xeon W-2175 this picks 8 at n=2048, 16 at n=4096, 32 from n=8192, and 64 from n=32768;
     * on the 48-core Gold 6136 it picks 4, 8, 16, and 64 at n=2048/4096/8192/32768. The higher large-grid cap lifts
     * the Xeon W-2175 by 3.6% at n=32768 and 4.7% at n=65536; the Gold 6136 is neutral at both sizes. Below 32768
     * elements the cap of 32 is required: factor 64 regressed the Gold 6136 by 38% at n=16384.
     *
     * A 144-thread Sapphire Rapids host needs one or two frames at n=2048/4096, not four: the old floor of four
     * cost 2.1x at n=2048 (0.94 -> 0.45 ms) and 17% at n=4096 (1.01 -> 0.83 ms). The scaling now returns one when
     * `totalElements / (8 * MP)` is one, and the 28-/48-core CPUs keep their factors because their scaled values
     * are already at least four.
     *
     * Narrow 16-byte CPU vectors use a steeper extent ramp: one doubling per 256 elements, starting at eight. The
     * cap is 32 below 32 scheduling units and 64 at 32 or more, because a low-core CPU saturates its frame
     * parallelism earlier. On the 72-core GH200 CPU this picks 8, 16, 32, 64, 64 and 64 at
     * n=2048/4096/8192/16384/32768/65536. On a 14-thread SSE host it picks 8, 16, 32, 32, 32 and 32 at the same
     * sizes. Below 2048 elements the extra frames only add overhead. GPU-like devices always use their compile-time
     * factor.
     */
    template<typename T_DeviceKind>
    constexpr uint64_t transformFrameFactorForExtent(
        uint32_t simdBytes,
        uint64_t totalElements,
        uint64_t multiProcessorCount)
    {
        uint64_t const factor = transformFrameFactor<T_DeviceKind>(simdBytes);
#if defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
        return factor;
#else
        if constexpr(transformIsCpuKind<T_DeviceKind>())
        {
            if(factor <= 1u || totalElements < 2048u)
                return 1u;
            if(simdBytes >= 64u)
            {
                uint64_t const workPerCore
                    = totalElements / std::max<uint64_t>(1u, saturatingMul(8u, multiProcessorCount));
                uint64_t const scaled = largestPowerOfTwo(std::max<uint64_t>(1u, workPerCore));
                uint64_t const maxFactor = totalElements >= 32768u ? 64u : 32u;
                return std::clamp<uint64_t>(scaled, 1u, maxFactor);
            }
            uint64_t const scaled = largestPowerOfTwo(std::max<uint64_t>(1u, totalElements / 256u));
            uint64_t const maxFactor = multiProcessorCount >= 32u ? 64u : 32u;
            return std::clamp<uint64_t>(scaled, 8u, maxFactor);
        }
        return factor;
#endif
    }

    /** Frame factor for the final frame schedule.
     *
     * Candidate selection and block shape are separate decisions. GPU-like devices select the narrow candidate
     * (many independent frames) but then use a larger frame extent and fewer blocks for memory throughput. CPU-like
     * devices keep the selection factor, which already produced the best load balance.
     */
    template<typename T_DeviceKind>
    constexpr uint64_t transformScheduleFrameFactorForExtent(uint64_t totalElements, uint64_t selectionFactor)
    {
        static_cast<void>(totalElements);
#if defined(ALPAKA_TRANSFORM_FRAME_FACTOR)
        return selectionFactor;
#else
        if constexpr(transformIsCpuKind<T_DeviceKind>())
            return selectionFactor;
        else if constexpr(std::is_same_v<T_DeviceKind, alpaka::deviceKind::IntelGpu>)
        {
            static_cast<void>(selectionFactor);
            /* Intel GPUs reach their best block shape with many small blocks, but the extent must stay large
             * enough while the grid is small. Start at a factor of four and double it per doubling of the work
             * above 8192 elements, capped at 32. On the Arc A770 this keeps a frame extent near 64: n=8192..12288
             * use 4, n=16384..24576 use 8, n=32768..49152 use 16, and n=65536 uses 32. Each step is the measured
             * best; a constant 32 regressed n=8192 by 15% and n=16384 by 13%. */
            uint64_t const chunks = std::max<uint64_t>(1u, totalElements / 8192u);
            uint64_t const steps = largestPowerOfTwo(chunks);
            return std::min<uint64_t>(32u, saturatingMul(4u, steps));
        }
        else
        {
            static_cast<void>(selectionFactor);
            return 4u;
        }
#endif
    }

    /** Largest SIMD width rung selection may use for a device kind.
     *
     * The oneAPI Intel GPU paths with a 4-wide float vector are 60-190x slower than width one on the Arc A770 for
     * the miniBUDE transform at n=1024..65536. The width-one kernel keeps the same total work with scalar loads and
     * restores the expected throughput, so IntelGpu selects from the width-one rung. Other device kinds keep the full
     * width ladder.
     */
    template<typename T_DeviceKind>
    constexpr uint32_t transformMaxSelectedSimdWidth(uint32_t fullSimdWidth)
    {
        if constexpr(std::is_same_v<T_DeviceKind, alpaka::deviceKind::IntelGpu>)
            return 1u;
        else
            return fullSimdWidth;
    }

    /** Device-preferred elements per thread for GPU-like devices.
     *
     * Elements per thread should grow with the number of threads a device can hold in flight. Devices with more
     * resident threads (multiProcessorCount * warpSize) need more work per thread to amortize indexing, but only
     * while the grid stays wide enough. The reference point is one element per thread per 2048 resident threads;
     * the result is rounded to the nearest power of two because the candidate ladder only contains powers of two.
     * The value is clamped to at least two elements per thread for GPUs: every measured GPU loses throughput with
     * one element per thread once the problem is large enough.
     *
     * Cross-device check at n=65536: MI250X (110 CUs, wave64) -> 4, Radeon VII (60 CUs, wave64) -> 2,
     * GH200 (132 SMs, warp32) -> 2, H100 PCIe (114 SMs, warp32) -> 2, V100 (80 SMs, warp32) -> 2.
     */
    constexpr uint32_t transformPreferredElementsPerThread(uint64_t warpSize, uint64_t multiProcessorCount)
    {
        if(warpSize == 0u || multiProcessorCount == 0u)
            return 1u;

        uint64_t const residentThreads = saturatingMul(warpSize, multiProcessorCount);
        uint64_t const referenceThreads = 2048u;
        uint64_t const ratio = residentThreads / referenceThreads;
        uint32_t result = static_cast<uint32_t>(largestPowerOfTwo(ratio));

        /* Round up when the ratio is closer to the next power of two (threshold sqrt(2) in log space, here 3/2). */
        if(result < ratio && residentThreads > (static_cast<uint64_t>(result) * 3u * referenceThreads) / 2u)
            result *= 2u;

        return std::max<uint32_t>(2u, result);
    }

    /** Runtime tuning knobs for the candidate scan.
     *
     * The defaults are empty and leave production behaviour unchanged. They are only populated from the environment
     * when ALPAKA_TRANSFORM_TUNING is defined.
     */
    struct TransformTuning
    {
        std::optional<uint32_t> forceWidth;
        std::optional<uint32_t> forcePipes;
        std::optional<uint64_t> frameFactor;
        std::optional<uint64_t> scheduleFactor;
    };

    /** Clamp a forced pipeline count to the kernels the dispatch actually instantiates.
     *
     * A forced count above the CPU instantiation budget has no matching candidate. The scan would fall back to the
     * full ladder for an absent count, but a count that exists in the ladder but was not instantiated would dispatch
     * an empty pack. Clamp it before the scan.
     */
    inline constexpr TransformTuning clampTransformTuningToPipelines(TransformTuning tuning, uint32_t maxPipelines)
    {
        if(tuning.forcePipes.has_value() && *tuning.forcePipes > maxPipelines)
            tuning.forcePipes = maxPipelines;
        return tuning;
    }

#if defined(ALPAKA_TRANSFORM_TUNING)
    inline std::optional<uint64_t> transformEnvUint64(char const* name)
    {
        char const* const value = std::getenv(name);
        if(value == nullptr || value[0] == '\0')
            return std::nullopt;
        char* end = nullptr;
        unsigned long long const parsed = std::strtoull(value, &end, 10);
        if(end == value)
            return std::nullopt;
        return static_cast<uint64_t>(parsed);
    }

    /** Read the experimental transform tuning overrides from the environment. */
    inline TransformTuning readTransformTuning()
    {
        TransformTuning tuning{};
        if(auto const value = transformEnvUint64("ALPAKA_TRANSFORM_FORCE_WIDTH"))
            tuning.forceWidth = static_cast<uint32_t>(*value);
        if(auto const value = transformEnvUint64("ALPAKA_TRANSFORM_FORCE_PIPES"))
            tuning.forcePipes = static_cast<uint32_t>(*value);
        if(auto const value = transformEnvUint64("ALPAKA_TRANSFORM_FRAME_FACTOR"))
            tuning.frameFactor = *value;
        if(auto const value = transformEnvUint64("ALPAKA_TRANSFORM_SCHEDULE_FACTOR"))
            tuning.scheduleFactor = *value;
        return tuning;
    }
#endif

    /** One candidate SIMD width / pipeline combination together with its frame schedule.
     *
     * frameExtents and numFrames hold the selection-target schedule computed during the scan. When the
     * schedule target equals the selection target (the CPU default), the plan reuses these values instead
     * of recomputing the schedule. The GPU path uses a different schedule factor and recomputes.
     */
    template<typename T_ExtentVec>
    struct TransformCandidate
    {
        uint32_t simdWidth;
        uint32_t numPipelines;
        uint32_t elementsPerThread;
        uint32_t concurrencyBytes;
        uint64_t totalFrames;
        bool saturates;
        T_ExtentVec frameExtents = T_ExtentVec::fill(0);
        T_ExtentVec numFrames = T_ExtentVec::fill(0);
    };

    /** Complete candidate scan and the selected candidate. */
    template<typename T_ExtentVec>
    struct TransformPlan
    {
        std::array<TransformCandidate<T_ExtentVec>, transformMaxCandidates> candidates;
        std::size_t numCandidates{};
        std::size_t selected{};
        uint64_t targetFrames{};
        uint64_t scheduleTargetFrames{};
        uint64_t saturationTarget{};
        T_ExtentVec frameExtents = T_ExtentVec::fill(0);
        T_ExtentVec numFrames = T_ExtentVec::fill(0);

        std::span<TransformCandidate<T_ExtentVec> const> candidatesView() const
        {
            return {candidates.data(), numCandidates};
        }
    };

    /** Clamp frame extents to the per-dimension device limits.
     *
     * computeSimdFrameSchedule bounds the frame-extent product, but a single slow dimension can still exceed the
     * backend's per-dimension thread limit (CUDA limits the z dimension to 64). Split the frame extent down to the
     * largest power of two that fits and raise the frame count by the same factor, which keeps the covered product
     * unchanged. The transform remainder handling covers any part that the block-grid cap drops.
     */
    template<typename T_ExtentVec, typename T_LimitVec>
    void clampFrameExtentsToDeviceLimits(
        TransformPlan<T_ExtentVec>& plan,
        T_LimitVec const& maxThreadsPerBlock,
        T_LimitVec const& maxBlocksPerGrid)
    {
        /* frameExtents, numFrames and both limit vectors use alpaka index order (z, y, x). The device-property
         * adapters reverse the CUDA/SYCL arrays into this order, so index d names the same dimension in every
         * vector. */
        for(uint32_t d = 0u; d < T_ExtentVec::dim(); ++d)
        {
            using IndexType = std::remove_reference_t<decltype(plan.frameExtents[d])>;
            uint64_t const maxThreads = std::max<uint64_t>(
                1u,
                std::min<uint64_t>(frameExtentUpperLimit, static_cast<uint64_t>(maxThreadsPerBlock[d])));
            auto const limit = static_cast<IndexType>(largestPowerOfTwo(maxThreads));
            if(plan.frameExtents[d] <= limit)
                continue;

            auto const split = static_cast<uint64_t>(plan.frameExtents[d]) / static_cast<uint64_t>(limit);
            plan.frameExtents[d] = limit;
            uint64_t const maxBlocks = std::max<uint64_t>(1u, static_cast<uint64_t>(maxBlocksPerGrid[d]));
            uint64_t const frames = std::min<uint64_t>(
                maxBlocks,
                std::max<uint64_t>(1u, saturatingMul(static_cast<uint64_t>(plan.numFrames[d]), split)));
            plan.numFrames[d] = static_cast<IndexType>(frames);
        }
    }

    /** Generic preference order for two transform candidates.
     *
     * A saturating candidate always wins. Among saturating candidates the wider SIMD width wins, then the smaller
     * pipeline count. Fewer pipelines mean fewer elements per thread and therefore more independent frames, which
     * preserves the parallelism of the previous heuristic. The wider pipeline ladder stays available for the tuning
     * scan but is not preferred by default. If nothing saturates, the candidate with the smallest elements per
     * thread wins, with the SIMD width one as the final tie-breaker. There are no vendor-specific branches.
     */
    template<typename T_ExtentVec>
    constexpr bool preferTransformCandidate(
        TransformCandidate<T_ExtentVec> const& lhs,
        TransformCandidate<T_ExtentVec> const& rhs)
    {
        if(lhs.saturates != rhs.saturates)
            return lhs.saturates;
        if(lhs.saturates)
        {
            if(lhs.simdWidth != rhs.simdWidth)
                return lhs.simdWidth > rhs.simdWidth;
            return lhs.numPipelines < rhs.numPipelines;
        }
        if(lhs.elementsPerThread != rhs.elementsPerThread)
            return lhs.elementsPerThread < rhs.elementsPerThread;
        if(lhs.simdWidth != rhs.simdWidth)
            return lhs.simdWidth < rhs.simdWidth;
        return lhs.numPipelines < rhs.numPipelines;
    }

    template<typename T_ExtentVec>
    inline bool matchesTransformTuning(TransformCandidate<T_ExtentVec> const& candidate, TransformTuning const& tuning)
    {
        if(tuning.forceWidth.has_value() && candidate.simdWidth != *tuning.forceWidth)
            return false;
        if(tuning.forcePipes.has_value() && candidate.numPipelines != *tuning.forcePipes)
            return false;
        return true;
    }

    /** Select one candidate from a scan.
     *
     * The tuning overrides restrict the scan to the forced width and/or pipeline count. When no candidate matches a
     * forced combination the whole scan is used again, so a mistyped experiment value cannot disable dispatch.
     */
    template<typename T_ExtentVec>
    inline std::size_t selectTransformCandidate(
        std::span<TransformCandidate<T_ExtentVec> const> candidates,
        TransformTuning const& tuning = {})
    {
        ALPAKA_ASSERT(!candidates.empty());
        if(candidates.empty())
            return 0u;

        std::size_t best = candidates.size();
        for(std::size_t i = 0u; i < candidates.size(); ++i)
        {
            if(!matchesTransformTuning(candidates[i], tuning))
                continue;
            if(best == candidates.size() || preferTransformCandidate(candidates[i], candidates[best]))
                best = i;
        }

        if(best == candidates.size())
        {
            best = 0u;
            for(std::size_t i = 1u; i < candidates.size(); ++i)
                if(preferTransformCandidate(candidates[i], candidates[best]))
                    best = i;
        }
        return best;
    }

    /** Raise the selected elements per thread towards a device-preferred value.
     *
     * The override only ever increases the elements per thread; it never replaces a wider selection that the
     * saturation rule already made. It is only applied when the candidate still leaves at least @p minFrames
     * frames, so a small problem keeps the parallel fallback instead of collapsing into a few wide frames.
     *
     * @return the preferred candidate index or std::nullopt when the current selection stays.
     */
    template<typename T_ExtentVec>
    inline std::optional<std::size_t> selectPreferredTransformCandidate(
        std::span<TransformCandidate<T_ExtentVec> const> candidates,
        std::size_t current,
        uint32_t preferredElementsPerThread,
        uint64_t minFrames,
        uint32_t fallbackElementsPerThread = 0u,
        uint64_t fallbackMinFrames = 0u)
    {
        if(candidates.empty() || current >= candidates.size())
            return std::nullopt;

        auto const findCandidate = [&](uint32_t limit, uint64_t frames) -> std::optional<std::size_t>
        {
            if(limit == 0u)
                return std::nullopt;
            std::optional<std::size_t> best;
            for(std::size_t i = 0u; i < candidates.size(); ++i)
            {
                auto const& candidate = candidates[i];
                if(candidate.elementsPerThread > limit)
                    continue;
                if(candidate.elementsPerThread <= candidates[current].elementsPerThread)
                    continue;
                if(candidate.totalFrames < frames)
                    continue;
                if(!best.has_value() || candidate.elementsPerThread > candidates[*best].elementsPerThread)
                    best = i;
            }
            return best;
        };

        if(auto best = findCandidate(preferredElementsPerThread, minFrames))
            return best;
        return findCandidate(fallbackElementsPerThread, fallbackMinFrames);
    }

    /** Enumerate every width/pipeline candidate for a problem and select one.
     *
     * @param extentMd problem extents
     * @param fullSimdWidth SIMD width in elements of the widest candidate
     * @param typeSize element size in bytes
     * @param warpSizeIn device warp/subgroup size
     * @param multiProcessorCountIn device scheduling-unit count
     * @param maxThreadsPerBlockIn device thread-block limit
     * @param frameFactor selection frame factor (see transformFrameFactorForExtent())
     * @param availablePipelines backend pipeline count; the pipeline ladder is derived from it
     * @param tuning optional runtime overrides for experiments
     * @param scheduleFrameFactor frame factor for the final schedule; zero keeps the selection factor
     * @param maxSimdWidth largest width the scan may select; zero keeps the full width ladder
     * @param preferredElementsPerThread device-preferred elements per thread; zero disables the override
     * @param minPreferredFrames minimum frames the preferred candidate must keep; zero disables the override
     *
     * The factor-scaled target is passed directly to computeSimdFrameSchedule(), which rounds it down to a power of
     * two internally. Selection compares against that same effective target, so a non power-of-two scheduling-unit
     * count does not force an unreachable target.
     */
    template<typename T_ExtentVec>
    TransformPlan<T_ExtentVec> makeTransformPlan(
        T_ExtentVec const& extentMd,
        uint32_t fullSimdWidth,
        uint32_t typeSize,
        uint32_t warpSizeIn,
        uint32_t multiProcessorCountIn,
        uint32_t maxThreadsPerBlockIn,
        uint64_t frameFactor,
        uint32_t availablePipelines,
        TransformTuning const& tuning = {},
        uint64_t scheduleFrameFactor = 0u,
        uint32_t maxSimdWidth = 0u,
        uint32_t preferredElementsPerThread = 0u,
        uint64_t minPreferredFrames = 0u,
        uint32_t fallbackPreferredElementsPerThread = 0u,
        uint64_t fallbackMinPreferredFrames = 0u)
    {
        TransformPlan<T_ExtentVec> plan;

        uint64_t factor = tuning.frameFactor.value_or(frameFactor);
        if(factor == 0u)
            factor = 1u;
        uint64_t const multiProcessorCount = static_cast<uint64_t>(std::max<uint32_t>(1u, multiProcessorCountIn));
        plan.targetFrames = saturatingMul(factor, multiProcessorCount);
        plan.saturationTarget = std::max<uint64_t>(1u, largestPowerOfTwo(plan.targetFrames));

        /* The selection target above chooses elementsPerThread. The frame schedule below uses a separate target so
         * the block shape can favour memory throughput. Tuning frameFactor overrides both for experiments. */
        uint64_t scheduleFactor = scheduleFrameFactor;
        if(tuning.frameFactor.has_value())
            scheduleFactor = *tuning.frameFactor;
        if(tuning.scheduleFactor.has_value())
            scheduleFactor = *tuning.scheduleFactor;
        if(scheduleFactor == 0u)
            scheduleFactor = factor;
        plan.scheduleTargetFrames = saturatingMul(scheduleFactor, multiProcessorCount);

        auto const ladder = makeTransformPipeLadder(clampTransformPipelines(availablePipelines));
        uint32_t const widthLimit = maxSimdWidth == 0u ? fullSimdWidth : std::min(fullSimdWidth, maxSimdWidth);
        uint32_t const widthStart = std::max<uint32_t>(1u, widthLimit);
        uint32_t const warpSize = std::max<uint32_t>(1u, warpSizeIn);
        uint32_t const maxThreadsPerBlock = std::max<uint32_t>(1u, maxThreadsPerBlockIn);

        for(uint32_t width = widthStart;; width /= 2u)
        {
            for(uint32_t p = 0u; p < ladder.size; ++p)
            {
                uint32_t const numPipelines = ladder.values[p];
                uint32_t const elementsPerThread = static_cast<uint32_t>(static_cast<uint64_t>(width) * numPipelines);

                /* The frame schedule and the concurrency byte budget only depend on elementsPerThread, so
                 * width/pipeline pairs with the same product are identical kernels. Widths are visited in
                 * descending order and pipelines in ascending order, so the first occurrence is already the
                 * preferred wider-width/low-pipeline representative. */
                bool duplicate = false;
                for(std::size_t i = 0u; i < plan.numCandidates; ++i)
                {
                    if(plan.candidates[i].elementsPerThread == elementsPerThread)
                    {
                        duplicate = true;
                        break;
                    }
                }
                if(duplicate)
                    continue;

                if(plan.numCandidates >= transformMaxCandidates)
                    break;

                auto const schedule = computeSimdFrameSchedule(
                    extentMd,
                    static_cast<uint64_t>(elementsPerThread),
                    warpSize,
                    plan.targetFrames,
                    maxThreadsPerBlock);
                uint64_t const totalFrames = totalFrameCount(schedule.numFrames);
                auto& candidate = plan.candidates[plan.numCandidates++];
                candidate.simdWidth = width;
                candidate.numPipelines = numPipelines;
                candidate.elementsPerThread = elementsPerThread;
                candidate.concurrencyBytes
                    = static_cast<uint32_t>(static_cast<uint64_t>(elementsPerThread) * typeSize);
                candidate.totalFrames = totalFrames;
                candidate.saturates = totalFrames >= plan.saturationTarget;
                candidate.frameExtents = schedule.frameExtents;
                candidate.numFrames = schedule.numFrames;
            }
            if(width == 1u || plan.numCandidates >= transformMaxCandidates)
                break;
        }

        plan.selected = selectTransformCandidate(plan.candidatesView(), tuning);

        bool const tuningForcesCandidate = tuning.forceWidth.has_value() || tuning.forcePipes.has_value();
        if(!tuningForcesCandidate)
        {
            if(auto const preferred = selectPreferredTransformCandidate(
                   plan.candidatesView(),
                   plan.selected,
                   preferredElementsPerThread,
                   minPreferredFrames,
                   fallbackPreferredElementsPerThread,
                   fallbackMinPreferredFrames))
                plan.selected = *preferred;
        }

        /* Only the selected candidate needs its frame schedule. Recompute it once instead of storing a schedule in
         * every candidate. */
        auto const& selectedCandidate = plan.candidates[plan.selected];

        /* The scan loop already computed the frame schedule for every candidate with the selection target.
         * When the schedule target equals the selection target (the CPU default: scheduleFactor == factor),
         * the cached result is identical to the one a second call would produce. Reuse it to save the
         * redundant computation. The GPU path uses a different schedule factor, so it falls through to
         * the second call. */
        if(plan.scheduleTargetFrames == plan.targetFrames)
        {
            plan.frameExtents = selectedCandidate.frameExtents;
            plan.numFrames = selectedCandidate.numFrames;
        }
        else
        {
            auto const selectedSchedule = computeSimdFrameSchedule(
                extentMd,
                selectedCandidate.elementsPerThread,
                warpSize,
                plan.scheduleTargetFrames,
                maxThreadsPerBlock);
            plan.frameExtents = selectedSchedule.frameExtents;
            plan.numFrames = selectedSchedule.numFrames;
        }
        return plan;
    }
} // namespace alpaka::onHost::internal
