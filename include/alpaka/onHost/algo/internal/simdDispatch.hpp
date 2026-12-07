/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/util.hpp"
#include "alpaka/core/Assert.hpp"
#include "alpaka/interface.hpp"
#include "alpaka/onHost/FrameSpec.hpp"
#include "alpaka/onHost/algo/internal/transformHeuristic.hpp"
#include "alpaka/onHost/interface.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace alpaka::onHost::internal
{
    /** Options for the shared SIMD frame and kernel plan.
     *
     * The defaults reproduce the transform heuristic. Algorithms may override the frame factor, the schedule
     * factor, the selected width bound, the preferred elements per thread, or cap the number of frames when their
     * launch semantics differ from a flat threadsInGrid loop.
     */
    struct SimdPlanOptions
    {
        uint64_t frameFactor = 0u;
        uint64_t scheduleFrameFactor = 0u;
        uint32_t maxSimdWidth = 0u;
        bool applyGpuPreference = true;
        uint32_t preferredElementsPerThread = 0u;
        uint64_t minPreferredFrames = 0u;
        uint32_t fallbackPreferredElementsPerThread = 0u;
        uint64_t fallbackMinPreferredFrames = 0u;
        uint64_t maxFrames = 0u;
    };

    /** Frame specification and the compile-time kernel configuration selected for it. */
    template<typename T_ExtentVec, typename T_Executor>
    struct SimdKernelPlan
    {
        using ExtentVecType = T_ExtentVec;
        using FrameSpecType = onHost::FrameSpec<T_ExtentVec, T_ExtentVec, T_Executor>;

        FrameSpecType frameSpec;
        uint32_t concurrencyBytes{};
        uint32_t simdWidth{};
        uint32_t numPipelines{};
        uint32_t elementsPerThread{};
        uint32_t fullSimdWidth{};
        uint32_t instantiationPipelineCount{};
    };

    /** Compute the shared SIMD frame and kernel plan for a problem.
     *
     * The plan is independent of the algorithm. The caller supplies the element type used by the first data source
     * so the selected SIMD width and byte budget match the kernel's SimdAlgo instantiation. Algorithm-specific
     * launch semantics are expressed through SimdPlanOptions.
     */
    template<typename T_SimdType, typename T_Device, typename T_ExtentVec>
    inline auto makeSimdKernelPlan(
        T_Device const& device,
        alpaka::concepts::Executor auto const exec,
        T_ExtentVec const& extentMd,
        SimdPlanOptions const& options = {})
    {
        using ApiType = ALPAKA_TYPEOF(alpaka::getApi(device));
        using DeviceKindType = ALPAKA_TYPEOF(alpaka::getDeviceKind(device));
        using ExecutorType = std::decay_t<ALPAKA_TYPEOF(exec)>;
        using IndexType = alpaka::GetValueType_t<T_ExtentVec>;
        constexpr uint32_t dim = T_ExtentVec::dim();
        using DecayedDeviceKind = std::decay_t<DeviceKindType>;

        constexpr uint32_t fullSimdWidth = alpaka::getArchSimdWidth<T_SimdType>(ApiType{}, DeviceKindType{});
        constexpr uint32_t availablePipelineCount
            = clampTransformPipelines(alpaka::getNumPipelines(ApiType{}, DeviceKindType{}));
        constexpr bool isCpuKind = transformIsCpuKind<DecayedDeviceKind>();
        constexpr uint32_t instantiationPipelineCount
            = isCpuKind ? std::min<uint32_t>(2u, availablePipelineCount) : availablePipelineCount;

        auto const props = device.getDeviceProperties();
        uint32_t const numSm = std::max<uint32_t>(1u, props.multiProcessorCount);
        uint32_t const warpSize = std::max<uint32_t>(1u, props.warpSize);
        uint32_t const maxThreadsPerBlock = std::max<uint32_t>(1u, props.maxThreadsPerBlock);

        uint64_t const totalElements = totalElementCount(extentMd);
        uint64_t const simdBytes = static_cast<uint64_t>(fullSimdWidth) * static_cast<uint64_t>(sizeof(T_SimdType));
        uint64_t const frameFactor = options.frameFactor != 0u ? options.frameFactor
                                                               : transformFrameFactorForExtent<DecayedDeviceKind>(
                                                                     static_cast<uint32_t>(simdBytes),
                                                                     totalElements,
                                                                     static_cast<uint64_t>(numSm));
        uint64_t const scheduleFrameFactor
            = options.scheduleFrameFactor != 0u
                  ? options.scheduleFrameFactor
                  : transformScheduleFrameFactorForExtent<DecayedDeviceKind>(totalElements, frameFactor);
        uint32_t const maxSimdWidth = options.maxSimdWidth != 0u
                                          ? std::min<uint32_t>(options.maxSimdWidth, fullSimdWidth)
                                          : transformMaxSelectedSimdWidth<DecayedDeviceKind>(fullSimdWidth);

        constexpr bool isIntelGpu = std::is_same_v<DecayedDeviceKind, alpaka::deviceKind::IntelGpu>;
        uint32_t preferredElementsPerThread = 0u;
        uint64_t minPreferredFrames = 0u;
        uint32_t fallbackPreferredElementsPerThread = 0u;
        uint64_t fallbackMinPreferredFrames = 0u;
        if(options.applyGpuPreference && !isCpuKind && !isIntelGpu)
        {
            preferredElementsPerThread = transformPreferredElementsPerThread(warpSize, numSm);
            minPreferredFrames = saturatingMul(2u, static_cast<uint64_t>(numSm));
            if(warpSize < 64u)
            {
                minPreferredFrames = std::max<uint64_t>(minPreferredFrames, 1024u);
            }
            else
            {
                fallbackPreferredElementsPerThread = std::max<uint32_t>(1u, preferredElementsPerThread / 2u);
                fallbackMinPreferredFrames = static_cast<uint64_t>(std::max<uint32_t>(1u, numSm));
            }
        }

        if(options.preferredElementsPerThread != 0u)
            preferredElementsPerThread = options.preferredElementsPerThread;
        if(options.minPreferredFrames != 0u)
            minPreferredFrames = options.minPreferredFrames;
        if(options.fallbackPreferredElementsPerThread != 0u)
            fallbackPreferredElementsPerThread = options.fallbackPreferredElementsPerThread;
        if(options.fallbackMinPreferredFrames != 0u)
            fallbackMinPreferredFrames = options.fallbackMinPreferredFrames;

        TransformTuning tuning{};
#if defined(ALPAKA_TRANSFORM_TUNING)
        tuning = readTransformTuning();
        if(isCpuKind)
            tuning = clampTransformTuningToPipelines(tuning, instantiationPipelineCount);
#endif

        auto plan = makeTransformPlan(
            extentMd,
            fullSimdWidth,
            static_cast<uint32_t>(sizeof(T_SimdType)),
            warpSize,
            numSm,
            maxThreadsPerBlock,
            frameFactor,
            availablePipelineCount,
            tuning,
            scheduleFrameFactor,
            maxSimdWidth,
            preferredElementsPerThread,
            minPreferredFrames,
            fallbackPreferredElementsPerThread,
            fallbackMinPreferredFrames);

        clampFrameExtentsToDeviceLimits(
            plan,
            props.template getMaxThreadsPerBlock<dim>(),
            props.template getMaxBlocksPerGrid<dim>());

        if(options.maxFrames != 0u)
        {
            uint64_t const limit
                = std::min<uint64_t>(options.maxFrames, static_cast<uint64_t>(std::numeric_limits<IndexType>::max()));
            plan.numFrames = alpaka::api::util::adjustToLimit(plan.numFrames, static_cast<IndexType>(limit));
        }

        auto const& selected = plan.candidates[plan.selected];
        using FrameSpecType = onHost::FrameSpec<T_ExtentVec, T_ExtentVec, ExecutorType>;
        FrameSpecType frameSpec{plan.numFrames, plan.frameExtents, exec};
        static_assert(
            std::same_as<typename FrameSpecType::index_type, IndexType>,
            "SIMD frame specification index type must match the problem extent index type");

        return SimdKernelPlan<T_ExtentVec, ExecutorType>{
            frameSpec,
            selected.concurrencyBytes,
            selected.simdWidth,
            selected.numPipelines,
            selected.elementsPerThread,
            fullSimdWidth,
            instantiationPipelineCount};
    }

    /** Instantiate and enqueue the kernel matching the selected concurrency byte budget.
     *
     * The factory is called exactly once as factory.template operator()<T_concurrencyBytes>(plan). The compile-time
     * pack is derived from the same width and pipeline ladder as makeSimdKernelPlan(), so the runtime selection can
     * never dispatch a kernel that was not instantiated. CPU-like devices keep the smaller instantiation budget used
     * by transform while the runtime candidate ladder stays complete.
     */
    template<typename T_SimdType, typename T_Device, typename T_Plan, typename T_Factory>
    inline void dispatchSimdKernel(T_Device const& device, T_Plan const& plan, T_Factory&& factory)
    {
        using ApiType = ALPAKA_TYPEOF(alpaka::getApi(device));
        using DeviceKindType = ALPAKA_TYPEOF(alpaka::getDeviceKind(device));
        using DecayedDeviceKind = std::decay_t<DeviceKindType>;

        constexpr uint32_t fullSimdWidth = alpaka::getArchSimdWidth<T_SimdType>(ApiType{}, DeviceKindType{});
        constexpr uint32_t availablePipelineCount
            = clampTransformPipelines(alpaka::getNumPipelines(ApiType{}, DeviceKindType{}));
        constexpr bool isCpuKind = transformIsCpuKind<DecayedDeviceKind>();
        constexpr uint32_t instantiationPipelineCount
            = isCpuKind ? std::min<uint32_t>(2u, availablePipelineCount) : availablePipelineCount;

        auto const dispatch = [&]<uint32_t... T_bytes>(std::integer_sequence<uint32_t, T_bytes...>)
        {
            [[maybe_unused]] bool const dispatched
                = ((plan.concurrencyBytes == T_bytes ? (factory.template operator()<T_bytes>(plan), true) : false)
                   || ...);
            ALPAKA_ASSERT(dispatched);
        };

        dispatch(
            typename MakeConcurrencyBytes<
                fullSimdWidth,
                static_cast<uint32_t>(sizeof(T_SimdType)),
                instantiationPipelineCount>::type{});
    }
} // namespace alpaka::onHost::internal
