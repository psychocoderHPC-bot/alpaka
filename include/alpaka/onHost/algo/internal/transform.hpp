/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once


#include "alpaka/Simd.hpp"
#include "alpaka/Vec.hpp"
#include "alpaka/core/Assert.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/functor.hpp"
#include "alpaka/interface.hpp"
#include "alpaka/mem/MdSpan.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onAcc/SimdAlgo.hpp"
#include "alpaka/onHost/algo/internal/transformHeuristic.hpp"
#include "alpaka/onHost/interface.hpp"
#include "alpaka/onHost/logger/logger.hpp"
#include "alpaka/trait.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <utility>

namespace alpaka::onHost::internal
{
    /** Transform kernel specialised for one compile-time concurrency byte budget.
     *
     * The host selects the configuration and enqueues the matching kernel type.
     * There is no runtime switch inside the kernel, so the compiler can allocate
     * registers for the selected SIMD width / pipeline combination only.
     */
    template<uint32_t T_concurrencyBytes>
    struct SimdTransformKernel
    {
        ALPAKA_FN_ACC void operator()(
            onAcc::concepts::Acc auto const& acc,
            alpaka::concepts::IMdSpan auto&& output,
            auto const& func,
            alpaka::concepts::IDataSource auto&&... inputs) const
        {
            auto simdGrid = onAcc::SimdAlgo{onAcc::worker::threadsInGrid};
            auto const& extents = output.getExtents();

            if constexpr(isSpecializationOf_v<ALPAKA_TYPEOF(func), StencilFunc>)
            {
                simdGrid.template concurrent<T_concurrencyBytes>(
                    acc,
                    extents,
                    [&](auto const& acc, auto out, auto&&... in)
                    { out = callFunctor(acc, func, ALPAKA_FORWARD(in)...); },
                    ALPAKA_FORWARD(output),
                    ALPAKA_FORWARD(inputs)...);
            }
            else if constexpr(isSpecializationOf_v<ALPAKA_TYPEOF(func), ScalarFunc>)
            {
                simdGrid.template concurrent<T_concurrencyBytes>(
                    acc,
                    extents,
                    [&](auto const& acc, auto outPtr, auto const&... inPtr) constexpr
                    {
                        outPtr = loadAncExecuteScalarOp(
                            std::make_integer_sequence<uint32_t, ALPAKA_TYPEOF(outPtr)::width()>{},
                            [](alpaka::concepts::CVector auto idx,
                               auto const& acc,
                               auto&& func,
                               auto&&... data) constexpr { return callFunctor(acc, func, data[idx.x()]...); },
                            acc,
                            func,
                            inPtr.load()...);
                    },
                    ALPAKA_FORWARD(output),
                    ALPAKA_FORWARD(inputs)...);
            }
            else
            {
                simdGrid.template concurrent<T_concurrencyBytes>(
                    acc,
                    extents,
                    [&](auto const& acc, auto out, auto const&... in) { out = callFunctor(acc, func, in.load()...); },
                    ALPAKA_FORWARD(output),
                    ALPAKA_FORWARD(inputs)...);
            }
        }

        template<uint32_t... T_idx>
        ALPAKA_FN_INLINE static constexpr auto loadAncExecuteScalarOp(
            std::integer_sequence<uint32_t, T_idx...>,
            auto&& op,
            auto const& acc,
            auto&& func,
            auto&&... data)
        {
            return Simd{op(CVec<uint32_t, T_idx>{}, acc, func, data...)...};
        }
    };

    inline void transform(
        auto const& queue,
        alpaka::concepts::Executor auto const exec,
        alpaka::concepts::IMdSpan auto&& out,
        auto&& fn,
        alpaka::concepts::IDataSource auto&&... in)
    {
        auto extentMd = onHost::getExtents(out);
        using DataType = alpaka::GetValueType_t<ALPAKA_TYPEOF(out)>;
        using ExtentVecType = ALPAKA_TYPEOF(extentMd);
        auto device = queue.getDevice();
        auto const props = device.getDeviceProperties();
        using ApiType = ALPAKA_TYPEOF(alpaka::getApi(device));
        using DeviceKindType = ALPAKA_TYPEOF(alpaka::getDeviceKind(device));
        constexpr uint32_t fullSimdWidth = alpaka::getArchSimdWidth<DataType>(ApiType{}, DeviceKindType{});

        auto enqueue = [&]<uint32_t T_concurrencyBytes>(auto const& frameSpec)
        {
            queue.enqueue(
                frameSpec,
                KernelBundle{
                    SimdTransformKernel<T_concurrencyBytes>{},
                    ALPAKA_FORWARD(out),
                    ALPAKA_FORWARD(fn),
                    ALPAKA_FORWARD(in)...});
        };

        auto dispatch = [&]<uint32_t... T_bytes>(
                            std::integer_sequence<uint32_t, T_bytes...>,
                            auto const& frameSpec,
                            uint32_t bytes)
        {
            [[maybe_unused]] bool const dispatched
                = ((bytes == T_bytes ? (enqueue.template operator()<T_bytes>(frameSpec), true) : false) || ...);
            ALPAKA_ASSERT(dispatched);
        };

        constexpr bool isCpuKind = transformIsCpuKind<DeviceKindType>();
        constexpr uint32_t availablePipelineCount
            = clampTransformPipelines(alpaka::getNumPipelines(ApiType{}, DeviceKindType{}));
        constexpr uint32_t pipelineCount = availablePipelineCount;
        /* CPU selection prefers the wider SIMD width and then the smaller pipeline count for a saturating
         * candidate. A four-pipeline candidate is therefore dominated by the two-pipeline candidate with the
         * same width: it has more elements per thread and fewer frames. The extra byte budgets are unreachable
         * but still instantiate the kernel. On the 3D CPU transform this extra instantiation cost 15-20% by
         * changing the generated code of the selected kernel. Keep the full runtime ladder but only instantiate
         * the one- and two-pipeline byte budgets for CPU-like devices. */
        constexpr uint32_t instantiationPipelineCount
            = isCpuKind ? std::min<uint32_t>(2u, availablePipelineCount) : availablePipelineCount;

        uint32_t const numSm = std::max<uint32_t>(1u, props.multiProcessorCount);
        uint32_t const warpSize = std::max<uint32_t>(1u, props.warpSize);
        uint32_t const maxThreadsPerBlock = std::max<uint32_t>(1u, props.maxThreadsPerBlock);

        uint64_t const frameFactor = transformFrameFactorForExtent<std::decay_t<DeviceKindType>>(
            fullSimdWidth * static_cast<uint32_t>(sizeof(DataType)),
            totalElementCount(extentMd),
            static_cast<uint64_t>(numSm));
        uint64_t const scheduleFrameFactor = transformScheduleFrameFactorForExtent<std::decay_t<DeviceKindType>>(
            fullSimdWidth * static_cast<uint32_t>(sizeof(DataType)),
            totalElementCount(extentMd),
            static_cast<uint64_t>(numSm),
            frameFactor);
        constexpr uint32_t maxSimdWidth = transformMaxSelectedSimdWidth<std::decay_t<DeviceKindType>>(fullSimdWidth);

        constexpr bool isIntelGpuDeviceKind
            = std::is_same_v<std::decay_t<DeviceKindType>, alpaka::deviceKind::IntelGpu>;
        uint32_t preferredElementsPerThread = 0u;
        uint64_t minPreferredFrames = 0u;
        uint32_t fallbackPreferredElementsPerThread = 0u;
        uint64_t fallbackMinPreferredFrames = 0u;
        if constexpr(!isCpuKind && !isIntelGpuDeviceKind)
        {
            preferredElementsPerThread = transformPreferredElementsPerThread(warpSize, numSm);
            minPreferredFrames = saturatingMul(2u, static_cast<uint64_t>(numSm));
            /* Narrow-warp GPUs only profit from the higher element count once the grid is large: on the GH200,
             * two elements per thread wins at n=65536 but loses at n=32768 while the grid still holds 1024
             * frames. Wide-wave GPUs keep the two-frames-per-CU floor. */
            if(warpSize < 64u)
            {
                minPreferredFrames = std::max<uint64_t>(minPreferredFrames, 1024u);
            }
            else
            {
                /* Wide-wave GPUs tolerate one frame per CU once the elements per thread are halved. On the
                 * MI250X this keeps two elements per thread at n=16384 (12.9 ms) instead of one (16.4 ms) while
                 * four elements per thread would leave only 64 frames. */
                fallbackPreferredElementsPerThread = std::max<uint32_t>(1u, preferredElementsPerThread / 2u);
                fallbackMinPreferredFrames = static_cast<uint64_t>(std::max<uint32_t>(1u, numSm));
            }
        }

        TransformTuning tuning{};
#if defined(ALPAKA_TRANSFORM_TUNING)
        tuning = readTransformTuning();
        /* Clamp the forced pipeline count to the CPU instantiation budget so the dispatch byte is always
         * instantiated. A forcePipes above the budget would select a candidate whose byte is not in the
         * dispatch pack, firing the ALPAKA_ASSERT below with an unhelpful message. */
        if(isCpuKind && tuning.forcePipes.has_value() && *tuning.forcePipes > instantiationPipelineCount)
        {
            tuning.forcePipes = instantiationPipelineCount;
        }
#endif

        auto plan = makeTransformPlan(
            extentMd,
            fullSimdWidth,
            static_cast<uint32_t>(sizeof(DataType)),
            warpSize,
            numSm,
            maxThreadsPerBlock,
            frameFactor,
            pipelineCount,
            tuning,
            scheduleFrameFactor,
            maxSimdWidth,
            preferredElementsPerThread,
            minPreferredFrames,
            fallbackPreferredElementsPerThread,
            fallbackMinPreferredFrames);

        constexpr uint32_t dim = ExtentVecType::dim();
        clampFrameExtentsToDeviceLimits(
            plan,
            props.template getMaxThreadsPerBlock<dim>(),
            props.template getMaxBlocksPerGrid<dim>());

        auto const& c = plan.candidates[plan.selected];
        auto const frameSpec = onHost::FrameSpec{plan.numFrames, plan.frameExtents, exec};
        static_assert(
            std::same_as<typename ALPAKA_TYPEOF(frameSpec)::index_type, alpaka::GetValueType_t<ExtentVecType>>,
            "transform framespec index type must match the extent index type");

        ALPAKA_LOG_INFO(
            onHost::logger::memory,
            [&]()
            {
                std::stringstream ss;
                ss << "transform{ extents=" << extentMd << ", value_type=" << onHost::demangledName<DataType>()
                   << ", frames=" << plan.numFrames << ", frameExtents=" << plan.frameExtents
                   << ", simdWidth=" << c.simdWidth << ", numPipelines=" << c.numPipelines
                   << ", concurrencyBytes=" << c.concurrencyBytes << " }";
                return ss.str();
            });

        dispatch(
            typename MakeConcurrencyBytes<
                fullSimdWidth,
                static_cast<uint32_t>(sizeof(DataType)),
                instantiationPipelineCount>::type{},
            frameSpec,
            c.concurrencyBytes);
    }
} // namespace alpaka::onHost::internal
