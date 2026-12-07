/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Vec.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/functor.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onAcc/SimdAlgo.hpp"
#include "alpaka/onHost/algo/internal/simdDispatch.hpp"
#include "alpaka/onHost/interface.hpp"
#include "alpaka/onHost/logger/logger.hpp"
#include "alpaka/trait.hpp"

namespace alpaka::onHost::internal
{
    template<uint32_t T_concurrencyBytes>
    struct SimdConcurrentKernel
    {
        ALPAKA_FN_ACC void operator()(
            onAcc::concepts::Acc auto const& acc,
            alpaka::concepts::VectorOrScalar auto const& extents,
            auto const& func,
            alpaka::concepts::IDataSource auto&&... inputs) const
        {
            Vec const extentMd = extents;
            auto simdGrid = onAcc::SimdAlgo{onAcc::worker::threadsInGrid};

            simdGrid.template concurrent<T_concurrencyBytes>(
                acc,
                extentMd,
                [&func](auto const& acc, auto&&... in)
                {
                    static_assert(
                        std::same_as<decltype(callFunctor(acc, func, ALPAKA_FORWARD(in)...)), void>,
                        "The return type for a stencil concurrent functor should be void.");
                    callFunctor(acc, func, ALPAKA_FORWARD(in)...);
                },
                ALPAKA_FORWARD(inputs)...);
        }
    };

    template<
        uint32_t T_concurrencyBytes,
        typename T_Queue,
        typename T_FrameSpec,
        typename T_ExtentVec,
        typename T_Fn,
        typename... T_In>
    inline void enqueueConcurrent(
        T_Queue const& queue,
        T_FrameSpec const& frameSpec,
        T_ExtentVec const& extentMd,
        T_Fn&& fn,
        T_In&&... in)
    {
        queue.enqueue(
            frameSpec,
            KernelBundle{
                SimdConcurrentKernel<T_concurrencyBytes>{},
                extentMd,
                ALPAKA_FORWARD(fn),
                ALPAKA_FORWARD(in)...});
    }

    template<typename T_Sequence>
    struct ConcurrentByteDispatch;

    template<uint32_t... T_bytes>
    struct ConcurrentByteDispatch<std::integer_sequence<uint32_t, T_bytes...>>
    {
        template<typename T_Queue, typename T_FrameSpec, typename T_ExtentVec, typename T_Fn, typename... T_In>
        static void run(
            uint32_t selected,
            T_Queue const& queue,
            T_FrameSpec const& frameSpec,
            T_ExtentVec const& extentMd,
            T_Fn&& fn,
            T_In&&... in)
        {
            [[maybe_unused]] bool const dispatched
                = ((selected == T_bytes
                        ? (enqueueConcurrent<
                               T_bytes>(queue, frameSpec, extentMd, ALPAKA_FORWARD(fn), ALPAKA_FORWARD(in)...),
                           true)
                        : false)
                   || ...);
            ALPAKA_ASSERT(dispatched);
        }
    };

    template<typename T_DataType>
    inline void concurrent(
        auto const& queue,
        alpaka::concepts::Executor auto const exec,
        alpaka::concepts::VectorOrScalar auto const& extents,
        auto&& fn,
        alpaka::concepts::IDataSource auto&&... in)
    {
        Vec const extentMd = extents;
        auto const device = queue.getDevice();
        auto const plan = makeSimdKernelPlan<T_DataType>(device, exec, extentMd, SimdPlanOptions{});

        ALPAKA_LOG_INFO(
            onHost::logger::memory,
            [&]()
            {
                std::stringstream ss;
                ss << "concurrent{ extents=" << extentMd << ", value_type=" << onHost::demangledName<T_DataType>()
                   << ", frames=" << plan.frameSpec.getNumFrames()
                   << ", frameExtents=" << plan.frameSpec.getFrameExtents() << ", simdWidth=" << plan.simdWidth
                   << ", numPipelines=" << plan.numPipelines << ", concurrencyBytes=" << plan.concurrencyBytes
                   << ", fn=" << onHost::demangledName(fn) << " }";
                return ss.str();
            });

        using ApiType = ALPAKA_TYPEOF(alpaka::getApi(device));
        using DeviceKindType = ALPAKA_TYPEOF(alpaka::getDeviceKind(device));
        constexpr uint32_t fullSimdWidth = alpaka::getArchSimdWidth<T_DataType>(ApiType{}, DeviceKindType{});
        constexpr uint32_t availablePipelineCount
            = clampTransformPipelines(alpaka::getNumPipelines(ApiType{}, DeviceKindType{}));
        constexpr bool isCpuKind = transformIsCpuKind<std::decay_t<DeviceKindType>>();
        constexpr uint32_t instantiationPipelineCount
            = isCpuKind ? std::min<uint32_t>(2u, availablePipelineCount) : availablePipelineCount;

        using ConcurrencyBytes = typename MakeConcurrencyBytes<
            fullSimdWidth,
            static_cast<uint32_t>(sizeof(T_DataType)),
            instantiationPipelineCount>::type;

        ConcurrentByteDispatch<ConcurrencyBytes>::run(
            plan.concurrencyBytes,
            queue,
            plan.frameSpec,
            extentMd,
            ALPAKA_FORWARD(fn),
            ALPAKA_FORWARD(in)...);
    }
} // namespace alpaka::onHost::internal
