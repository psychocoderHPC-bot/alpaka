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
#include <vector>

namespace alpaka::onHost::internal
{
    /** Compile-time list of concurrency byte budgets for one value type and
     * device SIMD width. The full/half/... width ladder and pipelines 1 and 2
     * are generated. Only byte budgets that can be built for the current type
     * and device are instantiated.
     */
    template<uint32_t T_width, uint32_t T_typeSize, uint32_t... T_bytes>
    struct MakeConcurrencyBytes
    {
        using type = typename MakeConcurrencyBytes<
            T_width / 2u,
            T_typeSize,
            T_bytes...,
            T_width * T_typeSize,
            T_width * T_typeSize * 2u>::type;
    };

    template<uint32_t T_typeSize, uint32_t... T_bytes>
    struct MakeConcurrencyBytes<0u, T_typeSize, T_bytes...>
    {
        using type = std::integer_sequence<uint32_t, T_bytes...>;
    };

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
                    [&](auto const& acc, auto out, auto const&... in)
                    { out = callFunctor(acc, func, in.load()...); },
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
            [[maybe_unused]] bool const dispatched = ((
                bytes == T_bytes ? (enqueue.template operator()<T_bytes>(frameSpec), true) : false)
                || ...);
            ALPAKA_ASSERT(dispatched);
        };

        struct Candidate
        {
            uint32_t simdWidth;
            uint32_t numPipelines;
            uint32_t elementsPerThread;
            uint32_t concurrencyBytes;
            std::size_t totalFrames;
            bool saturates;
            ExtentVecType frameExtents;
            ExtentVecType numFrames;
        };

        std::vector<Candidate> candidates;
        candidates.reserve(16u);
        uint32_t const numSm = std::max<uint32_t>(1u, props.multiProcessorCount);
        uint32_t const warpSize = std::max<uint32_t>(1u, props.warpSize);
        uint32_t const maxThreadsPerBlock = std::max<uint32_t>(1u, props.maxThreadsPerBlock);

        /* PR20's schedule rounds the SM count down to a power of two. Pass the
         * next power of two as the target so the frame target is at least the
         * real SM count, while keeping the N-D coverage arithmetic. */
        auto roundUpToPowerOfTwo = [](std::size_t value) -> std::size_t
        {
            std::size_t result = 1u;
            while(result < value)
                result <<= 1u;
            return result;
        };
        std::size_t const numSmTarget = roundUpToPowerOfTwo(numSm);

        for(uint32_t width = fullSimdWidth; width >= 1u; width /= 2u)
        {
            for(uint32_t pipelines : std::array<uint32_t, 2u>{1u, 2u})
            {
                uint32_t const elementsPerThread = width * pipelines;
                auto const schedule = computeSimdFrameSchedule(
                    extentMd,
                    static_cast<uint64_t>(elementsPerThread),
                    static_cast<uint64_t>(warpSize),
                    static_cast<uint64_t>(numSmTarget),
                    static_cast<uint64_t>(maxThreadsPerBlock));
                std::size_t totalFrames = 1u;
                for(uint32_t d = 0u; d < ExtentVecType::dim(); ++d)
                    totalFrames *= static_cast<std::size_t>(schedule.numFrames[d]);
                bool const saturates = totalFrames >= numSm;
                candidates.push_back(
                    Candidate{
                        width,
                        pipelines,
                        elementsPerThread,
                        static_cast<uint32_t>(width * sizeof(DataType) * pipelines),
                        totalFrames,
                        saturates,
                        schedule.frameExtents,
                        schedule.numFrames});
            }
        }

        ALPAKA_ASSERT(!candidates.empty());

        std::size_t selected = 0u;
        bool foundSaturating = false;
        for(std::size_t i = 0u; i < candidates.size(); ++i)
        {
            Candidate const& c = candidates[i];
            if(!c.saturates)
                continue;
            if(!foundSaturating)
            {
                selected = i;
                foundSaturating = true;
                continue;
            }
            Candidate const& s = candidates[selected];
            if(c.simdWidth > s.simdWidth
               || (c.simdWidth == s.simdWidth && c.numPipelines < s.numPipelines))
                selected = i;
        }
        if(!foundSaturating)
        {
            selected = 0u;
            for(std::size_t i = 1u; i < candidates.size(); ++i)
                if(candidates[i].elementsPerThread < candidates[selected].elementsPerThread)
                    selected = i;
        }

        Candidate const& c = candidates[selected];
        auto const frameSpec = onHost::FrameSpec{c.numFrames, c.frameExtents, exec};
        static_assert(
            std::same_as<
                typename ALPAKA_TYPEOF(frameSpec)::index_type,
                alpaka::GetValueType_t<ExtentVecType>>,
            "transform framespec index type must match the extent index type");

        ALPAKA_LOG_INFO(
            onHost::logger::memory,
            [&]()
            {
                std::stringstream ss;
                ss << "transform{ extents=" << extentMd << ", value_type="
                   << onHost::demangledName<DataType>() << ", frames=" << c.numFrames
                   << ", frameExtents=" << c.frameExtents << ", simdWidth=" << c.simdWidth
                   << ", numPipelines=" << c.numPipelines << ", concurrencyBytes="
                   << c.concurrencyBytes << " }";
                return ss.str();
            });

        dispatch(
            typename MakeConcurrencyBytes<fullSimdWidth, static_cast<uint32_t>(sizeof(DataType))>::type{},
            frameSpec,
            c.concurrencyBytes);
    }
} // namespace alpaka::onHost::internal
