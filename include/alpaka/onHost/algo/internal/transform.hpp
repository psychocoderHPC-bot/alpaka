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
#include "alpaka/onHost/algo/internal/simdDispatch.hpp"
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
        auto const extentMd = onHost::getExtents(out);
        using DataType = alpaka::GetValueType_t<ALPAKA_TYPEOF(out)>;
        auto const device = queue.getDevice();
        auto const plan = makeSimdKernelPlan<DataType>(device, exec, extentMd, SimdPlanOptions{});

        ALPAKA_LOG_INFO(
            onHost::logger::memory,
            [&]()
            {
                std::stringstream ss;
                ss << "transform{ extents=" << extentMd << ", value_type=" << onHost::demangledName<DataType>()
                   << ", frames=" << plan.frameSpec.getNumFrames()
                   << ", frameExtents=" << plan.frameSpec.getFrameExtents() << ", simdWidth=" << plan.simdWidth
                   << ", numPipelines=" << plan.numPipelines << ", concurrencyBytes=" << plan.concurrencyBytes << " }";
                return ss.str();
            });

        dispatchSimdKernel<DataType>(
            device,
            plan,
            [&]<uint32_t T_concurrencyBytes>(auto const& selectedPlan)
            {
                queue.enqueue(
                    selectedPlan.frameSpec,
                    KernelBundle{
                        SimdTransformKernel<T_concurrencyBytes>{},
                        ALPAKA_FORWARD(out),
                        ALPAKA_FORWARD(fn),
                        ALPAKA_FORWARD(in)...});
            });
    }
} // namespace alpaka::onHost::internal
