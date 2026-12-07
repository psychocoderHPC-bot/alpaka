/* Copyright 2025 René Widera, Mehmet Yusufoglu
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Vec.hpp"
#include "alpaka/api/util.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/functor.hpp"
#include "alpaka/mem/MdSpan.hpp"
#include "alpaka/mem/concepts/IDataSource.hpp"
#include "alpaka/mem/concepts/IMdSpan.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onAcc/SimdAlgo.hpp"
#include "alpaka/onAcc/atomic.hpp"
#include "alpaka/onHost/algo/internal/simdDispatch.hpp"
#include "alpaka/onHost/interface.hpp"
#include "alpaka/onHost/logger/logger.hpp"
#include "alpaka/trait.hpp"

namespace alpaka::onHost::internal
{
    template<uint32_t T_concurrencyBytes>
    struct SimdTransformReduceKernel
    {
        uint32_t dynSharedMemBytes = 0u;

        template<typename T_DataType>
        ALPAKA_FN_ACC void operator()(
            onAcc::concepts::Acc auto const& acc,
            alpaka::concepts::Vector auto const& numChunks,
            alpaka::concepts::Vector auto const& chunkExtents,
            alpaka::concepts::Vector auto const& extentMd,
            T_DataType const& neutralElement,
            alpaka::concepts::IMdSpan auto output,
            auto const& reduceFunc,
            auto const& transformFunc,
            alpaka::concepts::IDataSource auto&&... inputs) const
        {
            static_assert(
                std::is_same_v<ALPAKA_TYPEOF(neutralElement), alpaka::GetValueType_t<ALPAKA_TYPEOF(output)>>,
                "The neutral element type must match the data output type.");


            // Shared memory for block-wide reduction
            T_DataType* dynS = onAcc::getDynSharedMem<T_DataType>(acc);
            auto pitchMd = alpaka::calculatePitchesFromExtents<T_DataType>(chunkExtents);
            auto tbSum = MdSpan{dynS, chunkExtents, pitchMd};

            auto traverseInFrame = alpaka::onAcc::makeIdxMap(
                acc,
                alpaka::onAcc::worker::threadsInBlock,
                alpaka::IdxRange{chunkExtents});

            // Initialize shared memory by setting all elements to the neutral element or identity value
            // for the reduction operation.
            for(auto elemIdxInFrame : traverseInFrame)
            {
                tbSum[elemIdxInFrame] = neutralElement;
            }

            auto const chunkDataExtent = numChunks * chunkExtents;
            auto traverseOverFrames = alpaka::onAcc::makeIdxMap(
                acc,
                alpaka::onAcc::worker::blocksInGrid,
                alpaka::IdxRange{chunkDataExtent.fill(0), chunkDataExtent, chunkExtents});

            for(auto chunkIdx : traverseOverFrames)
            {
                for(alpaka::concepts::Vector auto elemIdxInChunk : traverseInFrame)
                {
                    auto allThreads = alpaka::onAcc::SimdAlgo{
                        alpaka::onAcc::WorkerGroup{chunkIdx + elemIdxInChunk, chunkDataExtent}};

                    // reduce functor with simd package support
                    auto reducedValue = allThreads.template transformReduce<T_concurrencyBytes>(
                        acc,
                        extentMd,
                        neutralElement,
                        reduceFunc,
                        transformFunc,
                        inputs...);
                    auto& tbSumRef = tbSum[elemIdxInChunk];
                    tbSumRef = reduceFunc(tbSumRef, reducedValue);
                }
            }

            auto const laneIdInBlock = linearize(acc[alpaka::layer::thread].count(), acc[alpaka::layer::thread].idx());
            auto const blockSize = acc[alpaka::layer::thread].count().product();
            // Synchronize threads before aggregation
            alpaka::onAcc::syncBlockThreads(acc);

            // Aggregate shared memory slots
            for(auto [linearSharedElemIdx] : alpaka::onAcc::makeIdxMap(
                    acc,
                    alpaka::onAcc::worker::linearThreadsInBlock,
                    alpaka::IdxRange{blockSize, chunkExtents.product()}))
            {
                dynS[laneIdInBlock] = reduceFunc(dynS[laneIdInBlock], dynS[linearSharedElemIdx]);
            }

            alpaka::onAcc::syncBlockThreads(acc);

            // Perform a parallel reduction within the block
            // This is a tree reduction algorithm
            for(auto offset = blockSize / 2; offset > 0; offset /= 2)
            {
                alpaka::onAcc::syncBlockThreads(acc);
                if(laneIdInBlock < offset)
                {
                    dynS[laneIdInBlock] = reduceFunc(dynS[laneIdInBlock], dynS[laneIdInBlock + offset]);
                }
            }

            // Atomic update of the global result
            if(laneIdInBlock == 0)
            {
                using alpaka::onAcc::atomic::alpakaAtomicInvoke;
                if constexpr(
                    alpaka::concepts::SpecializationOf<ALPAKA_TYPEOF(reduceFunc), ScalarFunc>
                    || alpaka::concepts::SpecializationOf<ALPAKA_TYPEOF(reduceFunc), StencilFunc>)
                {
                    // Handle wrapped reduce functors e.g. ScalarFunc or StencilFunc
                    using ReduceFunctor = typename ALPAKA_TYPEOF(reduceFunc)::Functor;
                    alpakaAtomicInvoke(
                        static_cast<ReduceFunctor const&>(reduceFunc),
                        acc,
                        output.data(),
                        dynS[laneIdInBlock]);
                }
                else
                    alpakaAtomicInvoke(reduceFunc, acc, output.data(), dynS[laneIdInBlock]);
            }
        }
    };

    template<
        uint32_t T_concurrencyBytes,
        typename T_Queue,
        typename T_FrameSpec,
        typename T_NumChunks,
        typename T_ChunkExtents,
        typename T_ExtentVec,
        typename T_DataType,
        typename T_Out,
        typename T_ReduceFn,
        typename T_TransformFn,
        typename T_In0,
        typename... T_In>
    inline void enqueueTransformReduce(
        T_Queue const& queue,
        T_FrameSpec const& frameSpec,
        T_NumChunks const& numChunks,
        T_ChunkExtents const& chunkExtents,
        T_ExtentVec const& extentMd,
        uint32_t dynSharedMemBytes,
        T_DataType const& neutralElement,
        T_Out&& out,
        T_ReduceFn&& reduceFn,
        T_TransformFn&& transformFn,
        T_In0&& in0,
        T_In&&... in)
    {
        queue.enqueue(
            frameSpec,
            KernelBundle{
                SimdTransformReduceKernel<T_concurrencyBytes>{dynSharedMemBytes},
                numChunks,
                chunkExtents,
                extentMd,
                neutralElement,
                ALPAKA_FORWARD(out),
                ALPAKA_FORWARD(reduceFn),
                ALPAKA_FORWARD(transformFn),
                ALPAKA_FORWARD(in0),
                ALPAKA_FORWARD(in)...});
    }

    template<typename T_Sequence>
    struct TransformReduceByteDispatch;

    template<uint32_t... T_bytes>
    struct TransformReduceByteDispatch<std::integer_sequence<uint32_t, T_bytes...>>
    {
        template<typename... T_Args>
        static void run(uint32_t selected, T_Args&&... args)
        {
            [[maybe_unused]] bool const dispatched
                = ((selected == T_bytes ? (enqueueTransformReduce<T_bytes>(ALPAKA_FORWARD(args)...), true) : false)
                   || ...);
            ALPAKA_ASSERT(dispatched);
        }
    };

    template<typename T_DataType>
    inline void transformReduce(
        auto const& queue,
        alpaka::concepts::Executor auto const exec,
        T_DataType const& neutralElement,
        alpaka::concepts::IMdSpan auto&& out,
        auto&& reduceFn,
        auto&& transformFn,
        auto&& in0,
        alpaka::concepts::IDataSource auto&&... in)
    {
        auto const extentMd = onHost::getExtents(in0);
        using SimdType = alpaka::GetValueType_t<ALPAKA_TYPEOF(in0)>;
        using DeviceKind = std::decay_t<ALPAKA_TYPEOF(queue.getDevice().getDeviceKind())>;
        constexpr bool isCpuKind = transformIsCpuKind<DeviceKind>();

        auto const device = queue.getDevice();
        SimdPlanOptions options{};
        if constexpr(!isCpuKind)
        {
            auto const props = device.getDeviceProperties();
            options.maxFrames = static_cast<uint64_t>(std::max<uint32_t>(1u, props.multiProcessorCount)) * 32u;
        }

        auto const plan = makeSimdKernelPlan<SimdType>(device, exec, extentMd, options);
        auto const frameSpec = plan.frameSpec;
        auto const numChunks = frameSpec.getNumFrames();
        auto const chunkExtents = frameSpec.getFrameExtents();
        auto const dynSharedMemBytes = static_cast<uint32_t>(chunkExtents.product() * sizeof(T_DataType));

        static_assert(
            std::same_as<
                typename ALPAKA_TYPEOF(frameSpec)::index_type,
                alpaka::GetValueType_t<std::decay_t<ALPAKA_TYPEOF(extentMd)>>>,
            "transformReduce framespec index type must match the extent index type");

        ALPAKA_LOG_INFO(
            onHost::logger::memory,
            [&]()
            {
                std::stringstream ss;
                ss << "transformReduce{ extents=" << extentMd << ", value_type=" << onHost::demangledName<T_DataType>()
                   << ", " << frameSpec << ", simdWidth=" << plan.simdWidth << ", numPipelines=" << plan.numPipelines
                   << ", concurrencyBytes=" << plan.concurrencyBytes
                   << ", reduceFn=" << onHost::demangledName(reduceFn)
                   << ", transformFn=" << onHost::demangledName(transformFn) << " }";
                return ss.str();
            });

        using ApiType = ALPAKA_TYPEOF(alpaka::getApi(device));
        using DeviceKindType = ALPAKA_TYPEOF(alpaka::getDeviceKind(device));
        constexpr uint32_t fullSimdWidth = alpaka::getArchSimdWidth<SimdType>(ApiType{}, DeviceKindType{});
        constexpr uint32_t availablePipelineCount
            = clampTransformPipelines(alpaka::getNumPipelines(ApiType{}, DeviceKindType{}));
        constexpr uint32_t instantiationPipelineCount
            = isCpuKind ? std::min<uint32_t>(2u, availablePipelineCount) : availablePipelineCount;
        using ConcurrencyBytes = typename MakeConcurrencyBytes<
            fullSimdWidth,
            static_cast<uint32_t>(sizeof(SimdType)),
            instantiationPipelineCount>::type;

        onHost::fill(queue, out, neutralElement, out.getExtents().fill(1));
        TransformReduceByteDispatch<ConcurrencyBytes>::run(
            plan.concurrencyBytes,
            queue,
            plan.frameSpec,
            numChunks,
            chunkExtents,
            extentMd,
            dynSharedMemBytes,
            neutralElement,
            ALPAKA_FORWARD(out),
            ALPAKA_FORWARD(reduceFn),
            ALPAKA_FORWARD(transformFn),
            ALPAKA_FORWARD(in0),
            ALPAKA_FORWARD(in)...);
    }
} // namespace alpaka::onHost::internal
