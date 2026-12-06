/* Copyright 2024 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once
#include "alpaka/KernelBundle.hpp"
#include "alpaka/api/trait.hpp"
#include "alpaka/core/Assert.hpp"
#include "alpaka/core/DictTraits.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/onHost/DeviceProperties.hpp"
#include "alpaka/onHost/EventPolicyList.hpp"
#include "alpaka/onHost/FrameSpec.hpp"
#include "alpaka/onHost/Handle.hpp"
#include "alpaka/onHost/QueuePolicyList.hpp"
#include "alpaka/onHost/ThreadSpec.hpp"
#include "alpaka/tag.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <tuple>

namespace alpaka::onAcc::internal
{
    // forward declaration to avoid cyclic includes
    template<typename T_Storage, typename T_Type>
    struct GlobalDeviceMemoryWrapper;
} // namespace alpaka::onAcc::internal

namespace alpaka::onHost
{
    namespace internal
    {
        struct MakePlatform
        {
            template<typename T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
            struct Op
            {
                auto operator()(T_Api api, T_DeviceKind deviceType) const;
            };
        };

        static auto makePlatform(auto api, alpaka::concepts::DeviceKind auto deviceType)
        {
            return MakePlatform::Op<ALPAKA_TYPEOF(api), ALPAKA_TYPEOF(deviceType)>{}(api, deviceType);
        }

        struct GetDeviceCount
        {
            template<typename T_Platform>
            struct Op
            {
                uint32_t operator()(T_Platform& platform) const
                {
                    return platform.getDeviceCount();
                }
            };
        };

        struct MakeDevice
        {
            template<typename T_Platform>
            struct Op
            {
                auto operator()(auto& platform, uint32_t idx) const
                {
                    return platform.makeDevice(idx);
                }
            };
        };

        struct GetDevice
        {
            template<typename T_Any>
            struct Op
            {
                auto operator()(T_Any const& any) const
                {
                    return any.getDevice();
                }
            };
        };

        inline constexpr auto getDevice(auto&& any)
        {
            return GetDevice::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        struct GetNativeHandle
        {
            template<typename T_Any>
            struct Op
            {
                auto operator()(T_Any const& any) const
                {
                    return any.getNativeHandle();
                }
            };
        };

        inline auto getNativeHandle(auto&& any)
        {
            return GetNativeHandle::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        struct MakeQueue
        {
            template<typename T_Device, alpaka::concepts::QueuePolicyList T_QueuePolicyList>
            struct Op
            {
                auto operator()(T_Device& device, T_QueuePolicyList const& policies) const
                {
                    return device.makeQueue(policies);
                }
            };
        };

        struct MakeEvent
        {
            template<typename T_Device, alpaka::concepts::EventPolicyList T_EventPolicyList>
            struct Op
            {
                auto operator()(T_Device& device, T_EventPolicyList const& policies) const
                {
                    return device.makeEvent(policies);
                }
            };
        };

        struct GetElapsedTime
        {
            template<typename T_StartEvent, typename T_EndEvent>
            struct Op;
        };

        struct Wait
        {
            template<typename T_Any>
            struct Op
            {
                void operator()(T_Any& any)
                {
                    any.wait();
                }
            };
        };

        inline void wait(auto&& any)
        {
            Wait::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        struct WaitFor
        {
            template<typename T_Queue, typename T_Event>
            struct Op
            {
                void operator()(T_Queue& queue, T_Event& event)
                {
                    queue.waitFor(event);
                }
            };
        };

        inline void waitFor(auto& queue, auto& event)
        {
            WaitFor::Op<ALPAKA_TYPEOF(queue), ALPAKA_TYPEOF(event)>{}(queue, event);
        }

        struct IsEventComplete
        {
            template<typename T_Any>
            struct Op
            {
                bool operator()(T_Any& any)
                {
                    return any.isEventComplete();
                }
            };
        };

        inline bool isEventComplete(auto&& any)
        {
            return IsEventComplete::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        struct IsQueueEmpty
        {
            template<typename T_Queue>
            struct Op
            {
                bool operator()(T_Queue& queue)
                {
                    return queue.isQueueEmpty();
                }
            };
        };

        inline bool isQueueEmpty(auto& queue)
        {
            return IsQueueEmpty::Op<ALPAKA_TYPEOF(queue)>{}(queue);
        }

        struct Enqueue
        {
            template<
                typename T_Queue,
                onHost::concepts::ThreadOrFrameSpec T_LaunchCfg,
                alpaka::concepts::KernelBundle T_KernelBundle>
            struct Kernel
            {
                void operator()(T_Queue& queue, T_LaunchCfg const& launchCfg, T_KernelBundle const& kernelBundle) const
                {
                    queue.enqueue(launchCfg, kernelBundle);
                }
            };

            template<typename T_Queue, typename T_Task>
            struct HostTask
            {
                void operator()(T_Queue& queue, T_Task const& task) const
                {
                    queue.enqueueHostFn(task);
                }
            };

            template<typename T_Queue, typename T_Task>
            struct HostTaskDeferred
            {
                void operator()(T_Queue& queue, T_Task const& task) const
                {
                    queue.enqueueHostFnDeferred(task);
                }
            };

            template<typename T_Queue, typename T_Task>
            struct NativeFn
            {
                void operator()(T_Queue& queue, T_Task const& fn) const
                {
                    queue.enqueueNativeFn(fn);
                }
            };

            template<typename T_Queue, typename T_Event>
            struct Event
            {
                void operator()(T_Queue& queue, T_Event& event) const
                {
                    queue.enqueue(event);
                }
            };
        };

        inline void enqueueHostFn(auto& queue, auto const& task)
        {
            Enqueue::HostTask<ALPAKA_TYPEOF(queue), ALPAKA_TYPEOF(task)>{}(queue, task);
        }

        inline void enqueueHostFnDeferred(auto& queue, auto const& task)
        {
            Enqueue::HostTaskDeferred<ALPAKA_TYPEOF(queue), ALPAKA_TYPEOF(task)>{}(queue, task);
        }

        template<typename T_KernelFn, typename... T_Args>
        inline void enqueue(
            auto& queue,
            onHost::concepts::ThreadOrFrameSpec auto const& launchCfg,
            KernelBundle<T_KernelFn, T_Args...> const& kernelBundle)
        {
            Enqueue::Kernel<ALPAKA_TYPEOF(queue), ALPAKA_TYPEOF(launchCfg), KernelBundle<T_KernelFn, T_Args...>>{}(
                queue,
                launchCfg,
                kernelBundle);
        }

        struct IsBlocking
        {
            template<::alpaka::concepts::QueueKind T>
            struct Op
            {
                constexpr bool operator()(T const&) const
                {
                    return T::isBlocking();
                }
            };
        };

        template<::alpaka::concepts::QueueKind T>
        constexpr bool isBlocking(T const& policy)
        {
            return IsBlocking::Op<ALPAKA_TYPEOF(policy)>{}(policy);
        }

        struct AdjustThreadSpec
        {
            template<
                typename T_Device,
                onHost::concepts::FrameSpec T_FrameSpec,
                alpaka::concepts::KernelBundle T_KernelBundle>
            struct Op
            {
                auto operator()(
                    T_Device const& device,
                    T_FrameSpec const& frameSpec,
                    T_KernelBundle const& kernelBundle) const
                {
                    alpaka::unused(device, frameSpec.getExecutor(), kernelBundle);
                    return ThreadSpec{frameSpec.getNumFrames(), frameSpec.getFrameExtents(), frameSpec.getExecutor()};
                }
            };
        };

        template<typename T_KernelFn, typename... T_Args>
        static auto adjustThreadSpec(
            auto const& device,
            onHost::concepts::FrameSpec auto const& frameSpec,
            KernelBundle<T_KernelFn, T_Args...> const& kernelBundle)
        {
            return AdjustThreadSpec::
                Op<ALPAKA_TYPEOF(device), ALPAKA_TYPEOF(frameSpec), KernelBundle<T_KernelFn, T_Args...>>{}(
                    device,
                    frameSpec,
                    kernelBundle);
        }

        struct Data
        {
            template<typename T_Any>
            struct Op
            {
                decltype(auto) operator()(auto&& any) const
                {
                    return std::data(any);
                }
            };

            static decltype(auto) data(auto&& any)
            {
                return Op<ALPAKA_TYPEOF(any)>{}(any);
            }

            template<typename T_Any>
            static decltype(auto) data(Handle<T_Any>&& anyHandle)
            {
                return Op<ALPAKA_TYPEOF(*anyHandle.get())>{}(*anyHandle.get());
            }
        };

        struct Alloc
        {
            template<typename T_Type, typename T_Any, typename T_Extents>
            struct Op
            {
                void operator()(T_Any& any, T_Extents const&) const;
            };
        };

        struct AllocDeferred
        {
            template<typename T_Type, typename T_Any, typename T_Extents>
            struct Op
            {
                void operator()(T_Any& any, T_Extents const&) const;
            };
        };

        struct AllocUnified
        {
            template<typename T_Type, typename T_Any, typename T_Extents>
            struct Op
            {
                void operator()(T_Any& any, T_Extents const&) const;
            };
        };

        struct AllocMapped
        {
            template<typename T_Type, typename T_Any, typename T_Extents>
            struct Op
            {
                void operator()(T_Any& any, T_Extents const&) const;
            };
        };

        /** checks if a view can be accessed from the given device
         *
         * There are two paths to check if a view is accessible:
         *   - first: Try to validate the view in the scope of the device.
         *   - second: Try to validate based on soft criteria in the scope of the view's API.
         *             This path is required because the host API does not know about view data locations.
         *             The second path is optionally and will return always false if not specialized.
         */
        struct IsDataAccessible
        {
            template<typename T_Device, typename T_Any>
            struct FirstPath
            {
                bool operator()(T_Device& device, T_Any const& any) const;
            };

            template<typename T_DataApi, alpaka::concepts::DeviceKind T_DeviceKind, typename T_Any>
            struct SecondPath
            {
                bool operator()(T_DataApi, T_DeviceKind, T_Any const&) const
                {
                    return false;
                }
            };
        };

        struct Memcpy
        {
            template<typename T_Queue, typename T_Dest, typename T_Source, typename T_Extents>
            struct Op
            {
                void operator()(T_Queue& queue, auto&&, T_Source const&, T_Extents const&) const;
            };
        };

        struct MemcpyDeviceGlobal
        {
            template<typename T_Queue, typename T_Dest, typename T_Source>
            struct Op
            {
                /** copy data from or to the device global memory
                 *
                 * It is only allowed to copy data from or to the host.
                 * Copy from device global variable to device global variables is not supported.
                 * The host data is allowed te be a host accessible pointer.
                 */
                void operator()(T_Queue& queue, T_Dest&&, T_Source&&) const;
            };
        };

        struct Memset
        {
            template<typename T_Queue, typename T_Dest, typename T_Extents>
            struct Op
            {
                void operator()(T_Queue& queue, auto&&, uint8_t, T_Extents const&) const;
            };
        };

        struct Fill
        {
            template<typename T_Queue, typename T_Dest, typename T_Value, typename T_Extents>
            struct Op
            {
                void operator()(T_Queue& queue, auto&&, T_Value, T_Extents const&) const;
            };
        };

        struct GetDeviceProperties
        {
            template<typename T_Any>
            struct Op
            {
                DeviceProperties operator()(auto const& platform, uint32_t idx) const;

                DeviceProperties operator()(auto const& device) const;
            };
        };

        struct GetFreeGlobalMemBytes
        {
            template<typename T_Any>
            struct Op
            {
                size_t operator()(auto const& device) const
                {
                    return device.getFreeGlobalMemBytes();
                }
            };
        };

        inline DeviceProperties getDeviceProperties(auto const& platform, uint32_t idx)
        {
            return GetDeviceProperties::Op<ALPAKA_TYPEOF(platform)>{}(platform, idx);
        }

        struct GetExtents
        {
            template<typename T_Any>
            struct Op
            {
                decltype(auto) operator()(auto&& any) const
                {
                    return any.getExtents();
                }
            };
        };

        inline auto getExtents(auto&& any)
        {
            return GetExtents::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        template<typename T_Any>
        inline auto getExtents(Handle<T_Any>&& any)
        {
            return GetExtents::Op<ALPAKA_TYPEOF(*any.get())>{}(*any.get());
        }

        struct GetPitches
        {
            template<typename T_Any>
            struct Op
            {
                decltype(auto) operator()(auto&& any) const
                {
                    return any.getPitches();
                }
            };
        };

        inline auto getPitches(auto&& any)
        {
            return GetPitches::Op<ALPAKA_TYPEOF(any)>{}(any);
        }

        template<typename T_Any>
        inline auto getPitches(Handle<T_Any>&& any)
        {
            return GetPitches::Op<ALPAKA_TYPEOF(*any.get())>{}(*any.get());
        }

        /** Class to get access even if the visibility is private or protected.
         *
         * In the internal implementations of alpaka most classes does not expose their members to avoid that the user
         * can easily use it in there code. Nevertheless, sometimes it is useful to ignore the visibility to simplify
         * the implementation of function interfaces. If the class you want to access defines IgnoreVisibility as
         * friend you can implement any data/function access to the class.
         *
         * @attention Do not make strong use of this method!
         */
        struct IgnoreVisibility
        {
            template<typename T_Any>
            struct Op;
        };

        /** Provide a frame specification for the given extents
         *
         * @param internalDevice must be an alpaka internal device implementation
         */
        inline constexpr auto getFrameSpec(
            auto const& internalDevice,
            alpaka::concepts::Executor auto executor,
            alpaka::concepts::VectorOrScalar auto const& extents)
        {
            static_assert(executor != exec::anyExecutor, "'exec::anyExecutor' can not be used here");
            Vec extentMd = extents;
            using ExtentVecType = ALPAKA_TYPEOF(extentMd);
            // check that all extent dimensions are greater than zero
            ALPAKA_ASSERT((extentMd > ExtentVecType::fill(0u)).reduce(std::logical_and{}));
            using IndexType = alpaka::GetValueType_t<ExtentVecType>;
            auto props = internal::GetDeviceProperties::Op<ALPAKA_TYPEOF(internalDevice)>{}(internalDevice);
            IndexType warpSize = static_cast<IndexType>(props.warpSize);
            IndexType fastDimensionInput = std::min(warpSize, extentMd.x());
            ALPAKA_ASSERT(fastDimensionInput > IndexType{0});
            // try to create a specification with a frame size of 512 elements
            IndexType numFrameElements = 512;
            // avoid non-power of two values
            IndexType fastDimensionValue = roundDownToPowerOfTwo(fastDimensionInput);
            ExtentVecType frameExtents = ExtentVecType::fill(1).rAssign(fastDimensionValue);
            numFrameElements /= frameExtents.x();
            // distribute remainder frame elements
            while(numFrameElements > IndexType{1})
            {
                uint32_t maxIdx = ExtentVecType::dim() - 1u;
                IndexType maxValue = 0;
                for(auto i = 0u; i < ExtentVecType::dim(); ++i)
                {
                    auto v = extentMd[i] / frameExtents[i] / IndexType{2};
                    if(maxValue < v)
                    {
                        maxIdx = i;
                        maxValue = v;
                    }
                }
                // apply the change only if we not oversubscribe the extents
                auto v = extentMd[maxIdx] / frameExtents[maxIdx] / IndexType{2};
                if(v >= IndexType{1})
                    frameExtents[maxIdx] *= IndexType{2};
                else
                    break;
                numFrameElements /= IndexType{2};
            }

            ExtentVecType numFrames = divCeil(extentMd, frameExtents);
            auto frameSpec = FrameSpec{numFrames, frameExtents, executor};
            return frameSpec;
        }

        /** Check whether the historical SIMD frame computation was requested at runtime.
         *
         * The historical computation is selected only when ALPAKA_FRAME_HEURISTIC is exactly "old". Any other
         * value, including an unset variable, selects the new default formula.
         */
        inline bool useLegacyFrameHeuristic()
        {
            char const* const value = std::getenv("ALPAKA_FRAME_HEURISTIC");
            return value != nullptr && std::strcmp(value, "old") == 0;
        }

        /** Upper bound for the frame extent (threads per block) on every backend and API.
         *
         * The SIMD frame schedule never produces a frame-extent product larger than this value. The transform
         * heuristic additionally applies it per dimension after the device per-dimension limits.
         */
        inline constexpr uint64_t frameExtentUpperLimit = 512u;

        /** Frame extents and frame counts produced by the SIMD scheduling arithmetic. */
        template<typename T_ExtentVec>
        struct SimdFrameSchedule
        {
            T_ExtentVec frameExtents;
            T_ExtentVec numFrames;
        };

        /** Pure SIMD scheduling arithmetic used by getSimdFrameSpec().
         *
         * The result depends only on the problem extents and the device limits, so it can be unit tested with
         * GPU-like constants on a host build. Frame extents are powers of two and their product is bounded by
         * min(frameExtentUpperLimit, maxThreadsPerBlock).
         *
         * Coverage rule. With E = elementsPerThread, c = extent / E (floor) and n = ceil(extent / E) on the fast
         * dimension and c = n = extent on the slow dimensions, the produced frame extents F_d and frame counts K_d
         * satisfy F_d * K_d <= c_d for every normal dimension. For a normal or large extent this bounds the covered
         * element product F_d * K_d * E by the extent; a tiny domain may over-cover. Exact equality is not
         * required because any uncovered remainder is handled by the caller's remainder loop.
         *
         * @param extentMd problem extents
         * @param elementsPerThread elements one frame item processes in the fast dimension
         * @param warpSizeIn device warp/subgroup size
         * @param numMultiProcessorsIn device multiprocessor (SM/CU/Xe-core) count
         * @param maxThreadsPerBlockIn device thread-block limit
         */
        template<typename T_ExtentVec>
        inline constexpr auto computeSimdFrameSchedule(
            T_ExtentVec const& extentMd,
            uint64_t elementsPerThread,
            uint64_t warpSizeIn,
            uint64_t numMultiProcessorsIn,
            uint64_t maxThreadsPerBlockIn) -> SimdFrameSchedule<T_ExtentVec>
        {
            using IndexType = alpaka::GetValueType_t<T_ExtentVec>;
            constexpr uint32_t dim = T_ExtentVec::dim();
            constexpr uint32_t fastDim = dim - 1u;
            constexpr uint64_t maxUint64 = std::numeric_limits<uint64_t>::max();

            elementsPerThread = std::max<uint64_t>(1u, elementsPerThread);
            uint64_t const warpSize = std::max<uint64_t>(1u, warpSizeIn);
            uint64_t const numMultiProcessors = std::max<uint64_t>(1u, numMultiProcessorsIn);
            uint64_t const maxThreadsPerBlock = std::max<uint64_t>(1u, maxThreadsPerBlockIn);
            uint64_t const frameElementCap = std::min<uint64_t>(frameExtentUpperLimit, maxThreadsPerBlock);

            auto const largestPowerOfTwo = [](uint64_t value) -> uint64_t
            {
                uint64_t result = 1u;
                while(result <= value / 2u)
                    result <<= 1u;
                return result;
            };
            auto const roundUpToPowerOfTwo = [](uint64_t value) -> uint64_t
            {
                uint64_t result = 1u;
                while(result < value)
                    result <<= 1u;
                return result;
            };
            auto const product = [](std::array<uint64_t, dim> const& values) -> uint64_t
            {
                uint64_t result = 1u;
                for(uint32_t d = 0u; d < dim; ++d)
                {
                    if(values[d] != 0u && result > maxUint64 / values[d])
                        result = maxUint64;
                    else
                        result *= values[d];
                }
                return result;
            };

            /* Work-item counts per dimension. The fast dimension packs elementsPerThread elements into one item,
             * every other dimension uses one item per element. c is the number of fully covered items, n the
             * number of items needed to cover the whole extent.
             */
            std::array<uint64_t, dim> coveredItems{};
            std::array<uint64_t, dim> neededItems{};
            uint64_t numNeededItems = 1u;
            uint64_t numCoveredItems = 1u;
            for(uint32_t d = 0u; d < dim; ++d)
            {
                uint64_t const extentD = static_cast<uint64_t>(extentMd[d]);
                uint64_t covered = extentD;
                uint64_t needed = extentD;
                if(d == fastDim)
                {
                    covered = extentD / elementsPerThread;
                    needed = (extentD + elementsPerThread - 1u) / elementsPerThread;
                }
                /* A fast extent shorter than one SIMD item cannot be covered exactly. Treat it as one item and
                 * let the frame over-cover this dimension. */
                covered = std::max<uint64_t>(1u, covered);
                needed = std::max<uint64_t>(1u, needed);
                coveredItems[d] = covered;
                neededItems[d] = needed;
                numNeededItems = (numNeededItems > maxUint64 / needed) ? maxUint64 : numNeededItems * needed;
                numCoveredItems = (numCoveredItems > maxUint64 / covered) ? maxUint64 : numCoveredItems * covered;
            }

            std::array<uint64_t, dim> frameExtents{};
            std::array<uint64_t, dim> frameCounts{};

            uint64_t const tinyThreshold = 2u * warpSize;
            if(dim == 1u)
            {
                /* One-dimensional scheduling matches the measured single-dimension frame specifications. */
                if(neededItems[0] < tinyThreshold)
                {
                    /* Domain smaller than two warps: one frame that covers the whole extent. The frame extent is
                     * rounded up to a power of two, reduced to the block cap and grown towards the warp size; this
                     * is the only place where a frame may over-cover. */
                    uint64_t extent = roundUpToPowerOfTwo(neededItems[0]);
                    while(extent > frameElementCap)
                        extent /= 2u;
                    while(extent < warpSize && warpSize <= frameElementCap)
                        extent *= 2u;
                    frameExtents[0] = extent;
                    frameCounts[0] = 1u;
                }
                else
                {
                    uint64_t const targetFrames = std::max<uint64_t>(
                        1u,
                        std::min<uint64_t>(neededItems[0] / warpSize, largestPowerOfTwo(numMultiProcessors)));
                    uint64_t const extent = std::min(
                        largestPowerOfTwo(coveredItems[0]),
                        std::min(
                            largestPowerOfTwo(frameElementCap),
                            largestPowerOfTwo(std::max<uint64_t>(warpSize, coveredItems[0] / targetFrames))));
                    frameExtents[0] = extent;
                    frameCounts[0] = std::max<uint64_t>(1u, coveredItems[0] / extent);
                }
            }
            else if(numNeededItems < tinyThreshold)
            {
                /* Tiny multi-dimensional domain: build one frame per dimension that covers the whole extent and
                 * grow the frame towards the warp size while the product stays within the block cap. Over-coverage
                 * is allowed here. */
                for(uint32_t d = 0u; d < dim; ++d)
                    frameExtents[d] = roundUpToPowerOfTwo(neededItems[d]);

                /* The coverage product can exceed the block cap for degenerate shapes; halve the largest extents
                 * until it fits. */
                while(product(frameExtents) > frameElementCap)
                {
                    uint32_t largestDim = dim;
                    uint64_t largestValue = 1u;
                    for(uint32_t d = 0u; d < dim; ++d)
                    {
                        if(frameExtents[d] > largestValue)
                        {
                            largestDim = d;
                            largestValue = frameExtents[d];
                        }
                    }
                    if(largestDim == dim)
                        break;
                    frameExtents[largestDim] /= 2u;
                }

                /* Grow slow dimensions first, the fast dimension last, until the frame reaches a warp. */
                if(warpSize <= frameElementCap)
                {
                    while(product(frameExtents) < warpSize)
                    {
                        bool grew = false;
                        for(uint32_t d = 0u; d < dim && product(frameExtents) < warpSize; ++d)
                        {
                            if(product(frameExtents) <= frameElementCap / 2u)
                            {
                                frameExtents[d] *= 2u;
                                grew = true;
                            }
                        }
                        if(!grew)
                            break;
                    }
                }
                for(uint32_t d = 0u; d < dim; ++d)
                    frameCounts[d] = 1u;
            }
            else
            {
                /* Normal multi-dimensional scheduling. The frame count target follows the number of
                 * multiprocessors; the frame-extent product is bounded by the block cap and the fully covered
                 * item product. The fast dimension receives its share first, so additional frames grow along the
                 * slow dimensions. */
                uint64_t const targetFrames = std::max<uint64_t>(
                    1u,
                    std::min<uint64_t>(numNeededItems / warpSize, largestPowerOfTwo(numMultiProcessors)));

                std::array<uint64_t, dim> powerOfTwoCoveredItems{};
                for(uint32_t d = 0u; d < dim; ++d)
                    powerOfTwoCoveredItems[d] = largestPowerOfTwo(coveredItems[d]);
                uint64_t const coveredProduct = product(powerOfTwoCoveredItems);

                uint64_t extentProduct = std::min(
                    largestPowerOfTwo(frameElementCap),
                    std::min(
                        coveredProduct,
                        largestPowerOfTwo(std::max<uint64_t>(1u, numCoveredItems / targetFrames))));
                if(coveredProduct >= warpSize && frameElementCap >= warpSize)
                    extentProduct = std::max(extentProduct, warpSize);
                extentProduct = std::max<uint64_t>(1u, extentProduct);

                uint64_t remaining = extentProduct;
                for(uint32_t d = fastDim + 1u; d-- > 0u;)
                {
                    uint64_t const extent = std::min(powerOfTwoCoveredItems[d], remaining);
                    frameExtents[d] = std::max<uint64_t>(1u, extent);
                    remaining /= frameExtents[d];
                }

                /* The greedy allocation ends at one because extentProduct never exceeds the product of the
                 * per-dimension capacities. Give any remainder to the slowest dimension that can still hold it. */
                if(remaining > 1u)
                {
                    for(uint32_t d = 0u; d < dim; ++d)
                    {
                        if(frameExtents[d] <= powerOfTwoCoveredItems[d] / remaining)
                        {
                            frameExtents[d] *= remaining;
                            remaining = 1u;
                            break;
                        }
                    }
                }
                ALPAKA_ASSERT(remaining == 1u);

                for(uint32_t d = 0u; d < dim; ++d)
                    frameCounts[d] = std::max<uint64_t>(1u, coveredItems[d] / frameExtents[d]);
            }

            SimdFrameSchedule<T_ExtentVec> result{};
            for(uint32_t d = 0u; d < dim; ++d)
            {
                result.frameExtents[d] = static_cast<IndexType>(frameExtents[d]);
                result.numFrames[d] = static_cast<IndexType>(frameCounts[d]);
            }
            return result;
        }

        /** Provides a SIMD optimized frame specification
         *
         * The frame specification is optimized for a flat non-hierarchical execution via onAcc::worker::threadsInGrid.
         *
         * @tparam T_DataType the data type for which you would like to SIMD optimize
         * @param internalDevice must be a alpaka internal device implementation
         */
        template<typename T_DataType>
        inline constexpr auto getSimdFrameSpec(
            auto const& internalDevice,
            alpaka::concepts::Executor auto executor,
            alpaka::concepts::VectorOrScalar auto const& extents)
        {
            static_assert(executor != exec::anyExecutor, "'exec::anyExecutor' can not be used here");
            Vec extentMd = extents;
            auto deviceKind = alpaka::internal::getDeviceKind(internalDevice);
            auto deviceApi = alpaka::internal::getApi(internalDevice);
            using ExtentVecType = ALPAKA_TYPEOF(extentMd);
            // check that all extent dimensions are greater than zero
            ALPAKA_ASSERT((extentMd > ExtentVecType::fill(0u)).reduce(std::logical_and{}));
            using IndexType = alpaka::GetValueType_t<ExtentVecType>;

            ExtentVecType frameExtents = getFrameSpec(internalDevice, executor, extents).getFrameExtents();

            IndexType elementsPerFrameItem
                = static_cast<IndexType>(getNumElemPerThread<T_DataType>(deviceApi, deviceKind));

            /* Historical numFrames for the ALPAKA_FRAME_HEURISTIC=old path. */
            ExtentVecType numFrames
                = divExZero(extentMd, frameExtents * frameExtents.fill(1).rAssign(elementsPerFrameItem));

            /* The new default heuristic overwrites the frame extents and frame counts of all dimensions. The
             * legacy path keeps the historical values above, where only the fast dimension is adjusted and the
             * slow dimensions are inherited from getFrameSpec().
             */
            if(!useLegacyFrameHeuristic())
            {
                auto props = GetDeviceProperties::Op<ALPAKA_TYPEOF(internalDevice)>{}(internalDevice);

                /* multiProcessorCount is the SM/CU-like scheduling-unit count. For Intel GPUs the SYCL platform
                 * reports Xe-cores, not execution units, so no further scaling is required here.
                 */
                auto const schedule = computeSimdFrameSchedule(
                    extentMd,
                    static_cast<uint64_t>(elementsPerFrameItem),
                    static_cast<uint64_t>(props.warpSize),
                    static_cast<uint64_t>(props.multiProcessorCount),
                    static_cast<uint64_t>(props.maxThreadsPerBlock));
                frameExtents = schedule.frameExtents;
                numFrames = schedule.numFrames;
            }

            // The frame specification is not required to be a multiple of the extent, it can be smaller.
            FrameSpec frameSpec = FrameSpec{numFrames, frameExtents, executor};
            return frameSpec;
        }
    } // namespace internal
} // namespace alpaka::onHost
