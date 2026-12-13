/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/onHost/Device.hpp"
#include "alpaka/onHost/Queue.hpp"
#include "alpaka/onHost/mem/ReuseBuffer.hpp"
#include "alpaka/onHost/mem/ReusePolicy.hpp"
#include "alpaka/onHost/mem/stdContainer.hpp"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace alpaka::onHost::internal
{
    /** Whether the source exposes an alpaka API and a pointer-valued data accessor. */
    template<typename S>
    consteval bool hasReusableDataSource()
    {
        if constexpr(!requires(S& src) { alpaka::internal::getApi(src); })
            return false;
        else if constexpr(!requires(S& src) { src.data(); })
            return false;
        else
            return std::is_pointer_v<decltype(std::declval<S&>().data())>;
    }

    /** Validate the source object and the requested access against the source constness. */
    template<bool Deferred, typename S, typename... P>
    consteval bool validReuseSource()
    {
        if constexpr(!ValidReusePack<Deferred, P...>)
            return false;
        else if constexpr(!hasReusableDataSource<S>())
            return false;
        else
        {
            using Element = ReuseElement<S>;
            using Access = typename ReuseSelection<Deferred, P...>::Access;
            return !std::is_volatile_v<Element> && std::is_trivially_copyable_v<Element>
                   && (std::same_as<Access, alpaka::access::Read> || !std::is_const_v<Element>);
        }
    }

    template<bool Deferred, typename S, typename... P>
    concept ValidReuseSource = validReuseSource<Deferred, S, P...>();

    /** Select the allocator matching the requested allocation kind. */
    template<bool Deferred, typename T, typename Kind, typename Handle, typename Extents>
    auto allocateReuseStorage(Handle const& handle, Extents const& extents)
    {
        if constexpr(Deferred)
            return alpaka::onHost::allocDeferred<T>(handle, extents);
        else if constexpr(std::same_as<Kind, alpaka::allocKind::Mapped>)
            return alpaka::onHost::allocMapped<T>(handle, extents);
        else if constexpr(std::same_as<Kind, alpaka::allocKind::Unified>)
            return alpaka::onHost::allocUnified<T>(handle, extents);
        else
            return alpaka::onHost::alloc<T>(handle, extents);
    }

    /** Whether the selected allocator is implemented for the enabled backend.
     *
     * The primary allocation customization points are declared without a definition for unsupported backends. The
     * detection happens through the value type of the allocation expression inside a requires-expression, so an
     * unsupported backend disables the factory overload instead of failing inside its body.
     */
    template<bool Deferred, typename Kind, typename Handle, typename T, typename Extents>
    consteval bool reuseAllocatorAvailable()
    {
        return requires(Handle const& handle, Extents const& extents) {
            typename decltype(allocateReuseStorage<Deferred, T, Kind>(handle, extents))::value_type;
        };
    }

    /** Validate a factory request including source shape, policies and allocator availability. */
    template<bool Deferred, typename Handle, typename S, typename... P>
    consteval bool validReuseRequest()
    {
        if constexpr(!validReuseSource<Deferred, S, P...>())
            return false;
        else
        {
            using Selection = ReuseSelection<Deferred, P...>;
            return reuseAllocatorAvailable<
                Deferred,
                typename Selection::Kind,
                Handle,
                std::remove_const_t<ReuseElement<S>>,
                ReuseExtents<S>>();
        }
    }

    template<bool Deferred, typename Handle, typename S, typename... P>
    concept ValidReuseRequest = validReuseRequest<Deferred, Handle, S, P...>();

    /** Whether any dimension of the logical range is empty. */
    template<alpaka::concepts::Vector T_Extents>
    constexpr bool isEmptyReuseRange(T_Extents const& extents)
    {
        for(uint32_t d = 0u; d < T_Extents::dim(); ++d)
            if(extents[d] == 0u)
                return true;
        return false;
    }

    /** Whether the source API is allowed to back reuse on the target device.
     *
     * Reuse across two different APIs is limited to plain host memory on CPU-like devices. The accessibility query
     * remains the final decision, but it cannot certify cross-runtime legality on its own: a foreign-runtime pointer
     * (for example CUDA managed memory) can be reported accessible to the wrong device kind.
     */
    template<typename T_OriginalApi, typename T_DeviceApi, typename T_DeviceKind>
    consteval bool apiAllowsReuse()
    {
        if constexpr(std::same_as<T_OriginalApi, T_DeviceApi>)
            return true;
        else
            return std::same_as<T_OriginalApi, alpaka::api::Host>
                   && (std::same_as<T_DeviceKind, alpaka::deviceKind::Cpu>
                       || std::same_as<T_DeviceKind, alpaka::deviceKind::NumaCpu>);
    }

    /** Decide whether the original region can be used directly on the target device.
     *
     * Reuse requires a compatible API pairing, a non-null pointer, a contiguous innermost dimension and a positive
     * accessibility answer. The API condition exists even though device accessibility is the deciding question: a
     * foreign-runtime pointer can be reported accessible to the wrong device kind. Within one API, and for host
     * memory on CPU-like devices, the accessibility query has the final word (for example a SYCL CPU device). A
     * throwing accessibility query (for example pointer-attribute probing of unregistered host memory) is treated as
     * false.
     */
    template<typename T_Device, typename T_Original>
    bool canReuseOnDevice(T_Device const& device, T_Original const& original)
    {
        using OriginalApi = ALPAKA_TYPEOF(std::remove_cvref_t<T_Original>::getApi());
        using DeviceApi = ALPAKA_TYPEOF(device.getApi());
        using DeviceKind = ALPAKA_TYPEOF(device.getDeviceKind());
        if constexpr(!apiAllowsReuse<OriginalApi, DeviceApi, DeviceKind>())
            return false;

        if(original.data() == nullptr)
            return false;
        // Redundant by construction: the view already enforces an innermost pitch of sizeof(value_type).
        constexpr uint32_t dim = std::remove_cvref_t<T_Original>::dim();
        using Element = std::remove_cvref_t<decltype(*original.data())>;
        if(original.getPitches()[dim - 1u] != sizeof(Element))
            return false;
        try
        {
            return alpaka::onHost::isDataAccessible(device, original);
        }
        catch(...)
        {
            return false;
        }
    }

    /** Shared implementation of the ordinary and deferred reuse factories. */
    template<bool Deferred, typename Handle, typename S, typename... P>
    requires ValidReuseRequest<Deferred, Handle, S, P...>
    auto buildReuse(Handle const& handle, S& src, MemoryPolicyList<P...> const&)
    {
        using Selection = ReuseSelection<Deferred, P...>;
        using Access = typename Selection::Access;
        using Kind = typename Selection::Kind;
        using Element = std::remove_const_t<ReuseElement<S>>;

        decltype(auto) device = [&]() -> decltype(auto)
        {
            if constexpr(Deferred)
                return handle.getDevice();
            else
                return (handle);
        }();

        using Api = ALPAKA_TYPEOF(device.getApi());
        using DeviceKind = ALPAKA_TYPEOF(device.getDeviceKind());
        using Result = ReuseBuffer<Api, DeviceKind, Access, S>;

        auto original = alpaka::makeView(src);
        auto const extents = original.getExtents();

        if(isEmptyReuseRange(extents))
            return ReuseBufferFactory::borrow<Result>(original);

        if(original.data() == nullptr)
            throw std::invalid_argument(
                "alpaka::onHost::allocOrReuse: source reports null data with non-zero extents");

        if constexpr(std::same_as<Kind, alpaka::allocKind::Automatic>)
        {
            if(canReuseOnDevice(device, original))
                return ReuseBufferFactory::borrow<Result>(original);
        }

        auto owner = allocateReuseStorage<Deferred, Element, Kind>(handle, extents);
        static_assert(
            std::same_as<decltype(owner), typename Result::SharedBufferType>,
            "allocOrReuse: the selected allocator must yield the ordinary shared-buffer type");
        if constexpr(Deferred)
            return ReuseBufferFactory::ownDeferred<Result>(original, std::move(owner), handle);
        else
            return ReuseBufferFactory::own<Result>(original, std::move(owner));
    }
} // namespace alpaka::onHost::internal

namespace alpaka::onHost
{
    /** Obtain usable target storage, reusing the source allocation when possible.
     *
     * @param device target device
     * @param source named API-aware object whose shape and storage are inspected
     * @param policies normalized memory policy list
     * @return a move-only ReuseBuffer aliasing the source or owning a fresh allocation
     */
    template<concepts::Device T_Device, typename T_Source, alpaka::concepts::MemoryPolicy... T_Policies>
    requires internal::ValidReuseRequest<false, T_Device, T_Source, T_Policies...>
    [[nodiscard]] auto allocOrReuse(
        T_Device const& device,
        T_Source& source,
        MemoryPolicyList<T_Policies...> const& policies)
    {
        return internal::buildReuse<false>(device, source, policies);
    }

    template<
        concepts::Device T_Device,
        typename T_Source,
        alpaka::concepts::MemoryPolicy T_First,
        alpaka::concepts::MemoryPolicy... T_Rest>
    requires internal::ValidReuseRequest<false, T_Device, T_Source, T_First, T_Rest...>
    [[nodiscard]] auto allocOrReuse(T_Device const& device, T_Source& source, T_First first, T_Rest... rest)
    {
        return allocOrReuse(device, source, MemoryPolicyList{first, rest...});
    }

    /** Obtain usable target storage with a queue-ordered deferred allocation on a miss.
     *
     * The deferred factory accepts only the automatic placement policy and requires an implemented deferred allocator
     * for the enabled backend.
     */
    template<
        typename T_Device,
        alpaka::concepts::QueuePolicyList T_QueuePolicies,
        typename T_Source,
        alpaka::concepts::MemoryPolicy... T_Policies>
    requires internal::ValidReuseRequest<true, Queue<T_Device, T_QueuePolicies>, T_Source, T_Policies...>
    [[nodiscard]] auto allocOrReuseDeferred(
        Queue<T_Device, T_QueuePolicies> const& queue,
        T_Source& source,
        MemoryPolicyList<T_Policies...> const& policies)
    {
        return internal::buildReuse<true>(queue, source, policies);
    }

    template<
        typename T_Device,
        alpaka::concepts::QueuePolicyList T_QueuePolicies,
        typename T_Source,
        alpaka::concepts::MemoryPolicy T_First,
        alpaka::concepts::MemoryPolicy... T_Rest>
    requires internal::ValidReuseRequest<true, Queue<T_Device, T_QueuePolicies>, T_Source, T_First, T_Rest...>
    [[nodiscard]] auto allocOrReuseDeferred(
        Queue<T_Device, T_QueuePolicies> const& queue,
        T_Source& source,
        T_First first,
        T_Rest... rest)
    {
        return allocOrReuseDeferred(queue, source, MemoryPolicyList{first, rest...});
    }
} // namespace alpaka::onHost
