/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/onHost/MemoryPolicyList.hpp"

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace alpaka::access
{
    /** The result may be read, the exposed element type is const-qualified. */
    struct Read
    {
    };

    /** The result may be written, old values are discarded by the caller. */
    struct Write
    {
    };

    /** The result may be read and written. */
    struct ReadWrite
    {
    };

    inline constexpr Read read{};
    inline constexpr Write write{};
    inline constexpr ReadWrite readWrite{};
} // namespace alpaka::access

namespace alpaka::allocKind
{
    /** Reuse the source allocation when it is accessible on the target, otherwise allocate. */
    struct Automatic
    {
    };

    /** Require an ordinary allocation owned by the target device, always allocate. */
    struct Device
    {
    };

    /** Require a host allocation mapped into the target address space, always allocate. */
    struct Mapped
    {
    };

    /** Require unified memory, always allocate. */
    struct Unified
    {
    };

    inline constexpr Automatic automatic{};
    inline constexpr Device device{};
    inline constexpr Mapped mapped{};
    inline constexpr Unified unified{};
} // namespace alpaka::allocKind

namespace alpaka::category
{
    /** Category predicate selecting memory access policies. */
    struct MemoryAccess
    {
        template<class P>
        constexpr bool operator()(P) const
        {
            return std::same_as<P, access::Read> || std::same_as<P, access::Write>
                   || std::same_as<P, access::ReadWrite>;
        }
    };

    /** Category predicate selecting allocation-kind policies. */
    struct AllocationKind
    {
        template<class P>
        constexpr bool operator()(P) const
        {
            return std::same_as<P, allocKind::Automatic> || std::same_as<P, allocKind::Device>
                   || std::same_as<P, allocKind::Mapped> || std::same_as<P, allocKind::Unified>;
        }
    };
} // namespace alpaka::category

namespace alpaka::trait
{
    template<>
    struct IsMemoryPolicy<access::Read> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<access::Write> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<access::ReadWrite> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<allocKind::Automatic> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<allocKind::Device> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<allocKind::Mapped> : std::true_type
    {
    };

    template<>
    struct IsMemoryPolicy<allocKind::Unified> : std::true_type
    {
    };
} // namespace alpaka::trait

namespace alpaka::onHost::internal
{
    /** Integration point for an additional placement/property category. Always false in the standalone feature. */
    template<class P>
    inline constexpr bool isReuseProperty = false;

    template<class P>
    inline constexpr bool isReuseAccess = category::MemoryAccess{}(P{});

    template<class P>
    inline constexpr bool isReuseKind = category::AllocationKind{}(P{});

    /** Validate a normalized policy pack for one factory.
     *
     * A valid pack contains exactly one access policy and at most one allocation-kind policy. Every policy must be a
     * registered memory policy carrying one of the recognized categories. The deferred factory additionally rejects
     * explicit non-automatic placement.
     */
    template<bool Deferred, class... Policies>
    consteval bool validReusePack()
    {
        if constexpr(!(alpaka::concepts::MemoryPolicy<Policies> && ...))
            return false;
        else
        {
            constexpr auto countAccess = (std::size_t{0} + ... + isReuseAccess<std::remove_cvref_t<Policies>>);
            constexpr auto countKind = (std::size_t{0} + ... + isReuseKind<std::remove_cvref_t<Policies>>);
            constexpr auto countProperty = (std::size_t{0} + ... + isReuseProperty<std::remove_cvref_t<Policies>>);

            constexpr bool known
                = ((isReuseAccess<std::remove_cvref_t<Policies>> || isReuseKind<std::remove_cvref_t<Policies>>
                    || isReuseProperty<std::remove_cvref_t<Policies>>)
                   && ...);

            constexpr bool deferredOK
                = ((!isReuseKind<std::remove_cvref_t<Policies>>
                    || std::same_as<std::remove_cvref_t<Policies>, allocKind::Automatic>)
                   && ...);

            return known && countAccess == 1 && countKind <= 1 && countProperty <= 1 && (!Deferred || deferredOK);
        }
    }

    template<bool Deferred, class... P>
    concept ValidReusePack = validReusePack<Deferred, P...>();

    /** Normalized access and allocation-kind selection for a validated policy pack. */
    template<bool Deferred, class... P>
    requires ValidReusePack<Deferred, P...>
    struct ReuseSelection : alpaka::PolicyList<std::remove_cvref_t<P>...>
    {
        using Base = alpaka::PolicyList<std::remove_cvref_t<P>...>;

        /** Return the single selected access policy. */
        static constexpr auto getMemoryAccess()
        {
            // Exactly one match is guaranteed by the requires-clause.
            return Base::search(category::MemoryAccess{}, access::Read{});
        }

        /** Return the selected allocation-kind policy, defaulting to automatic. */
        static constexpr auto getAllocationKind()
        {
            return Base::search(category::AllocationKind{}, allocKind::automatic);
        }

        using Access = decltype(getMemoryAccess());
        using Kind = decltype(getAllocationKind());
    };
} // namespace alpaka::onHost::internal
