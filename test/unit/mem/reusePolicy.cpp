/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

/** @file Compile-time checks for the reuse policy resolver and the public memory policy list. */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_test_macros.hpp>

#include <type_traits>
#include <utility>

namespace h = alpaka::onHost;
namespace i = alpaka::onHost::internal;
namespace a = alpaka::access;
namespace k = alpaka::allocKind;

namespace
{
    struct UnknownPolicy
    {
    };

    struct RegisteredButUncategorized
    {
    };
} // namespace

namespace alpaka::trait
{
    template<>
    struct IsMemoryPolicy<RegisteredButUncategorized> : std::true_type
    {
    };
} // namespace alpaka::trait

namespace
{
    template<bool Deferred, class... P>
    requires i::ValidReusePack<Deferred, P...>
    constexpr auto resolve(h::MemoryPolicyList<P...> const&)
    {
        using Selection = i::ReuseSelection<Deferred, P...>;
        return std::pair{Selection::getMemoryAccess(), Selection::getAllocationKind()};
    }

    template<bool Deferred, class First, class... Rest>
    requires i::ValidReusePack<Deferred, First, Rest...>
    constexpr auto resolve(First first, Rest... rest)
    {
        return resolve<Deferred>(h::MemoryPolicyList{first, rest...});
    }

    template<bool Deferred, class... P>
    concept Accepted = requires(P... policies) { resolve<Deferred>(policies...); };

    // ----- policy registration -------------------------------------------------
    static_assert(alpaka::concepts::MemoryPolicy<a::Read>);
    static_assert(alpaka::concepts::MemoryPolicy<k::Mapped>);
    static_assert(!alpaka::concepts::MemoryPolicy<int>);
    static_assert(!alpaka::concepts::MemoryPolicy<UnknownPolicy>);
    static_assert(alpaka::concepts::MemoryPolicy<RegisteredButUncategorized>);
    static_assert(alpaka::concepts::Policy<a::Read>);

    // ----- list order and normalization ----------------------------------------
    constexpr auto list = h::MemoryPolicyList{k::mapped, a::read};
    using Expected = std::pair<a::Read, k::Mapped>;
    static_assert(std::same_as<decltype(resolve<false>(list)), Expected>);
    static_assert(std::same_as<decltype(resolve<false>(a::read, k::mapped)), Expected>);
    static_assert(std::same_as<decltype(resolve<false>(k::mapped, a::read)), Expected>);
    static_assert(std::same_as<
                  decltype(resolve<false>(a::read, k::mapped)),
                  decltype(resolve<false>(h::MemoryPolicyList{k::mapped, a::read}))>);
    static_assert(std::same_as<decltype(resolve<true>(a::write)), std::pair<a::Write, k::Automatic>>);
    static_assert(list.hasPolicy(a::read));
    static_assert(list.hasPolicy(k::mapped));

    // ----- positive requests ---------------------------------------------------
    static_assert(Accepted<false, a::Read, k::Device>);
    static_assert(Accepted<false, a::Write, k::Unified>);
    static_assert(Accepted<true, a::Write>);
    static_assert(Accepted<true, k::Automatic, a::ReadWrite>);

    // ----- missing, conflicting and unknown policies ---------------------------
    static_assert(!Accepted<false>);
    static_assert(!Accepted<false, h::MemoryPolicyList<>>);
    static_assert(!Accepted<false, k::Device>);
    static_assert(!Accepted<false, a::Read, a::Read>);
    static_assert(!Accepted<false, a::Read, a::Write>);
    static_assert(!Accepted<false, a::Read, k::Device, k::Mapped>);
    static_assert(!Accepted<false, a::Read, UnknownPolicy>);
    static_assert(!Accepted<false, a::Read, RegisteredButUncategorized>);
    static_assert(!Accepted<false, decltype(list), a::Read>);
    static_assert(!Accepted<true, decltype(list)>);

    // ----- deferred rejects explicit placement ---------------------------------
    static_assert(!Accepted<true, a::Write, k::Device>);
    static_assert(!Accepted<true, k::Unified, a::Write>);

    // ----- duplicate identical tags fail while forming a MemoryPolicyList ------
    // `h::MemoryPolicyList{a::Read{}, a::Read{}}` is rejected by PolicyList's IsParameterPackSet constraint, so the
    // negative case is exercised through the resolver above (read + read and device + mapped).
} // namespace

TEST_CASE("reuse policy compile-time checks", "[mem][reusePolicy]")
{
    SUCCEED("compile-time policy assertions passed");
}
