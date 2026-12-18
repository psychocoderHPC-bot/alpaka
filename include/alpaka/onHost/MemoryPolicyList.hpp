/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/PolicyList.hpp"
#include "alpaka/utility.hpp"

#include <concepts>
#include <type_traits>

namespace alpaka::trait
{
    /** Identifies compile-time memory policy tags.
     *
     * Specialize this trait with std::true_type to register an application-defined memory policy. Every memory policy
     * is also registered as a general policy through IsPolicy.
     *
     * @tparam T_Policy Type to inspect.
     */
    template<typename T_Policy>
    struct IsMemoryPolicy : std::false_type
    {
    };
} // namespace alpaka::trait

namespace alpaka
{
    /** Whether a type is registered as a compile-time memory policy tag. */
    template<typename T_Policy>
    constexpr bool isMemoryPolicy_v = trait::IsMemoryPolicy<std::remove_cvref_t<T_Policy>>::value;

    namespace concepts
    {
        /** A registered, default-initializable compile-time memory policy tag. */
        template<typename T_Policy>
        concept MemoryPolicy = isMemoryPolicy_v<T_Policy> && std::default_initializable<std::remove_cvref_t<T_Policy>>;
    } // namespace concepts

    namespace trait
    {
        template<alpaka::concepts::MemoryPolicy T_Policy>
        struct IsPolicy<T_Policy> : std::true_type
        {
        };
    } // namespace trait
} // namespace alpaka

namespace alpaka::onHost
{
    /** Collection of compile-time policies describing how memory is obtained.
     *
     * Policies can be supplied in any order. The list itself imposes no category rules; the reuse factories enforce
     * that exactly one access policy is present and at most one allocation-kind policy is present.
     *
     * @tparam T_Policies Memory policy tag types contained in the bundle.
     */
    template<alpaka::concepts::MemoryPolicy... T_Policies>
    struct MemoryPolicyList : PolicyList<T_Policies...>
    {
        using Base = PolicyList<T_Policies...>;

        /** Construct a memory policy bundle.
         *
         * @param policies Compile-time memory policy tags.
         */
        constexpr MemoryPolicyList(T_Policies... policies) : Base{policies...}
        {
        }

        using Base::hasPolicy;
    };

    template<typename... T_Policies>
    MemoryPolicyList(T_Policies...) -> MemoryPolicyList<T_Policies...>;
} // namespace alpaka::onHost

namespace alpaka::concepts
{
    /** A specialization of onHost::MemoryPolicyList. */
    template<typename T_Policies>
    concept MemoryPolicyList = SpecializationOf<T_Policies, onHost::MemoryPolicyList>;
} // namespace alpaka::concepts
