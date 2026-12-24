/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/common.hpp"
#include "alpaka/simd/concepts.hpp"
#include "alpaka/trait.hpp"

#include <bit>
#include <type_traits>
#include <utility>

namespace alpaka
{
    namespace internal
    {
        struct PCast
        {
            template<typename T_To, typename T_Input>
            struct Op
            {
                decltype(auto) operator()(auto&& any) const;
            };
        };

        struct LPCast
        {
            template<typename T_To, typename T_Input>
            struct Op
            {
                decltype(auto) operator()(auto&& any) const
                {
                    return PCast::Op<T_To, T_Input>{}(any);
                }
            };
        };

        struct BitCast
        {
            template<typename T_To, typename T_Input>
            struct Op
            {
                ALPAKA_FN_HOST_ACC constexpr auto operator()(T_Input const& input) const -> T_To
                    requires(!isSimd_v<T_Input> && !isSimd_v<T_To>
                             && std::is_trivially_copyable_v<T_Input>
                             && std::is_trivially_copyable_v<T_To>
                             && (sizeof(T_To) == sizeof(T_Input)))
                {
                    static_assert(
                        std::is_trivially_copyable_v<T_Input>,
                        "alpaka::bitCast: input type must be trivially copyable");
                    static_assert(
                        std::is_trivially_copyable_v<T_To>,
                        "alpaka::bitCast: target type must be trivially copyable");
                    static_assert(
                        sizeof(T_To) == sizeof(T_Input),
                        "alpaka::bitCast: input and target types must have the same size");
                    return std::bit_cast<T_To>(input);
                }
            };
        };

        /** Trait to constrain alpaka::bitCast; specialized for alpaka::Simd in Simd.hpp. */
        template<typename T_To, typename T_Input>
        struct IsBitCastable
            : std::bool_constant<
                  (!isSimd_v<T_To> && !isSimd_v<T_Input>) && std::is_trivially_copyable_v<T_Input>
                  && std::is_trivially_copyable_v<T_To> && (sizeof(T_To) == sizeof(T_Input))>
        {
        };
    } // namespace internal

    template<typename T_To, typename T_Input>
    inline constexpr bool isBitCastable_v = internal::IsBitCastable<T_To, T_Input>::value;

    /** Performs a static_cast on the storage type of combined data type.
     *
     * @code
     * alpaka::Vec<float, 4> foo{0.f, 0.f, 0.f, 0.f};
     * alpaka::Vec<int32_t, 4> bar = pCast<int32_t>(foo);
     * @endcode
     *
     * @tparam T_To The target type to which the input is cast.
     * @param input The input value to be cast. value_type must be castable to `T_To`.
     * @return input with exchanged value_type
     */
    template<typename T_To>
    constexpr decltype(auto) pCast(auto&& input)
        requires(isConvertible_v<typename ALPAKA_TYPEOF(input)::value_type, T_To>)
    {
        return internal::PCast::Op<T_To, ALPAKA_TYPEOF(input)>{}(input);
    }

    /** Performs a static_cast on the storage type of combined data type.
     *
     * It ensures that the conversion is lossless by requiring that the value_type of the input is lossless convertible
     * to the target type `T_To`.
     *
     * @code
     * alpaka::Vec<float, 4> foo{0.f, 0.f, 0.f, 0.f};
     * // Invalid, loss of precision due to conversion from float to int
     * // alpaka::Vec<int32_t, 4> bar = lpCast<int32_t>(foo);
     * alpaka::Vec<double, 4> bar = lpCast<double>(foo);
     * @endcode
     *
     * @tparam T_To The target type to which the input is cast.
     * @param input The input value to be cast. value_type must be castable to `T_To`.
     * @return input with exchanged value_type
     */
    template<typename T_To>
    constexpr decltype(auto) lpCast(auto&& input)
        requires(isLosslesslyConvertible_v<typename ALPAKA_TYPEOF(input)::value_type, T_To>)
    {
        return internal::LPCast::Op<T_To, ALPAKA_TYPEOF(input)>{}(input);
    }

    /** Bit-preserving reinterpretation of an object as another type.
     *
     * The input and target scalar types must be trivially copyable and have the same size. For
     * `alpaka::Simd` a specialization is provided to change the element type and width while
     * preserving the total number of bits (for example `Simd<uint32_t, W>` to
     * `Simd<uint8_t, 4 * W>`). The Simd specialization delegates to the storage policy and never
     * bit_casts the Simd wrapper: a wrapper with user-provided copy semantics (or non-standard
     * layout) is supported when its storage exposes a trivially-copyable representation with exact
     * size and no extra members/padding (a standard-layout self storage, a public/accessible
     * std::array base, EmuSimd's array base, or StdSimd's native storage/lane fallback). The cast
     * constructs the target storage and Simd through their normal constructors. The cast preserves
     * the native object representation/lane order; code that relies on a particular byte order must
     * guard endianness itself.
     *
     * @code
     * uint32_t bits = alpaka::bitCast<uint32_t>(1.0f);
     * alpaka::Simd<uint8_t, 4u> bytes = alpaka::bitCast<alpaka::Simd<uint8_t, 4u>>(alpaka::Simd<uint32_t, 1u>{});
     * @endcode
     *
     * If source and target types are identical, input is forwarded unchanged, preserving its value
     * category/references. As with pCast, binding a reference to the result when the input is a
     * temporary yields a dangling reference; keep the input alive or cast to a value type.
     *
     * @tparam T_To The target type to which the input is bit-cast (cv/ref qualifiers are stripped for
     * the target type).
     * @param input The input value to be bit-cast.
     * @return input reinterpreted as `T_To`; identical types forward input unchanged.
     */
    template<typename T_To>
    ALPAKA_FN_HOST_ACC constexpr decltype(auto) bitCast(auto&& input)
        requires isBitCastable_v<std::remove_cvref_t<T_To>, ALPAKA_TYPEOF(input)>
    {
        using Target = std::remove_cvref_t<T_To>;
        using Input = ALPAKA_TYPEOF(input);
        if constexpr(std::is_same_v<Target, Input>)
            return std::forward<decltype(input)>(input);
        else
            return internal::BitCast::Op<Target, Input>{}(input);
    }
} // namespace alpaka
