/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>
#include <utility>

/** @file Test alpaka::bitCast scalar and Simd specializations. Static checks run in the device
 * compiler pass and the runtime kernel verifies byte-preserving behavior on every backend.
 */
using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

namespace
{
    struct NonTrivial
    {
        int value = 0;

        NonTrivial() = default;

        NonTrivial(NonTrivial const& other)
            : value{other.value}
        {
        }

        NonTrivial& operator=(NonTrivial const&) = default;
    };

    template<typename T_Type, std::uint32_t T_width>
    struct NonTrivialEmuSimd : alpaka::internal::EmuSimd<T_Type, T_width>
    {
        using Base = alpaka::internal::EmuSimd<T_Type, T_width>;
        using Base::asNativeType;
        using Base::operator[];
        using reference = typename Base::reference;

        constexpr NonTrivialEmuSimd() = default;
        constexpr NonTrivialEmuSimd(NonTrivialEmuSimd const& other) : Base{other}
        {
        }
        constexpr NonTrivialEmuSimd(std::array<T_Type, T_width> const& base) : Base{base}
        {
        }
        constexpr NonTrivialEmuSimd(NonTrivialEmuSimd&&) = default;
        constexpr NonTrivialEmuSimd& operator=(NonTrivialEmuSimd const&) = default;
        constexpr NonTrivialEmuSimd& operator=(NonTrivialEmuSimd&&) = default;
    };

    template<typename T_Type, std::uint32_t T_width>
    struct NonTrivialArrayStorage : std::array<T_Type, T_width>
    {
        using Base = std::array<T_Type, T_width>;
        using value_type = typename Base::value_type;
        using reference = typename Base::reference;

        static consteval std::uint32_t width()
        {
            return T_width;
        }

        using Base::operator[];

        constexpr NonTrivialArrayStorage() = default;
        constexpr NonTrivialArrayStorage(NonTrivialArrayStorage const& other)
        {
            for(std::uint32_t i = 0u; i < T_width; ++i)
                Base::operator[](i) = other[i];
        }
        constexpr NonTrivialArrayStorage(Base const& base) : Base{base}
        {
        }
        constexpr NonTrivialArrayStorage(NonTrivialArrayStorage&&) = default;
        constexpr NonTrivialArrayStorage& operator=(NonTrivialArrayStorage const&) = default;
        constexpr NonTrivialArrayStorage& operator=(NonTrivialArrayStorage&&) = default;

        constexpr auto& asNativeType()
        {
            return static_cast<Base&>(*this);
        }

        constexpr auto const& asNativeType() const
        {
            return static_cast<Base const&>(*this);
        }
    };

    template<typename T_Type, std::uint32_t T_width>
    struct ConversionOnlyStorage
    {
        using value_type = T_Type;
        using reference = T_Type&;
        static consteval std::uint32_t width()
        {
            return T_width;
        }

        std::array<T_Type, T_width> data{};

        constexpr ConversionOnlyStorage() = default;
        constexpr ConversionOnlyStorage(ConversionOnlyStorage const& other) : data{other.data}
        {
        }
        constexpr ConversionOnlyStorage(ConversionOnlyStorage&&) = default;
        constexpr ConversionOnlyStorage& operator=(ConversionOnlyStorage const&) = default;
        constexpr ConversionOnlyStorage& operator=(ConversionOnlyStorage&&) = default;
        constexpr ConversionOnlyStorage(std::array<T_Type, T_width> const& base) : data{base}
        {
        }

        constexpr operator std::array<T_Type, T_width>() const
        {
            return data;
        }

        constexpr T_Type& operator[](std::uint32_t i)
        {
            return data[i];
        }

        constexpr T_Type const& operator[](std::uint32_t i) const
        {
            return data[i];
        }

        constexpr auto& asNativeType()
        {
            return data;
        }

        constexpr auto const& asNativeType() const
        {
            return data;
        }
    };

    template<typename T_Type, std::uint32_t T_width>
    struct PrivateArrayStorage : private std::array<T_Type, T_width>
    {
        using Base = std::array<T_Type, T_width>;

        using value_type = typename Base::value_type;
        using reference = typename Base::reference;
        static consteval std::uint32_t width()
        {
            return T_width;
        }

        constexpr PrivateArrayStorage() = default;
        constexpr PrivateArrayStorage(PrivateArrayStorage const& other) : Base{}
        {
            for(std::uint32_t i = 0u; i < T_width; ++i)
                static_cast<Base&>(*this)[i] = other[i];
        }
        constexpr PrivateArrayStorage(PrivateArrayStorage&&) = default;
        constexpr PrivateArrayStorage& operator=(PrivateArrayStorage const&) = default;
        constexpr PrivateArrayStorage& operator=(PrivateArrayStorage&&) = default;
        constexpr PrivateArrayStorage(std::array<T_Type, T_width> const& base) : Base{base}
        {
        }

        constexpr T_Type& operator[](std::uint32_t i)
        {
            return static_cast<Base&>(*this)[i];
        }

        constexpr T_Type const& operator[](std::uint32_t i) const
        {
            return static_cast<Base const&>(*this)[i];
        }

        constexpr auto& asNativeType()
        {
            return static_cast<Base&>(*this);
        }

        constexpr auto const& asNativeType() const
        {
            return static_cast<Base const&>(*this);
        }
    };

    template<typename T_Type, std::uint32_t T_width>
    struct PaddedStorage
    {
        using value_type = T_Type;
        using reference = T_Type&;
        static consteval std::uint32_t width()
        {
            return T_width;
        }

        std::array<T_Type, T_width> data{};
        std::uint8_t extra = 0u;

        constexpr T_Type& operator[](std::uint32_t i)
        {
            return data[i];
        }

        constexpr T_Type const& operator[](std::uint32_t i) const
        {
            return data[i];
        }

        constexpr auto& asNativeType()
        {
            return data;
        }

        constexpr auto const& asNativeType() const
        {
            return data;
        }
    };

    template<typename T_Type, std::uint32_t T_width>
    struct TrivialStoragePolicy
    {
        using value_type = T_Type;
        using reference = T_Type&;
        static consteval std::uint32_t width()
        {
            return T_width;
        }

        std::array<T_Type, T_width> data{};

        constexpr T_Type& operator[](std::uint32_t i)
        {
            return data[i];
        }

        constexpr T_Type const& operator[](std::uint32_t i) const
        {
            return data[i];
        }

        constexpr auto& asNativeType()
        {
            return data;
        }

        constexpr auto const& asNativeType() const
        {
            return data;
        }
    };

    template<typename T_To, typename T_Input>
    concept IsBitCastCallable = requires(T_Input in) { bitCast<T_To>(in); };

    using U32x4 = Simd<std::uint32_t, 4u>;
    using U8x16 = Simd<std::uint8_t, 16u>;
    using U16x8 = Simd<std::uint16_t, 8u>;
    using U8x4 = Simd<std::uint8_t, 4u>; // same total size as uint32_t
    using U16x2 = Simd<std::uint16_t, 2u>; // same total size as uint32_t
    using NonTrivialSimd4 = Simd<NonTrivial, 4u, typename alpaka::trait::GetSimdStorageType<
                                                       alpaka::api::Host,
                                                       NonTrivial,
                                                       4u>::type>;
    using EmuNonTrivialSimd4 = Simd<NonTrivial, 4u, alpaka::internal::EmuSimd<NonTrivial, 4u>>;

    // Scalar compile-time checks: callability and trait symmetry.
    static_assert(isBitCastable_v<std::uint32_t, float>);
    static_assert(isBitCastable_v<float, std::uint32_t>);
    static_assert(isBitCastable_v<std::uint64_t, double>);
    static_assert(isBitCastable_v<std::int16_t, std::uint16_t>);
    static_assert(isBitCastable_v<std::uint32_t, std::uint32_t>);
    static_assert(!isBitCastable_v<std::uint64_t, std::uint32_t>);
    static_assert(!isBitCastable_v<std::uint32_t, std::uint64_t>);
    static_assert(!isBitCastable_v<std::uint32_t, NonTrivial>);
    static_assert(!isBitCastable_v<NonTrivial, std::uint32_t>);
    static_assert(IsBitCastCallable<std::uint32_t, float>);
    static_assert(IsBitCastCallable<float, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint64_t, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, NonTrivial>);
    static_assert(!IsBitCastCallable<NonTrivial, std::uint32_t>);

    // Storage-level checks: wrappers may have user-provided copy semantics, but the storage
    // representation used by bitCast must be trivially copyable/standard-layout with exact size.
    static_assert(std::is_trivially_copyable_v<alpaka::internal::EmuSimd<std::uint32_t, 3u>>);
    static_assert(std::is_trivially_copyable_v<alpaka::internal::EmuSimd<std::uint16_t, 6u>>);
    static_assert(alpaka::internal::SimdStorageBitCast<
                  alpaka::internal::EmuSimd<std::uint32_t, 3u>,
                  std::uint32_t,
                  3u>::valid);
    static_assert(std::is_same_v<
                  typename alpaka::internal::SimdStorageBitCast<
                      alpaka::internal::EmuSimd<std::uint32_t, 3u>,
                      std::uint32_t,
                      3u>::Rep,
                  std::array<std::uint32_t, 3u>>);
#if defined(ALPAKA_HAS_STD_SIMD) && ALPAKA_HAS_STD_SIMD
    static_assert(std::is_trivially_copyable_v<alpaka::internal::StdSimd<std::uint32_t, 4u>>);
    static_assert(std::is_trivially_copyable_v<alpaka::internal::StdSimd<std::uint8_t, 16u>>);
    static_assert(std::is_trivially_copyable_v<alpaka::internal::StdSimd<std::uint16_t, 8u>>);
    using StdSimdBitsU32x4 = alpaka::internal::SimdStorageBitCast<
        alpaka::internal::StdSimd<std::uint32_t, 4u>,
        std::uint32_t,
        4u>;
    using StdSimdU32x4 = alpaka::internal::StdSimd<std::uint32_t, 4u>;
    static_assert(StdSimdBitsU32x4::valid);
    static_assert(
        !StdSimdBitsU32x4::nativeValid
        || std::is_same_v<typename StdSimdBitsU32x4::Rep, typename StdSimdU32x4::BaseType>);
    static_assert(
        StdSimdBitsU32x4::nativeValid || std::is_same_v<typename StdSimdBitsU32x4::Rep, std::array<std::uint32_t, 4u>>);
#    if defined(__SSE2__) || defined(__AVX__) || defined(__ARM_NEON)
    static_assert(StdSimdBitsU32x4::nativeValid);
#    endif
#endif

    // Negative storage-representation checks: conversion-only and private-base storage must not be
    // treated as an accessible array/base representation, and padded storage must fail size checks.
    using ConversionStorage3 = ConversionOnlyStorage<std::uint32_t, 3u>;
    using PrivateStorage3 = PrivateArrayStorage<std::uint32_t, 3u>;
    using PaddedStorage3 = PaddedStorage<std::uint32_t, 3u>;
    static_assert(alpaka::internal::SimdStoragePolicy<ConversionStorage3>);
    static_assert(alpaka::internal::SimdStoragePolicy<PrivateStorage3>);
    static_assert(alpaka::internal::SimdStoragePolicy<PaddedStorage3>);
    static_assert(!std::is_trivially_copyable_v<ConversionStorage3>);
    static_assert(!std::is_trivially_copyable_v<PrivateStorage3>);
    static_assert(std::is_trivially_copyable_v<PaddedStorage3>);
    static_assert(!alpaka::internal::SimdStorageBitCast<ConversionStorage3, std::uint32_t, 3u>::valid);
    static_assert(!alpaka::internal::SimdStorageBitCast<PrivateStorage3, std::uint32_t, 3u>::valid);
    static_assert(!alpaka::internal::SimdStorageBitCast<PaddedStorage3, std::uint32_t, 3u>::valid);
    static_assert(!isBitCastable_v<ConversionStorage3, alpaka::internal::EmuSimd<std::uint8_t, 12u>>);
    static_assert(!isBitCastable_v<alpaka::internal::EmuSimd<std::uint8_t, 12u>, ConversionStorage3>);
    static_assert(!isBitCastable_v<PrivateStorage3, alpaka::internal::EmuSimd<std::uint8_t, 12u>>);
    static_assert(!isBitCastable_v<alpaka::internal::EmuSimd<std::uint8_t, 12u>, PrivateStorage3>);
    static_assert(!isBitCastable_v<PaddedStorage3, alpaka::internal::EmuSimd<std::uint8_t, 12u>>);
    static_assert(!isBitCastable_v<alpaka::internal::EmuSimd<std::uint8_t, 12u>, PaddedStorage3>);
    static_assert(!isBitCastable_v<Simd<std::uint32_t, 3u, ConversionStorage3>, Simd<std::uint8_t, 12u>>);
    static_assert(!isBitCastable_v<Simd<std::uint32_t, 3u, PrivateStorage3>, Simd<std::uint8_t, 12u>>);
    static_assert(!isBitCastable_v<Simd<std::uint32_t, 3u, PaddedStorage3>, Simd<std::uint8_t, 12u>>);

    // Generic trivial-self-representable storage branch.
    using TrivialStorage3 = TrivialStoragePolicy<std::uint32_t, 3u>;
    static_assert(std::is_trivially_copyable_v<TrivialStorage3>);
    static_assert(alpaka::internal::SimdStoragePolicy<TrivialStorage3>);
    static_assert(alpaka::internal::SimdStorageBitCast<TrivialStorage3, std::uint32_t, 3u>::valid);
    static_assert(std::is_same_v<
                  typename alpaka::internal::SimdStorageBitCast<TrivialStorage3, std::uint32_t, 3u>::Rep,
                  TrivialStorage3>);
    static_assert(isBitCastable_v<
                  Simd<std::uint8_t, 12u, TrivialStoragePolicy<std::uint8_t, 12u>>,
                  Simd<std::uint32_t, 3u, TrivialStorage3>>);

    // Simd specialization checks: both directions, equal total size, trivially-copyable element types.
    static_assert(isBitCastable_v<U8x16, U32x4>);
    static_assert(isBitCastable_v<U32x4, U8x16>);
    static_assert(isBitCastable_v<U16x8, U32x4>);
    static_assert(isBitCastable_v<U32x4, U16x8>);
    static_assert(isBitCastable_v<U8x16, U16x8>);
    static_assert(isBitCastable_v<U16x8, U8x16>);
    static_assert(isBitCastable_v<U32x4, U32x4>);
    static_assert(IsBitCastCallable<U8x16, U32x4>);
    static_assert(IsBitCastCallable<U32x4, U8x16>);
    static_assert(!isBitCastable_v<Simd<std::uint8_t, 8u>, U32x4>);
    static_assert(!isBitCastable_v<U32x4, Simd<std::uint8_t, 8u>>);
    // Scalar<->Simd casts are rejected symmetrically on host and device.
    static_assert(!isBitCastable_v<std::uint32_t, U32x4>);
    static_assert(!isBitCastable_v<U32x4, std::uint32_t>);
    static_assert(!isBitCastable_v<std::uint8_t, U8x16>);
    static_assert(!isBitCastable_v<U8x16, std::uint8_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, U32x4>);
    static_assert(!IsBitCastCallable<U32x4, std::uint32_t>);
    // Same-size scalar<->Simd casts are still rejected by the !isSimd_v guard in both directions.
    static_assert(!isBitCastable_v<std::uint32_t, U8x4>);
    static_assert(!isBitCastable_v<U8x4, std::uint32_t>);
    static_assert(!isBitCastable_v<std::uint32_t, U16x2>);
    static_assert(!isBitCastable_v<U16x2, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, U8x4>);
    static_assert(!IsBitCastCallable<U8x4, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, U16x2>);
    static_assert(!IsBitCastCallable<U16x2, std::uint32_t>);
    // Non-trivial Simd element types are rejected in both directions.
    static_assert(!isBitCastable_v<NonTrivialSimd4, U32x4>);
    static_assert(!isBitCastable_v<U32x4, NonTrivialSimd4>);
    static_assert(!isBitCastable_v<EmuNonTrivialSimd4, U32x4>);
    static_assert(!isBitCastable_v<U32x4, EmuNonTrivialSimd4>);
    static_assert(!IsBitCastCallable<NonTrivialSimd4, U32x4>);
    static_assert(!IsBitCastCallable<U32x4, NonTrivialSimd4>);

    struct TestKernelBitCast
    {
        static constexpr std::uint32_t resultWords = 47u;

        ALPAKA_FN_ACC void operator()(auto const&, concepts::IMdSpan auto out) const
        {
            // Scalar bit-preserving casts.
            float const f = -2.5f;
            std::uint32_t const bits = bitCast<std::uint32_t>(f);
            out[0] = bits;
            out[1] = bitCast<std::uint32_t>(bitCast<float>(bits));
            std::uint16_t const s16 = bitCast<std::uint16_t>(std::int16_t{-2});
            out[2] = static_cast<std::uint32_t>(s16);

            U32x4 const input{0x01020304u, 0x11223344u, 0xAABBCCDDu, 0x55667788u};
            U8x16 const bytes = bitCast<U8x16>(input);
            for(std::uint32_t i = 0u; i < U8x16::width(); ++i)
                out[3u + i] = static_cast<std::uint32_t>(bytes[i]);

            U32x4 const roundTrip = bitCast<U32x4>(bytes);
            bool ok = true;
            for(std::uint32_t i = 0u; i < U32x4::width(); ++i)
                ok = ok && (roundTrip[i] == input[i]);
            out[19] = ok ? 1u : 0u;

            U16x8 const halves = bitCast<U16x8>(input);
            for(std::uint32_t i = 0u; i < U16x8::width(); ++i)
                out[23u + i] = static_cast<std::uint32_t>(halves[i]);
            U32x4 const halvesBack = bitCast<U32x4>(halves);
            ok = true;
            for(std::uint32_t i = 0u; i < U32x4::width(); ++i)
                ok = ok && (halvesBack[i] == input[i]);
            out[20] = ok ? 1u : 0u;

            U8x16 const halvesBytes = bitCast<U8x16>(halves);
            for(std::uint32_t i = 0u; i < U8x16::width(); ++i)
                out[31u + i] = static_cast<std::uint32_t>(halvesBytes[i]);
            U16x8 const halvesBytesBack = bitCast<U16x8>(halvesBytes);
            ok = true;
            for(std::uint32_t i = 0u; i < U16x8::width(); ++i)
                ok = ok && (halvesBytesBack[i] == halves[i]);
            out[21] = ok ? 1u : 0u;

            // Identity bitCast preserves the value (and reference/value category on host).
            std::uint32_t const identity = 0x12345678u;
            out[22] = bitCast<std::uint32_t const&>(identity);
        }
    };
} // namespace

TEST_CASE("bitCast host scalar constexpr and cv/ref handling", "[utility][bitCast]")
{
    static_assert(bitCast<std::uint32_t>(1.0f) == 0x3f800000u);
    static_assert(bitCast<float>(0x3f800000u) == 1.0f);
    static_assert(bitCast<std::uint64_t>(0x0102030405060708ull) == 0x0102030405060708ull);

    constexpr float f = -2.5f;
    constexpr std::uint32_t bits = bitCast<std::uint32_t>(f);
    CHECK(bits == std::bit_cast<std::uint32_t>(f));
    CHECK(bitCast<float>(bits) == f);

    std::uint32_t value = 0x12345678u;
    auto const& same = bitCast<std::uint32_t const&>(std::as_const(value));
    static_assert(std::is_same_v<decltype(same), std::uint32_t const&>);
    CHECK(&same == &value);

    // Non-identity target with cv/ref qualifiers returns a value of the decayed target type.
    auto const nonIdentity = bitCast<std::uint32_t const&>(f);
    static_assert(std::is_same_v<decltype(nonIdentity), std::uint32_t const>);
    CHECK(nonIdentity == std::bit_cast<std::uint32_t>(f));

    U32x4 simd{0x01020304u, 0x11223344u, 0xAABBCCDDu, 0x55667788u};
    auto const& simdConstRef = bitCast<U32x4 const&>(std::as_const(simd));
    static_assert(std::is_same_v<decltype(simdConstRef), U32x4 const&>);
    CHECK(&simdConstRef == &simd);
    auto& simdRef = bitCast<U32x4&>(simd);
    static_assert(std::is_same_v<decltype(simdRef), U32x4&>);
    CHECK(&simdRef == &simd);
    static_assert(std::is_same_v<decltype(bitCast<U32x4&&>(std::move(simd))), U32x4&&>);
}

TEST_CASE("bitCast EmuSimd storage-representation bit_cast path (host)", "[utility][bitCast]")
{
    using S3 = Simd<std::uint32_t, 3u>; // non-power-of-two width -> EmuSimd on host
    using B12 = Simd<std::uint8_t, 12u>;
    using H6 = Simd<std::uint16_t, 6u>;
    static_assert(std::is_trivially_copyable_v<alpaka::internal::EmuSimd<std::uint32_t, 3u>>);
    static_assert(std::is_trivially_copyable_v<S3>);
    static_assert(std::is_trivially_copyable_v<B12>);
    static_assert(std::is_trivially_copyable_v<H6>);
    static_assert(std::is_same_v<typename S3::Storage, alpaka::internal::EmuSimd<std::uint32_t, 3u>>);
    static_assert(isBitCastable_v<B12, S3>);
    static_assert(isBitCastable_v<S3, B12>);
    static_assert(isBitCastable_v<H6, S3>);
    static_assert(isBitCastable_v<S3, H6>);

    S3 const input{0x01020304u, 0xA1B2C3D4u, 0x11223344u};
    auto const& inputStorage = alpaka::internal::SimdBitCastAccess::storage(input);
    auto const& inputBase = alpaka::internal::SimdStorageBitCast<
        alpaka::internal::EmuSimd<std::uint32_t, 3u>,
        std::uint32_t,
        3u>::get(inputStorage);
    CHECK(static_cast<void const*>(&inputBase) == static_cast<void const*>(&inputStorage));
    B12 const bytes = bitCast<B12>(input);
    H6 const halves = bitCast<H6>(input);
    B12 const bytesDirect = std::bit_cast<B12>(input);
    for(std::uint32_t i = 0u; i < 12u; ++i)
        CHECK(bytes[i] == bytesDirect[i]);

    for(std::uint32_t i = 0u; i < 3u; ++i)
    {
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i]);
        for(std::uint32_t b = 0u; b < 4u; ++b)
            CHECK(bytes[i * 4u + b] == wordBytes[b]);
    }
    for(std::uint32_t i = 0u; i < 6u; ++i)
    {
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i / 2u]);
        std::array<std::uint8_t, 2u> const halfBytes{wordBytes[(i % 2u) * 2u], wordBytes[(i % 2u) * 2u + 1u]};
        CHECK(halves[i] == std::bit_cast<std::uint16_t>(halfBytes));
    }
    if constexpr(std::endian::native == std::endian::little)
    {
        CHECK(bytes[0] == 0x04u);
        CHECK(bytes[1] == 0x03u);
        CHECK(bytes[2] == 0x02u);
        CHECK(bytes[3] == 0x01u);
        CHECK(halves[0] == 0x0304u);
        CHECK(halves[1] == 0x0102u);
    }

    S3 const roundTrip = bitCast<S3>(bytes);
    for(std::uint32_t i = 0u; i < 3u; ++i)
        CHECK(roundTrip[i] == input[i]);
}

TEMPLATE_LIST_TEST_CASE("bitCast", "[utility][bitCast]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    onHost::Queue queue = device.makeQueue(queueKind::blocking);
    auto dOut = onHost::alloc<std::uint32_t>(device, TestKernelBitCast::resultWords);
    auto hOut = onHost::allocHost<std::uint32_t>(TestKernelBitCast::resultWords);
    for(std::uint32_t i = 0u; i < TestKernelBitCast::resultWords; ++i)
        hOut[i] = 0xFFFFFFFFu;
    onHost::memcpy(queue, dOut, hOut);

    queue.enqueue(onHost::FrameSpec{1u, 1u, exec}, KernelBundle{TestKernelBitCast{}, dOut});
    onHost::memcpy(queue, hOut, dOut);
    onHost::wait(queue);

    float const f = -2.5f;
    CHECK(hOut[0] == std::bit_cast<std::uint32_t>(f));
    CHECK(hOut[1] == std::bit_cast<std::uint32_t>(f));
    CHECK(hOut[2] == 0xFFFEu);

    U32x4 const input{0x01020304u, 0x11223344u, 0xAABBCCDDu, 0x55667788u};
    for(std::uint32_t i = 0u; i < U32x4::width(); ++i)
    {
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i]);
        for(std::uint32_t b = 0u; b < 4u; ++b)
            CHECK(hOut[3u + i * 4u + b] == static_cast<std::uint32_t>(wordBytes[b]));
        if constexpr(std::endian::native == std::endian::little)
        {
            CHECK(hOut[3u + i * 4u + 0u] == static_cast<std::uint32_t>((input[i] >> 0u) & 0xFFu));
            CHECK(hOut[3u + i * 4u + 1u] == static_cast<std::uint32_t>((input[i] >> 8u) & 0xFFu));
            CHECK(hOut[3u + i * 4u + 2u] == static_cast<std::uint32_t>((input[i] >> 16u) & 0xFFu));
            CHECK(hOut[3u + i * 4u + 3u] == static_cast<std::uint32_t>((input[i] >> 24u) & 0xFFu));
        }
    }
    CHECK(hOut[19] == 1u);
    CHECK(hOut[20] == 1u);
    CHECK(hOut[21] == 1u);
    CHECK(hOut[22] == 0x12345678u);

    // U16x8 lanes: direct expected halves and exact little-endian values.
    for(std::uint32_t k = 0u; k < U32x4::width(); ++k)
    {
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[k]);
        for(std::uint32_t h = 0u; h < 2u; ++h)
        {
            std::array<std::uint8_t, 2u> const halfBytes{wordBytes[h * 2u], wordBytes[h * 2u + 1u]};
            CHECK(hOut[23u + k * 2u + h] == static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(halfBytes)));
        }
        if constexpr(std::endian::native == std::endian::little)
        {
            CHECK(hOut[23u + k * 2u + 0u] == static_cast<std::uint32_t>(input[k] & 0xFFFFu));
            CHECK(hOut[23u + k * 2u + 1u] == static_cast<std::uint32_t>(input[k] >> 16u));
        }
    }
    // bitCast<U8x16>(U16x8) bytes match the original byte view exactly.
    for(std::uint32_t i = 0u; i < U8x16::width(); ++i)
        CHECK(hOut[31u + i] == hOut[3u + i]);
}

TEST_CASE(
    "bitCast non-trivially-copyable Simd storage with trivial array representation (host)",
    "[utility][bitCast]")
{
    using Storage3 = NonTrivialEmuSimd<std::uint32_t, 3u>;
    using Storage12 = NonTrivialEmuSimd<std::uint8_t, 12u>;
    using Storage6 = NonTrivialEmuSimd<std::uint16_t, 6u>;
    using S3 = Simd<std::uint32_t, 3u, Storage3>;
    using B12 = Simd<std::uint8_t, 12u, Storage12>;
    using H6 = Simd<std::uint16_t, 6u, Storage6>;
    static_assert(!std::is_trivially_copyable_v<Storage3>);
    static_assert(!std::is_trivially_copyable_v<S3>);
    static_assert(!std::is_trivially_copyable_v<B12>);
    static_assert(!std::is_trivially_copyable_v<H6>);
    static_assert(alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::valid);
    static_assert(alpaka::internal::SimdStorageBitCast<Storage12, std::uint8_t, 12u>::valid);
    static_assert(std::is_same_v<
                  typename alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::Rep,
                  std::array<std::uint32_t, 3u>>);
    static_assert(isBitCastable_v<B12, S3>);
    static_assert(isBitCastable_v<S3, B12>);
    static_assert(isBitCastable_v<H6, S3>);
    static_assert(isBitCastable_v<S3, H6>);

    S3 input;
    input[0] = 0x01020304u;
    input[1] = 0xA1B2C3D4u;
    input[2] = 0x11223344u;
    B12 const bytes = bitCast<B12>(input);
    H6 const halves = bitCast<H6>(input);
    S3 const roundTrip = bitCast<S3>(bytes);
    for(std::uint32_t i = 0u; i < 3u; ++i)
    {
        CHECK(roundTrip[i] == input[i]);
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i]);
        for(std::uint32_t b = 0u; b < 4u; ++b)
            CHECK(bytes[i * 4u + b] == wordBytes[b]);
    }
    for(std::uint32_t i = 0u; i < 6u; ++i)
    {
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i / 2u]);
        std::array<std::uint8_t, 2u> const halfBytes{wordBytes[(i % 2u) * 2u], wordBytes[(i % 2u) * 2u + 1u]};
        CHECK(halves[i] == std::bit_cast<std::uint16_t>(halfBytes));
    }
}

TEST_CASE("EmuSimd copy/move/assignment and alignment", "[utility][bitCast]")
{
    using E3 = alpaka::internal::EmuSimd<std::uint32_t, 3u>;
    using E4 = alpaka::internal::EmuSimd<std::uint32_t, 4u>;
    static_assert(std::is_trivially_copyable_v<E3>);
    static_assert(std::is_trivially_copyable_v<E4>);
    static_assert(std::is_standard_layout_v<E3>);
    static_assert(std::is_standard_layout_v<E4>);
    static_assert(alignof(E3) == alignof(std::uint32_t));
    static_assert(alignof(E4) == 16u);
    static_assert(sizeof(E3) == 3u * sizeof(std::uint32_t));
    static_assert(sizeof(E4) == 4u * sizeof(std::uint32_t));

    E3 original{0x11111111u, 0x22222222u, 0x33333333u};
    E3 copied{original};
    CHECK(copied[0] == original[0]);
    CHECK(copied[1] == original[1]);
    CHECK(copied[2] == original[2]);

    E3 moved{std::move(copied)};
    CHECK(moved[0] == original[0]);
    CHECK(moved[2] == original[2]);

    E3 assigned;
    assigned = original;
    CHECK(assigned[0] == original[0]);
    CHECK(assigned[1] == original[1]);
    CHECK(assigned[2] == original[2]);

    E3 moveAssigned;
    moveAssigned = std::move(assigned);
    CHECK(moveAssigned[2] == original[2]);

    alignas(E4) std::array<E4, 2u> aligned{};
    CHECK((reinterpret_cast<std::uintptr_t>(&aligned[0]) % alignof(E4)) == 0u);
    CHECK((reinterpret_cast<std::uintptr_t>(&aligned[1]) % alignof(E4)) == 0u);
}

TEST_CASE("bitCast array-derived non-trivially-copyable Simd storage (host)", "[utility][bitCast]")
{
    using Storage3 = NonTrivialArrayStorage<std::uint32_t, 3u>;
    using Storage12 = NonTrivialArrayStorage<std::uint8_t, 12u>;
    using S3 = Simd<std::uint32_t, 3u, Storage3>;
    using B12 = Simd<std::uint8_t, 12u, Storage12>;
    static_assert(!std::is_trivially_copyable_v<Storage3>);
    static_assert(!std::is_trivially_copyable_v<S3>);
    static_assert(!std::is_trivially_copyable_v<B12>);
    static_assert(alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::valid);
    static_assert(std::is_same_v<
                  typename alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::Rep,
                  std::array<std::uint32_t, 3u>>);
    static_assert(isBitCastable_v<B12, S3>);
    static_assert(isBitCastable_v<S3, B12>);

    S3 input;
    input[0] = 0x01020304u;
    input[1] = 0xA1B2C3D4u;
    input[2] = 0x11223344u;
    auto const& inputStorage = alpaka::internal::SimdBitCastAccess::storage(input);
    auto const& inputBase = alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::get(inputStorage);
    CHECK(static_cast<void const*>(&inputBase) == static_cast<void const*>(&inputStorage));
    B12 const bytes = bitCast<B12>(input);
    S3 const roundTrip = bitCast<S3>(bytes);
    for(std::uint32_t i = 0u; i < 3u; ++i)
    {
        CHECK(roundTrip[i] == input[i]);
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i]);
        for(std::uint32_t b = 0u; b < 4u; ++b)
            CHECK(bytes[i * 4u + b] == wordBytes[b]);
    }
}

TEST_CASE("bitCast generic trivial-self-representable Simd storage (host)", "[utility][bitCast]")
{
    using Storage3 = TrivialStoragePolicy<std::uint32_t, 3u>;
    using Storage12 = TrivialStoragePolicy<std::uint8_t, 12u>;
    using S3 = Simd<std::uint32_t, 3u, Storage3>;
    using B12 = Simd<std::uint8_t, 12u, Storage12>;
    static_assert(std::is_trivially_copyable_v<Storage3>);
    static_assert(alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::valid);
    static_assert(std::is_same_v<
                  typename alpaka::internal::SimdStorageBitCast<Storage3, std::uint32_t, 3u>::Rep,
                  Storage3>);
    static_assert(isBitCastable_v<B12, S3>);
    static_assert(isBitCastable_v<S3, B12>);

    S3 input;
    input[0] = 0x01020304u;
    input[1] = 0xA1B2C3D4u;
    input[2] = 0x11223344u;
    B12 const bytes = bitCast<B12>(input);
    S3 const roundTrip = bitCast<S3>(bytes);
    for(std::uint32_t i = 0u; i < 3u; ++i)
    {
        CHECK(roundTrip[i] == input[i]);
        auto const wordBytes = std::bit_cast<std::array<std::uint8_t, 4u>>(input[i]);
        for(std::uint32_t b = 0u; b < 4u; ++b)
            CHECK(bytes[i * 4u + b] == wordBytes[b]);
    }
}
