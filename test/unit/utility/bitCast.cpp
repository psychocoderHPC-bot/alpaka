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

    template<typename T_To, typename T_Input>
    concept IsBitCastCallable = requires(T_Input in) { bitCast<T_To>(in); };

    // Scalar compile-time checks.
    static_assert(IsBitCastCallable<std::uint32_t, float>);
    static_assert(IsBitCastCallable<float, std::uint32_t>);
    static_assert(IsBitCastCallable<std::uint64_t, double>);
    static_assert(IsBitCastCallable<std::int16_t, std::uint16_t>);
    static_assert(IsBitCastCallable<std::uint32_t, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint64_t, std::uint32_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, std::uint64_t>);
    static_assert(!IsBitCastCallable<std::uint32_t, NonTrivial>);
    static_assert(!IsBitCastCallable<NonTrivial, std::uint32_t>);

    // Simd specialization compile-time checks (same total size, different lane type/width).
    using U32x4 = Simd<std::uint32_t, 4u>;
    using U8x16 = Simd<std::uint8_t, 16u>;
    using U16x8 = Simd<std::uint16_t, 8u>;
    static_assert(IsBitCastCallable<U8x16, U32x4>);
    static_assert(IsBitCastCallable<U32x4, U8x16>);
    static_assert(IsBitCastCallable<U16x8, U32x4>);
    static_assert(IsBitCastCallable<U32x4, U16x8>);
    static_assert(IsBitCastCallable<U32x4, U32x4>);
    static_assert(!IsBitCastCallable<Simd<std::uint8_t, 8u>, U32x4>);
    static_assert(!IsBitCastCallable<U32x4, Simd<std::uint8_t, 8u>>);
    static_assert(!IsBitCastCallable<std::uint32_t, U32x4>);

    struct TestKernelBitCast
    {
        static constexpr std::uint32_t resultWords = 23u;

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
            U32x4 const halvesBack = bitCast<U32x4>(halves);
            ok = true;
            for(std::uint32_t i = 0u; i < U32x4::width(); ++i)
                ok = ok && (halvesBack[i] == input[i]);
            out[20] = ok ? 1u : 0u;

            U8x16 const halvesBytes = bitCast<U8x16>(halves);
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

TEST_CASE("bitCast host scalar constexpr", "[utility][bitCast]")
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
}
