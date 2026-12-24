/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 *
 * Portable single-source BLAKE3 implementation for the benchmark.
 *
 * Algorithm mapping:
 *  - One SIMD lane is one independent compression job: either one 1 KiB chunk of a message or one
 *    parent-node merge during tree reduction. State words stay as 16 SoA SIMD registers
 *    (v0..v15); message words are staged in a small local SoA array and loaded per scheduled G
 *    call, keeping live register pressure near 16 state vectors plus temporaries.
 *  - Chunk jobs are laid out as consecutive padded 1 KiB slots of the input buffer. Each lane loads
 *    its own 64 B block into local staging and transposes the words into the SoA message array.
 *    Aligned full blocks use a contiguous 64-byte load; partial/unaligned blocks use a bounded
 *    byte-safe path.
 *  - The tree is reduced bottom-up using the BLAKE3 specification tree shape: every subtree splits
 *    into its largest power-of-two left child and the remaining right child. Internal node jobs are
 *    grouped by height so each level is one parallel kernel launch.
 *
 * Scope: standard unkeyed BLAKE3 with the default 32-byte output only. Keyed hashing, derive_key,
 * extended XOF output beyond 32 bytes (output_block_counter > 0), and seeking/subtree hashing are
 * intentionally out of scope for this benchmark.
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

// Host-only GCC/Clang builtins and std::simd helpers are valid only in a native host pass, not
// in CUDA/HIP/SYCL device passes (including nvcc/hipcc translation passes).
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && !defined(__CUDA__) \
    && !defined(__HIP__) && !defined(__SYCL_DEVICE_ONLY__) && !defined(__CUDA_ARCH__) \
    && !defined(__HIP_DEVICE_COMPILE__)
#    define BLAKE3_BENCH_HOST_NATIVE_BUILTINS 1
#else
#    define BLAKE3_BENCH_HOST_NATIVE_BUILTINS 0
#endif

namespace blake3_bench
{
    inline constexpr bool blake3LittleEndian = (std::endian::native == std::endian::little);
    inline constexpr std::uint32_t BLAKE3_BLOCK_LEN = 64u;
    inline constexpr std::uint32_t BLAKE3_CHUNK_LEN = 1024u;
    inline constexpr std::uint32_t BLAKE3_OUT_LEN = 32u;
    inline constexpr std::uint32_t BLAKE3_MAX_TREE_FUSE_HEIGHT = 5u;

    /// Mirrors alpaka::onAcc::SimdAlgo's pack configuration formula for a byte budget so host
    /// statistics and kernel execution use identical SIMD width and packs-per-call values.
    struct Blake3SimdPackConfig
    {
        std::uint32_t simdWidth;
        std::uint32_t packsPerCall;
    };

    ALPAKA_FN_HOST_ACC constexpr Blake3SimdPackConfig blake3SimdPackConfig(
        std::uint32_t archWidth,
        std::uint32_t cachelineBytes,
        std::uint32_t maxConcurrencyBytes)
    {
        std::uint32_t const maxWidthAllowed = maxConcurrencyBytes / sizeof(std::uint32_t);
        std::uint32_t const clampedWidth = std::max(std::min(archWidth, maxWidthAllowed), 1u);
        std::uint32_t const simdWidth = std::bit_floor(clampedWidth);
        std::uint32_t const simdWidthInByte = simdWidth * sizeof(std::uint32_t);
        std::uint32_t const packsToUse = std::max(maxConcurrencyBytes / simdWidthInByte, 1u);
        std::uint32_t const packsPerCacheLine = std::max(cachelineBytes / simdWidthInByte, 1u);
        std::uint32_t packsPerCall = packsToUse;
        if(packsToUse >= packsPerCacheLine)
            packsPerCall = std::max((packsToUse / packsPerCacheLine) * packsPerCacheLine, 1u);
        return {simdWidth, packsPerCall};
    }

    template<typename T_Api, typename T_Kind, std::uint32_t T_MaxConcurrencyBytes>
    ALPAKA_FN_HOST_ACC constexpr Blake3SimdPackConfig blake3SimdPackConfigFor()
    {
        return blake3SimdPackConfig(
            alpaka::getArchSimdWidth<std::uint32_t>(T_Api{}, T_Kind{}),
            alpaka::getCachelineSize(T_Api{}, T_Kind{}),
            T_MaxConcurrencyBytes);
    }

    /// Shared padded-extent decision used by both kernels and host statistics. Returns the padded
    /// job count, or totalJobs when padding is not applicable or would overflow the 32-bit extent.
    ALPAKA_FN_HOST_ACC constexpr std::uint32_t blake3PaddedJobsForConfig(
        std::uint32_t totalJobs,
        std::uint32_t gridWorkers,
        Blake3SimdPackConfig cfg)
    {
        std::uint32_t const simdWidth = cfg.simdWidth;
        if(simdWidth <= 1u || gridWorkers == 0u || (totalJobs % simdWidth) != 0u)
            return totalJobs;
        std::uint64_t const packs64 = static_cast<std::uint64_t>(totalJobs) / simdWidth;
        std::uint64_t const workers = static_cast<std::uint64_t>(gridWorkers);
        std::uint64_t const packsPerRound = workers * static_cast<std::uint64_t>(cfg.packsPerCall);
        if(packsPerRound == 0ull)
            return totalJobs;
        std::uint64_t const paddedPacks = ((packs64 + packsPerRound - 1ull) / packsPerRound) * packsPerRound;
        std::uint64_t const paddedJobs = paddedPacks * static_cast<std::uint64_t>(simdWidth);
        if(paddedJobs <= std::numeric_limits<std::uint32_t>::max())
            return static_cast<std::uint32_t>(paddedJobs);
        return totalJobs;
    }

    template<typename T_Api, typename T_Kind, std::uint32_t T_MaxConcurrencyBytes>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint32_t blake3PaddedJobs(
        std::uint32_t totalJobs,
        std::uint32_t gridWorkers)
    {
        constexpr Blake3SimdPackConfig cfg = blake3SimdPackConfigFor<T_Api, T_Kind, T_MaxConcurrencyBytes>();
        return blake3PaddedJobsForConfig(totalJobs, gridWorkers, cfg);
    }

    inline constexpr std::uint32_t BLAKE3_CHUNK_START = 1u;
    inline constexpr std::uint32_t BLAKE3_CHUNK_END = 2u;
    inline constexpr std::uint32_t BLAKE3_PARENT = 4u;
    inline constexpr std::uint32_t BLAKE3_ROOT = 8u;

    inline constexpr std::uint32_t BLAKE3_IV0 = 0x6A09E667u;
    inline constexpr std::uint32_t BLAKE3_IV1 = 0xBB67AE85u;
    inline constexpr std::uint32_t BLAKE3_IV2 = 0x3C6EF372u;
    inline constexpr std::uint32_t BLAKE3_IV3 = 0xA54FF53Au;
    inline constexpr std::uint32_t BLAKE3_IV4 = 0x510E527Fu;
    inline constexpr std::uint32_t BLAKE3_IV5 = 0x9B05688Cu;
    inline constexpr std::uint32_t BLAKE3_IV6 = 0x1F83D9ABu;
    inline constexpr std::uint32_t BLAKE3_IV7 = 0x5BE0CD19u;

    /// BLAKE3 message permutation schedule resolved at compile time per round/word.
    template<std::uint32_t R, std::uint32_t I>
    ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC constexpr std::uint32_t blake3MsgIndex()
    {
        constexpr std::uint8_t schedule[7][16] = {
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
            {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
            {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
            {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
            {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
            {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
            {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
        };
        return static_cast<std::uint32_t>(schedule[R][I]);
    }

    template<std::uint32_t N, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr T_Simd blake3RotrShift(T_Simd const& x)
    {
        return (x >> N) | (x << (32u - N));
    }

    /// Portable byte-shuffle rotate shared by CPU and GPU via alpaka::bitCast.
    template<std::uint32_t N, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr T_Simd blake3RotrBitCast(T_Simd const& x)
    {
        if constexpr((N == 8u || N == 16u) && blake3LittleEndian)
        {
            constexpr std::uint32_t W = T_Simd::width();
            using ByteSimd = alpaka::Simd<std::uint8_t, 4u * W>;
            ByteSimd const bytes = alpaka::bitCast<ByteSimd>(x);
            using NativeByte = std::remove_cvref_t<decltype(bytes.asStorage().asNativeType())>;
            NativeByte const& byteStorage = bytes.asStorage().asNativeType();
            constexpr std::uint32_t shift = (N == 8u) ? 1u : 2u;
            NativeByte const rotated(
                [&](std::uint32_t const i) constexpr -> std::uint8_t
                {
                    return byteStorage[(i / 4u) * 4u + ((i % 4u + shift) & 3u)];
                });
            typename ByteSimd::Storage const storage(rotated);
            return alpaka::bitCast<T_Simd>(ByteSimd{storage});
        }
        else
            return blake3RotrShift<N>(x);
    }

    // Measured selection: the shared bitCast byte-shuffle rotate wins/ties on AVX2 host CPUs
    // with std::simd trivially-copyable storage. AVX-512 hosts lower shift/or to vprord, GPU
    // device code (CUDA/HIP/SYCL) and EmuSimd/no-std-simd hosts are faster/safer with shifts.
    // BLAKE3_FORCE_BITCAST_ROTATE only overrides the host StdSimd/trivially-copyable selection;
    // it never enables the bitCast rotate in device passes and little-endian stays mandatory.
#ifndef BLAKE3_FORCE_BITCAST_ROTATE
#    define BLAKE3_FORCE_BITCAST_ROTATE 0
#endif

#if !BLAKE3_BENCH_HOST_NATIVE_BUILTINS
#    define BLAKE3_BENCH_USE_BITCAST_ROTATE 0
#elif BLAKE3_FORCE_BITCAST_ROTATE
#    define BLAKE3_BENCH_USE_BITCAST_ROTATE 1
#elif !defined(__AVX512F__) && defined(ALPAKA_HAS_STD_SIMD) && ALPAKA_HAS_STD_SIMD
#    define BLAKE3_BENCH_USE_BITCAST_ROTATE 1
#else
#    define BLAKE3_BENCH_USE_BITCAST_ROTATE 0
#endif

    template<std::uint32_t N, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr T_Simd blake3Rotr(T_Simd const& x)
    {
#if BLAKE3_BENCH_USE_BITCAST_ROTATE
        // Little-endian is a hard precondition for the byte-shuffle algorithm, including FORCE.
        if constexpr(blake3LittleEndian)
        {
            using ByteSimd = alpaka::Simd<std::uint8_t, 4u * T_Simd::width()>;
            if constexpr(
                alpaka::isBitCastable_v<ByteSimd, T_Simd>
                && ((BLAKE3_FORCE_BITCAST_ROTATE != 0)
                    || (std::is_same_v<ALPAKA_TYPEOF(alpaka::thisApi()), alpaka::api::Host>
                        && std::is_trivially_copyable_v<T_Simd>
                        && std::is_trivially_copyable_v<typename T_Simd::Storage>)))
                return blake3RotrBitCast<N>(x);
            else
                return blake3RotrShift<N>(x);
        }
        else
            return blake3RotrShift<N>(x);
#else
        return blake3RotrShift<N>(x);
#endif
    }

    /// Host self-test: bitCast byte-shuffle rotate must agree with the shift rotate on both
    /// StdSimd and EmuSimd storage (non-power-of-two width) host Simd types.
    template<typename T_Simd>
    ALPAKA_FN_HOST bool blake3RotrParityCheckHost()
    {
        using ByteSimd = alpaka::Simd<std::uint8_t, 4u * T_Simd::width()>;
        if constexpr(!alpaka::isBitCastable_v<ByteSimd, T_Simd>)
            return true;
        else
        {
            T_Simd x;
            for(std::uint32_t i = 0u; i < T_Simd::width(); ++i)
                x[i] = static_cast<std::uint32_t>(
                    (0x9E3779B9u * (i + 1u)) ^ (0xA5A5A5A5u >> (i & 7u)));
            auto const b8 = blake3RotrBitCast<8u>(x);
            auto const s8 = blake3RotrShift<8u>(x);
            auto const b16 = blake3RotrBitCast<16u>(x);
            auto const s16 = blake3RotrShift<16u>(x);
            bool ok = true;
            for(std::uint32_t i = 0u; i < T_Simd::width(); ++i)
                ok = ok && (b8[i] == s8[i]) && (b16[i] == s16[i]);
            return ok;
        }
    }

    /// Chaining value / 32-byte hash output, one SIMD vector per word.
    template<typename T_Simd>
    struct Blake3Cv
    {
        T_Simd c0;
        T_Simd c1;
        T_Simd c2;
        T_Simd c3;
        T_Simd c4;
        T_Simd c5;
        T_Simd c6;
        T_Simd c7;
    };

    template<typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC Blake3Cv<T_Simd> blake3InitCv()
    {
        Blake3Cv<T_Simd> cv;
        cv.c0 = T_Simd::fill(BLAKE3_IV0);
        cv.c1 = T_Simd::fill(BLAKE3_IV1);
        cv.c2 = T_Simd::fill(BLAKE3_IV2);
        cv.c3 = T_Simd::fill(BLAKE3_IV3);
        cv.c4 = T_Simd::fill(BLAKE3_IV4);
        cv.c5 = T_Simd::fill(BLAKE3_IV5);
        cv.c6 = T_Simd::fill(BLAKE3_IV6);
        cv.c7 = T_Simd::fill(BLAKE3_IV7);
        return cv;
    }

    /// Load one transposed message word across all SIMD lanes from a local SoA row.
    template<typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC T_Simd blake3LoadMsgWord(
        std::uint32_t const* msgRows,
        std::uint32_t row)
    {
        constexpr std::uint32_t W = T_Simd::width();
        T_Simd value;
        value.copyFrom(
            msgRows + row * W,
            alpaka::Alignment<sizeof(std::uint32_t) * W>{});
        return value;
    }

    /// Strict-aliasing-safe little-endian word load bounded by available bytes.
    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint32_t blake3LoadLeWord(
        std::uint8_t const* ptr,
        std::uint32_t available)
    {
        std::array<std::uint8_t, 4u> bytes{0u, 0u, 0u, 0u};
        if(available >= 1u)
            bytes[0] = ptr[0];
        if(available >= 2u)
            bytes[1] = ptr[1];
        if(available >= 3u)
            bytes[2] = ptr[2];
        if(available >= 4u)
            bytes[3] = ptr[3];

        if constexpr(std::endian::native == std::endian::little)
        {
            return std::bit_cast<std::uint32_t>(bytes);
        }
        else
        {
            return static_cast<std::uint32_t>(bytes[0])
                   | (static_cast<std::uint32_t>(bytes[1]) << 8u)
                   | (static_cast<std::uint32_t>(bytes[2]) << 16u)
                   | (static_cast<std::uint32_t>(bytes[3]) << 24u);
        }
    }

    template<std::uint32_t W, typename T, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<T, W> blake3MakeSimdImpl(
        T const (&values)[W],
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<T, W>{values[Is]...};
    }

    template<std::uint32_t W, typename T>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<T, W> blake3MakeSimd(T const (&values)[W])
    {
        return blake3MakeSimdImpl<W>(values, std::make_index_sequence<W>{});
    }

    template<std::uint32_t W, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr alpaka::Simd<std::uint32_t, W> blake3MakeLaneOffsets(
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{static_cast<std::uint32_t>(Is)...};
    }

    template<std::uint32_t R, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3RoundGrouped(
        T_Simd& v0,
        T_Simd& v1,
        T_Simd& v2,
        T_Simd& v3,
        T_Simd& v4,
        T_Simd& v5,
        T_Simd& v6,
        T_Simd& v7,
        T_Simd& v8,
        T_Simd& v9,
        T_Simd& v10,
        T_Simd& v11,
        T_Simd& v12,
        T_Simd& v13,
        T_Simd& v14,
        T_Simd& v15,
        std::uint32_t const* msgRows)
    {
#define BLAKE3_BENCH_M(I) (blake3LoadMsgWord<T_Simd>(msgRows, blake3MsgIndex<R, I>()))
        // Four independent G operations per half-round in lockstep to expose ILP.
        v0 = v0 + v4 + BLAKE3_BENCH_M(0u);
        v1 = v1 + v5 + BLAKE3_BENCH_M(2u);
        v2 = v2 + v6 + BLAKE3_BENCH_M(4u);
        v3 = v3 + v7 + BLAKE3_BENCH_M(6u);
        v12 = blake3Rotr<16u>(v12 ^ v0);
        v13 = blake3Rotr<16u>(v13 ^ v1);
        v14 = blake3Rotr<16u>(v14 ^ v2);
        v15 = blake3Rotr<16u>(v15 ^ v3);
        v8 = v8 + v12;
        v9 = v9 + v13;
        v10 = v10 + v14;
        v11 = v11 + v15;
        v4 = blake3Rotr<12u>(v4 ^ v8);
        v5 = blake3Rotr<12u>(v5 ^ v9);
        v6 = blake3Rotr<12u>(v6 ^ v10);
        v7 = blake3Rotr<12u>(v7 ^ v11);
        v0 = v0 + v4 + BLAKE3_BENCH_M(1u);
        v1 = v1 + v5 + BLAKE3_BENCH_M(3u);
        v2 = v2 + v6 + BLAKE3_BENCH_M(5u);
        v3 = v3 + v7 + BLAKE3_BENCH_M(7u);
        v12 = blake3Rotr<8u>(v12 ^ v0);
        v13 = blake3Rotr<8u>(v13 ^ v1);
        v14 = blake3Rotr<8u>(v14 ^ v2);
        v15 = blake3Rotr<8u>(v15 ^ v3);
        v8 = v8 + v12;
        v9 = v9 + v13;
        v10 = v10 + v14;
        v11 = v11 + v15;
        v4 = blake3Rotr<7u>(v4 ^ v8);
        v5 = blake3Rotr<7u>(v5 ^ v9);
        v6 = blake3Rotr<7u>(v6 ^ v10);
        v7 = blake3Rotr<7u>(v7 ^ v11);

        // Diagonal half.
        v0 = v0 + v5 + BLAKE3_BENCH_M(8u);
        v1 = v1 + v6 + BLAKE3_BENCH_M(10u);
        v2 = v2 + v7 + BLAKE3_BENCH_M(12u);
        v3 = v3 + v4 + BLAKE3_BENCH_M(14u);
        v15 = blake3Rotr<16u>(v15 ^ v0);
        v12 = blake3Rotr<16u>(v12 ^ v1);
        v13 = blake3Rotr<16u>(v13 ^ v2);
        v14 = blake3Rotr<16u>(v14 ^ v3);
        v10 = v10 + v15;
        v11 = v11 + v12;
        v8 = v8 + v13;
        v9 = v9 + v14;
        v5 = blake3Rotr<12u>(v5 ^ v10);
        v6 = blake3Rotr<12u>(v6 ^ v11);
        v7 = blake3Rotr<12u>(v7 ^ v8);
        v4 = blake3Rotr<12u>(v4 ^ v9);
        v0 = v0 + v5 + BLAKE3_BENCH_M(9u);
        v1 = v1 + v6 + BLAKE3_BENCH_M(11u);
        v2 = v2 + v7 + BLAKE3_BENCH_M(13u);
        v3 = v3 + v4 + BLAKE3_BENCH_M(15u);
        v15 = blake3Rotr<8u>(v15 ^ v0);
        v12 = blake3Rotr<8u>(v12 ^ v1);
        v13 = blake3Rotr<8u>(v13 ^ v2);
        v14 = blake3Rotr<8u>(v14 ^ v3);
        v10 = v10 + v15;
        v11 = v11 + v12;
        v8 = v8 + v13;
        v9 = v9 + v14;
        v5 = blake3Rotr<7u>(v5 ^ v10);
        v6 = blake3Rotr<7u>(v6 ^ v11);
        v7 = blake3Rotr<7u>(v7 ^ v8);
        v4 = blake3Rotr<7u>(v4 ^ v9);
#undef BLAKE3_BENCH_M
    }

    template<typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC Blake3Cv<T_Simd> blake3CompressBlockRows(
        Blake3Cv<T_Simd> const& cv,
        std::uint32_t const* msgRows,
        T_Simd const& counterLow,
        T_Simd const& counterHigh,
        T_Simd const& blockLen,
        T_Simd const& flags)
    {
        T_Simd v0 = cv.c0;
        T_Simd v1 = cv.c1;
        T_Simd v2 = cv.c2;
        T_Simd v3 = cv.c3;
        T_Simd v4 = cv.c4;
        T_Simd v5 = cv.c5;
        T_Simd v6 = cv.c6;
        T_Simd v7 = cv.c7;
        T_Simd v8 = T_Simd::fill(BLAKE3_IV0);
        T_Simd v9 = T_Simd::fill(BLAKE3_IV1);
        T_Simd v10 = T_Simd::fill(BLAKE3_IV2);
        T_Simd v11 = T_Simd::fill(BLAKE3_IV3);
        T_Simd v12 = counterLow;
        T_Simd v13 = counterHigh;
        T_Simd v14 = blockLen;
        T_Simd v15 = flags;

        blake3RoundGrouped<0u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<1u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<2u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<3u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<4u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<5u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);
        blake3RoundGrouped<6u>(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,msgRows);

        Blake3Cv<T_Simd> out;
        out.c0 = v0 ^ v8;
        out.c1 = v1 ^ v9;
        out.c2 = v2 ^ v10;
        out.c3 = v3 ^ v11;
        out.c4 = v4 ^ v12;
        out.c5 = v5 ^ v13;
        out.c6 = v6 ^ v14;
        out.c7 = v7 ^ v15;
        return out;
    }

    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint32_t blake3SafeLaneWord(
        std::uint8_t const* chunkBase,
        std::uint32_t chunkLen,
        std::uint32_t blockIdx,
        std::uint32_t wordIdx)
    {
        std::uint64_t const off
            = static_cast<std::uint64_t>(blockIdx) * 64ull + static_cast<std::uint64_t>(wordIdx) * 4ull;
        if(off >= static_cast<std::uint64_t>(chunkLen))
            return 0u;
        std::uint32_t available = chunkLen - static_cast<std::uint32_t>(off);
        if(available > 4u)
            available = 4u;
        return blake3LoadLeWord(chunkBase + off, available);
    }

    template<typename T_Simd, std::uint32_t Bit, std::uint32_t Lane>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr std::uint32_t blake3TransLaneA(
        T_Simd const& a,
        T_Simd const& b)
    {
        if constexpr((Lane & Bit) == 0u)
            return a[Lane];
        else
            return b[Lane ^ Bit];
    }

    template<typename T_Simd, std::uint32_t Bit, std::uint32_t Lane>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr std::uint32_t blake3TransLaneB(
        T_Simd const& a,
        T_Simd const& b)
    {
        if constexpr((Lane & Bit) == 0u)
            return a[Lane ^ Bit];
        else
            return b[Lane];
    }

    template<typename T_Simd, std::uint32_t Bit, std::size_t... Ls>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3TransPairOut(
        T_Simd const a,
        T_Simd const b,
        T_Simd& outA,
        T_Simd& outB,
        std::index_sequence<Ls...>)
    {
        outA = T_Simd{blake3TransLaneA<T_Simd, Bit, static_cast<std::uint32_t>(Ls)>(a, b)...};
        outB = T_Simd{blake3TransLaneB<T_Simd, Bit, static_cast<std::uint32_t>(Ls)>(a, b)...};
    }

    template<typename T_Simd, std::uint32_t W, std::uint32_t Bit>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3TransStage(T_Simd (&rows)[W])
    {
        for(std::uint32_t i = 0u; i < W; i += 2u * Bit)
        {
            for(std::uint32_t j = 0u; j < Bit; ++j)
            {
                T_Simd const a = rows[i + j];
                T_Simd const b = rows[i + j + Bit];
                T_Simd outA;
                T_Simd outB;
                blake3TransPairOut<T_Simd, Bit>(
                    a,
                    b,
                    outA,
                    outB,
                    std::make_index_sequence<W>{});
                rows[i + j] = outA;
                rows[i + j + Bit] = outB;
            }
        }
    }

    template<typename T_Simd, std::uint32_t W>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3Transpose(T_Simd (&rows)[W])
    {
        if constexpr(W >= 2u)
            blake3TransStage<T_Simd, W, 1u>(rows);
        if constexpr(W >= 4u)
            blake3TransStage<T_Simd, W, 2u>(rows);
        if constexpr(W >= 8u)
            blake3TransStage<T_Simd, W, 4u>(rows);
        if constexpr(W >= 16u)
            blake3TransStage<T_Simd, W, 8u>(rows);
    }

    template<typename T_Simd, std::uint32_t W, std::size_t... Ls>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3LoadGroupRows(
        T_Simd (&rows)[W],
        std::uint8_t const* inputPtr,
        std::uint64_t chunkIndexBase,
        std::uint32_t laneStrideChunks,
        std::uint64_t byteOffset,
        std::index_sequence<Ls...>)
    {
        auto loadRow = [&](auto laneTag)
        {
            constexpr std::size_t L = ALPAKA_TYPEOF(laneTag)::value;
            std::uint8_t const* ptr
                = inputPtr
                  + (chunkIndexBase + static_cast<std::uint64_t>(L) * laneStrideChunks) * 1024ull
                  + byteOffset;
            /* Invariant: keep the native CUDA/HIP copyFrom branch before the trivially-copyable
             * memcpy branch. copyFrom preserves the aligned aggregate vector load on CUDA/HIP; putting
             * the memcpy branch first regressed V100 256M x1 by ~3x. */
            if constexpr(
                std::is_same_v<ALPAKA_TYPEOF(alpaka::thisApi()), alpaka::api::Cuda>
                || std::is_same_v<ALPAKA_TYPEOF(alpaka::thisApi()), alpaka::api::Hip>)
            {
                // Native CUDA/HIP SIMD storage uses the aligned vector load through copyFrom.
                rows[L].copyFrom(
                    reinterpret_cast<std::uint32_t const*>(ptr),
                    alpaka::Alignment<sizeof(T_Simd)>{});
            }
            else if constexpr(std::is_trivially_copyable_v<T_Simd>)
            {
#if BLAKE3_BENCH_HOST_NATIVE_BUILTINS
                ptr = static_cast<std::uint8_t const*>(
                    __builtin_assume_aligned(ptr, sizeof(T_Simd)));
#endif
                std::memcpy(&rows[L], ptr, sizeof(T_Simd));
            }
            else
            {
                // Non-trivially-copyable custom SIMD storage (e.g. SYCL/oneAPI device):
                // construct lane by lane from bytes instead of memcpy into a non-trivial object.
                T_Simd loaded;
                for(std::uint32_t lane = 0u; lane < W; ++lane)
                    loaded[lane] = blake3LoadLeWord(ptr + static_cast<std::size_t>(lane) * 4u, 4u);
                rows[L] = loaded;
            }
        };
        (loadRow(std::integral_constant<std::size_t, Ls>{}), ...);
    }

    template<typename T_Simd, std::uint32_t W, std::size_t... Ls>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3StoreGroupRows(
        T_Simd const (&rows)[W],
        std::uint32_t* msgRows,
        std::uint32_t firstWord,
        std::index_sequence<Ls...>)
    {
        (rows[Ls].copyTo(
             msgRows + (firstWord + static_cast<std::uint32_t>(Ls)) * W,
             alpaka::Alignment<sizeof(std::uint32_t) * W>{}),
         ...);
    }

    /// Portable software prefetch hint; ignored on GPU/SYCL device toolchains and non-GNU compilers.
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3Prefetch(std::uint8_t const* ptr)
    {
#if BLAKE3_BENCH_HOST_NATIVE_BUILTINS
        __builtin_prefetch(ptr, 0, 3);
#else
        alpaka::unused(ptr);
#endif
    }

    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint32_t blake3LoadAlignedU32(std::uint8_t const* ptr)
    {
        if constexpr(blake3LittleEndian)
        {
            std::uint32_t value;
            std::memcpy(&value, ptr, sizeof(value));
            return value;
        }
        else
            return blake3LoadLeWord(ptr, 4u);
    }

    /// Load one 64-byte block for every lane into a transposed [16][W] message array.
    template<std::uint32_t W>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3LoadUniformBlock(
        std::uint8_t const* inputPtr,
        std::uint64_t chunkIndexBase,
        std::uint32_t laneStrideChunks,
        std::uint32_t blockIdx,
        std::uint32_t chunkLen,
        bool inputAligned4,
        bool inputAlignedGroup,
        std::uint64_t nextPackBase,
        bool nextPackValid,
        bool aliasWrap,
        std::uint32_t aliasJobBase,
        std::uint32_t aliasChunksPerMsg,
        std::uint32_t* msgRows)
    {
        bool const fullBlock
            = static_cast<std::uint64_t>(blockIdx) * 64ull + 64ull <= static_cast<std::uint64_t>(chunkLen);
        auto laneChunkIndex = [&](std::uint32_t const lane) -> std::uint64_t
        {
            if(aliasWrap)
                return (static_cast<std::uint64_t>(aliasJobBase) + static_cast<std::uint64_t>(lane))
                       % static_cast<std::uint64_t>(aliasChunksPerMsg);
            return chunkIndexBase
                   + static_cast<std::uint64_t>(lane) * static_cast<std::uint64_t>(laneStrideChunks);
        };
        // The aligned raw-byte fast paths interpret memory bytes as little-endian words.
        // Big-endian hosts and shared-input packs crossing a message boundary fall through to
        // byte-safe per-lane loads.
        if constexpr(blake3LittleEndian)
        {
            if constexpr(W == 1u)
            {
                if(!aliasWrap && fullBlock && inputAlignedGroup)
                {
                    std::uint8_t const* ptr
                        = inputPtr + chunkIndexBase * 1024ull + static_cast<std::uint64_t>(blockIdx) * 64ull;
                    std::memcpy(msgRows, ptr, 64u);
                    return;
                }
            }
            else
            {
                if(!aliasWrap && fullBlock && inputAlignedGroup)
                {
                    using S = alpaka::Simd<std::uint32_t, W>;
                    constexpr std::uint32_t groups = 16u / W;
                    // Prefetch ahead for every lane: the concurrent chunk streams overload the
                    // hardware prefetcher and would otherwise stall the block loop on DRAM latency.
                    constexpr std::uint32_t prefetchDistance = W >= 16u ? 2u : 4u;
                    std::uint32_t const futureBlock = blockIdx + prefetchDistance;
                    if(futureBlock < 16u)
                    {
                        if(static_cast<std::uint64_t>(futureBlock) * 64ull
                           < static_cast<std::uint64_t>(chunkLen))
                        {
                            std::uint64_t const pfOffset = static_cast<std::uint64_t>(futureBlock) * 64ull;
                            for(std::uint32_t l = 0u; l < W; ++l)
                            {
                                std::uint64_t const chunkIndex
                                    = chunkIndexBase + static_cast<std::uint64_t>(l) * laneStrideChunks;
                                blake3Prefetch(inputPtr + chunkIndex * 1024ull + pfOffset);
                            }
                        }
                    }
                    else if(nextPackValid)
                    {
                        // The next strided pack of this worker starts at a new chunk group; prefetch
                        // its first blocks while finishing the current pack so the stream never stalls.
                        std::uint64_t const pfOffset
                            = static_cast<std::uint64_t>(futureBlock - 16u) * 64ull;
                        for(std::uint32_t l = 0u; l < W; ++l)
                        {
                            std::uint64_t const chunkIndex
                                = nextPackBase + static_cast<std::uint64_t>(l) * laneStrideChunks;
                            blake3Prefetch(inputPtr + chunkIndex * 1024ull + pfOffset);
                        }
                    }
                    for(std::uint32_t g = 0u; g < groups; ++g)
                    {
                        S rows[W];
                        std::uint64_t const byteOffset
                            = static_cast<std::uint64_t>(blockIdx) * 64ull
                              + static_cast<std::uint64_t>(g) * W * 4ull;
                        blake3LoadGroupRows<S, W>(
                            rows,
                            inputPtr,
                            chunkIndexBase,
                            laneStrideChunks,
                            byteOffset,
                            std::make_index_sequence<W>{});
                        blake3Transpose<S, W>(rows);
                        blake3StoreGroupRows<S, W>(
                            rows,
                            msgRows,
                            g * W,
                            std::make_index_sequence<W>{});
                    }
                    return;
                }
                else if(!aliasWrap && fullBlock && inputAligned4)
                {
                    // Scalar fallback when the group vector load alignment is unavailable.
                    std::uint64_t const blockByteOffset = static_cast<std::uint64_t>(blockIdx) * 64ull;
                    for(std::uint32_t k = 0u; k < 16u; ++k)
                    {
                        for(std::uint32_t l = 0u; l < W; ++l)
                        {
                            std::uint64_t const chunkIndex
                                = chunkIndexBase + static_cast<std::uint64_t>(l) * laneStrideChunks;
                            msgRows[k * W + l] = blake3LoadAlignedU32(
                                inputPtr + chunkIndex * 1024ull + blockByteOffset
                                + static_cast<std::uint64_t>(k) * 4ull);
                        }
                    }
                    return;
                }
            }
        }
        for(std::uint32_t l = 0u; l < W; ++l)
        {
            std::uint64_t const chunkIndex = laneChunkIndex(l);
            std::uint8_t const* chunkBase = inputPtr + chunkIndex * 1024ull;
            for(std::uint32_t k = 0u; k < 16u; ++k)
                msgRows[k * W + l] = blake3SafeLaneWord(chunkBase, chunkLen, blockIdx, k);
        }
    }

    template<std::uint32_t W>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3LoadNonUniformBlock(
        std::uint8_t const* inputPtr,
        std::uint64_t jobBase,
        std::uint32_t blockIdx,
        std::uint32_t const (&laneChunkLen)[W],
        std::uint32_t* msgRows)
    {
        for(std::uint32_t l = 0u; l < W; ++l)
        {
            std::uint8_t const* chunkBase = inputPtr + (jobBase + l) * 1024ull;
            for(std::uint32_t k = 0u; k < 16u; ++k)
                msgRows[k * W + l] = blake3SafeLaneWord(chunkBase, laneChunkLen[l], blockIdx, k);
        }
    }

    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint64_t blake3ChunkCounter(
        std::uint32_t job,
        std::uint32_t chunksPerMsg)
    {
        return static_cast<std::uint64_t>(job % chunksPerMsg);
    }

    template<std::uint32_t W, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<std::uint32_t, W> blake3MakeCounterLow(
        std::uint32_t baseJob,
        std::uint32_t chunksPerMsg,
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{
            static_cast<std::uint32_t>(blake3ChunkCounter(
                baseJob + static_cast<std::uint32_t>(Is),
                chunksPerMsg))...};
    }

    template<std::uint32_t W, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<std::uint32_t, W> blake3MakeCounterHigh(
        std::uint32_t baseJob,
        std::uint32_t chunksPerMsg,
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{
            static_cast<std::uint32_t>(
                blake3ChunkCounter(baseJob + static_cast<std::uint32_t>(Is), chunksPerMsg) >> 32u)...};
    }

    template<std::uint32_t W, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3StoreCv(
        Blake3Cv<T_Simd> const& cv,
        std::uint32_t* nodeOut,
        std::uint32_t* hashOut,
        std::uint32_t baseJob,
        std::uint32_t chunksPerMsg,
        std::uint32_t nodeCount,
        bool rootChunk)
    {
        if((chunksPerMsg % W) == 0u)
        {
            // A pack never crosses a message boundary: one division for all lanes.
            std::uint32_t const msgIdx = baseJob / chunksPerMsg;
            std::uint32_t const chunkBase = baseJob - msgIdx * chunksPerMsg;
            std::uint64_t const baseOffset
                = rootChunk
                      ? static_cast<std::uint64_t>(msgIdx) * 8ull
                      : (static_cast<std::uint64_t>(msgIdx) * static_cast<std::uint64_t>(nodeCount)
                         + static_cast<std::uint64_t>(chunkBase))
                            * 8ull;
            std::uint32_t* dst = (rootChunk ? hashOut : nodeOut) + baseOffset;
            for(std::uint32_t l = 0u; l < W; ++l)
            {
                dst[l * 8u + 0u] = cv.c0[l];
                dst[l * 8u + 1u] = cv.c1[l];
                dst[l * 8u + 2u] = cv.c2[l];
                dst[l * 8u + 3u] = cv.c3[l];
                dst[l * 8u + 4u] = cv.c4[l];
                dst[l * 8u + 5u] = cv.c5[l];
                dst[l * 8u + 6u] = cv.c6[l];
                dst[l * 8u + 7u] = cv.c7[l];
            }
            return;
        }
        for(std::uint32_t l = 0u; l < W; ++l)
        {
            std::uint32_t const job = baseJob + l;
            std::uint32_t const msgIdx = job / chunksPerMsg;
            std::uint32_t const chunkIdx = job - msgIdx * chunksPerMsg;
            std::uint64_t const outOffset
                = rootChunk
                      ? static_cast<std::uint64_t>(msgIdx) * 8ull
                      : (static_cast<std::uint64_t>(msgIdx) * static_cast<std::uint64_t>(nodeCount)
                         + static_cast<std::uint64_t>(chunkIdx))
                            * 8ull;
            std::uint32_t* dst = (rootChunk ? hashOut : nodeOut) + outOffset;
            dst[0] = cv.c0[l];
            dst[1] = cv.c1[l];
            dst[2] = cv.c2[l];
            dst[3] = cv.c3[l];
            dst[4] = cv.c4[l];
            dst[5] = cv.c5[l];
            dst[6] = cv.c6[l];
            dst[7] = cv.c7[l];
        }
    }

    template<bool T_Uniform>
    struct ChunkHashOp
    {
        std::uint8_t const* input;
        std::uint32_t* nodeOut;
        std::uint32_t* hashOut;
        std::uint64_t inputByteOffset;
        std::uint32_t chunksPerMsg;
        std::uint64_t msgSize;
        std::uint32_t nodeCount;
        bool rootChunk;
        std::uint32_t totalJobs;
        std::uint32_t gridWorkers;
        bool contiguousPack;
        bool aliasInput;

        template<typename T_Acc, typename T_Ptr>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, T_Ptr const& ptr) const
        {
            alpaka::unused(acc);
            constexpr std::uint32_t W = ALPAKA_TYPEOF(ptr)::width();
            using S = alpaka::Simd<std::uint32_t, W>;
            using Seq = std::make_index_sequence<W>;

            std::uint32_t const baseJob = static_cast<std::uint32_t>(ptr.getIdx().x());
            if(baseJob >= totalJobs)
                return;
            std::uint8_t const* inputPtr = input + inputByteOffset;
            bool const inputAligned4 = (inputByteOffset & 3ull) == 0ull;
            bool const inputAlignedGroup
                = (inputByteOffset % (static_cast<std::uint64_t>(W) * 4ull)) == 0ull;

            [[maybe_unused]] bool const uniformChunkLen
                = T_Uniform || (chunksPerMsg == 1u) || ((msgSize % 1024ull) == 0ull);
            std::uint64_t const uniformLen = (chunksPerMsg == 1u) ? msgSize : 1024ull;
            std::uint32_t const uniformBlockCount
                = uniformLen == 0ull ? 1u : static_cast<std::uint32_t>((uniformLen + 63ull) / 64ull);
            std::uint32_t const uniformLastLen
                = uniformLen == 0ull
                      ? 0u
                      : static_cast<std::uint32_t>(
                            uniformLen - static_cast<std::uint64_t>(uniformBlockCount - 1u) * 64ull);

            S counterLow;
            S counterHigh;
            if((chunksPerMsg % W) == 0u)
            {
                std::uint32_t const msgIdx = baseJob / chunksPerMsg;
                std::uint32_t const chunkBase = baseJob - msgIdx * chunksPerMsg;
                counterLow = S::fill(chunkBase) + blake3MakeLaneOffsets<W>(Seq{});
                counterHigh = S::fill(0u);
            }
            else
            {
                counterLow = blake3MakeCounterLow<W>(baseJob, chunksPerMsg, Seq{});
                counterHigh = blake3MakeCounterHigh<W>(baseJob, chunksPerMsg, Seq{});
            }
            Blake3Cv<S> cv = blake3InitCv<S>();
            alignas(64) std::uint32_t msgRows[16u * W];

            if constexpr(T_Uniform)
            {
                std::uint32_t const uniformChunkLen32 = static_cast<std::uint32_t>(uniformLen);
                std::uint64_t const packStrideJobs
                    = contiguousPack
                          ? static_cast<std::uint64_t>(W)
                          : static_cast<std::uint64_t>(gridWorkers) * static_cast<std::uint64_t>(W);
                std::uint64_t const nextPackBase = static_cast<std::uint64_t>(baseJob) + packStrideJobs;
                std::uint64_t inputChunkBase = static_cast<std::uint64_t>(baseJob);
                std::uint32_t inputLaneStride = 1u;
                std::uint64_t inputNextPackBase = nextPackBase;
                bool const aliasPackWraps
                    = aliasInput && (W > 1u) && ((chunksPerMsg % W) != 0u);
                if(aliasInput)
                {
                    if(aliasPackWraps)
                    {
                        // Shared-input pack crosses a logical message boundary: map each lane by
                        // job % chunksPerMsg and use the byte-safe non-group block loader.
                        inputChunkBase = 0ull;
                        inputLaneStride = 0u;
                        inputNextPackBase = 0ull;
                    }
                    else if constexpr(W == 1u)
                    {
                        inputChunkBase = static_cast<std::uint64_t>(baseJob % chunksPerMsg);
                        inputLaneStride = 0u;
                        inputNextPackBase
                            = (static_cast<std::uint64_t>(baseJob) + packStrideJobs)
                              % static_cast<std::uint64_t>(chunksPerMsg);
                    }
                    else
                    {
                        std::uint32_t const msgIdx = baseJob / chunksPerMsg;
                        inputChunkBase = static_cast<std::uint64_t>(
                            baseJob - msgIdx * chunksPerMsg);
                        inputLaneStride = 1u;
                        inputNextPackBase
                            = (static_cast<std::uint64_t>(baseJob) + packStrideJobs)
                              % static_cast<std::uint64_t>(chunksPerMsg);
                    }
                }
                bool const nextPackValid
                    = !aliasPackWraps
                      && nextPackBase + static_cast<std::uint64_t>(W)
                             <= static_cast<std::uint64_t>(totalJobs);
                for(std::uint32_t b = 0u; b < uniformBlockCount; ++b)
                {
                    blake3LoadUniformBlock<W>(
                        inputPtr,
                        inputChunkBase,
                        inputLaneStride,
                        b,
                        uniformChunkLen32,
                        inputAligned4,
                        inputAlignedGroup,
                        inputNextPackBase,
                        nextPackValid,
                        aliasPackWraps,
                        baseJob,
                        chunksPerMsg,
                        msgRows);
                    bool const last = (b + 1u == uniformBlockCount);
                    std::uint32_t const blockLen = last ? uniformLastLen : 64u;
                    std::uint32_t const flags
                        = (b == 0u ? BLAKE3_CHUNK_START : 0u) | (last ? BLAKE3_CHUNK_END : 0u)
                          | ((last && rootChunk) ? BLAKE3_ROOT : 0u);
                    cv = blake3CompressBlockRows(
                        cv,
                        msgRows,
                        counterLow,
                        counterHigh,
                        S::fill(blockLen),
                        S::fill(flags));
                }
            }
            else
            {
                std::uint32_t laneChunkLen[W];
                std::uint32_t laneBlockCount[W];
                std::uint32_t laneLastLen[W];
                for(std::uint32_t l = 0u; l < W; ++l)
                {
                    std::uint32_t const job = baseJob + l;
                    std::uint32_t const msgIdx = job / chunksPerMsg;
                    std::uint32_t const chunkIdx = job - msgIdx * chunksPerMsg;
                    std::uint32_t chunkLen;
                    if(chunksPerMsg == 1u)
                        chunkLen = static_cast<std::uint32_t>(msgSize);
                    else if(chunkIdx + 1u == chunksPerMsg)
                        chunkLen = static_cast<std::uint32_t>(
                            msgSize - static_cast<std::uint64_t>(chunkIdx) * 1024ull);
                    else
                        chunkLen = 1024u;
                    std::uint32_t const blockCount = chunkLen == 0u ? 1u : ((chunkLen + 63u) / 64u);
                    laneChunkLen[l] = chunkLen;
                    laneBlockCount[l] = blockCount;
                    laneLastLen[l] = chunkLen == 0u ? 0u : (chunkLen - (blockCount - 1u) * 64u);
                }

                S const blockCountVec = blake3MakeSimd<W>(laneBlockCount);
                for(std::uint32_t b = 0u; b < 16u; ++b)
                {
                    blake3LoadNonUniformBlock<W>(inputPtr, baseJob, b, laneChunkLen, msgRows);
                    std::uint32_t blockLenArr[W];
                    std::uint32_t flagsArr[W];
                    for(std::uint32_t l = 0u; l < W; ++l)
                    {
                        bool const last = (b + 1u == laneBlockCount[l]);
                        blockLenArr[l] = last ? laneLastLen[l] : 64u;
                        flagsArr[l]
                            = (b == 0u ? BLAKE3_CHUNK_START : 0u) | (last ? BLAKE3_CHUNK_END : 0u);
                    }
                    Blake3Cv<S> const next = blake3CompressBlockRows(
                        cv,
                        msgRows,
                        counterLow,
                        counterHigh,
                        blake3MakeSimd<W>(blockLenArr),
                        blake3MakeSimd<W>(flagsArr));
                    auto const active = blockCountVec > b;
                    alpaka::where(active, cv.c0) = next.c0;
                    alpaka::where(active, cv.c1) = next.c1;
                    alpaka::where(active, cv.c2) = next.c2;
                    alpaka::where(active, cv.c3) = next.c3;
                    alpaka::where(active, cv.c4) = next.c4;
                    alpaka::where(active, cv.c5) = next.c5;
                    alpaka::where(active, cv.c6) = next.c6;
                    alpaka::where(active, cv.c7) = next.c7;
                }
            }

            blake3StoreCv<W>(cv, nodeOut, hashOut, baseJob, chunksPerMsg, nodeCount, rootChunk);
        }
    };

    template<std::uint32_t T_MaxConcurrencyBytes, bool T_Uniform>
    struct ChunkHashKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            alpaka::concepts::IMdSpan auto input,
            alpaka::concepts::IMdSpan auto nodeOut,
            alpaka::concepts::IMdSpan auto hashOut,
            std::uint64_t inputByteOffset,
            std::uint32_t totalJobs,
            std::uint32_t chunksPerMsg,
            std::uint64_t msgSize,
            std::uint32_t nodeCount,
            bool rootChunk,
            std::uint32_t gridWorkers,
            bool aliasInput) const
        {
            using ApiType = ALPAKA_TYPEOF(acc.getApi());
            using KindType = ALPAKA_TYPEOF(acc.getDeviceKind());
            constexpr bool cpuKind = std::same_as<KindType, alpaka::deviceKind::Cpu>
                                     || std::same_as<KindType, alpaka::deviceKind::NumaCpu>;
            ChunkHashOp<T_Uniform> op{
                input.data(),
                nodeOut.data(),
                hashOut.data(),
                inputByteOffset,
                chunksPerMsg,
                msgSize,
                nodeCount,
                rootChunk,
                totalJobs,
                gridWorkers,
                cpuKind,
                aliasInput};
            std::uint32_t const workJobs
                = blake3PaddedJobs<ApiType, KindType, T_MaxConcurrencyBytes>(totalJobs, gridWorkers);
            alpaka::Vec<std::uint32_t, 1u> const extents{workJobs};
            if constexpr(cpuKind)
            {
                // Contiguous worker ranges keep each CPU thread inside one message at a time,
                // so per-core L2 retains the input stream instead of sharing all messages.
                auto simdAlgo = alpaka::onAcc::SimdAlgo{
                    alpaka::onAcc::worker::threadsInGrid,
                    alpaka::onAcc::traverse::Flat{},
                    alpaka::onAcc::layout::Contiguous{}};
                simdAlgo.template concurrent<T_MaxConcurrencyBytes>(acc, extents, op, nodeOut);
            }
            else
            {
                auto simdAlgo = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::threadsInGrid};
                simdAlgo.template concurrent<T_MaxConcurrencyBytes>(acc, extents, op, nodeOut);
            }
        }
    };

    template<std::uint32_t W, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<std::uint32_t, W> blake3MakeFlags(
        std::uint32_t const (&flags)[W],
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{flags[Is]...};
    }

    struct TreeMergeOp
    {
        std::uint32_t const* planData;
        std::uint32_t* nodeOut;
        std::uint32_t* hashOut;
        std::uint32_t opsInLevel;
        std::uint32_t planOffset;
        std::uint32_t nodeCount;
        std::uint32_t totalJobs;

        template<typename T_Acc, typename T_Ptr>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, T_Ptr const& ptr) const
        {
            alpaka::unused(acc);
            constexpr std::uint32_t W = ALPAKA_TYPEOF(ptr)::width();
            using S = alpaka::Simd<std::uint32_t, W>;
            using Seq = std::make_index_sequence<W>;

            std::uint32_t const baseJob = static_cast<std::uint32_t>(ptr.getIdx().x());
            if(baseJob >= totalJobs)
                return;
            alignas(64) std::uint32_t msgRows[16u * W];
            std::uint64_t nodeOffset[W];
            std::uint64_t hashOffset[W];
            std::uint32_t flagsArr[W];

            for(std::uint32_t l = 0u; l < W; ++l)
            {
                std::uint32_t const job = baseJob + l;
                std::uint32_t const msgIdx = job / opsInLevel;
                std::uint32_t const opIdx = job - msgIdx * opsInLevel;
                std::uint32_t const* op = planData + planOffset + opIdx * 4u;
                std::uint32_t const left = op[0];
                std::uint32_t const right = op[1];
                std::uint32_t const out = op[2];
                std::uint32_t const isRoot = op[3];
                std::uint64_t const msgBase
                    = static_cast<std::uint64_t>(msgIdx) * static_cast<std::uint64_t>(nodeCount);
                std::uint64_t const leftOffset
                    = (msgBase + static_cast<std::uint64_t>(left)) * 8ull;
                std::uint64_t const rightOffset
                    = (msgBase + static_cast<std::uint64_t>(right)) * 8ull;
                for(std::uint32_t k = 0u; k < 8u; ++k)
                {
                    msgRows[k * W + l] = nodeOut[leftOffset + k];
                    msgRows[(8u + k) * W + l] = nodeOut[rightOffset + k];
                }
                nodeOffset[l] = (msgBase + static_cast<std::uint64_t>(out)) * 8ull;
                if(isRoot != 0u)
                {
                    hashOffset[l] = static_cast<std::uint64_t>(msgIdx) * 8ull;
                    flagsArr[l] = BLAKE3_PARENT | BLAKE3_ROOT;
                }
                else
                {
                    hashOffset[l] = 0ull;
                    flagsArr[l] = BLAKE3_PARENT;
                }
            }

            S const zero = S::fill(0u);
            Blake3Cv<S> const result = blake3CompressBlockRows(
                blake3InitCv<S>(),
                msgRows,
                zero,
                zero,
                S::fill(64u),
                blake3MakeFlags<W>(flagsArr, Seq{}));

            for(std::uint32_t l = 0u; l < W; ++l)
            {
                std::uint32_t* nodeDst = nodeOut + nodeOffset[l];
                nodeDst[0] = result.c0[l];
                nodeDst[1] = result.c1[l];
                nodeDst[2] = result.c2[l];
                nodeDst[3] = result.c3[l];
                nodeDst[4] = result.c4[l];
                nodeDst[5] = result.c5[l];
                nodeDst[6] = result.c6[l];
                nodeDst[7] = result.c7[l];
                if((flagsArr[l] & BLAKE3_ROOT) != 0u)
                {
                    std::uint32_t* hashDst = hashOut + hashOffset[l];
                    hashDst[0] = result.c0[l];
                    hashDst[1] = result.c1[l];
                    hashDst[2] = result.c2[l];
                    hashDst[3] = result.c3[l];
                    hashDst[4] = result.c4[l];
                    hashDst[5] = result.c5[l];
                    hashDst[6] = result.c6[l];
                    hashDst[7] = result.c7[l];
                }
            }
        }
    };

    template<std::uint32_t T_MaxConcurrencyBytes>
    struct TreeMergeKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            alpaka::concepts::IMdSpan auto plan,
            alpaka::concepts::IMdSpan auto nodeOut,
            alpaka::concepts::IMdSpan auto hashOut,
            std::uint32_t totalJobs,
            std::uint32_t opsInLevel,
            std::uint32_t planOffset,
            std::uint32_t nodeCount,
            std::uint32_t gridWorkers) const
        {
            using ApiType = ALPAKA_TYPEOF(acc.getApi());
            using KindType = ALPAKA_TYPEOF(acc.getDeviceKind());
            TreeMergeOp op{
                plan.data(),
                nodeOut.data(),
                hashOut.data(),
                opsInLevel,
                planOffset,
                nodeCount,
                totalJobs};
            std::uint32_t const workJobs
                = blake3PaddedJobs<ApiType, KindType, T_MaxConcurrencyBytes>(totalJobs, gridWorkers);
            alpaka::Vec<std::uint32_t, 1u> const extents{workJobs};
            auto simdAlgo = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::threadsInGrid};
            simdAlgo.template concurrent<T_MaxConcurrencyBytes>(acc, extents, op, nodeOut);
        }
    };

    template<std::uint32_t W, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3CvToRows(
        Blake3Cv<T_Simd> const& cv,
        std::uint32_t* rows)
    {
        for(std::uint32_t l = 0u; l < W; ++l)
        {
            rows[0u * W + l] = cv.c0[l];
            rows[1u * W + l] = cv.c1[l];
            rows[2u * W + l] = cv.c2[l];
            rows[3u * W + l] = cv.c3[l];
            rows[4u * W + l] = cv.c4[l];
            rows[5u * W + l] = cv.c5[l];
            rows[6u * W + l] = cv.c6[l];
            rows[7u * W + l] = cv.c7[l];
        }
    }

    struct SubtreeMergeOp
    {
        std::uint32_t* nodeOut;
        std::uint32_t* hashOut;
        std::uint32_t chunksPerMsg;
        std::uint32_t nodeCount;
        std::uint32_t fuseHeight;
        std::uint32_t levelBaseId;
        std::uint32_t groupsPerMsg;
        bool fuseIsRoot;
        std::uint32_t totalJobs;

        template<typename T_Acc, typename T_Ptr>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, T_Ptr const& ptr) const
        {
            alpaka::unused(acc);
            constexpr std::uint32_t W = ALPAKA_TYPEOF(ptr)::width();
            using S = alpaka::Simd<std::uint32_t, W>;

            std::uint32_t const baseJob = static_cast<std::uint32_t>(ptr.getIdx().x());
            if(baseJob >= totalJobs)
                return;
            std::uint32_t const leaves = 1u << fuseHeight;
            std::uint32_t msgIdxArr[W];
            std::uint32_t groupIdxArr[W];
            for(std::uint32_t l = 0u; l < W; ++l)
            {
                std::uint32_t const job = baseJob + l;
                std::uint32_t const msgIdx = job / groupsPerMsg;
                msgIdxArr[l] = msgIdx;
                groupIdxArr[l] = job - msgIdx * groupsPerMsg;
            }

            alignas(64) std::uint32_t stack
                [(BLAKE3_MAX_TREE_FUSE_HEIGHT + 1u) * 8u * W];
            alignas(64) std::uint32_t cur[8u * W];
            alignas(64) std::uint32_t msgRows[16u * W];

            for(std::uint32_t c = 0u; c < leaves; ++c)
            {
                for(std::uint32_t l = 0u; l < W; ++l)
                {
                    std::uint32_t const leafId = groupIdxArr[l] * leaves + c;
                    std::uint64_t const leafBase
                        = (static_cast<std::uint64_t>(msgIdxArr[l]) * nodeCount + leafId) * 8ull;
                    for(std::uint32_t k = 0u; k < 8u; ++k)
                        cur[k * W + l] = nodeOut[leafBase + k];
                }

                std::uint32_t d = 0u;
                while(d < fuseHeight && ((c >> d) & 1u) != 0u)
                {
                    bool const rootMerge
                        = fuseIsRoot && (c == leaves - 1u) && ((c >> (d + 1u)) == 0u);
                    for(std::uint32_t k = 0u; k < 8u; ++k)
                    {
                        std::memcpy(
                            msgRows + k * W,
                            stack + (d * 8u + k) * W,
                            sizeof(std::uint32_t) * W);
                        std::memcpy(
                            msgRows + (8u + k) * W,
                            cur + k * W,
                            sizeof(std::uint32_t) * W);
                    }
                    S const zero = S::fill(0u);
                    std::uint32_t const flags
                        = BLAKE3_PARENT | (rootMerge ? BLAKE3_ROOT : 0u);
                    Blake3Cv<S> const result = blake3CompressBlockRows(
                        blake3InitCv<S>(),
                        msgRows,
                        zero,
                        zero,
                        S::fill(64u),
                        S::fill(flags));
                    blake3CvToRows<W>(result, cur);
                    ++d;
                }
                std::memcpy(stack + d * 8u * W, cur, sizeof(std::uint32_t) * 8u * W);
            }

            std::uint32_t* rootRows = stack + fuseHeight * 8u * W;
            for(std::uint32_t l = 0u; l < W; ++l)
            {
                std::uint32_t const msgIdx = msgIdxArr[l];
                std::uint32_t const groupIdx = groupIdxArr[l];
                std::uint32_t const outNodeId = levelBaseId + groupIdx;
                std::uint64_t const nodeBase
                    = (static_cast<std::uint64_t>(msgIdx) * nodeCount + outNodeId) * 8ull;
                if(fuseIsRoot)
                {
                    std::uint64_t const hashBase = static_cast<std::uint64_t>(msgIdx) * 8ull;
                    for(std::uint32_t k = 0u; k < 8u; ++k)
                    {
                        std::uint32_t const v = rootRows[k * W + l];
                        hashOut[hashBase + k] = v;
                        nodeOut[nodeBase + k] = v;
                    }
                }
                else
                {
                    for(std::uint32_t k = 0u; k < 8u; ++k)
                        nodeOut[nodeBase + k] = rootRows[k * W + l];
                }
            }
        }
    };

    template<std::uint32_t T_MaxConcurrencyBytes>
    struct SubtreeMergeKernel
    {
        ALPAKA_FN_ACC void operator()(
            auto const& acc,
            alpaka::concepts::IMdSpan auto nodeOut,
            alpaka::concepts::IMdSpan auto hashOut,
            std::uint32_t totalJobs,
            std::uint32_t chunksPerMsg,
            std::uint32_t nodeCount,
            std::uint32_t fuseHeight,
            std::uint32_t levelBaseId,
            std::uint32_t groupsPerMsg,
            bool fuseIsRoot,
            std::uint32_t gridWorkers) const
        {
            using ApiType = ALPAKA_TYPEOF(acc.getApi());
            using KindType = ALPAKA_TYPEOF(acc.getDeviceKind());
            SubtreeMergeOp op{
                nodeOut.data(),
                hashOut.data(),
                chunksPerMsg,
                nodeCount,
                fuseHeight,
                levelBaseId,
                groupsPerMsg,
                fuseIsRoot,
                totalJobs};
            std::uint32_t const workJobs
                = blake3PaddedJobs<ApiType, KindType, T_MaxConcurrencyBytes>(totalJobs, gridWorkers);
            alpaka::Vec<std::uint32_t, 1u> const extents{workJobs};
            auto simdAlgo = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::threadsInGrid};
            simdAlgo.template concurrent<T_MaxConcurrencyBytes>(acc, extents, op, nodeOut);
        }
    };
} // namespace blake3_bench
