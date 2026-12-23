/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 *
 * Portable single-source BLAKE3 implementation for the benchmark.
 *
 * Algorithm mapping:
 *  - One SIMD lane is one independent compression job: either one 1 KiB chunk of a message or one
 *    parent-node merge during tree reduction. State and message words are kept as 16 SoA SIMD
 *    registers (v0..v15, m0..m15), so the seven BLAKE3 rounds are plain element-wise SIMD ops and
 *    the message schedule is resolved at compile time.
 *  - Chunk jobs are laid out as consecutive padded 1 KiB slots of the input buffer. Each lane loads
 *    its own 64 B block and transposes the words into the SIMD registers. Loads are bounded by the
 *    message length and fall back to byte-safe assembly for unaligned or partial words.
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
#include <type_traits>
#include <utility>

namespace blake3_bench
{
    inline constexpr std::uint32_t BLAKE3_BLOCK_LEN = 64u;
    inline constexpr std::uint32_t BLAKE3_CHUNK_LEN = 1024u;
    inline constexpr std::uint32_t BLAKE3_OUT_LEN = 32u;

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
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr T_Simd blake3Rotr(T_Simd const& x)
    {
        return (x >> N) | (x << (32u - N));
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

    /// Message block, one SIMD vector per word.
    template<typename T_Simd>
    struct Blake3Msg
    {
        T_Simd m0;
        T_Simd m1;
        T_Simd m2;
        T_Simd m3;
        T_Simd m4;
        T_Simd m5;
        T_Simd m6;
        T_Simd m7;
        T_Simd m8;
        T_Simd m9;
        T_Simd m10;
        T_Simd m11;
        T_Simd m12;
        T_Simd m13;
        T_Simd m14;
        T_Simd m15;
    };

    template<std::uint32_t I, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC constexpr T_Simd blake3MsgWord(Blake3Msg<T_Simd> const& msg)
    {
        if constexpr(I == 0u)
            return msg.m0;
        else if constexpr(I == 1u)
            return msg.m1;
        else if constexpr(I == 2u)
            return msg.m2;
        else if constexpr(I == 3u)
            return msg.m3;
        else if constexpr(I == 4u)
            return msg.m4;
        else if constexpr(I == 5u)
            return msg.m5;
        else if constexpr(I == 6u)
            return msg.m6;
        else if constexpr(I == 7u)
            return msg.m7;
        else if constexpr(I == 8u)
            return msg.m8;
        else if constexpr(I == 9u)
            return msg.m9;
        else if constexpr(I == 10u)
            return msg.m10;
        else if constexpr(I == 11u)
            return msg.m11;
        else if constexpr(I == 12u)
            return msg.m12;
        else if constexpr(I == 13u)
            return msg.m13;
        else if constexpr(I == 14u)
            return msg.m14;
        else
            return msg.m15;
    }

#define BLAKE3_BENCH_G(A, B, C, D, MX, MY)                                                                             \
    A = A + B + (MX);                                                                                                 \
    D = blake3Rotr<16u>(D ^ A);                                                                                       \
    C = C + D;                                                                                                        \
    B = blake3Rotr<12u>(B ^ C);                                                                                       \
    A = A + B + (MY);                                                                                                 \
    D = blake3Rotr<8u>(D ^ A);                                                                                        \
    C = C + D;                                                                                                        \
    B = blake3Rotr<7u>(B ^ C);

#define BLAKE3_BENCH_ROUND(R)                                                                                         \
    BLAKE3_BENCH_G(v0, v4, v8, v12, (blake3MsgWord<blake3MsgIndex<R, 0u>()>(msg)),                                      \
                   (blake3MsgWord<blake3MsgIndex<R, 1u>()>(msg)))                                                       \
    BLAKE3_BENCH_G(v1, v5, v9, v13, (blake3MsgWord<blake3MsgIndex<R, 2u>()>(msg)),                                      \
                   (blake3MsgWord<blake3MsgIndex<R, 3u>()>(msg)))                                                       \
    BLAKE3_BENCH_G(v2, v6, v10, v14, (blake3MsgWord<blake3MsgIndex<R, 4u>()>(msg)),                                     \
                   (blake3MsgWord<blake3MsgIndex<R, 5u>()>(msg)))                                                       \
    BLAKE3_BENCH_G(v3, v7, v11, v15, (blake3MsgWord<blake3MsgIndex<R, 6u>()>(msg)),                                     \
                   (blake3MsgWord<blake3MsgIndex<R, 7u>()>(msg)))                                                       \
    BLAKE3_BENCH_G(v0, v5, v10, v15, (blake3MsgWord<blake3MsgIndex<R, 8u>()>(msg)),                                     \
                   (blake3MsgWord<blake3MsgIndex<R, 9u>()>(msg)))                                                       \
    BLAKE3_BENCH_G(v1, v6, v11, v12, (blake3MsgWord<blake3MsgIndex<R, 10u>()>(msg)),                                    \
                   (blake3MsgWord<blake3MsgIndex<R, 11u>()>(msg)))                                                      \
    BLAKE3_BENCH_G(v2, v7, v8, v13, (blake3MsgWord<blake3MsgIndex<R, 12u>()>(msg)),                                     \
                   (blake3MsgWord<blake3MsgIndex<R, 13u>()>(msg)))                                                      \
    BLAKE3_BENCH_G(v3, v4, v9, v14, (blake3MsgWord<blake3MsgIndex<R, 14u>()>(msg)),                                     \
                   (blake3MsgWord<blake3MsgIndex<R, 15u>()>(msg)))

    template<typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC Blake3Cv<T_Simd> blake3CompressBlock(
        Blake3Cv<T_Simd> const& cv,
        Blake3Msg<T_Simd> const& msg,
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

        BLAKE3_BENCH_ROUND(0)
        BLAKE3_BENCH_ROUND(1)
        BLAKE3_BENCH_ROUND(2)
        BLAKE3_BENCH_ROUND(3)
        BLAKE3_BENCH_ROUND(4)
        BLAKE3_BENCH_ROUND(5)
        BLAKE3_BENCH_ROUND(6)

        Blake3Cv<T_Simd> out;
        // First 32 bytes of the finalized state (CV or root output).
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

#undef BLAKE3_BENCH_ROUND
#undef BLAKE3_BENCH_G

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

    template<std::uint32_t K>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC std::uint32_t blake3LoadLaneWord(
        std::uint8_t const* base,
        std::uint64_t chunkByteBase,
        std::uint32_t chunkLen,
        std::uint32_t blockIdx)
    {
        std::uint64_t const off
            = static_cast<std::uint64_t>(blockIdx) * 64ull + static_cast<std::uint64_t>(K) * 4ull;
        if(off >= static_cast<std::uint64_t>(chunkLen))
            return 0u;
        std::uint32_t available = chunkLen - static_cast<std::uint32_t>(off);
        if(available > 4u)
            available = 4u;
        std::uint8_t const* ptr = base + chunkByteBase + off;
        return blake3LoadLeWord(ptr, available);
    }

    template<std::uint32_t W, std::uint32_t K, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<std::uint32_t, W> blake3LoadWordPack(
        std::uint8_t const* input,
        std::uint64_t const (&laneByteBase)[W],
        std::uint32_t const (&laneChunkLen)[W],
        std::uint32_t blockIdx,
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{
            blake3LoadLaneWord<K>(
                input,
                laneByteBase[Is],
                laneChunkLen[Is],
                blockIdx)...};
    }

    template<std::uint32_t W>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC Blake3Msg<alpaka::Simd<std::uint32_t, W>> blake3LoadChunkMessage(
        std::uint8_t const* input,
        std::uint64_t const (&laneByteBase)[W],
        std::uint32_t const (&laneChunkLen)[W],
        std::uint32_t blockIdx)
    {
        using S = alpaka::Simd<std::uint32_t, W>;
        using Seq = std::make_index_sequence<W>;
        return Blake3Msg<S>{
            blake3LoadWordPack<W, 0u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 1u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 2u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 3u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 4u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 5u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 6u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 7u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 8u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 9u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 10u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 11u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 12u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 13u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 14u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{}),
            blake3LoadWordPack<W, 15u>(input, laneByteBase, laneChunkLen, blockIdx, Seq{})};
    }

    template<std::uint32_t W, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC void blake3StoreCv(
        Blake3Cv<T_Simd> const& cv,
        std::uint32_t* out,
        std::uint64_t const (&laneOutOffset)[W])
    {
        for(std::uint32_t l = 0u; l < W; ++l)
        {
            std::uint32_t* dst = out + laneOutOffset[l];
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

        template<typename T_Acc, typename T_Ptr>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, T_Ptr const& ptr) const
        {
            alpaka::unused(acc);
            constexpr std::uint32_t W = ALPAKA_TYPEOF(ptr)::width();
            using S = alpaka::Simd<std::uint32_t, W>;
            using Seq = std::make_index_sequence<W>;

            std::uint32_t const baseJob = static_cast<std::uint32_t>(ptr.getIdx().x());

            bool const uniformChunkLen = (chunksPerMsg == 1u) || ((msgSize % 1024ull) == 0ull);
            std::uint64_t const uniformLen = (chunksPerMsg == 1u) ? msgSize : 1024ull;
            std::uint32_t const uniformBlockCount
                = uniformLen == 0ull ? 1u : static_cast<std::uint32_t>((uniformLen + 63ull) / 64ull);
            std::uint32_t const uniformLastLen
                = uniformLen == 0ull
                      ? 0u
                      : static_cast<std::uint32_t>(
                            uniformLen - static_cast<std::uint64_t>(uniformBlockCount - 1u) * 64ull);

            std::uint64_t laneByteBase[W];
            std::uint32_t laneChunkLen[W];
            std::uint32_t laneCounterLow[W];
            std::uint32_t laneCounterHigh[W];
            std::uint64_t laneOutOffset[W];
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

                // Host validation bounds chunksPerMsg <= 2^30, so the high counter word is
                // currently zero; carry the full uint64 chunk counter low/high per BLAKE3 spec.
                std::uint64_t const chunkCounter = static_cast<std::uint64_t>(chunkIdx);
                std::uint32_t const blockCount = chunkLen == 0u ? 1u : ((chunkLen + 63u) / 64u);
                laneByteBase[l] = inputByteOffset + static_cast<std::uint64_t>(job) * 1024ull;
                laneChunkLen[l] = chunkLen;
                laneCounterLow[l] = static_cast<std::uint32_t>(chunkCounter);
                laneCounterHigh[l] = static_cast<std::uint32_t>(chunkCounter >> 32u);
                laneBlockCount[l] = blockCount;
                laneLastLen[l] = chunkLen == 0u ? 0u : (chunkLen - (blockCount - 1u) * 64u);
                if(rootChunk)
                    laneOutOffset[l] = static_cast<std::uint64_t>(msgIdx) * 8ull;
                else
                    laneOutOffset[l]
                        = (static_cast<std::uint64_t>(msgIdx) * static_cast<std::uint64_t>(nodeCount)
                           + static_cast<std::uint64_t>(chunkIdx))
                          * 8ull;
            }

            S const counterLow = blake3MakeSimd<W>(laneCounterLow);
            S const counterHigh = blake3MakeSimd<W>(laneCounterHigh);
            Blake3Cv<S> cv = blake3InitCv<S>();

            if(uniformChunkLen)
            {
                for(std::uint32_t b = 0u; b < uniformBlockCount; ++b)
                {
                    Blake3Msg<S> const msg = blake3LoadChunkMessage<W>(
                        input,
                        laneByteBase,
                        laneChunkLen,
                        b);
                    bool const last = (b + 1u == uniformBlockCount);
                    std::uint32_t const blockLen = last ? uniformLastLen : 64u;
                    std::uint32_t const flags
                        = (b == 0u ? BLAKE3_CHUNK_START : 0u) | (last ? BLAKE3_CHUNK_END : 0u)
                          | ((last && rootChunk) ? BLAKE3_ROOT : 0u);
                    cv = blake3CompressBlock(
                        cv,
                        msg,
                        counterLow,
                        counterHigh,
                        S::fill(blockLen),
                        S::fill(flags));
                }
            }
            else
            {
                // Non-uniform chunks only occur when a message has several chunks and its last chunk is
                // partial. Lanes keep their own CV until they reach their final block.
                S const blockCountVec = blake3MakeSimd<W>(laneBlockCount);
                for(std::uint32_t b = 0u; b < 16u; ++b)
                {
                    Blake3Msg<S> const msg = blake3LoadChunkMessage<W>(
                        input,
                        laneByteBase,
                        laneChunkLen,
                        b);
                    std::uint32_t blockLenArr[W];
                    std::uint32_t flagsArr[W];
                    for(std::uint32_t l = 0u; l < W; ++l)
                    {
                        bool const last = (b + 1u == laneBlockCount[l]);
                        blockLenArr[l] = last ? laneLastLen[l] : 64u;
                        flagsArr[l]
                            = (b == 0u ? BLAKE3_CHUNK_START : 0u) | (last ? BLAKE3_CHUNK_END : 0u);
                    }
                    Blake3Cv<S> const next = blake3CompressBlock(
                        cv,
                        msg,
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

            std::uint32_t* out = rootChunk ? hashOut : nodeOut;
            blake3StoreCv<W>(cv, out, laneOutOffset);
        }
    };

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
            bool forceScalar) const
        {
            ChunkHashOp op{
                input.data(),
                nodeOut.data(),
                hashOut.data(),
                inputByteOffset,
                chunksPerMsg,
                msgSize,
                nodeCount,
                rootChunk};
            alpaka::Vec<std::uint32_t, 1u> const extents{totalJobs};
            auto simdAlgo = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::threadsInGrid};
            if(forceScalar)
                simdAlgo.template concurrent<4u>(acc, extents, op, nodeOut);
            else
                simdAlgo.concurrent(acc, extents, op, nodeOut);
        }
    };

    template<std::uint32_t W, std::uint32_t Word, std::size_t... Is>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC alpaka::Simd<std::uint32_t, W> blake3LoadNodeWord(
        std::uint32_t const* nodeData,
        std::uint64_t const (&laneOffset)[W],
        std::index_sequence<Is...>)
    {
        return alpaka::Simd<std::uint32_t, W>{nodeData[laneOffset[Is] + Word]...};
    }

    template<std::uint32_t W, typename T_Simd>
    ALPAKA_FN_INLINE ALPAKA_FN_ACC Blake3Msg<T_Simd> blake3LoadParentMessage(
        std::uint32_t const* nodeData,
        std::uint64_t const (&leftOffset)[W],
        std::uint64_t const (&rightOffset)[W])
    {
        using Seq = std::make_index_sequence<W>;
        return Blake3Msg<T_Simd>{
            blake3LoadNodeWord<W, 0u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 1u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 2u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 3u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 4u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 5u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 6u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 7u>(nodeData, leftOffset, Seq{}),
            blake3LoadNodeWord<W, 0u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 1u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 2u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 3u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 4u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 5u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 6u>(nodeData, rightOffset, Seq{}),
            blake3LoadNodeWord<W, 7u>(nodeData, rightOffset, Seq{})};
    }

    struct TreeMergeOp
    {
        std::uint32_t const* planData;
        std::uint32_t* nodeOut;
        std::uint32_t* hashOut;
        std::uint32_t opsInLevel;
        std::uint32_t planOffset;
        std::uint32_t nodeCount;

        template<typename T_Acc, typename T_Ptr>
        ALPAKA_FN_ACC void operator()(T_Acc const& acc, T_Ptr const& ptr) const
        {
            alpaka::unused(acc);
            constexpr std::uint32_t W = ALPAKA_TYPEOF(ptr)::width();
            using S = alpaka::Simd<std::uint32_t, W>;

            std::uint32_t const baseJob = static_cast<std::uint32_t>(ptr.getIdx().x());
            std::uint32_t const* nodeData = nodeOut;

            std::uint64_t leftOffset[W];
            std::uint64_t rightOffset[W];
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
                leftOffset[l] = (msgBase + static_cast<std::uint64_t>(left)) * 8ull;
                rightOffset[l] = (msgBase + static_cast<std::uint64_t>(right)) * 8ull;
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

            Blake3Msg<S> const msg = blake3LoadParentMessage<W, S>(nodeData, leftOffset, rightOffset);
            S const zero = S::fill(0u);
            Blake3Cv<S> const result = blake3CompressBlock(
                blake3InitCv<S>(),
                msg,
                zero,
                zero,
                S::fill(64u),
                blake3MakeSimd<W>(flagsArr));

            std::uint32_t* hashOutData = hashOut;
            std::uint32_t* nodeOutData = nodeOut;
            for(std::uint32_t l = 0u; l < W; ++l)
            {
                std::uint32_t* nodeDst = nodeOutData + nodeOffset[l];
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
                    std::uint32_t* hashDst = hashOutData + hashOffset[l];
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
            bool forceScalar) const
        {
            TreeMergeOp op{
                plan.data(),
                nodeOut.data(),
                hashOut.data(),
                opsInLevel,
                planOffset,
                nodeCount};
            alpaka::Vec<std::uint32_t, 1u> const extents{totalJobs};
            auto simdAlgo = alpaka::onAcc::SimdAlgo{alpaka::onAcc::worker::threadsInGrid};
            if(forceScalar)
                simdAlgo.template concurrent<4u>(acc, extents, op, nodeOut);
            else
                simdAlgo.concurrent(acc, extents, op, nodeOut);
        }
    };
} // namespace blake3_bench
