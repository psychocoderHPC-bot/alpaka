#pragma once

// Subset of the official BLAKE3 test vectors (BLAKE3-team/BLAKE3 test_vectors/test_vectors.json).
// Input bytes are the repeating pattern i % 251. Only the leading 32 bytes (64 hex chars) of the
// extended hash output are stored here. The leading entries up to 102400 bytes are taken directly
// from the official test_vectors.json; the 1048576 and 1048577 byte entries were computed with the
// official blake3 Python package 1.0.12 (blake3.blake3(data).hexdigest()) on the same i % 251 pattern,
// whose digests match test_vectors.json for all overlapping lengths.

#include <cstddef>
#include <cstdint>

namespace blake3_bench
{
    struct TestVector
    {
        std::size_t inputLength;
        char const* hashHex32;
    };

    inline constexpr TestVector testVectors[] = {
    {0u, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
    {1u, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
    {2u, "7b7015bb92cf0b318037702a6cdd81dee41224f734684c2c122cd6359cb1ee63"},
    {63u, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"},
    {64u, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
    {65u, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
    {1023u, "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11"},
    {1024u, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
    {1025u, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
    {2048u, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
    {2049u, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"},
    {4096u, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"},
    {8192u, "aae792484c8efe4f19e2ca7d371d8c467ffb10748d8a5a1ae579948f718a2a63"},
    {16384u, "f875d6646de28985646f34ee13be9a576fd515f76b5b0a26bb324735041ddde4"},
    {31744u, "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47"},
    {102400u, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"},
    {1048576u, "74cb441fd087764ca9c3694da742ebe30cbeb3060a17009ca81825c7a8d10343"},
    {1048577u, "2f053cd7472cf0cd2f9adaf45c1180255b91b9a865404a63671a0ee5f792ed33"},
    };

    inline constexpr std::size_t numTestVectors = sizeof(testVectors) / sizeof(testVectors[0]);
} // namespace blake3_bench
