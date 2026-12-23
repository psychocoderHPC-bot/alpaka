/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 *
 * Portable BLAKE3 benchmark using alpaka's SIMD and concurrent abstractions.
 *
 * Usage:
 *   blake3_alpaka --validate
 *   blake3_alpaka --message-size=1048576 --num-messages=64 --runs=10 --warmup=2
 *   blake3_alpaka --total-size=268435456 --message-size=16384
 *
 * Options:
 *   --message-size=N   bytes per independent message (default 1 MiB)
 *   --num-messages=N   number of independent messages (default 64)
 *   --total-size=N     derive num-messages from a total logical input size
 *   --runs=N           measured repetitions (default 10)
 *   --warmup=N         warmup repetitions (default 2)
 *   --blocks=N         override FrameSpec numFrames (tuning)
 *   --frame-extent=N   override FrameSpec frame extent (tuning)
 *   --force-scalar     force the width-1 SimdAlgo path (tuning / validation)
 *   --validate         run embedded official BLAKE3 test vectors and exit
 */

#include "blake3Alpaka.hpp"
#include "blake3_test_vectors.hpp"

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    struct Config
    {
        std::uint64_t messageSize = 1024ull * 1024ull;
        std::uint32_t numMessages = 64u;
        std::uint32_t runs = 10u;
        std::uint32_t warmup = 2u;
        std::uint32_t blocksOverride = 0u;
        std::uint32_t frameExtentOverride = 0u;
        bool validateOnly = false;
        bool forceScalar = false;
        bool hasMessageSize = false;
        bool hasNumMessages = false;
        bool hasTotalSize = false;
        std::uint64_t totalSize = 0ull;
    };

    void printUsage(char const* prog)
    {
        std::cout << "Usage: " << prog << " [options]\n"
                  << "  --message-size=N   bytes per message (default 1048576)\n"
                  << "  --num-messages=N   number of messages (default 64)\n"
                  << "  --total-size=N     derive number of messages from total logical bytes\n"
                  << "  --runs=N           measured runs (default 10)\n"
                  << "  --warmup=N         warmup runs (default 2)\n"
                  << "  --blocks=N         override FrameSpec number of frames/blocks\n"
                  << "  --frame-extent=N   override FrameSpec frame extent/threads per block\n"
                  << "  --force-scalar     force SIMD width 1 path\n"
                  << "  --validate         validate against official BLAKE3 test vectors only\n"
                  << "  --help             show this help\n";
    }

    bool parseIntArg(std::string const& arg, std::string const& prefix, std::uint64_t& out)
    {
        if(arg.rfind(prefix, 0) != 0)
            return false;
        try
        {
            std::size_t pos = 0;
            std::string const value = arg.substr(prefix.size());
            unsigned long long parsed = std::stoull(value, &pos);
            if(pos != value.size())
                return false;
            out = parsed;
            return true;
        }
        catch(...)
        {
            return false;
        }
    }

    bool parseArgs(int argc, char** argv, Config& cfg)
    {
        for(int i = 1; i < argc; ++i)
        {
            std::string const arg = argv[i];
            std::uint64_t value = 0ull;
            if(arg == "--help" || arg == "-h" || arg == "-?")
            {
                printUsage(argv[0]);
                std::exit(EXIT_SUCCESS);
            }
            else if(arg == "--validate" || arg == "--validate-only")
            {
                cfg.validateOnly = true;
            }
            else if(arg == "--force-scalar" || arg == "--simd-width=scalar")
            {
                cfg.forceScalar = true;
            }
            else if(parseIntArg(arg, "--message-size=", value))
            {
                if(value == 0ull)
                {
                    std::cerr << "Invalid --message-size=0\n";
                    return false;
                }
                cfg.messageSize = value;
                cfg.hasMessageSize = true;
            }
            else if(parseIntArg(arg, "--num-messages=", value))
            {
                if(value == 0ull || value > std::numeric_limits<std::uint32_t>::max())
                {
                    std::cerr << "Invalid --num-messages=" << value << "\n";
                    return false;
                }
                cfg.numMessages = static_cast<std::uint32_t>(value);
                cfg.hasNumMessages = true;
            }
            else if(parseIntArg(arg, "--total-size=", value))
            {
                if(value == 0ull)
                {
                    std::cerr << "Invalid --total-size=0\n";
                    return false;
                }
                cfg.totalSize = value;
                cfg.hasTotalSize = true;
            }
            else if(parseIntArg(arg, "--runs=", value))
            {
                if(value == 0ull || value > std::numeric_limits<std::uint32_t>::max())
                {
                    std::cerr << "Invalid --runs=" << value << "\n";
                    return false;
                }
                cfg.runs = static_cast<std::uint32_t>(value);
            }
            else if(parseIntArg(arg, "--warmup=", value))
            {
                if(value > std::numeric_limits<std::uint32_t>::max())
                {
                    std::cerr << "Invalid --warmup=" << value << "\n";
                    return false;
                }
                cfg.warmup = static_cast<std::uint32_t>(value);
            }
            else if(parseIntArg(arg, "--blocks=", value))
            {
                if(value == 0ull || value > std::numeric_limits<std::uint32_t>::max())
                {
                    std::cerr << "Invalid --blocks=" << value << "\n";
                    return false;
                }
                cfg.blocksOverride = static_cast<std::uint32_t>(value);
            }
            else if(parseIntArg(arg, "--frame-extent=", value))
            {
                if(value == 0ull || value > std::numeric_limits<std::uint32_t>::max())
                {
                    std::cerr << "Invalid --frame-extent=" << value << "\n";
                    return false;
                }
                cfg.frameExtentOverride = static_cast<std::uint32_t>(value);
            }
            else
            {
                std::cerr << "Unknown argument: " << arg << "\n";
                printUsage(argv[0]);
                return false;
            }
        }

        if(cfg.hasTotalSize)
        {
            std::uint64_t const messages = (cfg.totalSize + cfg.messageSize - 1ull) / cfg.messageSize;
            if(messages == 0ull || messages > std::numeric_limits<std::uint32_t>::max())
            {
                std::cerr << "Derived --num-messages is out of range\n";
                return false;
            }
            cfg.numMessages = static_cast<std::uint32_t>(messages);
        }
        return true;
    }

    inline std::uint32_t divCeil32(std::uint64_t value, std::uint32_t divisor)
    {
        return static_cast<std::uint32_t>((value + divisor - 1ull) / divisor);
    }

    struct PlanLevel
    {
        std::uint32_t offset; // offset into plan data in uint32 elements
        std::uint32_t count; // number of operations at this level
    };

    struct TreePlanHost
    {
        std::uint32_t chunksPerMsg = 1u;
        std::uint32_t nodeCount = 1u;
        std::vector<PlanLevel> levels;
        std::vector<std::uint32_t> data; // 4 uint32 per operation: left, right, out, isRoot
    };

    TreePlanHost buildTreePlan(std::uint32_t chunksPerMsg)
    {
        TreePlanHost plan;
        plan.chunksPerMsg = chunksPerMsg;
        plan.nodeCount = 2u * chunksPerMsg - 1u;
        if(chunksPerMsg <= 1u)
            return plan;

        std::vector<std::uint32_t> height(plan.nodeCount, 0u);
        std::array<std::vector<std::array<std::uint32_t, 4u>>, 64u> opsByHeight;
        std::uint32_t nextNode = chunksPerMsg;

        auto build = [&](auto&& self, std::uint32_t l, std::uint32_t r) -> std::uint32_t
        {
            std::uint32_t const size = r - l;
            if(size == 1u)
                return l;
            std::uint32_t const shift = static_cast<std::uint32_t>(std::bit_width(size - 1u) - 1u);
            std::uint32_t const leftSize = 1u << shift;
            std::uint32_t const left = self(self, l, l + leftSize);
            std::uint32_t const right = self(self, l + leftSize, r);
            std::uint32_t const out = nextNode++;
            height[out] = std::max(height[left], height[right]) + 1u;
            if(height[out] >= opsByHeight.size())
                throw std::runtime_error("Tree height exceeds plan capacity");
            opsByHeight[height[out]].push_back({left, right, out, 0u});
            return out;
        };

        std::uint32_t const root = build(build, 0u, chunksPerMsg);

        for(std::size_t h = 1u; h < opsByHeight.size(); ++h)
        {
            if(opsByHeight[h].empty())
                continue;
            PlanLevel level;
            level.offset = static_cast<std::uint32_t>(plan.data.size());
            level.count = static_cast<std::uint32_t>(opsByHeight[h].size());
            for(auto const& op : opsByHeight[h])
            {
                plan.data.push_back(op[0]);
                plan.data.push_back(op[1]);
                plan.data.push_back(op[2]);
                plan.data.push_back(op[2] == root ? 1u : 0u);
            }
            plan.levels.push_back(level);
        }
        return plan;
    }

    struct FrameShape
    {
        std::uint32_t blocks;
        std::uint32_t threads;
    };

    FrameShape chooseFrameShape(std::uint64_t jobs, auto const& dev, Config const& cfg)
    {
        using namespace alpaka;
        using ApiType = ALPAKA_TYPEOF(dev.getApi());
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        // The forced-scalar path calls SimdAlgo::concurrent<4u>, which selects width 1 and one
        // pack per call, so each grid worker processes one job per loop iteration.
        std::uint32_t const eps = cfg.forceScalar
                                      ? 1u
                                      : getNumElemPerThread<std::uint32_t>(ApiType{}, KindType{});
        auto const props = dev.getDeviceProperties();
        // SimdAlgo distributes only complete SIMD packs over the worker group; more workers than
        // floor(jobs / elementsPerThread) would drop the whole kernel into the scalar remainder path.
        std::uint32_t const maxPackedThreads
            = jobs >= eps ? static_cast<std::uint32_t>(jobs / eps) : 0u;

        if constexpr(std::same_as<ALPAKA_TYPEOF(dev.getApi()), alpaka::api::Host>)
        {
            std::uint32_t const cores = props.multiProcessorCount ? props.multiProcessorCount : 1u;
            std::uint32_t blocks;
            if(cfg.blocksOverride)
                blocks = cfg.blocksOverride;
            else if(maxPackedThreads == 0u)
                blocks = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(jobs == 0ull ? 1ull : jobs, cores));
            else
                blocks = std::min(cores, maxPackedThreads);
            if(blocks == 0u)
                blocks = 1u;
            return {blocks, 1u};
        }
        else
        {
            std::uint32_t maxThreads = props.maxThreadsPerBlock ? props.maxThreadsPerBlock : 256u;
            maxThreads = std::min<std::uint32_t>(maxThreads, 512u);
            std::uint32_t pow2Max = 1u;
            while((pow2Max << 1u) <= maxThreads)
                pow2Max <<= 1u;
            maxThreads = pow2Max;

            std::uint32_t const warp = std::max<std::uint32_t>(
                1u,
                std::min<std::uint32_t>(props.warpSize ? props.warpSize : 1u, maxThreads));
            std::uint32_t const mps = props.multiProcessorCount ? props.multiProcessorCount : 1u;
            std::uint32_t const targetBlocks = mps * 8u;

            if(maxPackedThreads == 0u)
            {
                std::uint32_t threads = cfg.frameExtentOverride
                                            ? std::min(maxThreads, cfg.frameExtentOverride)
                                            : warp;
                threads = std::max<std::uint32_t>(1u, threads);
                std::uint32_t blocks = cfg.blocksOverride ? cfg.blocksOverride : 1u;
                return {blocks, threads};
            }

            std::uint32_t threads;
            if(cfg.frameExtentOverride)
            {
                threads = std::min(maxThreads, cfg.frameExtentOverride);
            }
            else
            {
                // Spread enough threads to fill targetBlocks, capped to preserve at least one SIMD pack per worker.
                std::uint32_t desired = maxPackedThreads / std::max<std::uint32_t>(1u, targetBlocks);
                std::uint32_t pow2 = 1u;
                while((pow2 << 1u) <= desired && (pow2 << 1u) <= maxThreads)
                    pow2 <<= 1u;
                threads = std::max(warp, pow2);
            }
            if(threads > maxThreads)
                threads = maxThreads;
            if(threads < 1u)
                threads = 1u;

            std::uint32_t blocks;
            if(cfg.blocksOverride)
            {
                // Explicit tuning override is authoritative; values above the packed-worker
                // limit intentionally let SimdAlgo use its scalar remainder path.
                blocks = cfg.blocksOverride;
            }
            else
            {
                blocks = std::max<std::uint32_t>(1u, maxPackedThreads / threads);
            }
            if(blocks == 0u)
                blocks = 1u;
            return {blocks, threads};
        }
    }

    template<typename T_Device, typename T_Exec>
    auto makeFrameSpec(std::uint64_t jobs, T_Device const& dev, T_Exec const& exec, Config const& cfg)
    {
        FrameShape const shape = chooseFrameShape(jobs, dev, cfg);
        return alpaka::onHost::FrameSpec{
            alpaka::Vec<std::uint32_t, 1u>{shape.blocks},
            alpaka::Vec<std::uint32_t, 1u>{shape.threads},
            exec};
    }

    template<typename T_Exec>
    void enqueueAll(
        auto const& queue,
        auto const& dev,
        T_Exec const& exec,
        auto& input,
        auto& nodeOut,
        auto& hashOut,
        auto& planDev,
        TreePlanHost const& plan,
        std::uint64_t inputByteOffset,
        std::uint32_t totalChunks,
        std::uint32_t chunksPerMsg,
        std::uint64_t msgSize,
        std::uint32_t nodeCount,
        std::uint32_t numMessages,
        bool forceScalar,
        Config const& cfg)
    {
        using namespace alpaka;
        auto const chunkFrame = makeFrameSpec(totalChunks, dev, exec, cfg);
        bool const rootChunk = chunksPerMsg == 1u;
        queue.enqueue(
            chunkFrame,
            KernelBundle{
                blake3_bench::ChunkHashKernel{},
                input,
                nodeOut,
                hashOut,
                inputByteOffset,
                totalChunks,
                chunksPerMsg,
                msgSize,
                nodeCount,
                rootChunk,
                forceScalar});

        for(auto const& level : plan.levels)
        {
            std::uint64_t const jobs64 = static_cast<std::uint64_t>(numMessages) * level.count;
            if(jobs64 > std::numeric_limits<std::uint32_t>::max())
                throw std::runtime_error("Tree merge level job count exceeds 32-bit range");
            std::uint32_t const jobs = static_cast<std::uint32_t>(jobs64);
            auto const levelFrame = makeFrameSpec(jobs, dev, exec, cfg);
            queue.enqueue(
                levelFrame,
                KernelBundle{
                    blake3_bench::TreeMergeKernel{},
                    planDev,
                    nodeOut,
                    hashOut,
                    jobs,
                    level.count,
                    level.offset,
                    nodeCount,
                    forceScalar});
        }
    }

    int hexNibble(char c)
    {
        if(c >= '0' && c <= '9')
            return c - '0';
        if(c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        if(c >= 'A' && c <= 'F')
            return c - 'A' + 10;
        return -1;
    }

    bool digestMatches(std::uint32_t const* words, char const* hex)
    {
        for(std::size_t i = 0; i < 8u; ++i)
        {
            std::uint32_t const word = words[i];
            for(std::uint32_t b = 0u; b < 4u; ++b)
            {
                std::uint8_t const actual = static_cast<std::uint8_t>((word >> (8u * b)) & 0xFFu);
                std::size_t const hexPos = (i * 4u + b) * 2u;
                int const hi = hexNibble(hex[hexPos]);
                int const lo = hexNibble(hex[hexPos + 1u]);
                if(hi < 0 || lo < 0)
                    return false;
                std::uint8_t const expected = static_cast<std::uint8_t>((hi << 4) | lo);
                if(actual != expected)
                    return false;
            }
        }
        return true;
    }

    int runValidation(auto& dev, auto const& exec, Config const& cfg)
    {
        using namespace alpaka;
        using namespace blake3_bench;

        constexpr std::uint32_t valMessages = 67u; // odd, >64 so AVX-512 pack + remainder are exercised
        std::uint64_t maxLen = 0ull;
        for(std::size_t i = 0; i < numTestVectors; ++i)
            maxLen = std::max<std::uint64_t>(maxLen, testVectors[i].inputLength);
        std::uint32_t const maxC = divCeil32(maxLen, 1024u);
        std::uint32_t const maxTotalChunks = valMessages * maxC;
        std::uint32_t const maxInputBytes = 1u + maxTotalChunks * 1024u + 64u;
        std::uint32_t const maxNodeCount = 2u * maxC - 1u;
        std::uint32_t const maxNodeWords = valMessages * maxNodeCount * 8u;
        std::uint32_t const maxHashWords = valMessages * 8u;
        std::uint32_t const maxPlanWords = std::max<std::uint32_t>(4u, 4u * (maxC - 1u));

        auto queue = dev.makeQueue();
        auto dInput = onHost::alloc<std::uint8_t>(dev, maxInputBytes);
        auto hInput = onHost::allocHost<std::uint8_t>(maxInputBytes);
        auto dNode = onHost::alloc<std::uint32_t>(dev, maxNodeWords);
        auto dHash = onHost::alloc<std::uint32_t>(dev, maxHashWords);
        auto hHash = onHost::allocHost<std::uint32_t>(maxHashWords);
        auto dPlan = onHost::alloc<std::uint32_t>(dev, maxPlanWords);
        auto hPlan = onHost::allocHost<std::uint32_t>(maxPlanWords);

        std::uint8_t* hInPtr = hInput.data();
        std::uint32_t* hHashPtr = hHash.data();
        std::uint32_t* hPlanPtr = hPlan.data();

        std::uint32_t failures = 0u;
        std::uint32_t cases = 0u;

        for(std::size_t vi = 0; vi < numTestVectors; ++vi)
        {
            std::size_t const len = testVectors[vi].inputLength;
            char const* const expectedHex = testVectors[vi].hashHex32;
            std::uint32_t const chunksPerMsg = len == 0u ? 1u : divCeil32(len, 1024u);
            TreePlanHost const plan = buildTreePlan(chunksPerMsg);
            std::uint32_t const nodeCount = plan.nodeCount;
            std::uint32_t const totalChunks = valMessages * chunksPerMsg;

            if(!plan.data.empty())
            {
                for(std::size_t i = 0; i < plan.data.size(); ++i)
                    hPlanPtr[i] = plan.data[i];
                onHost::memcpy(queue, dPlan, hPlan, static_cast<std::uint32_t>(plan.data.size()));
            }

            for(std::uint32_t offset : {0u, 1u})
            {
                std::uint32_t const usedBytes = offset + totalChunks * 1024u;
                for(std::uint32_t i = 0; i < usedBytes; ++i)
                    hInPtr[i] = 0xCCu;
                for(std::uint32_t m = 0; m < valMessages; ++m)
                {
                    std::uint32_t const base = offset + m * chunksPerMsg * 1024u;
                    for(std::size_t j = 0; j < len; ++j)
                        hInPtr[base + static_cast<std::uint32_t>(j)]
                            = static_cast<std::uint8_t>(j % 251u);
                }
                onHost::memcpy(queue, dInput, hInput, usedBytes);
                onHost::wait(queue);

                for(bool forceScalar : {false, true})
                {
                    ++cases;
                    enqueueAll(
                        queue,
                        dev,
                        exec,
                        dInput,
                        dNode,
                        dHash,
                        dPlan,
                        plan,
                        offset,
                        totalChunks,
                        chunksPerMsg,
                        len,
                        nodeCount,
                        valMessages,
                        forceScalar,
                        cfg);
                    onHost::memcpy(queue, hHash, dHash, maxHashWords);
                    onHost::wait(queue);

                    bool ok = true;
                    for(std::uint32_t m = 0; m < valMessages; ++m)
                    {
                        if(!digestMatches(hHashPtr + m * 8u, expectedHex))
                        {
                            ok = false;
                            break;
                        }
                    }
                    if(!ok)
                    {
                        ++failures;
                        if(failures <= 8u)
                        {
                            std::cerr << "MISMATCH length=" << len << " offset=" << offset
                                      << " forceScalar=" << (forceScalar ? "yes" : "no") << "\n  expected="
                                      << expectedHex << "\n  got=";
                            for(std::uint32_t i = 0; i < 8u; ++i)
                                std::cerr << std::hex << std::setw(8) << std::setfill('0') << hHashPtr[i];
                            std::cerr << std::dec << "\n";
                        }
                    }
                }
            }
        }

        std::cout << "  validation: " << (cases - std::min(cases, failures)) << "/" << cases
                  << " cases passed (" << numTestVectors
                  << " vector lengths x {aligned,unaligned} x {simd,scalar}, " << valMessages
                  << " messages each)\n";
        return failures == 0u ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    struct TimingStats
    {
        double median = 0.0;
        double mean = 0.0;
        double ci95 = 0.0;
    };

    TimingStats computeStats(std::vector<double> const& samples)
    {
        TimingStats st;
        if(samples.empty())
            return st;
        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        std::size_t const n = sorted.size();
        if(n % 2u == 1u)
            st.median = sorted[n / 2u];
        else
            st.median = 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
        double const sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
        st.mean = sum / static_cast<double>(n);
        if(n > 1u)
        {
            double variance = 0.0;
            for(double v : sorted)
                variance += (v - st.mean) * (v - st.mean);
            variance /= static_cast<double>(n - 1u);
            st.ci95 = 1.96 * std::sqrt(variance) / std::sqrt(static_cast<double>(n));
        }
        return st;
    }

    int runBenchmark(auto& dev, auto const& exec, Config const& cfg)
    {
        using namespace alpaka;
        using namespace blake3_bench;

        std::uint64_t const logicalBytes = cfg.messageSize * static_cast<std::uint64_t>(cfg.numMessages);
        std::uint32_t const chunksPerMsg
            = cfg.messageSize == 0ull ? 1u : divCeil32(cfg.messageSize, 1024u);
        TreePlanHost const plan = buildTreePlan(chunksPerMsg);
        std::uint32_t const nodeCount = plan.nodeCount;
        std::uint64_t const totalChunks64 = static_cast<std::uint64_t>(cfg.numMessages) * chunksPerMsg;
        if(totalChunks64 > std::numeric_limits<std::uint32_t>::max())
        {
            std::cerr << "Total chunk count exceeds 32-bit range\n";
            return EXIT_FAILURE;
        }
        std::uint32_t const totalChunks = static_cast<std::uint32_t>(totalChunks64);
        std::uint64_t const inputBytes64 = totalChunks64 * 1024ull;
        std::uint64_t const nodeWords64
            = static_cast<std::uint64_t>(cfg.numMessages) * nodeCount * 8ull;
        std::uint64_t const hashWords64 = static_cast<std::uint64_t>(cfg.numMessages) * 8ull;
        if(inputBytes64 > std::numeric_limits<std::uint32_t>::max()
           || nodeWords64 > std::numeric_limits<std::uint32_t>::max()
           || hashWords64 > std::numeric_limits<std::uint32_t>::max())
        {
            std::cerr << "Buffer size exceeds 32-bit element range; use smaller messages/counts\n";
            return EXIT_FAILURE;
        }
        std::uint32_t const inputBytes = static_cast<std::uint32_t>(inputBytes64);
        std::uint32_t const nodeWords = static_cast<std::uint32_t>(nodeWords64);
        std::uint32_t const hashWords = static_cast<std::uint32_t>(hashWords64);
        std::uint32_t const planWords = std::max<std::uint32_t>(4u, static_cast<std::uint32_t>(plan.data.size()));

        auto queue = dev.makeQueue();
        auto dInput = onHost::alloc<std::uint8_t>(dev, inputBytes);
        auto hInput = onHost::allocHost<std::uint8_t>(inputBytes);
        auto dNode = onHost::alloc<std::uint32_t>(dev, nodeWords);
        auto dHash = onHost::alloc<std::uint32_t>(dev, hashWords);
        auto hHash = onHost::allocHost<std::uint32_t>(hashWords);
        auto dPlan = onHost::alloc<std::uint32_t>(dev, planWords);
        auto hPlan = onHost::allocHost<std::uint32_t>(planWords);

        std::uint8_t* hInPtr = hInput.data();
        for(std::uint32_t m = 0; m < cfg.numMessages; ++m)
        {
            std::uint64_t const msgBase = static_cast<std::uint64_t>(m) * chunksPerMsg * 1024ull;
            for(std::uint64_t j = 0; j < cfg.messageSize; ++j)
                hInPtr[msgBase + j] = static_cast<std::uint8_t>(j % 251u);
        }
        std::uint32_t* hPlanPtr = hPlan.data();
        for(std::size_t i = 0; i < plan.data.size(); ++i)
            hPlanPtr[i] = plan.data[i];
        if(!plan.data.empty())
            onHost::memcpy(queue, dPlan, hPlan, static_cast<std::uint32_t>(plan.data.size()));
        onHost::memcpy(queue, dInput, hInput, inputBytes);
        onHost::wait(queue);

        using ApiType = ALPAKA_TYPEOF(dev.getApi());
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        std::uint32_t const eps = getNumElemPerThread<std::uint32_t>(ApiType{}, KindType{});
        std::uint32_t const archWidth = getArchSimdWidth<std::uint32_t>(ApiType{}, KindType{});
        auto const chunkFrame = makeFrameSpec(totalChunks, dev, exec, cfg);

        std::cout << "  device: " << dev.getName() << "\n"
                  << "  executor: " << onHost::demangledName(exec) << "\n"
                  << "  messageSize=" << cfg.messageSize << " bytes, numMessages=" << cfg.numMessages
                  << ", logicalBytes=" << logicalBytes << "\n"
                  << "  chunksPerMsg=" << chunksPerMsg << ", totalChunkJobs=" << totalChunks
                  << ", treeLevels=" << plan.levels.size() << "\n"
                  << "  simdWidth=" << archWidth << " lanes, elementsPerThread=" << eps
                  << ", forceScalar=" << (cfg.forceScalar ? "yes" : "no") << "\n"
                  << "  chunkFrameSpec: " << chunkFrame << "\n";

        auto launch = [&]()
        {
            enqueueAll(
                queue,
                dev,
                exec,
                dInput,
                dNode,
                dHash,
                dPlan,
                plan,
                0ull,
                totalChunks,
                chunksPerMsg,
                cfg.messageSize,
                nodeCount,
                cfg.numMessages,
                cfg.forceScalar,
                cfg);
        };

        for(std::uint32_t i = 0; i < cfg.warmup; ++i)
        {
            launch();
            onHost::wait(queue);
        }

        using Clock = std::chrono::steady_clock;
        std::vector<double> kernelTimes;
        kernelTimes.reserve(cfg.runs);
        for(std::uint32_t i = 0; i < cfg.runs; ++i)
        {
            onHost::wait(queue);
            auto const t0 = Clock::now();
            launch();
            onHost::wait(queue);
            auto const t1 = Clock::now();
            kernelTimes.push_back(std::chrono::duration<double>(t1 - t0).count());
        }

        // End-to-end includes H2D input transfer and D2H hash output transfer.
        {
            onHost::memcpy(queue, dInput, hInput, inputBytes);
            launch();
            onHost::memcpy(queue, hHash, dHash, hashWords);
            onHost::wait(queue);
        }
        std::vector<double> e2eTimes;
        e2eTimes.reserve(cfg.runs);
        for(std::uint32_t i = 0; i < cfg.runs; ++i)
        {
            onHost::wait(queue);
            auto const t0 = Clock::now();
            onHost::memcpy(queue, dInput, hInput, inputBytes);
            launch();
            onHost::memcpy(queue, hHash, dHash, hashWords);
            onHost::wait(queue);
            auto const t1 = Clock::now();
            e2eTimes.push_back(std::chrono::duration<double>(t1 - t0).count());
        }

        TimingStats const ks = computeStats(kernelTimes);
        TimingStats const es = computeStats(e2eTimes);
        double const kGbps = ks.median > 0.0 ? (static_cast<double>(logicalBytes) / ks.median) * 1e-9 : 0.0;
        double const eGbps = es.median > 0.0 ? (static_cast<double>(logicalBytes) / es.median) * 1e-9 : 0.0;

        std::cout << std::setprecision(6);
        std::cout << "  kernel-only: median=" << ks.median * 1e3 << " ms, 95%CI=+/-" << ks.ci95 * 1e3
                  << " ms, mean=" << ks.mean * 1e3 << " ms, throughput=" << kGbps << " GB/s\n";
        std::cout << "  end-to-end : median=" << es.median * 1e3 << " ms, 95%CI=+/-" << es.ci95 * 1e3
                  << " ms, mean=" << es.mean * 1e3 << " ms, throughput=" << eGbps << " GB/s\n";
        return EXIT_SUCCESS;
    }

    int runExample(auto const& deviceSpec, auto const& exec, Config const& cfg)
    {
        using namespace alpaka;
        auto devSelector = onHost::makeDeviceSelector(deviceSpec);
        if(!devSelector.isAvailable())
        {
            std::cout << "No device available for " << deviceSpec.getApi().getName() << " "
                      << deviceSpec.getDeviceKind().getName() << "\n";
            return EXIT_SUCCESS;
        }
        onHost::Device dev = devSelector.makeDevice(0);
        std::cout << "\n== blake3_alpaka: " << deviceSpec.getApi().getName() << " "
                  << deviceSpec.getDeviceKind().getName() << " / " << onHost::demangledName(exec) << " ==\n";
        if(cfg.validateOnly)
            return runValidation(dev, exec, cfg);
        return runBenchmark(dev, exec, cfg);
    }
} // namespace

auto main(int argc, char** argv) -> int
{
    using namespace alpaka;

    Config cfg;
    if(!parseArgs(argc, argv, cfg))
        return EXIT_FAILURE;

    return onHost::executeForEachIfHasDevice(
        [&](auto const& backend)
        {
            return runExample(
                onHost::makeDeviceSpec(backend),
                getExecutor(backend),
                cfg);
        },
        onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors));
}
