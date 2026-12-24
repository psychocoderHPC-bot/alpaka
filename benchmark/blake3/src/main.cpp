/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 *
 * Portable BLAKE3 benchmark using alpaka's SIMD and concurrent abstractions.
 *
 * Scope: standard unkeyed BLAKE3 with the default 32-byte output only. Keyed hashing, derive_key,
 * extended XOF output beyond 32 bytes, and seeking/subtree hashing are intentionally out of scope.
 *
 * Usage:
 *   blake3_alpaka --validate
 *   blake3_alpaka --message-size=1048576 --num-messages=64 --runs=10 --warmup=2
 *   blake3_alpaka --total-size=268435456 --message-size=16384 --verify
 *
 * Options:
 *   --message-size=N     bytes per independent message (default 1 MiB)
 *   --num-messages=N     number of independent messages (default 64)
 *   --total-size=N       derive num-messages from a total logical input size
 *   --runs=N             measured repetitions (default 10)
 *   --warmup=N           warmup repetitions (default 2)
 *   --blocks=N           override FrameSpec numFrames (authoritative tuning override)
 *   --frame-extent=N     override FrameSpec frame extent (authoritative tuning override)
 *   --prefer-packed      prefer a grid shape that keeps SimdAlgo's packed SIMD loop active
 *   --force-scalar       force the width-1 SimdAlgo path (scalar reference)
 *   --verify / --no-verify  digest verification (default: on for short runs <= 64 MiB)
 *   --require-backend=NAME  fail if no executed backend label contains NAME
 *   --validate           run official BLAKE3 test vectors and exit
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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#endif

namespace
{
    constexpr std::uint64_t MAX_CHUNKS_PER_MESSAGE = 1ull << 30u;
    constexpr std::uint32_t POISON_WORD = 0xDEADBEEFu;
    constexpr std::uint64_t SHORT_RUN_VERIFY_LIMIT = 64ull * 1024ull * 1024ull;
    constexpr int EXIT_VALIDATION_SKIP = 77;

    enum class QueueMode
    {
        Auto,
        Blocking,
        NonBlocking
    };

    // CPU auto default selected by the T16 blocking vs nonblocking A/B measurements.
    inline constexpr bool CPU_AUTO_BLOCKING = true;

    struct Config
    {
        std::uint64_t messageSize = 1024ull * 1024ull;
        std::uint32_t numMessages = 64u;
        std::uint32_t runs = 10u;
        std::uint32_t warmup = 2u;
        std::uint32_t blocksOverride = 0u;
        std::uint32_t frameExtentOverride = 0u;
        std::uint32_t packBudgetOverride = 0u; // SimdAlgo concurrency budget in u32 elements, 0 auto
        bool validateOnly = false;
        bool validateSimdOnly = false;
        bool forceScalar = false;
        bool preferPacked = false;
        bool sharedInput = false;
        QueueMode queueMode = QueueMode::Auto;
        int verifyMode = -1; // -1 auto, 0 off, 1 on
        int treeFuseHeightOverride = -1; // -1 auto, 0 disable, >0 fuse height
        bool hasMessageSize = false;
        bool hasNumMessages = false;
        bool hasTotalSize = false;
        std::uint64_t totalSize = 0ull;
        std::string requireBackend;
        std::string backendFilter;
    };

    struct RunCounters
    {
        std::uint32_t backendsExecuted = 0u;
        std::uint64_t validationCases = 0u;
        std::uint64_t validationFailures = 0u;
        std::uint32_t validationSkipBackends = 0u;
    };

    void printUsage(char const* prog)
    {
        std::cout << "Usage: " << prog << " [options]\n"
                  << "  --message-size=N     bytes per message (default 1048576)\n"
                  << "  --num-messages=N     number of messages (default 64)\n"
                  << "  --total-size=N       derive number of messages from total logical bytes\n"
                  << "  --runs=N             measured runs (default 10)\n"
                  << "  --warmup=N           warmup runs (default 2)\n"
                  << "  --blocks=N           override FrameSpec number of frames/blocks\n"
                  << "  --frame-extent=N     override FrameSpec frame extent/threads per block\n"
                  << "  --pack-budget=N      SimdAlgo concurrency budget in u32 elements (supported: 1, 2, 4, 8, 16;\n"
                  << "                       1=W1, 2=W2, 4=W4, 8=W8/GPU W4x2, 16=W16/GPU W4x4; larger budgets rejected)\n"
                  << "  --shared-input       all logical messages read one shared input message (fair working set;\n"
                  << "                       benchmark only, not supported with --validate)\n"
                  << "  --prefer-packed      keep SimdAlgo packed SIMD loop active\n"
                  << "  --force-scalar       force SIMD width 1 scalar path\n"
                  << "  --verify             verify digests (default on for runs <= 64 MiB)\n"
                  << "  --no-verify          disable benchmark digest verification\n"
                  << "  --tree-fuse-height=N subtree tree-merge fusion height (0 disables)\n"
                  << "  --queue=MODE         queue policy: auto (CPU blocking, GPU nonblocking), blocking,\n"
                  << "                       or nonblocking; blocking is rejected on GPU backends\n"
                  << "  --require-backend=X  fail if no executed backend label contains X\n"
                  << "  --backend=X          execute only backends whose label contains X\n"
                  << "  --validate           validate against official BLAKE3 test vectors only\n"
                  << "  --validate-simd      validate only the width>1 SIMD packed path\n"
                  << "  --help               show this help\n";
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

    bool checkedMul(std::uint64_t a, std::uint64_t b, std::uint64_t& out)
    {
        if(a != 0ull && b > std::numeric_limits<std::uint64_t>::max() / a)
            return false;
        out = a * b;
        return true;
    }

    struct SizeInfo
    {
        std::uint32_t numMessages = 0u;
        std::uint32_t chunksPerMsg = 0u;
        std::uint32_t nodeCount = 0u;
        std::uint32_t totalChunks = 0u;
        std::uint64_t logicalBytes = 0ull;
        std::size_t inputBytes = 0u;
        std::size_t nodeWords = 0u;
        std::size_t hashWords = 0u;
        std::size_t planWords = 0u;
    };

    bool computeSizeInfo(Config const& cfg, SizeInfo& out, std::string& err)
    {
        if(cfg.messageSize == 0ull)
        {
            err = "messageSize must be greater than zero";
            return false;
        }
        if(cfg.numMessages == 0u)
        {
            err = "numMessages must be greater than zero";
            return false;
        }
        if(cfg.messageSize > std::numeric_limits<std::uint64_t>::max() - 1023ull)
        {
            err = "messageSize is too large (chunk-count rounding overflow)";
            return false;
        }
        std::uint64_t const chunks64 = (cfg.messageSize + 1023ull) / 1024ull;
        if(chunks64 == 0ull || chunks64 > MAX_CHUNKS_PER_MESSAGE)
        {
            err = "messageSize exceeds supported chunk limit (chunksPerMsg <= "
                  + std::to_string(MAX_CHUNKS_PER_MESSAGE) + ")";
            return false;
        }
        std::uint64_t const nodeCount64 = 2ull * chunks64 - 1ull;
        if(nodeCount64 > std::numeric_limits<std::uint32_t>::max())
        {
            err = "tree node count exceeds 32-bit range";
            return false;
        }
        std::uint64_t totalChunks64 = 0ull;
        if(!checkedMul(cfg.numMessages, chunks64, totalChunks64)
           || totalChunks64 > std::numeric_limits<std::uint32_t>::max())
        {
            err = "total chunk jobs (numMessages * chunksPerMsg) exceed 32-bit range";
            return false;
        }
        std::uint64_t logicalBytes = 0ull;
        if(!checkedMul(cfg.messageSize, cfg.numMessages, logicalBytes)
           || logicalBytes > std::numeric_limits<std::size_t>::max())
        {
            err = "total logical byte size overflows size_t";
            return false;
        }
        std::uint64_t planWords64 = chunks64 > 1ull ? 4ull * (chunks64 - 1ull) : 0ull;
        if(planWords64 > std::numeric_limits<std::uint32_t>::max())
        {
            err = "tree plan size exceeds 32-bit offset range";
            return false;
        }
        std::uint64_t inputBytes64 = 0ull;
        std::uint64_t nodeWords64 = 0ull;
        std::uint64_t hashWords64 = 0ull;
        std::uint64_t const inputChunks64 = cfg.sharedInput ? chunks64 : totalChunks64;
        if(!checkedMul(inputChunks64, 1024ull, inputBytes64)
           || inputBytes64 > std::numeric_limits<std::size_t>::max()
           || !checkedMul(cfg.numMessages, nodeCount64, nodeWords64)
           || !checkedMul(nodeWords64, 8ull, nodeWords64)
           || nodeWords64 > std::numeric_limits<std::size_t>::max()
           || !checkedMul(cfg.numMessages, 8ull, hashWords64)
           || hashWords64 > std::numeric_limits<std::size_t>::max())
        {
            err = "buffer size arithmetic overflow";
            return false;
        }

        out.numMessages = cfg.numMessages;
        out.chunksPerMsg = static_cast<std::uint32_t>(chunks64);
        out.nodeCount = static_cast<std::uint32_t>(nodeCount64);
        out.totalChunks = static_cast<std::uint32_t>(totalChunks64);
        out.logicalBytes = logicalBytes;
        out.inputBytes = static_cast<std::size_t>(inputBytes64);
        out.nodeWords = static_cast<std::size_t>(nodeWords64);
        out.hashWords = static_cast<std::size_t>(hashWords64);
        out.planWords = static_cast<std::size_t>(planWords64);
        return true;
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
            else if(arg == "--validate-simd" || arg == "--validate-simd-only")
            {
                cfg.validateOnly = true;
                cfg.validateSimdOnly = true;
            }
            else if(arg == "--force-scalar" || arg == "--simd-width=scalar")
            {
                cfg.forceScalar = true;
            }
            else if(arg == "--shared-input")
            {
                cfg.sharedInput = true;
            }
            else if(arg == "--prefer-packed")
            {
                cfg.preferPacked = true;
            }
            else if(arg == "--verify")
            {
                cfg.verifyMode = 1;
            }
            else if(arg == "--no-verify")
            {
                cfg.verifyMode = 0;
            }
            else if(parseIntArg(arg, "--tree-fuse-height=", value))
            {
                if(value > blake3_bench::BLAKE3_MAX_TREE_FUSE_HEIGHT)
                {
                    std::cerr << "Invalid --tree-fuse-height=" << value << " (max "
                              << blake3_bench::BLAKE3_MAX_TREE_FUSE_HEIGHT << ")\n";
                    return false;
                }
                cfg.treeFuseHeightOverride = static_cast<int>(value);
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
            else if(parseIntArg(arg, "--pack-budget=", value))
            {
                if(value == 0ull || value > 64ull || (value & (value - 1ull)) != 0ull)
                {
                    std::cerr << "Invalid --pack-budget=" << value
                              << " (expected power of two in 1..64 u32 elements)\n";
                    return false;
                }
                if(value > 16ull)
                {
                    std::cerr << "Unsupported --pack-budget=" << value
                              << " (supported powers of two: 1, 2, 4, 8, 16 u32 elements)\n";
                    return false;
                }
                cfg.packBudgetOverride = static_cast<std::uint32_t>(value);
            }
            else if(arg.rfind("--queue=", 0) == 0)
            {
                std::string const value = arg.substr(std::string("--queue=").size());
                if(value == "auto")
                    cfg.queueMode = QueueMode::Auto;
                else if(value == "blocking")
                    cfg.queueMode = QueueMode::Blocking;
                else if(value == "nonblocking")
                    cfg.queueMode = QueueMode::NonBlocking;
                else
                {
                    std::cerr << "Invalid --queue=" << value
                              << " (expected auto, blocking, or nonblocking)\n";
                    return false;
                }
            }
            else if(arg.rfind("--require-backend=", 0) == 0)
            {
                cfg.requireBackend = arg.substr(std::string("--require-backend=").size());
                if(cfg.requireBackend.empty())
                {
                    std::cerr << "Invalid empty --require-backend=<name>\n";
                    return false;
                }
            }
            else if(arg.rfind("--backend=", 0) == 0)
            {
                cfg.backendFilter = arg.substr(std::string("--backend=").size());
                if(cfg.backendFilter.empty())
                {
                    std::cerr << "Invalid empty --backend=<name>\n";
                    return false;
                }
            }
            else
            {
                std::cerr << "Unknown argument: " << arg << "\n";
                printUsage(argv[0]);
                return false;
            }
        }

        if(cfg.validateOnly && cfg.sharedInput)
        {
            std::cerr << "Invalid combination: --shared-input is not supported with --validate/--validate-simd\n";
            return false;
        }
        if(cfg.validateSimdOnly && cfg.packBudgetOverride == 1u)
        {
            std::cerr << "Invalid combination: --validate-simd requires packed SIMD width > 1, "
                         "incompatible with --pack-budget=1\n";
            return false;
        }

        if(cfg.hasTotalSize)
        {
            if(cfg.messageSize == 0ull
               || cfg.totalSize > std::numeric_limits<std::uint64_t>::max() - cfg.messageSize + 1ull)
            {
                std::cerr << "Derived --num-messages overflows\n";
                return false;
            }
            std::uint64_t const messages = (cfg.totalSize + cfg.messageSize - 1ull) / cfg.messageSize;
            if(messages == 0ull || messages > std::numeric_limits<std::uint32_t>::max())
            {
                std::cerr << "Derived --num-messages is out of range\n";
                return false;
            }
            cfg.numMessages = static_cast<std::uint32_t>(messages);
        }

        SizeInfo sizeInfo;
        std::string err;
        if(!computeSizeInfo(cfg, sizeInfo, err))
        {
            std::cerr << "Invalid workload configuration: " << err << "\n";
            return false;
        }
        return true;
    }

    struct PlanLevel
    {
        std::uint32_t height;
        std::uint32_t offset; // offset into plan data in uint32 elements
        std::uint32_t count; // number of operations at this level
        std::uint32_t baseId; // first node id assigned to this height level
    };

    struct TreePlanHost
    {
        std::uint32_t chunksPerMsg = 1u;
        std::uint32_t nodeCount = 1u;
        std::uint32_t maxHeight = 0u;
        std::vector<PlanLevel> levels;
        std::vector<std::uint32_t> data; // 4 uint32 per operation: left, right, out, isRoot
    };

    TreePlanHost buildTreePlan(std::uint32_t chunksPerMsg)
    {
        TreePlanHost plan;
        plan.chunksPerMsg = chunksPerMsg;
        if(chunksPerMsg == 0u || chunksPerMsg > MAX_CHUNKS_PER_MESSAGE)
            throw std::runtime_error("buildTreePlan: chunksPerMsg out of supported range");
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

        std::uint32_t const rootTemp = build(build, 0u, chunksPerMsg);

        // Reassign internal node ids level-by-level (leaves keep 0..C-1). For power-of-two
        // chunk counts this makes nodes at height h contiguous in left-to-right order, which
        // lets the fused subtree kernel write its roots at a deterministic id.
        std::vector<std::uint32_t> newId(plan.nodeCount, 0u);
        for(std::uint32_t i = 0u; i < chunksPerMsg; ++i)
            newId[i] = i;
        std::uint32_t nextId = chunksPerMsg;
        for(std::size_t h = 1u; h < opsByHeight.size(); ++h)
        {
            if(opsByHeight[h].empty())
                continue;
            PlanLevel level;
            level.height = static_cast<std::uint32_t>(h);
            level.offset = static_cast<std::uint32_t>(plan.data.size());
            level.count = static_cast<std::uint32_t>(opsByHeight[h].size());
            level.baseId = nextId;
            for(auto const& op : opsByHeight[h])
                newId[op[2]] = nextId++;
            for(auto const& op : opsByHeight[h])
            {
                plan.data.push_back(newId[op[0]]);
                plan.data.push_back(newId[op[1]]);
                plan.data.push_back(newId[op[2]]);
                plan.data.push_back(op[2] == rootTemp ? 1u : 0u);
            }
            plan.levels.push_back(level);
            plan.maxHeight = static_cast<std::uint32_t>(h);
        }
        return plan;
    }

    /// Number of logical CPUs available to this process, capped by OMP_NUM_THREADS.
    /// SMT siblings help hide DRAM latency for the 16-stream SIMD loader, so the default
    /// CPU grid uses all allowed logical CPUs rather than only physical cores.
    std::uint32_t detectCpuThreadCount()
    {
        static std::uint32_t cached = []() -> std::uint32_t
        {
            std::uint32_t available = 0u;
#if defined(__linux__)
            cpu_set_t allowedSet;
            if(sched_getaffinity(0, sizeof(allowedSet), &allowedSet) == 0)
                available = static_cast<std::uint32_t>(CPU_COUNT(&allowedSet));
#endif
            if(available == 0u)
            {
                available = std::thread::hardware_concurrency();
                if(available == 0u)
                    available = 1u;
            }
            if(char const* env = std::getenv("OMP_NUM_THREADS"))
            {
                try
                {
                    long const requested = std::stol(env);
                    if(requested > 0 && static_cast<std::uint64_t>(requested) < available)
                        available = static_cast<std::uint32_t>(requested);
                }
                catch(...)
                {
                }
            }
            return available;
        }();
        return cached;
    }

    struct FrameShape
    {
        std::uint32_t blocks;
        std::uint32_t threads;
    };

    struct KernelStats
    {
        std::uint32_t simdWidth = 1u;
        std::uint32_t packsPerCall = 1u;
        std::uint64_t gridWorkers = 0ull;
        std::uint64_t simdJobs = 0ull;
        std::uint64_t scalarJobs = 0ull;
        bool simdPackLoopRan = false;
    };

    FrameShape chooseFrameShape(
        std::uint64_t jobs,
        auto const& dev,
        Config const& cfg,
        std::uint32_t elementsPerFnCall,
        bool preferPacked)
    {
        using namespace alpaka;
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        bool const cpuKind = std::same_as<KindType, alpaka::deviceKind::Cpu>
                             || std::same_as<KindType, alpaka::deviceKind::NumaCpu>;
        bool const amdKind = std::same_as<KindType, alpaka::deviceKind::AmdGpu>;
        bool const nvidiaKind = std::same_as<KindType, alpaka::deviceKind::NvidiaGpu>;
        std::uint32_t const eps = std::max<std::uint32_t>(1u, elementsPerFnCall);
        auto const props = dev.getDeviceProperties();
        std::uint32_t const maxPackedThreads = jobs >= eps ? static_cast<std::uint32_t>(jobs / eps) : 0u;

        if constexpr(cpuKind)
        {
            std::uint32_t const cores = detectCpuThreadCount();
            std::uint32_t blocks;
            if(cfg.blocksOverride)
                blocks = cfg.blocksOverride;
            else if(preferPacked)
            {
                if(maxPackedThreads == 0u)
                    blocks = 1u;
                else
                    blocks = std::min(cores, maxPackedThreads);
            }
            else if(maxPackedThreads == 0u)
            {
                blocks = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(jobs == 0ull ? 1ull : jobs, cores));
            }
            else
            {
                blocks = std::min(cores, maxPackedThreads);
            }
            if(blocks == 0u)
                blocks = 1u;
            return {blocks, 1u};
        }
        else
        {
            std::uint32_t maxThreads = props.maxThreadsPerBlock ? props.maxThreadsPerBlock : 256u;
            maxThreads = std::min<std::uint32_t>(maxThreads, 256u);
            std::uint32_t pow2Max = 1u;
            while((pow2Max << 1u) <= maxThreads)
                pow2Max <<= 1u;
            maxThreads = pow2Max;

            std::uint32_t const warp = std::max<std::uint32_t>(
                1u,
                std::min<std::uint32_t>(props.warpSize ? props.warpSize : 1u, maxThreads));
            std::uint32_t const mps = props.multiProcessorCount ? props.multiProcessorCount : 1u;

            // One work item is a full SimdAlgo function call (simdWidth * packsPerCall
            // elements). Spread small grids across all SMs even with sub-warp blocks, and grow
            // to multi-warp blocks once the grid has enough work to fill every SM.
            std::uint64_t desiredWorkers = std::max<std::uint64_t>(
                1ull,
                static_cast<std::uint64_t>(jobs) / static_cast<std::uint64_t>(eps));
            std::uint32_t forcedThreads = 0u;
            if constexpr(amdKind)
            {
                // Shared AMD GPU schedules best with bounded persistent-style grids:
                // large grids use fewer workers, mid grids use larger blocks.
                if(jobs >= 131072ull)
                {
                    desiredWorkers = std::min<std::uint64_t>(desiredWorkers, 8192ull);
                    forcedThreads = maxThreads;
                }
                else if(jobs >= 16384ull)
                {
                    desiredWorkers = std::min<std::uint64_t>(desiredWorkers, 32768ull);
                    forcedThreads = maxThreads;
                }
            }
            else if constexpr(nvidiaKind)
            {
                if(mps < 70u)
                {
                    // Low-SM NVIDIA device (A30): scalar W=1 with a 32k-worker capped grid
                    // and a wider block for tiny grids avoids mid-size and large-grid regressions.
                    if(jobs >= 16384ull)
                    {
                        desiredWorkers = std::min<std::uint64_t>(desiredWorkers, 32768ull);
                        forcedThreads = warp;
                    }
                    else if(jobs > 0ull && jobs <= static_cast<std::uint64_t>(mps) * 64ull)
                        forcedThreads = std::min<std::uint32_t>(maxThreads, 64u);
                }
            }
            std::uint32_t threads;
            if(cfg.frameExtentOverride)
                threads = std::min(maxThreads, cfg.frameExtentOverride);
            else if(forcedThreads != 0u && desiredWorkers >= forcedThreads)
                threads = std::min(maxThreads, forcedThreads);
            else if(desiredWorkers < warp)
                threads = static_cast<std::uint32_t>(desiredWorkers);
            else
            {
                // Keep at least ~8 blocks per SM so tail waves stay balanced, while still
                // growing block size to multi-warp blocks for large grids.
                std::uint64_t const balanceThreads
                    = std::max<std::uint64_t>(1ull, desiredWorkers / (mps * 8ull));
                std::uint32_t want = warp;
                while(want < maxThreads
                      && static_cast<std::uint64_t>(want << 1u) <= balanceThreads)
                    want <<= 1u;
                threads = std::min(maxThreads, want);
            }
            if(threads == 0u)
                threads = 1u;

            std::uint32_t blocks;
            if(cfg.blocksOverride)
                blocks = cfg.blocksOverride;
            else
            {
                // Floor keeps grid workers <= desired function calls; SimdAlgo packed mode
                // otherwise falls into its scalar remainder loop when workers exceed packs.
                std::uint64_t const b = std::max<std::uint64_t>(1ull, desiredWorkers / threads);
                blocks = static_cast<std::uint32_t>(std::min<std::uint64_t>(b, std::numeric_limits<std::uint32_t>::max()));
            }
            if(blocks == 0u)
                blocks = 1u;
            // Keep the total grid worker count representable in 32 bits so host statistics and
            // the kernel's padded-extent decision use the exact same worker count.
            std::uint32_t const maxBlocks = std::max<std::uint32_t>(
                1u,
                std::numeric_limits<std::uint32_t>::max() / std::max<std::uint32_t>(1u, threads));
            if(blocks > maxBlocks)
                blocks = maxBlocks;
            return {blocks, threads};
        }
    }

    KernelStats computeKernelStats(
        std::uint64_t jobs,
        FrameShape const& shape,
        auto const& dev,
        std::uint32_t concurrencyBytes)
    {
        using namespace alpaka;
        using ApiType = ALPAKA_TYPEOF(dev.getApi());
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        std::uint32_t const archWidth = getArchSimdWidth<std::uint32_t>(ApiType{}, KindType{});
        std::uint32_t const cachelineBytes = getCachelineSize(ApiType{}, KindType{});
        blake3_bench::Blake3SimdPackConfig const cfg
            = blake3_bench::blake3SimdPackConfig(archWidth, cachelineBytes, concurrencyBytes);
        std::uint32_t const simdWidth = cfg.simdWidth;
        std::uint32_t const packsPerCall = cfg.packsPerCall;
        std::uint64_t const elementsPerFnCall
            = static_cast<std::uint64_t>(simdWidth) * static_cast<std::uint64_t>(packsPerCall);
        std::uint64_t const gridWorkers
            = static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, shape.blocks))
              * static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, shape.threads));
        KernelStats st;
        st.simdWidth = simdWidth;
        st.packsPerCall = packsPerCall;
        st.gridWorkers = gridWorkers;
        if(simdWidth > 1u && jobs > 0ull)
        {
            // Share the exact padded-extent/config decision with the kernel (including the
            // 32-bit overflow fallback), then mirror SimdAlgo's packed-loop/remainder split.
            std::uint32_t const totalJobs32
                = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    jobs,
                    std::numeric_limits<std::uint32_t>::max()));
            std::uint32_t const gridWorkers32
                = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    gridWorkers,
                    std::numeric_limits<std::uint32_t>::max()));
            std::uint32_t const workJobs
                = blake3_bench::blake3PaddedJobsForConfig(totalJobs32, gridWorkers32, cfg);
            std::uint32_t const elemPerCall = static_cast<std::uint32_t>(
                std::max<std::uint64_t>(1ull, elementsPerFnCall));
            std::uint64_t const loops
                = (static_cast<std::uint64_t>(workJobs) / elemPerCall)
                  / static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, gridWorkers32));
            std::uint64_t const packedSlots
                = loops * elemPerCall * static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, gridWorkers32));
            std::uint64_t const packedJobs = std::min<std::uint64_t>(packedSlots, jobs);
            st.simdJobs = packedJobs;
            st.scalarJobs = jobs - packedJobs;
            st.simdPackLoopRan = (loops > 0ull && packedJobs > 0ull);
        }
        else
        {
            st.simdJobs = 0ull;
            st.scalarJobs = jobs;
            st.simdPackLoopRan = false;
        }
        return st;
    }

    bool isPowerOfTwo32(std::uint32_t v)
    {
        return v != 0u && (v & (v - 1u)) == 0u;
    }

    std::uint32_t chooseTreeFuseHeight(
        TreePlanHost const& plan,
        std::uint32_t chunksPerMsg,
        std::uint32_t numMessages,
        auto const& dev,
        Config const& cfg)
    {
        alpaka::unused(plan, numMessages, dev);
        if(chunksPerMsg < 2u || !isPowerOfTwo32(chunksPerMsg))
            return 0u;
        std::uint32_t const logC = static_cast<std::uint32_t>(std::bit_width(chunksPerMsg) - 1u);
        std::uint32_t const maxAllowed
            = std::min<std::uint32_t>(logC, blake3_bench::BLAKE3_MAX_TREE_FUSE_HEIGHT);
        if(cfg.treeFuseHeightOverride == 0)
            return 0u;
        if(cfg.treeFuseHeightOverride > 0)
            return std::min<std::uint32_t>(
                static_cast<std::uint32_t>(cfg.treeFuseHeightOverride),
                maxAllowed);
        // CPU: subtree fusion cuts global-node traffic and kernel/barrier overhead (5-19%
        // measured). GPU: level launches queue efficiently and per-thread fused subtrees
        // were slightly slower, so keep fusion as a tuned override there.
        bool const cpuDevice = std::same_as<ALPAKA_TYPEOF(dev.getDeviceKind()), alpaka::deviceKind::Cpu>
                               || std::same_as<ALPAKA_TYPEOF(dev.getDeviceKind()), alpaka::deviceKind::NumaCpu>;
        return cpuDevice ? maxAllowed : 0u;
    }

    template<typename T_Exec>
    struct PreparedLevel
    {
        using FrameType = alpaka::onHost::FrameSpec<
            alpaka::Vec<std::uint32_t, 1u>,
            alpaka::Vec<std::uint32_t, 1u>,
            T_Exec>;
        FrameType frame;
        std::uint32_t height;
        std::uint32_t jobs;
        std::uint32_t opsInLevel;
        std::uint32_t planOffset;
        FrameShape shape;
        KernelStats stats;
        std::uint32_t concurrencyBytes;

        PreparedLevel(
            FrameType const& f,
            std::uint32_t h,
            std::uint32_t j,
            std::uint32_t o,
            std::uint32_t p,
            FrameShape const& s,
            KernelStats const& st,
            std::uint32_t cb)
            : frame{f}
            , height{h}
            , jobs{j}
            , opsInLevel{o}
            , planOffset{p}
            , shape{s}
            , stats{st}
            , concurrencyBytes{cb}
        {
        }
    };

    template<typename T_Exec>
    struct PreparedLaunch
    {
        using FrameType = alpaka::onHost::FrameSpec<
            alpaka::Vec<std::uint32_t, 1u>,
            alpaka::Vec<std::uint32_t, 1u>,
            T_Exec>;
        FrameType chunkFrame;
        FrameShape chunkShape;
        KernelStats chunkStats;
        std::vector<PreparedLevel<T_Exec>> levels;
        std::uint32_t totalChunks;
        std::uint32_t chunksPerMsg;
        std::uint32_t nodeCount;
        std::uint32_t numMessages;
        std::uint64_t msgSize;
        bool forceScalarRequested;
        std::uint32_t chunkConcurrencyBytes;
        bool chunkUniform;
        bool sharedInput;
        bool useFusedTree;
        FrameType fusedFrame;
        FrameShape fusedShape;
        KernelStats fusedStats;
        std::uint32_t fusedConcurrencyBytes;
        std::uint32_t fuseHeight;
        std::uint32_t fuseJobs;
        std::uint32_t fuseLevelBaseId;
        std::uint32_t fuseGroupsPerMsg;
        bool fuseIsRoot;

        PreparedLaunch(
            FrameType const& cf,
            FrameShape const& cs,
            KernelStats const& cst,
            std::uint32_t tc,
            std::uint32_t cpm,
            std::uint32_t nc,
            std::uint32_t nm,
            std::uint64_t ms,
            bool fsr,
            std::uint32_t ccb,
            bool cu,
            bool si,
            bool uft,
            FrameType const& ff,
            FrameShape const& fs,
            KernelStats const& fst,
            std::uint32_t fcb,
            std::uint32_t fh,
            std::uint32_t fj,
            std::uint32_t flb,
            std::uint32_t fgm,
            bool fir)
            : chunkFrame{cf}
            , chunkShape{cs}
            , chunkStats{cst}
            , totalChunks{tc}
            , chunksPerMsg{cpm}
            , nodeCount{nc}
            , numMessages{nm}
            , msgSize{ms}
            , forceScalarRequested{fsr}
            , chunkConcurrencyBytes{ccb}
            , chunkUniform{cu}
            , sharedInput{si}
            , useFusedTree{uft}
            , fusedFrame{ff}
            , fusedShape{fs}
            , fusedStats{fst}
            , fusedConcurrencyBytes{fcb}
            , fuseHeight{fh}
            , fuseJobs{fj}
            , fuseLevelBaseId{flb}
            , fuseGroupsPerMsg{fgm}
            , fuseIsRoot{fir}
        {
        }
    };

    template<typename T_Device, typename T_Exec>
    PreparedLaunch<std::decay_t<T_Exec>> prepareLaunch(
        T_Device const& dev,
        T_Exec const& exec,
        TreePlanHost const& plan,
        std::uint32_t totalChunks,
        std::uint32_t chunksPerMsg,
        std::uint64_t msgSize,
        std::uint32_t nodeCount,
        std::uint32_t numMessages,
        bool forceScalar,
        Config const& cfg,
        bool preferPacked)
    {
        using ExecType = std::decay_t<T_Exec>;
        using FrameType = typename PreparedLaunch<ExecType>::FrameType;
        using ApiType = ALPAKA_TYPEOF(dev.getApi());
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        std::uint32_t const archWidth = std::max<std::uint32_t>(
            1u,
            alpaka::getArchSimdWidth<std::uint32_t>(ApiType{}, KindType{}));
        std::uint32_t const cachelineBytes
            = alpaka::getCachelineSize(ApiType{}, KindType{});
        bool const cpuKind = std::same_as<KindType, alpaka::deviceKind::Cpu>
                             || std::same_as<KindType, alpaka::deviceKind::NumaCpu>;
        auto makeFrame = [&](FrameShape const& shape)
        {
            return FrameType{
                alpaka::Vec<std::uint32_t, 1u>{shape.blocks},
                alpaka::Vec<std::uint32_t, 1u>{shape.threads},
                exec};
        };
        struct Decision
        {
            FrameShape shape;
            KernelStats stats;
            std::uint32_t concurrencyBytes;
        };
        // Native host vector widths beyond 128-bit bytes would exceed the supported budget table;
        // clamp the automatic packed default to the largest instantiated byte budget (64 bytes).
        std::uint32_t const defaultPackedBytes
            = archWidth >= 16u ? 64u : std::max<std::uint32_t>(4u, archWidth * 4u);
        auto chooseKernel = [&](std::uint64_t jobs, bool requestedScalar, bool aliasChunk) -> Decision
        {
            std::uint32_t concurrencyBytes = 4u;
            if(!requestedScalar)
            {
                if(cfg.packBudgetOverride != 0u)
                    concurrencyBytes = cfg.packBudgetOverride * static_cast<std::uint32_t>(sizeof(std::uint32_t));
                else if(cpuKind)
                    concurrencyBytes = defaultPackedBytes;
                else if(preferPacked)
                    concurrencyBytes = defaultPackedBytes;
                else
                {
                    // Packed W=2 wins on large grids for mid-SM devices (V100 mps80,
                    // gfx1100 mps96) and loses on H100 (mps132) and A30 (mps56), where
                    // the 48-register scalar kernel fills occupancy better.
                    auto const props = dev.getDeviceProperties();
                    std::uint64_t const mps = props.multiProcessorCount ? props.multiProcessorCount : 1u;
                    bool const packedDevice
                        = std::same_as<KindType, alpaka::deviceKind::AmdGpu>
                          || (std::same_as<KindType, alpaka::deviceKind::NvidiaGpu>
                              && mps >= 70u && mps < 100u);
                    if(packedDevice && jobs >= mps * 2560ull)
                        concurrencyBytes = 8u;
                    else
                        concurrencyBytes = 4u;
                }
            }
            if(aliasChunk && cfg.sharedInput && concurrencyBytes > 4u)
            {
                blake3_bench::Blake3SimdPackConfig const requestedCfg
                    = blake3_bench::blake3SimdPackConfig(archWidth, cachelineBytes, concurrencyBytes);
                std::uint32_t const maxWidth = std::max<std::uint32_t>(1u, requestedCfg.simdWidth);
                std::uint32_t compatibleWidth = 1u;
                for(std::uint32_t w = maxWidth; w > 1u; w >>= 1u)
                {
                    if(chunksPerMsg != 0u && (chunksPerMsg % w) == 0u)
                    {
                        compatibleWidth = w;
                        break;
                    }
                }
                // Shared-input packs must stay inside one logical message: select the largest
                // power-of-two divisor of chunksPerMsg, or scalar W=1 when none exists.
                if(compatibleWidth != requestedCfg.simdWidth)
                {
                    concurrencyBytes = compatibleWidth <= 1u
                                           ? 4u
                                           : compatibleWidth
                                                 * static_cast<std::uint32_t>(sizeof(std::uint32_t));
                }
            }
            blake3_bench::Blake3SimdPackConfig const simdCfg
                = blake3_bench::blake3SimdPackConfig(archWidth, cachelineBytes, concurrencyBytes);
            std::uint32_t const elementsPerFnCall = std::max<std::uint32_t>(
                1u,
                simdCfg.simdWidth * simdCfg.packsPerCall);
            FrameShape const shape = chooseFrameShape(jobs, dev, cfg, elementsPerFnCall, preferPacked);
            return {shape, computeKernelStats(jobs, shape, dev, concurrencyBytes), concurrencyBytes};
        };

        Decision const chunkDecision = chooseKernel(totalChunks, forceScalar, cfg.sharedInput);
        std::uint32_t const fuseHeight = chooseTreeFuseHeight(
            plan,
            chunksPerMsg,
            numMessages,
            dev,
            cfg);
        bool const useFusedTree = fuseHeight > 0u;
        std::uint32_t fuseJobs = 0u;
        std::uint32_t fuseLevelBaseId = 0u;
        std::uint32_t fuseGroupsPerMsg = 0u;
        bool fuseIsRoot = false;
        FrameShape fusedShape{1u, 1u};
        KernelStats fusedStats{};
        std::uint32_t fusedConcurrencyBytes = 4u;
        if(useFusedTree)
        {
            fuseGroupsPerMsg = chunksPerMsg >> fuseHeight;
            std::uint64_t const fuseJobs64
                = static_cast<std::uint64_t>(numMessages) * fuseGroupsPerMsg;
            if(fuseJobs64 > std::numeric_limits<std::uint32_t>::max())
                throw std::runtime_error("Fused tree job count exceeds 32-bit range");
            fuseJobs = static_cast<std::uint32_t>(fuseJobs64);
            fuseIsRoot = fuseHeight == plan.maxHeight;
            for(auto const& level : plan.levels)
            {
                if(level.height == fuseHeight)
                {
                    fuseLevelBaseId = level.baseId;
                    break;
                }
            }
            Decision const fd = chooseKernel(fuseJobs, forceScalar, false);
            fusedShape = fd.shape;
            fusedStats = fd.stats;
            fusedConcurrencyBytes = fd.concurrencyBytes;
        }

        PreparedLaunch<ExecType> prepared{
            makeFrame(chunkDecision.shape),
            chunkDecision.shape,
            chunkDecision.stats,
            totalChunks,
            chunksPerMsg,
            nodeCount,
            numMessages,
            msgSize,
            forceScalar,
            chunkDecision.concurrencyBytes,
            (chunksPerMsg == 1u) || ((msgSize % 1024ull) == 0ull),
            cfg.sharedInput,
            useFusedTree,
            makeFrame(fusedShape),
            fusedShape,
            fusedStats,
            fusedConcurrencyBytes,
            fuseHeight,
            fuseJobs,
            fuseLevelBaseId,
            fuseGroupsPerMsg,
            fuseIsRoot};
        for(auto const& level : plan.levels)
        {
            std::uint64_t const jobs64 = static_cast<std::uint64_t>(numMessages) * level.count;
            if(jobs64 > std::numeric_limits<std::uint32_t>::max())
                throw std::runtime_error("Tree merge level job count exceeds 32-bit range");
            std::uint32_t const jobs = static_cast<std::uint32_t>(jobs64);
            Decision const d = chooseKernel(jobs, forceScalar, false);
            prepared.levels.emplace_back(
                makeFrame(d.shape),
                level.height,
                jobs,
                level.count,
                level.offset,
                d.shape,
                d.stats,
                d.concurrencyBytes);
        }
        return prepared;
    }

    template<typename T_Fn>
    void dispatchConcurrency(std::uint32_t concurrencyBytes, T_Fn&& fn)
    {
        // Single dispatch table shared by all executors (host CPU and GPU APIs including oneAPI):
        // covers every supported --pack-budget byte budget (1, 2, 4, 8, 16 u32 elements).
        switch(concurrencyBytes)
        {
        case 4u: fn(std::integral_constant<std::uint32_t, 4u>{}); return;
        case 8u: fn(std::integral_constant<std::uint32_t, 8u>{}); return;
        case 16u: fn(std::integral_constant<std::uint32_t, 16u>{}); return;
        case 32u: fn(std::integral_constant<std::uint32_t, 32u>{}); return;
        case 64u: fn(std::integral_constant<std::uint32_t, 64u>{}); return;
        default: break;
        }
        throw std::runtime_error(
            "Unsupported SimdAlgo concurrency budget: " + std::to_string(concurrencyBytes));
    }

    template<typename T_Launch>
    bool sharedInputLaunchCompatible(T_Launch const& launch)
    {
        if(!launch.sharedInput)
            return true;
        if(!launch.chunkUniform)
            return false;
        std::uint32_t const width = launch.chunkStats.simdWidth;
        return width <= 1u || (launch.chunksPerMsg % width) == 0u;
    }

    template<typename T_Exec>
    void enqueueAll(
        auto const& queue,
        auto& input,
        auto& nodeOut,
        auto& hashOut,
        auto& planDev,
        PreparedLaunch<T_Exec> const& launch,
        std::uint64_t inputByteOffset)
    {
        using namespace alpaka;
        // Invariant guard before enqueueing: shared-input alias mapping requires uniform chunks
        // and a SIMD width that divides chunksPerMsg (or scalar W=1).
        if(!sharedInputLaunchCompatible(launch))
            throw std::runtime_error(
                "Internal error: incompatible shared-input launch (chunksPerMsg="
                + std::to_string(launch.chunksPerMsg) + ", W="
                + std::to_string(launch.chunkStats.simdWidth) + ")");
        bool const rootChunk = launch.chunksPerMsg == 1u;
        dispatchConcurrency(
            launch.chunkConcurrencyBytes,
            [&](auto budgetTag)
            {
                constexpr std::uint32_t concurrencyBytes = ALPAKA_TYPEOF(budgetTag)::value;
                auto enqueueChunk = [&](auto uniformTag)
                {
                    constexpr bool uniformKernel = ALPAKA_TYPEOF(uniformTag)::value;
                    queue.enqueue(
                        launch.chunkFrame,
                        KernelBundle{
                            blake3_bench::ChunkHashKernel<concurrencyBytes, uniformKernel>{},
                            input,
                            nodeOut,
                            hashOut,
                            inputByteOffset,
                            launch.totalChunks,
                            launch.chunksPerMsg,
                            launch.msgSize,
                            launch.nodeCount,
                            rootChunk,
                            static_cast<std::uint32_t>(launch.chunkStats.gridWorkers),
                            launch.sharedInput});
                };
                if(launch.chunkUniform)
                    enqueueChunk(std::true_type{});
                else
                    enqueueChunk(std::false_type{});
            });
        if(launch.useFusedTree)
        {
            dispatchConcurrency(
                launch.fusedConcurrencyBytes,
                [&](auto budgetTag)
                {
                    constexpr std::uint32_t concurrencyBytes = ALPAKA_TYPEOF(budgetTag)::value;
                    queue.enqueue(
                        launch.fusedFrame,
                        KernelBundle{
                            blake3_bench::SubtreeMergeKernel<concurrencyBytes>{},
                            nodeOut,
                            hashOut,
                            launch.fuseJobs,
                            launch.chunksPerMsg,
                            launch.nodeCount,
                            launch.fuseHeight,
                            launch.fuseLevelBaseId,
                            launch.fuseGroupsPerMsg,
                            launch.fuseIsRoot,
                            static_cast<std::uint32_t>(launch.fusedStats.gridWorkers)});
                });
        }
        for(auto const& level : launch.levels)
        {
            if(launch.useFusedTree && level.height <= launch.fuseHeight)
                continue;
            dispatchConcurrency(
                level.concurrencyBytes,
                [&](auto budgetTag)
                {
                    constexpr std::uint32_t concurrencyBytes = ALPAKA_TYPEOF(budgetTag)::value;
                    queue.enqueue(
                        level.frame,
                        KernelBundle{
                            blake3_bench::TreeMergeKernel<concurrencyBytes>{},
                            planDev,
                            nodeOut,
                            hashOut,
                            level.jobs,
                            level.opsInLevel,
                            level.planOffset,
                            launch.nodeCount,
                            static_cast<std::uint32_t>(level.stats.gridWorkers)});
                });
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

    bool wordsOverwritten(std::uint32_t const* words, std::size_t count)
    {
        for(std::size_t i = 0; i < count; ++i)
            if(words[i] == POISON_WORD)
                return false;
        return true;
    }

    bool runNegativeMutationSelfTest()
    {
        char const* expectedHex = blake3_bench::testVectors[0].hashHex32;
        std::array<std::uint32_t, 8u> words{};
        for(std::size_t i = 0; i < 8u; ++i)
        {
            std::uint32_t word = 0u;
            for(std::uint32_t b = 0u; b < 4u; ++b)
            {
                std::size_t const pos = (i * 4u + b) * 2u;
                int const hi = hexNibble(expectedHex[pos]);
                int const lo = hexNibble(expectedHex[pos + 1u]);
                if(hi < 0 || lo < 0)
                    return false;
                word |= static_cast<std::uint32_t>((hi << 4) | lo) << (8u * b);
            }
            words[i] = word;
        }
        if(!digestMatches(words.data(), expectedHex))
            return false;
        words[3] ^= 1u;
        if(digestMatches(words.data(), expectedHex))
            return false;
        words[3] ^= 1u;
        std::array<std::uint32_t, 8u> poisoned{};
        poisoned.fill(POISON_WORD);
        if(wordsOverwritten(poisoned.data(), poisoned.size()))
            return false;
        poisoned.fill(0u);
        if(!wordsOverwritten(poisoned.data(), poisoned.size()))
            return false;
        return digestMatches(words.data(), expectedHex);
    }

    bool runRotrParitySelfTest()
    {
        using namespace blake3_bench;
        using namespace alpaka;
        return blake3RotrParityCheckHost<Simd<std::uint32_t, 1u>>()
               && blake3RotrParityCheckHost<Simd<std::uint32_t, 2u>>()
               && blake3RotrParityCheckHost<Simd<std::uint32_t, 3u>>()
               && blake3RotrParityCheckHost<Simd<std::uint32_t, 4u>>()
               && blake3RotrParityCheckHost<Simd<std::uint32_t, 8u>>();
    }

    template<typename T_Impl>
    int dispatchQueue(auto& dev, Config const& cfg, auto timingPolicy, T_Impl&& impl)
    {
        using namespace alpaka;
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        constexpr bool cpuKind = std::same_as<KindType, alpaka::deviceKind::Cpu>
                                 || std::same_as<KindType, alpaka::deviceKind::NumaCpu>;
        if constexpr(cpuKind)
        {
            bool const useBlocking = cfg.queueMode == QueueMode::Blocking
                                     || (cfg.queueMode == QueueMode::Auto && CPU_AUTO_BLOCKING);
            if(useBlocking)
            {
                auto queue = dev.makeQueue(queueKind::blocking, timingPolicy);
                return impl(queue);
            }
            auto queue = dev.makeQueue(queueKind::nonBlocking, timingPolicy);
            return impl(queue);
        }
        else
        {
            if(cfg.queueMode == QueueMode::Blocking)
            {
                std::cerr << "Invalid --queue=blocking: blocking GPU queues are disabled in this benchmark; "
                             "use --queue=auto or --queue=nonblocking\n";
                return EXIT_FAILURE;
            }
            auto queue = dev.makeQueue(queueKind::nonBlocking, timingPolicy);
            return impl(queue);
        }
    }

    template<typename T_Queue>
    int runValidationImpl(
        auto& dev,
        auto const& exec,
        Config const& cfg,
        RunCounters& counters,
        T_Queue& queue)
    {
        using namespace alpaka;
        using namespace blake3_bench;
        using ApiType = ALPAKA_TYPEOF(dev.getApi());
        using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
        std::uint32_t const archWidth = std::max<std::uint32_t>(
            1u,
            getArchSimdWidth<std::uint32_t>(ApiType{}, KindType{}));
        if(cfg.validateSimdOnly && archWidth <= 1u)
        {
            std::cout << "  validation-simd: SKIP (W>1 unavailable for this backend, archWidth=1)\n";
            ++counters.validationSkipBackends;
            return EXIT_VALIDATION_SKIP;
        }
        std::uint32_t valMessages = std::max<std::uint32_t>(67u, archWidth + 1u);
        if((valMessages % 2u) == 0u)
            ++valMessages;

        std::uint64_t maxLen = 0ull;
        for(std::size_t i = 0; i < numTestVectors; ++i)
            maxLen = std::max<std::uint64_t>(maxLen, testVectors[i].inputLength);
        if(maxLen > std::numeric_limits<std::uint64_t>::max() - 1023ull)
            throw std::runtime_error("test vector length overflow");
        std::uint32_t const maxC = static_cast<std::uint32_t>((maxLen + 1023ull) / 1024ull);
        if(maxC > (std::numeric_limits<std::uint32_t>::max() / valMessages))
            throw std::runtime_error("validation buffer sizes overflow");
        std::uint32_t const maxTotalChunks = valMessages * maxC;
        std::uint64_t const maxInputBytes64 = 1ull + static_cast<std::uint64_t>(maxTotalChunks) * 1024ull + 64ull;
        std::uint64_t const maxNodeWords64
            = static_cast<std::uint64_t>(valMessages) * (2ull * maxC - 1ull) * 8ull;
        std::uint64_t const maxHashWords64 = static_cast<std::uint64_t>(valMessages) * 8ull;
        std::uint64_t const maxPlanWords64 = std::max<std::uint64_t>(4ull, 4ull * (maxC - 1ull));
        std::size_t const maxInputBytes = static_cast<std::size_t>(maxInputBytes64);
        std::size_t const maxNodeWords = static_cast<std::size_t>(maxNodeWords64);
        std::size_t const maxHashWords = static_cast<std::size_t>(maxHashWords64);
        std::size_t const maxPlanWords = static_cast<std::size_t>(maxPlanWords64);

        auto dInput = onHost::alloc<std::uint8_t>(dev, maxInputBytes);
        auto hInput = onHost::allocHost<std::uint8_t>(maxInputBytes);
        auto dNode = onHost::alloc<std::uint32_t>(dev, maxNodeWords);
        auto dHash = onHost::alloc<std::uint32_t>(dev, maxHashWords);
        auto hHash = onHost::allocHost<std::uint32_t>(maxHashWords);
        auto hNode = onHost::allocHost<std::uint32_t>(maxNodeWords);
        auto dPlan = onHost::alloc<std::uint32_t>(dev, maxPlanWords);
        auto hPlan = onHost::allocHost<std::uint32_t>(maxPlanWords);

        std::uint8_t* hInPtr = hInput.data();
        std::uint32_t* hHashPtr = hHash.data();
        std::uint32_t* hNodePtr = hNode.data();
        std::uint32_t* hPlanPtr = hPlan.data();

        std::uint32_t failures = 0u;
        std::uint32_t cases = 0u;
        std::uint64_t autoSimdJobsTotal = 0ull;
        std::uint64_t autoScalarJobsTotal = 0ull;
        std::uint64_t autoPackedLaunches = 0ull;
        std::uint64_t autoExpectedPackedLaunches = 0ull;
        std::uint32_t autoMaxSimdWidth = 0u;

        if(!runNegativeMutationSelfTest())
        {
            ++failures;
            std::cerr << "MISMATCH negative mutation/poison self-test failed\n";
        }
        if(!runRotrParitySelfTest())
        {
            ++failures;
            std::cerr << "MISMATCH rotate bitCast vs shift parity self-test failed\n";
        }

        auto const* const vectors = testVectors;
        for(std::size_t vi = 0; vi < numTestVectors; ++vi)
        {
            std::uint64_t const len = vectors[vi].inputLength;
            char const* const expectedHex = vectors[vi].hashHex32;
            std::uint32_t const chunksPerMsg
                = len == 0ull ? 1u : static_cast<std::uint32_t>((len + 1023ull) / 1024ull);
            TreePlanHost const plan = buildTreePlan(chunksPerMsg);
            std::uint32_t const nodeCount = plan.nodeCount;
            std::uint32_t const totalChunks = valMessages * chunksPerMsg;

            if(!plan.data.empty())
            {
                for(std::size_t i = 0; i < plan.data.size(); ++i)
                    hPlanPtr[i] = plan.data[i];
                onHost::memcpy(queue, dPlan, hPlan, static_cast<std::size_t>(plan.data.size()));
            }

            PreparedLaunch<std::decay_t<decltype(exec)>> const autoLaunch = prepareLaunch(
                dev,
                exec,
                plan,
                totalChunks,
                chunksPerMsg,
                len,
                nodeCount,
                valMessages,
                cfg.forceScalar,
                cfg,
                true);
            PreparedLaunch<std::decay_t<decltype(exec)>> const scalarLaunch = prepareLaunch(
                dev,
                exec,
                plan,
                totalChunks,
                chunksPerMsg,
                len,
                nodeCount,
                valMessages,
                true,
                cfg,
                true);

            auto addStats = [](KernelStats const& st, std::uint64_t& simdOut, std::uint64_t& scalarOut)
            {
                simdOut += st.simdJobs;
                scalarOut += st.scalarJobs;
            };
            std::uint64_t autoChunkSimd = autoLaunch.chunkStats.simdJobs;
            std::uint64_t autoChunkScalar = autoLaunch.chunkStats.scalarJobs;
            std::uint64_t autoLevelSimd = 0ull;
            std::uint64_t autoLevelScalar = 0ull;
            for(auto const& level : autoLaunch.levels)
            {
                if(autoLaunch.useFusedTree && level.height <= autoLaunch.fuseHeight)
                    continue;
                addStats(level.stats, autoLevelSimd, autoLevelScalar);
            }
            std::uint64_t autoFusedSimd = autoLaunch.useFusedTree ? autoLaunch.fusedStats.simdJobs : 0ull;
            std::uint64_t autoFusedScalar = autoLaunch.useFusedTree ? autoLaunch.fusedStats.scalarJobs : 0ull;
            autoSimdJobsTotal += autoChunkSimd + autoLevelSimd + autoFusedSimd;
            autoScalarJobsTotal += autoChunkScalar + autoLevelScalar + autoFusedScalar;
            autoMaxSimdWidth = std::max(autoMaxSimdWidth, autoLaunch.chunkStats.simdWidth);
            if(autoLaunch.useFusedTree)
                autoMaxSimdWidth = std::max(autoMaxSimdWidth, autoLaunch.fusedStats.simdWidth);
            for(auto const& level : autoLaunch.levels)
            {
                if(autoLaunch.useFusedTree && level.height <= autoLaunch.fuseHeight)
                    continue;
                autoMaxSimdWidth = std::max(autoMaxSimdWidth, level.stats.simdWidth);
            }

            // Verify that an expected width>1 SIMD path actually executes the packed loop.
            bool const expectPackedPath
                = archWidth > 1u && cfg.packBudgetOverride != 1u && !cfg.forceScalar;
            if(expectPackedPath)
            {
                auto checkExpectedPack = [&](char const* name, KernelStats const& st, std::uint64_t jobs)
                {
                    ++autoExpectedPackedLaunches;
                    if(st.simdWidth > 1u && st.simdPackLoopRan && st.simdJobs > 0ull)
                    {
                        ++autoPackedLaunches;
                        return;
                    }
                    ++failures;
                    std::cerr << "FAIL SIMD pack loop not executed for " << name << " length=" << len
                              << " jobs=" << jobs << " W=" << st.simdWidth
                              << " gridWorkers=" << st.gridWorkers << " simdJobs=" << st.simdJobs
                              << " scalarJobs=" << st.scalarJobs << "\n";
                };
                checkExpectedPack("chunk", autoLaunch.chunkStats, totalChunks);
                if(autoLaunch.useFusedTree)
                    checkExpectedPack("fused-tree", autoLaunch.fusedStats, autoLaunch.fuseJobs);
                for(std::size_t li = 0; li < autoLaunch.levels.size(); ++li)
                {
                    if(autoLaunch.useFusedTree && autoLaunch.levels[li].height <= autoLaunch.fuseHeight)
                        continue;
                    std::string const name = "tree-level-" + std::to_string(li);
                    checkExpectedPack(name.c_str(), autoLaunch.levels[li].stats, autoLaunch.levels[li].jobs);
                }
            }

            std::cout << "  len=" << len << " chunks=" << chunksPerMsg << " auto[chunk simd="
                      << autoChunkSimd << " rem=" << autoChunkScalar << "; fused simd=" << autoFusedSimd
                      << " rem=" << autoFusedScalar << "; levels simd=" << autoLevelSimd << " rem="
                      << autoLevelScalar << "] scalar-path jobs="
                      << (scalarLaunch.chunkStats.scalarJobs) << "\n";

            // Build expected node-slot mask: when fused tree merging skips the lower levels, their
            // intermediate node slots intentionally remain untouched (poison).
            std::vector<bool> expectedNode(nodeCount, false);
            if(chunksPerMsg > 1u)
            {
                for(std::uint32_t leaf = 0u; leaf < chunksPerMsg; ++leaf)
                    expectedNode[leaf] = true;
                for(auto const& level : plan.levels)
                {
                    if(autoLaunch.useFusedTree && level.height < autoLaunch.fuseHeight)
                        continue;
                    for(std::uint32_t n = 0u; n < level.count; ++n)
                        expectedNode[level.baseId + n] = true;
                }
            }

            for(std::uint32_t offset : {0u, 1u})
            {
                std::uint32_t const usedBytes = offset + totalChunks * 1024u;
                for(std::uint32_t m = 0; m < valMessages; ++m)
                {
                    std::uint32_t const base = offset + m * chunksPerMsg * 1024u;
                    std::uint32_t const chunkBytes = chunksPerMsg * 1024u;
                    for(std::uint32_t j = 0; j < chunkBytes; ++j)
                    {
                        std::uint8_t value;
                        if(j < len)
                        {
                            if(m == 0u)
                                value = static_cast<std::uint8_t>(j % 251u);
                            else if(j == 0u)
                                value = static_cast<std::uint8_t>(m & 0xFFu);
                            else
                                value = static_cast<std::uint8_t>(
                                    (static_cast<std::uint32_t>(j) * 31u
                                     + static_cast<std::uint32_t>(m) * 17u + 1u)
                                    & 0xFFu);
                        }
                        else
                        {
                            // Vary tail padding per message; the kernel must not hash it.
                            value = static_cast<std::uint8_t>(
                                (0xA5u + static_cast<std::uint32_t>(m) * 13u
                                 + static_cast<std::uint32_t>(j & 0xFFu))
                                & 0xFFu);
                        }
                        hInPtr[base + j] = value;
                    }
                }
                onHost::memcpy(queue, dInput, hInput, static_cast<std::size_t>(usedBytes));
                onHost::wait(queue);

                std::vector<std::uint32_t> autoHashes(static_cast<std::size_t>(valMessages) * 8u, 0u);
                bool haveAuto = false;

                std::uint32_t const modeCount
                    = cfg.validateSimdOnly ? 1u : (cfg.forceScalar ? 1u : 2u);
                for(std::uint32_t modeIdx = 0u; modeIdx < modeCount; ++modeIdx)
                {
                    bool const forceScalar = modeIdx == 1u;
                    ++cases;
                    std::size_t const usedHashWords = static_cast<std::size_t>(valMessages) * 8u;
                    std::size_t const usedNodeWords
                        = chunksPerMsg > 1u
                              ? static_cast<std::size_t>(valMessages) * nodeCount * 8u
                              : 0u;

                    // Poison output buffers before every launch and require every expected word to
                    // be overwritten by the kernels.
                    std::fill(hHashPtr, hHashPtr + usedHashWords, POISON_WORD);
                    if(usedNodeWords > 0u)
                        std::fill(hNodePtr, hNodePtr + usedNodeWords, POISON_WORD);
                    onHost::memcpy(queue, dHash, hHash, usedHashWords);
                    if(usedNodeWords > 0u)
                        onHost::memcpy(queue, dNode, hNode, usedNodeWords);
                    onHost::wait(queue);

                    auto const& launch = forceScalar ? scalarLaunch : autoLaunch;
                    enqueueAll(queue, dInput, dNode, dHash, dPlan, launch, offset);
                    onHost::memcpy(queue, hHash, dHash, usedHashWords);
                    if(usedNodeWords > 0u)
                        onHost::memcpy(queue, hNode, dNode, usedNodeWords);
                    onHost::wait(queue);

                    bool ok = true;
                    if(!wordsOverwritten(hHashPtr, usedHashWords))
                    {
                        ok = false;
                        if(failures < 12u)
                            std::cerr << "FAIL unwritten hash word (poison sentinel) length=" << len
                                      << " offset=" << offset
                                      << " forceScalar=" << (forceScalar ? "yes" : "no") << "\n";
                    }
                    if(usedNodeWords > 0u)
                    {
                        bool nodesOk = true;
                        for(std::uint32_t m = 0u; m < valMessages && nodesOk; ++m)
                        {
                            for(std::uint32_t node = 0u; node < nodeCount && nodesOk; ++node)
                            {
                                if(!expectedNode[node])
                                    continue;
                                std::size_t const base
                                    = (static_cast<std::size_t>(m) * nodeCount + node) * 8u;
                                for(std::uint32_t k = 0u; k < 8u; ++k)
                                {
                                    if(hNodePtr[base + k] == POISON_WORD)
                                    {
                                        nodesOk = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if(!nodesOk)
                        {
                            ok = false;
                            if(failures < 12u)
                                std::cerr << "FAIL unwritten node word (poison sentinel) length=" << len
                                          << " offset=" << offset
                                          << " forceScalar=" << (forceScalar ? "yes" : "no") << "\n";
                        }
                    }
                    if(!digestMatches(hHashPtr, expectedHex))
                    {
                        ok = false;
                        if(failures < 12u)
                        {
                            std::cerr << "MISMATCH length=" << len << " offset=" << offset
                                      << " forceScalar=" << (forceScalar ? "yes" : "no") << "\n  expected="
                                      << expectedHex << "\n  got=";
                            for(std::uint32_t i = 0; i < 8u; ++i)
                                std::cerr << std::hex << std::setw(8) << std::setfill('0') << hHashPtr[i];
                            std::cerr << std::dec << "\n";
                        }
                    }
                    if(len > 0u && valMessages > 1u)
                    {
                        bool allDistinct = true;
                        std::uint32_t dupA = 0u;
                        std::uint32_t dupB = 0u;
                        for(std::uint32_t m = 1u; m < valMessages && allDistinct; ++m)
                        {
                            for(std::uint32_t p = 0u; p < m; ++p)
                            {
                                bool same = true;
                                for(std::uint32_t i = 0u; i < 8u; ++i)
                                {
                                    if(hHashPtr[static_cast<std::size_t>(m) * 8u + i]
                                       != hHashPtr[static_cast<std::size_t>(p) * 8u + i])
                                    {
                                        same = false;
                                        break;
                                    }
                                }
                                if(same)
                                {
                                    allDistinct = false;
                                    dupA = p;
                                    dupB = m;
                                    break;
                                }
                            }
                        }
                        if(!allDistinct)
                        {
                            ok = false;
                            if(failures < 12u)
                                std::cerr << "FAIL distinct messages produced identical digest length=" << len
                                          << " offset=" << offset << " pair=" << dupA << "," << dupB << "\n";
                        }
                    }

                    if(!forceScalar)
                    {
                        std::copy(hHashPtr, hHashPtr + usedHashWords, autoHashes.begin());
                        haveAuto = true;
                    }
                    else
                    {
                        if(!haveAuto)
                            ok = false;
                        else
                        {
                            for(std::size_t i = 0; i < usedHashWords; ++i)
                            {
                                if(hHashPtr[i] != autoHashes[i])
                                {
                                    ok = false;
                                    if(failures < 12u)
                                        std::cerr << "FAIL auto vs force-scalar mismatch length=" << len
                                                  << " offset=" << offset << " word=" << i << "\n";
                                    break;
                                }
                            }
                        }
                    }
                    if(!ok)
                        ++failures;
                }
            }
        }

        counters.validationCases += cases;
        counters.validationFailures += failures;
        std::cout << "  validation SIMD stats: packedLaunchCount=" << autoPackedLaunches << "/"
                  << autoExpectedPackedLaunches << ", packedJobs=" << autoSimdJobsTotal
                  << ", scalarRemainderJobs=" << autoScalarJobsTotal << "\n";
        std::string autoModeLabel;
        if(autoSimdJobsTotal > 0ull)
        {
            autoModeLabel = "simd-packed(W=" + std::to_string(autoMaxSimdWidth) + ")";
            if(autoScalarJobsTotal > 0ull)
                autoModeLabel += "+scalar-remainder";
        }
        else
            autoModeLabel = "scalar-only";
        std::string const vectorModeLabel
            = cfg.validateSimdOnly
                  ? "simd-only[" + autoModeLabel + "]"
                  : (cfg.forceScalar ? "scalar-only" : "{auto[" + autoModeLabel + "],scalar}");
        std::cout << "  validation: " << (cases - std::min(cases, failures)) << "/" << cases
                  << " cases passed (" << numTestVectors
                  << " vector lengths x {aligned,unaligned} x " << vectorModeLabel << ", "
                  << valMessages << " messages each)\n";
        return failures == 0u ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    int runValidation(
        auto& dev,
        auto const& exec,
        Config const& cfg,
        RunCounters& counters)
    {
        using namespace alpaka;
        return dispatchQueue(
            dev,
            cfg,
            timing::disabled,
            [&](auto& queue) { return runValidationImpl(dev, exec, cfg, counters, queue); });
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

    char const* findEmbeddedDigest(std::uint64_t messageSize)
    {
        for(std::size_t i = 0; i < blake3_bench::numTestVectors; ++i)
            if(blake3_bench::testVectors[i].inputLength == messageSize)
                return blake3_bench::testVectors[i].hashHex32;
        return nullptr;
    }

    std::string modeLabelFor(KernelStats const& st, bool forceScalarRequested)
    {
        if(forceScalarRequested)
            return "SCALAR (forced W=1)";
        if(st.simdWidth > 1u && st.simdJobs > 0ull && st.scalarJobs == 0ull)
            return "SIMD-PACK (W=" + std::to_string(st.simdWidth)
                   + (st.packsPerCall > 1u ? "x" + std::to_string(st.packsPerCall) + " packs" : "")
                   + ")";
        if(st.simdWidth > 1u && st.simdJobs > 0ull)
            return "MIXED SIMD-PACK+REMAINDER (W=" + std::to_string(st.simdWidth) + ")";
        if(st.simdWidth > 1u)
            return "SCALAR-REMAINDER (packed loop skipped, W=" + std::to_string(st.simdWidth) + ")";
        return "SCALAR-W1 (configured/occupancy grid, W=1)";
    }

    template<typename T_Launch>
    std::string describeMode(T_Launch const& launch)
    {
        return modeLabelFor(launch.chunkStats, launch.forceScalarRequested);
    }

    template<typename T_Launch>
    std::string describeFullMode(T_Launch const& launch)
    {
        std::string result = "chunk: " + describeMode(launch);
        if(launch.useFusedTree)
            result += ", fused-tree: " + modeLabelFor(launch.fusedStats, launch.forceScalarRequested);
        // Aggregate every remaining unfused tree level so the reported execution mode covers
        // all launched tree kernels, not only the chunk/fused ones.
        std::vector<std::pair<std::string, std::uint32_t>> treeModes;
        for(auto const& level : launch.levels)
        {
            if(launch.useFusedTree && level.height <= launch.fuseHeight)
                continue;
            std::string label = modeLabelFor(level.stats, launch.forceScalarRequested);
            bool merged = false;
            for(auto& entry : treeModes)
            {
                if(entry.first == label)
                {
                    ++entry.second;
                    merged = true;
                    break;
                }
            }
            if(!merged)
                treeModes.emplace_back(std::move(label), 1u);
        }
        for(auto const& entry : treeModes)
        {
            result += ", tree-levels: " + entry.first;
            if(entry.second > 1u)
                result += " (" + std::to_string(entry.second) + " levels)";
        }
        return result;
    }

    template<typename T_Launch>
    void printLaunchStats(T_Launch const& launch, bool verboseLevels)
    {
        auto printStats = [](char const* name, KernelStats const& st, std::uint64_t jobs)
        {
            std::cout << "    " << name << ": jobs=" << jobs << " W=" << st.simdWidth
                      << " packs/call=" << st.packsPerCall << " gridWorkers=" << st.gridWorkers
                      << " simdJobs=" << st.simdJobs << " scalarJobs=" << st.scalarJobs
                      << " simdPackLoop=" << (st.simdPackLoopRan ? "yes" : "no") << "\n";
        };
        printStats("chunk", launch.chunkStats, launch.totalChunks);
        if(launch.useFusedTree)
        {
            printStats("fused-tree", launch.fusedStats, launch.fuseJobs);
            if(verboseLevels)
            {
                std::cout << "    fusedTreeFrameSpec: " << launch.fusedFrame << " height="
                          << launch.fuseHeight << " root=" << (launch.fuseIsRoot ? "yes" : "no")
                          << "\n";
            }
        }
        if(verboseLevels)
        {
            for(std::size_t i = 0; i < launch.levels.size(); ++i)
            {
                if(launch.useFusedTree && launch.levels[i].height <= launch.fuseHeight)
                    continue;
                std::string const name = "level" + std::to_string(i);
                printStats(name.c_str(), launch.levels[i].stats, launch.levels[i].jobs);
            }
        }
    }

    void fillDeterministicMessage(std::uint8_t* dst, std::uint64_t size)
    {
        constexpr std::size_t patternPeriod = 251u;
        constexpr std::size_t patternChunkSize = patternPeriod * 4096u;
        static std::vector<std::uint8_t> const pattern = []()
        {
            std::vector<std::uint8_t> p(patternChunkSize);
            for(std::size_t i = 0u; i < p.size(); ++i)
                p[i] = static_cast<std::uint8_t>(i % patternPeriod);
            return p;
        }();
        std::uint64_t offset = 0ull;
        while(offset < size)
        {
            std::size_t const n = static_cast<std::size_t>(
                std::min<std::uint64_t>(patternChunkSize, size - offset));
            std::memcpy(dst + offset, pattern.data(), n);
            offset += n;
        }
    }

    template<typename T_Queue>
    int runBenchmarkImpl(
        auto& dev,
        auto const& exec,
        Config const& cfg,
        RunCounters& counters,
        T_Queue& queue)
    {
        using namespace alpaka;
        using namespace blake3_bench;
        using ExecType = std::decay_t<decltype(exec)>;

        SizeInfo sizeInfo;
        std::string sizeErr;
        if(!computeSizeInfo(cfg, sizeInfo, sizeErr))
        {
            std::cerr << "Invalid workload configuration: " << sizeErr << "\n";
            return EXIT_FAILURE;
        }
        std::uint32_t const chunksPerMsg = sizeInfo.chunksPerMsg;
        std::uint32_t const nodeCount = sizeInfo.nodeCount;
        std::uint32_t const totalChunks = sizeInfo.totalChunks;
        std::size_t const inputBytes = sizeInfo.inputBytes;
        std::size_t const nodeWords = sizeInfo.nodeWords;
        std::size_t const hashWords = sizeInfo.hashWords;
        std::size_t const planWords = std::max<std::size_t>(4u, sizeInfo.planWords);
        TreePlanHost const plan = buildTreePlan(chunksPerMsg);

        auto dInput = onHost::alloc<std::uint8_t>(dev, inputBytes);
        auto hInput = onHost::allocHost<std::uint8_t>(inputBytes);
        auto dNode = onHost::alloc<std::uint32_t>(dev, nodeWords);
        auto dHash = onHost::alloc<std::uint32_t>(dev, hashWords);
        auto hHash = onHost::allocHost<std::uint32_t>(hashWords);
        auto dPlan = onHost::alloc<std::uint32_t>(dev, planWords);
        auto hPlan = onHost::allocHost<std::uint32_t>(planWords);

        std::uint8_t* hInPtr = hInput.data();
        // Fill entire input (including inter-message padding) deterministically before writing data.
        std::fill(hInPtr, hInPtr + inputBytes, static_cast<std::uint8_t>(0x5Au));
        std::uint32_t const distinctInputMessages = cfg.sharedInput ? 1u : cfg.numMessages;
        for(std::uint32_t m = 0; m < distinctInputMessages; ++m)
        {
            std::uint64_t const msgBase = static_cast<std::uint64_t>(m) * chunksPerMsg * 1024ull;
            fillDeterministicMessage(hInPtr + msgBase, cfg.messageSize);
        }
        std::uint32_t* hPlanPtr = hPlan.data();
        for(std::size_t i = 0; i < plan.data.size(); ++i)
            hPlanPtr[i] = plan.data[i];
        if(!plan.data.empty())
            onHost::memcpy(queue, dPlan, hPlan, static_cast<std::size_t>(plan.data.size()));
        onHost::memcpy(queue, dInput, hInput, inputBytes);
        onHost::wait(queue);

        PreparedLaunch<ExecType> const primary = prepareLaunch(
            dev,
            exec,
            plan,
            totalChunks,
            chunksPerMsg,
            cfg.messageSize,
            nodeCount,
            cfg.numMessages,
            cfg.forceScalar,
            cfg,
            cfg.preferPacked);

        if(cfg.sharedInput && !sharedInputLaunchCompatible(primary))
        {
            // Alias mapping reads one shared message buffer. Uniform chunks are required for the
            // uniform kernel, and packed SIMD lanes require chunksPerMsg to be divisible by the
            // selected SIMD width (not merely the architecture width).
            std::uint32_t const selectedWidth = primary.chunkStats.simdWidth;
            std::cout << "  --shared-input requires uniform chunks and, for selected W="
                      << selectedWidth << ", chunksPerMsg divisible by SIMD width\n";
            return EXIT_FAILURE;
        }

        std::cout << "  messageSize=" << cfg.messageSize << " bytes, numMessages=" << cfg.numMessages
                  << ", logicalBytes=" << sizeInfo.logicalBytes << "\n"
                  << "  input mode: "
                  << (cfg.sharedInput ? "shared-input (all logical messages read one message buffer)"
                                      : "distinct-messages")
                  << "\n"
                  << "  chunksPerMsg=" << chunksPerMsg << ", totalChunkJobs=" << totalChunks
                  << ", treeLevels=" << plan.levels.size() << "\n"
                  << "  execution mode: " << describeFullMode(primary) << "\n"
                  << "  chunkFrameSpec: " << primary.chunkFrame << "\n";
        printLaunchStats(primary, true);
        std::cout << "  queue: " << queue.getQueueKind().getName() << " (timing="
                  << queue.getTiming().getName() << ")\n";
        if(cfg.sharedInput)
        {
            std::cout << "  note: shared-input physical input buffer=" << inputBytes
                      << " bytes (one message), throughput uses logicalBytes=" << sizeInfo.logicalBytes
                      << "; end-to-end transfer covers only the shared buffer, not "
                      << cfg.numMessages << " message copies\n";
        }

        auto launch = [&]()
        {
            enqueueAll(queue, dInput, dNode, dHash, dPlan, primary, 0ull);
        };

        for(std::uint32_t i = 0; i < cfg.warmup; ++i)
        {
            launch();
            onHost::wait(queue);
        }

        using Clock = std::chrono::steady_clock;
        std::vector<double> kernelTimes;
        kernelTimes.reserve(cfg.runs);
        auto startEvent = dev.makeEvent(timing::enabled);
        auto endEvent = dev.makeEvent(timing::enabled);
        for(std::uint32_t i = 0; i < cfg.runs; ++i)
        {
            queue.enqueue(startEvent);
            launch();
            queue.enqueue(endEvent);
            std::chrono::duration<double> const elapsed = onHost::getElapsedTime(startEvent, endEvent);
            kernelTimes.push_back(elapsed.count());
        }

        // End-to-end includes H2D input transfer and D2H hash output transfer.
        for(std::uint32_t i = 0; i < cfg.warmup; ++i)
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
        double const kGbps = ks.median > 0.0
                                 ? (static_cast<double>(sizeInfo.logicalBytes) / ks.median) * 1e-9
                                 : 0.0;
        double const eGbps = es.median > 0.0
                                 ? (static_cast<double>(sizeInfo.logicalBytes) / es.median) * 1e-9
                                 : 0.0;
        std::string const modeLabel = describeFullMode(primary);

        std::cout << std::setprecision(6);
        std::cout << "  kernel-only [" << modeLabel << "]: median=" << ks.median * 1e3
                  << " ms, 95%CI=+/-" << ks.ci95 * 1e3 << " ms, mean=" << ks.mean * 1e3
                  << " ms, throughput=" << kGbps << " GB/s\n";
        std::cout << "  end-to-end  [" << modeLabel << "]: median=" << es.median * 1e3
                  << " ms, 95%CI=+/-" << es.ci95 * 1e3 << " ms, mean=" << es.mean * 1e3
                  << " ms, throughput=" << eGbps << " GB/s\n";

        bool const shortRun = sizeInfo.logicalBytes <= SHORT_RUN_VERIFY_LIMIT;
        bool const verifyRequested = cfg.verifyMode == 1 || (cfg.verifyMode == -1 && shortRun);
        if(verifyRequested)
        {
            bool ok = true;
            std::uint32_t* hHashPtr = hHash.data();
            if(char const* expectedHex = findEmbeddedDigest(cfg.messageSize))
            {
                for(std::uint32_t m = 0; m < cfg.numMessages; ++m)
                {
                    if(!digestMatches(hHashPtr + static_cast<std::size_t>(m) * 8u, expectedHex))
                    {
                        ok = false;
                        break;
                    }
                }
                std::cout << "  verification [" << modeLabel << "]: "
                          << (ok ? "PASS" : "FAIL") << " message0.." << (cfg.numMessages - 1u)
                          << " against embedded digest for length " << cfg.messageSize << "\n";
            }
            else
            {
                std::vector<std::uint32_t> baseline(
                    hHashPtr,
                    hHashPtr + static_cast<std::size_t>(cfg.numMessages) * 8u);
                auto hasWideSimd = [](auto const& lch)
                {
                    if(lch.chunkStats.simdWidth > 1u)
                        return true;
                    if(lch.useFusedTree && lch.fusedStats.simdWidth > 1u)
                        return true;
                    for(auto const& level : lch.levels)
                    {
                        if(lch.useFusedTree && level.height <= lch.fuseHeight)
                            continue;
                        if(level.stats.simdWidth > 1u)
                            return true;
                    }
                    return false;
                };
                using ApiType = ALPAKA_TYPEOF(dev.getApi());
                using KindType = ALPAKA_TYPEOF(dev.getDeviceKind());
                std::uint32_t const archWidth = std::max<std::uint32_t>(
                    1u,
                    getArchSimdWidth<std::uint32_t>(ApiType{}, KindType{}));
                Config oppositeCfg = cfg;
                bool oppositeForceScalar = false;
                bool oppositePreferPacked = false;
                if(archWidth > 1u && !hasWideSimd(primary))
                {
                    // Primary ran scalar W=1 (e.g. GPU default or explicit scalar): compare against
                    // the packed W>1 path using an auto/packed budget.
                    oppositeCfg.packBudgetOverride = 0u;
                    oppositeForceScalar = false;
                    oppositePreferPacked = true;
                }
                else
                {
                    // Primary already used W>1 (or hardware lacks W>1): compare against scalar W=1.
                    oppositeForceScalar = !cfg.forceScalar;
                    oppositePreferPacked = false;
                }
                PreparedLaunch<ExecType> const opposite = prepareLaunch(
                    dev,
                    exec,
                    plan,
                    totalChunks,
                    chunksPerMsg,
                    cfg.messageSize,
                    nodeCount,
                    cfg.numMessages,
                    oppositeForceScalar,
                    oppositeCfg,
                    oppositePreferPacked);
                std::string const oppositeMode = describeFullMode(opposite);
                if(oppositeMode == modeLabel)
                {
                    if(cfg.sharedInput)
                    {
                        std::cout << "  verification [" << modeLabel << "]: SKIP (shared-input "
                                  << "chunksPerMsg=" << chunksPerMsg
                                  << " has no alternate compatible mode; opposite launch declined)\n";
                    }
                    else
                    {
                        ok = false;
                        std::cerr << "FAIL verification opposite launch has identical mode (" << modeLabel
                                  << "); dispatch was not differentiated\n";
                    }
                }
                else if(!sharedInputLaunchCompatible(opposite))
                {
                    ok = false;
                    std::cerr << "FAIL verification opposite shared-input launch is incompatible "
                              << "(chunksPerMsg=" << chunksPerMsg << ", W="
                              << opposite.chunkStats.simdWidth << ")\n";
                }
                else
                {
                    enqueueAll(queue, dInput, dNode, dHash, dPlan, opposite, 0ull);
                    onHost::memcpy(queue, hHash, dHash, hashWords);
                    onHost::wait(queue);
                    for(std::size_t i = 0; i < baseline.size(); ++i)
                    {
                        if(hHashPtr[i] != baseline[i])
                        {
                            ok = false;
                            break;
                        }
                    }
                    std::cout << "  verification [" << modeLabel << "]: "
                              << (ok ? "PASS" : "FAIL") << " primary vs opposite [" << oppositeMode
                              << "] hashes match for " << cfg.numMessages << " messages\n";
                }
            }
            if(!ok)
                return EXIT_FAILURE;
        }
        else
        {
            std::cout << "  verification: skipped (use --verify to enable for large runs)\n";
        }
        return EXIT_SUCCESS;
    }

    int runBenchmark(
        auto& dev,
        auto const& exec,
        Config const& cfg,
        RunCounters& counters)
    {
        using namespace alpaka;
        return dispatchQueue(
            dev,
            cfg,
            timing::enabled,
            [&](auto& queue) { return runBenchmarkImpl(dev, exec, cfg, counters, queue); });
    }

    int runExample(
        auto const& deviceSpec,
        auto const& exec,
        Config const& cfg,
        RunCounters& counters)
    {
        using namespace alpaka;
        auto devSelector = onHost::makeDeviceSelector(deviceSpec);
        if(!devSelector.isAvailable())
            return EXIT_SUCCESS;
        onHost::Device dev = devSelector.makeDevice(0);
        ++counters.backendsExecuted;
        std::cout << "\n== blake3_alpaka: " << deviceSpec.getApi().getName() << " "
                  << deviceSpec.getDeviceKind().getName() << " / " << onHost::demangledName(exec) << " ==\n";
        std::cout << "  device: " << dev.getName() << "\n";
        if(cfg.validateOnly)
            return runValidation(dev, exec, cfg, counters);
        return runBenchmark(dev, exec, cfg, counters);
    }
} // namespace

auto main(int argc, char** argv) -> int
{
    using namespace alpaka;

    Config cfg;
    if(!parseArgs(argc, argv, cfg))
        return EXIT_FAILURE;

    std::string const backendLabel = cfg.requireBackend;
    auto const backends = onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors);
    std::vector<std::string> skippedBackends;
    std::vector<std::string> executedBackends;
    RunCounters counters;
    int result = EXIT_SUCCESS;

    std::apply(
        [&](auto const&... backend)
        {
            auto handleBackend = [&](auto const& b)
            {
                auto const deviceSpec = onHost::makeDeviceSpec(b);
                auto const& exec = getExecutor(b);
                std::string const label = std::string(deviceSpec.getApi().getName()) + "/"
                                          + deviceSpec.getDeviceKind().getName() + "/"
                                          + onHost::demangledName(exec);
                auto devSelector = onHost::makeDeviceSelector(deviceSpec);
                if(!devSelector.isAvailable())
                {
                    skippedBackends.push_back(label);
                    return;
                }
                if(!cfg.backendFilter.empty() && label.find(cfg.backendFilter) == std::string::npos)
                {
                    skippedBackends.push_back(label);
                    return;
                }
                executedBackends.push_back(label);
                int const rc = runExample(deviceSpec, exec, cfg, counters);
                if(rc != EXIT_SUCCESS && rc != EXIT_VALIDATION_SKIP)
                    result = EXIT_FAILURE;
            };
            (handleBackend(backend), ...);
        },
        backends);

    if(skippedBackends.empty())
        std::cout << "\nSkipped backends: none\n";
    else
    {
        std::cout << "\nSkipped backends (" << skippedBackends.size() << "):";
        for(auto const& label : skippedBackends)
            std::cout << " " << label;
        std::cout << "\n";
    }
    std::cout << "Executed backends (" << executedBackends.size() << "):";
    for(auto const& label : executedBackends)
        std::cout << " " << label;
    std::cout << "\n";

    if(cfg.validateOnly && counters.validationCases == 0u)
    {
        if(result == EXIT_SUCCESS && counters.validationSkipBackends > 0u)
            result = EXIT_VALIDATION_SKIP;
        else
        {
            std::cerr << "Error: validation ran zero cases (no validation-capable backend executed)\n";
            result = EXIT_FAILURE;
        }
    }
    if(!backendLabel.empty())
    {
        bool found = false;
        for(auto const& label : executedBackends)
            if(label.find(backendLabel) != std::string::npos)
                found = true;
        if(!found)
        {
            std::cerr << "Error: required backend '" << backendLabel << "' did not execute\n";
            result = EXIT_FAILURE;
        }
    }
    return result;
}
