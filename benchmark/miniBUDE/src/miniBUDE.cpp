// SPDX-License-Identifier: Apache-2.0
//
// Derived from the user-provided alpaka port of miniBUDE and from
// UoB-HPC/miniBUDE (https://github.com/UoB-HPC/miniBUDE) at commit
// 2b23c27e80792f48fdf12a3ed232620160979e4c.
// Original miniBUDE is Copyright (c) 2017-2024 University of Bristol and
// contributors and is distributed under the Apache-2.0 license.
// Modifications for alpaka 3.x, runtime backend selection and the alpaka
// benchmark build were made for the alpaka repository.
//
// miniBUDE scores the poses of a small molecule against a protein. One SIMD lane
// scores one pose and alpaka selects the SIMD width for the target. The kernel
// follows the arithmetic of upstream src/serial/fasten.hpp so the reference
// energy validation is directly comparable.

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace fs = std::filesystem;
namespace onHost = alpaka::onHost;

// Build switch: 1 keeps the historical onHost::transform/SimdConcurrent path,
// 0 (default) uses the native-style direct kernel below.
#ifndef ALPAKA_MINIBUDE_USE_TRANSFORM
#    define ALPAKA_MINIBUDE_USE_TRANSFORM 0
#endif

namespace
{
    constexpr double diffTolerancePct = 0.025;
    constexpr std::size_t warmupIterations = 2;

    // XXX do not use packed: NVIDIA faults on misaligned access, alignas(16) allows 128-bit loads on CPUs.
    struct alignas(16) Atom
    {
        float x, y, z;
        std::int32_t type;
    };

    struct alignas(16) FFParams
    {
        std::int32_t hbtype;
        float radius, hphb, elsc;
    };

    static_assert(sizeof(Atom) == 16);
    static_assert(sizeof(FFParams) == 16);

    // Direct port of the native miniBUDE SYCL kernel from
    // UoB-HPC/miniBUDE src/sycl/fasten.hpp (bude_kernel_ndrange<PPWI=1>).
    // One work-item scores one pose; the 34-entry force-field table is staged
    // in block shared memory before the scoring loop. onHost::transform,
    // SimdAlgo and SimdConcurrent are deliberately not used.
    struct DirectScorePoseKernel
    {
        // miniBUDE decks use 34 force-field entries: 34 * 16 B = 544 B.
        static constexpr std::size_t maxForceFieldEntries = 34;

        template<
            typename T_Acc,
            typename T_Ligand,
            typename T_Protein,
            typename T_ForceField,
            typename T_Energies,
            typename T_Pose0,
            typename T_Pose1,
            typename T_Pose2,
            typename T_Pose3,
            typename T_Pose4,
            typename T_Pose5>
        ALPAKA_FN_ACC void operator()(
            T_Acc const& acc,
            T_Ligand ligand,
            T_Protein protein,
            T_ForceField forceField,
            T_Pose0 pose0,
            T_Pose1 pose1,
            T_Pose2 pose2,
            T_Pose3 pose3,
            T_Pose4 pose4,
            T_Pose5 pose5,
            T_Energies energies,
            std::size_t ligandCount,
            std::size_t proteinCount,
            std::size_t numTypes,
            std::size_t numPoses) const
        {
            namespace math = alpaka::math;
            using namespace alpaka;

            // 544 B of block shared memory, the equivalent of the native
            // sycl::local_accessor<FFParams, 1>.
            auto localForceField = onAcc::declareSharedMdArray<FFParams, uniqueId()>(
                acc,
                CVec<std::uint32_t, maxForceFieldEntries>{});
            // Native-style cooperative copy: thread-local strided loop over
            // the force-field table. makeIdxMap is reserved for the pose map.
            auto const localThreadIdx
                = acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads);
            auto const blockThreadCount
                = acc.getExtentsOf(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads);
            std::uint32_t const localId = static_cast<std::uint32_t>(localThreadIdx[0]);
            std::uint32_t const numLocalThreads = static_cast<std::uint32_t>(blockThreadCount[0]);
            std::uint32_t const typeCount = static_cast<std::uint32_t>(numTypes);
            for(std::uint32_t i = localId; i < typeCount; i += numLocalThreads)
                localForceField[i] = forceField[i];
            onAcc::syncBlockThreads(acc);

            // One work-item scores one pose. The strided grid mapping covers
            // [0, numPoses) exactly once for any launched thread count.
            for(auto poseIdx : onAcc::makeIdxMap(
                    acc,
                    onAcc::worker::threadsInGrid,
                    IdxRange{numPoses},
                    onAcc::traverse::Flat{},
                    onAcc::layout::Strided{}))
            {
                // Use a scalar index for pointer arithmetic; the iterator only
                // supplies the mapping.
                std::size_t const pose = poseIdx[0];

                constexpr float zero = 0.0f;
                constexpr float one = 1.0f;
                constexpr float two = 2.0f;
                constexpr float four = 4.0f;
                constexpr float quarter = 0.25f;
                constexpr float half = 0.5f;
                constexpr float cnstnt = 45.0f;
                constexpr float hardness = 38.0f;
                constexpr float npnpdist = 5.5f;
                constexpr float nppdist = 1.0f;
                constexpr std::int32_t hbtypeF = 70; // 'F'
                constexpr std::int32_t hbtypeE = 69; // 'E'

                const float sx = math::sin(pose0[pose]);
                const float cx = math::cos(pose0[pose]);
                const float sy = math::sin(pose1[pose]);
                const float cy = math::cos(pose1[pose]);
                const float sz = math::sin(pose2[pose]);
                const float cz = math::cos(pose2[pose]);

                const float r00 = cy * cz;
                const float r01 = sx * sy * cz - cx * sz;
                const float r02 = cx * sy * cz + sx * sz;
                const float r10 = cy * sz;
                const float r11 = sx * sy * sz + cx * cz;
                const float r12 = cx * sy * sz - sx * cz;
                const float r20 = -sy;
                const float r21 = sx * cy;
                const float r22 = cx * cy;
                const float tx = pose3[pose];
                const float ty = pose4[pose];
                const float tz = pose5[pose];

                float etot = zero;

                for(std::size_t il = 0; il < ligandCount; ++il)
                {
                    Atom const lAtom = ligand[il];
                    FFParams const lParams = localForceField[lAtom.type];
                    const bool lhphbLtz = lParams.hphb < zero;
                    const bool lhphbGtz = lParams.hphb > zero;

                    const float lx = tx + lAtom.x * r00 + lAtom.y * r01 + lAtom.z * r02;
                    const float ly = ty + lAtom.x * r10 + lAtom.y * r11 + lAtom.z * r12;
                    const float lz = tz + lAtom.x * r20 + lAtom.y * r21 + lAtom.z * r22;

                    for(std::size_t ip = 0; ip < proteinCount; ++ip)
                    {
                        Atom const pAtom = protein[ip];
                        FFParams const pParams = localForceField[pAtom.type];

                        const float radij = pParams.radius + lParams.radius;
                        const float rRadij = one / radij;

                        const bool bothF = pParams.hbtype == hbtypeF && lParams.hbtype == hbtypeF;
                        const float elcdst = bothF ? four : two;
                        const float elcdst1 = bothF ? quarter : half;
                        const bool typeE = pParams.hbtype == hbtypeE || lParams.hbtype == hbtypeE;

                        const bool phphbLtz = pParams.hphb < zero;
                        const bool phphbGtz = pParams.hphb > zero;
                        const bool phphbNz = pParams.hphb != zero;
                        const float pHphb = pParams.hphb * ((phphbLtz && lhphbGtz) ? -one : one);
                        const float lHphb = lParams.hphb * ((phphbGtz && lhphbLtz) ? -one : one);
                        const float distdslv = phphbLtz ? (lhphbLtz ? npnpdist : nppdist)
                                                       : (lhphbLtz ? nppdist : -std::numeric_limits<float>::max());
                        const float rDistdslv = one / distdslv;

                        const float chrgInit = lParams.elsc * pParams.elsc;
                        const float dslvInit = pHphb + lHphb;

                        const float x = lx - pAtom.x;
                        const float y = ly - pAtom.y;
                        const float z = lz - pAtom.z;
                        const float distij = math::sqrt(x * x + y * y + z * z);

                        const float distbb = distij - radij;
                        const bool zone1 = distbb < zero;

                        etot += (one - distij * rRadij) * (zone1 ? two * hardness : zero);

                        float chrgE
                            = chrgInit * ((zone1 ? one : (one - distbb * elcdst1)) * (distbb < elcdst ? one : zero));
                        const float negChrgE = -math::abs(chrgE);
                        chrgE = typeE ? negChrgE : chrgE;
                        etot += chrgE * cnstnt;

                        const float coeff = one - distbb * rDistdslv;
                        float dslvE = dslvInit * ((distbb < distdslv && phphbNz) ? one : zero);
                        dslvE *= (zone1 ? one : coeff);
                        etot += dslvE;
                    }
                }

                energies[pose] = etot * half;
            }
        }
    };

    // SIMD scoring functor for the hybrid path. Pose coordinates and the energy
    // are SIMD packs, the force-field entries are scalars read from the block
    // shared-memory table. The arithmetic mirrors DirectScorePoseKernel so the
    // energies are directly comparable.
    struct HybridScorePose
    {
        Atom const* ligand;
        Atom const* protein;
        FFParams const* forceField;
        std::size_t ligandCount, proteinCount;

        template<alpaka::concepts::Simd T_Pack>
        ALPAKA_FN_ACC T_Pack operator()(
            T_Pack const& ax,
            T_Pack const& ay,
            T_Pack const& az,
            T_Pack const& tx,
            T_Pack const& ty,
            T_Pack const& tz) const
        {
            namespace math = alpaka::math;
            constexpr float zero = 0.0f;
            constexpr float one = 1.0f;
            constexpr float two = 2.0f;
            constexpr float four = 4.0f;
            constexpr float quarter = 0.25f;
            constexpr float half = 0.5f;
            constexpr float cnstnt = 45.0f;
            constexpr float hardness = 38.0f;
            constexpr float npnpdist = 5.5f;
            constexpr float nppdist = 1.0f;
            constexpr std::int32_t hbtypeF = 70; // 'F'
            constexpr std::int32_t hbtypeE = 69; // 'E'

            auto const sx = math::sin(ax), cx = math::cos(ax);
            auto const sy = math::sin(ay), cy = math::cos(ay);
            auto const sz = math::sin(az), cz = math::cos(az);
            auto const r00 = cy * cz;
            auto const r01 = sx * sy * cz - cx * sz;
            auto const r02 = cx * sy * cz + sx * sz;
            auto const r10 = cy * sz;
            auto const r11 = sx * sy * sz + cx * cz;
            auto const r12 = cx * sy * sz - sx * cz;
            auto const r20 = -sy;
            auto const r21 = sx * cy;
            auto const r22 = cx * cy;

            T_Pack energy = T_Pack::fill(zero);

            for(std::size_t il = 0; il < ligandCount; ++il)
            {
                Atom const lAtom = ligand[il];
                FFParams const lParams = forceField[lAtom.type];
                const bool lhphbLtz = lParams.hphb < zero;
                const bool lhphbGtz = lParams.hphb > zero;

                auto const lx = tx + lAtom.x * r00 + lAtom.y * r01 + lAtom.z * r02;
                auto const ly = ty + lAtom.x * r10 + lAtom.y * r11 + lAtom.z * r12;
                auto const lz = tz + lAtom.x * r20 + lAtom.y * r21 + lAtom.z * r22;

                for(std::size_t ip = 0; ip < proteinCount; ++ip)
                {
                    Atom const pAtom = protein[ip];
                    FFParams const pParams = forceField[pAtom.type];

                    float const radij = pParams.radius + lParams.radius;
                    float const rRadij = one / radij;

                    bool const bothF = pParams.hbtype == hbtypeF && lParams.hbtype == hbtypeF;
                    float const elcdst = bothF ? four : two;
                    float const elcdst1 = bothF ? quarter : half;
                    bool const typeE = pParams.hbtype == hbtypeE || lParams.hbtype == hbtypeE;

                    bool const phphbLtz = pParams.hphb < zero;
                    bool const phphbGtz = pParams.hphb > zero;
                    bool const phphbNz = pParams.hphb != zero;
                    float const pHphb = pParams.hphb * ((phphbLtz && lhphbGtz) ? -one : one);
                    float const lHphb = lParams.hphb * ((phphbGtz && lhphbLtz) ? -one : one);
                    float const distdslv = phphbLtz ? (lhphbLtz ? npnpdist : nppdist)
                                                   : (lhphbLtz ? nppdist : -std::numeric_limits<float>::max());
                    float const rDistdslv = one / distdslv;

                    float const chrgInit = lParams.elsc * pParams.elsc;
                    float const dslvInit = pHphb + lHphb;

                    auto const dx = lx - pAtom.x;
                    auto const dy = ly - pAtom.y;
                    auto const dz = lz - pAtom.z;
                    auto const distij = math::sqrt(dx * dx + dy * dy + dz * dz);

                    auto const distbb = distij - radij;
                    auto const zone1 = distbb < zero;

                    auto const hardnessTerm = (one - distij * rRadij) * (two * hardness);
                    alpaka::where(zone1, energy) += hardnessTerm;

                    auto chrgWeight = one - distbb * elcdst1;
                    alpaka::where(zone1, chrgWeight) = one;
                    auto chrg = chrgInit * chrgWeight;
                    if(typeE)
                        chrg = -math::abs(chrg);
                    alpaka::where(distbb < elcdst, energy) += chrg * cnstnt;

                    if(phphbNz)
                    {
                        auto coeff = one - distbb * rDistdslv;
                        auto dslv = dslvInit * coeff;
                        alpaka::where(zone1, dslv) = dslvInit;
                        alpaka::where(distbb < distdslv, energy) += dslv;
                    }
                }
            }
            return energy * half;
        }
    };

    // Hybrid kernel: stage the native 544 B force-field table in block shared
    // memory, then let onAcc::SimdAlgo map the pose domain onto SIMD packs.
    // Pose0 is the zero-based data source, all pose arrays and the energy array
    // share its extent. makeIdxMap is intentionally not used here; SIMD mapping
    // and the remainder loop come from SimdConcurrent.
    struct HybridScorePoseKernel
    {
        static constexpr std::size_t maxForceFieldEntries = 34;

        template<
            typename T_Acc,
            alpaka::concepts::IDataSource T_Ligand,
            alpaka::concepts::IDataSource T_Protein,
            alpaka::concepts::IDataSource T_ForceField,
            alpaka::concepts::IDataSource T_Pose0,
            alpaka::concepts::IDataSource T_Pose1,
            alpaka::concepts::IDataSource T_Pose2,
            alpaka::concepts::IDataSource T_Pose3,
            alpaka::concepts::IDataSource T_Pose4,
            alpaka::concepts::IDataSource T_Pose5,
            alpaka::concepts::IDataSource T_Energies>
        ALPAKA_FN_ACC void operator()(
            T_Acc const& acc,
            T_Ligand ligand,
            T_Protein protein,
            T_ForceField forceField,
            T_Pose0 pose0,
            T_Pose1 pose1,
            T_Pose2 pose2,
            T_Pose3 pose3,
            T_Pose4 pose4,
            T_Pose5 pose5,
            T_Energies energies,
            std::size_t ligandCount,
            std::size_t proteinCount,
            std::size_t numTypes) const
        {
            using namespace alpaka;

            auto localForceField = onAcc::declareSharedMdArray<FFParams, uniqueId()>(
                acc,
                CVec<std::uint32_t, maxForceFieldEntries>{});
            auto const localThreadIdx
                = acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads);
            auto const blockThreadCount
                = acc.getExtentsOf(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads);
            std::uint32_t const localId = static_cast<std::uint32_t>(localThreadIdx[0]);
            std::uint32_t const numLocalThreads = static_cast<std::uint32_t>(blockThreadCount[0]);
            std::uint32_t const typeCount = static_cast<std::uint32_t>(numTypes);
            for(std::uint32_t i = localId; i < typeCount; i += numLocalThreads)
                localForceField[i] = forceField[i];
            onAcc::syncBlockThreads(acc);

            HybridScorePose const score{
                ligand.data(),
                protein.data(),
                localForceField.data(),
                ligandCount,
                proteinCount};

            auto simdGrid = onAcc::SimdAlgo{onAcc::worker::threadsInGrid};
            simdGrid.concurrent(
                acc,
                pose0.getExtents(),
                [&](auto const&, auto ax, auto ay, auto az, auto tx, auto ty, auto tz, auto out)
                { out = score(ax.load(), ay.load(), az.load(), tx.load(), ty.load(), tz.load()); },
                pose0,
                pose1,
                pose2,
                pose3,
                pose4,
                pose5,
                energies);
        }
    };

    enum class Backend
    {
        Auto,
        Cpu,
        Omp,
        Cuda,
        Hip,
        Sycl
    };

    enum class Impl
    {
        Direct,
        Hybrid,
        Transform
    };

    // Runtime selection of the scoring path, the build-time switch is the
    // fallback when ALPAKA_MINIBUDE_IMPL is not set.
    Impl resolveImpl()
    {
        if(char const* value = std::getenv("ALPAKA_MINIBUDE_IMPL"))
        {
            std::string const impl{value};
            if(impl == "direct")
                return Impl::Direct;
            if(impl == "hybrid")
                return Impl::Hybrid;
            if(impl == "transform")
                return Impl::Transform;
            throw std::runtime_error("Unknown ALPAKA_MINIBUDE_IMPL value: " + impl);
        }
#if ALPAKA_MINIBUDE_USE_TRANSFORM
        return Impl::Transform;
#else
        return Impl::Direct;
#endif
    }

    struct Config
    {
        fs::path deck;
        std::size_t iterations = 8;
        std::size_t nposes = 0; // 0 => all poses in the deck
        std::size_t device = 0;
        bool csv = false;
        bool list = false;
        bool help = false;
        Backend backend = Backend::Auto;
    };

    struct Problem
    {
        std::vector<Atom> ligand;
        std::vector<Atom> protein;
        std::vector<FFParams> forceField;
        std::array<std::vector<float>, 6> poses;
        std::vector<float> reference;
        std::size_t nposes = 0;
        std::size_t natlig = 0;
        std::size_t natpro = 0;
    };

    char const* backendName(Backend backend)
    {
        switch(backend)
        {
        case Backend::Auto:
            return "auto";
        case Backend::Cpu:
            return "cpu";
        case Backend::Omp:
            return "omp";
        case Backend::Cuda:
            return "cuda";
        case Backend::Hip:
            return "hip";
        case Backend::Sycl:
            return "sycl";
        }
        return "unknown";
    }

    std::optional<Backend> parseBackend(std::string const& value)
    {
        if(value == "auto")
            return Backend::Auto;
        if(value == "cpu")
            return Backend::Cpu;
        if(value == "omp")
            return Backend::Omp;
        if(value == "cuda")
            return Backend::Cuda;
        if(value == "hip")
            return Backend::Hip;
        if(value == "sycl")
            return Backend::Sycl;
        return std::nullopt;
    }

    std::size_t parseSize(std::string const& value, char const* option)
    {
        if(value.empty() || value.front() == '+' || value.front() == '-')
            throw std::runtime_error(std::string("Malformed integer for ") + option + ": '" + value + "'");
        std::size_t parsed = 0;
        auto const [end, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if(ec == std::errc::result_out_of_range)
            throw std::runtime_error(std::string("Integer out of range for ") + option + ": '" + value + "'");
        if(ec != std::errc{} || end != value.data() + value.size())
            throw std::runtime_error(std::string("Malformed integer for ") + option + ": '" + value + "'");
        return parsed;
    }

    // One SIMD lane scores one pose. alpaka selects the SIMD width for the target.
    struct ScorePose
    {
        Atom const* ligand;
        Atom const* protein;
        FFParams const* forceField;
        std::size_t ligandCount, proteinCount;

        template<alpaka::concepts::Simd Pack>
        ALPAKA_FN_ACC Pack operator()(
            Pack const& ax,
            Pack const& ay,
            Pack const& az,
            Pack const& tx,
            Pack const& ty,
            Pack const& tz) const
        {
            namespace math = alpaka::math;
            auto const sx = math::sin(ax), cx = math::cos(ax);
            auto const sy = math::sin(ay), cy = math::cos(ay);
            auto const sz = math::sin(az), cz = math::cos(az);
            auto const r00 = cy * cz, r01 = sx * sy * cz - cx * sz, r02 = cx * sy * cz + sx * sz;
            auto const r10 = cy * sz, r11 = sx * sy * sz + cx * cz, r12 = cx * sy * sz - sx * cz;
            auto const r20 = -sy, r21 = sx * cy, r22 = cx * cy;

            auto energy = Pack::fill(0.f);
            for(std::size_t i = 0; i < ligandCount; ++i)
            {
                auto const l = ligand[i];
                auto const lf = forceField[l.type];
                auto const x = tx + r00 * l.x + r01 * l.y + r02 * l.z;
                auto const y = ty + r10 * l.x + r11 * l.y + r12 * l.z;
                auto const z = tz + r20 * l.x + r21 * l.y + r22 * l.z;
                for(std::size_t j = 0; j < proteinCount; ++j)
                {
                    auto const p = protein[j];
                    auto const pf = forceField[p.type];
                    auto const dx = x - p.x, dy = y - p.y, dz = z - p.z;
                    auto const distance = math::sqrt(dx * dx + dy * dy + dz * dz);
                    float const radius = lf.radius + pf.radius;
                    auto const gap = distance - radius;
                    auto const overlap = gap < 0.f;

                    constexpr float hardness = 38.f;
                    alpaka::where(overlap, energy) += (1.f - distance * (1.f / radius)) * (2.f * hardness);

                    float const cutoff = lf.hbtype == 'F' && pf.hbtype == 'F' ? 4.f : 2.f;
                    auto weight = 1.f - gap * (1.f / cutoff);
                    alpaka::where(overlap, weight) = 1.f;
                    auto charge = weight * (lf.elsc * pf.elsc);
                    if(lf.hbtype == 'E' || pf.hbtype == 'E')
                        charge = -math::abs(charge);
                    alpaka::where(gap < cutoff, energy) += charge * 45.f;

                    if(pf.hphb != 0.f && (pf.hphb < 0.f || lf.hphb < 0.f))
                    {
                        float const range = pf.hphb < 0.f && lf.hphb < 0.f ? 5.5f : 1.f;
                        float const strength = (pf.hphb < 0.f && lf.hphb > 0.f ? -pf.hphb : pf.hphb)
                                               + (pf.hphb > 0.f && lf.hphb < 0.f ? -lf.hphb : lf.hphb);
                        auto fade = 1.f - gap * (1.f / range);
                        alpaka::where(overlap, fade) = 1.f;
                        alpaka::where(gap < range, energy) += fade * strength;
                    }
                }
            }
            return energy * 0.5f;
        }
    };

    template<class T>
    std::vector<T> readBinary(fs::path const& path)
    {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if(!input)
            throw std::runtime_error("Cannot open " + path.string());
        auto const bytes = static_cast<std::streamoff>(input.tellg());
        if(bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(T)) != 0)
            throw std::runtime_error("Missing, empty or truncated deck file: " + path.string());
        std::vector<T> values(static_cast<std::size_t>(bytes) / sizeof(T));
        input.seekg(0);
        if(!input.read(reinterpret_cast<char*>(values.data()), bytes))
            throw std::runtime_error("Failed to read " + path.string());
        return values;
    }

    Problem loadProblem(fs::path const& deck, std::size_t requestedPoses)
    {
        Problem problem;
        problem.ligand = readBinary<Atom>(deck / "ligand.in");
        problem.protein = readBinary<Atom>(deck / "protein.in");
        problem.forceField = readBinary<FFParams>(deck / "forcefield.in");

        auto const rawPoses = readBinary<float>(deck / "poses.in");
        if(rawPoses.size() % 6 != 0)
            throw std::runtime_error("Pose file must have six equally sized coordinate arrays");
        std::size_t const maxPoses = rawPoses.size() / 6;
        problem.nposes = requestedPoses == 0 ? maxPoses : requestedPoses;
        if(problem.nposes > maxPoses)
            throw std::runtime_error(
                "Requested poses (" + std::to_string(problem.nposes) + ") exceed deck maximum ("
                + std::to_string(maxPoses) + ")");

        for(std::size_t k = 0; k < 6; ++k)
            problem.poses[k].assign(
                rawPoses.begin() + static_cast<std::ptrdiff_t>(k * maxPoses),
                rawPoses.begin() + static_cast<std::ptrdiff_t>(k * maxPoses + problem.nposes));

        std::ifstream input(deck / "ref_energies.out");
        if(!input)
            throw std::runtime_error("Cannot open " + (deck / "ref_energies.out").string());
        for(std::string line; std::getline(input, line);)
            problem.reference.push_back(std::stof(line));
        if(problem.reference.size() < problem.nposes)
            throw std::runtime_error("Fewer reference energies than requested poses");

        problem.natlig = problem.ligand.size();
        problem.natpro = problem.protein.size();

        for(auto const* atoms : {&problem.ligand, &problem.protein})
            for(Atom const& atom : *atoms)
                if(atom.type < 0 || static_cast<std::size_t>(atom.type) >= problem.forceField.size())
                    throw std::runtime_error("Invalid force-field index in atom deck");

        return problem;
    }

    using Clock = std::chrono::high_resolution_clock;

    double elapsedMs(Clock::time_point const& start, Clock::time_point const& end)
    {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()) * 1e-6;
    }

    struct Metrics
    {
        double sumMs = 0.0;
        double avgMs = 0.0;
        double minMs = 0.0;
        double maxMs = 0.0;
        double stdDevMs = 0.0;
        double gflops = 0.0;
        double gfinsts = 0.0;
        double gigaInteractions = 0.0;
        double maxDiffPct = 0.0;
        std::size_t skipped = 0;
        std::size_t failed = 0;
        bool valid = false;
    };

    Metrics summarise(std::vector<double> const& samples, Problem const& problem, std::vector<float> const& actual)
    {
        if(samples.empty())
            throw std::runtime_error("No measured kernel iterations");

        Metrics metrics;
        metrics.sumMs = std::accumulate(samples.begin(), samples.end(), 0.0);
        metrics.avgMs = metrics.sumMs / static_cast<double>(samples.size());
        auto const minmax = std::minmax_element(samples.begin(), samples.end());
        metrics.minMs = *minmax.first;
        metrics.maxMs = *minmax.second;
        double variance = std::accumulate(
            samples.begin(),
            samples.end(),
            0.0,
            [&](double accumulator, double value)
            { return accumulator + (value - metrics.avgMs) * (value - metrics.avgMs); });
        metrics.stdDevMs = std::sqrt(variance / static_cast<double>(samples.size()));

        // Energy validation, identical to upstream main.cpp validate()/difference().
        for(std::size_t i = 0; i < actual.size(); ++i)
        {
            float const ref = problem.reference[i];
            float const value = actual[i];
            if(std::fabs(ref) < 1.0f && std::fabs(value) < 1.0f)
            {
                ++metrics.skipped;
                continue;
            }
            // Preserve the upstream signed denominator, including for negative references.
            double const diff = std::fabs(double(ref) - value) / ref;
            metrics.maxDiffPct = std::max(metrics.maxDiffPct, 100.0 * diff);
            if(100.0 * diff > diffTolerancePct)
            {
                if(metrics.failed < 8)
                    std::cerr << "pose " << i << ": actual=" << value << " expected=" << ref
                              << " difference=" << 100.0 * diff << "%\n";
                ++metrics.failed;
            }
        }
        metrics.valid = metrics.maxDiffPct < diffTolerancePct;
        return metrics;
    }

    void printHelp()
    {
        std::cout << "Usage: miniBUDE --deck DIR [options]\n\n"
                  << "Commands:\n"
                  << "  -h --help              Print this message\n"
                  << "  -l --list              List available devices\n\n"
                  << "Options:\n"
                  << "     --deck DIR          miniBUDE input deck directory\n"
                  << "  -i --iter N            Measured kernel launches (default 8)\n"
                  << "  -n --poses N           Score only N poses, 0 means all deck poses (default 0)\n"
                  << "  -d --device N          Device index from --list (default 0)\n"
                  << "     --csv               Print results as CSV\n"
                  << "     --backend NAME      Backend: auto,cpu,omp,cuda,hip,sycl (default auto)\n\n"
                  << "alpaka selects the SIMD width automatically; --ppwi and --wgsize are not supported.\n"
                  << "The auto backend uses cuda, hip, sycl, omp, cpu in that order.\n";
    }

    template<alpaka::concepts::DeviceSpec T_DeviceSpec>
    bool deviceAvailable(T_DeviceSpec const& spec)
    {
        return onHost::makeDeviceSelector(spec).getDeviceCount() > 0;
    }

#if ALPAKA_LANG_ONEAPI
    // alpaka::deviceKind is a namespace of tag types, so a runtime entry stores
    // the concrete tag in a variant. The flat index is shared across all kinds.
    using SyclKind = std::variant<
        alpaka::deviceKind::IntelGpu,
        alpaka::deviceKind::NvidiaGpu,
        alpaka::deviceKind::AmdGpu,
        alpaka::deviceKind::Cpu>;

    struct SyclEntry
    {
        SyclKind kind;
        std::uint32_t local;
    };

    std::vector<SyclEntry> syclEntries()
    {
        std::vector<SyclEntry> entries;
        auto append = [&entries](auto deviceKindTag)
        {
            auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::oneApi, deviceKindTag});
            auto const count = selector.getDeviceCount();
            for(std::uint32_t i = 0; i < count; ++i)
                entries.push_back(SyclEntry{deviceKindTag, i});
        };
#    if !defined(ALPAKA_DISABLE_OneApi_IntelGpu)
        append(alpaka::deviceKind::intelGpu);
#    endif
#    if !defined(ALPAKA_DISABLE_OneApi_NvidiaGpu)
        append(alpaka::deviceKind::nvidiaGpu);
#    endif
#    if !defined(ALPAKA_DISABLE_OneApi_AmdGpu)
        append(alpaka::deviceKind::amdGpu);
#    endif
#    if !defined(ALPAKA_DISABLE_OneApi_Cpu)
        append(alpaka::deviceKind::cpu);
#    endif
        return entries;
    }

    char const* syclKindName(alpaka::deviceKind::IntelGpu)
    {
        return "sycl-intel";
    }

    char const* syclKindName(alpaka::deviceKind::NvidiaGpu)
    {
        return "sycl-nvidia";
    }

    char const* syclKindName(alpaka::deviceKind::AmdGpu)
    {
        return "sycl-amd";
    }

    char const* syclKindName(alpaka::deviceKind::Cpu)
    {
        return "sycl-cpu";
    }
#endif

    Backend resolveAutoBackend()
    {
#if ALPAKA_LANG_CUDA
        if(deviceAvailable(onHost::DeviceSpec{alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu}))
            return Backend::Cuda;
#endif
#if ALPAKA_LANG_HIP
        if(deviceAvailable(onHost::DeviceSpec{alpaka::api::hip, alpaka::deviceKind::amdGpu}))
            return Backend::Hip;
#endif
#if ALPAKA_LANG_ONEAPI
        if(!syclEntries().empty())
            return Backend::Sycl;
#endif
#if ALPAKA_OMP
        return Backend::Omp;
#else
        return Backend::Cpu;
#endif
    }

    template<typename T_Device, typename T_Exec>
    int runBenchmark(T_Device& device, T_Exec exec, Config const& config, Problem const& problem)
    {
        auto queue = device.makeQueue();

        auto const contextStart = Clock::now();

        auto ligandHost = onHost::allocHost<Atom>(problem.ligand.size());
        auto proteinHost = onHost::allocHost<Atom>(problem.protein.size());
        auto forceFieldHost = onHost::allocHost<FFParams>(problem.forceField.size());
        std::copy(problem.ligand.begin(), problem.ligand.end(), ligandHost.data());
        std::copy(problem.protein.begin(), problem.protein.end(), proteinHost.data());
        std::copy(problem.forceField.begin(), problem.forceField.end(), forceFieldHost.data());

        auto pose0Host = onHost::allocHost<float>(problem.nposes);
        auto pose1Host = onHost::allocHost<float>(problem.nposes);
        auto pose2Host = onHost::allocHost<float>(problem.nposes);
        auto pose3Host = onHost::allocHost<float>(problem.nposes);
        auto pose4Host = onHost::allocHost<float>(problem.nposes);
        auto pose5Host = onHost::allocHost<float>(problem.nposes);
        std::copy(problem.poses[0].begin(), problem.poses[0].end(), pose0Host.data());
        std::copy(problem.poses[1].begin(), problem.poses[1].end(), pose1Host.data());
        std::copy(problem.poses[2].begin(), problem.poses[2].end(), pose2Host.data());
        std::copy(problem.poses[3].begin(), problem.poses[3].end(), pose3Host.data());
        std::copy(problem.poses[4].begin(), problem.poses[4].end(), pose4Host.data());
        std::copy(problem.poses[5].begin(), problem.poses[5].end(), pose5Host.data());

        auto ligandDevice = onHost::allocLike(device, ligandHost);
        auto proteinDevice = onHost::allocLike(device, proteinHost);
        auto forceFieldDevice = onHost::allocLike(device, forceFieldHost);
        auto pose0Device = onHost::allocLike(device, pose0Host);
        auto pose1Device = onHost::allocLike(device, pose1Host);
        auto pose2Device = onHost::allocLike(device, pose2Host);
        auto pose3Device = onHost::allocLike(device, pose3Host);
        auto pose4Device = onHost::allocLike(device, pose4Host);
        auto pose5Device = onHost::allocLike(device, pose5Host);
        auto energiesDevice = onHost::allocLike(device, pose0Host);

        onHost::memcpy(queue, ligandDevice, ligandHost);
        onHost::memcpy(queue, proteinDevice, proteinHost);
        onHost::memcpy(queue, forceFieldDevice, forceFieldHost);
        onHost::memcpy(queue, pose0Device, pose0Host);
        onHost::memcpy(queue, pose1Device, pose1Host);
        onHost::memcpy(queue, pose2Device, pose2Host);
        onHost::memcpy(queue, pose3Device, pose3Host);
        onHost::memcpy(queue, pose4Device, pose4Host);
        onHost::memcpy(queue, pose5Device, pose5Host);
        onHost::wait(queue);

        auto const contextEnd = Clock::now();
        double const contextMs = elapsedMs(contextStart, contextEnd);

        [[maybe_unused]] auto const scorePose = ScorePose{
            ligandDevice.data(),
            proteinDevice.data(),
            forceFieldDevice.data(),
            problem.ligand.size(),
            problem.protein.size()};

        if(problem.forceField.size() > DirectScorePoseKernel::maxForceFieldEntries)
            throw std::runtime_error("miniBUDE deck has more force-field entries than the direct kernel supports");

        // Launch configuration for the direct kernel. Block size 64 is the
        // chosen config; ALPAKA_MINIBUDE_BLOCK=1 reproduces the native
        // benchmark launch (ppwi=1, wgsize=1) for the control measurement.
        std::size_t directBlockSize = 64;
        if(char const* blockEnv = std::getenv("ALPAKA_MINIBUDE_BLOCK"))
        {
            auto const parsed = std::strtoul(blockEnv, nullptr, 10);
            if(parsed > 0)
                directBlockSize = static_cast<std::size_t>(parsed);
        }
        std::size_t const directNumFrames = (problem.nposes + directBlockSize - 1) / directBlockSize;
        auto const directFrameSpec = onHost::FrameSpec{directNumFrames, directBlockSize, exec};

        Impl const impl = resolveImpl();
        // Same framespec machinery as onHost::transform / SimdTransformKernel.
        // The hybrid kernel derives its SIMD mapping and the remainder loop from
        // SimdAlgo, so it must be launched with this SIMD frame specification.
        auto const hybridFrameSpec
            = onHost::getSimdFrameSpec<float>(device, exec, onHost::getExtents(energiesDevice));
        if(impl == Impl::Hybrid)
        {
            std::cerr << "framespec: frames=" << hybridFrameSpec.getNumFrames()
                      << " frame_extents=" << hybridFrameSpec.getFrameExtents()
                      << " elements_per_thread=" << alpaka::getNumElemPerThread<float>(device)
                      << " impl=hybrid\n";
        }

        auto runScoreKernel = [&]()
        {
            switch(impl)
            {
            case Impl::Transform:
                onHost::transform(
                    queue,
                    exec,
                    energiesDevice,
                    scorePose,
                    pose0Device,
                    pose1Device,
                    pose2Device,
                    pose3Device,
                    pose4Device,
                    pose5Device);
                break;
            case Impl::Hybrid:
                queue.enqueue(
                    hybridFrameSpec,
                    alpaka::KernelBundle{
                        HybridScorePoseKernel{},
                        ligandDevice,
                        proteinDevice,
                        forceFieldDevice,
                        pose0Device,
                        pose1Device,
                        pose2Device,
                        pose3Device,
                        pose4Device,
                        pose5Device,
                        energiesDevice,
                        problem.ligand.size(),
                        problem.protein.size(),
                        problem.forceField.size()});
                break;
            case Impl::Direct:
            default:
                queue.enqueue(
                    directFrameSpec,
                    alpaka::KernelBundle{
                        DirectScorePoseKernel{},
                        static_cast<Atom const*>(ligandDevice.data()),
                        static_cast<Atom const*>(proteinDevice.data()),
                        static_cast<FFParams const*>(forceFieldDevice.data()),
                        static_cast<float const*>(pose0Device.data()),
                        static_cast<float const*>(pose1Device.data()),
                        static_cast<float const*>(pose2Device.data()),
                        static_cast<float const*>(pose3Device.data()),
                        static_cast<float const*>(pose4Device.data()),
                        static_cast<float const*>(pose5Device.data()),
                        energiesDevice.data(),
                        problem.ligand.size(),
                        problem.protein.size(),
                        problem.forceField.size(),
                        problem.nposes});
                break;
            }
        };

        for(std::size_t i = 0; i < warmupIterations; ++i)
        {
            runScoreKernel();
            onHost::wait(queue);
        }

        std::vector<double> samples;
        samples.reserve(config.iterations);
        for(std::size_t i = 0; i < config.iterations; ++i)
        {
            auto const start = Clock::now();
            runScoreKernel();
            onHost::wait(queue);
            auto const end = Clock::now();
            samples.push_back(elapsedMs(start, end));
        }

        auto energiesHost = onHost::allocHost<float>(problem.nposes);
        onHost::memcpy(queue, energiesHost, energiesDevice);
        onHost::wait(queue);
        std::vector<float> actual(energiesHost.data(), energiesHost.data() + problem.nposes);

        Metrics metrics = summarise(samples, problem, actual);

        // Effective ppwi is one: one SIMD lane scores one pose, so the per-pose math and its op count are unchanged.
        double const runtime = metrics.avgMs * 1e-3;
        double const opsPerPose
            = 28.0 + static_cast<double>(problem.natlig) * (20.0 + 40.0 * static_cast<double>(problem.natpro));
        double const totalOps = static_cast<double>(problem.nposes) * opsPerPose;
        double const totalFinsts = 25.0 * static_cast<double>(problem.natpro) * static_cast<double>(problem.natlig)
                                   * static_cast<double>(problem.nposes);
        double const interactions = static_cast<double>(problem.nposes) * static_cast<double>(problem.natlig)
                                    * static_cast<double>(problem.natpro);
        metrics.gflops = totalOps / runtime / 1e9;
        metrics.gfinsts = totalFinsts / runtime / 1e9;
        metrics.gigaInteractions = interactions / runtime / 1e9;

        if(config.csv)
        {
            std::cout << "backend,device,poses,iterations,context_ms,sum_ms,avg_ms,min_ms,max_ms,stddev_ms,"
                         "interactions/s,gflops/s,gfinst/s,valid,max_diff_pct\n"
                      << backendName(config.backend) << ',' << config.device << ',' << problem.nposes << ','
                      << config.iterations << ',' << std::fixed << std::setprecision(6) << contextMs << ','
                      << std::setprecision(6) << metrics.sumMs << ',' << metrics.avgMs << ',' << metrics.minMs << ','
                      << metrics.maxMs << ',' << metrics.stdDevMs << ',' << metrics.gigaInteractions * 1e9 << ','
                      << metrics.gflops << ',' << metrics.gfinsts << ',' << (metrics.valid ? "true" : "false") << ','
                      << metrics.maxDiffPct << '\n';
        }
        else
        {
            std::ostringstream rawIterations;
            rawIterations << std::setprecision(6);
            for(std::size_t i = 0; i < samples.size(); ++i)
                rawIterations << (i == 0 ? "" : ",") << samples[i];

            std::cout << std::fixed << std::setprecision(6) << "backend: " << backendName(config.backend) << '\n'
                      << "device: " << config.device << '\n'
                      << "poses: " << problem.nposes << '\n'
                      << "iterations: " << config.iterations << '\n'
                      << "context_ms: " << contextMs << '\n'
                      << "raw_iterations: [" << rawIterations.str() << "]\n"
                      << "sum_ms: " << metrics.sumMs << '\n'
                      << "avg_ms: " << metrics.avgMs << '\n'
                      << "min_ms: " << metrics.minMs << '\n'
                      << "max_ms: " << metrics.maxMs << '\n'
                      << "stddev_ms: " << metrics.stdDevMs << '\n'
                      << "giga_interactions/s: " << metrics.gigaInteractions << '\n'
                      << "gflop/s: " << metrics.gflops << '\n'
                      << "gfinst/s: " << metrics.gfinsts << '\n';
        }

        std::ostream& validityStream = config.csv ? std::cerr : std::cout;
        validityStream << (metrics.valid ? "PASS" : "FAIL") << "  poses=" << actual.size()
                       << "  skipped_below_one=" << metrics.skipped << "  above_tolerance=" << metrics.failed
                       << "  max_difference=" << metrics.maxDiffPct << "%\n";

        return metrics.valid ? 0 : 1;
    }

    void printDeviceListEntry(char const* name, std::uint32_t index, std::string const& deviceName)
    {
        std::cout << "  " << name << " " << index << ": " << deviceName << '\n';
    }

    void listDevices()
    {
        std::cout << "devices:\n";
        {
            auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu});
            for(std::uint32_t i = 0; i < selector.getDeviceCount(); ++i)
                printDeviceListEntry("cpu", i, selector.makeDevice(i).getName());
        }
#if ALPAKA_OMP
        {
            auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu});
            for(std::uint32_t i = 0; i < selector.getDeviceCount(); ++i)
                printDeviceListEntry("omp", i, selector.makeDevice(i).getName());
        }
#endif
#if ALPAKA_LANG_CUDA
        {
            auto selector
                = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu});
            for(std::uint32_t i = 0; i < selector.getDeviceCount(); ++i)
                printDeviceListEntry("cuda", i, selector.makeDevice(i).getName());
        }
#endif
#if ALPAKA_LANG_HIP
        {
            auto selector
                = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::hip, alpaka::deviceKind::amdGpu});
            for(std::uint32_t i = 0; i < selector.getDeviceCount(); ++i)
                printDeviceListEntry("hip", i, selector.makeDevice(i).getName());
        }
#endif
#if ALPAKA_LANG_ONEAPI
        {
            auto const entries = syclEntries();
            for(std::size_t i = 0; i < entries.size(); ++i)
            {
                auto const& entry = entries[i];
                auto printKind = [&](auto deviceKindTag)
                {
                    auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::oneApi, deviceKindTag});
                    printDeviceListEntry(
                        syclKindName(deviceKindTag),
                        static_cast<std::uint32_t>(i),
                        selector.makeDevice(entry.local).getName());
                };
                if(std::holds_alternative<alpaka::deviceKind::IntelGpu>(entry.kind))
                    printKind(alpaka::deviceKind::IntelGpu{});
                else if(std::holds_alternative<alpaka::deviceKind::NvidiaGpu>(entry.kind))
                    printKind(alpaka::deviceKind::NvidiaGpu{});
                else if(std::holds_alternative<alpaka::deviceKind::AmdGpu>(entry.kind))
                    printKind(alpaka::deviceKind::AmdGpu{});
                else
                    printKind(alpaka::deviceKind::Cpu{});
            }
        }
#endif
    }

    int runBackend(Backend backend, Config const& config, Problem const& problem)
    {
        switch(backend)
        {
        case Backend::Cpu:
            {
                auto selector
                    = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu});
                if(config.device >= selector.getDeviceCount())
                    throw std::runtime_error("CPU device index out of range");
                auto device = selector.makeDevice(static_cast<std::uint32_t>(config.device));
                return runBenchmark(device, alpaka::exec::cpuSerial, config, problem);
            }
        case Backend::Omp:
#if ALPAKA_OMP
            {
                auto selector
                    = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::host, alpaka::deviceKind::cpu});
                if(config.device >= selector.getDeviceCount())
                    throw std::runtime_error("OpenMP device index out of range");
                auto device = selector.makeDevice(static_cast<std::uint32_t>(config.device));
                return runBenchmark(device, alpaka::exec::cpuOmpBlocks, config, problem);
            }
#else
            throw std::runtime_error("The omp backend was not compiled in (ALPAKA_OMP is off)");
#endif
        case Backend::Cuda:
#if ALPAKA_LANG_CUDA
            {
                auto selector
                    = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::cuda, alpaka::deviceKind::nvidiaGpu});
                if(config.device >= selector.getDeviceCount())
                    throw std::runtime_error("CUDA device index out of range");
                auto device = selector.makeDevice(static_cast<std::uint32_t>(config.device));
                return runBenchmark(device, alpaka::exec::gpuCuda, config, problem);
            }
#else
            throw std::runtime_error("The cuda backend was not compiled in (ALPAKA_LANG_CUDA is off)");
#endif
        case Backend::Hip:
#if ALPAKA_LANG_HIP
            {
                auto selector
                    = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::hip, alpaka::deviceKind::amdGpu});
                if(config.device >= selector.getDeviceCount())
                    throw std::runtime_error("HIP device index out of range");
                auto device = selector.makeDevice(static_cast<std::uint32_t>(config.device));
                return runBenchmark(device, alpaka::exec::gpuHip, config, problem);
            }
#else
            throw std::runtime_error("The hip backend was not compiled in (ALPAKA_LANG_HIP is off)");
#endif
        case Backend::Sycl:
#if ALPAKA_LANG_ONEAPI
            {
                auto const entries = syclEntries();
                if(entries.empty())
                    throw std::runtime_error("No SYCL device found");
                if(config.device >= entries.size())
                    throw std::runtime_error("SYCL device index out of range");
                auto const& entry = entries[static_cast<std::size_t>(config.device)];
                auto runKind = [&](auto deviceKindTag) -> int
                {
                    auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{alpaka::api::oneApi, deviceKindTag});
                    auto device = selector.makeDevice(entry.local);
                    return runBenchmark(device, alpaka::exec::oneApi, config, problem);
                };
                if(std::holds_alternative<alpaka::deviceKind::IntelGpu>(entry.kind))
                    return runKind(alpaka::deviceKind::IntelGpu{});
                if(std::holds_alternative<alpaka::deviceKind::NvidiaGpu>(entry.kind))
                    return runKind(alpaka::deviceKind::NvidiaGpu{});
                if(std::holds_alternative<alpaka::deviceKind::AmdGpu>(entry.kind))
                    return runKind(alpaka::deviceKind::AmdGpu{});
                return runKind(alpaka::deviceKind::Cpu{});
            }
#else
            throw std::runtime_error("The sycl backend was not compiled in (ALPAKA_LANG_ONEAPI is off)");
#endif
        case Backend::Auto:
            break;
        }
        throw std::runtime_error("Could not resolve backend");
    }

    Config parseArguments(int argc, char** argv)
    {
        Config config;
        for(int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            std::string inlineValue;
            bool hasInlineValue = false;
            if(arg.rfind("--", 0) == 0)
            {
                auto const separator = arg.find('=');
                if(separator != std::string::npos)
                {
                    inlineValue = arg.substr(separator + 1);
                    arg = arg.substr(0, separator);
                    hasInlineValue = true;
                }
            }

            auto value = [&]() -> std::string
            {
                if(hasInlineValue)
                    return inlineValue;
                if(i + 1 >= argc)
                    throw std::runtime_error("Missing value for option " + arg);
                return argv[++i];
            };

            if(arg == "-h" || arg == "--help")
            {
                config.help = true;
            }
            else if(arg == "-l" || arg == "--list" || arg == "list")
            {
                config.list = true;
            }
            else if(arg == "--csv")
            {
                config.csv = true;
            }
            else if(arg == "--deck")
            {
                config.deck = value();
            }
            else if(arg == "-i" || arg == "--iter")
            {
                config.iterations = parseSize(value(), "--iter");
            }
            else if(arg == "-n" || arg == "--poses")
            {
                config.nposes = parseSize(value(), "--poses");
            }
            else if(arg == "-d" || arg == "--device")
            {
                config.device = parseSize(value(), "--device");
            }
            else if(arg == "--backend")
            {
                auto const parsed = parseBackend(value());
                if(!parsed)
                    throw std::runtime_error("Unknown backend value, expected auto,cpu,omp,cuda,hip,sycl");
                config.backend = *parsed;
            }
            else if(arg == "-p" || arg == "--ppwi" || arg == "-w" || arg == "--wgsize")
            {
                throw std::runtime_error(
                    "alpaka selects the SIMD width automatically; --ppwi/--wgsize are unsupported");
            }
            else
            {
                throw std::runtime_error("Unrecognized argument '" + arg + "' (try '--help')");
            }
        }

        if(config.iterations == 0)
            throw std::runtime_error("--iter must be greater than zero");
        if(config.deck.empty() && !config.help && !config.list)
            throw std::runtime_error("--deck is required (try '--help')");

        return config;
    }
} // namespace

int main(int argc, char** argv)
try
{
    Config config = parseArguments(argc, argv);
    if(config.help)
    {
        printHelp();
        return 0;
    }
    if(config.list)
    {
        listDevices();
        return 0;
    }

    Problem problem = loadProblem(config.deck, config.nposes);

    Backend backend = config.backend;
    if(backend == Backend::Auto)
        backend = resolveAutoBackend();
    config.backend = backend;

    return runBackend(backend, config, problem);
}
catch(std::exception const& error)
{
    std::cerr << "miniBUDE: " << error.what() << '\n';
    return 2;
}
