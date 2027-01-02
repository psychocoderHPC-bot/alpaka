/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

/** @file test if memcpy is working into all direction in a device queue
 *   host -> host (even a GPU device should be able to copy host memory to host memory)
 *   device -> host
 *   host -> device
 *   device -> device
 */

using namespace alpaka;

using DeviceSpecs = std::decay_t<decltype(onHost::getDeviceSpecsFor(onHost::enabledApis))>;

template<typename T_DataType>
void memcpyHostToHostTest(auto& device, alpaka::concepts::Vector auto extents)
{
    auto devQueue = device.makeQueue(queueKind::blocking);

    auto input = onHost::allocHost<T_DataType>(extents);
    auto output = onHost::allocHost<T_DataType>(extents);

    auto host = onHost::makeHostDevice();
    auto hostQueue = host.makeQueue(queueKind::blocking);
    onHost::iota(hostQueue, T_DataType{0}, input);
    onHost::fill(hostQueue, output, T_DataType{42});

    // device queue host->host memcpy
    onHost::memcpy(devQueue, output, input);

    // validate without using the forward iterator
    T_DataType refIotaCounter = 0;
    meta::ndLoopIncIdx(
        extents,
        [&](auto idx)
        {
            REQUIRE(refIotaCounter == output[idx]);
            ++refIotaCounter;
        });
}

template<typename T_DataType>
void memcpyDeviceToHostTest(auto& device, alpaka::concepts::Vector auto extents)
{
    auto devQueue = device.makeQueue(queueKind::blocking);

    auto host = onHost::makeHostDevice();
    auto hostQueue = host.makeQueue(queueKind::blocking);

    auto input = onHost::alloc<T_DataType>(device, extents);
    auto output = onHost::alloc<T_DataType>(host, extents);

    onHost::iota(devQueue, T_DataType{0}, input);
    onHost::fill(hostQueue, output, T_DataType{42});

    // device queue device->host memcpy
    onHost::memcpy(devQueue, output, input);

    // validate without using the forward iterator
    T_DataType refIotaCounter = 0;
    meta::ndLoopIncIdx(
        extents,
        [&](auto idx)
        {
            REQUIRE(refIotaCounter == output[idx]);
            ++refIotaCounter;
        });
}

template<typename T_DataType>
void memcpyHostToDeviceTest(auto& device, alpaka::concepts::Vector auto extents)
{
    auto devQueue = device.makeQueue(queueKind::blocking);

    auto host = onHost::makeHostDevice();
    auto hostQueue = host.makeQueue(queueKind::blocking);

    auto input = onHost::alloc<T_DataType>(host, extents);
    auto output = onHost::alloc<T_DataType>(device, extents);

    onHost::iota(hostQueue, T_DataType{0}, input);
    onHost::fill(devQueue, output, T_DataType{42});

    // device queue host->device memcpy
    onHost::memcpy(devQueue, output, input);

    auto hostOutput = onHost::alloc<T_DataType>(host, extents);
    onHost::memcpy(devQueue, hostOutput, output);

    // validate without using the forward iterator
    T_DataType refIotaCounter = 0;
    meta::ndLoopIncIdx(
        extents,
        [&](auto idx)
        {
            REQUIRE(refIotaCounter == hostOutput[idx]);
            ++refIotaCounter;
        });
}

template<typename T_DataType>
void memcpyHostToDeviceDevice(auto& device, alpaka::concepts::Vector auto extents)
{
    auto devQueue = device.makeQueue(queueKind::blocking);

    auto host = onHost::makeHostDevice();
    auto hostQueue = host.makeQueue(queueKind::blocking);

    auto input = onHost::alloc<T_DataType>(device, extents);
    auto output = onHost::alloc<T_DataType>(device, extents);

    onHost::iota(devQueue, T_DataType{0}, input);
    onHost::fill(devQueue, output, T_DataType{42});

    // device queue device->device memcpy
    onHost::memcpy(devQueue, output, input);

    auto hostOutput = onHost::alloc<T_DataType>(host, extents);
    onHost::memcpy(devQueue, hostOutput, output);

    // validate without using the forward iterator
    T_DataType refIotaCounter = 0;
    meta::ndLoopIncIdx(
        extents,
        [&](auto idx)
        {
            REQUIRE(refIotaCounter == hostOutput[idx]);
            ++refIotaCounter;
        });
}

TEMPLATE_LIST_TEST_CASE("memcopy test", "", DeviceSpecs)
{
    auto deviceSpec = TestType{};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    using DataType = int;

    auto extentMdList = std::make_tuple(
        Vec{17, 19, 23, 29, 31},
        Vec{5, 7, 3, 11},
        Vec{93, 7, 123},
        Vec{5, 7, 4111},
        Vec{5, 7, 3},
        Vec{7, 3},
        Vec{3});

    SECTION("host->host")
    {
        std::apply([&](auto... extents) { (memcpyHostToHostTest<DataType>(device, extents), ...); }, extentMdList);
    }
    SECTION("device->host")
    {
        std::apply([&](auto... extents) { (memcpyDeviceToHostTest<DataType>(device, extents), ...); }, extentMdList);
    }
    SECTION("host->device")
    {
        std::apply([&](auto... extents) { (memcpyHostToDeviceTest<DataType>(device, extents), ...); }, extentMdList);
    }
    SECTION("device->device")
    {
        std::apply([&](auto... extents) { (memcpyHostToDeviceDevice<DataType>(device, extents), ...); }, extentMdList);
    }
}

template<typename T_DataType>
void memcpySubViewTest(auto& copyQueue, auto& destDevice, auto& srcDevice, alpaka::concepts::Vector auto extents)
{
    DYNAMIC_SECTION(
        "extents=" << extents << " copy: " << srcDevice.getApi().getName() << " -> " << destDevice.getApi().getName())
    {
        auto destQueue = destDevice.makeQueue(queueKind::blocking);
        auto srcQueue = srcDevice.makeQueue(queueKind::blocking);

        using IndexType = ALPAKA_TYPEOF(extents)::value_type;
        constexpr uint32_t dim = ALPAKA_TYPEOF(extents)::dim();

        auto negGuard = iotaCVec<IndexType, dim>() + IndexType{1u};
        // times 2 avoid that the negative and positive guard is equal
        auto posGuard = (iotaCVec<IndexType, dim>() + IndexType{1u}) * IndexType{2u};

        /* Increase the size of the input in x dimension to create the buffer with a different pitch in y dimension.
         * This should guard against mixing source and destination pitch in the copy implementation.
         */
        auto inputExtents = extents.rAssign(extents.x() * 9u);
        alpaka::concepts::IBuffer auto inputFull = onHost::alloc<T_DataType>(srcDevice, inputExtents);
        // we use posGuard on the negative side to have different offsets for input and output sub-views
        alpaka::concepts::IView auto input = inputFull.getSubView(posGuard, extents - posGuard - negGuard);
        alpaka::concepts::IBuffer auto outputFull = onHost::alloc<T_DataType>(destDevice, extents);
        alpaka::concepts::IView auto output = outputFull.getSubView(negGuard, extents - negGuard - posGuard);

        alpaka::concepts::IBuffer auto resultFull = onHost::allocHost<T_DataType>(extents);

        onHost::iota(srcQueue, T_DataType{0}, input);
        onHost::fill(destQueue, outputFull, T_DataType{42});
        /* Overwrite the inner part, this is the operation we would like to validate in this test setup.
         * It is operating on subviews.
         */
        onHost::memcpy(copyQueue, output, input);
        // Use copy of the full buffer, this is already validated in a separate test.
        onHost::memcpy(copyQueue, resultFull, outputFull);

        // validate without using the forward iterator
        T_DataType refIotaCounter = 0;
        meta::ndLoopIncIdx(
            extents,
            [&](auto idx)
            {
                // value in the guard region is always 42
                if((idx < negGuard).reduce(std::logical_or{})
                   || (idx >= (extents - posGuard)).reduce(std::logical_or{}))
                    REQUIRE(T_DataType{42} == resultFull[idx]);
                else
                {
                    REQUIRE(refIotaCounter == resultFull[idx]);
                    ++refIotaCounter;
                }
            });
        // check that we touched at least once an inner value
        REQUIRE(refIotaCounter != 0);
    }
}

TEMPLATE_LIST_TEST_CASE("memcopy subview test", "", DeviceSpecs)
{
    auto deviceSpec = TestType{};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    using DataType = int;

    auto extentMdList
        = std::make_tuple(Vec{17}, Vec{17, 19}, Vec{17, 19, 23}, Vec{17, 19, 23, 29}, Vec{17, 19, 23, 29, 31});


    SECTION("host->host")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpySubViewTest<DataType>(copyQueue, host, host, extents), ...); },
            extentMdList);
    }

    SECTION("device->host")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpySubViewTest<DataType>(copyQueue, host, device, extents), ...); },
            extentMdList);
    }

    SECTION("host->device")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpySubViewTest<DataType>(copyQueue, device, host, extents), ...); },
            extentMdList);
    }

    SECTION("device->device")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        std::apply(
            [&](auto... extents) { (memcpySubViewTest<DataType>(copyQueue, device, device, extents), ...); },
            extentMdList);
    }
}

namespace
{
    /** Padding placement for a test view.
     *
     * Packed has no padding, Slab adds padding between 2D slabs, Block3 between 3D blocks, and
     * Rows between individual rows.
     */
    enum class NDLayout
    {
        Packed,
        Slab,
        Block3,
        Rows
    };

    /** Build byte pitches for the requested layout and add padBytes at the layout's padding dimension. */
    template<typename T_DataType>
    auto makeNdPitches(alpaka::concepts::Vector auto const& extents, NDLayout layout, size_t padBytes)
    {
        using VecType = ALPAKA_TYPEOF(extents);
        constexpr uint32_t dim = VecType::dim();
        static_assert(dim >= 2u);

        VecType pitch = VecType::fill(0u);
        pitch[dim - 1u] = sizeof(T_DataType);
        for(uint32_t d = dim - 1u; d > 0u; --d)
            pitch[d - 1u] = extents[d] * pitch[d];

        uint32_t padDim = dim;
        if(layout == NDLayout::Slab && dim >= 3u)
            padDim = dim - 3u;
        else if(layout == NDLayout::Block3 && dim >= 4u)
            padDim = dim - 4u;
        else if(layout == NDLayout::Rows)
            padDim = dim - 2u;

        if(padDim < dim)
        {
            pitch[padDim] = extents[padDim + 1u] * pitch[padDim + 1u] + padBytes;
            for(uint32_t d = padDim; d > 0u; --d)
                pitch[d - 1u] = extents[d] * pitch[d];
        }
        return pitch;
    }

    /** Number of elements from the first view element through the last view element. */
    template<typename T_DataType>
    std::size_t ndStorageElements(
        alpaka::concepts::Vector auto const& extents,
        alpaka::concepts::Vector auto const& pitch)
    {
        constexpr uint32_t dim = ALPAKA_TYPEOF(extents)::dim();
        std::size_t elements = 1u;
        for(uint32_t d = 0u; d < dim; ++d)
        {
            REQUIRE(pitch[d] % sizeof(T_DataType) == 0u);
            elements += (static_cast<std::size_t>(extents[d]) - 1u)
                        * (static_cast<std::size_t>(pitch[d]) / sizeof(T_DataType));
        }
        return elements;
    }

    /** Copy one explicit-pitch view and verify the payload and untouched destination padding. */
    template<typename T_DataType>
    void memcpyNdLayoutTest(
        auto& copyQueue,
        auto& destDevice,
        auto& srcDevice,
        alpaka::concepts::Vector auto extents,
        alpaka::concepts::Vector auto srcPitch,
        alpaka::concepts::Vector auto dstPitch)
    {
        constexpr uint32_t dim = ALPAKA_TYPEOF(extents)::dim();
        static_assert(dim >= 2u);
        static_assert(ALPAKA_TYPEOF(srcPitch)::dim() == dim);
        static_assert(ALPAKA_TYPEOF(dstPitch)::dim() == dim);

        INFO("extents=" << extents << " srcPitch=" << srcPitch << " dstPitch=" << dstPitch);

        auto srcQueue = srcDevice.makeQueue(queueKind::blocking);
        auto dstQueue = destDevice.makeQueue(queueKind::blocking);

        std::size_t const srcElements = ndStorageElements<T_DataType>(extents, srcPitch);
        std::size_t const dstElements = ndStorageElements<T_DataType>(extents, dstPitch);

        auto srcStorage = onHost::alloc<T_DataType>(srcDevice, alpaka::Vec{srcElements});
        auto dstStorage = onHost::alloc<T_DataType>(destDevice, alpaka::Vec{dstElements});

        onHost::iota(srcQueue, T_DataType{0}, srcStorage);
        onHost::fill(dstQueue, dstStorage, T_DataType{42});

        auto srcView = alpaka::makeView(srcDevice, onHost::data(srcStorage), extents, srcPitch);
        auto dstView = alpaka::makeView(destDevice, onHost::data(dstStorage), extents, dstPitch);

        onHost::memcpy(copyQueue, dstView, srcView);

        auto hostSrc = onHost::allocHost<T_DataType>(alpaka::Vec{srcElements});
        auto hostDst = onHost::allocHost<T_DataType>(alpaka::Vec{dstElements});
        onHost::memcpy(copyQueue, hostSrc, srcStorage);
        onHost::memcpy(copyQueue, hostDst, dstStorage);

        auto srcHostView = alpaka::makeView(alpaka::api::host, onHost::data(hostSrc), extents, srcPitch);

        std::vector<T_DataType> expected(dstElements, T_DataType{42});
        std::vector<bool> covered(dstElements, false);
        bool overlap = false;
        meta::ndLoopIncIdx(
            extents,
            [&](auto const& idx)
            {
                std::size_t offset = 0u;
                for(uint32_t d = 0u; d < dim; ++d)
                    offset += static_cast<std::size_t>(idx[d])
                              * (static_cast<std::size_t>(dstPitch[d]) / sizeof(T_DataType));
                if(offset >= dstElements)
                {
                    overlap = true;
                    return;
                }
                if(covered[offset])
                    overlap = true;
                covered[offset] = true;
                expected[offset] = srcHostView[idx];
            });
        REQUIRE(!overlap);
        for(std::size_t i = 0u; i < dstElements; ++i)
            REQUIRE(hostDst[i] == expected[i]);
    }

    /** Run the packed and pitched source/destination layout combinations for one extents tuple. */
    template<typename T_DataType>
    void memcpyNdLayoutScenarios(
        auto& copyQueue,
        auto& destDevice,
        auto& srcDevice,
        alpaka::concepts::Vector auto extents)
    {
        constexpr uint32_t dim = ALPAKA_TYPEOF(extents)::dim();
        static_assert(dim >= 2u);

        auto ext = pCast<std::size_t>(extents);
        std::size_t const padBytes = sizeof(T_DataType) * 3u;

        auto run = [&](NDLayout srcLayout, NDLayout dstLayout)
        {
            auto srcPitch = makeNdPitches<T_DataType>(ext, srcLayout, padBytes);
            auto dstPitch = makeNdPitches<T_DataType>(ext, dstLayout, padBytes);
            memcpyNdLayoutTest<T_DataType>(copyQueue, destDevice, srcDevice, ext, srcPitch, dstPitch);
        };

        // Fully packed source and destination: one flat copy of the whole range.
        run(NDLayout::Packed, NDLayout::Packed);

        if constexpr(dim >= 3u)
        {
            // x and y are packed, z has holes: one contiguous 2D slab per z index.
            run(NDLayout::Packed, NDLayout::Slab);
            run(NDLayout::Slab, NDLayout::Packed);
        }

        if constexpr(dim >= 4u)
        {
            // x, y and z are packed, w has holes: one contiguous 3D block per w index.
            run(NDLayout::Packed, NDLayout::Block3);
            run(NDLayout::Block3, NDLayout::Packed);
            run(NDLayout::Block3, NDLayout::Slab);
        }

        // Holes in the fastest dimension: only a single row is contiguous.
        run(NDLayout::Packed, NDLayout::Rows);
        run(NDLayout::Rows, NDLayout::Packed);

        if constexpr(dim >= 3u)
        {
            run(NDLayout::Slab, NDLayout::Rows);
            run(NDLayout::Rows, NDLayout::Slab);
        }
    }
} // namespace

/** Copy N-D views with packed and pitched layouts and verify all elements and padding.
 *
 * Covers 2D to 5D, all host/device copy directions, and differing source and destination pitches.
 */
TEMPLATE_LIST_TEST_CASE("memcopy N-D contiguous vs pitched test", "", DeviceSpecs)
{
    auto deviceSpec = TestType{};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    using DataType = int;

    auto extentMdList = std::make_tuple(Vec{11, 13}, Vec{7, 5, 9}, Vec{5, 3, 7, 11}, Vec{3, 4, 5, 4, 7});

    SECTION("host->host")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpyNdLayoutScenarios<DataType>(copyQueue, host, host, extents), ...); },
            extentMdList);
    }
    SECTION("device->device")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        std::apply(
            [&](auto... extents) { (memcpyNdLayoutScenarios<DataType>(copyQueue, device, device, extents), ...); },
            extentMdList);
    }
    SECTION("host->device")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpyNdLayoutScenarios<DataType>(copyQueue, device, host, extents), ...); },
            extentMdList);
    }
    SECTION("device->host")
    {
        auto copyQueue = device.makeQueue(queueKind::blocking);
        auto host = onHost::makeHostDevice();
        std::apply(
            [&](auto... extents) { (memcpyNdLayoutScenarios<DataType>(copyQueue, host, device, extents), ...); },
            extentMdList);
    }
}
