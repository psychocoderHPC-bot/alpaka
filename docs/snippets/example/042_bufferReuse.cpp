/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 */

#include "docsTest.hpp"

#include <alpaka/alpaka.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

using namespace alpaka;

struct DoubleKernel
{
    ALPAKA_FN_ACC void operator()(onAcc::concepts::Acc auto const& acc, concepts::IMdSpan auto out) const
    {
        for(auto [i] : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{out.getExtents()}))
            out[i] = out[i] * 2.0f;
    }
};

TEMPLATE_LIST_TEST_CASE("reuse a buffer for repeated work", "[docs]", docs::test::TestBackends)
{
    auto selector = onHost::makeDeviceSelector(TestType::makeDict());
    if(!selector.isAvailable())
        return;

    onHost::Device device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue();
    onHost::Device hostDevice = onHost::makeHostDevice();

    std::size_t const numElements = 16;
    onHost::SharedBuffer hostBuffer = onHost::allocHost<float>(numElements);
    for(auto& value : hostBuffer)
        value = 1.0f;

    // BEGIN-TUTORIAL-reuseCall
    // The host device can access the host buffer directly, so the factory
    // reuses its storage instead of allocating a new buffer.
    auto work = onHost::allocOrReuse(hostDevice, hostBuffer, access::readWrite);
    CHECK(work.reusesOriginal());

    // A second request for the same buffer also reuses the storage.
    auto workAgain = onHost::allocOrReuse(hostDevice, hostBuffer, access::readWrite);
    CHECK(workAgain.reusesOriginal());
    // END-TUTORIAL-reuseCall

    // BEGIN-TUTORIAL-copyInCopyBack
    // On a compute device the host buffer is not directly accessible, so the
    // same call allocates device storage. copyIn moves the values to the device.
    auto result = onHost::allocOrReuse(device, hostBuffer, access::readWrite);
    result.copyIn(queue);

    auto frameSpec = onHost::getFrameSpec(device, exec::anyExecutor, result.getExtents());
    queue.enqueue(frameSpec, KernelBundle{DoubleKernel{}, result.getView()});

    // copyBack moves the result back into the host buffer. When the device
    // reused the host buffer, copyIn and copyBack do nothing.
    result.copyBack(queue);
    onHost::wait(queue);
    // END-TUTORIAL-copyInCopyBack

    for(auto const& value : hostBuffer)
        CHECK(value == 2.0f);

    // BEGIN-TUTORIAL-accessModes
    // read: the kernel sees const elements and only copyIn is available.
    auto readOnly = onHost::allocOrReuse(device, hostBuffer, access::read);
    static_assert(std::same_as<typename decltype(readOnly)::value_type, float const>);
    static_assert(requires { readOnly.copyIn(queue); });
    static_assert(!requires { readOnly.copyBack(queue); });

    // write: the kernel sees mutable elements and only copyBack is available.
    auto writable = onHost::allocOrReuse(device, hostBuffer, access::write);
    static_assert(std::same_as<typename decltype(writable)::value_type, float>);
    static_assert(!requires { writable.copyIn(queue); });
    static_assert(requires { writable.copyBack(queue); });
    // END-TUTORIAL-accessModes

    alpaka::unused(readOnly, writable);
}
