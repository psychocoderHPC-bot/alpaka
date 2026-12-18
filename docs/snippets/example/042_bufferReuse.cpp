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
#include <vector>

using namespace alpaka;

struct DoubleKernel
{
    ALPAKA_FN_ACC void operator()(onAcc::concepts::Acc auto const& acc, concepts::IMdSpan auto out) const
    {
        for(auto [i] : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{out.getExtents()}))
            out[i] = out[i] * 2.0f;
    }
};

TEMPLATE_LIST_TEST_CASE("reuse a host vector for a device kernel", "[docs]", docs::test::TestBackends)
{
    auto selector = onHost::makeDeviceSelector(TestType::makeDict());
    if(!selector.isAvailable())
        return;

    onHost::Device device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue();

    std::size_t const numElements = 16;

    // BEGIN-TUTORIAL-reuseCall
    // The vector already owns the input data on the host.
    std::vector<float> values(numElements, 1.0f);
    // No explicit allocation kind, so the call tries to reuse the vector storage.
    auto result = onHost::allocOrReuse(device, values, access::readWrite);
    // END-TUTORIAL-reuseCall

    // BEGIN-TUTORIAL-copyInCopyBack
    auto frameSpec = onHost::getFrameSpec(device, exec::anyExecutor, result.getExtents());

    if(result.reusesOriginal())
    {
        // The device addresses the vector storage, so the kernel writes into it directly.
        queue.enqueue(frameSpec, KernelBundle{DoubleKernel{}, result.getView()});
        onHost::wait(queue);
    }
    else
    {
        // The device cannot address the vector storage, so the factory allocated a copy.
        result.copyIn(queue);
        queue.enqueue(frameSpec, KernelBundle{DoubleKernel{}, result.getView()});
        result.copyBack(queue);
        onHost::wait(queue);
    }
    // END-TUTORIAL-copyInCopyBack

    // The vector holds the kernel output on both paths.
    for(auto const& value : values)
        CHECK(value == 2.0f);

    // BEGIN-TUTORIAL-accessModes
    // read: the kernel sees const elements and only copyIn is available.
    auto readOnly = onHost::allocOrReuse(device, values, access::read);
    static_assert(std::same_as<typename decltype(readOnly)::value_type, float const>);
    static_assert(requires { readOnly.copyIn(queue); });
    static_assert(!requires { readOnly.copyBack(queue); });

    // write: the kernel sees mutable elements and only copyBack is available.
    auto writable = onHost::allocOrReuse(device, values, access::write);
    static_assert(std::same_as<typename decltype(writable)::value_type, float>);
    static_assert(!requires { writable.copyIn(queue); });
    static_assert(requires { writable.copyBack(queue); });
    // END-TUTORIAL-accessModes

    alpaka::unused(readOnly, writable);
}
