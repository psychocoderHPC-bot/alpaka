/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

/** @file Tests for onHost::allocOrReuse and onHost::allocOrReuseDeferred. */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

using namespace alpaka;

namespace
{
    // ----- public type-level contract (host device) ---------------------------
    using HostDevice = decltype(onHost::makeHostDevice());
    using HostQueue = decltype(std::declval<HostDevice&>().makeQueue());
    using FloatVector = std::vector<float>;

    template<class D, class S, class... P>
    concept CanReuse
        = requires(D const& device, S& source, P... policies) { onHost::allocOrReuse(device, source, policies...); };

    template<class Q, class S, class... P>
    concept CanReuseDeferred = requires(Q const& queue, S& source, P... policies) {
        onHost::allocOrReuseDeferred(queue, source, policies...);
    };

    template<class B, class Q>
    concept CanCopyIn = requires(B& buffer, Q const& queue) { buffer.copyIn(queue); };

    template<class B, class Q>
    concept CanCopyBack = requires(B& buffer, Q const& queue) { buffer.copyBack(queue); };

    using ReadBuffer = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        access::Read{}));
    using WriteBuffer = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        access::Write{}));
    using ReadWriteBuffer = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        access::ReadWrite{}));

    static_assert(std::same_as<typename ReadBuffer::value_type, float const>);
    static_assert(std::same_as<typename WriteBuffer::value_type, float>);
    static_assert(std::same_as<typename ReadWriteBuffer::value_type, float>);

    static_assert(CanCopyIn<ReadBuffer, HostQueue>);
    static_assert(!CanCopyBack<ReadBuffer, HostQueue>);
    static_assert(!CanCopyIn<WriteBuffer, HostQueue>);
    static_assert(CanCopyBack<WriteBuffer, HostQueue>);
    static_assert(CanCopyIn<ReadWriteBuffer, HostQueue> && CanCopyBack<ReadWriteBuffer, HostQueue>);
    // A device handle is not a queue.
    static_assert(!CanCopyIn<ReadBuffer, HostDevice>);

    static_assert(!std::is_copy_constructible_v<ReadBuffer>);
    static_assert(!std::is_copy_assignable_v<ReadBuffer>);
    static_assert(std::is_move_constructible_v<ReadBuffer>);
    static_assert(std::is_move_assignable_v<ReadBuffer>);
    static_assert(!std::is_trivially_copyable_v<ReadBuffer>);

    static_assert(
        std::same_as<decltype(onHost::makeAccessibleOnAcc(std::declval<ReadBuffer&>())), ReadBuffer::BaseView>);
    static_assert(
        std::same_as<decltype(onHost::makeAccessibleOnAcc(std::declval<WriteBuffer&>())), WriteBuffer::BaseView>);
    static_assert(concepts::KernelArg<ReadBuffer::BaseView>);
    static_assert(concepts::KernelArg<WriteBuffer::BaseView>);

    // ----- policy acceptance through the public factory ------------------------
    static_assert(CanReuse<HostDevice, FloatVector, access::Read>);
    static_assert(CanReuse<HostDevice, FloatVector const, access::Read>);
    static_assert(!CanReuse<HostDevice, FloatVector const, access::Write>);
    static_assert(!CanReuse<HostDevice, FloatVector const, access::ReadWrite>);
    static_assert(!CanReuse<HostDevice, FloatVector>);
    static_assert(!CanReuse<HostDevice, FloatVector, allocKind::Device>);
    static_assert(!CanReuse<HostDevice, FloatVector, access::Read, access::Write>);
    static_assert(!CanReuse<HostDevice, FloatVector, access::Read, allocKind::Device, allocKind::Mapped>);
    static_assert(!CanReuse<HostDevice, std::span<float>, access::Read>);

    using Ordered = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        access::Read{},
        allocKind::Device{}));
    using Reversed = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        allocKind::Device{},
        access::Read{}));
    using Listed = decltype(onHost::allocOrReuse(
        std::declval<HostDevice const&>(),
        std::declval<FloatVector&>(),
        onHost::MemoryPolicyList{allocKind::Device{}, access::Read{}}));
    static_assert(std::same_as<ReadBuffer, Ordered>);
    static_assert(std::same_as<Ordered, Reversed>);
    static_assert(std::same_as<ReadBuffer, Listed>);

    static_assert(CanReuseDeferred<HostQueue, FloatVector, access::Read>);
    static_assert(!CanReuseDeferred<HostQueue, FloatVector, access::Read, allocKind::Device>);
    static_assert(!CanReuseDeferred<HostDevice, FloatVector, access::Read>);

    // ----- kernels -------------------------------------------------------------
    struct FillSevenKernel
    {
        ALPAKA_FN_ACC void operator()(auto const& acc, concepts::IMdSpan auto out) const
        {
            for(auto i : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange(out.getExtents())))
                out[i] = 7.0f;
        }
    };
} // namespace

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

TEST_CASE("allocOrReuse reuses host storage", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> source(64u);
    std::iota(source.begin(), source.end(), 0.0f);

    auto buffer = onHost::allocOrReuse(device, source, access::read);
    STATIC_REQUIRE(std::same_as<typename decltype(buffer)::value_type, float const>);
    REQUIRE(buffer.reusesOriginal());
    // Alias evidence without an allocation counter: the kernel view points at the source storage.
    REQUIRE(buffer.getView().data() == source.data());

    // copyIn on a reuse hit must be a no-op: pre-fill the source and compare after the call.
    auto const snapshot = source;
    buffer.copyIn(queue);
    onHost::wait(queue);
    CHECK(source == snapshot);

    // The view still aliases the same bytes.
    source[7] = 123.0f;
    CHECK(buffer.getView()[7] == 123.0f);
}

TEST_CASE("allocOrReuse reuses an existing alpaka allocation", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto source = onHost::alloc<float>(device, Vec<std::size_t, 1u>{16u});
    for(std::size_t i = 0; i < 16u; ++i)
        source[i] = static_cast<float>(i) + 0.25f;

    auto buffer = onHost::allocOrReuse(device, source, access::readWrite);
    REQUIRE(buffer.reusesOriginal());
    REQUIRE(buffer.getView().data() == source.data());

    // Writing through the reuse result updates the caller-owned allocation directly.
    buffer.getView()[5] = 99.0f;
    CHECK(source[5] == 99.0f);
}

TEST_CASE("allocOrReuse explicit placement always allocates", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> source(90u);
    std::iota(source.begin(), source.end(), 1.0f);

    auto deviceBuffer = onHost::allocOrReuse(device, source, access::read, allocKind::device);
    REQUIRE(!deviceBuffer.reusesOriginal());
    REQUIRE(deviceBuffer.getView().data() != source.data());
    deviceBuffer.copyIn(queue);
    onHost::wait(queue);
    for(size_t i = 0; i < source.size(); ++i)
        CHECK(deviceBuffer.getView()[i] == source[i]);

    auto mappedBuffer = onHost::allocOrReuse(device, source, access::read, allocKind::mapped);
    REQUIRE(!mappedBuffer.reusesOriginal());
    auto unifiedBuffer = onHost::allocOrReuse(device, source, access::read, allocKind::unified);
    REQUIRE(!unifiedBuffer.reusesOriginal());
}

TEST_CASE("allocOrReuse write publishes through copyBack", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> output(40u, -1.0f);
    auto buffer = onHost::allocOrReuse(device, output, access::write, allocKind::device);
    REQUIRE(!buffer.reusesOriginal());

    for(size_t i = 0; i < output.size(); ++i)
        buffer.getView()[i] = static_cast<float>(i) * 2.0f;

    buffer.copyBack(queue);
    onHost::wait(queue);
    for(size_t i = 0; i < output.size(); ++i)
        CHECK(output[i] == static_cast<float>(i) * 2.0f);
}

TEST_CASE("allocOrReuse copies a pitched subview on a miss", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    constexpr std::size_t rows = 7u;
    constexpr std::size_t cols = 13u;
    constexpr std::size_t rowStride = 16u;

    std::vector<float> storage(rows * rowStride, -1.0f);
    for(std::size_t r = 0; r < rows; ++r)
        for(std::size_t c = 0; c < cols; ++c)
            storage[r * rowStride + c] = static_cast<float>(r * 100u + c);

    Vec<std::size_t, 2u> const extents{rows, cols};
    Vec<std::size_t, 2u> const pitches{rowStride * sizeof(float), sizeof(float)};
    auto source = alpaka::makeView(api::host, storage.data(), extents, pitches);

    // Forced allocation: the fresh owner is contiguous, the source stays pitched.
    auto buffer = onHost::allocOrReuse(device, source, access::readWrite, allocKind::device);
    REQUIRE(!buffer.reusesOriginal());

    buffer.copyIn(queue);
    onHost::wait(queue);

    auto view = buffer.getView();
    for(std::size_t r = 0; r < rows; ++r)
        for(std::size_t c = 0; c < cols; ++c)
            view[Vec<std::size_t, 2u>{r, c}] += 1000.0f;

    buffer.copyBack(queue);
    onHost::wait(queue);

    for(std::size_t r = 0; r < rows; ++r)
    {
        for(std::size_t c = 0; c < cols; ++c)
            CHECK(storage[r * rowStride + c] == static_cast<float>(r * 100u + c) + 1000.0f);
        for(std::size_t c = cols; c < rowStride; ++c)
            CHECK(storage[r * rowStride + c] == -1.0f);
    }
}

TEST_CASE("allocOrReuse kernel argument conversion", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> data(50u, 0.0f);
    auto buffer = onHost::allocOrReuse(device, data, access::write);
    REQUIRE(buffer.reusesOriginal());

    STATIC_REQUIRE(
        std::same_as<
            decltype(onHost::makeAccessibleOnAcc(std::declval<decltype(buffer)&>())),
            typename decltype(buffer)::BaseView>);

    auto frameSpec = onHost::getFrameSpec(device, exec::cpuSerial, buffer.getView().getExtents());

    // KernelBundle converts the host buffer to its kernel view.
    queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, buffer});
    onHost::wait(queue);
    for(auto value : data)
        CHECK(value == 7.0f);

    // A pre-converted view is also accepted.
    std::fill(data.begin(), data.end(), 0.0f);
    auto view = buffer.getView();
    queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, view});
    onHost::wait(queue);
    for(auto value : data)
        CHECK(value == 7.0f);
}

TEST_CASE("allocOrReuse empty source is borrowed", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();

    std::vector<float> empty;
    // kind::device would force an allocation for a non-empty range; the borrowed result proves the empty short-cut.
    auto readBuffer = onHost::allocOrReuse(device, empty, access::read, allocKind::device);
    CHECK(readBuffer.reusesOriginal());
    CHECK(readBuffer.getView().getExtents().x() == 0u);

    auto writeBuffer = onHost::allocOrReuse(device, empty, access::write, allocKind::unified);
    CHECK(writeBuffer.reusesOriginal());
}

TEST_CASE("allocOrReuse rejects null data with non-empty extents", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto source = alpaka::makeView(api::host, static_cast<float*>(nullptr), Vec<std::size_t, 1u>{4u});
    CHECK_THROWS_AS(onHost::allocOrReuse(device, source, access::read), std::invalid_argument);
}

TEST_CASE("allocOrReuseDeferred reuses host storage", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> source(32u, 4.0f);
    auto const snapshot = source;

    {
        auto buffer = onHost::allocOrReuseDeferred(queue, source, access::readWrite);
        REQUIRE(buffer.reusesOriginal());
        buffer.copyIn(queue);
        buffer.copyBack(queue);
    }
    onHost::wait(queue);
    CHECK(source == snapshot);
}

TEMPLATE_LIST_TEST_CASE("allocOrReuse forced allocation on backend", "[mem][allocOrReuse]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> source(97u);
    std::iota(source.begin(), source.end(), 0.5f);

    auto buffer = onHost::allocOrReuse(device, source, access::read, allocKind::device);
    REQUIRE(!buffer.reusesOriginal());

    buffer.copyIn(queue);
    auto hostResult = onHost::allocHost<float>(source.size());
    onHost::memcpy(queue, hostResult, buffer.getView());
    onHost::wait(queue);

    for(size_t i = 0; i < source.size(); ++i)
        REQUIRE(hostResult[i] == source[i]);
}
