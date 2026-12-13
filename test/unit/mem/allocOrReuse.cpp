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
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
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

    // ----- contract with algorithms and access modes ---------------------------
    // ReuseBuffer is move-only and is not a data source. Callers pass getView() to algorithms such as transform.
    static_assert(!concepts::IDataSource<ReadBuffer>);
    static_assert(!concepts::IDataSource<WriteBuffer>);
    static_assert(!concepts::IDataSource<ReadWriteBuffer>);

    template<typename T_Access>
    concept AccessAccepted
        = requires { typename onHost::ReuseBuffer<api::Host, deviceKind::Cpu, T_Access, FloatVector>; };

    static_assert(AccessAccepted<access::Read>);
    static_assert(AccessAccepted<access::Write>);
    static_assert(AccessAccepted<access::ReadWrite>);
    static_assert(!AccessAccepted<int>);

    // ----- cross-API reuse gate ------------------------------------------------
    // Plain host memory may back reuse on CPU-like devices even when the device runs another API; every other
    // cross-API pairing is rejected before the accessibility query runs. The deviceKind:: enum uses NvidiaGpu/AmdGpu.
    static_assert(onHost::internal::apiAllowsReuse<api::Host, api::Host, deviceKind::Cpu>());
    static_assert(onHost::internal::apiAllowsReuse<api::Host, api::OneApi, deviceKind::Cpu>());
    static_assert(onHost::internal::apiAllowsReuse<api::Host, api::Host, deviceKind::NumaCpu>());
    static_assert(onHost::internal::apiAllowsReuse<api::Host, api::OneApi, deviceKind::NumaCpu>());
    static_assert(!onHost::internal::apiAllowsReuse<api::Host, api::Cuda, deviceKind::NvidiaGpu>());
    static_assert(onHost::internal::apiAllowsReuse<api::Cuda, api::Cuda, deviceKind::NvidiaGpu>());
    static_assert(!onHost::internal::apiAllowsReuse<api::Cuda, api::OneApi, deviceKind::IntelGpu>());
    static_assert(!onHost::internal::apiAllowsReuse<api::Cuda, api::Hip, deviceKind::AmdGpu>());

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

    struct DoubleSimd
    {
        constexpr auto operator()(concepts::Simd auto const& value) const
        {
            return value + value;
        }
    };

    // A temporary ReuseBuffer must not be converted for kernel use: its owner would die when the enqueue
    // expression ends while an asynchronous kernel may still use the storage. This is the same conversion
    // KernelBundle performs, so a temporary KernelBundle argument is rejected for the same reason.
    // Direct spellings of this member template are not portable: gcc rejects `typename ...::template Op<T>`
    // and nvcc rejects every direct form. Routing through an alias compiles on gcc, clang and nvcc.
    template<class B>
    using AccessOp = onHost::MakeAccessibleOnAcc::Op<std::remove_cvref_t<B>>;

    template<class B>
    concept CanMakeAccessible = requires(B&& buffer) { AccessOp<B>{}(static_cast<B &&>(buffer)); };

    static_assert(!CanMakeAccessible<ReadBuffer>);
    static_assert(!CanMakeAccessible<ReadBuffer const>);
    // The lvalue buffer remains convertible.
    static_assert(CanMakeAccessible<ReadBuffer&>);
    static_assert(CanMakeAccessible<ReadBuffer const&>);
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

TEST_CASE("allocOrReuse view feeds transform", "[mem][allocOrReuse]")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::blocking);

    std::vector<float> input(41u);
    std::iota(input.begin(), input.end(), 1.0f);
    std::vector<float> output(input.size(), 0.0f);

    auto in = onHost::allocOrReuse(device, input, access::read);
    auto out = onHost::allocOrReuse(device, output, access::write);
    REQUIRE(in.reusesOriginal());
    REQUIRE(out.reusesOriginal());

    // transform takes data sources, not the move-only buffer: pass the views.
    onHost::transform(queue, exec::cpuSerial, out.getView(), DoubleSimd{}, in.getView());
    onHost::wait(queue);

    for(std::size_t i = 0; i < input.size(); ++i)
        CHECK(output[i] == 2.0f * input[i]);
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

TEMPLATE_LIST_TEST_CASE("allocOrReuseDeferred rejects a foreign copy queue", "[mem][allocOrReuse]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);
    auto foreignQueue = device.makeQueue(queueKind::blocking);
    if(queue == foreignQueue)
        SKIP(
            "backend shares one queue implementation for two makeQueue calls; the foreign-queue rejection cannot be "
            "exercised");

    std::vector<float> source(31u, 2.0f);
    auto buffer = onHost::allocOrReuseDeferred(queue, source, access::readWrite);

    if(buffer.reusesOriginal())
    {
        // The device addresses the source storage, so no deferred allocation owns a queue.
        CHECK(buffer.getView().data() == source.data());
        // The transfers are no-ops on a borrowed buffer, so a foreign queue is harmless.
        CHECK_NOTHROW(buffer.copyIn(foreignQueue));
        CHECK_NOTHROW(buffer.copyBack(foreignQueue));
        return;
    }

    // A copy of the allocating queue shares its identity and is accepted.
    auto queueCopy = queue;
    CHECK_NOTHROW(buffer.copyIn(queueCopy));
    CHECK_NOTHROW(buffer.copyBack(queueCopy));

    // A deferred miss allocated storage through the queue; transfers must use that same queue.
    CHECK_THROWS_AS(buffer.copyIn(foreignQueue), std::invalid_argument);
    CHECK_THROWS_AS(buffer.copyBack(foreignQueue), std::invalid_argument);
    CHECK_NOTHROW(buffer.copyIn(queue));
    CHECK_NOTHROW(buffer.copyBack(queue));
}

TEMPLATE_LIST_TEST_CASE("allocOrReuseDeferred miss survives destroy before wait", "[mem][allocOrReuse]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    // Non-blocking so the result is destroyed while the transfers and the kernel are still in flight.
    auto queue = device.makeQueue(queueKind::nonBlocking);

    std::vector<float> source(53u);
    std::iota(source.begin(), source.end(), 0.0f);

    {
        auto buffer = onHost::allocOrReuseDeferred(queue, source, access::readWrite);
        if(buffer.reusesOriginal())
            SKIP(
                "allocOrReuseDeferred reused the source on this backend; no deferred allocation is destroyed, so "
                "the destroy-before-wait path is not exercised");
        REQUIRE(!buffer.reusesOriginal());
        auto frameSpec = onHost::getFrameSpec(device, exec::anyExecutor, buffer.getView().getExtents());
        buffer.copyIn(queue);
        queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, buffer});
        buffer.copyBack(queue);
        // buffer is destroyed here, before wait() and before the queue finished.
    }
    onHost::wait(queue);

    for(auto value : source)
        CHECK(value == 7.0f);
}

TEMPLATE_LIST_TEST_CASE(
    "allocOrReuseDeferred rejects a replacement queue after the owner is destroyed",
    "[mem][allocOrReuse]",
    TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);

    using OwnedQueue = decltype(device.makeQueue(queueKind::nonBlocking));
    std::optional<OwnedQueue> owningQueue{device.makeQueue(queueKind::nonBlocking)};
    auto replacementQueue = device.makeQueue(queueKind::nonBlocking);
    if(*owningQueue == replacementQueue)
        SKIP(
            "backend shares one queue implementation for two makeQueue calls; the replacement-queue path cannot be "
            "exercised");

    std::vector<float> source(43u);
    std::iota(source.begin(), source.end(), 0.0f);

    auto buffer = onHost::allocOrReuseDeferred(*owningQueue, source, access::readWrite);
    if(buffer.reusesOriginal())
        SKIP(
            "allocOrReuseDeferred reused the source on this backend; there is no allocating queue to destroy, so "
            "the stale-queue path is not exercised");
    REQUIRE(!buffer.reusesOriginal());

    // Drop the queue object while the buffer keeps the queue identity alive, then ask the separate queue to copy back.
    owningQueue.reset();

    // Best-effort: this compares raw implementation identities, so it can pass by luck when the freed
    // implementation address is not recycled instead of proving that the queue stays pinned.
    try
    {
        buffer.copyBack(replacementQueue);
        FAIL("copyBack on a replacement queue must be rejected after the allocating queue is destroyed");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK(std::string{error.what()}.find("queue") != std::string::npos);
    }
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

TEMPLATE_LIST_TEST_CASE("allocOrReuse automatic reuse hit on backend", "[mem][allocOrReuse]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);

    constexpr std::size_t numElements = 16u;
    Vec<std::size_t, 1u> const extents{numElements};

    // A genuine device allocation is accessible on its own device, so the automatic kind must reuse it.
    auto source = onHost::alloc<float>(device, extents);
    onHost::fill(queue, source, 3.5f);
    onHost::wait(queue);

    // No allocation-kind argument selects allocKind::automatic; the result borrows the source on a hit.
    auto buffer = onHost::allocOrReuse(device, source, access::readWrite);
    REQUIRE(buffer.reusesOriginal());
    REQUIRE(buffer.getView().data() == source.data());

    // The reuse decision must leave the source bytes untouched.
    auto hostResult = onHost::allocHostLike(source);
    onHost::memcpy(queue, hostResult, source);
    onHost::wait(queue);
    for(std::size_t i = 0; i < numElements; ++i)
        REQUIRE(hostResult[i] == 3.5f);

    // Prove the reused storage is usable through a kernel on this backend.
    auto frameSpec = onHost::getFrameSpec(device, exec, buffer.getView().getExtents());
    auto view = buffer.getView();
    queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, view});
    onHost::wait(queue);
    onHost::memcpy(queue, hostResult, source);
    onHost::wait(queue);
    for(std::size_t i = 0; i < numElements; ++i)
        REQUIRE(hostResult[i] == 7.0f);

    // A const source requesting read access follows the same hit path.
    auto constSourceOwner = onHost::alloc<float>(device, extents);
    onHost::fill(queue, constSourceOwner, 1.5f);
    onHost::wait(queue);
    auto const& constSource = constSourceOwner;

    auto readBuffer = onHost::allocOrReuse(device, constSource, access::read);
    REQUIRE(readBuffer.reusesOriginal());
    REQUIRE(readBuffer.getView().data() == constSource.data());

    onHost::memcpy(queue, hostResult, constSource);
    onHost::wait(queue);
    for(std::size_t i = 0; i < numElements; ++i)
        REQUIRE(hostResult[i] == 1.5f);
}

TEMPLATE_LIST_TEST_CASE("allocOrReuse reuse follows device accessibility", "[mem][allocOrReuse]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);

    constexpr std::size_t numElements = 24u;
    std::vector<float> source(numElements);
    std::iota(source.begin(), source.end(), 0.0f);

    // Do not hardcode a backend answer. The device's own accessibility verdict is the contract the factory must
    // follow, so this locks both directions: reuse where the device can address the vector, a copy where it cannot.
    bool const accessible = onHost::isDataAccessible(device, alpaka::makeView(source));
    auto result = onHost::allocOrReuse(device, source, access::readWrite);

    INFO(
        "backend api=" << device.getApi().getName() << " device=" << device.getName() << " executor=" << exec.getName()
                       << ": accessible=" << (accessible ? "true" : "false")
                       << ", reusesOriginal=" << (result.reusesOriginal() ? "true" : "false"));
    REQUIRE(result.reusesOriginal() == accessible);
    if(accessible)
        CHECK(result.getView().data() == source.data());
    else
        CHECK(result.getView().data() != source.data());

    auto frameSpec = onHost::getFrameSpec(device, exec, result.getView().getExtents());
    if(result.reusesOriginal())
    {
        // The result aliases the vector, so the kernel writes the source storage directly.
        queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, result.getView()});
        onHost::wait(queue);
    }
    else
    {
        // The device cannot address the vector: copy in, run the kernel, copy back.
        result.copyIn(queue);
        queue.enqueue(frameSpec, KernelBundle{FillSevenKernel{}, result.getView()});
        result.copyBack(queue);
        onHost::wait(queue);
    }
    for(auto value : source)
        REQUIRE(value == 7.0f);
}
