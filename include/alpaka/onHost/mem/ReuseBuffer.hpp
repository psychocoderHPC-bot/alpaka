/* Copyright 2026 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/KernelBundle.hpp"
#include "alpaka/internal/interface.hpp"
#include "alpaka/mem/View.hpp"
#include "alpaka/mem/trait.hpp"
#include "alpaka/onHost/Device.hpp"
#include "alpaka/onHost/Queue.hpp"
#include "alpaka/onHost/mem/ReusePolicy.hpp"
#include "alpaka/onHost/mem/SharedBuffer.hpp"
#include "alpaka/trait.hpp"
#include "alpaka/unused.hpp"

#include <concepts>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace alpaka::onHost::internal
{
    /** The non-owning view describing the source object. */
    template<typename T_Input>
    using ReuseSourceView = decltype(alpaka::makeView(std::declval<T_Input&>()));

    /** The source element type with const-qualification of the source handle preserved. */
    template<typename T_Input>
    using ReuseElement = std::remove_pointer_t<decltype(std::declval<ReuseSourceView<T_Input>&>().data())>;

    /** The source extents type, taken from the non-owning source view. */
    template<typename T_Input>
    using ReuseExtents = decltype(std::declval<ReuseSourceView<T_Input>&>().getExtents());

    /** Kernel-facing value type for the requested access mode. */
    template<typename T_Access, typename T_Input>
    using ReuseValueType = std::conditional_t<
        std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::Read>,
        std::add_const_t<std::remove_const_t<alpaka::GetValueType_t<T_Input>>>,
        std::remove_const_t<alpaka::GetValueType_t<T_Input>>>;

    /** Owner type returned by the ordinary allocator for the enabled backend. */
    template<typename T_Api, typename T_DeviceKind, typename T_Input>
    using ReuseSharedBufferType = decltype(alpaka::onHost::alloc<std::remove_const_t<alpaka::GetValueType_t<T_Input>>>(
        std::declval<alpaka::onHost::Device<T_Api, T_DeviceKind> const&>(),
        std::declval<ReuseExtents<T_Input> const&>()));

    /** Constructs ReuseBuffer instances on behalf of the allocation factories. */
    struct ReuseBufferFactory;
} // namespace alpaka::onHost::internal

namespace alpaka::onHost
{
    /** A host-side buffer that either aliases the source storage or owns a private allocation.
     *
     * The buffer exposes an ordinary alpaka View to kernels. It hides the ownership state from device code: a kernel
     * argument is always a lightweight `BaseView`. The source is kept as a non-owning descriptor for explicit bound
     * transfers. The class is move-only; copying would duplicate the shared ownership of the optional owner.
     *
     * When a deferred factory allocated the storage, copyIn() and copyBack() must be called with the queue that
     * owns the allocation. The buffer does not keep a completion proof, so it conservatively rejects a transfer on
     * any other queue. The private storage may still be used on other queues once the allocation is known to be
     * complete, for example by passing getView() to a kernel enqueued there.
     *
     * The buffer keeps a private handle to the allocating queue and exposes no accessor for it. Once the caller
     * destroys every handle to that queue, no later copyIn() or copyBack() can satisfy the identity check. Keep the
     * allocating queue alive for as long as transfers on the deferred buffer are needed.
     *
     * @tparam T_Api API of the target device the buffer is used on.
     * @tparam T_DeviceKind Device kind of the target device.
     * @tparam T_Access Selected access policy (access::Read, access::Write or access::ReadWrite).
     * @tparam T_Input Source object the buffer shape and storage are derived from.
     */
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename T_Access,
        typename T_Input>
    requires(
        std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::Read>
        || std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::Write>
        || std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::ReadWrite>)
    struct ReuseBuffer
        : public alpaka::View<
              T_Api,
              internal::ReuseValueType<T_Access, T_Input>,
              internal::ReuseExtents<T_Input>,
              alpaka::Alignment<>>
    {
    public:
        using BaseView = alpaka::View<
            T_Api,
            internal::ReuseValueType<T_Access, T_Input>,
            internal::ReuseExtents<T_Input>,
            alpaka::Alignment<>>;
        using OriginalView = internal::ReuseSourceView<T_Input>;
        using SharedBufferType = internal::ReuseSharedBufferType<T_Api, T_DeviceKind, T_Input>;
        using value_type = typename BaseView::value_type;

        ReuseBuffer(ReuseBuffer const&) = delete;
        ReuseBuffer& operator=(ReuseBuffer const&) = delete;
        ReuseBuffer(ReuseBuffer&&) = default;
        ReuseBuffer& operator=(ReuseBuffer&&) = default;

        /** True if the original source storage backs this buffer. */
        [[nodiscard]] bool reusesOriginal() const noexcept
        {
            return !m_buffer.has_value();
        }

        /** Lightweight view for a mutable buffer. */
        [[nodiscard]] BaseView getView() &
        {
            return static_cast<BaseView&>(*this);
        }

        /** Lightweight read-only view for a const buffer. */
        [[nodiscard]] auto getView() const&
        {
            return static_cast<BaseView const&>(*this).getConstView();
        }

        BaseView getView() && = delete;
        BaseView getView() const&& = delete;

        /** Enqueue the original contents into the private allocation, if one exists.
         *
         * A deferred allocation requires @p queue to be the queue that owns it.
         */
        template<alpaka::concepts::QueuePolicyList T_Policies>
        void copyIn(Queue<Device<T_Api, T_DeviceKind>, T_Policies> const& queue)
            requires(!std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::Write>)
        {
            if(m_buffer)
            {
                assertDeferredQueue(queue);
                alpaka::onHost::memcpy(queue, *m_buffer, m_original);
            }
        }

        /** Enqueue the private allocation contents back into the original, if one exists.
         *
         * A deferred allocation requires @p queue to be the queue that owns it.
         */
        template<alpaka::concepts::QueuePolicyList T_Policies>
        void copyBack(Queue<Device<T_Api, T_DeviceKind>, T_Policies> const& queue)
            requires(!std::same_as<std::remove_cvref_t<T_Access>, alpaka::access::Read>)
        {
            if(m_buffer)
            {
                assertDeferredQueue(queue);
                alpaka::onHost::memcpy(queue, m_original, *m_buffer);
            }
        }

    private:
        friend struct internal::ReuseBufferFactory;

        ReuseBuffer(OriginalView original)
            : BaseView{T_Api{}, original.data(), original.getExtents(), original.getPitches(), alpaka::Alignment<>{}}
            , m_original{original}
        {
        }

        ReuseBuffer(OriginalView original, SharedBufferType&& owner)
            : BaseView{T_Api{}, owner.data(), owner.getExtents(), owner.getPitches(), alpaka::Alignment<>{}}
            , m_original{original}
            , m_buffer{std::move(owner)}
        {
        }

        ReuseBuffer(
            OriginalView original,
            SharedBufferType&& owner,
            std::shared_ptr<void const> deferredQueue,
            void const* deferredQueueId)
            : BaseView{T_Api{}, owner.data(), owner.getExtents(), owner.getPitches(), alpaka::Alignment<>{}}
            , m_original{original}
            , m_deferredQueue{std::move(deferredQueue)}
            , m_deferredQueueId{deferredQueueId}
            , m_buffer{std::move(owner)}
        {
        }

        /** Reject a copy on a queue other than the one that owns a deferred allocation. */
        template<typename T_Queue>
        void assertDeferredQueue(T_Queue const& queue) const
        {
            if(m_deferredQueue && static_cast<void const*>(queue.get()) != m_deferredQueueId)
                throw std::invalid_argument(
                    "alpaka::onHost::ReuseBuffer: copyIn/copyBack must use the queue of the deferred allocation");
        }

        OriginalView m_original;
        /** Owning copy of the queue that owns a deferred allocation, null for a synchronous or borrowed result. */
        std::shared_ptr<void const> m_deferredQueue;
        /** Identity of the owned queue implementation; stable because m_deferredQueue keeps it alive. */
        void const* m_deferredQueueId = nullptr;
        std::optional<SharedBufferType> m_buffer;
    };

} // namespace alpaka::onHost

namespace alpaka::onHost::internal
{
    /** Factory access to the private ReuseBuffer constructors. */
    struct ReuseBufferFactory
    {
        template<typename T_Result, typename T_Original>
        static T_Result borrow(T_Original const& original)
        {
            return T_Result{original};
        }

        template<typename T_Result, typename T_Original, typename T_Owner>
        static T_Result own(T_Original const& original, T_Owner&& owner)
        {
            return T_Result{original, std::move(owner)};
        }

        template<typename T_Result, typename T_Original, typename T_Owner, typename T_Queue>
        static T_Result ownDeferred(T_Original const& original, T_Owner&& owner, T_Queue const& queue)
        {
            return T_Result{
                original,
                std::move(owner),
                std::make_shared<T_Queue const>(queue),
                static_cast<void const*>(queue.get())};
        }
    };
} // namespace alpaka::onHost::internal

namespace alpaka::onHost
{
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename T_Access,
        typename T_Input>
    struct MakeAccessibleOnAcc::Op<ReuseBuffer<T_Api, T_DeviceKind, T_Access, T_Input>>
    {
        using Buffer = ReuseBuffer<T_Api, T_DeviceKind, T_Access, T_Input>;

        auto operator()(Buffer& any) const
        {
            return any.getView();
        }

        auto operator()(Buffer const& any) const
        {
            return any.getView();
        }

        // A temporary must never reach a kernel: its owner dies when the enqueue expression ends while an
        // asynchronous kernel may still use the storage.
        auto operator()(Buffer&&) const = delete;
        auto operator()(Buffer const&&) const = delete;
    };
} // namespace alpaka::onHost

namespace alpaka::internal
{
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename T_Access,
        typename T_Input>
    struct GetApi::Op<onHost::ReuseBuffer<T_Api, T_DeviceKind, T_Access, T_Input>>
    {
        inline constexpr auto operator()(auto&& buffer) const
        {
            alpaka::unused(buffer);
            return T_Api{};
        }
    };
} // namespace alpaka::internal
