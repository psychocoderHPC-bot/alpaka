Reusing Buffers
===============

Applications run the same computation many times with buffers of the same type and size.
Allocating a new buffer for each run costs time.
``alpaka::onHost::allocOrReuse()`` uses the storage you already have and reuses it when the target device can access it.
When the target cannot access it, the call allocates a buffer as usual.

Reusing a Buffer
----------------

Pass a named buffer, a view or a container together with the access mode.
The factory returns an ``alpaka::onHost::ReuseBuffer``.
The result owns the storage when the factory allocated it, and borrows the original storage otherwise.
``reusesOriginal()`` reports which case applies.
A ``true`` result means the returned buffer refers to the storage you passed in.
A ``false`` result means the factory allocated new storage.

  .. literalinclude:: ../../snippets/example/042_bufferReuse.cpp
    :language: cpp
    :start-after: BEGIN-TUTORIAL-reuseCall
    :end-before: END-TUTORIAL-reuseCall
    :dedent:

The host device and the host buffer share memory, so both results refer to the buffer and ``reusesOriginal()`` returns ``true``.
On an accelerator the same code allocates device storage, because the host buffer is not directly accessible from the device.

When Reuse Happens
------------------

Reuse is opportunistic.
A call reuses storage only when the requested allocation kind is ``alpaka::allocKind::automatic`` and the source is accessible on the target device.
Otherwise the call allocates.
The call does not fail when reuse is impossible.

The allocation kind selects how the factory obtains storage.
The default, ``alpaka::allocKind::automatic``, reuses any storage that the target can access directly and otherwise calls ``alpaka::onHost::alloc()``.
``alpaka::allocKind::device``, ``mapped`` and ``unified`` request a specific placement.
Each kind allocates fresh storage with the matching allocation function instead of reusing the source.
An explicit placement therefore forces an allocation whenever the source holds data.

Access Modes
------------

The access mode states how the kernel uses the buffer and limits what the caller may do with it.
``alpaka::access::read`` gives the kernel a ``T const`` element type.
Only ``copyIn()`` is available for a read buffer, and ``copyBack()`` is removed from the overload set.
``alpaka::access::write`` gives the kernel a mutable element type.
Only ``copyBack()`` is available, so the kernel must define every element it returns.
``alpaka::access::readWrite`` allows both transfers.
The request carries the access mode; the container type does not set it.
A mutable container passed with ``read`` still produces a read-only kernel view.

  .. literalinclude:: ../../snippets/example/042_bufferReuse.cpp
    :language: cpp
    :start-after: BEGIN-TUTORIAL-accessModes
    :end-before: END-TUTORIAL-accessModes
    :dedent:

Copying Data In and Out
-----------------------

When the factory allocated separate storage, ``copyIn(queue)`` copies the original values into it and ``copyBack(queue)`` copies the result back.
Both calls do nothing when the buffer aliases the original, so the same kernel runs on every backend.
Request the input transfer before the first read.
Request the output transfer before you read the result.
With a non-blocking queue, call ``alpaka::onHost::wait(queue)`` before the host reads the original buffer.
Each permitted call copies the whole bound region when the storage is separate.
When a deferred allocation owns the storage, both calls must run on the queue that created the allocation, and the buffer rejects any other queue.
The allocated storage itself may still be used on another queue once the allocation has completed.
Pass ``result.getView()`` to algorithms such as ``alpaka::onHost::transform()``; the result is move-only and algorithms expect a data source.

  .. literalinclude:: ../../snippets/example/042_bufferReuse.cpp
    :language: cpp
    :start-after: BEGIN-TUTORIAL-copyInCopyBack
    :end-before: END-TUTORIAL-copyInCopyBack
    :dedent:

Lifetime
--------

The caller owns the original buffer in every case.
Keep a container, array or view alive until all work that uses it has finished.
Keep the returned ``ReuseBuffer`` alive while a kernel or a transfer uses its storage.
A deferred allocation may leave scope after the last ordered submission, and its allocator releases the storage after the queue has finished.
Neither the buffer nor its destructor copies data back or waits on its own.

Complete Source File
--------------------

.. raw:: html

   <details class="full-source">
   <summary>042_bufferReuse.cpp</summary>

.. filteredliteralinclude:: ../../snippets/example/042_bufferReuse.cpp
   :language: cpp
   :linenos:

.. raw:: html

   </details>
   <br/>
