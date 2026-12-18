Reusing Buffers
===============

You have a host-side ``std::vector`` that already holds the data, and you want the device to work on it directly.
``alpaka::onHost::allocOrReuse()`` reuses that storage when the target device can address it.
When the device cannot address it, the call allocates a buffer and the caller copies the data to the device and back.

Reusing a Buffer
----------------

Pass the container and exactly one access tag.
The factory returns an ``alpaka::onHost::ReuseBuffer``.
The result borrows the vector storage when the device can use it and owns new storage otherwise.
``reusesOriginal()`` reports which case applies.
A ``true`` result means the returned buffer refers to the vector you passed in.
A ``false`` result means the factory allocated new storage.

  .. literalinclude:: ../../snippets/example/042_bufferReuse.cpp
    :language: cpp
    :start-after: BEGIN-TUTORIAL-reuseCall
    :end-before: END-TUTORIAL-reuseCall
    :dedent:

When Reuse Happens
------------------

Reuse is opportunistic and only happens with the automatic allocation kind.
When the target device can address the vector storage, the call returns a view over it.
The kernel writes into the vector directly and the caller performs no transfer.
When the device cannot address the storage, the call allocates device memory and the caller copies the data in and back.

The allocation kind selects how the factory obtains storage.
``alpaka::allocKind::automatic`` is the default and enables reuse.
``alpaka::allocKind::device``, ``mapped`` and ``unified`` request a specific placement and allocate fresh storage.
An explicit kind therefore skips reuse even when the device could address the vector.

Access Modes
------------

The access mode states how the kernel uses the buffer and limits what the caller may do with it.
Pass exactly one access tag with the container.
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

The example tests ``reusesOriginal()`` and follows one of two paths.
When the device cannot address the vector, ``copyIn(queue)`` moves the input into the allocated storage and ``copyBack(queue)`` moves the result back.
When the buffer aliases the vector, both calls do nothing and the example skips them.
Request the input transfer before the first read.
Request the output transfer before you read the result.
With a non-blocking queue, call ``alpaka::onHost::wait(queue)`` before the host reads the vector.
Each permitted call copies the whole bound region when the storage is separate.
Do not touch a deferred allocation's storage until the allocation has been processed in the queue that created it.
Order later uses by waiting on that queue, by queue dependencies such as ``waitFor()``, or by using the same queue.
The allocated storage itself may still be used on another queue once the allocation has completed.
A deferred call accepts only the automatic kind.
Pass ``result.getView()`` to algorithms such as ``alpaka::onHost::transform()``; the result is move-only and algorithms expect a data source.

  .. literalinclude:: ../../snippets/example/042_bufferReuse.cpp
    :language: cpp
    :start-after: BEGIN-TUTORIAL-copyInCopyBack
    :end-before: END-TUTORIAL-copyInCopyBack
    :dedent:

Lifetime
--------

The caller owns the original vector in every case.
Keep the vector alive until all work that uses it has finished.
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
