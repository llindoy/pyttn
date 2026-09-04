/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

#ifndef PYTTN_BACKENDS_CUDA_HOST_ACCESS_CUH_
#define PYTTN_BACKENDS_CUDA_HOST_ACCESS_CUH_

#include "../../utils/memory_helper.cuh"
#include "residency.cuh"

#include <cstdint>

// TODO: Implement stl allocators (and potentially an aligned allocator) to handle memory rather than the hacky approach I have currently taken.
namespace linalg
{
    namespace host_access_internal
    {
        /*
         * Thread local state backing host_cache_scope.
         *
         * A host_access object caches the host mirror of its device buffer only
         * while a host_cache_scope is active, and only for as long as the epoch
         * that was current when the mirror was filled remains current.  Leaving
         * the outermost scope bumps the epoch, which invalidates every mirror
         * that was filled inside it without needing to touch (or even know
         * about) the objects concerned.
         */
        inline std::size_t &cache_depth()
        {
            static thread_local std::size_t depth = 0;
            return depth;
        }

        inline std::uint64_t &cache_epoch()
        {
            static thread_local std::uint64_t epoch = 1;
            return epoch;
        }

        inline bool cache_scope_active() { return cache_depth() != 0; }

        /*
         * Validity state of a host mirror.
         *
         * This deliberately presents exactly the interface of the plain bool
         * that it replaces (contextual conversion to bool, assignment from
         * bool) so that the existing scalar access idiom in the tensor,
         * tensor_view, tensor_slice and diagonal_matrix cuda specialisations
         *
         *     if(!this->m_copied_from_host){this->from_host();}
         *
         * keeps compiling unchanged while acquiring correct semantics.
         *
         * The previous implementation was a plain bool that, once set, was
         * never cleared again: a buffer that had been read on the host once
         * kept serving the stale mirror for the rest of its life no matter how
         * many kernels wrote to the device buffer in the meantime.  The fix
         * distinguishes two ways in which a mirror comes to be filled.
         *
         *  - An IMPLICIT fill: the guard above found the flag unset and
         *    refilled the mirror on the caller's behalf.  Nobody has made any
         *    promise about the device buffer, so such a mirror is trusted only
         *    for as long as an enclosing host_cache_scope is active.  With no
         *    scope active the mirror is discarded immediately, so every scalar
         *    access re-reads the device.  This is the case that used to go
         *    stale, and it is a debug/inspection path.
         *
         *  - An EXPLICIT fill: a direct call to from_host()/pull_from_device(),
         *    or mark_host_valid().  This is a promise by the caller that it has
         *    just synchronised the mirror and is about to read it, which is the
         *    contract that the existing `X.from_host(); for(i) ... X(i) ...`
         *    call sites throughout ttns_lib already rely on.  Such a mirror is
         *    trusted until it is explicitly invalidated, exactly as before, so
         *    those loops still pay a single transfer.
         *
         * The two are told apart by m_tested: the accessor guard tests the flag
         * immediately before an implicit fill, and nothing else does.  A test
         * that succeeds cannot be followed by a fill and therefore clears the
         * marker again.
         *
         * On top of that sits the residency record of the ALLOCATION the mirror
         * belongs to, when the device buffer is one the registry knows about.
         * A per object flag can only ever narrow the allocation wide state:
         * some other object referring to the same allocation - a view, a slice,
         * or a second reference to the tensor itself - may have had it written
         * to on the device since this object filled its mirror, and only the
         * record knows that.  This is the staleness the per object bool could
         * not see at all.
         *
         * m_valid      - the mirror has been filled and has not been invalidated.
         * m_asserted   - the fill was explicit, so the mirror is trusted outside
         *                a host_cache_scope too.
         * m_epoch      - the cache epoch current when the mirror was filled.
         * m_tested     - a failing accessor guard test has happened and a fill may
         *                be about to follow.
         * m_record     - the allocation's residency record, or nullptr for a
         *                buffer the registry does not know about.  Records are
         *                recycled rather than destroyed, so this is always safe
         *                to dereference.
         * m_record_ser - the serial m_record carried when it was bound.  It
         *                changes if the record is recycled onto a different
         *                allocation or its mirror moves, either of which forces
         *                a refill (which re-resolves) instead of a stale read.
         */
        class cache_flag
        {
        public:
            cache_flag() : m_valid(false), m_asserted(false), m_epoch(0), m_tested(false), m_record(nullptr), m_record_ser(0) {}

            // non marking query; use this everywhere except the accessor guard
            bool valid() const
            {
                if (!m_valid)
                {
                    return false;
                }
                if (m_record != nullptr)
                {
                    if (!m_record->current(m_record_ser) || !m_record->host_valid())
                    {
                        return false;
                    }
                }
                if (m_asserted)
                {
                    return true;
                }
                return cache_scope_active() && m_epoch == cache_epoch();
            }

            // associate the flag with the residency record backing the mirror
            void bind(const residency::record *rec, std::uint64_t serial)
            {
                m_record = rec;
                m_record_ser = serial;
            }

            const residency::record *record() const { return m_record; }

            explicit operator bool() const
            {
                const bool v = valid();
                // only a failing test can be followed by an implicit fill
                m_tested = !v;
                return v;
            }

            cache_flag &operator=(bool v)
            {
                const bool implicit = m_tested;
                m_tested = false;
                m_valid = v;
                m_epoch = cache_epoch();
                m_asserted = (v && !implicit);
                return *this;
            }

            // promise that the mirror tracks the device buffer until it is
            // explicitly invalidated again.
            void assert_valid()
            {
                m_tested = false;
                m_valid = true;
                m_asserted = true;
                m_epoch = cache_epoch();
            }

            // NOTE: deliberately leaves m_tested alone.  Invalidation can happen
            // between a failing accessor test and the fill that follows it (the
            // mirror is reallocated when it needs to grow), and that fill must
            // still be classified as implicit.
            void invalidate()
            {
                m_valid = false;
                m_asserted = false;
            }

            bool asserted() const { return m_asserted; }

        private:
            bool m_valid;
            bool m_asserted;
            std::uint64_t m_epoch;
            mutable bool m_tested;
            const residency::record *m_record;
            std::uint64_t m_record_ser;
        };
    } // namespace host_access_internal

    /*
     * RAII object enabling caching of implicitly filled host mirrors.
     *
     * Scalar access to a cuda backend tensor copies the whole device buffer
     * into a host mirror.  When the mirror is filled implicitly - that is, by
     * the accessor itself rather than by an explicit from_host() call - it is
     * discarded again immediately, because nothing guarantees that the device
     * buffer will not be written to before the next access.  That makes such
     * reads correct but O(buffer) each.
     *
     * Wrap a region in which no device side write to the buffers being read can
     * occur in a host_cache_scope to recover one copy per buffer:
     *
     *     {
     *         linalg::host_cache_scope _cache;
     *         for(size_t i = 0; i < v.size(); ++i){ out << v(i) << " "; }
     *     }
     *
     * (The equivalent, and the idiom already used throughout ttns_lib, is to
     * call v.from_host() once before the loop.)
     *
     * Scopes nest; the mirrors filled inside one are invalidated when the
     * outermost one exits.  The scope is thread local.
     */
    class host_cache_scope
    {
    public:
        host_cache_scope() { ++host_access_internal::cache_depth(); }
        host_cache_scope(const host_cache_scope &) = delete;
        host_cache_scope &operator=(const host_cache_scope &) = delete;
        ~host_cache_scope()
        {
            if (--host_access_internal::cache_depth() == 0)
            {
                ++host_access_internal::cache_epoch();
            }
        }
    };

    /*
     * Host side access to a cuda backend buffer.
     *
     * This is a thin wrapper over the buffer's residency record (residency.cuh)
     * rather than an owner of memory in its own right.  The mirror it hands out
     * belongs to the ALLOCATION, so every object referring to a given device
     * buffer - the tensor, a view of it, each of its slices, and any copy of
     * any of those - sees the same host bytes and the same answer to "has the
     * device been written to since this was last read".  Objects used to mirror
     * their own window independently, which cost one transfer per object and
     * let two of them disagree about the memory they shared.
     *
     * m_host_buffer is the mirror of THIS object's device pointer, that is the
     * allocation's mirror advanced by the object's own byte offset within the
     * allocation, so the accessors that index it from zero keep addressing the
     * elements they always did.
     *
     * A device pointer the registry does not know about - foreign memory
     * wrapped in a tensor_view, or one of the backend's bare cudaMalloc scratch
     * buffers - falls back to a per object mirror allocated here, which is
     * exactly the previous behaviour.  No library allocated tensor takes that
     * path: every buffer that allocator<T, cuda_backend> hands out is
     * registered.
     */
    template <typename T>
    struct host_access
    {
    protected:
        using host_allocator = memory::allocator<T, blas_backend>;
        using pinned_allocator = memory::pinned_host_allocator<T>;
        using host_memtransfer = memory::transfer<cuda_backend, blas_backend>;   // device -> host
        using device_memtransfer = memory::transfer<blas_backend, cuda_backend>; // host -> device

        using host_pointer = T*;
        using device_value_type = typename device_type<T, cuda_backend>::type;
        using device_pointer = device_value_type*;

        // the mirror of this object's device pointer.  NOT owned when it points
        // into a residency record's mirror, which is the usual case.
        mutable T* m_host_buffer;
        mutable size_t m_host_buffer_size;
        mutable host_access_internal::cache_flag m_copied_from_host;
        // whether m_host_buffer is currently page locked
        mutable bool m_host_buffer_pinned;
        // whether newly allocated mirrors should be page locked
        mutable bool m_pinned_requested;

        // fallback mirror for unregistered device pointers; null whenever the
        // registry is serving this object.
        mutable T* m_owned_buffer;
        mutable size_t m_owned_buffer_size;
        // the device pointer m_host_buffer was resolved from, so that the parts
        // of the validity protocol that take no arguments can find the record
        // again.  Null until the first transfer.
        mutable const void* m_device_buffer;

    protected:
        void allocate_host(size_t dim) const
        {
            if(m_owned_buffer == nullptr)
            {
                if(m_pinned_requested)
                {
                    CALL_AND_HANDLE(m_owned_buffer = pinned_allocator::allocate(dim), "Failed to copy from host.  Pinned buffer allocation failed.");
                    m_host_buffer_pinned = true;
                }
                else
                {
                    CALL_AND_HANDLE(m_owned_buffer = host_allocator::allocate(dim), "Failed to copy from host.  Buffer allocation failed.");
                    m_host_buffer_pinned = false;
                }
                m_owned_buffer_size = dim;
            }
            m_host_buffer = m_owned_buffer;
            m_host_buffer_size = m_owned_buffer_size;
        }

        // ensure the fallback mirror exists and is large enough to hold totsize elements
        void prepare_host_buffer(size_t totsize) const
        {
            if(m_owned_buffer != nullptr && (m_owned_buffer_size < totsize || m_host_buffer_pinned != m_pinned_requested))
            {
                release_owned_buffer();
            }
            allocate_host(totsize);
        }

        void release_owned_buffer() const
        {
            if (m_owned_buffer != nullptr)
            {
                if (m_host_buffer == m_owned_buffer)
                {
                    m_host_buffer = nullptr;
                    m_host_buffer_size = 0;
                }
                if(m_host_buffer_pinned)
                {
                    pinned_allocator::deallocate(m_owned_buffer);
                }
                else
                {
                    host_allocator::deallocate(m_owned_buffer);
                }
            }
            m_owned_buffer = nullptr;
            m_owned_buffer_size = 0;
        }

        /*
         * Page buffer's allocation in on the host and point the mirror at it.
         *
         * The transfer moves the WHOLE allocation, not just this object's
         * window: the mirror mirrors the allocation, and filling part of it
         * would leave the rest silently stale for every other object that
         * shares it.  For a tensor that is what used to happen anyway; for a
         * slice it trades a larger first transfer for never having to repeat it
         * across the slices of one parent.
         *
         * Returns false if buffer belongs to no registered allocation.
         */
        bool bind_registry_mirror(device_pointer buffer, size_t totsize) const
        {
            std::size_t avail = 0;
            const residency::record *rec = nullptr;
            std::uint64_t serial = 0;
            void *mirror = nullptr;
            CALL_AND_HANDLE(mirror = residency::registry::acquire_host_mirror(static_cast<const void *>(buffer), &avail, &rec, &serial, totsize * sizeof(T)), "Failed to acquire the host mirror of a device buffer.");
            if (mirror == nullptr)
            {
                return false;
            }
            ASSERT(avail >= totsize * sizeof(T), "Failed to acquire the host mirror of a device buffer.  The buffer extends beyond the allocation it resolved to.");
            // the allocation's mirror supersedes any mirror of our own
            release_owned_buffer();
            m_host_buffer = reinterpret_cast<T *>(mirror);
            m_host_buffer_size = avail / sizeof(T);
            m_host_buffer_pinned = rec->host_pinned;
            m_device_buffer = static_cast<const void *>(buffer);
            m_copied_from_host.bind(rec, serial);
            return true;
        }

    public:
        host_access() : m_host_buffer(nullptr), m_host_buffer_size(0), m_copied_from_host(), m_host_buffer_pinned(false), m_pinned_requested(false), m_owned_buffer(nullptr), m_owned_buffer_size(0), m_device_buffer(nullptr){}
        ~host_access(){clear_host();}

        // Copies start with no mirror resolved.  This is no longer the double
        // free hazard it used to be - the mirror a copy would share is owned by
        // the allocation rather than by either object - but the copy's device
        // pointer is not known here, so there is nothing to resolve against
        // until it first reads.  (The allocation policy is carried over, since
        // it is a property of how the object is used.)
        host_access(const host_access &other) : m_host_buffer(nullptr), m_host_buffer_size(0), m_copied_from_host(), m_host_buffer_pinned(false), m_pinned_requested(other.m_pinned_requested), m_owned_buffer(nullptr), m_owned_buffer_size(0), m_device_buffer(nullptr) {}
        host_access(host_access &&other) : m_host_buffer(other.m_host_buffer), m_host_buffer_size(other.m_host_buffer_size), m_copied_from_host(other.m_copied_from_host), m_host_buffer_pinned(other.m_host_buffer_pinned), m_pinned_requested(other.m_pinned_requested), m_owned_buffer(other.m_owned_buffer), m_owned_buffer_size(other.m_owned_buffer_size), m_device_buffer(other.m_device_buffer)
        {
            other.m_host_buffer = nullptr;
            other.m_host_buffer_size = 0;
            other.m_owned_buffer = nullptr;
            other.m_owned_buffer_size = 0;
            other.m_host_buffer_pinned = false;
            other.m_device_buffer = nullptr;
            other.m_copied_from_host.invalidate();
        }

        host_access &operator=(const host_access &other)
        {
            if (this != &other)
            {
                clear_host();
                m_pinned_requested = other.m_pinned_requested;
            }
            return *this;
        }

        host_access &operator=(host_access &&other)
        {
            if (this != &other)
            {
                clear_host();
                m_host_buffer = other.m_host_buffer;
                m_host_buffer_size = other.m_host_buffer_size;
                m_host_buffer_pinned = other.m_host_buffer_pinned;
                m_pinned_requested = other.m_pinned_requested;
                m_owned_buffer = other.m_owned_buffer;
                m_owned_buffer_size = other.m_owned_buffer_size;
                m_device_buffer = other.m_device_buffer;
                m_copied_from_host = other.m_copied_from_host;
                other.m_host_buffer = nullptr;
                other.m_host_buffer_size = 0;
                other.m_owned_buffer = nullptr;
                other.m_owned_buffer_size = 0;
                other.m_host_buffer_pinned = false;
                other.m_device_buffer = nullptr;
                other.m_copied_from_host.invalidate();
            }
            return *this;
        }

        // Drop this object's view of the mirror.  Only a fallback mirror is
        // freed here; a registry mirror belongs to the allocation and outlives
        // every object that referred to it, up to the point where the buffer is
        // deallocated, which is where the registry frees it.
        void clear_host() const
        {
            release_owned_buffer();
            m_host_buffer = nullptr;
            m_host_buffer_size = 0;
            m_host_buffer_pinned = false;
            m_device_buffer = nullptr;
            m_copied_from_host.bind(nullptr, 0);
            m_copied_from_host.invalidate();
        }

        /*
         * Mirror allocation policy.
         *
         * By default the host mirror is ordinary pageable memory, which is
         * exactly the pre-existing behaviour.  Switching the policy discards
         * any mirror allocated under the old policy; the next transfer
         * reallocates it.  Page locked mirrors are what make the stream taking
         * push_to_device/pull_from_device overloads below genuinely
         * asynchronous, so the residency manager enables this for the buffers
         * that it pages in and out of device memory.
         *
         * For a registered allocation the policy belongs to the allocation, so
         * it is forwarded to the record; the object's own copy of it governs
         * only the fallback mirror.
         */
        void enable_pinned_host(bool enable = true) const
        {
            if(enable != m_pinned_requested)
            {
                m_pinned_requested = enable;
                if (m_device_buffer != nullptr)
                {
                    CALL_AND_RETHROW(residency::registry::set_pinned_mirror(m_device_buffer, enable));
                    m_copied_from_host.invalidate();
                }
                if(m_owned_buffer != nullptr && m_host_buffer_pinned != enable)
                {
                    clear_host();
                }
            }
        }

        bool pinned_host_enabled() const { return m_pinned_requested; }
        bool host_buffer_pinned() const { return m_host_buffer_pinned; }

        T* host_buffer() const { return m_host_buffer; }
        size_t host_buffer_size() const { return m_host_buffer_size; }

        // preallocate the fallback mirror without transferring anything.  A
        // registered allocation's mirror is allocated by the registry on its
        // first host acquire, so there is nothing to reserve for one here.
        void reserve_host(size_t totsize) const
        {
            prepare_host_buffer(totsize);
            m_copied_from_host.invalidate();
        }

        /*
         * Validity protocol.
         *
         * host_valid()        - would a scalar access currently be served from
         *                       the mirror rather than refilling it.  This now
         *                       also fails when the ALLOCATION has been written
         *                       to on the device since the mirror was filled,
         *                       which a per object flag could not see.
         * mark_host_valid()   - promise that the mirror tracks the device
         *                       buffer, so that it may be reused outside a
         *                       host_cache_scope.  Only call this if you know
         *                       that nothing will write to the device buffer
         *                       before the mirror is next read.  A direct call
         *                       to from_host()/pull_from_device() makes the
         *                       same promise implicitly.
         * mark_device_dirty() - declare that the device buffer has been written
         *                       to, discarding the mirror's contents.  This is
         *                       what a device side writer should call if it
         *                       wants to keep an explicitly filled mirror
         *                       honest.  It acts on the whole allocation, since
         *                       the mirror it invalidates is shared.
         * invalidate_host()   - drop THIS object's view of the mirror without
         *                       claiming anything about the device buffer.
         */
        bool host_valid() const { return m_copied_from_host.valid(); }
        void mark_host_valid() const { m_copied_from_host.assert_valid(); }
        void mark_device_dirty() const
        {
            m_copied_from_host.invalidate();
            if (m_device_buffer != nullptr)
            {
                // mark_written rather than acquire_write: the write has already
                // happened, so paging the allocation in would overwrite it.
                CALL_AND_RETHROW(residency::registry::mark_written(m_device_buffer, residency::side::device));
            }
        }
        void invalidate_host() const { m_copied_from_host.invalidate(); }

        /*
         * Device -> host transfer of the whole buffer into the mirror.
         *
         * Called directly this marks the mirror valid until it is explicitly
         * invalidated; reached from a scalar accessor's guard it marks it valid
         * only for the duration of any enclosing host_cache_scope.  See
         * host_access_internal::cache_flag for why.
         *
         * When the allocation is already host resident - because another object
         * sharing it has just read it, or because it lives on the host - this
         * costs no transfer at all.
         */
        void pull_from_device(device_pointer buffer, size_t totsize) const
        {
            bool bound = false;
            CALL_AND_HANDLE(bound = bind_registry_mirror(buffer, totsize), "Retrieving data from host failed.  Error when resolving the residency of the buffer.");
            if (bound)
            {
                m_copied_from_host = true;
                return;
            }
            prepare_host_buffer(totsize);
            CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer), "Retrieving data from host failed.  Error when copying the buffer.");
            m_device_buffer = static_cast<const void *>(buffer);
            m_copied_from_host = true;
        }

        // stream ordered variant.  This does not synchronise: the copy is only
        // complete once the stream has been synchronised (or subsequent work on
        // the same stream has run).  It only genuinely overlaps with other work
        // when the mirror is page locked - see enable_pinned_host above - and
        // for that reason the mirror is NOT marked valid here.  Call
        // mark_host_valid() once the stream has been synchronised.
        //
        // A registered allocation is served by the registry, whose transfers
        // carry synchronous semantics, so in that case the mirror is reported
        // as filled because it genuinely is.
        void pull_from_device(device_pointer buffer, size_t totsize, cudaStream_t stream) const
        {
            bool bound = false;
            CALL_AND_HANDLE(bound = bind_registry_mirror(buffer, totsize), "Retrieving data from host failed.  Error when resolving the residency of the buffer.");
            if (bound)
            {
                m_copied_from_host = true;
                return;
            }
            prepare_host_buffer(totsize);
            if(m_host_buffer_pinned)
            {
                CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer, stream), "Retrieving data from host failed.  Error when asynchronously copying the buffer.");
                m_device_buffer = static_cast<const void *>(buffer);
                m_copied_from_host.invalidate();
            }
            else
            {
                // a pageable copy is staged through a driver bounce buffer and
                // is synchronous with respect to the host anyway, so issue the
                // blocking form and report the mirror as filled.
                CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer), "Retrieving data from host failed.  Error when copying the buffer.");
                m_device_buffer = static_cast<const void *>(buffer);
                m_copied_from_host = true;
            }
        }

        /*
         * Host -> device transfer of the mirror back into the device buffer.
         * The mirror must already have been allocated (and filled) - the caller
         * owns the contents of m_host_buffer.
         *
         * The transfer routes through memory::transfer, which declares the
         * write to the registry, so the allocation ends up device resident.
         */
        void push_to_device(device_pointer buffer, size_t totsize) const
        {
            ASSERT(m_host_buffer != nullptr && m_host_buffer_size >= totsize, "Failed to push host buffer to device.  The host mirror has not been allocated with a sufficient size.");
            CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer), "Pushing data to the device failed.  Error when copying the buffer.");
        }

        // stream ordered variant.  As above this only genuinely overlaps when
        // the mirror is page locked, and does not synchronise.
        void push_to_device(device_pointer buffer, size_t totsize, cudaStream_t stream) const
        {
            ASSERT(m_host_buffer != nullptr && m_host_buffer_size >= totsize, "Failed to push host buffer to device.  The host mirror has not been allocated with a sufficient size.");
            if(m_host_buffer_pinned)
            {
                CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer, stream), "Pushing data to the device failed.  Error when asynchronously copying the buffer.");
            }
            else
            {
                CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer), "Pushing data to the device failed.  Error when copying the buffer.");
            }
        }

        // Deprecated spelling of pull_from_device retained because the tensor,
        // tensor_view, tensor_slice and diagonal_matrix cuda specialisations
        // call it from their from_host() members.
        void _from_host(device_pointer buffer, size_t totsize) const
        {
            CALL_AND_RETHROW(pull_from_device(buffer, totsize));
        }
    };
}

#endif // PYTTN_BACKENDS_CUDA_HOST_ACCESS_CUH_//
