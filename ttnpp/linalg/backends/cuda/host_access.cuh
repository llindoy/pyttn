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
        // Whether the host buffer of a host_access object currently reflects
        // its device buffer.  For a registry mirror the answer is the
        // registry's: the bound record must still be the same allocation and
        // its host side must be valid (the serial changes on either event).
        // For an owned fallback buffer the flag only stays set when it was
        // asserted explicitly (mark_host_valid); an implicit fill is used once.
        class cache_flag
        {
        public:
            cache_flag() : m_valid(false), m_asserted(false), m_tested(false), m_record(nullptr), m_record_ser(0) {}

            bool valid() const
            {
                if (!m_valid){return false;}
                if (m_record != nullptr){return m_record->current(m_record_ser) && m_record->host_valid();}
                return m_asserted;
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
                m_tested = !v;
                return v;
            }

            cache_flag &operator=(bool v)
            {
                const bool implicit = m_tested;
                m_tested = false;
                m_valid = v;
                m_asserted = (v && !implicit);
                return *this;
            }

            void assert_valid()
            {
                m_tested = false;
                m_valid = true;
                m_asserted = true;
            }

            void invalidate()
            {
                m_valid = false;
                m_asserted = false;
            }

            bool asserted() const { return m_asserted; }

        private:
            bool m_valid;
            bool m_asserted;
            mutable bool m_tested;
            const residency::record *m_record;
            std::uint64_t m_record_ser;
        };
    } // namespace host_access_internal

    //host side access to a cuda buffer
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

        // the mirror of this objects device pointer
        mutable T* m_host_buffer;
        mutable size_t m_host_buffer_size;
        mutable host_access_internal::cache_flag m_copied_from_host;

        //whether the buffer is pinned
        mutable bool m_host_buffer_pinned;
        //whether new buffers should be pinned
        mutable bool m_pinned_requested;

        // fallback for device tensors that aren't owned elsewhere
        mutable T* m_owned_buffer;
        mutable size_t m_owned_buffer_size;
        // the device pointer the host buffer mirrors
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

        void prepare_host_buffer(size_t totsize) const
        {
            if(m_owned_buffer != nullptr && (m_owned_buffer_size < totsize || m_host_buffer_pinned != m_pinned_requested)){release_owned_buffer();}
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
                if(m_host_buffer_pinned){pinned_allocator::deallocate(m_owned_buffer);}
                else{host_allocator::deallocate(m_owned_buffer);}
            }
            m_owned_buffer = nullptr;
            m_owned_buffer_size = 0;
        }

        // Point the mirror at the registry's host copy of the device buffer,
        // paging it in if needed.  Goes through the same cached lookup as the
        // backend operations, so repeated element access is a few compares.
        // Returns false if the buffer is not a registered device allocation.
        bool bind_registry_mirror(device_pointer buffer, size_t totsize) const
        {
            // Element access runs outside any node scope, where the device is the
            // authority.  The registry's mirror is used only when the host copy is
            // already valid (the buffer was last written inside a host scope), in
            // which case the read is free.  Otherwise the data is pulled with a
            // plain copy into this object's own buffer: a device read-back never
            // creates a registry mirror, so a pure device run (threshold 0) leaves
            // the registry untouched even in a process that has already run
            // heterogeneous work, and a process that never has skips the registry
            // entirely.
            if (!residency::detail::heterogeneous_enabled().load(std::memory_order_relaxed)){return false;}
            if (residency::registry::host_mirror_if_valid(static_cast<const void *>(buffer), totsize * sizeof(T)) == nullptr){return false;}
            residency::handle h;
            CALL_AND_HANDLE(h = residency::acquire_handle(static_cast<const void *>(buffer), totsize * sizeof(T), residency::side::host, residency::access::read), "Failed to acquire the host mirror of a device buffer.");
            if (h.ptr == nullptr){return false;}
            ASSERT(h.avail >= totsize * sizeof(T), "Failed to acquire the host mirror of a device buffer.  The buffer extends beyond the allocation it resolved to.");
            release_owned_buffer();
            m_host_buffer = reinterpret_cast<T *>(h.ptr);
            m_host_buffer_size = h.avail / sizeof(T);
            m_host_buffer_pinned = h.rec->host_pinned;
            m_device_buffer = static_cast<const void *>(buffer);
            m_copied_from_host.bind(h.rec, h.serial);
            return true;
        }

    public:
        host_access() : m_host_buffer(nullptr), m_host_buffer_size(0), m_copied_from_host(), m_host_buffer_pinned(false), m_pinned_requested(false), m_owned_buffer(nullptr), m_owned_buffer_size(0), m_device_buffer(nullptr){}
        ~host_access(){clear_host();}

        // Copies start off with no mirroring set up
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
            if (this != &other){clear_host(); m_pinned_requested = other.m_pinned_requested;}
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

        // get rid of the mirror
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

        //mirror allocation policy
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
                if(m_owned_buffer != nullptr && m_host_buffer_pinned != enable){clear_host();}
            }
        }

        bool pinned_host_enabled() const { return m_pinned_requested; }
        bool host_buffer_pinned() const { return m_host_buffer_pinned; }

        T* host_buffer() const { return m_host_buffer; }
        size_t host_buffer_size() const { return m_host_buffer_size; }

        // preallocate the fallback mirror
        void reserve_host(size_t totsize) const
        {
            prepare_host_buffer(totsize);
            m_copied_from_host.invalidate();
        }

        bool host_valid() const { return m_copied_from_host.valid(); }          //check if the host is currently valid
        void mark_host_valid() const { m_copied_from_host.assert_valid(); }     //mark that the host is valid
        void mark_device_dirty() const                                          //mark that the device has been written to
        {
            m_copied_from_host.invalidate();
            if (m_device_buffer != nullptr){CALL_AND_RETHROW(residency::registry::mark_written(m_device_buffer, residency::side::device));}
        }
        void invalidate_host() const { m_copied_from_host.invalidate(); }       //mark the host buffer as invalid without doing anything to the device buffer

        //device to host transfer of the buffer
        void pull_from_device(device_pointer buffer, size_t totsize) const
        {
            bool bound = false;
            CALL_AND_HANDLE(bound = bind_registry_mirror(buffer, totsize), "Retrieving data from host failed.  Error when resolving the residency of the buffer.");
            if (bound){m_copied_from_host = true;return;}
            prepare_host_buffer(totsize);
            CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer), "Retrieving data from host failed.  Error when copying the buffer.");
            m_device_buffer = static_cast<const void *>(buffer);
            m_copied_from_host = true;
        }

        // device to host transfer of the buffer with cuda stream
        void pull_from_device(device_pointer buffer, size_t totsize, cudaStream_t stream) const
        {
            bool bound = false;
            CALL_AND_HANDLE(bound = bind_registry_mirror(buffer, totsize), "Retrieving data from host failed.  Error when resolving the residency of the buffer.");
            if (bound){m_copied_from_host = true;return;}
            prepare_host_buffer(totsize);
            if(m_host_buffer_pinned)
            {
                CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer, stream), "Retrieving data from host failed.  Error when asynchronously copying the buffer.");
                m_device_buffer = static_cast<const void *>(buffer);
                m_copied_from_host.invalidate();
            }
            else
            {
                CALL_AND_HANDLE(host_memtransfer::copy(buffer, totsize, m_host_buffer), "Retrieving data from host failed.  Error when copying the buffer.");
                m_device_buffer = static_cast<const void *>(buffer);
                m_copied_from_host = true;
            }
        }

        //host to device transfer
        void push_to_device(device_pointer buffer, size_t totsize) const
        {
            ASSERT(m_host_buffer != nullptr && m_host_buffer_size >= totsize, "Failed to push host buffer to device.  The host mirror has not been allocated with a sufficient size.");
            CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer), "Pushing data to the device failed.  Error when copying the buffer.");
        }

        // host to device transfer with cuda stream
        void push_to_device(device_pointer buffer, size_t totsize, cudaStream_t stream) const
        {
            ASSERT(m_host_buffer != nullptr && m_host_buffer_size >= totsize, "Failed to push host buffer to device.  The host mirror has not been allocated with a sufficient size.");
            if(m_host_buffer_pinned){CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer, stream), "Pushing data to the device failed.  Error when asynchronously copying the buffer.");}
            else{CALL_AND_HANDLE(device_memtransfer::copy(m_host_buffer, totsize, buffer), "Pushing data to the device failed.  Error when copying the buffer.");}
        }
    };
}

#endif // PYTTN_BACKENDS_CUDA_HOST_ACCESS_CUH_//
