/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_BUFFER_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_BUFFER_CUH_

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <utility>

#include "../../linalg_forward_decl.hpp"
#include "../buffer_types.hpp"
#include "../compute_scope.hpp"
#include "host_buffer.cuh"
#include "device_buffer.cuh"

namespace linalg
{
    //An owning heterogeneous buffer with a host and a device side.  Each side is allocated the first time it is
    //accessed.  Accessors return the pointer on the side selected by the active computeScope, transferring data
    //across sides as required by the coherence mode.
    //
    //The size and capacity semantics match std::vector and the blas buffer:
    //  reserve(n)         - grows the capacity, preserving the contents.  The size is unchanged.
    //  resize(n)          - sets the size, preserving the first min(size, n) elements.  New elements are uninitialised.
    //  resize_discard(n)  - sets the size without preserving any contents.  Never copies.
    //  clear()            - sets the size to zero, keeping the allocation.
    //  shrink_to_fit()    - reduces the capacity to the size, preserving the contents.
    //  deallocate()       - releases all memory.
    template <typename T>
    class buffer<T, cuda_backend>
    {
    public:
        using value_type = T;
        using backend = cuda_backend;

    private:
        enum class validity : std::uint8_t
        {
            none = 0,
            host = 1,
            device = 2,
            both = 3
        };

        mutable internal::device_buffer<T> m_device;
        mutable internal::host_buffer<T> m_host;

        std::size_t m_size = 0;
        std::size_t m_capacity = 0;

        host_memory_policy m_host_policy = host_memory_policy::pinned;
        coherence_mode m_coherence = coherence_mode::mirrored;
        mutable validity m_validity = validity::none;

    public:
        explicit buffer(coherence_mode mode = coherence_mode::mirrored, host_memory_policy host_policy = host_memory_policy::pinned) noexcept
            : m_host_policy(host_policy), m_coherence(mode) {}

        buffer(buffer const &other) : m_size(other.m_size), m_capacity(other.m_capacity), m_host_policy(other.m_host_policy), m_coherence(other.m_coherence)
        {
            if (m_size == 0 || other.m_validity == validity::none){return;}

            //only a single valid side is copied, preferring the device
            if (other.valid_on(compute_side::device))
            {
                CALL_AND_HANDLE(m_device.allocate(m_capacity), "Failed to allocate device buffer.");
                CALL_AND_HANDLE(m_device.copy_from(other.m_device, m_size), "Failed to copy device buffer.");
                m_validity = validity::device;
            }
            else
            {
                CALL_AND_HANDLE(m_host.allocate(m_capacity, m_host_policy), "Failed to allocate host buffer.");
                CALL_AND_HANDLE(m_host.copy_from(other.m_host, m_size), "Failed to copy host buffer.");
                m_validity = validity::host;
            }
        }

        buffer &operator=(buffer const &other)
        {
            if (this != &other)
            {
                buffer temp(other);
                swap(temp);
            }
            return *this;
        }

        buffer(buffer &&other) noexcept
            : m_device(std::move(other.m_device)), m_host(std::move(other.m_host)),
              m_size(std::exchange(other.m_size, 0)), m_capacity(std::exchange(other.m_capacity, 0)),
              m_host_policy(other.m_host_policy), m_coherence(other.m_coherence),
              m_validity(std::exchange(other.m_validity, validity::none)) {}

        buffer &operator=(buffer &&other) noexcept
        {
            if (this != &other)
            {
                m_device = std::move(other.m_device);
                m_host = std::move(other.m_host);
                m_size = std::exchange(other.m_size, 0);
                m_capacity = std::exchange(other.m_capacity, 0);
                m_host_policy = other.m_host_policy;
                m_coherence = other.m_coherence;
                m_validity = std::exchange(other.m_validity, validity::none);
            }
            return *this;
        }

        ~buffer() = default;

        void swap(buffer &other) noexcept
        {
            using std::swap;
            m_device.swap(other.m_device);
            m_host.swap(other.m_host);
            swap(m_size, other.m_size);
            swap(m_capacity, other.m_capacity);
            swap(m_host_policy, other.m_host_policy);
            swap(m_coherence, other.m_coherence);
            swap(m_validity, other.m_validity);
        }

        std::size_t size() const noexcept { return m_size; }
        std::size_t capacity() const noexcept { return m_capacity; }
        bool empty() const noexcept { return m_size == 0; }
        bool is_allocated() const noexcept { return m_capacity != 0; }
        coherence_mode coherence() const noexcept { return m_coherence; }
        host_memory_policy host_policy() const noexcept { return m_host_policy; }

        //whether the contents are currently valid on the requested side
        bool valid_on(compute_side side) const noexcept
        {
            if (m_validity == validity::both){return true;}
            return (side == compute_side::host && m_validity == validity::host) || (side == compute_side::device && m_validity == validity::device);
        }

        //whether the contents have been written since the buffer was (re)sized without preserving them
        bool initialised() const noexcept { return m_size == 0 || m_validity != validity::none; }

        //mark the contents as uninitialised without touching memory
        void discard() noexcept { m_validity = validity::none; }

        //whether memory has been allocated on the requested side
        bool allocated_on(compute_side side) const noexcept { return side == compute_side::host ? m_host.is_allocated() : m_device.is_allocated(); }

        void reserve(std::size_t nelems)
        {
            if (nelems <= m_capacity){return;}
            CALL_AND_RETHROW(replace_keeping(nelems));
        }

        void resize(std::size_t nelems)
        {
            if (nelems > m_capacity){CALL_AND_RETHROW(replace_keeping(nelems));}
            m_size = nelems;
        }

        void resize_discard(std::size_t nelems)
        {
            if (nelems > m_capacity)
            {
                m_device.deallocate();
                m_host.deallocate();
                m_capacity = nelems;
            }
            m_size = nelems;
            m_validity = validity::none;
        }

        void clear() noexcept
        {
            m_size = 0;
            m_validity = validity::none;
        }

        void shrink_to_fit()
        {
            if (m_size == m_capacity){return;}
            if (m_size == 0){deallocate(); return;}
            CALL_AND_RETHROW(replace_keeping(m_size));
        }

        void deallocate() noexcept
        {
            m_device.deallocate();
            m_host.deallocate();
            m_size = 0;
            m_capacity = 0;
            m_validity = validity::none;
        }

        void set_host_policy(host_memory_policy policy)
        {
            if (policy == m_host_policy){return;}
            CALL_AND_HANDLE(m_host.change_policy(policy, valid_on(compute_side::host) ? m_size : 0), "Failed to change host memory policy.");
            m_host_policy = policy;
        }

        void set_scratch() noexcept { set_coherence_mode(coherence_mode::scratch); }
        void set_mirrored() noexcept { set_coherence_mode(coherence_mode::mirrored); }

        //switching to scratch mode keeps only the copy on the active side valid
        void set_coherence_mode(coherence_mode mode) noexcept
        {
            if (mode == m_coherence){return;}
            if (mode == coherence_mode::scratch && m_validity == validity::both){set_only_valid(computeScope::active_compute_side());}
            m_coherence = mode;
        }

        //accessors on the active compute side
        const T *read() const { return read(computeScope::active_compute_side()); }
        T *write() { return write(computeScope::active_compute_side()); }
        T *read_write() { return read_write(computeScope::active_compute_side()); }

        //accessors on an explicit side
        const T *read(compute_side side) const
        {
            CALL_AND_RETHROW(prepare(side, access_mode::read_only));
            return pointer_on(side);
        }

        T *write(compute_side side)
        {
            CALL_AND_RETHROW(prepare(side, access_mode::write_only));
            return pointer_on(side);
        }

        T *read_write(compute_side side)
        {
            CALL_AND_RETHROW(prepare(side, access_mode::read_write));
            return pointer_on(side);
        }

        //make the contents valid on side, so that the reads made there by the concurrent bodies of a parallel loop do
        //not allocate or copy this buffer.  Uninitialised contents and the other side of scratch contents are left alone.
        void prepare_read(compute_side side) const
        {
            if (m_size == 0 || m_validity == validity::none || valid_on(side) || m_coherence != coherence_mode::mirrored){return;}
            CALL_AND_RETHROW(prepare(side, access_mode::read_only));
        }

    private:
        T *pointer_on(compute_side side) const noexcept { return side == compute_side::host ? m_host.data() : m_device.data(); }

        void set_only_valid(compute_side side) const noexcept { m_validity = (side == compute_side::host ? validity::host : validity::device); }

        void allocate_side(compute_side side) const
        {
            if (side == compute_side::host){CALL_AND_HANDLE(m_host.allocate(m_capacity, m_host_policy), "Failed to allocate host buffer.");}
            else{CALL_AND_HANDLE(m_device.allocate(m_capacity), "Failed to allocate device buffer.");}
        }

        //reallocate to nelems elements, keeping a single valid copy of the first min(size, nelems) elements.  The side
        //that does not hold the copy is released and will be reallocated when it is next accessed.
        void replace_keeping(std::size_t nelems)
        {
            const std::size_t nkeep = std::min(m_size, nelems);
            internal::device_buffer<T> temp_device;
            internal::host_buffer<T> temp_host;
            validity new_validity = validity::none;

            if (nkeep != 0 && valid_on(compute_side::device))
            {
                CALL_AND_HANDLE(temp_device.allocate(nelems), "Failed to allocate device buffer.");
                CALL_AND_HANDLE(temp_device.copy_from(m_device, nkeep), "Failed to copy device buffer.");
                new_validity = validity::device;
            }
            else if (nkeep != 0 && valid_on(compute_side::host))
            {
                CALL_AND_HANDLE(temp_host.allocate(nelems, m_host_policy), "Failed to allocate host buffer.");
                CALL_AND_HANDLE(temp_host.copy_from(m_host, nkeep), "Failed to copy host buffer.");
                new_validity = validity::host;
            }

            m_device = std::move(temp_device);
            m_host = std::move(temp_host);
            m_capacity = nelems;
            m_size = nkeep;
            m_validity = new_validity;
        }

        void mirror_to(compute_side side) const
        {
            if (side == compute_side::host){CALL_AND_HANDLE(m_host.copy_from(m_device, m_size), "Failed to copy device data to the host.");}
            else{CALL_AND_HANDLE(m_device.copy_from(m_host, m_size), "Failed to copy host data to the device.");}
        }

        //Reading uninitialised contents is an error.  read_write on uninitialised contents is allowed (the contents
        //are simply undefined) so that partial writes through a buffer_view work on a freshly allocated buffer.  The contents
        //of a scratch buffer are uninitialised on the side they were not written on.
        void prepare(compute_side side, access_mode mode) const
        {
            if (m_size == 0){return;}
            PYTTN_ASSERT_IN_PARALLEL_BODY(mode != access_mode::read_only || m_validity == validity::none || valid_on(side),
                                          "A read inside a parallel loop body would copy a buffer to the side it is read on, racing with the other bodies.  Prepare the loop's inputs before it starts.");
            CALL_AND_RETHROW(allocate_side(side));

            switch (mode)
            {
            case access_mode::read_only:
                ASSERT(m_validity != validity::none, "Cannot read an uninitialised buffer.");
                if (!valid_on(side))
                {
                    ASSERT(m_coherence == coherence_mode::mirrored, "Scratch buffer contents are not valid on the requested side.");
                    CALL_AND_RETHROW(mirror_to(side));
                    m_validity = validity::both;
                }
                return;

            case access_mode::write_only:
                set_only_valid(side);
                return;

            case access_mode::read_write:
                //scratch contents never cross sides, so on the other side they are uninitialised, which read_write allows
                if (m_validity != validity::none && !valid_on(side) && m_coherence == coherence_mode::mirrored){CALL_AND_RETHROW(mirror_to(side));}
                set_only_valid(side);
                return;
            }
            RAISE_EXCEPTION("Invalid buffer access mode.");
        }
    };

    template <typename T>
    void swap(buffer<T, cuda_backend> &lhs, buffer<T, cuda_backend> &rhs) noexcept { lhs.swap(rhs); }
}

#endif
