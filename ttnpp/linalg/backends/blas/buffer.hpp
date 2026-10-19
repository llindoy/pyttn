/**
 * This file is part of the pyTTN package.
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

#ifndef PYTTN_LINALG_BACKENDS_BLAS_BUFFER_HPP_
#define PYTTN_LINALG_BACKENDS_BLAS_BUFFER_HPP_

#include <cstddef>
#include <utility>
#include <algorithm>

#include "../../linalg_forward_decl.hpp"
#include "../buffer_types.hpp"
#include "../compute_scope.hpp"
#include "memory_helper.hpp"

namespace linalg
{
    //An owning host buffer.  It exposes the same interface as the heterogeneous cuda buffer, with every access
    //returning the host pointer regardless of the active computeScope.  Coherence modes and host memory policies
    //are accepted and ignored.
    //
    //The size and capacity semantics match std::vector and the cuda buffer:
    //  reserve(n)         - grows the capacity, preserving the contents.  The size is unchanged.
    //  resize(n)          - sets the size, preserving the first min(size, n) elements.  New elements are uninitialised.
    //  resize_discard(n)  - sets the size without preserving any contents.  Never copies.
    //  clear()            - sets the size to zero, keeping the allocation.
    //  shrink_to_fit()    - reduces the capacity to the size, preserving the contents.
    //  deallocate()       - releases all memory.
    template <typename T>
    class buffer<T, blas_backend>
    {
    public:
        using value_type = T;
        using backend = blas_backend;
        using allocator_type = memory::allocator<T, blas_backend>;
        using transfer_type = memory::transfer<blas_backend, blas_backend>;

    private:
        T *m_ptr = nullptr;
        std::size_t m_size = 0;
        std::size_t m_capacity = 0;

    public:
        explicit buffer(coherence_mode = coherence_mode::mirrored, host_memory_policy = host_memory_policy::pinned) noexcept {}

        buffer(buffer const &other)
        {
            if (other.m_size == 0){return;}
            CALL_AND_RETHROW(allocate(other.m_size));
            CALL_AND_HANDLE(transfer_type::copy(other.m_ptr, other.m_size, m_ptr), "Failed to copy buffer.");
            m_size = other.m_size;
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

        buffer(buffer &&other) noexcept : m_ptr(std::exchange(other.m_ptr, nullptr)), m_size(std::exchange(other.m_size, 0)), m_capacity(std::exchange(other.m_capacity, 0)) {}
        buffer &operator=(buffer &&other) noexcept
        {
            if (this != &other)
            {
                deallocate();
                m_ptr = std::exchange(other.m_ptr, nullptr);
                m_size = std::exchange(other.m_size, 0);
                m_capacity = std::exchange(other.m_capacity, 0);
            }
            return *this;
        }

        ~buffer() noexcept { deallocate(); }

        void swap(buffer &other) noexcept
        {
            using std::swap;
            swap(m_ptr, other.m_ptr);
            swap(m_size, other.m_size);
            swap(m_capacity, other.m_capacity);
        }

        std::size_t size() const noexcept { return m_size; }
        std::size_t capacity() const noexcept { return m_capacity; }
        bool empty() const noexcept { return m_size == 0; }
        bool is_allocated() const noexcept { return m_capacity != 0; }
        coherence_mode coherence() const noexcept { return coherence_mode::mirrored; }
        host_memory_policy host_policy() const noexcept { return host_memory_policy::pageable; }

        bool valid_on(compute_side side) const noexcept { return side == compute_side::host; }
        bool initialised() const noexcept { return true; }
        void discard() noexcept {}
        bool allocated_on(compute_side side) const noexcept { return side == compute_side::host && m_ptr != nullptr; }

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
                deallocate();
                CALL_AND_RETHROW(allocate(nelems));
            }
            m_size = nelems;
        }

        void clear() noexcept { m_size = 0; }

        void shrink_to_fit()
        {
            if (m_size == m_capacity){return;}
            if (m_size == 0){deallocate(); return;}
            CALL_AND_RETHROW(replace_keeping(m_size));
        }

        void deallocate() noexcept
        {
            if (m_ptr != nullptr){allocator_type::deallocate(m_ptr);}
            m_ptr = nullptr;
            m_size = 0;
            m_capacity = 0;
        }

        void set_host_policy(host_memory_policy) noexcept {}
        void set_scratch() noexcept {}
        void set_mirrored() noexcept {}
        void set_coherence_mode(coherence_mode) noexcept {}

        const T *read() const noexcept { return m_ptr; }
        T *write() noexcept { return m_ptr; }
        T *read_write() noexcept { return m_ptr; }

        const T *read(compute_side) const noexcept { return m_ptr; }
        void prepare_read(compute_side) const noexcept {}
        T *write(compute_side) noexcept { return m_ptr; }
        T *read_write(compute_side) noexcept { return m_ptr; }

    private:
        void allocate(std::size_t nelems)
        {
            if (nelems == 0){return;}
            CALL_AND_HANDLE(m_ptr = allocator_type::allocate(nelems), "Failed to allocate buffer memory.");
            m_capacity = nelems;
        }

        void replace_keeping(std::size_t nelems)
        {
            const std::size_t nkeep = std::min(m_size, nelems);
            buffer temp;
            CALL_AND_RETHROW(temp.allocate(nelems));
            if (nkeep != 0){CALL_AND_HANDLE(transfer_type::copy(m_ptr, nkeep, temp.m_ptr), "Failed to copy data while reallocating buffer.");}
            temp.m_size = nkeep;
            swap(temp);
        }
    };

    template <typename T>
    void swap(buffer<T, blas_backend> &lhs, buffer<T, blas_backend> &rhs) noexcept { lhs.swap(rhs); }
}

#endif
