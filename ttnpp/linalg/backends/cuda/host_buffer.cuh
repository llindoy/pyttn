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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_HOST_BUFFER_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_HOST_BUFFER_CUH_

#include <cstddef>
#include <utility>

#include "../buffer_types.hpp"
#include "memory_helper.cuh"
#include "buffer_detail.cuh"

namespace linalg
{
    namespace internal
    {
        //an owning, uninitialised host allocation in either pinned or pageable memory.  Used as one side of the
        //heterogeneous buffer.
        template <typename T>
        class host_buffer
        {
        public:
            using pageable_allocator = memory::allocator<T, blas_backend>;
            using pinned_allocator = memory::pinned_host_allocator<T>;
            using backend = blas_backend;
            using value_type = T;

        private:
            T *m_ptr = nullptr;
            std::size_t m_capacity = 0;
            host_memory_policy m_policy = host_memory_policy::pinned;

        public:
            host_buffer() noexcept = default;
            host_buffer(host_buffer &&other) noexcept : m_ptr(std::exchange(other.m_ptr, nullptr)), m_capacity(std::exchange(other.m_capacity, 0)), m_policy(other.m_policy) {}
            host_buffer &operator=(host_buffer &&other) noexcept
            {
                if (this != &other)
                {
                    deallocate();
                    m_ptr = std::exchange(other.m_ptr, nullptr);
                    m_capacity = std::exchange(other.m_capacity, 0);
                    m_policy = other.m_policy;
                }
                return *this;
            }
            host_buffer(const host_buffer &) = delete;
            host_buffer &operator=(const host_buffer &) = delete;
            ~host_buffer() { deallocate(); }

            //allocate at least nelems elements with the requested policy, discarding the current contents if a
            //reallocation is needed
            void allocate(std::size_t nelems, host_memory_policy policy)
            {
                if (nelems <= m_capacity && (policy == m_policy || m_ptr == nullptr)){m_policy = policy; return;}
                T *ptr = nullptr;
                CALL_AND_HANDLE(ptr = allocate_raw(nelems, policy), "Failed to allocate host memory.");
                deallocate();
                m_ptr = ptr;
                m_capacity = nelems;
                m_policy = policy;
            }

            //move the allocation to a new policy, keeping the first nkeep elements
            void change_policy(host_memory_policy policy, std::size_t nkeep)
            {
                if (policy == m_policy){return;}
                if (m_ptr == nullptr){m_policy = policy; return;}

                host_buffer temp;
                temp.allocate(m_capacity, policy);
                CALL_AND_HANDLE(temp.copy_from(*this, nkeep), "Failed to copy host data while changing memory policy.");
                swap(temp);
            }

            void deallocate() noexcept
            {
                if (m_ptr != nullptr)
                {
                    if (m_policy == host_memory_policy::pageable){pageable_allocator::deallocate(m_ptr);}
                    else{pinned_allocator::deallocate(m_ptr);}
                }
                m_ptr = nullptr;
                m_capacity = 0;
            }

            host_memory_policy policy() const noexcept { return m_policy; }
            std::size_t capacity() const noexcept { return m_capacity; }
            bool is_allocated() const noexcept { return m_ptr != nullptr; }
            T *data() noexcept { return m_ptr; }
            const T *data() const noexcept { return m_ptr; }

            void swap(host_buffer &other) noexcept
            {
                std::swap(m_ptr, other.m_ptr);
                std::swap(m_capacity, other.m_capacity);
                std::swap(m_policy, other.m_policy);
            }

            template <typename SourceBuffer>
            void copy_from(const SourceBuffer &src, std::size_t nelems)
            {
                CALL_AND_HANDLE(copy_buffer(src, *this, nelems), "Failed to copy into host buffer.");
            }

        private:
            static T *allocate_raw(std::size_t nelems, host_memory_policy policy)
            {
                if (policy == host_memory_policy::pageable){return pageable_allocator::allocate(nelems);}
                return pinned_allocator::allocate(nelems);
            }
        };
    }
}

#endif
