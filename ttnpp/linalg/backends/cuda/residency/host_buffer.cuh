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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_HOST_BUFFER_CUH
#define PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_HOST_BUFFER_CUH

#include <cstdint>
#include <cstddef>

#include "../memory_helper.cuh"

namespace linalg
{
    namespace residency
    {
        enum class host_memory_policy : std::uint8_t
        {
            pinned = 0,
            pageable = 1
        };

        template <typename T> 
        class host_buffer
        {
        private:
            T * m_ptr = nullptr;
            std::size_t m_elems = 0;
            host_memory_policy m_policy = host_memory_policy::pageable;

        public:
            using host_allocator = memory::allocator<T, blas_backend>;
            using pinned_allocator = memory::pinned_host_allocator<T>;
                
        public:
            host_buffer() noexcept = default;
            host_buffer(host_buffer&& other) noexcept : m_ptr(other.m_ptr), m_elems(other.m_elems), m_policy(other.m_policy)
            {
                other.m_ptr = nullptr;
                other.m_elems = 0;
                other.m_policy = host_memory_policy::pageable;
            }

            host_buffer& operator=(host_buffer&& other) noexcept
            {
                if (this != &other)
                {
                    reset();
                    m_ptr = other.m_ptr;
                    m_elems = other.m_elems;
                    m_policy = other.m_policy;

                    other.m_ptr = nullptr;
                    other.m_elems = 0;
                }
                return *this;
            }
            host_buffer(const host_buffer& other) = delete;
            host_buffer& operator=(const host_buffer& other) = delete;
            ~host_buffer(){reset();}

            void reserve(std::size_t elems, host_memory_policy policy = host_memory_policy::pageable)
            {
                //no need to reallocate if the requested size is smaller 
                //than the current size unless we are changing policy
                if(elems <= m_elems && policy == m_policy){return;} 
                if(elems == 0){return;}

                //attempt to allocate to a temp pointer
                T * temp_ptr = nullptr;
                if(policy == host_memory_policy::pageable){CALL_AND_HANDLE(temp_ptr = host_allocator::allocate(elems), "Failed to reserve pageable host memory.");}
                else{CALL_AND_HANDLE(temp_ptr = pinned_allocator::allocate(elems), "Failed to reserve pinned host memory.");}
               
                //if the allocation succeeded then deallocate any existing buffer and reallocate
                reset();
                m_elems = elems;
                m_policy = policy;
                m_ptr = temp_ptr;
            }

            void reset() noexcept
            {
                if(m_ptr != nullptr)
                {
                    if(m_policy == host_memory_policy::pageable){host_allocator::deallocate(m_ptr);}
                    else{pinned_allocator::deallocate(m_ptr);}
                }
                m_elems = 0;
                m_ptr = nullptr;
            }

            host_memory_policy policy() const noexcept { return m_policy; }
            std::size_t capacity() const noexcept { return m_elems; }

            T* buffer() noexcept { return m_ptr; }
            const T* buffer() const noexcept { return m_ptr; }

            bool empty() const noexcept { return m_ptr == nullptr; }
        };
    }
}

#endif
