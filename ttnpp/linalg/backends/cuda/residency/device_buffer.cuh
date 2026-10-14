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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_DEVICE_BUFFER_CUH
#define PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_DEVICE_BUFFER_CUH

#include <cstdint>
#include <cstddef>

#include "../memory_helper.cuh"

namespace linalg
{
    namespace residency
    {
        template <typename T> 
        class device_buffer
        {
        private:
            T * m_ptr = nullptr;
            std::size_t m_elems = 0;

        public:
            using device_allocator = memory::allocator<T, cuda_backend>;
                
        public:
            device_buffer() noexcept = default;
            device_buffer(device_buffer&& other) noexcept : m_ptr(other.m_ptr), m_elems(other.m_elems)
            {
                other.m_ptr = nullptr;
                other.m_elems = 0;
            }

            device_buffer& operator=(device_buffer&& other) noexcept
            {
                if (this != &other)
                {
                    reset();
                    m_ptr = other.m_ptr;
                    m_elems = other.m_elems;

                    other.m_ptr = nullptr;
                    other.m_elems = 0;
                }
                return *this;
            }
            device_buffer(const device_buffer& other) = delete;
            device_buffer& operator=(const device_buffer& other) = delete;
            ~device_buffer(){reset();}

            void reserve(std::size_t elems)
            {
                //no need to reallocate if the requested size is smaller than the current size 
                if(elems <= m_elems){return;} 

                //attempt to allocate to a temp pointer
                T * temp_ptr = nullptr;
                CALL_AND_HANDLE(temp_ptr = device_allocator::allocate(elems), "Failed to reserve device memory.");
               
                //if the allocation succeeded then deallocate any existing buffer and reallocate
                reset();
                m_elems = elems;
                m_ptr = temp_ptr;
            }

            void reset() noexcept
            {
                if(m_ptr != nullptr){device_allocator::deallocate(m_ptr);}
                m_elems = 0;
                m_ptr = nullptr;
            }

            std::size_t capacity() const noexcept { return m_elems; }
            T* buffer() noexcept { return m_ptr; }
            const T* buffer() const noexcept { return m_ptr; }
        };

        bool empty() const noexcept { return m_ptr == nullptr; }
    }
}

#endif
