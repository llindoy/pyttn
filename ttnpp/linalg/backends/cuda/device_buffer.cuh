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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_DEVICE_BUFFER_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_DEVICE_BUFFER_CUH_

#include <cstddef>
#include <utility>

#include "memory_helper.cuh"
#include "buffer_detail.cuh"

namespace linalg
{
    namespace internal
    {
        //an owning, uninitialised device allocation.  Used as one side of the heterogeneous buffer.
        template <typename T>
        class device_buffer
        {
        public:
            using allocator_type = memory::allocator<T, cuda_backend>;
            using backend = cuda_backend;
            using value_type = T;

        private:
            T *m_ptr = nullptr;
            std::size_t m_capacity = 0;

        public:
            device_buffer() noexcept = default;
            device_buffer(device_buffer &&other) noexcept : m_ptr(std::exchange(other.m_ptr, nullptr)), m_capacity(std::exchange(other.m_capacity, 0)) {}
            device_buffer &operator=(device_buffer &&other) noexcept
            {
                if (this != &other)
                {
                    deallocate();
                    m_ptr = std::exchange(other.m_ptr, nullptr);
                    m_capacity = std::exchange(other.m_capacity, 0);
                }
                return *this;
            }
            device_buffer(const device_buffer &) = delete;
            device_buffer &operator=(const device_buffer &) = delete;
            ~device_buffer() { deallocate(); }

            //allocate at least nelems elements, discarding the current contents if a reallocation is needed
            void allocate(std::size_t nelems)
            {
                if (nelems <= m_capacity){return;}
                T *ptr = nullptr;
                CALL_AND_HANDLE(ptr = allocator_type::allocate(nelems), "Failed to allocate device memory.");
                deallocate();
                m_ptr = ptr;
                m_capacity = nelems;
            }

            void deallocate() noexcept
            {
                if (m_ptr != nullptr){allocator_type::deallocate(m_ptr);}
                m_ptr = nullptr;
                m_capacity = 0;
            }

            std::size_t capacity() const noexcept { return m_capacity; }
            bool is_allocated() const noexcept { return m_ptr != nullptr; }
            T *data() noexcept { return m_ptr; }
            const T *data() const noexcept { return m_ptr; }

            void swap(device_buffer &other) noexcept
            {
                std::swap(m_ptr, other.m_ptr);
                std::swap(m_capacity, other.m_capacity);
            }

            template <typename SourceBuffer>
            void copy_from(const SourceBuffer &src, std::size_t nelems)
            {
                CALL_AND_HANDLE(copy_buffer(src, *this, nelems), "Failed to copy into device buffer.");
            }
        };
    }
}

#endif
