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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_HETEROGENEOUS_BUFFER_CUH
#define PYTTN_LINALG_BACKENDS_CUDA_RESIDENCY_HETEROGENEOUS_BUFFER_CUH

#include <cstdint>
#include <mutex>


#include "compute_scope.hpp"
#include "host_buffer.cuh"
#include "device_buffer.cuh"

namespace linalg
{
    namespace residency
    {
        enum class memory_side : std::uint8_t
        {
            host = 0,
            device = 1
        };

        enum class access_mode : std::uint8_t
        {
            read_only = 0,
            write_only = 1,
            read_write = 2
        };

        enum class coherence_mode : std::uint8_t
        {
            mirrored = 0,
            scratch = 1
        };

        enum class validity : std::uint8_t
        {
            none = 0,
            host = 1,
            device = 2,
            both = 3
        };

        template <typename T>
        class heterogeneous_buffer
        {
        protected:
            mutable std::mutex m_mutex;
            mutable device_buffer<T> m_device;
            mutable host_buffer<T> m_host;

            std::size_t m_size = 0;
            std::size_t m_capacity = 0;

            memory_side m_last_write_side = memory_side::device;
            coherence_mode m_kind = coherence_mode::mirrored;
            validity m_validity = validity::none;
    
        public:
            using device_allocator = memory::allocator<T, cuda_backend>;

        public:
            heterogeneous_buffer() = default;
            heterogeneous_buffer(heterogeneous_buffer const& other) = delete;
            heterogeneous_buffer& operator=(heterogeneous_buffer const& other) = delete;

            heterogeneous_buffer(heterogeneous_buffer&& other) noexcept
            {

            }

            heterogeneous_buffer& operator=(heterogeneous_buffer&& other) noexcept
            {

            }

            ~heterogeneous_buffer(){reset();}

            void reserve(std::size_t nelems)
            {
                
            }

            void resize(std::size_t nelems)
            {
            
            }

            void prepare(compute_side)
            {

            }

            void set_scratch(){set_coherence_mode(coherence_mode::scratch);}
            void set_mirrored(){set_coherence_mode(coherence_mode::mirrored);}

            void set_coherence_mode(coherence_mode mode)
            {
                if(mode == coherence_mode::scratch){m_kind = coherence_mode::scratch;}
                else
                {
                    m_kind = coherence_mode::mirrored;
                    if(m_last_write_side == memory_side::device){m_validity = validity::device;}
                    else{m_validity = validity::host;}
                }    
            }
        };
    }
}

#endif
