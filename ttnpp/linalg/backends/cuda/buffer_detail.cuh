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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_BUFFER_DETAIL_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_BUFFER_DETAIL_CUH_

#include <cstddef>
#include <type_traits>

#include "memory_helper.cuh"

namespace linalg
{
    namespace internal
    {
        //copy nelems elements between two single sided buffers using the transfer type implied by their backends
        template <typename SourceBuffer, typename DestinationBuffer>
        void copy_buffer(const SourceBuffer &src, DestinationBuffer &dest, std::size_t nelems)
        {
            using src_type = std::remove_cv_t<std::remove_reference_t<SourceBuffer>>;
            using dest_type = std::remove_cv_t<std::remove_reference_t<DestinationBuffer>>;
            using transfer_type = memory::transfer<typename src_type::backend, typename dest_type::backend>;

            static_assert(std::is_same_v<typename src_type::value_type, typename dest_type::value_type>, "Source and destination buffers must have the same value type.");

            ASSERT(nelems <= src.capacity(), "The requested copy exceeds the source buffer capacity.");
            ASSERT(nelems <= dest.capacity(), "The requested copy exceeds the destination buffer capacity.");

            if (nelems == 0){return;}
            ASSERT(src.data() != nullptr && dest.data() != nullptr, "Cannot copy to or from a null buffer.");
            CALL_AND_HANDLE(transfer_type::copy(src.data(), nelems, dest.data()), "Failed to copy data between buffers.");
        }
    }
}

#endif
