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

#ifndef PYTTN_LINALG_BACKENDS_BUFFER_TYPES_HPP_
#define PYTTN_LINALG_BACKENDS_BUFFER_TYPES_HPP_

#include <cstdint>

namespace linalg
{
    //the side on which an operation is performed
    enum class compute_side : std::uint8_t
    {
        host = 0,
        device = 1
    };

    //how an operation touches a buffer
    enum class access_mode : std::uint8_t
    {
        read_only = 0,
        write_only = 1,
        read_write = 2
    };

    //mirrored buffers are copied across sides on demand, scratch buffers are only ever valid on the side they were written on
    enum class coherence_mode : std::uint8_t
    {
        mirrored = 0,
        scratch = 1
    };

    //the type of host memory used by heterogeneous buffers.  The host side of a buffer is mostly compute scratch, so it is pageable by
    //default: pinning costs far more per allocation than it saves on the (synchronous) transfers through it
    enum class host_memory_policy : std::uint8_t
    {
        pinned = 0,
        pageable = 1
    };
}

#endif
