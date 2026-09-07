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

#ifndef PYTTN_TTNS_LIB_CORE_CAPACITY_BASIS_HPP_
#define PYTTN_TTNS_LIB_CORE_CAPACITY_BASIS_HPP_

#include <cstddef>

namespace ttns
{
    //helper functions for determining the capacity of buffers based on the different resizing procedures.
    namespace capacity_basis
    {
        // The capacity a buffer of a single set buffer
        template <typename NodeAccessor>
        inline std::size_t node_capacity(const NodeAccessor &a, bool full){return full ? a.total_max_capacity() : a.maxcapacity();}

        // The capacity of a multiset buffer
        template <typename NodeAccessor>
        inline std::size_t buffer_capacity(const NodeAccessor &a, bool full){return full ? a.total_max_capacity() : a.buffer_maxcapacity();}
    } // namespace capacity_basis
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_CAPACITY_BASIS_HPP_
