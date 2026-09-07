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

#ifndef PYTTN_LINALG_TENSOR_DENSE_TENSOR_PRINT_UTILS_HPP_
#define PYTTN_LINALG_TENSOR_DENSE_TENSOR_PRINT_UTILS_HPP_

#include <type_traits>
#include <cstdlib>
#include <cstdint>

// TODO: Implement stl allocators (and potentially an aligned allocator) to handle memory rather than the hacky approach I have currently taken.
namespace linalg
{
    namespace internal
    {
        template <typename Int, typename size_type>
        static inline constexpr typename std::enable_if<std::is_unsigned<Int>::value && std::is_unsigned<size_type>::value, bool>::type compare_bounds(const Int &i, const size_type &bounds) { return i < bounds; }

        template <typename Int, typename size_type>
        static inline constexpr typename std::enable_if<std::is_integral<Int>::value && !std::is_unsigned<Int>::value && std::is_unsigned<size_type>::value, bool>::type compare_bounds(const Int &i, const size_type &bounds) { return (i >= 0 && static_cast<size_type>(i) < bounds); }

        template <typename Int, typename size_type>
        static inline constexpr typename std::enable_if<std::is_integral<size_type>::value && std::is_unsigned<Int>::value && !std::is_unsigned<size_type>::value, bool>::type compare_bounds(const Int &i, const size_type &bounds) { return (i < static_cast<Int>(bounds) || bounds < 0); }

        template <typename Int, typename size_type>
        static inline constexpr typename std::enable_if<std::is_integral<Int>::value && std::is_integral<size_type>::value && !std::is_unsigned<Int>::value && !std::is_unsigned<size_type>::value, bool>::type compare_bounds(const Int &i, const size_type &bounds) { return i < bounds; }       
    }

    template <size_t D>
    struct NDIndex
    {
        template <typename size_type, typename IntegerType, typename... Args>
        static inline size_type flatten(const std::array<size_type, D>& stride, IntegerType i, Args... args)
        {
            return i * stride[D - sizeof...(args) - 1] + flatten(stride, args...); 
        }
        template <typename size_type, typename IntegerType, typename... Args>
        static inline size_type flatten(const std::array<size_type, D>& /*stride*/, IntegerType i) { return i; }
        ///@cond INTERNAL - we might want to move this elsewhere - this should be common to all dense tensor types.
        // get the index in the array corresponding to the parameter pack.
        template <typename size_type, typename IntegerType, typename... Args>
        static inline size_type flatten_check(const std::array<size_type, D>& shape, const std::array<size_type, D>& stride, IntegerType i, Args... args)
        {
            ASSERT(internal::compare_bounds(i, shape[D - sizeof...(args) - 1]), "Unable to get flattened index.  One of the unflattened indices was out of bounds.");
            CALL_AND_HANDLE(return i * stride[D - sizeof...(args) - 1] + flatten_check(shape, stride,  args...), "Unable to get flattened index.  Error on iterated get_index call.");
        }
        template <typename size_type, typename IntegerType>
        static inline size_type get_index_bounds_check(const std::array<size_type, D>& shape, const std::array<size_type, D>& /*stride*/, IntegerType i)
        {
            ASSERT(internal::compare_bounds(i, shape[D - 1]), "Unable to get flattened index.  Final unflattened index was out of bounds.");
            return i;
        }
    };

}

#endif // PYTTN_LINALG_TENSOR_DENSE_PRINT_UTILS_HPP_//
