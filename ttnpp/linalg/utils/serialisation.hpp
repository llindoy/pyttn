/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

#ifndef PYTTN_LINALG_UTILS_SERIALISATION_HPP_
#define PYTTN_LINALG_UTILS_SERIALISATION_HPP_

#ifdef CEREAL_LIBRARY_FOUND

#include <common/exception_handling.hpp>
#include "../linalg_forward_decl.hpp"
#include "../backends/buffer_types.hpp"
#include "../backends/buffer_view.hpp"

#include <algorithm>
#include <vector>

#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/complex.hpp>
#include <cereal/details/helpers.hpp>

namespace linalg
{
    namespace internal
    {
        //Serialises the elements of a storage view together with a capacity.  The data is read on the host side.
        template <typename T, typename backend>
        struct buffer_writer_wrapper
        {
            using size_type = std::size_t;
            buffer_view<const T, backend> data;
            size_type cap;

            template <typename Archive>
            void save(Archive &archive) const
            {
                CALL_AND_HANDLE(archive(cereal::make_nvp("capacity", cap)), "Failed to serialise buffer.  Failed to save capacity.");
                //a buffer that was never written (e.g. a mean field matrix the environment never computes) has no values to read, so it is stored as zeros
                std::vector<T> val(data.size());
                if (data.size() != 0 && data.initialised())
                {
                    const T *ptr = nullptr;
                    CALL_AND_HANDLE(ptr = data.read(compute_side::host), "Failed to serialise buffer.  Failed to access the host copy of the buffer.");
                    std::copy(ptr, ptr + data.size(), val.begin());
                }
                CALL_AND_HANDLE(archive(cereal::make_nvp("data", val)), "Failed to serialise buffer.  Failed to save data.");
            }

            template <typename Archive>
            void load(Archive & /* archive */) { RAISE_EXCEPTION("A buffer writer cannot be used for deserialisation."); }
        };

        //Deserialises a buffer written by buffer_writer_wrapper.  The buffer is given the stored capacity and its size is
        //set to the number of stored elements, which are written on the host side.
        template <typename T, typename backend>
        struct buffer_reader_wrapper
        {
            using size_type = std::size_t;
            using buffer_type = buffer<T, backend>;
            buffer_type *buf;

            template <typename U>
            buffer_reader_wrapper &operator=(const U &other) = delete;
            template <typename U>
            buffer_reader_wrapper &operator=(U &&other) = delete;

            template <typename Archive>
            void save(Archive & /* archive */) const { RAISE_EXCEPTION("A buffer reader cannot be used for serialisation."); }

            template <typename Archive>
            void load(Archive &archive)
            {
                size_type cap;
                std::vector<T> val;
                CALL_AND_HANDLE(archive(cereal::make_nvp("capacity", cap)), "Failed to deserialise buffer.  Failed to read capacity.");
                CALL_AND_HANDLE(archive(cereal::make_nvp("data", val)), "Failed to deserialise buffer.  Failed to read data.");
                ASSERT(val.size() <= cap, "Failed to deserialise buffer.  The number of stored elements exceeds the stored capacity.");

                if (buf->capacity() != cap)
                {
                    buf->deallocate();
                    CALL_AND_HANDLE(buf->reserve(cap), "Failed to deserialise buffer.  Failed to allocate the buffer.");
                }
                buf->resize_discard(val.size());
                if (!val.empty())
                {
                    T *ptr = nullptr;
                    CALL_AND_HANDLE(ptr = buf->write(compute_side::host), "Failed to deserialise buffer.  Failed to access the host copy of the buffer.");
                    std::copy(val.begin(), val.end(), ptr);
                }
            }
        };
    } // namespace internal
} // namespace linalg

#endif // CEREAL_LIBRARY_FOUND

#endif // PYTTN_LINALG_UTILS_SERIALISATION_HPP_//
