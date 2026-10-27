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

#ifndef PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_BUFFER_HPP_
#define PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_BUFFER_HPP_

#include <array>
#include <map>
#include <memory>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <common/logging.hpp>
#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>

#include "block_pair_driver.hpp"
#include "sop_terms.hpp"
#include "contraction_plans.hpp"

namespace ttns
{

    namespace helper
    {

        struct contraction_capacity
        {
        protected:
            template <typename T, typename U, typename BE1, typename BE2>
            static size_t _contraction_capacity(const ttn_node_data<T, BE1> &a, const ttn_node_data<U, BE2> &b)
            {
                size_t capacity = 1;
                for (size_t nm = 0; nm < a.nmodes(); ++nm){capacity *= std::max(a.max_dim(nm), b.max_dim(nm));}
                return capacity;
            }

        public:
            template <typename Atype, typename Btype>
            static inline size_t evaluate(const Atype &A, const Btype &B)
            {
                size_t capacity = 0;
                ASSERT(A.nset() == B.nset(), "Cannot compute contraction capacity of two objects with different set sizes.");
                for (size_t i = 0; i < A.nset(); ++i)
                {
                    size_t mcap = _contraction_capacity(A(i), B(i));
                    if (mcap > capacity){capacity = mcap;}
                }
                return capacity;
            }
        };

    }

    // sizes for setting up buffers 
    struct capacity_info
    {
        std::size_t maxsize = 0;
        std::size_t maxcapacity = 0;
        std::size_t buffer_maxcapacity = 0;
    };

    template <typename T, typename backend = linalg::blas_backend>
    struct matrix_element_buffer
    {
        using capacity_info = ttns::capacity_info;

        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        matrix_element_buffer() {}
        matrix_element_buffer(matrix_element_buffer &&o) = default;
        matrix_element_buffer &operator=(matrix_element_buffer &&o) = default;

        //copy just allocates storage.
        matrix_element_buffer(const matrix_element_buffer &o) { CALL_AND_RETHROW(reallocate(o.cap, o.buf)); }
        matrix_element_buffer &operator=(const matrix_element_buffer &o)
        {
            if (this != &o){CALL_AND_RETHROW(reallocate(o.cap, o.buf));}
            return *this;
        }

        mutable triad_type HA;
        mutable triad_type temp;

        //block indexing
        mutable block_pair_scratch flat;

        //The evaluation context object
        mutable linalg::indexed::context<T, backend> action_context;

        //temporary storage for plan (if we don't have a stored plan)
        mutable typename sop_terms<T, backend>::plan_type transient_plan;

        // the type of the terms being evaluated
        using terms_type = sop_terms<T, backend>;
        mutable terms_type terms;

        mutable size_t cap = 0;
        mutable size_t buf = 0;

        void reallocate(size_t maxcapacity, size_t nbuffers)
        {
            cap = maxcapacity;
            buf = nbuffers;
            CALL_AND_HANDLE(HA.resize(nbuffers), "Failed to resize the opA array.");
            CALL_AND_HANDLE(temp.resize(nbuffers), "Failed to resize the temporary matrix.");
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].reallocate(maxcapacity), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].reallocate(maxcapacity), "Failed to resize the temporary matrix.");
            }
            mark_buffers_scratch();
        }

        void mark_buffers_scratch() const
        {
            for (const auto &t : HA){t.set_scratch();}
            for (const auto &t : temp){t.set_scratch();}
        }

        void resize(size_t s1, size_t s2)
        {
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].resize(s1, s2), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].resize(s1, s2), "Failed to resize the temporary matrix.");
            }
            mark_buffers_scratch();
        }

        void clear()
        {
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(temp[i].clear(), "Failed to clear a temporary working array tree.");
            }

            CALL_AND_HANDLE(HA.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(temp.clear(), "Failed to clear a temporary working array tree.");
            flat = block_pair_scratch();
            action_context = linalg::indexed::context<T, backend>();
            cap = 0;
            buf = 0;
        }

        template <typename state_type>
        static size_t get_maximum_size(const state_type &A)
        {
            size_t maxsize = 0;
            for (const auto &a : A)
            {
                size_t size = a.maxsize();
                if (size > maxsize){maxsize = size;}
            }
            return maxsize;
        }

        template <typename state_type>
        static size_t get_maximum_capacity(const state_type &A)
        {
            size_t maxcapacity = 0;
            for (const auto &a : A)
            {
                size_t capacity = a.maxcapacity();
                if (capacity > maxcapacity){maxcapacity = capacity;}
            }
            return maxcapacity;
        }

        template <typename state_type>
        static capacity_info get_capacity_info(const state_type &A)
        {
            capacity_info s;
            for (const auto &a : A)
            {
                const size_t size = a.maxsize();
                const size_t capacity = a.maxcapacity();
                const size_t bcapacity = a.buffer_maxcapacity();
                if (size > s.maxsize){s.maxsize = size;}
                if (capacity > s.maxcapacity){s.maxcapacity = capacity;}
                if (bcapacity > s.buffer_maxcapacity){s.buffer_maxcapacity = bcapacity;}
            }
            return s;
        }

        template <typename state_type_A, typename state_type_B>
        static size_t get_maximum_capacity(const state_type_A &A, const state_type_B &B)
        {
            size_t maxcapacity = 0;
            for (size_t ind = 0; ind < A.size(); ++ind)
            {
                size_t capacity = helper::contraction_capacity::evaluate(A[ind], B[ind]);
                if (capacity > maxcapacity){maxcapacity = capacity;}
            }
            return maxcapacity;
        }

        template <typename node_type_A, typename node_type_B>
        static size_t get_size(const node_type_A &a, const node_type_B &b){return a.maxsize() > b.maxsize() ? a.maxsize() : b.maxsize();}

        template <typename node_type_A, typename node_type_B>
        static size_t get_capacity(const node_type_A &a, const node_type_B &b, bool use_capacity = false)
        {
            size_t capacity = helper::contraction_capacity::evaluate(a, b);
            size_t size = get_size(a, b);
            if (use_capacity){return capacity > size ? capacity : size;}
            return size;
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_BUFFER_HPP_//
