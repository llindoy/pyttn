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
#include <vector>

#include <linalg/linalg.hpp>
#include <linalg/backends/residency_types.hpp>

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
                for (size_t nm = 0; nm < a.nmodes(); ++nm)
                {
                    capacity *= std::max(a.max_dim(nm), b.max_dim(nm));
                }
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
                    if (mcap > capacity)
                    {
                        capacity = mcap;
                    }
                }
                return capacity;
            }
        };

    }

    // TODO: Implement matrix element evaluation for sop_operator.  This will require a modification of the underlying datastructures for storing elements slightly
    template <typename T, typename backend = linalg::blas_backend>
    struct matrix_element_buffer
    {
        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        matrix_element_buffer() {}
        matrix_element_buffer(const matrix_element_buffer &o) = default;
        matrix_element_buffer(matrix_element_buffer &&o) = default;

        matrix_element_buffer &operator=(const matrix_element_buffer &o) = default;
        matrix_element_buffer &operator=(matrix_element_buffer &&o) = default;

        mutable triad_type HA;
        mutable triad_type temp;
        mutable triad_type temp2;
        mutable triad_type res;

        // Scratch space for dense subblocks
        mutable triad_type dense_coeff;
        mutable triad_type dense_accum;
        mutable triad_type dense_weight;
        mutable triad_type dense_work;

        mutable std::vector<std::array<size_t, 2>> flat_groups;
        mutable std::vector<std::array<size_t, 2>> flat_items;

        mutable size_t cap = 0;
        mutable size_t buf = 0;

        void reallocate(size_t maxcapacity, size_t nbuffers)
        {
            cap = maxcapacity;
            buf = nbuffers;
            CALL_AND_HANDLE(HA.resize(nbuffers), "Failed to resize the opA array.");
            CALL_AND_HANDLE(temp.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(temp2.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(res.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(dense_coeff.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(dense_accum.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(dense_weight.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(dense_work.resize(nbuffers), "Failed to resize the dense section scratch.");

            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].reallocate(maxcapacity), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].reallocate(maxcapacity), "Failed to resize the temporary matrix.");
                CALL_AND_HANDLE(temp2[i].reallocate(maxcapacity), "Failed to reszie temporary matrix.");
                CALL_AND_HANDLE(res[i].reallocate(maxcapacity), "Failed to reszie temporary matrix.");

            }
            mark_buffers_scratch();
        }

        /*
         * Every buffer here is SCRATCH in the residency sense: each use resizes
         * it and writes it before it reads it (res is even zero filled first),
         * and nothing outside the contraction that filled it ever reads what it
         * left behind - the results leave through the caller's own spf/mf
         * blocks.  Telling the registry so is what stops a mixed placement
         * paging these, the largest allocations in the run, across on every
         * host/device alternation: measured on the A100, two of them accounted
         * for 27.5 GB of the 29.9 GB a single mixed chi = 32 step moved.
         */
        void mark_buffers_scratch() const
        {
            using namespace linalg::residency;
            mark_scratch_each<backend>(HA);
            mark_scratch_each<backend>(temp);
            mark_scratch_each<backend>(temp2);
            mark_scratch_each<backend>(res);
            mark_scratch_each<backend>(dense_coeff);
            mark_scratch_each<backend>(dense_accum);
            mark_scratch_each<backend>(dense_weight);
            mark_scratch_each<backend>(dense_work);
        }

        void resize(size_t s1, size_t s2)
        {
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].resize(s1, s2), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].resize(s1, s2), "Failed to resize the temporary matrix.");
                CALL_AND_HANDLE(temp2[i].resize(s1, s2), "Failed to reszie temporary matrix.");
                CALL_AND_HANDLE(res[i].resize(s1, s2), "Failed to reszie temporary matrix.");
            }
            mark_buffers_scratch();
        }

        void reset_result_buffer(size_t tid, size_t nthread, size_t s1, size_t s2) const
        {
            ASSERT( (tid+1)*nthread <= res.size(), "Requested out of index reset buffer.");
            for (size_t i = 0; i < nthread; ++i)
            {
                CALL_AND_HANDLE(res[i+tid*nthread].resize(s1, s2), "Failed to reszie temporary matrix.");
                res[i+tid*nthread].fill_zeros();
                linalg::residency::mark_scratch<backend>(res[i+tid*nthread]);
            }
        }

        void reset_temp_buffers(size_t tid, size_t nthread, size_t s1, size_t s2) const
        {
            ASSERT( (tid+1)*nthread <= temp.size() && (tid+1)*nthread <= temp2.size(), "Requested out of index reset buffer.");
            for (size_t i = 0; i < nthread; ++i)
            {
                CALL_AND_HANDLE(temp[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                CALL_AND_HANDLE(temp2[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                linalg::residency::mark_scratch<backend>(temp[i+tid*nthread]);
                linalg::residency::mark_scratch<backend>(temp2[i+tid*nthread]);
            }
        }

        void reset_branch_buffers(size_t tid, size_t nthread, size_t s1, size_t s2) const
        {
            ASSERT( (tid+1)*nthread <= HA.size() && (tid+1)*nthread <= temp.size() && (tid+1)*nthread <= temp2.size(), "Requested out of index reset buffer.");
            for (size_t i = 0; i < nthread; ++i)
            {
                CALL_AND_HANDLE(HA[i+tid*nthread].resize(s1, s2), "Failed to resize working matrix.");
                CALL_AND_HANDLE(temp[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                CALL_AND_HANDLE(temp2[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                linalg::residency::mark_scratch<backend>(HA[i+tid*nthread]);
                linalg::residency::mark_scratch<backend>(temp[i+tid*nthread]);
                linalg::residency::mark_scratch<backend>(temp2[i+tid*nthread]);
            }
        }
        void clear()
        {
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(temp[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(temp2[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(res[i].clear(), "Failed to clear a temporary working array tree.");
            }

            for (size_t i = 0; i < dense_coeff.size(); ++i)
            {
                CALL_AND_HANDLE(dense_coeff[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(dense_accum[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(dense_weight[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(dense_work[i].clear(), "Failed to clear a temporary working array tree.");
            }
            CALL_AND_HANDLE(dense_coeff.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(dense_accum.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(dense_weight.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(dense_work.clear(), "Failed to clear a temporary working array tree.");

            CALL_AND_HANDLE(temp2.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(HA.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(temp.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(res.clear(), "Failed to clear a temporary working array tree.");
            flat_groups.clear();
            flat_groups.shrink_to_fit();
            flat_items.clear();
            flat_items.shrink_to_fit();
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
                if (size > maxsize)
                {
                    maxsize = size;
                }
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
                if (capacity > maxcapacity)
                {
                    maxcapacity = capacity;
                }
            }
            return maxcapacity;
        }

        template <typename state_type_A, typename state_type_B>
        static size_t get_maximum_capacity(const state_type_A &A, const state_type_B &B)
        {
            size_t maxcapacity = 0;
            for (size_t ind = 0; ind < A.size(); ++ind)
            {
                size_t capacity = helper::contraction_capacity::evaluate(A[ind], B[ind]);
                for (size_t i = 0; i < A[ind].nmodes(); ++i)
                {
                    capacity *= std::max(A[ind].max_dim(i), B[ind].max_dim(i));
                }
                if (capacity > maxcapacity)
                {
                    maxcapacity = capacity;
                }
            }
            return maxcapacity;
        }

        template <typename node_type_A, typename node_type_B>
        static size_t get_size(const node_type_A &a, const node_type_B &b)
        {
            return a.maxsize() > b.maxsize() ? a.maxsize() : b.maxsize();
        }

        template <typename node_type_A, typename node_type_B>
        static size_t get_capacity(const node_type_A &a, const node_type_B &b, bool use_capacity = false)
        {
            size_t capacity = helper::contraction_capacity::evaluate(a, b);
            for (size_t i = 0; i < a.nmodes(); ++i)
            {
                capacity *= std::max(a.max_dim(i), b.max_dim(i));
            }
            size_t size = get_size(a, b);
            if (use_capacity)
            {
                return capacity > size ? capacity : size;
            }
            return size;
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_BUFFER_HPP_//
