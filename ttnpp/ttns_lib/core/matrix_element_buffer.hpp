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
#include <linalg/backends/residency_types.hpp>

namespace ttns
{

    namespace mean_field_workspace
    {
        //reporting of mean field workspace
        inline void report(std::size_t wsize, std::size_t capacity, const char *site)
        {
            if (wsize <= capacity){return;}
            static const bool fatal = []() -> bool
            {
                const char *v = std::getenv("PYTTN_WORKSPACE_RESERVE_FATAL");
                return (v != nullptr && v[0] == '1');
            }();
            static std::mutex m;
            static std::set<std::string> seen;
            const std::string msg = std::string("workspace reserve outrun at ") + site + ": the mean field tensordot wants " + std::to_string(wsize) + " elements, the bound slot reserves " + std::to_string(capacity) + ".  The buffer will be reallocated mid sweep.";
            {
                std::lock_guard<std::mutex> lock(m);
                if (seen.insert(std::string(site)).second){logging::warn(msg);}
            }
            if (fatal){throw std::runtime_error(msg);}
        }
    } // namespace mean_field_workspace

    // Gemm-epilogue fusion helper (unit E1).  `X` here is always a plain,
    // already-materialised dense tensor/matrix (a leaf/kron_prod output, or a
    // bond/site tensor view) rather than an unevaluated matrix-product
    // expression, so `coeff * X` cannot be folded into a gemm's alpha; adding
    // it into `Y` this way is a single BLAS-1 axpy call instead of building
    // `coeff * X` as its own elementwise expression-template kernel and then
    // a second kernel to add it in.
    template <typename Y_type, typename X_type>
    inline void axpy_accumulate(const typename Y_type::value_type &coeff, const X_type &X, Y_type &Y)
    {
        using backend_type = typename Y_type::backend_type;
        // typename Y_type::device_value_type is ambiguous on some tensor
        // types (multiple base classes each expose the member), so resolve
        // the device-side value type via the free device_type trait instead,
        // matching the convention used by the matrix-matrix product
        // expression templates (dense_dense_matrix_multiplication.hpp).
        using device_value_type = typename linalg::device_type<typename Y_type::value_type, backend_type>::type;
        ASSERT(X.size() == Y.size(), "Failed to accumulate coeff*X into Y via axpy.  X and Y have different sizes.");
        CALL_AND_HANDLE(linalg::backend_algebra<backend_type>::axpy(Y.size(), device_value_type(coeff), X.buffer(), 1, Y.buffer(), 1),
                        "Failed to accumulate coeff*X into Y via axpy.");
    }

    //term batch size used for benchmarking
    inline std::size_t default_term_batch_size()
    {
        const char *v = std::getenv("PYTTN_TERM_BATCH_SIZE");
        if (v == nullptr){return 1;}
        try
        {
            long val = std::stol(v);
            if (val < 1){return 1;}
            return static_cast<std::size_t>(val);
        }
        catch (...){return 1;}
    }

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

    // buffers for sizing 
    struct capacity_summary
    {
        std::size_t maxsize = 0;
        std::size_t maxcapacity = 0;
        std::size_t buffer_maxcapacity = 0;
        std::size_t max_term = 0;
    };

    template <typename T, typename backend = linalg::blas_backend>
    struct matrix_element_buffer
    {
        using capacity_summary = ttns::capacity_summary;

        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        matrix_element_buffer() {}
        matrix_element_buffer(matrix_element_buffer &&o) = default;
        matrix_element_buffer &operator=(matrix_element_buffer &&o) = default;

        //copy just allocates storage.
        matrix_element_buffer(const matrix_element_buffer &o) { CALL_AND_RETHROW(reallocate(o.cap, o.buf, o.batch, o.term, o.bcap)); }
        matrix_element_buffer &operator=(const matrix_element_buffer &o)
        {
            if (this != &o){CALL_AND_RETHROW(reallocate(o.cap, o.buf, o.batch, o.term, o.bcap));}
            return *this;
        }

        mutable triad_type HA;
        mutable triad_type temp;
        mutable triad_type temp2;
        mutable triad_type res;

        // Scratch space for dense subblocks
        mutable triad_type term_results;
        mutable triad_type term_scratch;
        mutable triad_type term_stack;
        mutable triad_type combined_results;
        mutable triad_type coefficient_block;

        mutable triad_type block_results;
        mutable triad_type mean_field_stack;

        mutable std::vector<std::array<size_t, 2>> flat_groups;
        mutable std::vector<std::array<size_t, 2>> flat_items;

        mutable size_t cap = 0;
        mutable size_t buf = 0;

        //parameters for batching kron prods
        mutable size_t batch = 1;
        mutable size_t term = 0;
        // Logical (allocate_full-invariant) capacity basis used to size the
        // batched term_results/term_scratch reserve - see reallocate().
        mutable size_t bcap = 0;

        void reallocate(size_t maxcapacity, size_t nbuffers, size_t batch_size = 1, size_t max_term = 0, size_t batch_capacity = 0)
        {
            const size_t new_batch = batch_size < 1 ? 1 : batch_size;
            // The batch term-buffer reserve must be sized from a quantity that
            // is identical whether the caller is using lazy (allocate_full=false)
            // or full (allocate_full=true) node sizing. capacity_basis::node_capacity
            // reads different node capacities for the two sizing modes (the current
            // reserved capacity, which grows across a sweep for lazy runs, vs the
            // fixed logical ceiling for full runs) - callers now pass that fixed
            // ceiling explicitly as batch_capacity. Falling back to maxcapacity
            // when batch_capacity==0 preserves prior behaviour for the (batch<=1)
            // callers that never pass it.
            const size_t new_bcap = batch_capacity > 0 ? batch_capacity : maxcapacity;
            // Only re-reserve the batch buffers when the basis that determines
            // their size has actually changed. reallocate() on the underlying
            // tensor unconditionally frees and reallocates, so calling it again
            // with an unchanged target size would still move the buffer to a new
            // address; grow_to_fit() re-invokes this function whenever the
            // (purely storage) maxcapacity grows, which for lazy runs happens
            // repeatedly across a sweep while full runs are already at their
            // ceiling from the first call. Skipping the redundant reallocation
            // keeps these buffers at a single stable address for both sizing
            // modes, removing a batch-only source of run-to-run float-order
            // drift between lazy and full runs.
            const bool batch_reserve_unchanged = (new_batch == batch) && (max_term == term) && (new_bcap == bcap) &&
                                                  (term_results.size() == nbuffers) && !term_results.empty() && term_results[0].capacity() > 0;

            cap = maxcapacity;
            buf = nbuffers;
            batch = new_batch;
            term = max_term;
            bcap = new_bcap;
            CALL_AND_HANDLE(HA.resize(nbuffers), "Failed to resize the opA array.");
            CALL_AND_HANDLE(temp.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(temp2.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(res.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(term_results.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(term_scratch.resize(nbuffers), "Failed to resize the term batch scratch.");
            CALL_AND_HANDLE(term_stack.resize(nbuffers), "Failed to resize the term batch term stack.");
            CALL_AND_HANDLE(combined_results.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(coefficient_block.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(block_results.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(mean_field_stack.resize(nbuffers), "Failed to resize the dense section scratch.");

            const size_t maxworkspace = workspace_size(maxcapacity);
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].reallocate(maxcapacity), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].reallocate(maxcapacity), "Failed to resize the temporary matrix.");
                CALL_AND_HANDLE(temp2[i].reallocate(maxworkspace), "Failed to reszie temporary matrix.");
                CALL_AND_HANDLE(res[i].reallocate(maxworkspace), "Failed to reszie temporary matrix.");

            }
            if (batch > 1 && !batch_reserve_unchanged)
            {
                const size_t stack = batch_workspace_size(bcap, batch);
                const size_t terms = (batch * term < default_term_batch_budget) ? (batch * term) : default_term_batch_budget;
                for (size_t i = 0; i < term_results.size(); ++i)
                {
                    CALL_AND_HANDLE(term_results[i].reallocate(stack), "Failed to reserve the term batch result stack.");
                    CALL_AND_HANDLE(term_scratch[i].reallocate(stack), "Failed to reserve the term batch scratch stack.");
                    CALL_AND_HANDLE(term_stack[i].reallocate(terms), "Failed to reserve the term batch term stack.");
                }
            }
            mark_buffers_scratch();
        }

        void mark_buffers_scratch() const
        {
            using namespace linalg::residency;
            mark_scratch_each<backend>(HA);
            mark_scratch_each<backend>(temp);
            mark_scratch_each<backend>(temp2);
            mark_scratch_each<backend>(res);
            mark_scratch_each<backend>(term_results);
            mark_scratch_each<backend>(term_scratch);
            mark_scratch_each<backend>(term_stack);
            mark_scratch_each<backend>(combined_results);
            mark_scratch_each<backend>(coefficient_block);
            mark_scratch_each<backend>(block_results);
            mark_scratch_each<backend>(mean_field_stack);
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

            for (size_t i = 0; i < term_results.size(); ++i)
            {
                CALL_AND_HANDLE(term_results[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(term_scratch[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(term_stack[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(combined_results[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(coefficient_block[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(block_results[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(mean_field_stack[i].clear(), "Failed to clear a temporary working array tree.");
            }
            CALL_AND_HANDLE(term_results.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(term_scratch.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(term_stack.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(combined_results.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(coefficient_block.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(block_results.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(mean_field_stack.clear(), "Failed to clear a temporary working array tree.");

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
            batch = 1;
            term = 0;
            bcap = 0;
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

        static std::size_t contraction_plan_reserve()
        {
#ifdef PYTTN_BUILD_CUDA
            if constexpr (std::is_same<backend, linalg::cuda_backend>::value)
            {
                static std::atomic<std::size_t> s_reserve{0};
                static std::atomic<std::size_t> s_limit{0};
                static std::atomic<bool> s_known{false};

                if (!linalg::cuda_backend::is_initialised())
                {
                    return 0;
                }

                const std::size_t limit = linalg::cuda_backend::environment().plan_workspace_limit();
                if (s_known.load(std::memory_order_acquire) && s_limit.load(std::memory_order_relaxed) == limit)
                {
                    return s_reserve.load(std::memory_order_relaxed);
                }

                std::size_t reserve = 0;
                try
                {
                    constexpr std::size_t nprobe_a = 16 * 16 * 16;
                    constexpr std::size_t nprobe_b = 16 * 16;
                    linalg::matrix<T, backend> abuf(1, nprobe_a + 1);
                    linalg::matrix<T, backend> bbuf(1, nprobe_b + 1);
                    abuf.fill_zeros();
                    bbuf.fill_zeros();

                    const std::array<std::array<std::size_t, 3>, 3> shapes = {{{{1, 1, 16}}, {{4, 4, 4}}, {{16, 16, 16}}}};
                    for (std::size_t offset = 0; offset < 2; ++offset)
                    {
                        for (const auto &s : shapes)
                        {
                            linalg::reinterpreted_tensor<T, 3, backend> av(s[0] * s[1] * s[2], true, abuf.buffer() + offset, s[0], s[1], s[2]);
                            linalg::reinterpreted_tensor<T, 3, backend> bv(s[0] * s[2], true, bbuf.buffer() + offset, s[0], 1, s[2]);
                            auto expr = linalg::tensordot(av, bv, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            const std::size_t w = static_cast<std::size_t>(expr.working_size());
                            if (w > reserve)
                            {
                                reserve = w;
                            }
                        }
                    }
                }
                catch (...)
                {
                    return 0;
                }

                s_reserve.store(reserve, std::memory_order_relaxed);
                s_limit.store(limit, std::memory_order_relaxed);
                s_known.store(true, std::memory_order_release);
                return reserve;
            }
#endif
            return 0;
        }

        static size_t workspace_size(size_t maxcapacity)
        {
            const std::size_t terms = 2 * maxcapacity;
            const std::size_t plan = contraction_plan_reserve();
            return terms > plan ? terms : plan;
        }

        static constexpr std::size_t default_term_batch_budget = 4ull << 20;

        static size_t batch_workspace_size(size_t maxcapacity, size_t batch_size)
        {
            const size_t b = batch_size < 1 ? 1 : batch_size;
            if (b <= 1)
            {
                return maxcapacity;
            }
            const size_t requested = b * maxcapacity;
            const size_t bounded = requested < default_term_batch_budget ? requested : default_term_batch_budget;
            return bounded > maxcapacity ? bounded : maxcapacity;
        }

        template <typename state_type>
        static size_t get_maximum_workspace(const state_type &A)
        {
            return workspace_size(get_maximum_capacity(A));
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

        template <typename state_type>
        static capacity_summary summarise(const state_type &A)
        {
            capacity_summary s;
            for (const auto &a : A)
            {
                const size_t size = a.maxsize();
                const size_t capacity = a.maxcapacity();
                const size_t bcapacity = a.buffer_maxcapacity();
                if (a.nset() > 0)
                {
                    for (size_t nu = 0; nu < a.nmodes(); ++nu)
                    {
                        const size_t d = a.max_dim(nu);
                        if (d * d > s.max_term)
                        {
                            s.max_term = d * d;
                        }
                    }
                }
                if (size > s.maxsize)
                {
                    s.maxsize = size;
                }
                if (capacity > s.maxcapacity)
                {
                    s.maxcapacity = capacity;
                }
                if (bcapacity > s.buffer_maxcapacity)
                {
                    s.buffer_maxcapacity = bcapacity;
                }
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
