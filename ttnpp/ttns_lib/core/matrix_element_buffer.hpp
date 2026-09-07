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
        /*
         * The mean field closing tensordots bind matrix_element_buffer::temp2,
         * whose reserve is a probe of the cuTENSOR plan family (unit E5b).  A
         * shape the probe does not represent - or a raised
         * cuda::set_plan_workspace_limit, which widens the family cuTENSOR
         * plans for - can outrun it.  Growing the buffer is not incorrect, only
         * a silent mid sweep reallocation, so these sites resize and report
         * once rather than aborting the run, which is what the two site sites
         * already do (two_site_energy_variations.hpp, workspace_reserve).
         */
        inline void report(std::size_t wsize, std::size_t capacity, const char *site)
        {
            if (wsize <= capacity)
            {
                return;
            }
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
                if (seen.insert(std::string(site)).second)
                {
                    logging::warn(msg);
                }
            }
            if (fatal)
            {
                throw std::runtime_error(msg);
            }
        }
    } // namespace mean_field_workspace

    /*
     * parameter_list::term_batch_size's default (unit G3.1/G4).  Read
     * PYTTN_TERM_BATCH_SIZE with std::getenv EVERY call - deliberately not
     * memoised in a static - because a parameter_list is constructed once per
     * algorithm object and tests set the environment variable per algorithm
     * object (monkeypatch.setenv before constructing each one), so a cached
     * first answer would leak across them.  Unset or invalid (non positive,
     * unparsable) both mean 1, the unbatched path.  G4 replaces this
     * diagnostic with a Python kwarg; until then it is the only way to ask
     * for a term batch size other than 1.
     */
    inline std::size_t default_term_batch_size()
    {
        const char *v = std::getenv("PYTTN_TERM_BATCH_SIZE");
        if (v == nullptr)
        {
            return 1;
        }
        try
        {
            long val = std::stol(v);
            if (val < 1)
            {
                return 1;
            }
            return static_cast<std::size_t>(val);
        }
        catch (...)
        {
            return 1;
        }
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

    /*
     * The three integers every dependent buffer in a sweeping algorithm is
     * sized from, read off a state in ONE integer walk.
     *
     * maxsize            max over nodes of the node's OCCUPIED element count.
     * maxcapacity        max over nodes of the node's PHYSICAL capacity.  For a
     *                    multiset node this is the max over its sets, because
     *                    the buffers it sizes (the mean field / single particle
     *                    workspaces) hold ONE set slice at a time.
     * buffer_maxcapacity max over nodes of the SUM over that node's sets, because
     *                    the buffers it sizes (the update engines' Krylov bases,
     *                    update_buffer's packed A / result buffers) hold a whole
     *                    multiset node at once.
     *
     * The MAX / SUM distinction is exactly the distinction the node level
     * accessors maxcapacity() and buffer_maxcapacity() already draw, and both
     * are tracked here because different consumers need different ones - sizing
     * everything from the sum would over allocate the mean field workspace by
     * nset, and everything from the max would under allocate the Krylov bases.
     * For a single set state the two coincide.
     *
     * Nothing here touches a buffer: it is a walk over already computed
     * integers, cheap enough to run at every expansion event.
     */
    struct capacity_summary
    {
        std::size_t maxsize = 0;
        std::size_t maxcapacity = 0;
        std::size_t buffer_maxcapacity = 0;
        /*
         * max over nodes and modes of max_dim(mode)^2: the size of ONE operator
         * slot of the batched Kronecker product's operand stack (unit G2).  The
         * operators kron_prod contracts at mode nu are square d x d blocks with
         * d = the node's dimension there, so this bounds the gather buffer at
         * every node the batched path can be asked about.
         *
         * Read off the mode CAPACITIES rather than the current dimensions, on
         * both sizing bases: it is a handful of elements next to a node's own
         * capacity (d^2 against prod(dims) * hrank), so a second sizing basis
         * would buy nothing, and taking the logical maximum means a lazily
         * allocated tree does not trigger a growth event for it as its bonds
         * grow.
         */
        std::size_t max_operand = 0;
    };

    // TODO: Implement matrix element evaluation for sop_operator.  This will require a modification of the underlying datastructures for storing elements slightly
    template <typename T, typename backend = linalg::blas_backend>
    struct matrix_element_buffer
    {
        using capacity_summary = ttns::capacity_summary;

        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        matrix_element_buffer() {}
        matrix_element_buffer(matrix_element_buffer &&o) = default;
        matrix_element_buffer &operator=(matrix_element_buffer &&o) = default;

        /*
         * A copy carries the RESERVE, not the contents.
         *
         * Everything in here is scratch (see mark_buffers_scratch below): every
         * use resizes a buffer and writes it before it reads it, so no copy has
         * ever needed the bytes.  What a copy does need is the capacity
         * reallocate() set aside, and a defaulted copy silently loses it -
         * linalg::matrix's copy constructor allocates only what the source's
         * CURRENT shape needs, so copying a buffer reserved at 2 * maxcapacity
         * but currently shaped to maxsize hands back a buffer of maxsize.  The
         * next tensordot to bind it then reallocates in the middle of a sweep,
         * which is exactly the memory surprise this sizing exists to prevent.
         */
        matrix_element_buffer(const matrix_element_buffer &o) { CALL_AND_RETHROW(reallocate(o.cap, o.buf, o.batch, o.operand)); }
        matrix_element_buffer &operator=(const matrix_element_buffer &o)
        {
            if (this != &o)
            {
                CALL_AND_RETHROW(reallocate(o.cap, o.buf, o.batch, o.operand));
            }
            return *this;
        }

        mutable triad_type HA;
        mutable triad_type temp;
        mutable triad_type temp2;
        mutable triad_type res;

        // Scratch space for dense subblocks
        mutable triad_type term_results;
        mutable triad_type term_scratch;
        mutable triad_type operand_stack;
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
        mutable size_t operand = 0;

        void reallocate(size_t maxcapacity, size_t nbuffers, size_t batch_size = 1, size_t max_operand = 0)
        {
            cap = maxcapacity;
            buf = nbuffers;
            batch = batch_size < 1 ? 1 : batch_size;
            operand = max_operand;
            CALL_AND_HANDLE(HA.resize(nbuffers), "Failed to resize the opA array.");
            CALL_AND_HANDLE(temp.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(temp2.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(res.resize(nbuffers), "Failed to resize the temporary matrix.");
            CALL_AND_HANDLE(term_results.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(term_scratch.resize(nbuffers), "Failed to resize the term batch scratch.");
            CALL_AND_HANDLE(operand_stack.resize(nbuffers), "Failed to resize the term batch operand stack.");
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
            if (batch > 1)
            {
                const size_t stack = batch_workspace_size(maxcapacity, batch);
                const size_t operands = (batch * operand < default_term_batch_budget) ? (batch * operand) : default_term_batch_budget;
                for (size_t i = 0; i < term_results.size(); ++i)
                {
                    CALL_AND_HANDLE(term_results[i].reallocate(stack), "Failed to reserve the term batch result stack.");
                    CALL_AND_HANDLE(term_scratch[i].reallocate(stack), "Failed to reserve the term batch scratch stack.");
                    CALL_AND_HANDLE(operand_stack[i].reallocate(operands), "Failed to reserve the term batch operand stack.");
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
            mark_scratch_each<backend>(operand_stack);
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
                CALL_AND_HANDLE(operand_stack[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(combined_results[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(coefficient_block[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(block_results[i].clear(), "Failed to clear a temporary working array tree.");
                CALL_AND_HANDLE(mean_field_stack[i].clear(), "Failed to clear a temporary working array tree.");
            }
            CALL_AND_HANDLE(term_results.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(term_scratch.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(operand_stack.clear(), "Failed to clear a temporary working array tree.");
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
            operand = 0;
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
            const std::size_t operands = 2 * maxcapacity;
            const std::size_t plan = contraction_plan_reserve();
            return operands > plan ? operands : plan;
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
                        if (d * d > s.max_operand)
                        {
                            s.max_operand = d * d;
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
