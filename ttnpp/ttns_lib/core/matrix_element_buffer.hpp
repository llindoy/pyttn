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
#include <linalg/backends/dispatch.hpp>

#include "block_pair_driver.hpp"
#include "multiset_action_program.hpp"
#include "env_update_program.hpp"
#include "dense_core_engine.hpp"

namespace ttns
{

    namespace mean_field_workspace
    {
        //reporting of mean field workspace
        inline void report(std::size_t wsize, std::size_t capacity, const char *site)
        {
            if (wsize <= capacity){return;}
            static std::mutex m;
            static std::set<std::string> seen;
            const std::string msg = std::string("workspace reserve outrun at ") + site + ": the mean field tensordot wants " + std::to_string(wsize) + " elements, the bound slot reserves " + std::to_string(capacity) + ".  The buffer will be reallocated mid sweep.";
            {
                std::lock_guard<std::mutex> lock(m);
                if (seen.insert(std::string(site)).second){logging::warn(msg);}
            }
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
        CALL_AND_HANDLE(linalg::dispatch<backend_type>([&](auto ops){ ops.axpy(Y.size(), device_value_type(coeff), X.read(), 1, Y.read_write(), 1); }),
                        "Failed to accumulate coeff*X into Y via axpy.");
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
    };

    // The chain and recorded programs of one environment block of a matrix element or trace, out = op(B) (x_j E_j) K with E_j the
    // children's blocks (none for an identity child), owned with the tree of blocks it reads.  Its key (the shapes and which
    // children are the identity) is its structure, so a program is recorded for each.
    template <typename T, typename backend>
    struct core_plan
    {
        std::vector<std::size_t> key;
        linalg::indexed::mode_chains<linalg::matrix<T, backend>> chains;
        identity_cache<T, backend> identities;
        linalg::indexed::plan<T, backend> recorded;
        void clear(){key.clear(); recorded.clear();}
        void unbind(){key.clear();}
    };

    // The plans of the statements of one node (its environment updates and multiset actions, and its matrix element blocks: core[0]
    // B^H, core[1] B^T), owned with the node's environment.
    template <typename T, typename backend>
    struct node_plans
    {
        std::array<env_plan<T, backend>, env_update_program<T, backend>::nplans> env;
        action_plan<T, backend> branch, bond, leaf;
        std::array<core_plan<T, backend>, 2> core;
    };

    // The plans of every node of an environment, kept by its owner (a sweep's environment) for as long as it keeps the
    // environment, and handed to the updates through matrix_element_buffer::plans.  Without one, every update builds transient
    // plans of its own.
    template <typename T, typename backend>
    class plan_store
    {
    public:
        // the plans point into the trees of their owner, so a copy (or a move, with the owner's trees moving under it) starts empty
        plan_store() = default;
        plan_store(const plan_store &) {}
        plan_store(plan_store &&) {}
        plan_store &operator=(const plan_store &) { m_nodes.clear(); return *this; }
        plan_store &operator=(plan_store &&) { m_nodes.clear(); return *this; }

        void resize(std::size_t n){if (m_nodes.size() != n){m_nodes = std::vector<node_plans<T, backend>>(n);}}
        // the owner's trees have moved: the plans rebuild their lists, keeping their recorded programs
        void invalidate(){for (auto &n : m_nodes){for (auto &e : n.env){e.unbind();} n.branch.unbind(); n.bond.unbind(); n.leaf.unbind(); for (auto &c : n.core){c.unbind();}}}
        std::size_t size() const {return m_nodes.size();}
        node_plans<T, backend> &operator[](std::size_t i){return m_nodes[i];}

    private:
        std::vector<node_plans<T, backend>> m_nodes;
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
        matrix_element_buffer(const matrix_element_buffer &o) { CALL_AND_RETHROW(reallocate(o.cap, o.buf)); }
        matrix_element_buffer &operator=(const matrix_element_buffer &o)
        {
            if (this != &o){CALL_AND_RETHROW(reallocate(o.cap, o.buf));}
            return *this;
        }

        mutable triad_type HA;
        mutable triad_type temp;
        mutable triad_type temp2;
        mutable triad_type res;
        // conj of the bra tensors of the node a mean field update is taken at: written once per update, read by every term
        mutable mat_type conj;
        // scratch of the site operators applied by each slot, grown to the largest leaf on first use
        mutable std::vector<linalg::vector<T, backend>> op_scratch;

        // Scratch space for the dense sections
        mutable std::vector<dense_core_workspace<T, backend>> dense;

        // Index lists of the block-pair drivers
        mutable block_pair_scratch flat;

        // The terms of the multiset actions (the branch action past its dense section) and their evaluation context
        mutable multiset_branch_action_program<T, backend> branch_terms;
        mutable multiset_bond_action_program<T, backend> bond_terms;
        mutable multiset_leaf_action_program<T, backend> leaf_terms;
        mutable linalg::indexed::context<T, backend> action_ctx;
        // The sparse terms of the single particle and mean field updates
        mutable env_update_program<T, backend> env_terms;
        using env_options = typename env_update_program<T, backend>::options;

        // The plans of the nodes, owned by whoever owns the environment (never by the buffer, so not copied with it); null gives
        // transient plans
        plan_store<T, backend> *plans = nullptr;

        node_plans<T, backend> *plans_for(std::size_t id) const {return (plans != nullptr && id < plans->size()) ? &(*plans)[id] : nullptr;}

        // The plans of the matrix element blocks of the tree of blocks the owner evaluates into (never the buffer's own); null gives
        // transient plans
        plan_store<T, backend> *core_plans = nullptr;
        core_plan<T, backend> *core_plan_for(std::size_t id, bool conjugate) const {return (core_plans != nullptr && id < core_plans->size()) ? &(*core_plans)[id].core[conjugate ? 0 : 1] : nullptr;}
        env_plan<T, backend> *env_plan_for(std::size_t id, std::size_t kind, env_options opt) const
        {
            node_plans<T, backend> *n = plans_for(id);
            return n == nullptr ? nullptr : &n->env[env_update_program<T, backend>::plan_index(kind, opt)];
        }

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
            CALL_AND_HANDLE(dense.resize(nbuffers), "Failed to resize the dense section scratch.");
            CALL_AND_HANDLE(op_scratch.resize(nbuffers), "Failed to resize the site operator scratch.");

            const size_t maxworkspace = workspace_size(maxcapacity);
            for (size_t i = 0; i < HA.size(); ++i)
            {
                CALL_AND_HANDLE(HA[i].reallocate(maxcapacity), "Failed to resize the opA array.");
                CALL_AND_HANDLE(temp[i].reallocate(maxcapacity), "Failed to resize the temporary matrix.");
                CALL_AND_HANDLE(temp2[i].reallocate(maxworkspace), "Failed to reszie temporary matrix.");
                CALL_AND_HANDLE(res[i].reallocate(maxworkspace), "Failed to reszie temporary matrix.");

            }
            mark_buffers_scratch();
        }

        void mark_buffers_scratch() const
        {
            for (const auto &t : HA){t.set_scratch();}
            for (const auto &t : temp){t.set_scratch();}
            for (const auto &t : temp2){t.set_scratch();}
            for (const auto &t : res){t.set_scratch();}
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
                res[i+tid*nthread].set_scratch();
            }
        }

        void reset_temp_buffers(size_t tid, size_t nthread, size_t s1, size_t s2) const
        {
            ASSERT( (tid+1)*nthread <= temp.size() && (tid+1)*nthread <= temp2.size(), "Requested out of index reset buffer.");
            for (size_t i = 0; i < nthread; ++i)
            {
                CALL_AND_HANDLE(temp[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                CALL_AND_HANDLE(temp2[i+tid*nthread].resize(s1, s2), "Failed to resize temporary matrix.");
                temp[i+tid*nthread].set_scratch();
                temp2[i+tid*nthread].set_scratch();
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
                HA[i+tid*nthread].set_scratch();
                temp[i+tid*nthread].set_scratch();
                temp2[i+tid*nthread].set_scratch();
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

            CALL_AND_HANDLE(dense.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(op_scratch.clear(), "Failed to clear the site operator scratch.");

            CALL_AND_HANDLE(temp2.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(HA.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(temp.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(res.clear(), "Failed to clear a temporary working array tree.");
            CALL_AND_HANDLE(conj.clear(), "Failed to clear a temporary working array tree.");
            flat = block_pair_scratch();
            branch_terms = multiset_branch_action_program<T, backend>();
            bond_terms = multiset_bond_action_program<T, backend>();
            leaf_terms = multiset_leaf_action_program<T, backend>();
            action_ctx = linalg::indexed::context<T, backend>();
            env_terms = env_update_program<T, backend>();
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
                            linalg::reinterpreted_tensor<T, 3, backend> av(linalg::subview(abuf.storage(), offset, s[0] * s[1] * s[2]), true, s[0], s[1], s[2]);
                            linalg::reinterpreted_tensor<T, 3, backend> bv(linalg::subview(bbuf.storage(), offset, s[0] * s[2]), true, s[0], 1, s[2]);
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
