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

#ifndef PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_

#include <algorithm>
#include <type_traits>
#include <linalg/linalg.hpp>
#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"
#include "../operators/sop_operator.hpp"
#include "block_pair_driver.hpp"
#include "../operators/multiset_sop_operator.hpp"
#include "matrix_element_buffer.hpp"
#include "observable_node.hpp"
#include "multiset_sop_env_node.hpp"
#include "kronecker_product_operator_helper.hpp"
#include "dense_core_engine.hpp"
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>
#include "prepare_inputs.hpp"

namespace ttns
{
    template <typename T, typename backend>
    class single_particle_operator_engine
    {
        using kpo = kronecker_product_operator_mel<T, backend>;
        using dense_engine = dense_core_engine<T, backend>;
        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

        using ms_slice_node = multiset_ttn_node_slice<T, backend, true>;

        using soptype = sop_operator<T, backend>;
        using cinfnode = typename soptype::node_type;

        using ms_hnode = ms_ttn_node<T, backend>;
        using ms_hdata = multiset_node_data<T, backend>;

        using ms_soptype = multiset_sop_operator<T, backend>;
        using ms_cinfnode = typename ms_soptype::node_type;

        using op_container = typename soptype::container_type;

        using mat = linalg::matrix<T, backend>;
        using buffer_type = matrix_element_buffer<T, backend>;
        using cinftype = sttn_node_data<T, backend>;

        using size_type = typename linalg::traits<backend>::size_type;

    public:
        // A single set state has no set selection; the last argument only lets callers pass the selection of either kind of state.
        template <typename spfnode, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Atype &&A, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t /*set_var_nthreads*/ = 1, std::nullptr_t = nullptr)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, std::forward<Atype>(A), std::forward<Atype>(A), hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Btype &&B, Atype &&A, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf_single_set(h, cinf, std::forward<Btype>(B), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch_single_set(cinf, std::forward<Btype>(B), std::forward<Atype>(A), buffer, hspf, compute_identity, update_all, opsum_nthreads, 0));
            }
        }

        template <typename spfnode, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Atype &&A, size_t /* i */, size_t /* c */, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, std::forward<Atype>(A), std::forward<Atype>(A), hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate(const soptype &h, const cinfnode &cinf, Btype &&B, Atype &&A, size_t /* i */, size_t /* c */, spfnode &hspf, buffer_type& buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads=1, size_t /*set_var_nthreads*/=1)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, std::forward<Btype>(B), std::forward<Atype>(A), hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

    public:
        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &A, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, A, A, hspf, buffer, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, B, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, B, A, buffer, hspf, compute_identity, update_all, opsum_nthreads, set_var_nthreads, selection));
            }
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &A, size_t i, size_t c, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1)
        {
            CALL_AND_RETHROW(evaluate(h, cinf, A, A, i, c, hspf, buffer, compute_identity, update_all, opsum_nthreads));
        }

        template <typename spfnode>
        static inline void evaluate(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, spfnode &hspf, buffer_type &buffer, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a single particle operator given a site tensor and surrounding environment tensors.");
#endif        
            // resize the matrices in the event that the tensor objects have changed size
            if (A.is_leaf())
            {
                CALL_AND_RETHROW(evaluate_leaf(h, cinf, B, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(evaluate_branch(cinf, B, A, i, c, buffer, hspf, compute_identity, update_all, opsum_nthreads));
            }
        }

    public:
        // The single particle matrices of the leaf set A (bra B), whose site operators are h and environment node hspf: the sizes and
        // the zero fills, then every term as one statement.
        template <typename spfnode>
        static inline void evaluate_leaf(const op_container &h, const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t /*tid*/ = 0)
        {
            try
            {
                CALL_AND_HANDLE(hspf().resize_matrices(B.size(1), A.size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");
                for (size_type ind = 0; ind < cinf.nterms(); ++ind)
                {
                    if ((update_all || cinf[ind].is_time_dependent()) && !cinf[ind].is_identity_spf() && cinf[ind].nspf_terms() == 0){hspf().spf(ind).fill_zeros();}
                }
                CALL_AND_RETHROW(prepare_inputs<backend>(opsum_nthreads, A, B, h));
                buffer.action_ctx.set_nthreads(opsum_nthreads);
                const typename buffer_type::env_options opt{&A != &B || compute_identity, !update_all};
                CALL_AND_RETHROW(buffer.env_terms.template apply_spo_leaf<false>(buffer.action_ctx, buffer.env_plan_for(hspf.id(), 1, opt), h, cinf, hspf, B, A, one_pair(), opt));
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a leaf node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a leaf node.");
            }
        }

        // The single particle matrices of the branch set A (bra B), whose environment node is hspf: the sizes, the dense section and
        // the zero fills, then every sparse term as one statement.
        template <typename spfnode>
        static inline void evaluate_branch(const cinftype &cinf, const hdata &B, const hdata &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            try
            {
                CALL_AND_HANDLE(hspf().resize_matrices(B.size(1), A.size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");
                if (cinf.dense_width() > 0 && update_all)
                {
                    CALL_AND_HANDLE(dense_engine::single_particle(cinf, B, A, hspf, buffer.dense[tid * opsum_nthreads]), "Failed to evaluate the dense section of the single particle operator.");
                }
                const auto sparse = cinf.sparse_range();
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                {
                    if ((update_all || cinf[ind].is_time_dependent()) && !cinf[ind].is_identity_spf() && cinf[ind].nspf_terms() == 0){hspf().spf(ind).fill_zeros();}
                }
                CALL_AND_RETHROW(prepare_inputs<backend>(opsum_nthreads, A, B));
                CALL_AND_RETHROW(prepare_environment<backend>(opsum_nthreads, hspf));
                buffer.action_ctx.set_nthreads(opsum_nthreads);
                const typename buffer_type::env_options opt{&A != &B || compute_identity, !update_all};
                CALL_AND_RETHROW(buffer.env_terms.template apply_spo<false>(buffer.action_ctx, buffer.env_plan_for(hspf.id(), 1, opt), cinf, hspf, B, A, one_pair(), opt));
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating single particle operator at a branch node.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate single particle operator at a branch node.");
            }
        }

    protected:
        static const std::vector<std::array<size_t, 2>> &one_pair(){static const std::vector<std::array<size_t, 2>> one{{{0, 0}}}; return one;}

        // B and A are single set nodes or set slices of multiset nodes.
        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate_leaf_single_set(const soptype &h, const cinfnode &cinf, Btype &&B, Atype &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators(), cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode, typename Btype, typename Atype>
        static inline void evaluate_branch_single_set(const cinfnode &cinf, Btype &&B, Atype &&A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            CALL_AND_RETHROW(evaluate_branch(cinf(), B(), A(), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid));
        }

        // block (i, c) of a multiset node, into the single set environment node hspf
        template <typename spfnode>
        static inline void evaluate_leaf(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            const size_t j = cinf()[i][c].col();
            CALL_AND_RETHROW(evaluate_leaf(h.mode_operators()[i][c], cinf()[i][c], B(i), A(j), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid));
        }

        template <typename spfnode>
        static inline void evaluate_branch(const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, size_t i, size_t c, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t tid = 0)
        {
            const size_t j = cinf()[i][c].col();
            CALL_AND_RETHROW(evaluate_branch(cinf()[i][c], B(i), A(j), buffer, hspf, compute_identity, update_all, opsum_nthreads, tid));
        }

        // Multiset leaf spf evaluation.
        template <typename spfnode>
        static inline void evaluate_leaf(const ms_soptype &h, const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
            auto &pairs = buffer.flat.pairs;
            build_block_pairs(cinf(), cinf().size(), [selection](size_t row, size_t col){return touches_active(selection, row, col);}, pairs);
            const size_type nworkers = ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads);
            CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A(), B(), h.mode_operators()));
            // the sizes and the zero fills pair by pair, then every term of every pair as one statement
            dispatch_work_items<backend>(size_type(pairs.size()), nworkers, size_type(0), [&](size_type p, size_type)
            {
                const size_t row = pairs[p][0], ci = pairs[p][1];
                const auto &c = cinf()[row][ci];
                auto &&e = hspf()[row][ci];
                CALL_AND_HANDLE(e.resize_matrices(B(row).size(1), A(c.col()).size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");
                for (size_type ind = 0; ind < c.nterms(); ++ind)
                {
                    if ((update_all || c[ind].is_time_dependent()) && !c[ind].is_identity_spf() && c[ind].nspf_terms() == 0){e.spf(ind).fill_zeros();}
                }
            });
            buffer.action_ctx.set_nthreads(nworkers);
            const typename buffer_type::env_options opt{&A != &B || compute_identity, !update_all};
            CALL_AND_RETHROW(buffer.env_terms.template apply_spo_leaf<true>(buffer.action_ctx, buffer.env_plan_for(hspf.id(), 1, opt), h, cinf(), hspf, B, A, pairs, opt));
        }

        // Multiset branch spf evaluation
        template <typename spfnode>
        static inline void evaluate_branch(const ms_cinfnode &cinf, const ms_hnode &B, const ms_hnode &A, buffer_type &buffer, spfnode &hspf, bool compute_identity = false, bool update_all = true, size_t opsum_nthreads = 1, size_t set_var_nthreads =1, const multiset_action_selection *selection = nullptr)
        {
            auto &pairs = buffer.flat.pairs;
            build_block_pairs(cinf(), cinf().size(), [selection](size_t row, size_t col){return touches_active(selection, row, col);}, pairs);
            {
                const size_type nworkers = ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads);
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A(), B()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, hspf));
            }
            // the sizes, the dense sections and the zero fills pair by pair, then every sparse term of every pair as one statement
            const size_type nworkers = ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads);
            dispatch_work_items<backend>(size_type(pairs.size()), nworkers, size_type(0), [&](size_type p, size_type ti)
            {
                const size_t row = pairs[p][0], ci = pairs[p][1];
                const auto &c = cinf()[row][ci];
                ms_sop_env_slice<T, backend> hslice(hspf, row, ci);
                CALL_AND_HANDLE(hslice().resize_matrices(B(row).size(1), A(c.col()).size(1)), "Failed to resize the single-particle Hamiltonian operator matrices.");
                if (c.dense_width() > 0 && update_all)
                {
                    CALL_AND_HANDLE(dense_engine::single_particle(c, B(row), A(c.col()), hslice, buffer.dense[ti]), "Failed to evaluate the dense section of the single particle operator.");
                }
                const auto sparse = c.sparse_range();
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                {
                    if ((update_all || c[ind].is_time_dependent()) && !c[ind].is_identity_spf() && c[ind].nspf_terms() == 0){hslice().spf(ind).fill_zeros();}
                }
            });
            buffer.action_ctx.set_nthreads(nworkers);
            const typename buffer_type::env_options opt{&A != &B || compute_identity, !update_all};
            CALL_AND_RETHROW(buffer.env_terms.template apply_spo<true>(buffer.action_ctx, buffer.env_plan_for(hspf.id(), 1, opt), cinf(), hspf, B, A, pairs, opt));
        }

    public:
        // kronecker product operators for the operator ype
        template <typename spfnode, typename Atype>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const Atype &A, mat &temp, mat &res)
        {
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri) -> decltype(auto)
                                            { return op[nu]().spf(cri); }, cinf[ind].spf_indexing()[ri], A, temp, res));
        }

        // kronecker product operators for the operator type
        template <typename spfnode, typename Btype, typename Atype>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const Btype &B, const Atype &A, mat &temp, mat &res)
        {
            ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri) -> decltype(auto)
                                            { return op[nu]().spf(cri); }, [&op](size_t nu) -> decltype(auto)
                                            { return op[nu]().spf_id(); }, cinf[ind].spf_indexing()[ri], B, A, temp, res));
        }

    }; // class single_particle_operator engine
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_SINGLE_PARTICLE_OPERATOR_HPP_//
