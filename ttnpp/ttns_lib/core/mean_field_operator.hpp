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

#ifndef PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_

#include <algorithm>
#include <limits>
#include <type_traits>
#include "sop_env_node.hpp"
#include "kronecker_product_operator_helper.hpp"
#include "dense_core_engine.hpp"
#include "matrix_element_buffer.hpp"
#include <linalg/backends/dispatch.hpp>
#include "../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>
#include "block_pair_driver.hpp"
#include "prepare_inputs.hpp"

namespace ttns
{

    template <typename T, typename backend>
    class mean_field_operator_engine
    {
        using kpo = kronecker_product_operator_mel<T, backend>;
        using dense_engine = dense_core_engine<T, backend>;
        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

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

    protected:
        static inline size_type total_worker_count(const buffer_type &buffer, size_t opsum_nthreads, size_t set_var_nthreads)
        {
            return static_cast<size_type>(ttns::total_worker_count(buffer.buf, opsum_nthreads, set_var_nthreads));
        }

    public:
        template <typename opnode>
        static inline void evaluate(const cinfnode &hinf, const hnode &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads=1, size_t set_var_nthreads=1, std::nullptr_t /*selection*/ = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (!h.is_root())
            {
                size_type mode = h.child_id();
                const auto &hinf_p = hinf.parent();
                const size_type nworkers = total_worker_count(buffer, opsum_nthreads, set_var_nthreads);
                CALL_AND_RETHROW(_evaluate_term(hinf(), hinf_p(), mode, A(), buffer, h, nworkers));
            }
        }

        // Multiset mean field evaluation.
        template <typename opnode>
        static inline void evaluate(const ms_cinfnode &hinf, const ms_hnode &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads=1, size_t set_var_nthreads=1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (h.is_root())
            {
                return;
            }

            size_type mode = h.child_id();
            const auto &hinf_p = hinf.parent();
            const size_type nworkers = total_worker_count(buffer, opsum_nthreads, set_var_nthreads);

            auto &pairs = buffer.flat.pairs;
            build_block_pairs(hinf(), hinf().size(), [selection](size_t row, size_t col){return touches_active(selection, row, col);}, pairs);
            if (pairs.empty()){return;}
            CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A()));
            CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));

            // the zero fills pair by pair, then every sparse term of every pair as one statement
            dispatch_work_items<backend>(size_type(pairs.size()), nworkers, 0, [&](size_type p, size_type)
            {
                const auto &c = hinf()[pairs[p][0]][pairs[p][1]];
                ms_sop_env_slice<T, backend> hslice(h, pairs[p][0], pairs[p][1]);
                for (size_type ind = 0; ind < c.dense_mf_width(); ++ind){hslice().mf(ind).fill_zeros();}
                const auto sparse = c.sparse_range();
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind){if (!c[ind].is_identity_mf() && c[ind].nmf_terms() == 0){hslice().mf(ind).fill_zeros();}}
            });
            buffer.action_ctx.set_nthreads(nworkers);
            CALL_AND_RETHROW(buffer.env_terms.template apply_mfo<true>(buffer.action_ctx, buffer.env_plan_for(h.id(), 0, {}), hinf(), hinf_p(), h, A, A, mode, pairs));

            dispatch_work_items<backend>(size_type(pairs.size()), nworkers, 0, [&](size_type p, size_type ti)
            {
                const size_type row = pairs[p][0];
                const size_type ci = pairs[p][1];
                const size_type col = hinf()[row][ci].col();
                if (hinf()[row][ci].dense_mf_width() == 0)
                {
                    return;
                }
                ms_sop_env_slice<T, backend> hslice(h, row, ci);
                CALL_AND_HANDLE(dense_engine::mean_field(hinf_p()[row][ci], mode, A(row), A(col), hslice, &A(row) == &A(col), buffer.dense[ti]),
                                "Failed to evaluate the dense mean field contribution.");
            });
        }

    public:
        // The mean field matrices of the child of A (bra B) whose environment node is h: the zero fills, the sparse terms as one
        // statement, then the dense section.
        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1)
        {
            try
            {
                const size_type dmw = hinf.dense_mf_width();
                const auto sparse = hinf.sparse_range();
                for (size_type ind = 0; ind < dmw; ++ind){h().mf(ind).fill_zeros();}
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind){if (!hinf[ind].is_identity_mf() && hinf[ind].nmf_terms() == 0){h().mf(ind).fill_zeros();}}

                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A, B));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));
                static const std::vector<std::array<size_t, 2>> one{{{0, 0}}};
                buffer.action_ctx.set_nthreads(nworkers);
                const typename buffer_type::env_options opt{&A != &B, false};
                CALL_AND_RETHROW(buffer.env_terms.template apply_mfo<false>(buffer.action_ctx, buffer.env_plan_for(h.id(), 0, opt), hinf, hinf_p, h, B, A, mode, one, opt));

                if (dmw > 0)
                {
                    CALL_AND_HANDLE(dense_engine::mean_field(hinf_p, mode, B, A, h, &A == &B, buffer.dense[0]), "Failed to evaluate the dense mean field contribution.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1)
        {
            CALL_AND_RETHROW(_evaluate_term(hinf, hinf_p, mode, A, A, buffer, h, nworkers));
        }

    public:
        template <typename opnode>
        static void kron_prod(const opnode &op, const cinftype &cinf, size_type ind, size_type ri, const hdata &A, mat &temp, mat &res)
        {
            CALL_AND_RETHROW(kpo::kron_prod([&op](size_t nu, size_t cri) -> decltype(auto)
                                            { return op.parent()[nu]().spf(cri); }, cinf[ind].mf_indexing()[ri].sibling_indices(), A, temp, res));
        }

        // kronecker product operators for the operator type
        template <typename spfnode>
        static void kron_prod(const spfnode &op, const cinftype &cinf, size_type ind, size_type ri, const hdata &B, const hdata &A, size_type mode, mat &temp, mat &res)
        {
            ASSERT(op().has_identity(), "Cannot apply rectangular hamiltonian without having identity matrices bound");
            ASSERT(cinf[ind].mf_indexing()[ri].sibling_indices().size() != 0, "Cannot apply kron prod if all spf matrices are identity.");
            CALL_AND_RETHROW(
                kpo::kron_prod(
                    [&op](size_t nu, size_t cri) -> decltype(auto)
                    { return op.parent()[nu]().spf(cri); },
                    [&op](size_t nu) -> decltype(auto)
                    { return op.parent()[nu]().spf_id(); },
                    cinf[ind].mf_indexing()[ri].sibling_indices(), B, A, mode, temp, res));
        }

    }; // class mean field operator engine

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_//
