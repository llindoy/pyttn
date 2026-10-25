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
        // every sparse term of every set pair:  mf[ind] = sum_i c_i  B^H (O_i,j != f x M_i) A  (see node_term_view), with the legs of
        // the sets cycled to leave f last where the grouped gemm lowers it, otherwise B contracted with the chain over the legs before
        // and after f; and the dense sections d of the pairs (see dense_term_view)
        template <typename opnode, typename terms_type, typename dense_type>
        static void mf_update(buffer_type &buffer, opnode &h, const terms_type &t, const dense_type &d)
        {
            using namespace linalg::indexed;
            const index_set &r = t.index();
            auto &p = buffer.plan(h, plan_kind::mf, t);
            if constexpr (lowers_to_grouped_gemm<backend>::value)
            {
                CALL_AND_HANDLE(linalg::indexed::evaluate(buffer.action_ctx, p, into(d.outputs()) = dense_contract(d), into(t.outputs())[t.segments()] = sum(r, t.coeff()[r] * (adjoint(t.bra()[r]) * mode_chain(t.ket()[r], t.chains())))),
                                "Failed to evaluate a mean field operator update.");
            }
            else
            {
                CALL_AND_HANDLE(linalg::indexed::evaluate(buffer.action_ctx, p, into(d.outputs()) = dense_contract(d), into(t.outputs())[t.segments()] = sum(r, t.coeff()[r] * tensordot(t.bra_slices()[r], reshape(mode_chain(t.ket()[r], t.chains()), t.ket_shapes()), axes(0, 2), axes(0, 2)))),
                                "Failed to evaluate a mean field operator update.");
            }
        }

        static inline size_type total_worker_count(const buffer_type &buffer, size_t nthreads)
        {
            return static_cast<size_type>(ttns::total_worker_count(buffer.buf, nthreads));
        }

    public:
        template <typename opnode>
        static inline void evaluate(const cinfnode &hinf, const hnode &A, buffer_type& buffer, opnode &h, size_t nthreads = 1, std::nullptr_t /*selection*/ = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (!h.is_root())
            {
                size_type mode = h.child_id();
                const auto &hinf_p = hinf.parent();
                const size_type nworkers = total_worker_count(buffer, nthreads);
                CALL_AND_RETHROW(_evaluate_term(hinf(), hinf_p(), mode, A(), buffer, h, nworkers));
            }
        }

        // Multiset mean field evaluation.
        template <typename opnode>
        static inline void evaluate(const ms_cinfnode &hinf, const ms_hnode &A, buffer_type& buffer, opnode &h, size_t nthreads = 1, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the value of a mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (h.is_root())
            {
                return;
            }

            const auto &hinf_p = hinf.parent();
            const size_type nworkers = total_worker_count(buffer, nthreads);

            auto &pairs = buffer.flat.pairs;
            build_block_pairs(hinf(), hinf().size(), [selection](size_t row, size_t col){return touches_active(selection, row, col);}, pairs);
            if (pairs.empty()){return;}
            CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A()));
            CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));

            // the zero fills pair by pair, then the dense sections and every sparse term of every pair as one program
            dispatch_work_items<backend>(size_type(pairs.size()), nworkers, 0, [&](size_type p, size_type)
            {
                const auto &c = hinf()[pairs[p][0]][pairs[p][1]];
                ms_sop_env_slice<T, backend> hslice(h, pairs[p][0], pairs[p][1]);
                const auto sparse = c.sparse_range();
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind){if (!c[ind].is_identity_mf() && c[ind].nmf_terms() == 0){hslice().mf(ind).fill_zeros();}}
            });
            buffer.action_ctx.set_nthreads(nworkers);
            CALL_AND_RETHROW(mf_update(buffer, h, mf_terms<true>(hinf(), hinf_p(), h, A, A, pairs, {}, buffer.copies), dense_mf_terms<true>(hinf(), hinf_p(), h, A, A, pairs)));
        }

    public:
        // The mean field matrices of the child of A (bra B) whose environment node is h: the zero fills, then the dense section and
        // the sparse terms as one program.
        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type /*mode*/, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1)
        {
            try
            {
                const auto sparse = hinf.sparse_range();
                for (size_type ind = sparse[0]; ind < sparse[1]; ++ind){if (!hinf[ind].is_identity_mf() && hinf[ind].nmf_terms() == 0){h().mf(ind).fill_zeros();}}

                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A, B));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));
                static const std::vector<std::array<size_t, 2>> one{{{0, 0}}};
                buffer.action_ctx.set_nthreads(nworkers);
                CALL_AND_RETHROW(mf_update(buffer, h, mf_terms<false>(hinf, hinf_p, h, B, A, one, {&A != &B, false}, buffer.copies), dense_mf_terms<false>(hinf, hinf_p, h, B, A, one)));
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

    }; // class mean field operator engine

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MEAN_FIELD_OPERATOR_HPP_//
