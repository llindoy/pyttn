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

        // Conjugate the n elements of the bra storage view into buffer.conj.  Every term of a mean field update contracts with the
        // conjugated bra tensor, so this is done once per update rather than once per sub-term.
        template <typename view_type>
        static inline void conjugate_bra(const view_type &bra, size_type n, buffer_type &buffer)
        {
            CALL_AND_HANDLE(buffer.conj.resize(1, n), "Failed to resize the conjugated bra storage.");
            buffer.conj.set_scratch();
            // the conjugation of the backends does nothing at all for a real value type
            if constexpr (linalg::is_complex<T>::value){CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.complex_conjugate(n, bra.read(), buffer.conj.write()); }), "Failed to compute conjugate of the bra tensor.");}
            else{CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.copy(bra.read(), n, buffer.conj.write()); }), "Failed to copy the bra tensor.");}
        }

        // The conjugate of the bra tensor B, stored offset elements into buffer.conj, with child index mode separated.
        static inline linalg::reinterpreted_tensor<T, 3, backend> conjugated_rank_3(const hdata &B, size_type mode, buffer_type &buffer, size_type offset)
        {
            const auto _B = B.as_rank_3(mode);
            return linalg::reinterpreted_tensor<T, 3, backend>(linalg::subview(buffer.conj.storage(), offset, _B.size()), true, _B.shape(0), _B.shape(1), _B.shape(2));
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

            bool batched = false;
            {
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
                CALL_AND_RETHROW(buffer.env_terms.apply_mfo(buffer.action_ctx, hinf(), hinf_p(), h, A, mode, pairs));
                batched = true;
            }
            if (!batched)
            {
                {
                    const auto all = A().elements();
                    CALL_AND_HANDLE(conjugate_bra(all.storage(), all.size(), buffer), "Failed to conjugate the sets of a multiset node.");
                }

                run_block_pairs<backend>(pairs, buffer.flat.items, nworkers,
                    [&](size_t row, size_t ci){return hinf()[row][ci].sparse_range();},
                    [&](size_t row, size_t ci, size_type ti)
                    {
                        ms_sop_env_slice<T, backend> hslice(h, row, ci);
                        CALL_AND_HANDLE(_evaluate_term_setup(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), A(hinf()[row][ci].col()), buffer, hslice, ti, A().offset(row)), "Failed to evaluate the mean field operator setup for a multiset block.");
                    },
                    [&](size_t row, size_t ci, size_t ind, size_type ti)
                    {
                        ms_sop_env_slice<T, backend> hslice(h, row, ci);
                        CALL_AND_HANDLE(_evaluate_term_item(hinf()[row][ci], hinf_p()[row][ci], mode, A(row), A(hinf()[row][ci].col()), buffer, hslice, ind, ti, A().offset(row)), "Failed to evaluate a mean field operator term of a multiset block.");
                    });
            }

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
        template <typename opnode>
        static inline void _evaluate_term_setup(const cinftype &hinf, const cinftype & /*hinf_p*/, size_type /*mode*/, const hdata & /*A*/, buffer_type & /*buffer*/, opnode &h, size_type /*ti*/)
        {
            const size_type dmw = hinf.dense_mf_width();
            for (size_type ind = 0; ind < dmw; ++ind){h().mf(ind).fill_zeros();}
        }

        // A single sparse term of the mean field operator, bra == ket. 
        template <typename opnode>
        static inline void _evaluate_term_item(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type &buffer, opnode &h, size_type ind, size_type ti, size_type conj_offset = 0)
        {
            const auto &h_p = h.parent();
            const size_type dmw = hinf.dense_mf_width();

            CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
            CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

            // if the mean field operator is the identity then we don't need to do anything.
            if (!hinf[ind].is_identity_mf())
            {
                // the first sub-term assigns, so the matrix is zero filled only when there is none
                if (ind >= dmw && hinf[ind].nmf_terms() == 0){h().mf(ind).fill_zeros();}
                for (size_type it = 0; it < hinf[ind].nmf_terms(); ++it)
                {
                    size_type pi = hinf[ind].mf_indexing()[it].parent_index();

                    if (!hinf_p.is_identity_mf_at(pi))
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, A, buffer.HA[ti], buffer.temp[ti]), "Failed to evaluate action of kronecker product operator.");
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, A, buffer.temp[ti], buffer.HA[ti]), "Failed to evaluate action of kronecker product operator.");
                    }

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _HA = buffer.HA[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));
                        auto _temp = conjugated_rank_3(A, mode, buffer, conj_offset);

                        auto contract_val = linalg::tensordot(_temp, _HA, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                        {
                            const size_type wsize = contract_val.bound_workspace_size();
                            if (wsize != 0)
                            {
                                mean_field_workspace::report(wsize, buffer.temp2[ti].capacity(), "mean_field_operator.hpp: sparse mean field (_evaluate_term_item, bra == ket)");
                                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                            }
                        }
                        if (ind >= dmw && it == 0){CALL_AND_HANDLE(h().mf(ind) = hinf[ind].mf_coeff(it) * (contract_val.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");}
                        else{CALL_AND_HANDLE(h().mf(ind) += hinf[ind].mf_coeff(it) * (contract_val.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");}
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
        }

        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1)
        {
            try
            {
                const size_type dmw = hinf.dense_mf_width();
                const auto sparse = hinf.sparse_range();

                CALL_AND_HANDLE(_evaluate_term_setup(hinf, hinf_p, mode, A, buffer, h, 0), "Failed to set up the mean field operator evaluation.");
                if (sparse[1] > sparse[0]){CALL_AND_HANDLE(conjugate_bra(A.as_matrix().storage(), A.as_matrix().size(), buffer), "Failed to conjugate the site tensor.");}

                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));
                dispatch_work_items<backend>(sparse[1] - sparse[0], nworkers, 0, [&](size_type sind, size_type ti)
                {
                    CALL_AND_HANDLE(_evaluate_term_item(hinf, hinf_p, mode, A, buffer, h, sind + sparse[0], ti), "Failed to evaluate a mean field operator term.");
                });

                if (dmw > 0)
                {
                    CALL_AND_HANDLE(dense_engine::mean_field(hinf_p, mode, A, A, h, true, buffer.dense[0]), "Failed to evaluate the dense mean field contribution.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        // Capacity needed by the largest reinterpretation used by the bra != ket
        static inline size_type _bra_ket_reserve(const hdata &B, const hdata &A, size_type mode)
        {
            auto _A0 = A.as_rank_3(mode);
            auto _B0 = B.as_rank_3(mode);
            size_type ha_total = _B0.shape(0) * _A0.shape(1) * _B0.shape(2);
            size_type btot_total = _B0.shape(0) * _B0.shape(1) * _B0.shape(2);
            return std::max({A.size(0) * A.size(1), B.size(0) * B.size(1), ha_total, btot_total});
        }

        static inline size_type _bra_ket_workspace_reserve(const hdata &B, const hdata &A, size_type mode){return 2 * _bra_ket_reserve(B, A, mode);}

        template <typename opnode>
        static inline void _evaluate_term_setup(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type &buffer, opnode &h, size_type ti, size_type conj_offset = 0)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term_setup(hinf, hinf_p, mode, A, buffer, h, ti));
            }

            const size_type dmw = hinf.dense_mf_width();
            try
            {

                const auto &h_p = h.parent();
                for (size_type ind = 0; ind < dmw; ++ind){h().mf(ind).fill_zeros();}
                const size_type reserve_total = _bra_ket_reserve(B, A, mode);
                {
                    // resize to maximum possible size - allocations will occur here if needed
                    CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(1, _bra_ket_workspace_reserve(B, A, mode)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

                    //resize down to actual size here
                    CALL_AND_HANDLE(kpo::kpo_id(h_p, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to apply kronecker product operator.");
                    CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                    CALL_AND_HANDLE(buffer.temp2[ti].resize(B.size(0), B.size(1)), "failed to resize working buffers.");

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _B = B.as_rank_3(mode);
                        auto _HA = buffer.HA[ti].reinterpret_shape(_B.shape(0), _A.shape(1), _B.shape(2));
                        auto _temp = conjugated_rank_3(B, mode, buffer, conj_offset);

                        auto contract_val = linalg::tensordot(_temp, _HA, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                        {
                            const size_type wsize = contract_val.bound_workspace_size();
                            if (wsize != 0)
                            {
                                mean_field_workspace::report(wsize, buffer.temp2[ti].capacity(), "mean_field_operator.hpp: sparse mean field identity (_evaluate_term_setup)");
                                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                            }
                        }
                        CALL_AND_HANDLE(h().mf_id() = contract_val.bind_workspace(buffer.temp2[ti]), "Failed when evaluating the final contraction.");
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        // A single sparse term of the mean field operator, bra != ket.  
        template <typename opnode>
        static inline void _evaluate_term_item(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type &buffer, opnode &h, size_type ind, size_type ti, size_type conj_offset = 0)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term_item(hinf, hinf_p, mode, A, buffer, h, ind, ti, conj_offset));
            }
            const auto &h_p = h.parent();
            const size_type dmw = hinf.dense_mf_width();
            const size_type reserve_total = _bra_ket_reserve(B, A, mode);

            // if the mean field operator is the identity then we don't need to do anything.
            if (!hinf[ind].is_identity_mf())
            {
                CALL_AND_HANDLE(buffer.HA[ti].resize(1, reserve_total), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(1, reserve_total), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, _bra_ket_workspace_reserve(B, A, mode)), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.HA[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");
                CALL_AND_HANDLE(buffer.temp[ti].resize(A.size(0), A.size(1)), "failed to resize working buffers.");

                // the first sub-term assigns, so the matrix is zero filled only when there is none
                if (ind >= dmw && hinf[ind].nmf_terms() == 0){h().mf(ind).fill_zeros();}
                for (size_type it = 0; it < hinf[ind].nmf_terms(); ++it)
                {
                    size_type pi = hinf[ind].mf_indexing()[it].parent_index();

                    if (hinf[ind].mf_indexing()[it].sibling_indices().size() == 0)
                    {
                        CALL_AND_HANDLE(kpo::kpo_id(h_p, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to apply kronecker product operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(kron_prod(h, hinf, ind, it, B, A, mode, buffer.HA[ti], buffer.temp[ti]), "Failed to evaluate action of kronecker product operator.");
                    }

                    if (!hinf_p.is_identity_mf_at(pi))
                    {
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(buffer.HA[ti] = buffer.temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                    }

                    try
                    {
                        auto _A = A.as_rank_3(mode);
                        auto _B = B.as_rank_3(mode);

                        auto _HA = buffer.HA[ti].reinterpret_shape(_B.shape(0), _A.shape(1), _B.shape(2));
                        auto _temp = conjugated_rank_3(B, mode, buffer, conj_offset);

                        auto contraction_op = linalg::tensordot(_temp, _HA, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                        {
                            const size_type wsize = contraction_op.bound_workspace_size();
                            if (wsize != 0)
                            {
                                mean_field_workspace::report(wsize, buffer.temp2[ti].capacity(), "mean_field_operator.hpp: sparse mean field (_evaluate_term_item, bra != ket)");
                                CALL_AND_HANDLE(buffer.temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                            }
                        }
                        if (ind >= dmw && it == 0){CALL_AND_HANDLE(h().mf(ind) = hinf[ind].mf_coeff(it) * (contraction_op.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");}
                        else{CALL_AND_HANDLE(h().mf(ind) += hinf[ind].mf_coeff(it) * (contraction_op.bind_workspace(buffer.temp2[ti])), "Failed when evaluating the final contraction.");}
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                }
            }
        }

        template <typename opnode>
        static inline void _evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t nworkers = 1)
        {
            if (&A == &B)
            {
                CALL_AND_RETHROW(return _evaluate_term(hinf, hinf_p, mode, A, buffer, h, nworkers));
            }
            try
            {
                const size_type dmw = hinf.dense_mf_width();
                const auto sparse = hinf.sparse_range();

                CALL_AND_HANDLE(conjugate_bra(B.as_matrix().storage(), B.as_matrix().size(), buffer), "Failed to conjugate the bra site tensor.");
                CALL_AND_HANDLE(_evaluate_term_setup(hinf, hinf_p, mode, B, A, buffer, h, 0), "Failed to set up the mean field operator evaluation.");

                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A, B));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));
                dispatch_work_items<backend>(sparse[1] - sparse[0], nworkers, 0, [&](size_type sind, size_type ti)
                {
                    CALL_AND_HANDLE(_evaluate_term_item(hinf, hinf_p, mode, B, A, buffer, h, sind + sparse[0], ti), "Failed to evaluate a mean field operator term.");
                });

                if (dmw > 0)
                {
                    CALL_AND_HANDLE(dense_engine::mean_field(hinf_p, mode, B, A, h, false, buffer.dense[0]), "Failed to evaluate the dense mean field contribution.");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate mean field operator at a node.");
            }
        }

        template <typename opnode>
        static inline void evaluate_term(const cinftype &hinf, const cinftype &hinf_p, size_type mode, const hdata &B, const hdata &A, buffer_type& buffer, opnode &h, size_t opsum_nthreads = 1)
        {
#ifdef TRACE_LOG
            logging::trace("evaluating a single term of in the mean field operator given a site tensor and surrounding environment tensors.");
#endif
            if (&A == &B)
            {
                CALL_AND_RETHROW(_evaluate_term(hinf, hinf_p, mode, A, buffer, h, opsum_nthreads));
            }
            else
            {
                CALL_AND_RETHROW(_evaluate_term(hinf, hinf_p, mode, B, buffer, h, opsum_nthreads));
            }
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
