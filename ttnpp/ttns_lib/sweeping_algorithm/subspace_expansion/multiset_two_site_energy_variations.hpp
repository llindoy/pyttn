/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_TWO_SITE_ENERGY_VARIATIONS_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_TWO_SITE_ENERGY_VARIATIONS_HPP_

#include "two_site_energy_variations.hpp"
#include "../../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>
#include "../../core/prepare_inputs.hpp"

namespace ttns
{

    // Generalisation of two_site_variations to the multiset case.
    template <typename T, typename backend = linalg::blas_backend>
    class ms_two_site_variations
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using single_set = two_site_variations<T, backend>;
        using contraction_batch = typename single_set::contraction_batch;

        using ms_environment_type = sop_environment<T, backend, ms_ttn>;
        using spo_core = typename ms_environment_type::spo_core;
        using mfo_core = typename ms_environment_type::mfo_core;
        using kpo = kronecker_product_operator_mel<T, backend>;
        using dense_engine = dense_core_engine<T, backend>;
        using dense_workspace = dense_core_workspace<T, backend>;

        using ms_env_container_type = typename ms_environment_type::container_type;
        using ms_env_node_type = typename ms_env_container_type::node_type;
        using ms_env_type = typename ms_environment_type::environment_type;
        using ms_sop_node_type = typename ms_environment_type::sop_node_type;

        using hnode = ms_ttn_node<value_type, backend>;
        using vec = linalg::vector<value_type, backend>;
        using mat = linalg::matrix<value_type, backend>;
        using triad = std::vector<mat>;
        using rank_4 = std::vector<linalg::tensor<value_type, 3, backend>>;

    public:
        // Total number of two-site-variance terms contributing to set index `row`.  A source set flagged in `src_in_transit` contributes
        // no cross-set term: the decomposition that precedes the expansion narrowed its bond (a rank deficient matricisation), so its
        // bond matrix is rectangular while the child tensor and the child's environment blocks keep the old dimension until the child
        // absorbs the bond matrix.
        static inline size_type get_nterms(const multiset_sttn_node_data<T, backend> &h, size_type row, const ms_env_type &hprim, const multiset_action_selection *selection = nullptr, const std::vector<uint8_t> *src_in_transit = nullptr)
        {
            size_type nterms = 0;
            for (size_type ci = 0; ci < h[row].size(); ++ci)
            {
                size_type col = h[row][ci].col();
                if (col == row)
                {
                    nterms += single_set::get_nterms(h[row][ci]);
                }
                else
                {
                    if (selection != nullptr && !selection->input_active(col)) continue;
                    if (src_in_transit != nullptr && (*src_in_transit)[col]) continue;
                    nterms += h[row][ci].nterms();
                    if (hprim.Eshift(row, ci) != T(0))
                    {
                        ++nterms;
                    }
                }
            }
            return nterms;
        }

        static inline void set_indices(const multiset_sttn_node_data<T, backend> &h, size_type row, linalg::vector<size_type> &hinds, linalg::vector<size_type> &cis, linalg::vector<T> &coeffs, const ms_env_type &hprim, const multiset_action_selection *selection = nullptr, const std::vector<uint8_t> *src_in_transit = nullptr)
        {
            size_type off = 0;
            for (size_type ci = 0; ci < h[row].size(); ++ci)
            {
                const auto &hb = h[row][ci];
                size_type col = hb.col();
                if (col == row)
                {
                    for (size_type ind = 0; ind < hb.nterms(); ++ind)
                    {
                        if (!hb.is_identity_mf_at(ind) && !hb.is_identity_spf_at(ind))
                        {
                            hinds[off] = ind;
                            cis[off] = ci;
                            coeffs[off] = hb.coeff_at(ind);
                            ++off;
                        }
                    }
                }
                else 
                {
                    if (selection != nullptr && !selection->input_active(col)) continue;
                    if (src_in_transit != nullptr && (*src_in_transit)[col]) continue;
                    for (size_type ind = 0; ind < hb.nterms(); ++ind)
                    {
                        hinds[off] = ind;
                        cis[off] = ci;
                        coeffs[off] = hb.coeff_at(ind);
                        ++off;
                    }
                    T eshift = hprim.Eshift(row, ci);
                    if (eshift != T(0))
                    {
                        hinds[off] = hb.nterms();
                        cis[off] = ci;
                        coeffs[off] = eshift;
                        ++off;
                    }
                }
            }
        }

        template <typename RSetType>
        static inline void construct_two_site_energy_terms_lower(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, const ms_env_type &hprim, triad &res, triad &HA, triad &temp, std::vector<linalg::vector<T, backend>> &opscratch, std::vector<dense_workspace> &dense, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, const RSetType &rset, const std::vector<real_type> &src_amp, const std::vector<uint8_t> &src_r_valid, size_type nworkers, bool apply_projector = true, const multiset_action_selection */*selection*/ = nullptr, contraction_batch *batch = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("constructing the multiset terms required to evaluate the two site energy terms on the node further from the root of the ttn.");
#endif
            try
            {
                const auto &a = A(row).as_matrix();
                ASSERT(nworkers <= HA.size() && nworkers <= temp.size() && nworkers <= opscratch.size() && nworkers <= dense.size(), "Failed to construct the multiset two site energy terms.  More workers were requested than there are scratch buffer slots.");

                // the dense terms of a block: its ket with the children's spf stacks and the dense core, the parent bond left open.
                // The terms of a block are contiguous and its dense terms come first.
                std::vector<size_type> dense_blocks;
                for (size_type r = 0; r < hinds.size(); ++r)
                {
                    if ((r == 0 || cis[r - 1] != cis[r]) && hinds[r] < hinf()[row][cis[r]].dense_width()){dense_blocks.push_back(r);}
                }
                // batch: when set (on a backend that batches them) the projections of the terms are evaluated together after the terms are built
                const bool batched = batch_expansion_contractions<backend>::value && batch != nullptr && apply_projector;
                // apply the orthogonal complement projector to term r and reaccumulate it in res
                auto project = [&](size_type r, size_type ti)
                {
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(1), res[r].shape(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti] = adjoint(a) * res[r], "Failed to compute matrix element.");
                    CALL_AND_HANDLE(res[r] -= a * temp[ti], "Failed to subtract off the projected contribution to the Hamiltonian.");
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                };
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A(), rset, hprim.mode_operators()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h));
                dispatch_work_items<backend>(dense_blocks.size(), nworkers, 0, [&](size_type k, size_type ti)
                {
                    const size_type ci = cis[dense_blocks[k]];
                    const auto &hcinf = hinf()[row][ci];
                    const size_type col = hcinf.col();
                    const size_type open = A(col).nmodes();
                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    CALL_AND_HANDLE(dense_engine::contract_children(hcinf, hslice, A(col), dense[ti]), "Failed to construct the dense section's two site energy terms.");
                    for (size_type r = dense_blocks[k]; r < hinds.size() && cis[r] == ci && hinds[r] < hcinf.dense_width(); ++r)
                    {
                        auto x = dense_engine::slice(dense[ti], open, hinds[r]);
                        CALL_AND_HANDLE(res[r] = linalg::trans(x), "Failed to store the dense section's two site energy terms.");
                    }
                });

                // the sparse terms of a branch node's diagonal block are built together (expansion_contraction_batch::kron_terms) when batched
                const bool kron = batched && !A.is_leaf();
                auto batches = [&](size_type r)
                {
                    const auto &hcinf = hinf()[row][cis[r]];
                    return kron && hcinf.col() == row && hinds[r] >= hcinf.dense_width() && hinds[r] < hcinf.nterms() && !hcinf[hinds[r]].is_identity_spf() && hcinf[hinds[r]].nspf_terms() != 0;
                };
                if (kron)
                {
                    batch->kron_clear();
                    const bool rvalid = src_r_valid.empty() || src_r_valid[row];
                    for (size_type r = 0; r < hinds.size(); ++r)
                    {
                        if (!batches(r)){continue;}
                        const auto &hc = hinf()[row][cis[r]][hinds[r]];
                        ms_sop_env_slice<T, backend> hslice(h, row, cis[r]);
                        CALL_AND_HANDLE(res[r].resize(A(row).size(0), rvalid ? rset[row].shape(1) : A(row).size(1)), "Failed to resize a two site energy term.");
                        for (size_type i = 0; i < hc.nspf_terms(); ++i)
                        {
                            batch->kron_sub(r, (rvalid ? T(1) : T(src_amp[row])) * hc.spf_coeff(i), rvalid ? &rset[row] : nullptr);
                            for (const auto &sp : hc.spf_indexing()[i]){batch->kron_step(sp[0], hslice[sp[0]]().spf(sp[1]));}
                        }
                    }
                }
                auto build = [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    size_type ci = cis[r];
                    const auto &hcinf = hinf()[row][ci];
                    size_type col = hcinf.col();
                    bool diagonal = (col == row);
                    bool is_eshift_term = (ind == hcinf.nterms());
                    bool is_dense_term = (ind < hcinf.dense_width());

                    size_type rawdim1 = diagonal ? A(row).size(1) : A(col).size(1);
                    CALL_AND_HANDLE(HA[ti].resize(A(row).size(0), rawdim1), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), rawdim1), "Failed to resize temporary array.");
                    // a leaf term is summed in temp, which its operators do not use, so that the bond matrix writes res directly
                    mat &acc = (A.is_leaf() && !is_dense_term) ? temp[ti] : res[r];
                    if (!is_dense_term)
                    {
                        CALL_AND_HANDLE(res[r].resize(A(row).size(0), rawdim1), "Failed to resize array.");
                        CALL_AND_HANDLE(acc.fill_zeros(), "Failed to fill array with zeros.");
                    }

                    if (is_dense_term){}
                    else if (A.is_leaf())
                    {
                        const auto &hprimblock = hprim.mode_operators(row, ci);
                        if (is_eshift_term)
                        {
                            CALL_AND_HANDLE(acc += A(col).as_matrix(), "Failed to apply Eshift identity contribution.");
                        }
                        else if (hcinf[ind].is_identity_spf())
                        {

                            T coeff(0);
                            for (size_type i = 0; i < hcinf[ind].spf_coeff().size(); ++i)
                            {
                                coeff += hcinf[ind].spf_coeff(i);
                            }
                            CALL_AND_HANDLE(acc += coeff * A(col).as_matrix(), "Failed to apply identity contribution.");
                        }
                        else
                        {
                            for (size_type i = 0; i < hcinf[ind].nspf_terms(); ++i)
                            {
                                auto &indices = hcinf[ind].spf_indexing()[i][0];
                                CALL_AND_HANDLE(hprimblock[indices[0]][indices[1]].apply(A(col).as_matrix(), HA[ti], opscratch[ti]), "Failed to apply leaf operator.");
                                CALL_AND_HANDLE(acc += hcinf[ind].spf_coeff(i) * HA[ti], "Failed to apply matrix product to obtain result.");
                            }
                        }
                    }
                    else
                    {
                        ms_sop_env_slice<T, backend> hslice(h, row, ci);
                        if (is_eshift_term)
                        {
                            CALL_AND_HANDLE(kpo::kpo_id(hslice, A(col), temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
                            CALL_AND_HANDLE(res[r] += HA[ti], "Failed to apply Eshift identity contribution.");
                        }
                        else if (hcinf[ind].is_identity_spf())
                        {
                            T coeff = hcinf[ind].spf_coeff(0);
                            CALL_AND_HANDLE(kpo::kpo_id(hslice, A(col), temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
                            CALL_AND_HANDLE(res[r] += coeff * HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                        else
                        {
                            for (size_type i = 0; i < hcinf[ind].nspf_terms(); ++i)
                            {
                                if (diagonal)
                                {
                                    CALL_AND_HANDLE(spo_core::kron_prod(hslice, hcinf, ind, i, A(row), temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(spo_core::kron_prod(hslice, hcinf, ind, i, A(row), A(col), temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
                                }
                                CALL_AND_HANDLE(res[r] += hcinf[ind].spf_coeff(i) * HA[ti], "Failed to apply matrix product to obtain result.");
                            }
                        }
                    }

                    const bool rvalid = src_r_valid.empty() || src_r_valid[col];
                    if (rvalid && &acc != &res[r]){CALL_AND_HANDLE(res[r] = acc * rset[col], "Failed to apply the source-set bond matrix.");}
                    else if (rvalid)
                    {
                        CALL_AND_HANDLE(temp[ti] = res[r] * rset[col], "Failed to apply the source-set bond matrix.");
                        CALL_AND_HANDLE(res[r] = temp[ti], "Failed to copy the bond-matrix-weighted term back.");
                    }
                    else if (&acc != &res[r]){CALL_AND_HANDLE(res[r] = T(src_amp[col]) * acc, "Failed to apply the source-set scalar amplitude.");}
                    else{CALL_AND_HANDLE(res[r] *= T(src_amp[col]), "Failed to apply the source-set scalar amplitude.");}


                    // A cross-set term keeps the bond index of its source set: the two factors of a term are contracted over it
                    // (Eq. M-explicit), so that no environment matrix of the bond itself enters.
                    if (apply_projector && !batched){project(r, ti);}
                };
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti){if (!batches(r)){build(r, ti);}});
                if constexpr (batch_expansion_contractions<backend>::value)
                {
                    if (kron){CALL_AND_HANDLE(batch->kron_terms(A(row), res, false, [&](size_type r){build(r, 0);}), "Failed to construct the multiset two site energy terms.");}
                    if (batched){CALL_AND_HANDLE(batch->project_lower(a, res, hinds.size(), [&](size_type r){project(r, 0);}), "Failed to project the multiset two site energy terms.");}
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the multiset one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        // batch: see construct_two_site_energy_terms_lower
        static inline void construct_two_site_energy_terms_upper(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, rank_4 &res, triad &HA, triad &temp, triad &temp2, std::vector<dense_workspace> &dense, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, size_type nworkers, bool apply_projector = true, contraction_batch *batch = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("constructing the multiset terms required to evaluate the two site energy terms on the node closer to the root of the ttn.");
#endif
            try
            {
                size_type mode = h.child_id();
                const auto &hinf_p = hinf.parent();

                // accumulates a cross-set contribution, which carries the bond dimension of its source set in the child mode
                auto accumulate_cross = [](linalg::tensor<value_type, 3, backend> &acc, const T &coeff, const mat &x)
                {
                    auto a = acc.reinterpret_shape(x.shape(0), x.shape(1));
                    CALL_AND_HANDLE(a += coeff * x, "Failed to accumulate a cross-set mean field contribution.");
                };

                ASSERT(nworkers <= HA.size() && nworkers <= temp.size() && nworkers <= temp2.size() && nworkers <= dense.size(), "Failed to construct the multiset two site energy terms.  More workers were requested than there are scratch buffer slots.");

                // the dense terms of a block: its ket with the other children's spf stacks, the parent's dense core and its mean
                // field stack, child mode left open.  The terms of a block are contiguous and its dense terms come first.
                std::vector<size_type> dense_blocks;
                for (size_type r = 0; r < hinds.size(); ++r)
                {
                    if ((r == 0 || cis[r - 1] != cis[r]) && hinds[r] < hinf()[row][cis[r]].dense_mf_width()){dense_blocks.push_back(r);}
                }
                const bool batched = batch_expansion_contractions<backend>::value && batch != nullptr && apply_projector;
                // apply the orthogonal complement projector to term r and reaccumulate it in res
                auto project = [&](size_type r, size_type ti)
                {
                    CALL_AND_HANDLE(temp[ti] = conj(A(row).as_matrix()), "Failed to compute conjugate of the A matrix.");
                    try
                    {
                        auto _A = A(row).as_rank_3(mode);
                        auto _temp = temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));

                        CALL_AND_HANDLE(HA[ti].resize(res[r].shape(1), _A.shape(1)), "Failed to resize temporary array.");
                        auto contract_val = linalg::tensordot(res[r], _temp, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                        {
                            const size_type wsize = contract_val.bound_workspace_size();
                            if (wsize != 0)
                            {
                                CALL_AND_HANDLE(temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                            }
                        }
                        CALL_AND_HANDLE(HA[ti] = contract_val.bind_workspace(temp2[ti]), "Failed when evaluating the final contraction.");
                        CALL_AND_HANDLE(res[r] -= contract_mode(HA[ti], _A), "Failed to contract the final res array with matrix.");
                        CALL_AND_HANDLE(HA[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to form temporary reinterpreted tensors and perform contraction over the outer indices to form the mean field Hamiltonian.");
                    }
                };
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h.parent()));
                // the sparse terms of the diagonal blocks are built together (expansion_contraction_batch::kron_terms) when batched
                auto batches = [&](size_type r)
                {
                    const auto &hcinf = hinf()[row][cis[r]];
                    return batched && hcinf.col() == row && hinds[r] >= hcinf.dense_mf_width() && hinds[r] < hcinf.nterms() && hcinf[hinds[r]].nmf_terms() != 0;
                };
                if (batched)
                {
                    batch->kron_clear();
                    for (size_type r = 0; r < hinds.size(); ++r)
                    {
                        if (!batches(r)){continue;}
                        const auto &hc = hinf()[row][cis[r]][hinds[r]];
                        ms_sop_env_slice<T, backend> h_p(h.parent(), row, cis[r]);
                        for (size_type it = 0; it < hc.nmf_terms(); ++it)
                        {
                            const size_type pi = hc.mf_indexing()[it].parent_index();
                            batch->kron_sub(r, hc.mf_coeff(it), hinf_p()[row][cis[r]].is_identity_mf_at(pi) ? nullptr : &h_p().mf(pi));
                            for (const auto &sp : hc.mf_indexing()[it].sibling_indices()){batch->kron_step(sp[0], h_p[sp[0]]().spf(sp[1]));}
                        }
                    }
                }
                dispatch_work_items<backend>(dense_blocks.size(), nworkers, 0, [&](size_type k, size_type ti)
                {
                    const size_type ci = cis[dense_blocks[k]];
                    const auto &hcinf = hinf()[row][ci];
                    const size_type col = hcinf.col();
                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    CALL_AND_HANDLE(dense_engine::contract(hinf_p()[row][ci], hslice.parent(), A(col), mode, col == row, dense[ti]), "Failed to construct the dense section's two site energy terms.");

                    auto _row3 = A(row).as_rank_3(mode);
                    const size_type kdim = A(col).dim(mode);
                    for (size_type r = dense_blocks[k]; r < hinds.size() && cis[r] == ci && hinds[r] < hcinf.dense_mf_width(); ++r)
                    {
                        auto x = dense_engine::view(dense_engine::slice(dense[ti], mode, hinds[r]).storage(), kdim, _row3.shape(0), _row3.shape(2));
                        auto rt = res[r].reinterpret_shape(_row3.shape(0), _row3.shape(1), _row3.shape(2));
                        if (col == row)
                        {
                            CALL_AND_HANDLE(rt = linalg::transpose(x, std::array<int, 3>{{1, 0, 2}}), "Failed to store the dense section's two site energy terms.");
                        }
                        else
                        {
                            // the open mode keeps the dimension of the ket
                            CALL_AND_HANDLE(res[r].resize(_row3.shape(0), kdim, _row3.shape(2)), "Failed to resize the dense section's two site energy term.");
                            CALL_AND_HANDLE(res[r] = linalg::transpose(x, std::array<int, 3>{{1, 0, 2}}), "Failed to store the dense section's two site energy terms.");
                        }
                    }
                });

                auto build = [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    size_type ci = cis[r];
                    const auto &hcinf = hinf()[row][ci];
                    const auto &hcinf_p = hinf_p()[row][ci];
                    size_type col = hcinf.col();
                    bool diagonal = (col == row);
                    bool is_dense_term = (ind < hcinf.dense_mf_width());

                    CALL_AND_HANDLE(HA[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    if (!is_dense_term)
                    {
                        if (!diagonal)
                        {
                            auto _row3 = A(row).as_rank_3(mode);
                            CALL_AND_HANDLE(res[r].resize(_row3.shape(0), A(col).dim(mode), _row3.shape(2)), "Failed to resize a cross-set two site energy term.");
                        }
                        CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");
                    }


                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    auto h_p = hslice.parent();
                    // the constant coupling of a block, and a cross-set term that acts as the identity above this bond: the ket of
                    // the source set between the overlaps of the other children and of the parent
                    if (ind == hcinf.nterms() || (!diagonal && !is_dense_term && hcinf.is_identity_mf_at(ind) && hcinf[ind].nmf_terms() == 0))
                    {
                        CALL_AND_HANDLE(kpo::kpo_id(h_p, A(col), mode, HA[ti], temp[ti]), "Failed to apply kronecker product operator.");
                        CALL_AND_HANDLE(HA[ti] = temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                        CALL_AND_HANDLE(accumulate_cross(res[r], T(1), HA[ti]), "Failed to accumulate the mean field contribution.");
                    }
                    else if (is_dense_term){}
                    else
                    {
                        for (size_type it = 0; it < hcinf[ind].nmf_terms(); ++it)
                        {
                            size_type pi = hcinf[ind].mf_indexing()[it].parent_index();
                            bool no_sibling = hcinf[ind].mf_indexing()[it].sibling_indices().size() == 0;

                            if (diagonal)
                            {
                                auto rmat = res[r].reinterpret_shape(A(row).shape(0), A(row).shape(1));
                                CALL_AND_HANDLE(mfo_core::kron_prod(hslice, hcinf, ind, it, A(row), HA[ti], temp[ti]), "Failed to evaluate action of kronecker product operator.");
                                if (!hcinf_p.is_identity_mf_at(pi))
                                {
                                    CALL_AND_HANDLE(rmat += hcinf[ind].mf_coeff(it) * temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    rmat += hcinf[ind].mf_coeff(it) * temp[ti];
                                }
                            }
                            else
                            {
                                if (no_sibling)
                                {
                                    CALL_AND_HANDLE(kpo::kpo_id(h_p, A(col), mode, HA[ti], temp[ti]), "Failed to apply kronecker product operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(mfo_core::kron_prod(hslice, hcinf, ind, it, A(row), A(col), mode, HA[ti], temp[ti]), "Failed to evaluate action of kronecker product operator.");
                                }
                                if (!hcinf_p.is_identity_mf_at(pi))
                                {
                                    CALL_AND_HANDLE(HA[ti] = temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(HA[ti] = temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                                }
                                CALL_AND_HANDLE(accumulate_cross(res[r], hcinf[ind].mf_coeff(it), HA[ti]), "Failed to accumulate the mean field contribution.");
                            }
                        }
                    }

                    if (apply_projector && !batched){project(r, ti);}
                };
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti){if (!batches(r)){build(r, ti);}});
                if constexpr (batch_expansion_contractions<backend>::value)
                {
                    if (batched)
                    {
                        CALL_AND_HANDLE(batch->kron_terms(A(row), res, true, [&](size_type r){build(r, 0);}), "Failed to construct the multiset two site energy terms.");
                        // the terms too large for the grouped gemm are projected one by one, as above, in the first worker's buffers
                        auto project_one = [&](size_type r)
                        {
                            CALL_AND_HANDLE(HA[0].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                            CALL_AND_HANDLE(temp[0].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                            project(r, 0);
                        };
                        const auto A3 = A(row).as_rank_3(mode);
                        CALL_AND_HANDLE(batch->project_upper(A3, res, hinds.size(), project_one), "Failed to project the multiset two site energy terms.");
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the multiset one site objects used in the construction of the two site Hamiltonian.");
            }
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_TWO_SITE_ENERGY_VARIATIONS_HPP_
