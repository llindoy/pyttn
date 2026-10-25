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
        using context_type = typename single_set::context_type;

        using ms_environment_type = sop_environment<T, backend, ms_ttn>;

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

        // The terms hinds (of the blocks cis) of set row of the node A further from the root, each times the bond matrix of its source
        // set (or its amplitude where src_r_valid says the source has none), projected onto the complement of set row when asked.  AF is
        // scratch for the products of the sets with their bond matrices; ctx the evaluation context (a temporary one when null).
        template <typename RSetType>
        static inline void construct_two_site_energy_terms_lower(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, const ms_env_type &hprim, triad &res, triad &AF, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, const RSetType &rset, const std::vector<real_type> &src_amp, const std::vector<uint8_t> &src_r_valid, size_type nworkers, bool apply_projector = true, context_type *ctx = nullptr)
        {
            try
            {
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A(), rset, hprim.mode_operators()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h));
                // A F of every source set
                std::vector<char> done;
                for (size_type r = 0; r < hinds.size(); ++r)
                {
                    const size_type col = hinf()[row][cis[r]].col();
                    if (col < done.size() && done[col]){continue;}
                    if (done.size() <= col){done.resize(col + 1, 0);}
                    if (AF.size() <= col){AF.resize(col + 1);}
                    done[col] = 1;
                    const auto a = A(col).as_matrix();
                    const bool rvalid = src_r_valid.empty() || src_r_valid[col];
                    CALL_AND_HANDLE(AF[col].resize(a.shape(0), rvalid ? rset[col].shape(1) : a.shape(1)), "Failed to resize the product of a set and its bond matrix.");
                    if (rvalid){CALL_AND_HANDLE(AF[col] = a * rset[col], "Failed to apply the source-set bond matrix.");}
                    else{CALL_AND_HANDLE(AF[col] = T(src_amp[col]) * a, "Failed to apply the source-set scalar amplitude.");}
                }
                context_type local;
                context_type &c = ctx != nullptr ? *ctx : local;
                c.set_nthreads(nworkers);
                using cinf_type = std::decay_t<decltype(hinf())>;
                if (A.is_leaf()){CALL_AND_RETHROW(single_set::lower_terms(c, expansion_term_view<true, false, true, cinf_type, ms_env_node_type, hnode, ms_env_type, mat>(hinf(), nullptr, h, A, &hprim, &AF, row, hinds, &cis, 0, res)));}
                else{CALL_AND_RETHROW(single_set::lower_terms(c, expansion_term_view<true, false, false, cinf_type, ms_env_node_type, hnode, ms_env_type, mat>(hinf(), nullptr, h, A, &hprim, &AF, row, hinds, &cis, 0, res)));}
                if (apply_projector){CALL_AND_HANDLE(single_set::project_lower(c, A(row).as_matrix(), res, hinds.size(), nworkers), "Failed to project the multiset two site energy terms.");}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the multiset one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        // The terms of set row of the node A closer to the root, h the environment node of its child the bond leads to (see the lower terms).
        static inline void construct_two_site_energy_terms_upper(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, rank_4 &res, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, size_type nworkers, bool apply_projector = true, context_type *ctx = nullptr)
        {
            try
            {
                const size_type mode = h.child_id();
                auto &h_p = h.parent();
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h_p));
                context_type local;
                context_type &c = ctx != nullptr ? *ctx : local;
                c.set_nthreads(nworkers);
                using cinf_type = std::decay_t<decltype(hinf())>;
                CALL_AND_RETHROW(single_set::upper_terms(c, expansion_term_view<true, true, false, cinf_type, std::remove_reference_t<decltype(h_p)>, hnode, ms_env_type, linalg::tensor<T, 3, backend>>(hinf(), &hinf.parent()(), h_p, A, nullptr, nullptr, row, hinds, &cis, mode, res)));
                if (apply_projector){CALL_AND_HANDLE(single_set::project_upper(c, A(row).as_rank_3(mode), res, hinds.size(), nworkers), "Failed to project the multiset two site energy terms.");}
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
