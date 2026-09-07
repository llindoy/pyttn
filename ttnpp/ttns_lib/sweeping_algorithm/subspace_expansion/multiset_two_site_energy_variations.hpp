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

#include <cmath>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

#include "two_site_energy_variations.hpp"
#include "../../ttn/multiset_helpers/multiset_action_selection.hpp"
#include <common/work_dispatcher.hpp>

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

        using ms_environment_type = sop_environment<T, backend, ms_ttn>;
        using spo_core = typename ms_environment_type::spo_core;
        using mfo_core = typename ms_environment_type::mfo_core;
        using kpo = kronecker_product_operator_mel<T, backend>;
        using dense_engine = dense_section_engine<T, backend>;
        using dense_type = dense_section<T, backend>;

        using ms_env_container_type = typename ms_environment_type::container_type;
        using ms_env_node_type = typename ms_env_container_type::node_type;
        using ms_env_type = typename ms_environment_type::environment_type;
        using ms_sop_node_type = typename ms_environment_type::sop_node_type;

        using hnode = ms_ttn_node<value_type, backend>;
        using vec = linalg::vector<value_type, backend>;
        using mat = linalg::matrix<value_type, backend>;
        using triad = std::vector<mat>;
        using rank_4 = std::vector<linalg::tensor<value_type, 3, backend>>;

        /*
         * TEMPORARY LOCALISATION PROBE (PYTTN_MS_NAN_PROBE=1, default off).
         * Used together with PYTTN_CUDA_POISON_ALLOC to say which operand of the
         * multiset two site variance is read before it is written: the poison
         * makes an unwritten device buffer read back as NaN, and this reports
         * the first operand at each site that carries one.
         */
        static inline bool nan_probe_enabled()
        {
            static const bool e = []() -> bool
            {
                const char *v = std::getenv("PYTTN_MS_NAN_PROBE");
                return (v != nullptr && v[0] == '1');
            }();
            return e;
        }

        template <typename MT>
        static inline void nan_probe(const char *site, const MT &m)
        {
            if (!nan_probe_enabled())
            {
                return;
            }
            try
            {
                mat dev;
                dev = m;
                linalg::matrix<value_type, linalg::blas_backend> host;
                host = dev;
                bool bad = false;
                for (size_type i = 0; i < host.shape(0) && !bad; ++i)
                {
                    for (size_type j = 0; j < host.shape(1) && !bad; ++j)
                    {
                        const value_type v = host(i, j);
                        if (std::isnan(std::real(v)) || std::isnan(std::imag(v)))
                        {
                            bad = true;
                        }
                    }
                }
                if (bad)
                {
                    static std::mutex mtx;
                    static std::set<std::string> seen;
                    std::lock_guard<std::mutex> lock(mtx);
                    if (seen.insert(std::string(site)).second)
                    {
                        logging::warn(std::string("MS_NAN_PROBE: ") + site + " contains NaN, shape " + std::to_string(host.shape(0)) + " x " + std::to_string(host.shape(1)));
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::warn(std::string("MS_NAN_PROBE: ") + site + " could not be inspected: " + ex.what());
            }
        }

    public:
        // Total number of two-site-variance terms contributing to set index `row`
        static inline size_type get_nterms(const multiset_sttn_node_data<T, backend> &h, size_type row, const ms_env_type &hprim, const multiset_action_selection *selection = nullptr)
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
                    nterms += h[row][ci].nterms();
                    if (hprim.Eshift(row, ci) != T(0))
                    {
                        ++nterms;
                    }
                }
            }
            return nterms;
        }

        static inline void set_indices(const multiset_sttn_node_data<T, backend> &h, size_type row, linalg::vector<size_type> &hinds, linalg::vector<size_type> &cis, linalg::vector<T> &coeffs, const ms_env_type &hprim, const multiset_action_selection *selection = nullptr)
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
        static inline void construct_two_site_energy_terms_lower(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, const ms_env_type &hprim, triad &res, triad &HA, triad &temp, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, const RSetType &rset, const std::vector<real_type> &src_amp, const std::vector<uint8_t> &src_r_valid, size_type nworkers, bool apply_projector = true, const multiset_action_selection */*selection*/ = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("constructing the multiset terms required to evaluate the two site energy terms on the node further from the root of the ttn.");
#endif
            try
            {
                const auto &a = A(row).as_matrix();
                ASSERT(nworkers <= HA.size() && nworkers <= temp.size(), "Failed to construct the multiset two site energy terms.  More workers were requested than there are scratch buffer slots.");
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    size_type ci = cis[r];
                    const auto &hcinf = hinf()[row][ci];
                    size_type col = hcinf.col();
                    bool diagonal = (col == row);
                    bool is_eshift_term = (ind == hcinf.nterms());

                    size_type rawdim1 = diagonal ? A(row).size(1) : A(col).size(1);
                    CALL_AND_HANDLE(HA[ti].resize(A(row).size(0), rawdim1), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), rawdim1), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(res[r].resize(A(row).size(0), rawdim1), "Failed to resize array.");
                    CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");

                    if (A.is_leaf())
                    {
                        const auto &hprimblock = hprim.mode_operators(row, ci);
                        if (is_eshift_term)
                        {
                            CALL_AND_HANDLE(res[r] += A(col).as_matrix(), "Failed to apply Eshift identity contribution.");
                        }
                        else if (hcinf[ind].is_identity_spf())
                        {

                            T coeff(0);
                            for (size_type i = 0; i < hcinf[ind].spf_coeff().size(); ++i)
                            {
                                coeff += hcinf[ind].spf_coeff(i);
                            }
                            CALL_AND_HANDLE(res[r] += coeff * A(col).as_matrix(), "Failed to apply identity contribution.");
                        }
                        else
                        {
                            for (size_type i = 0; i < hcinf[ind].nspf_terms(); ++i)
                            {
                                auto &indices = hcinf[ind].spf_indexing()[i][0];
                                CALL_AND_HANDLE(hprimblock[indices[0]][indices[1]].apply(A(col).as_matrix(), HA[ti]), "Failed to apply leaf operator.");
                                CALL_AND_HANDLE(res[r] += hcinf[ind].spf_coeff(i) * HA[ti], "Failed to apply matrix product to obtain result.");
                            }
                        }
                    }
                    else if (ind < hcinf.dense_width())
                    {
                        {
                            ms_sop_env_slice<T, backend> hslice(h, row, ci);
                            const auto &nd = hcinf.dense_tensor();
                            const auto &dims = hcinf.dense_child_dims();
                            const size_type nrows = nd.shape(0);

                            nd.from_host();
                            std::vector<std::array<size_type, 2>> spinds;
                            for (size_type flat = 0; flat < nrows; ++flat)
                            {
                                const T wv = nd(flat, ind);
                                if (wv == T(0))
                                {
                                    continue;
                                }
                                CALL_AND_HANDLE(dense_engine::row_factors(flat, dims, spinds), "Failed to decode the dense section's child multi-index.");
                                if (diagonal)
                                {
                                    CALL_AND_HANDLE(kpo::kron_prod([&hslice](size_t nu, size_t cri)
                                                                   { return hslice[nu]().spf(cri); },
                                                                   spinds, A(row), temp[ti], HA[ti]),
                                                    "Failed to apply kronecker product operator for a dense section entry.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(kpo::kron_prod([&hslice](size_t nu, size_t cri)
                                                                   { return hslice[nu]().spf(cri); },
                                                                   [&hslice](size_t nu)
                                                                   { return hslice[nu]().spf_id(); },
                                                                   spinds, A(row), A(col), temp[ti], HA[ti]),
                                                    "Failed to apply kronecker product operator for a dense section entry.");
                                }
                                CALL_AND_HANDLE(res[r] += wv * HA[ti], "Failed to accumulate the dense section contribution.");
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

                    if (src_r_valid.empty() || src_r_valid[col])
                    {
                        nan_probe("lower: rset[col]", rset[col]);
                        nan_probe("lower: res[r] before rset", res[r]);
                        CALL_AND_HANDLE(temp[ti] = res[r] * rset[col], "Failed to apply the source-set bond matrix.");
                        CALL_AND_HANDLE(res[r] = temp[ti], "Failed to copy the bond-matrix-weighted term back.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(temp[ti] = T(src_amp[col]) * res[r], "Failed to apply the source-set scalar amplitude.");
                        CALL_AND_HANDLE(res[r] = temp[ti], "Failed to copy the amplitude-weighted term back.");
                    }


                    if (!diagonal)
                    {
                        bool use_mf_id = is_eshift_term || hcinf.is_identity_mf_at(ind);
                        const auto &proj = use_mf_id ? h()(row, ci).mf_id() : h()(row, ci).mf(ind);
                        nan_probe(use_mf_id ? "lower: h(row,ci).mf_id()" : "lower: h(row,ci).mf(ind)", proj);
                        nan_probe("lower: res[r] before mf projection", res[r]);
                        CALL_AND_HANDLE(temp[ti] = res[r] * trans(proj), "Failed to project the driving term onto row's own hrank.");
                        CALL_AND_HANDLE(res[r] = temp[ti], "Failed to project the driving term onto row's own hrank.");
                    }

                    if (apply_projector)
                    {
                        CALL_AND_HANDLE(temp[ti].resize(A(row).size(1), A(row).size(1)), "Failed to resize temporary array.");
                        CALL_AND_HANDLE(temp[ti] = adjoint(a) * res[r], "Failed to compute matrix element.");
                        CALL_AND_HANDLE(res[r] -= a * temp[ti], "Failed to subtract off the projected contribution to the Hamiltonian.");
                        CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    }
                });
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the multiset one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        static inline void construct_two_site_energy_terms_upper(hnode &A, size_type row, const ms_sop_node_type &hinf, ms_env_node_type &h, rank_4 &res, triad &HA, triad &temp, triad &temp2, const linalg::vector<size_type> &hinds, const linalg::vector<size_type> &cis, size_type nworkers, bool apply_projector = true)
        {
#ifdef TRACE_LOG
            logging::trace("constructing the multiset terms required to evaluate the two site energy terms on the node closer to the root of the ttn.");
#endif
            try
            {
                size_type mode = h.child_id();
                const auto &hinf_p = hinf.parent();

                auto complete_skip_mode_projection = [&A, row, mode](size_type col, ms_sop_env_slice<T, backend> &hslice, mat &HAt, mat &tempt)
                {
                    auto _row3 = A(row).as_rank_3(mode);
                    auto _col3 = A(col).as_rank_3(mode);
                    auto _temp3 = tempt.reinterpret_shape(_row3.shape(0), _col3.shape(1), _row3.shape(2));
                    CALL_AND_HANDLE(HAt.resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    auto _HA3 = HAt.reinterpret_shape(_row3.shape(0), _row3.shape(1), _row3.shape(2));
                    nan_probe("upper: hslice().spf_id()", hslice().spf_id());
                    nan_probe("upper: tempt before skip-slot projection", tempt);
                    CALL_AND_HANDLE(_HA3 = contract_mode(hslice().spf_id(), _temp3), "Failed to complete the skip-slot projection.");
                    CALL_AND_HANDLE(tempt = HAt, "Failed to copy the skip-slot-projected result back into the working buffer.");
                };

                ASSERT(nworkers <= HA.size() && nworkers <= temp.size() && nworkers <= temp2.size(), "Failed to construct the multiset two site energy terms.  More workers were requested than there are scratch buffer slots.");
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    size_type ci = cis[r];
                    const auto &hcinf = hinf()[row][ci];
                    const auto &hcinf_p = hinf_p()[row][ci];
                    size_type col = hcinf.col();
                    bool diagonal = (col == row);

                    CALL_AND_HANDLE(HA[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A(row).size(0), A(row).size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");

                    auto rmat = res[r].reinterpret_shape(A(row).shape(0), A(row).shape(1));

                    ms_sop_env_slice<T, backend> hslice(h, row, ci);
                    auto h_p = hslice.parent();
                    if (ind == hcinf.nterms())
                    {
                        nan_probe("upper: A(col) before kpo_id", A(col).as_matrix());
                        CALL_AND_HANDLE(kpo::kpo_id(h_p, A(col), mode, HA[ti], temp[ti]), "Failed to apply kronecker product operator.");
                        nan_probe("upper: temp[ti] after kpo_id", temp[ti]);
                        nan_probe("upper: h_p().mf_id()", h_p().mf_id());
                        CALL_AND_HANDLE(HA[ti] = temp[ti] * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                        CALL_AND_HANDLE(temp[ti] = HA[ti], "Failed to copy the parent-mf-projected result back into the working buffer.");
                        CALL_AND_HANDLE(complete_skip_mode_projection(col, hslice, HA[ti], temp[ti]), "Failed to complete the skip-slot projection.");
                        CALL_AND_HANDLE(rmat += temp[ti], "Failed to accumulate the projected mean field contribution.");
                    }
                    else if (ind < hcinf.dense_mf_width())
                    {
                        {
                            const auto &nd_p = hcinf_p.dense_tensor();
                            const auto &dims_p = hcinf_p.dense_child_dims();
                            const size_type dwp = hcinf_p.dense_width();
                            const size_type nmodes_p = dims_p.size();
                            const size_type dmw = hcinf.dense_mf_width();

                            ASSERT(dwp > 0 && mode < nmodes_p && dims_p[mode] == dmw,
                                   "Failed to construct the multiset two site energy terms.  The parent's dense block does not match this node's dense mean field width.");

                            // See the matching comment in the spf pass - scalar reads, so one
                            // explicit host sync serves both backends.
                            nd_p.from_host();

                            size_type stride = 1;
                            for (size_type nu = mode + 1; nu < nmodes_p; ++nu)
                            {
                                stride *= dims_p[nu];
                            }
                            size_type npre = 1;
                            for (size_type nu = 0; nu < mode; ++nu)
                            {
                                npre *= dims_p[nu];
                            }

                            std::vector<std::array<size_type, 2>> sib;
                            std::vector<size_type> pc(nmodes_p, 0);
                            mat base;
                            mat Sq;
                            for (size_type pre = 0; pre < npre; ++pre)
                            {
                                for (size_type post = 0; post < stride; ++post)
                                {
                                    dense_type::sibling_factors(pre, post, mode, dims_p, pc, sib);

                                    if (diagonal)
                                    {
                                        CALL_AND_HANDLE(kpo::kron_prod([&h_p](size_t nu, size_t cri)
                                                                       { return h_p[nu]().spf(cri); },
                                                                       sib, A(row), HA[ti], temp[ti]),
                                                        "Failed to evaluate action of kronecker product operator.");
                                    }
                                    else
                                    {
                                        CALL_AND_HANDLE(kpo::kron_prod([&h_p](size_t nu, size_t cri)
                                                                       { return h_p[nu]().spf(cri); },
                                                                       [&h_p](size_t nu)
                                                                       { return h_p[nu]().spf_id(); },
                                                                       sib, A(row), A(col), mode, HA[ti], temp[ti]),
                                                        "Failed to evaluate action of kronecker product operator.");
                                    }
                                    CALL_AND_HANDLE(base = temp[ti], "Failed to store the sibling contraction.");

                                    for (size_type q = 0; q < dwp; ++q)
                                    {
                                        const size_type flat_p = (pre * dmw + ind) * stride + post;
                                        const T wv = nd_p(flat_p, q);
                                        if (wv == T(0))
                                        {
                                            continue;
                                        }
                                        if (!hcinf_p.is_identity_mf_at(q))
                                        {
                                            CALL_AND_HANDLE(Sq = base * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                                        }
                                        else if (!diagonal)
                                        {
                                            CALL_AND_HANDLE(Sq = base * trans(h_p().mf_id()), "Failed to apply action of parent mean field operator.");
                                        }
                                        else
                                        {
                                            CALL_AND_HANDLE(Sq = base, "Failed to apply action of parent mean field operator.");
                                        }

                                        if (!diagonal)
                                        {
                                            CALL_AND_HANDLE(temp[ti] = Sq, "Failed to copy the parent-mf-projected result back into the working buffer.");
                                            CALL_AND_HANDLE(complete_skip_mode_projection(col, hslice, HA[ti], temp[ti]), "Failed to complete the skip-slot projection.");
                                            CALL_AND_HANDLE(Sq = temp[ti], "Failed to copy the skip-slot-projected result back.");
                                        }
                                        CALL_AND_HANDLE(rmat += wv * Sq, "Failed to accumulate the dense mean field contribution.");
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        for (size_type it = 0; it < hcinf[ind].nmf_terms(); ++it)
                        {
                            size_type pi = hcinf[ind].mf_indexing()[it].parent_index();
                            bool no_sibling = hcinf[ind].mf_indexing()[it].sibling_indices().size() == 0;

                            if (diagonal)
                            {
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
                                CALL_AND_HANDLE(temp[ti] = HA[ti], "Failed to copy the parent-mf-projected result back into the working buffer.");
                                CALL_AND_HANDLE(complete_skip_mode_projection(col, hslice, HA[ti], temp[ti]), "Failed to complete the skip-slot projection.");
                                CALL_AND_HANDLE(rmat += hcinf[ind].mf_coeff(it) * temp[ti], "Failed to accumulate the projected mean field contribution.");
                            }
                        }
                    }

                    if (apply_projector)
                    {
                        CALL_AND_HANDLE(temp[ti] = conj(A(row).as_matrix()), "Failed to compute conjugate of the A matrix.");
                        try
                        {
                            auto _A = A(row).as_rank_3(mode);
                            auto _temp = temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));

                            CALL_AND_HANDLE(HA[ti].resize(_A.shape(1), _A.shape(1)), "Failed to resize temporary array.");
                            auto contract_val = linalg::tensordot(res[r], _temp, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, temp2[ti].capacity(), "multiset_two_site_energy_variations.hpp: multiset mean field projector");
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
                    }
                });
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
