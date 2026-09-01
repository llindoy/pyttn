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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_

#include <algorithm>
#include <type_traits>

#include "../../common/kronecker_product_operator_helper.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{

    template <typename T, typename backend = linalg::blas_backend>
    class two_site_variations
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using environment_type = sop_environment<T, backend>;
        using spo_core = typename environment_type::spo_core;
        using mfo_core = typename environment_type::mfo_core;
        using kpo = kronecker_product_operator_mel<T, backend>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_value_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;
        using sop_node_type = typename environment_type::sop_node_type;

        using hnode = ttn_node<value_type, backend>;
        using hdata = ttn_node_data<value_type, backend>;
        using vec = linalg::vector<value_type, backend>;
        using mat = linalg::matrix<value_type, backend>;
        using triad = std::vector<mat>;
        using rank_4 = std::vector<linalg::tensor<value_type, 3, backend>>;
        using dmat_type = linalg::diagonal_matrix<real_type, backend>;

    protected:
        // Worker budget for the term-axis dispatch inside operator() below.
        // Set from the subspace-expansion engine, which in turn gets it from
        // sweeping_algorithm's two user-facing knobs (num_threads /
        // set_var_num_threads) via ttns::total_worker_count - the same single
        // flattened budget every other migrated site uses.  Defaults to 1, so
        // an unconfigured object behaves exactly as before.
        size_type m_nthreads = 1;

        // Per-worker scratch for the parallel branch of operator().  Held here
        // (rather than allocated per call) in keeping with the persistent
        // buffer convention the rest of this code follows; `mutable` because
        // operator() is const - it is passed to the Krylov engine by const
        // reference.  Empty until the first parallel call.
        mutable triad m_wt2;
        mutable triad m_wtemp2;
        mutable triad m_wtemp3;
        mutable triad m_wacc1;
        mutable triad m_wacc2;

    public:
        two_site_variations() {}

        two_site_variations(const two_site_variations &o) = default;
        two_site_variations(two_site_variations &&o) = default;
        two_site_variations &operator=(const two_site_variations &o) = default;
        two_site_variations &operator=(two_site_variations &&o) = default;

    public:
        // `n` is the total flattened worker budget (see total_worker_count),
        // not one of the two per-axis counts.
        void set_nthreads(size_type n) { m_nthreads = n < 1 ? 1 : n; }
        size_type nthreads() const { return m_nthreads; }

    public:
        static inline size_type get_nterms(const sttn_node_data<T, backend> &h)
        {
            size_type two_site_energy_terms = 0;
            for (size_type ind = 0; ind < h.nterms(); ++ind)
            {
                if (!h.is_identity_mf_at(ind) && !h.is_identity_spf_at(ind))
                {
                    ++two_site_energy_terms;
                }
            }
            return two_site_energy_terms;
        }

        static inline void set_indices(const sttn_node_data<T, backend> &h, linalg::vector<size_type> &hinds, linalg::vector<T> &coeffs)
        {
            size_type two_site_energy_terms = 0;
            for (size_type ind = 0; ind < h.nterms(); ++ind)
            {
                if (!h.is_identity_mf_at(ind) && !h.is_identity_spf_at(ind))
                {
                    hinds[two_site_energy_terms] = ind;
                    coeffs[two_site_energy_terms] = h.coeff_at(ind);
                    ++two_site_energy_terms;
                }
            }
        }

        static inline size_type leading_below(const linalg::vector<size_type> &hinds, size_type width)
        {
            size_type n = 0;
            while (n < hinds.size() && hinds[n] < width)
            {
                ++n;
            }
            return n;
        }

        static inline void construct_two_site_energy_terms_lower(hnode &A, const sop_node_type &hinf, const env_node_type &h, const env_type &hprim, triad &res, triad &HA, triad &temp, const linalg::vector<size_type> &hinds, const mat &rmat, size_type nworkers, bool apply_projector = true)
        {
#ifdef TRACE_LOG
            logging::trace("constructing terms required to evaluate the two site energy terms on the node further from the root of the ttn.");
#endif
            try
            {
                const auto &a = A().as_matrix();

                const size_type dw = hinf().dense_width();
                const size_type ndense = leading_below(hinds, dw);

                if (ndense > 0)
                {
                    ASSERT(!A.is_leaf(), "Failed to construct the two site energy terms.  A leaf node cannot carry a dense section.");
                    const auto &nd = hinf().dense_tensor();
                    const auto &dims = hinf().dense_child_dims();
                    const size_type nrows = nd.shape(0);

                    // The dense coefficients enter only as scalars multiplying a
                    // backend-resident accumulation, so one host copy of the (small) block
                    // serves both backends.  from_host() is called explicitly rather than
                    // relying on the lazy sync inside operator(): that sync fires only once
                    // per object lifetime, so it would hand back stale values here whenever
                    // the coefficients have been updated on the device since.
                    nd.from_host();

                    CALL_AND_HANDLE(HA[0].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[0].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    for (size_type r = 0; r < ndense; ++r)
                    {
                        CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");
                    }

                    std::vector<std::array<size_type, 2>> spinds;
                    for (size_type flat = 0; flat < nrows; ++flat)
                    {
                        CALL_AND_HANDLE(spo_core::dense_row_factors(flat, dims, spinds), "Failed to decode the dense section's child multi-index.");
                        CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri)
                                                       { return h[nu]().spf(cri); },
                                                       spinds, A(), temp[0], HA[0]),
                                        "Failed to apply kronecker product operator for a dense section entry.");
                        for (size_type r = 0; r < ndense; ++r)
                        {
                            const T wv = nd(flat, hinds[r]);
                            if (wv != T(0))
                            {
                                CALL_AND_HANDLE(res[r] += wv * HA[0], "Failed to accumulate the dense section contribution.");
                            }
                        }
                    }
                }

                ASSERT(nworkers <= HA.size() && nworkers <= temp.size(), "Failed to construct the two site energy terms.  More workers were requested than there are scratch buffer slots.");
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    ASSERT(!hinf().is_identity_mf_at(ind) && !hinf().is_identity_spf_at(ind), "Invalid index.");

                    CALL_AND_HANDLE(HA[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    if (ind >= dw)
                    {
                        CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");
                    }

                    //dense handled
                    if (ind < dw){}
                    else if (A.is_leaf())
                    {
                        for (size_type i = 0; i < hinf()[ind].nspf_terms(); ++i)
                        {
                            auto &indices = hinf()[ind].spf_indexing()[i][0];
                            CALL_AND_HANDLE(hprim(indices[0], indices[1]).apply(a, HA[ti]), "Failed to apply leaf operator.");
                            CALL_AND_HANDLE(res[r] += hinf()[ind].spf_coeff(i) * HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                    }
                    else
                    {
                        for (size_type i = 0; i < hinf()[ind].nspf_terms(); ++i)
                        {
                            CALL_AND_HANDLE(spo_core::kron_prod(h, hinf(), ind, i, A(), temp[ti], HA[ti]), "Failed to apply kronecker product operator.");
                            CALL_AND_HANDLE(res[r] += hinf()[ind].spf_coeff(i) * HA[ti], "Failed to apply matrix product to obtain result.");
                        }
                    }

                    // now we multiply res[r] by rmat to get the correct factor in place
                    CALL_AND_HANDLE(HA[ti] = res[r] * rmat, "Failed to apply r-tensor.");
                    CALL_AND_HANDLE(res[r] = HA[ti], "Failed to copy HA ti back to res.");

                    if (apply_projector)
                    {
                        // now apply the orthogonal complement projector to this result and reaccumulate it in res
                        CALL_AND_HANDLE(temp[ti].resize(A().size(1), A().size(1)), "Failed to resize temporary array.");
                        CALL_AND_HANDLE(temp[ti] = adjoint(a) * res[r], "Failed to compute matrix element.");
                        CALL_AND_HANDLE(res[r] -= a * temp[ti], "Failed to subtract off the projected contribution to the Hamiltonian.");
                        CALL_AND_HANDLE(temp[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    }
                });
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        // `nworkers`: see construct_two_site_energy_terms_lower above.
        static inline void construct_two_site_energy_terms_upper(hnode &A, const sop_node_type &hinf, const env_node_type &h, rank_4 &res, triad &HA, triad &temp, triad &temp2, const linalg::vector<size_type> &hinds, size_type nworkers, bool apply_projector = true)
        {
#ifdef TRACE_LOG
            logging::trace("constructing terms required to evaluate the two site energy terms on the node closer to the root of the ttn.");
#endif
            try
            {
                size_type mode = h.child_id();
                const auto &h_p = h.parent();
                const auto &hinf_p = hinf.parent();

                const size_type dmw = hinf().dense_mf_width();
                const size_type ndense = leading_below(hinds, dmw);

                if (ndense > 0)
                {
                    const auto &nd_p = hinf_p().dense_tensor();
                    const auto &dims_p = hinf_p().dense_child_dims();
                    const size_type dwp = hinf_p().dense_width();
                    const size_type nmodes_p = dims_p.size();

                    ASSERT(dwp > 0 && mode < nmodes_p && dims_p[mode] == dmw,
                           "Failed to construct the two site energy terms.  The parent's dense block does not match this node's dense mean field width.");

                    // See the matching comment in the spf pass: the coefficients are read as
                    // scalars, so a single explicit host sync serves both backends.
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

                    CALL_AND_HANDLE(HA[0].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[0].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    mat Sq(A().size(0), A().size(1));
                    for (size_type r = 0; r < ndense; ++r)
                    {
                        CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");
                    }

                    std::vector<std::array<size_type, 2>> sib;
                    std::vector<size_type> pc(nmodes_p, 0);
                    for (size_type pre = 0; pre < npre; ++pre)
                    {
                        for (size_type post = 0; post < stride; ++post)
                        {
                            sib.clear();
                            size_type rem = pre;
                            for (size_type nu = mode; nu-- > 0;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            rem = post;
                            for (size_type nu = nmodes_p; nu-- > mode + 1;)
                            {
                                pc[nu] = rem % dims_p[nu];
                                rem /= dims_p[nu];
                            }
                            for (size_type nu = 0; nu < nmodes_p; ++nu)
                            {
                                if (nu != mode)
                                {
                                    sib.push_back({{nu, pc[nu]}});
                                }
                            }

                            CALL_AND_HANDLE(kpo::kron_prod([&h](size_t nu, size_t cri)
                                                           { return h.parent()[nu]().spf(cri); },
                                                           sib, A(), temp[0], HA[0]),
                                            "Failed to evaluate action of kronecker product operator.");

                            for (size_type q = 0; q < dwp; ++q)
                            {
                                if (!hinf_p().is_identity_mf_at(q))
                                {
                                    CALL_AND_HANDLE(Sq = HA[0] * trans(h_p().mf(q)), "Failed to apply action of parent mean field operator.");
                                }
                                else
                                {
                                    CALL_AND_HANDLE(Sq = HA[0], "Failed to apply action of parent mean field operator.");
                                }

                                for (size_type r = 0; r < ndense; ++r)
                                {
                                    // flat_p = (pre * dims_p[mode] + ind) * stride + post
                                    const size_type flat_p = (pre * dmw + hinds[r]) * stride + post;
                                    const T wv = nd_p(flat_p, q);
                                    if (wv != T(0))
                                    {
                                        auto rm = res[r].reinterpret_shape(A().shape(0), A().shape(1));
                                        CALL_AND_HANDLE(rm += wv * Sq, "Failed to accumulate the dense mean field contribution.");
                                    }
                                }
                            }
                        }
                    }
                }

                ASSERT(nworkers <= HA.size() && nworkers <= temp.size() && nworkers <= temp2.size(), "Failed to construct the two site energy terms.  More workers were requested than there are scratch buffer slots.");
                dispatch_work_items<backend>(hinds.size(), nworkers, 0, [&](size_type r, size_type ti)
                {
                    size_type ind = hinds[r];
                    ASSERT(!hinf().is_identity_mf_at(ind) && !hinf().is_identity_spf_at(ind), "Invalid index.");

                    CALL_AND_HANDLE(HA[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    CALL_AND_HANDLE(temp[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
                    if (ind >= dmw)
                    {
                        CALL_AND_HANDLE(res[r].fill_zeros(), "Failed to fill array with zeros.");

                        auto rmat = res[r].reinterpret_shape(A().shape(0), A().shape(1));

                        for (size_type it = 0; it < hinf()[ind].nmf_terms(); ++it)
                        {
                            size_type pi = hinf()[ind].mf_indexing()[it].parent_index();

                            CALL_AND_HANDLE(mfo_core::kron_prod(h, hinf(), ind, it, A(), HA[ti], temp[ti]), "Failed to evaluate action of kronecker product operator.");
                            if (!hinf_p().is_identity_mf_at(pi))
                            {
                                CALL_AND_HANDLE(rmat += hinf()[ind].mf_coeff(it) * temp[ti] * trans(h_p().mf(pi)), "Failed to apply action of parent mean field operator.");
                            }
                            else
                            {
                                rmat += hinf()[ind].mf_coeff(it) * temp[ti];
                            }
                        }
                    }

                    if (apply_projector)
                    {
                        // now apply the orthogonal complement projector to this result and reaccumulate it in res
                        CALL_AND_HANDLE(temp[ti] = conj(A().as_matrix()), "Failed to compute conjugate of the A matrix.");

                        // check that this is the correct projection
                        try
                        {
                            auto _A = A().as_rank_3(mode);
                            auto _temp = temp[ti].reinterpret_shape(_A.shape(0), _A.shape(1), _A.shape(2));

                            CALL_AND_HANDLE(HA[ti].resize(_A.shape(1), _A.shape(1)), "Failed to resize temporary array.");
                            auto contract_val = contract(res[r], 0, 2, _temp, 0, 2);
                            if (contract_val.requires_workspace())
                            {
                                CALL_AND_HANDLE(temp2[ti].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                            }
                            CALL_AND_HANDLE(HA[ti] = contract_val.bind_workspace(temp2[ti]), "Failed when evaluating the final contraction.");
                            CALL_AND_HANDLE(res[r] -= contract(HA[ti], 1, _A, 1), "Failed to contract the final res array with matrix.");
                            CALL_AND_HANDLE(HA[ti].resize(A().size(0), A().size(1)), "Failed to resize temporary array.");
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
                RAISE_EXCEPTION("Failed to compute the one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        static inline void construct_two_site_energy(const linalg::vector<T> &hcoeff, const triad &h2s1, const rank_4 &h2s2, mat &temp, mat &res)
        {
#ifdef TRACE_LOG
            logging::trace("computing the two site energy variance associated with two tensors.");
#endif
            try
            {
                ASSERT(h2s1.size() == h2s2.size(), "Incorrect site terms.");
                ASSERT(h2s1.size() == hcoeff.size(), "Incorrect site terms.");
                if (h2s1.size() == 0)
                {
                    CALL_AND_HANDLE(res.fill_zeros(), "Failed to fill the two site energy object with zeros.");
                    return;
                }

                CALL_AND_HANDLE(temp.fill_zeros(), "Failed to fill the two site energy object with zeros.");
                auto ttens = temp.reinterpret_shape(h2s2[0].size(0), h2s1[0].size(0), h2s2[0].size(2));
                auto rtens = res.reinterpret_shape(h2s1[0].size(0), h2s2[0].size(0), h2s2[0].size(2));
                for (size_type r = 0; r < h2s1.size(); ++r)
                {
                    auto contraction = contract(hcoeff[r] * h2s1[r], 1, h2s2[r], 1);
                    CALL_AND_HANDLE(ttens += contraction, "Failed to contract element into res.");
                }
                rtens = linalg::transpose(ttens, {1, 0, 2});
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute two site energy.");
            }
        }

        inline void resize_worker_scratch(size_type nworkers) const
        {
            if (m_wt2.size() < nworkers)
            {
                m_wt2.resize(nworkers);
                m_wtemp2.resize(nworkers);
                m_wtemp3.resize(nworkers);
                m_wacc1.resize(nworkers);
                m_wacc2.resize(nworkers);
            }
        }

        template <typename vtype, typename rtype>
        inline void operator()(const vtype &v, const linalg::vector<T> &hcoeff, triad &op1, rank_4 &op2, size_type nterms, mat &t1, mat &t2, mat &temp2, mat& temp3, bool MconjM, rtype &res) const
        {
#ifdef TRACE_LOG
            logging::trace("evaluating the action of the projected two site hamiltonian on a vector.");
#endif
            try
            {
                if (op2.size() == 0 || nterms == 0)
                {
                    res = T(0.0) * v;
                }
                else if (std::min(m_nthreads, nterms) > 1)
                {
                    const size_type nworkers = std::min(m_nthreads, nterms);
                    CALL_AND_HANDLE(resize_worker_scratch(nworkers), "Failed to allocate the per-worker scratch buffers.");

                    res = T(0.0) * v;
                    const size_type t2size = op2[0].shape(1);

                    if (MconjM)
                    {
                        const size_type n1 = op1[0].shape(0);
                        CALL_AND_HANDLE(t1.resize(n1, 1), "Failed to resize t1 vector to the required size");
                        auto t1vec = t1.reinterpret_shape(t1.shape(0));

                        auto vtens = v.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));
                        auto rtens = res.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(m_wt2[w].resize(t2size, 1), "Failed to resize per-worker t2 buffer.");
                            CALL_AND_HANDLE(m_wacc1[w].resize(n1, 1), "Failed to resize per-worker accumulator.");
                            CALL_AND_HANDLE(m_wacc1[w].fill_zeros(), "Failed to zero per-worker accumulator.");
                        }

                        // t1 = M v
                        dispatch_work_items<backend>(nterms, nworkers, 0, [&](size_type r, size_type w)
                        {
                            auto t2vecw = m_wt2[w].reinterpret_shape(m_wt2[w].shape(0));
                            auto accvecw = m_wacc1[w].reinterpret_shape(m_wacc1[w].shape(0));

                            auto contract_val = contract(op2[r], 0, 2, vtens, 0, 2);
                            if (contract_val.requires_workspace())
                            {
                                CALL_AND_HANDLE(m_wtemp3[w].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                            }
                            CALL_AND_HANDLE(m_wt2[w] = contract_val.bind_workspace(m_wtemp3[w]), "Failed to contract op2 with the tensor representation of the input array.");
                            CALL_AND_HANDLE(accvecw += hcoeff[r] * op1[r] * t2vecw, "Failed to compute the t1 vector.");
                        });

                        CALL_AND_HANDLE(t1.fill_zeros(), "Failed to zero the t1 vector.");
                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(t1vec += m_wacc1[w].reinterpret_shape(m_wacc1[w].shape(0)), "Failed to reduce the per-worker t1 accumulators.");
                        }

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(m_wtemp2[w].resize(op1[0].shape(0), op1[0].shape(1)), "Failed to reshape per-worker temporary array.");
                            CALL_AND_HANDLE(m_wacc2[w].resize(op2[0].shape(0) * op2[0].shape(2), 1), "Failed to resize per-worker accumulator.");
                            CALL_AND_HANDLE(m_wacc2[w].fill_zeros(), "Failed to zero per-worker accumulator.");
                        }

                        // res = Mconj t1
                        dispatch_work_items<backend>(nterms, nworkers, 0, [&](size_type r, size_type w)
                        {
                            auto t2vecw = m_wt2[w].reinterpret_shape(m_wt2[w].shape(0));
                            auto acctensw = m_wacc2[w].reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));
                            CALL_AND_HANDLE(t2vecw = linalg::conj(hcoeff[r]) * (linalg::trans(op1[r]) * linalg::conj(t1vec)).bind_conjugate_workspace(m_wtemp2[w]), "Failed to compute the t2prime vector.");
                            CALL_AND_HANDLE(acctensw += contract(op2[r], 1, m_wt2[w], 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        });

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(rtens += m_wacc2[w].reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2)), "Failed to reduce the per-worker result accumulators.");
                        }
                        res = linalg::conj(res);
                    }
                    // M Mconj
                    else
                    {
                        const size_type n1 = op2[0].shape(0) * op2[0].shape(2);
                        CALL_AND_HANDLE(t1.resize(n1, 1), "Failed to resize t1 vector to the required size");
                        auto t1tens = t1.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(m_wt2[w].resize(t2size, 1), "Failed to resize per-worker t2 buffer.");
                            CALL_AND_HANDLE(m_wacc1[w].resize(n1, 1), "Failed to resize per-worker accumulator.");
                            CALL_AND_HANDLE(m_wacc1[w].fill_zeros(), "Failed to zero per-worker accumulator.");
                        }

                        // t1 = v M
                        dispatch_work_items<backend>(nterms, nworkers, 0, [&](size_type r, size_type w)
                        {
                            auto t2vecw = m_wt2[w].reinterpret_shape(m_wt2[w].shape(0));
                            auto acctensw = m_wacc1[w].reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));
                            CALL_AND_HANDLE(t2vecw = hcoeff[r] * linalg::trans(op1[r]) * v, "Failed to apply op1 to the input vector.");
                            CALL_AND_HANDLE(acctensw += contract(op2[r], 1, m_wt2[w], 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        });

                        CALL_AND_HANDLE(t1.fill_zeros(), "Failed to zero the t1 vector.");
                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(t1tens += m_wacc1[w].reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2)), "Failed to reduce the per-worker t1 accumulators.");
                        }

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(m_wtemp2[w].resize(op2[0].shape(0) * op2[0].shape(1), op2[0].shape(2)), "Failed to reshape per-worker temporary array.");
                            CALL_AND_HANDLE(m_wacc2[w].resize(op1[0].shape(0), 1), "Failed to resize per-worker accumulator.");
                            CALL_AND_HANDLE(m_wacc2[w].fill_zeros(), "Failed to zero per-worker accumulator.");
                        }

                        // r = t1 Mconj
                        dispatch_work_items<backend>(nterms, nworkers, 0, [&](size_type r, size_type w)
                        {
                            auto t2vecw = m_wt2[w].reinterpret_shape(m_wt2[w].shape(0));
                            auto accvecw = m_wacc2[w].reinterpret_shape(m_wacc2[w].shape(0));
                            auto contract_val = contract(linalg::conj(op2[r]), 0, 2, t1tens, 0, 2, m_wtemp2[w]);
                            if (contract_val.requires_workspace())
                            {
                                CALL_AND_HANDLE(m_wtemp3[w].resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                            }
                            CALL_AND_HANDLE(m_wt2[w] = contract_val.bind_workspace(m_wtemp3[w]), "Failed to contract op2 with the tensor representation of the input array.");
                            CALL_AND_HANDLE(accvecw += linalg::conj(hcoeff[r]) * (linalg::conj(op1[r]) * t2vecw), "Failed to contract op1 with temporary array.");
                        });

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(res += m_wacc2[w].reinterpret_shape(m_wacc2[w].shape(0)), "Failed to reduce the per-worker result accumulators.");
                        }
                    }
                }
                else
                {
                    res = T(0.0) * v;
                    CALL_AND_HANDLE(t2.resize(op2[0].shape(1), 1), "Failed to resize t1 vector to the required size");
                    auto t2vec = t2.reinterpret_shape(t2.shape(0));
                    if (MconjM)
                    {
                        CALL_AND_HANDLE(t1.resize(op1[0].shape(0), 1), "Failed to resize t2 vector to the required size");
                        t1.fill_zeros();
                        auto t1vec = t1.reinterpret_shape(t1.shape(0));

                        auto vtens = v.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));
                        auto rtens = res.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));
                        // t1 = M v

                        for (size_type r = 0; r < nterms; ++r)
                        {
                            auto contract_val = contract(op2[r], 0, 2, vtens, 0, 2);
                            if(contract_val.requires_workspace())
                            {
                                CALL_AND_HANDLE(temp3.resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                            }

                            // first apply op2 to the v matrix
                            CALL_AND_HANDLE(t2 = contract_val.bind_workspace(temp3), "Failed to contract op2 with the tensor representation of the input array.");

                            // now apply op1 to the t2 vector. This is simply a matrix vector product and we add the result to t1
                            CALL_AND_HANDLE(t1vec += hcoeff[r] * op1[r] * t2vec, "Failed to compute the t1 vector.");
                        }

                        CALL_AND_HANDLE(temp2.resize(op1[0].shape(0), op1[0].shape(1)), "Failed to reshape temp array.");
                        // res = Mconj t1
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            CALL_AND_HANDLE(t2vec = linalg::conj(hcoeff[r]) * (linalg::trans(op1[r]) * linalg::conj(t1vec)).bind_conjugate_workspace(temp2), "Failed to compute the t2prime vector.");
                            CALL_AND_HANDLE(rtens += contract(op2[r], 1, t2, 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        }
                        res = linalg::conj(res);
                    }
                    // M Mconj
                    else
                    {
                        CALL_AND_HANDLE(t1.resize(op2[0].shape(0) * op2[0].shape(2), 1), "Failed to resize t2 vector to the required size");
                        CALL_AND_HANDLE(temp2.resize(op2[0].shape(0) * op2[0].shape(1), op2[0].shape(2)), "Failed to reshape temp array.");
                        auto t1tens = t1.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));

                        t1.fill_zeros();

                        // t1 = v M
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            CALL_AND_HANDLE(t2vec = hcoeff[r] * linalg::trans(op1[r]) * v, "Failed to apply op1 to the input vector.");
                            CALL_AND_HANDLE(t1tens += contract(op2[r], 1, t2, 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        }

                        // r = t1 Mconj
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            auto contract_val =  contract(linalg::conj(op2[r]), 0, 2, t1tens, 0, 2, temp2);
                            if(contract_val.requires_workspace())
                            {
                                CALL_AND_HANDLE(temp3.resize(1, contract_val.working_size()), "Failed to resize working buffer.");
                            }
                            // first apply op2 to the v matrix
                            CALL_AND_HANDLE(t2 = contract_val.bind_workspace(temp3), "Failed to contract op2 with the tensor representation of the input array.");

                            // now apply op1 to the t2 vector. This is simply a matrix vector product and we add the result to t1
                            CALL_AND_HANDLE(res += linalg::conj(hcoeff[r]) * (linalg::conj(op1[r]) * t2vec), "Failed to contract op1 with temporary array.");
                        }
                    }
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply two-site energy variance object.");
            }
        }

        static inline real_type sum_of_squares(const dmat_type &pops)
        {
            pops.from_host();
            real_type total = real_type(0);
            for (size_type i = 0; i < pops.size(); ++i)
            {
                total += pops.at(i) * pops.at(i);
            }
            return total;
        }

        static inline size_type count_below_threshold(const dmat_type &pops, real_type norm, real_type threshold, orthogonality::truncation_mode trunc_mode)
        {
            pops.from_host();
            size_type count = 0;
            for (size_type i = 0; i < pops.size(); ++i)
            {
                if (trunc_mode == orthogonality::truncation_mode::singular_values_truncation)
                {
                    if (pops.at(i) / norm < threshold)
                    {
                        ++count;
                    }
                }
                else
                {
                    if (pops.at(i) * pops.at(i) / norm < threshold)
                    {
                        ++count;
                    }
                }
            }
            return count;
        }

        static inline size_type count_truncation_survivors(const linalg::diagonal_matrix<T, linalg::blas_backend> &S, size_type neigs_evaluated, orthogonality::truncation_mode trunc_mode, real_type scale, real_type threshold)
        {
            size_type nadd = 0;
            for (size_type i = 0; i < neigs_evaluated; ++i)
            {
                real_type sv = 0;
                CALL_AND_HANDLE(sv = std::real(S.at(i)), "Failed to access two site energy variance eigenvalues.");
                if (trunc_mode == orthogonality::truncation_mode::singular_values_truncation)
                {
                    if (sv > 0)
                    {
                        sv = std::sqrt(sv) * scale;
                    }
                }
                else
                {
                    if (sv > 0)
                    {
                        sv = sv * scale * scale;
                    }
                }
                // isfinite rather than !isnan: an overflowed eigensolver can hand
                // back +inf or absurd-but-finite magnitudes; neither is evidence of
                // real variance.  Anything beyond a generous physical ceiling is
                // treated as numerically meaningless rather than as a spawn signal.
                if (std::isfinite(sv) && sv < real_type(1e50) && sv > threshold)
                {
                    ++nadd;
                }
            }
            return nadd;
        }

        static inline void resize_two_site_buffers(triad &two_site_1, rank_4 &two_site_2, size_type n, const hdata &a1, const hdata &a2, size_type mode)
        {
            auto atens = a2.as_rank_3(mode);
            for (size_type _n = 0; _n < n; ++_n)
            {
                CALL_AND_HANDLE(two_site_1[_n].resize(a1.shape(0), a1.shape(1)), "Failed to reshape two-site energy buffer object.");
                CALL_AND_HANDLE(two_site_2[_n].resize(atens.shape(0), atens.shape(1), atens.shape(2)), "Failed to reshape two-site energy buffer object.");
            }
        }

        static inline void expand_matrix(mat &r, mat &temp, size_type iadd)
        {
#ifdef TRACE_LOG
            logging::trace("expanding the size of a matrix by adding rows and columns to it.");
#endif
            CALL_AND_HANDLE(temp.resize(r.shape(0), r.shape(1)), "Failed to resize temporary array.");
            CALL_AND_HANDLE(temp = r, "Failed to copy array into temporary buffer.");
            CALL_AND_HANDLE(r.resize(r.shape(0) + iadd, r.shape(1) + iadd), "Failed to resize matrix.");
            // Fill the entire r matrix with zeros to avoid any issues with uninitialised values
            CALL_AND_HANDLE(r.fill_zeros(), "Failed to fill the r matrix with zeros.");
            CALL_AND_HANDLE(r.set_subblock(temp), "Failed to expand R matrix");
        }
    };

#ifdef CEREAL_LIBRARY_FOUND

#endif


} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_//
