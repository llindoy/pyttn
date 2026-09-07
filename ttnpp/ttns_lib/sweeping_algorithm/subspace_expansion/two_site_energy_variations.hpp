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
#include <cstdlib>
#include <stdexcept>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>

#include "../../common/kronecker_product_operator_helper.hpp"
#include "../../core/dense_section_engine.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{
    namespace workspace_reserve
    {
        /*
         * The tensordots that make up the two site energy variance and the mean
         * field projector bind a workspace slot the caller reserved for them
         * (matrix_element_buffer::temp2, sized by workspace_size()).  A resize
         * past that reserve is not incorrect - the buffer simply grows - but it
         * is a silent mid-sweep REALLOCATION: it costs a pool allocation inside
         * the sweep and, because it changes which pool blocks the rest of the
         * sweep is served from, it makes the run's allocation history depend on
         * the state's shape.  Under lazy allocation the reserve is taken from
         * the state's CURRENT capacity, so a bond that grew during the run can
         * outrun it.
         *
         * WHAT THESE SITES ACTUALLY ASK FOR (unit E5b, measured on an A100).
         * The operand half of the requirement is bounded by the tree: every one
         * of these contractions pairs a rank three view of a node tensor with
         * another view of a node tensor (for the two site variance, the same
         * node with its bond mode collapsed to extent one), so the host route's
         * |X| + |Y| never exceeds 2 * maxcapacity and workspace_size() covers it
         * exactly.  The DEVICE route asks for something the tree does not bound
         * at all: cuTENSOR's plan for these shapes declares a required workspace
         * of its own, 131072 bytes for any contracted extent k >= 16 and zero
         * below it, whatever the operands' own sizes.  That is what used to fire
         * here - on a small adaptive tree the operands need a few hundred
         * elements and the plan wants 8192 - and it is why workspace_size() now
         * takes the larger of the two (matrix_element_buffer::
         * contraction_plan_reserve).
         *
         * Each site reports the first time it outruns its reserve, with the two
         * numbers, so an under-reserve is visible rather than silent.  Set
         * PYTTN_WORKSPACE_RESERVE_FATAL=1 to turn the report into a hard failure
         * (which is how the full suite gate pins the reserve down).
         */
        inline bool fatal()
        {
            static const bool f = []() -> bool
            {
                const char *v = std::getenv("PYTTN_WORKSPACE_RESERVE_FATAL");
                return (v != nullptr && v[0] == '1');
            }();
            return f;
        }

        inline void report(std::size_t wsize, std::size_t capacity, const char *site)
        {
            if (wsize <= capacity)
            {
                return;
            }
            static std::mutex m;
            static std::set<std::string> seen;
            const std::string msg = std::string("workspace reserve outrun at ") + site + ": tensordot wants " + std::to_string(wsize) + " elements, the bound slot reserves " + std::to_string(capacity) + ".  The buffer will be reallocated mid sweep.";
            {
                std::lock_guard<std::mutex> lock(m);
                if (seen.insert(std::string(site)).second)
                {
                    logging::warn(msg);
                }
            }
            if (fatal())
            {
                throw std::runtime_error(msg);
            }
        }
    } // namespace workspace_reserve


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
        using dense_engine = dense_section_engine<T, backend>;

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

        // What a per-worker slot is reserved at, pushed here by the owning
        // subspace expansion engine's reserve_buffers() (see set_worker_reserve).
        // Zero until it is, which is what an object nobody has sized behaves
        // like: the slots start empty and the first use grows them.
        size_type m_worker_capacity = 0;
        size_type m_worker_workspace = 0;

        // Grow every existing worker slot to the current reserve.  Grow only -
        // reallocate() sets a capacity exactly, so this must not run on a slot
        // that is already at least that big, or a later shrink of the reserve
        // would throw the reserve away.
        void reserve_worker_slots() const
        {
            auto reserve = [](triad &buffers, size_type n)
            {
                for (auto &b : buffers)
                {
                    if (b.capacity() < n)
                    {
                        b.reallocate(n);
                    }
                }
            };
            reserve(m_wt2, m_worker_capacity);
            reserve(m_wtemp2, m_worker_capacity);
            reserve(m_wacc1, m_worker_capacity);
            reserve(m_wacc2, m_worker_capacity);
            reserve(m_wtemp3, m_worker_workspace);
        }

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

        /*
         * What the parallel branch of operator() reserves per worker.
         *
         * The serial branch binds buffers the CALLER owns - the environment's
         * matrix_element_buffer - and those are reserved once at initialise();
         * the parallel branch binds this object's own per-worker slots instead,
         * and until this is called they are empty and the first contraction on
         * each worker grows them, which is the same mid-sweep reallocation the
         * reserve exists to prevent, one per worker.  The engines call this from
         * reserve_buffers(), so it is re-applied at every growth event too.
         *
         * capacity is the largest node tensor (every per-worker operand and
         * accumulator is one) and workspace is what a bound tensordot slot has
         * to provide (matrix_element_buffer::workspace_size of that capacity),
         * which is the reserve m_wtemp3 - the slot the two site contractions
         * bind - has to carry.  Nothing is allocated here unless the parallel
         * branch has already been entered: a single threaded run never
         * materialises a worker slot at all.
         */
        void set_worker_reserve(size_type capacity, size_type workspace)
        {
            if (capacity > m_worker_capacity)
            {
                m_worker_capacity = capacity;
            }
            if (workspace > m_worker_workspace)
            {
                m_worker_workspace = workspace;
            }
            reserve_worker_slots();
        }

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

        static inline void construct_two_site_energy_terms_lower(hnode &A, const sop_node_type &hinf, const env_node_type &h, const env_type &hprim, triad &res, triad &HA, triad &temp,
                                                                  triad &term_results, triad &term_scratch, triad &operand_stack, size_type kron_batch,
                                                                  const linalg::vector<size_type> &hinds, const mat &rmat, size_type nworkers, bool apply_projector = true)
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
                    CALL_AND_HANDLE(dense_engine::two_site_lower(hinf(), A(), h, res, HA, temp, term_results, term_scratch, operand_stack, hinds, ndense, kron_batch),
                                    "Failed to construct the dense section's two site energy terms.");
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
        static inline void construct_two_site_energy_terms_upper(hnode &A, const sop_node_type &hinf, const env_node_type &h, rank_4 &res, triad &HA, triad &temp, triad &temp2,
                                                                  triad &term_results, triad &term_scratch, triad &operand_stack, size_type kron_batch,
                                                                  const linalg::vector<size_type> &hinds, size_type nworkers, bool apply_projector = true)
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
                    CALL_AND_HANDLE(dense_engine::two_site_upper(hinf(), hinf_p(), mode, A(), h, res, HA, temp, term_results, term_scratch, operand_stack, hinds, ndense, kron_batch),
                                    "Failed to construct the dense section's two site energy terms.");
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
                            auto contract_val = linalg::tensordot(res[r], _temp, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, temp2[ti].capacity(), "two_site_energy_variations.hpp: mean field projector");
                                    CALL_AND_HANDLE(temp2[ti].resize(1, wsize), "Failed to resize working buffer.");
                                }
                            }
                            CALL_AND_HANDLE(HA[ti] = contract_val.bind_workspace(temp2[ti]), "Failed when evaluating the final contraction.");
                            CALL_AND_HANDLE(res[r] -= contract_mode(HA[ti], _A), "Failed to contract the final res array with matrix.");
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
                    auto contraction = contract_mode(hcoeff[r] * h2s1[r], h2s2[r]);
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
                // the slots this just added are empty; give them the reserve the
                // engine pushed in, so that the first contraction on a new worker
                // binds a buffer rather than growing one
                reserve_worker_slots();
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

                            auto contract_val = linalg::tensordot(op2[r], vtens, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, m_wtemp3[w].capacity(), "two_site_energy_variations.hpp: threaded forward two site energy variation");
                                    CALL_AND_HANDLE(m_wtemp3[w].resize(1, wsize), "Failed to resize working buffer.");
                                }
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
                            CALL_AND_HANDLE(acctensw += contract_mode(op2[r], m_wt2[w], 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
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
                            CALL_AND_HANDLE(acctensw += contract_mode(op2[r], m_wt2[w], 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        });

                        CALL_AND_HANDLE(t1.fill_zeros(), "Failed to zero the t1 vector.");
                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(t1tens += m_wacc1[w].reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2)), "Failed to reduce the per-worker t1 accumulators.");
                        }

                        for (size_type w = 0; w < nworkers; ++w)
                        {
                            CALL_AND_HANDLE(m_wacc2[w].resize(op1[0].shape(0), 1), "Failed to resize per-worker accumulator.");
                            CALL_AND_HANDLE(m_wacc2[w].fill_zeros(), "Failed to zero per-worker accumulator.");
                        }

                        // r = t1 Mconj
                        dispatch_work_items<backend>(nterms, nworkers, 0, [&](size_type r, size_type w)
                        {
                            auto t2vecw = m_wt2[w].reinterpret_shape(m_wt2[w].shape(0));
                            auto accvecw = m_wacc2[w].reinterpret_shape(m_wacc2[w].shape(0));
                            // the conjugation of the left operand is carried by the gemm's op_h flag
                            // (the operand is transposed into the contraction anyway), so unlike the
                            // rank 3 rank 3 contraction this replaces, no conjugation buffer is needed.
                            auto contract_val = linalg::tensordot(linalg::conj(op2[r]), t1tens, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, m_wtemp3[w].capacity(), "two_site_energy_variations.hpp: threaded adjoint two site energy variation");
                                    CALL_AND_HANDLE(m_wtemp3[w].resize(1, wsize), "Failed to resize working buffer.");
                                }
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
                            auto contract_val = linalg::tensordot(op2[r], vtens, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, temp3.capacity(), "two_site_energy_variations.hpp: serial forward two site energy variation");
                                    CALL_AND_HANDLE(temp3.resize(1, wsize), "Failed to resize working buffer.");
                                }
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
                            CALL_AND_HANDLE(rtens += contract_mode(op2[r], t2, 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        }
                        res = linalg::conj(res);
                    }
                    // M Mconj
                    else
                    {
                        CALL_AND_HANDLE(t1.resize(op2[0].shape(0) * op2[0].shape(2), 1), "Failed to resize t2 vector to the required size");
                        auto t1tens = t1.reinterpret_shape(op2[0].shape(0), 1, op2[0].shape(2));

                        t1.fill_zeros();

                        // t1 = v M
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            CALL_AND_HANDLE(t2vec = hcoeff[r] * linalg::trans(op1[r]) * v, "Failed to apply op1 to the input vector.");
                            CALL_AND_HANDLE(t1tens += contract_mode(op2[r], t2, 0), "Failed to contract op2 with the matrix representation of the t2 vector.");
                        }

                        // r = t1 Mconj
                        for (size_type r = 0; r < nterms; ++r)
                        {
                            // as in the threaded branch above, op_h carries the conjugation of the
                            // left operand and no conjugation buffer is needed.
                            auto contract_val = linalg::tensordot(linalg::conj(op2[r]), t1tens, std::array<int, 2>{{0, 2}}, std::array<int, 2>{{0, 2}});
                            {
                                const size_type wsize = contract_val.bound_workspace_size();
                                if (wsize != 0)
                                {
                                    workspace_reserve::report(wsize, temp3.capacity(), "two_site_energy_variations.hpp: serial adjoint two site energy variation");
                                    CALL_AND_HANDLE(temp3.resize(1, wsize), "Failed to resize working buffer.");
                                }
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
