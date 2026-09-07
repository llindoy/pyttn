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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_HPP_

#include "two_site_energy_variations.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include "../../core/capacity_basis.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include <linalg/backends/residency_types.hpp>

namespace ttns
{
    template <typename T, typename backend>
    class subspace_expansion
    {
    public:
        using twosite = two_site_variations<T, backend>;
        using vec_type = linalg::vector<T, backend>;
        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        using environment_type = sop_environment<T, backend>;
        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_type = typename environment_type::environment_type;

        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        using dmat_type = linalg::diagonal_matrix<real_type, backend>;
        using host_dmat_type = linalg::diagonal_matrix<real_type, linalg::blas_backend>;

        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

        using bond_matrix_type = typename ttn<T, backend>::bond_matrix_type;

    protected:
        two_site_variations<T, backend> m_twosite;

        vec_type m_rvec;
        mat_type m_trvec;
        mat_type m_trvec2;

        /*
         * The random trial vector is scratch in the residency sense: it is
         * dead between expansions, and inside one it is filled on the device
         * (the curand stream has to be the pure device one), published to the
         * host mirror when the node is host placed, and read on the node's
         * side.  Tagging it stops the tree wide allocation from voting on
         * placement and from being paged in whole.  Re-applied at each use,
         * exactly as arnoldi_iteration does for its Krylov buffer, so that a
         * reallocation cannot shed the tag.
         */
        void mark_rvec_scratch() const
        {
            linalg::residency::mark_scratch<backend>(m_rvec);
        }

        // add in a second set of indices
        linalg::vector<size_type> m_inds;
        linalg::vector<T> m_coeffs;
        triad_type m_2s_1;
        std::vector<linalg::tensor<T, 3, backend>> m_2s_2;

        size_type m_max_two_site_energy_terms = 0;
        real_type m_spawning_threshold = -1.0;
        real_type m_unoccupied_threshold = -1.0;
        size_type m_minimum_unoccupied = 0;
        size_type m_neigenvalues = 2;
        size_type m_allocated_neigenvalues = 0;
        size_type m_onesite_expansions = 0;
        size_type m_twosite_expansions = 0;
        size_type m_maxcapacity;
        size_type m_max_dim = 0;

        orthogonality::truncation_mode m_trunc_mode = orthogonality::truncation_mode::singular_values_truncation;

        mat_type m_U;
        linalg::diagonal_matrix<T, linalg::blas_backend> m_S;

        mat_type m_V;
        bool m_only_apply_when_no_unoccupied = false;
        bool m_eval_but_dont_apply = false;

        bool m_energy_variance_expansion_enabled = true;
        // Growth of the eigenpair request while the variance spectrum is unresolved
        // below the spawning threshold - see solve_variance_eigenpairs().
        bool m_adaptive_spawn_rank = true;
        // A round at most doubles the request, so this bounds the request at
        // 2^m_max_spawn_growth_rounds times the configured value.
        size_type m_max_spawn_growth_rounds = 6;
        // User-fixed ceiling on the krylov subspace enlargement performed by the
        // growth loop in solve_variance_eigenpairs() - it bounds only that loop's
        // enlargement, not the configured base krylov dimension.
        size_type m_max_spawn_krylov_dim = 64;

        size_type m_opsum_nthreads = 1;
        size_type m_set_var_nthreads = 1;

        // The sizing basis this engine's scratch was last built from (see
        // core/capacity_basis.hpp) - pushed here from sweeping_algorithm before
        // initialise() runs.  NOT serialised, exactly like sop_environment's.
        bool m_sizing_full = true;

    private:
        void ensure_eigenpair_capacity(size_type req)
        {
            if (req <= m_allocated_neigenvalues)
            {
                return;
            }
            CALL_AND_HANDLE(m_S.resize(req), "Failed to resize singular value buffer for the eigenpair request.");
            CALL_AND_HANDLE(m_U.reallocate(req * m_maxcapacity), "Failed to reallocate U buffer for the eigenpair request.");
            CALL_AND_HANDLE(m_V.reallocate(req * m_maxcapacity), "Failed to reallocate V buffer for the eigenpair request.");
            m_allocated_neigenvalues = req;
        }

        /*
         * (Re)size every buffer this engine reserves purely from the node
         * capacity - shared by initialise(), the cereal load(), and grow_to_fit().
         * Grow-only: every reallocate() below simply sets a buffer's capacity to
         * (at least) maxcapacity, so calling this again with an unchanged value
         * is a correctly-sized no-op.  m_allocated_neigenvalues must already hold
         * the eigenpair block count this call should reserve (m_neigenvalues at
         * initialise() time, whatever ensure_eigenpair_capacity() last grew it to
         * thereafter; 0, a no-op, right after a fresh cereal load - see load()).
         */
        void reserve_buffers(size_type maxcapacity)
        {
            for (size_type i = 0; i < m_2s_1.size(); ++i)
            {
                CALL_AND_HANDLE(m_2s_1[i].reallocate(maxcapacity), "Failed to reallocate two site spf buffer.");
                CALL_AND_HANDLE(m_2s_2[i].reallocate(maxcapacity), "Failed to reallocate two site mf buffer.");
            }
            CALL_AND_HANDLE(m_U.reallocate(m_allocated_neigenvalues * maxcapacity), "Failed to reallocate U buffer.");
            CALL_AND_HANDLE(m_V.reallocate(m_allocated_neigenvalues * maxcapacity), "Failed to reallocate V buffer.");
            CALL_AND_HANDLE(m_rvec.reallocate(maxcapacity), "Failed to reallocate the rvec object.");
            CALL_AND_HANDLE(m_trvec.reallocate(maxcapacity), "Failed to reallocate the rvec object.");
            CALL_AND_HANDLE(m_trvec2.reallocate(maxcapacity), "Failed to reallocate the rvec object.");
            // The parallel branch of the two site variance object binds ITS OWN
            // per-worker slots rather than the environment's buffers, so it has
            // to be told the same reserve - see two_site_variations::
            // set_worker_reserve.  Two integers on a single threaded run.
            CALL_AND_HANDLE(m_twosite.set_worker_reserve(maxcapacity, matrix_element_buffer<T, backend>::workspace_size(maxcapacity)),
                            "Failed to reserve the two site variance object's per-worker scratch.");
            m_maxcapacity = maxcapacity;
        }

        // A request that every computed direction survives leaves the variance spectrum
        // unresolved below the spawning threshold, so the survivor count is a floor set
        // by the request rather than a property of the operator.  Returns the enlarged
        // request, or 0 when the request must not grow any further.
        size_type grown_eigenpair_request(size_type request, size_type nadd, size_type neigs_evaluated, size_type max_request, size_type round) const
        {
            if (!m_adaptive_spawn_rank || round >= m_max_spawn_growth_rounds)
            {
                return 0;
            }
            if (neigs_evaluated == 0 || nadd != neigs_evaluated || request >= max_request)
            {
                return 0;
            }
            size_type grown = request + (request < 2 ? 2 : request);
            return grown > max_request ? max_request : grown;
        }

        // Compute the dominant eigenpairs of the two site variance operator into vecs,
        // growing the request while every computed direction survives the spawning
        // threshold.  Returns the survivor count before the max_add clamp.  The first
        // solve is exactly the solve the fixed request performs, so a spectrum that is
        // already resolved below the threshold never enters the growth loop.
        template <typename IntegType, typename BufType>
        size_type solve_variance_eigenpairs(mat_type &vecs, size_type neigs_request, size_type max_add, bool mconjm, size_type nterms, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
            const size_type solver_dim = eigensolver.dim();
            const size_type initial_krylov_dim = eigensolver.krylov_dim();
            // The solver cannot return more eigenpairs than the dimension of the vectors
            // it acts on, and more than max_add of them could never be applied.
            const size_type max_request = m_rvec.size() < max_add ? m_rvec.size() : max_add;
            if (neigs_request > initial_krylov_dim)
            {
                neigs_request = initial_krylov_dim;
            }

            size_type nadd = 0;
            for (size_type round = 0;; ++round)
            {
                ensure_eigenpair_capacity(neigs_request);
                eigensolver.neigs() = neigs_request;
                CALL_AND_HANDLE(vecs.resize(neigs_request, m_rvec.size()), "Failed to resize eigenvector array.");
                // Only row 0 seeds the krylov subspace (see
                // arnoldi_iteration::partial_krylov_step) - the remaining rows are pure
                // outputs, so a grown solve restarts from the same trial vector rather
                // than warm starting from the previous ritz vectors.
                for (size_type i = 0; i < neigs_request; ++i)
                {
                    CALL_AND_HANDLE(vecs[i] = m_rvec, "Failed to copy rvec.");
                }

                size_type neigs_evaluated = 0;
                CALL_AND_HANDLE(neigs_evaluated = eigensolver(vecs, m_S, m_twosite, m_coeffs, m_2s_1, m_2s_2, nterms, m_trvec, m_trvec2, buf.temp[0], buf.temp2[0], mconjm), "Failed to compute sparse svd.");
                if (neigs_evaluated > m_S.shape(0))
                {
                    neigs_evaluated = m_S.shape(0);
                }
                nadd = twosite::count_truncation_survivors(m_S, neigs_evaluated, m_trunc_mode, svd_scale, m_spawning_threshold);

                size_type grown = grown_eigenpair_request(neigs_request, nadd, neigs_evaluated, max_request, round);
                if (grown == 0)
                {
                    break;
                }

                // The krylov subspace must hold at least as many vectors as eigenpairs
                // requested; a couple of extra keep the smallest requested ritz value
                // meaningful.  The subspace is only ever enlarged here.
                size_type krylov_dim = grown + 2;
                if (krylov_dim > m_rvec.size())
                {
                    krylov_dim = m_rvec.size();
                }
                // The user-fixed ceiling bounds only this growth loop's enlargement; it
                // must never push the subspace below the configured base krylov dim.
                if (krylov_dim > m_max_spawn_krylov_dim)
                {
                    krylov_dim = m_max_spawn_krylov_dim;
                }
                if (krylov_dim < eigensolver.krylov_dim())
                {
                    krylov_dim = eigensolver.krylov_dim();
                }
                if (grown > krylov_dim)
                {
                    grown = krylov_dim;
                }
                if (grown <= neigs_request)
                {
                    break;
                }
                if (krylov_dim != eigensolver.krylov_dim())
                {
                    CALL_AND_HANDLE(eigensolver.resize(krylov_dim, solver_dim), "Failed to enlarge the subspace eigensolver krylov subspace.");
                }
                neigs_request = grown;
            }

            // The enlargement lasts only for the growth loop - every bond must see the
            // configured krylov dimension so that its result never depends on what an
            // earlier bond requested.
            if (eigensolver.krylov_dim() != initial_krylov_dim)
            {
                CALL_AND_HANDLE(eigensolver.resize(initial_krylov_dim, solver_dim), "Failed to restore the subspace eigensolver krylov subspace.");
            }
            return nadd;
        }

    public:
        subspace_expansion() : m_twosite() {}
        subspace_expansion(const ttn<T, backend> &A, const env_type &ham, size_type neigs) : m_twosite()
        {
            CALL_AND_HANDLE(initialise(A, ham, neigs), "Failed to construct subspace_expansion.");
        }
        subspace_expansion(const subspace_expansion &o) = default;
        subspace_expansion(subspace_expansion &&o) = default;

        subspace_expansion &operator=(const subspace_expansion &o) = default;
        subspace_expansion &operator=(subspace_expansion &&o) = default;

        // See sop_environment::set_sizing_full: consulted the next time
        // initialise() builds this engine's scratch, and by grow_to_fit thereafter.
        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ttn<T, backend> &A, const env_type &sop, size_type neigs)
        {
#ifdef TRACE_LOG
            logging::trace("initialising subspace expansion engine.");
#endif
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the projector_splitting_intgrator.");
                m_neigenvalues = neigs;

                size_type maxcapacity = 0;
                size_type maxnmodes = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::node_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                    size_type nmodes = a().nmodes();
                    if (nmodes > maxnmodes)
                    {
                        maxnmodes = nmodes;
                    }
                }

                m_max_two_site_energy_terms = 0;

                for (const auto &hinf : sop.contraction_info())
                {
                    size_type two_site_energy_terms = twosite::get_nterms(hinf());
                    if (two_site_energy_terms > m_max_two_site_energy_terms)
                    {
                        m_max_two_site_energy_terms = two_site_energy_terms;
                    }
                }

                CALL_AND_HANDLE(m_2s_1.resize(m_max_two_site_energy_terms), "Failed to resize two site spf buffer.");
                CALL_AND_HANDLE(m_2s_2.resize(m_max_two_site_energy_terms), "Failed to resize two site mf buffer.");

                m_inds.resize(maxnmodes);
                m_coeffs.resize(maxnmodes);

                m_S.resize(m_neigenvalues);
                m_allocated_neigenvalues = m_neigenvalues;

                CALL_AND_HANDLE(reserve_buffers(maxcapacity), "Failed to reserve the subspace expansion engine's scratch buffers.");

                m_onesite_expansions = 0;
                m_twosite_expansions = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the projector_spliting_engine object.");
            }
        }

        // Optional grow_to_fit hook (see sweeping_algorithm::forward_grow_to_fit).
        // Grow-only: a no-op whenever the state has not outgrown what this
        // engine's scratch was last sized for, which is always true in the
        // default allocate_full mode.
        void grow_to_fit(const capacity_summary &s)
        {
            if (s.maxcapacity <= m_maxcapacity)
            {
                return;
            }
            CALL_AND_HANDLE(reserve_buffers(s.maxcapacity), "Failed to grow the subspace expansion engine's buffers to fit the state.");
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing subspace expansion engine.");
#endif
            try
            {
                for (size_type i = 0; i < m_2s_1.size(); ++i)
                {
                    CALL_AND_HANDLE(m_2s_1[i].clear(), "Failed to clear the rvec object.");
                    CALL_AND_HANDLE(m_2s_2[i].clear(), "Failed to clear the rvec object.");
                }
                CALL_AND_HANDLE(m_inds.clear(), "Failed to clear temporary inds array.");
                CALL_AND_HANDLE(m_coeffs.clear(), "Failed to clear temporary coefficients array.");
                CALL_AND_HANDLE(m_rvec.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_trvec.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_trvec2.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_2s_1.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_2s_2.clear(), "Failed to clear the rvec object.");
                m_onesite_expansions = 0;
                m_twosite_expansions = 0;
                m_maxcapacity=0;
                m_allocated_neigenvalues = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        template <typename IntegType, typename BufType>
        bool down(hnode &A1, hnode &A2, bond_matrix_type &r, const dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
#ifdef TRACE_LOG
            logging::trace("performing downward sweeping subspace expansion.");
#endif
            try
            {
                bool unoccupied_spawning = m_unoccupied_threshold > 0;
                bool subspace_spawning = m_spawning_threshold > 0 && m_energy_variance_expansion_enabled;

                if (A2.is_root() || A1.is_root())
                {
                    return false;
                }
                size_type mode = A1.child_id();

                // first check if the mode we are interested in has the capacity to be expanded
                if (A2().dim(mode) >= A2().max_dim(mode) || A1().hrank() >= A1().max_hrank())
                {
                    return false;
                }

                // check if the max dim variable has been set and if the current bond dimension is greater or equal to this value don't attempt subspace expansion
                if (m_max_dim != 0 && A1().hrank() >= m_max_dim)
                {
                    return false;
                }

                // get the maximum number of elements that we can add to the tensor
                size_type max_add = A2().max_dim(mode) - A2().dim(mode);
                size_type max_add3 = m_max_dim - A1().hrank();
                max_add = max_add < max_add3 ? max_add : max_add3;
                bool subspace_expanded = false;

                // determine if we should attempt subspace expansion.

                auto A2tens = A2().as_rank_3(mode);
                size_type max_dimension = A2tens.shape(0) * A2tens.shape(2);
                // size_type curr_dim = A2().dim(mode);

                // if the matricisation of the tensor we are currently trying to expand is square then we don't even attempt to expand
                if (A2tens.shape(1) >= max_dimension)
                {
                    return false;
                }

                real_type scale_factor = 1.0;
                size_type n_unocc;
                CALL_AND_HANDLE(n_unocc = get_nunoccupied(pops, scale_factor), "Failed determine the number of unoccupied vectors");

                svd_scale /= scale_factor;
                if (m_only_apply_when_no_unoccupied && n_unocc >= m_minimum_unoccupied)
                {
                    return false;
                }

                // get the maximum number of elements that we can add
                size_type max_add2 = max_dimension - A2tens.shape(1);

                // we can add min(max_add, max_add2) elements
                max_add = max_add < max_add2 ? max_add : max_add2;

                // now determine the number of unoccupied functions, and using this determine the minimum number of terms we need to add
                size_type required_terms = 0;
                if (n_unocc < m_minimum_unoccupied)
                {
                    required_terms = m_minimum_unoccupied - n_unocc;
                }
                // and limit the required number of terms to the maximum number of terms we can add
                if (required_terms > max_add)
                {
                    required_terms = max_add;
                }

                size_type nadd = 0;
                // if the other tensor is not square then we are in a regime where the two-site algorithm will provide a search direction so we should attempt it
                if (A1().shape(1) < A1().shape(0) && A1().shape(1) != 1 && subspace_spawning)
                {

                    const auto &hinf = op.contraction_info()[h.id()];
                    // now resize the onesite buffer objects used for evaluation of the two site (projected energy) so that everything is the correct size
                    size_type nterms = twosite::get_nterms(hinf());
                    if (nterms != 0)
                    {
                        ASSERT(m_2s_1.size() >= nterms, "Unable to store temporaries needed for computing the two-site energy.  The buffers are not sufficient.");
                        CALL_AND_HANDLE(resize_two_site_energy_buffers(nterms, A1(), A2(), mode), "Failed to resize the objects needed to compute the two-site energy.");
                        CALL_AND_HANDLE(m_inds.resize(nterms), "Failed to resize indices array.");
                        CALL_AND_HANDLE(m_coeffs.resize(nterms), "Failed to resize coefficients array.");

                        twosite::set_indices(hinf(), m_inds, m_coeffs);

                        // compute the one site objects that are used to compute the two site projected energy
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_lower(A1, hinf, h, op, m_2s_1, buf.HA, buf.temp, buf.term_results, buf.term_scratch, buf.operand_stack, buf.batch, m_inds, r, twosite_workers(buf), true),
                                        "Failed to construct the component of the two site energy acting on the lower site.");
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_upper(A2, hinf, h, m_2s_2, buf.HA, buf.temp, buf.temp2, buf.term_results, buf.term_scratch, buf.operand_stack, buf.batch, m_inds, twosite_workers(buf), true),
                                        "Failed to construct the component of the two site energy acting on the upper site.");

                        // now we compute the singular value using the sparse functions

                        mark_rvec_scratch();
                        CALL_AND_HANDLE(A2().generate_random_orthogonal(mode, buf.temp[0], rng, m_rvec), "Failed to generate othrogonal tensor.");

                        // now compute the eigenvectors using this
                        bool mconjm = true;
                        // computes the complex conjugate of the right singular vectors
                        CALL_AND_HANDLE(nadd = solve_variance_eigenpairs(m_V, m_neigenvalues, max_add, mconjm, nterms, eigensolver, buf, svd_scale), "Failed to compute the two site variance eigenpairs.");
                        CALL_AND_HANDLE(m_V = linalg::conj(m_V), "Failed to conjugate the right singular vectors.");

                        if (nadd > max_add)
                        {
                            nadd = max_add;
                        }
#ifdef ALLOW_EVAL_BUT_DONT_APPLY
                        if (nadd != 0 && !m_eval_but_dont_apply)
#else
                        if (nadd != 0)
#endif
                        {
                            nadd = A2().prepare_bond_padding(mode, m_V, nadd);
                            if (nadd != 0)
                            {
                            // expand the A1 tensor zero padding
                            CALL_AND_HANDLE(A1().expand_bond(A1.nmodes(), nadd, buf.temp[0]), "Failed to expand A1 tensor.");

                            // expand the r-matrix
                            CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], nadd), "Failed to expand R matrix.");

                            // expand the A2 tensor padding with the right singular vectors
                            CALL_AND_HANDLE(A2().append_bond_padding(mode, nadd, buf.temp[0], m_V), "Failed to expand A1 tensor.");

                            // resize the Hamiltonian object stored at the child node to the correct size.  Here we don't care about the values
                            // stored in these matrices as they will be updated before they are used for anything.
                            CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1)), "Failed to resize Hamiltonian matrices.");

                            subspace_expanded = true;
                            }
                        }
                        ++m_twosite_expansions;
                    }
                }
#ifdef ALLOW_EVAL_BUT_DONT_APPLY
                if (nadd < required_terms && unoccupied_spawning && !m_eval_but_dont_apply)
#else
                if (nadd < required_terms && unoccupied_spawning)
#endif
                {
                    size_type add = required_terms - nadd;

                    // expand the A1 tensor zero padding
                    CALL_AND_HANDLE(A1().expand_bond(A1.nmodes(), add, buf.temp[0]), "Failed to expand A1 tensor.");

                    // expand the r-matrix
                    CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], add), "Failed to expand R matrix.");

                    // expand the A2 tensor padding with the right singular vectors
                    CALL_AND_HANDLE(A2().expand_bond(mode, add, buf.temp[0], rng), "Failed to expand A1 tensor.");

                    // resize the Hamiltonian object stored at the child node to the correct size.  Here we don't care about the values
                    // stored in these matrices as they will be updated before they are used for anything.
                    CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1)), "Failed to resize Hamiltonian matrices.");

                    nadd += add;
                    subspace_expanded = true;
                    ++m_onesite_expansions;
                }
                // resize all of the working buffers.
                CALL_AND_HANDLE(buf.resize(A2().shape(0), A2().shape(1)), "Failed to resize working arrays.");
                return subspace_expanded;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform the subspace expansion when traversing down the tree.");
            }
        }

        template <typename IntegType, typename BufType>
        bool up(hnode &A1, hnode &A2, bond_matrix_type &r, const dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
#ifdef TRACE_LOG
            logging::trace("performing upward sweeping subspace expansion.");
#endif
            try
            {
                bool unoccupied_spawning = m_unoccupied_threshold > 0;
                bool subspace_spawning = m_spawning_threshold > 0 && m_energy_variance_expansion_enabled;

                size_type mode = A1.child_id();

                // first check if the mode we are interested in has the capacity to be expanded
                if (A1().hrank() >= A1().max_hrank())
                {
                    return false;
                }

                // check if the max dim variable has been set and if the current bond dimension is greater or equal to this value don't attempt subspace expansion
                if (m_max_dim != 0 && A1().hrank() >= m_max_dim)
                {
                    return false;
                }

                // get the maximum number of elements that we can add to the tensor
                size_type max_add = A1().max_hrank() - A1().hrank();
                size_type max_add3 = m_max_dim - A1().hrank();
                max_add = max_add < max_add3 ? max_add : max_add3;
                bool subspace_expanded = false;

                // determine if we should attempt subspace expansion.

                size_type max_dimension = A1().shape(0);
                // size_type curr_dim = A1().hrank();

                auto A2tens = A2().as_rank_3(mode);
                // if the matricisation of the tensor we are currently trying to expand is square then we don't even attempt to expand
                if (A1().shape(1) >= max_dimension)
                {
                    return false;
                }

                real_type scale_factor = 1.0;
                size_type n_unocc;
                CALL_AND_HANDLE(n_unocc = get_nunoccupied(pops, scale_factor), "Failed determine the number of unoccupied vectors");
                if (m_only_apply_when_no_unoccupied && n_unocc >= m_minimum_unoccupied)
                {
                    return false;
                }
                svd_scale /= scale_factor;

                // get the maximum number of elements that we can add
                size_type max_add2 = max_dimension - A1().shape(1);

                // we can add min(max_add, max_add2) elements
                max_add = max_add < max_add2 ? max_add : max_add2;

                // now determine the number of unoccupied functions, and using this determine the minimum number of terms we need to add
                size_type required_terms = 0;
                if (n_unocc < m_minimum_unoccupied)
                {
                    required_terms = m_minimum_unoccupied - n_unocc;
                }
                // and limit the required number of terms to the maximum number of terms we can add
                if (required_terms > max_add)
                {
                    required_terms = max_add;
                }

                size_type nadd = 0;
                // if the other tensor we are expanding is not a square tensor then the two-site algorithm will provide a sensible search direction
                if (A2tens.shape(1) < A2tens.shape(0) * A2tens.shape(2) && A2tens.shape(1) != 1 && subspace_spawning)
                {
                    const auto &hinf = op.contraction_info()[h.id()];
                    // now resize the onesite buffer objects used for evaluation of the two site (projected energy) so that everything is the correct size
                    size_type nterms = twosite::get_nterms(hinf());

                    if (nterms != 0)
                    {
                        ASSERT(m_2s_1.size() >= nterms, "Unable to store temporaries needed for computing the two-site energy.  The buffers are not sufficient.");
                        CALL_AND_HANDLE(resize_two_site_energy_buffers(nterms, A1(), A2(), mode), "Failed to resize the objects needed to compute the two-site energy.");
                        CALL_AND_HANDLE(m_inds.resize(nterms), "Failed to resize indices array.");
                        CALL_AND_HANDLE(m_coeffs.resize(nterms), "Failed to resize coefficients array.");

                        twosite::set_indices(hinf(), m_inds, m_coeffs);

                        // compute the one site objects that are used to compute the two site projected energy
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_upper(A2, hinf, h, m_2s_2, buf.HA, buf.temp, buf.temp2, buf.term_results, buf.term_scratch, buf.operand_stack, buf.batch, m_inds, twosite_workers(buf), true),
                                        "Failed to construct the component of the two site energy acting on the upper site.");
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_lower(A1, hinf, h, op, m_2s_1, buf.HA, buf.temp, buf.term_results, buf.term_scratch, buf.operand_stack, buf.batch, m_inds, r, twosite_workers(buf), true),
                                        "Failed to construct the component of the two site energy acting on the lower site.");

                        // CALL_AND_HANDLE(m_twosite.generate_orthogonal_trial_vector(A1(), A1().nmodes(), rng, m_rvec), "Failed to generate othrogonal tensor.");
                        mark_rvec_scratch();
                        CALL_AND_HANDLE(A1().generate_random_orthogonal(A1().nmodes(), buf.temp[0], rng, m_rvec), "Failed to generate othrogonal tensor.");

                        bool mconjm = false;

                        // computes U but stored with its columns as rows - e.g. this is U^T.  E.g. the singular vectors are currently the rows of m_U
                        CALL_AND_HANDLE(nadd = solve_variance_eigenpairs(m_U, m_neigenvalues, max_add, mconjm, nterms, eigensolver, buf, svd_scale), "Failed to compute the two site variance eigenpairs.");

                        if (nadd > max_add)
                        {
                            nadd = max_add;
                        }
                        // here we need to compute the eigenstates of the
#ifdef ALLOW_EVAL_BUT_DONT_APPLY
                        if (nadd != 0 && !m_eval_but_dont_apply)
#else
                        if (nadd != 0)
#endif
                        {
                            nadd = A1().prepare_bond_padding(A1.nmodes(), m_U, nadd);
                            if (nadd != 0)
                            {
                            // expand the A2 tensor padding with the right singular vectors
                            CALL_AND_HANDLE(A2().expand_bond(mode, nadd, buf.temp[0]), "Failed to expand A2 tensor.");

                            // expand the r-matrix
                            CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], nadd), "Failed to expand R matrix.");

                            // expand the A1 tensor around the index pointing to the root zero padding
                            CALL_AND_HANDLE(A1().append_bond_padding(A1.nmodes(), nadd, buf.temp[0], m_U), "Failed to expand A1 tensor.");

                            // resize the Hamiltonian object stored at the child node to the correct size.  Here we don't care about the values
                            // stored in these matrices as they will be updated before they are used for anything.
                            CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1)), "Failed to resize Hamiltonian matrices.");

                            subspace_expanded = true;
                            ++m_twosite_expansions;
                            }
                        }
                    }
                }
                // otherwise we just use random one-site tensor expansion
#ifdef ALLOW_EVAL_BUT_DONT_APPLY
                if (nadd < required_terms && unoccupied_spawning && !m_eval_but_dont_apply)
#else
                if (nadd < required_terms && unoccupied_spawning)
#endif
                {
                    size_type add = required_terms - nadd;

                    // expand the A2 tensor padding with the right singular vectors
                    CALL_AND_HANDLE(A2().expand_bond(mode, add, buf.temp[0]), "Failed to expand A2 tensor.");

                    // expand the r-matrix
                    CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], add), "Failed to expand R matrix.");

                    // expand the A1 tensor around the index pointing to the root zero padding
                    CALL_AND_HANDLE(A1().expand_bond(A1.nmodes(), add, buf.temp[0], rng), "Failed to expand A1 tensor.")

                    // resize the Hamiltonian object stored at the child node to the correct size.  Here we don't care about the values
                    // stored in these matrices as they will be updated before they are used for anything.
                    CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1)), "Failed to resize Hamiltonian matrices.");

                    nadd += add;
                    subspace_expanded = true;
                    ++m_onesite_expansions;
                }
                // resize all of the working buffers.
                CALL_AND_HANDLE(buf.resize(A1().shape(0), A1().shape(1)), "Failed to resize working arrays.");

                return subspace_expanded;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform the subspace expansion when traversing up the tree.");
            }
        }

        void set_expansion_nthreads(size_type opsum_nthreads, size_type set_var_nthreads)
        {
            m_opsum_nthreads = opsum_nthreads < 1 ? 1 : opsum_nthreads;
            m_set_var_nthreads = set_var_nthreads < 1 ? 1 : set_var_nthreads;
            m_twosite.set_nthreads(static_cast<size_type>(ttns::total_worker_count(0, m_opsum_nthreads, m_set_var_nthreads)));
        }

        size_type opsum_nthreads() const { return m_opsum_nthreads; }
        size_type set_var_nthreads() const { return m_set_var_nthreads; }

        // accessor functions for the subspace expansion object
        bool &only_apply_when_no_unoccupied() { return m_only_apply_when_no_unoccupied; }
        const bool &only_apply_when_no_unoccupied() const { return m_only_apply_when_no_unoccupied; }

        bool &eval_but_dont_apply() { return m_eval_but_dont_apply; }
        const bool &eval_but_dont_apply() const { return m_eval_but_dont_apply; }

        bool &energy_variance_expansion_enabled() { return m_energy_variance_expansion_enabled; }
        const bool &energy_variance_expansion_enabled() const { return m_energy_variance_expansion_enabled; }

        bool &adaptive_spawn_rank() { return m_adaptive_spawn_rank; }
        const bool &adaptive_spawn_rank() const { return m_adaptive_spawn_rank; }

        size_type &max_spawn_growth_rounds() { return m_max_spawn_growth_rounds; }
        const size_type &max_spawn_growth_rounds() const { return m_max_spawn_growth_rounds; }

        size_type &max_spawn_krylov_dim() { return m_max_spawn_krylov_dim; }
        const size_type &max_spawn_krylov_dim() const { return m_max_spawn_krylov_dim; }

        real_type &spawning_threshold() { return m_spawning_threshold; }
        const real_type &spawning_threshold() const { return m_spawning_threshold; }

        real_type &unoccupied_threshold() { return m_unoccupied_threshold; }
        const real_type &unoccupied_threshold() const { return m_unoccupied_threshold; }

        size_type &minimum_unoccupied() { return m_minimum_unoccupied; }
        const size_type &minimum_unoccupied() const { return m_minimum_unoccupied; }

        const size_type &neigenvalues() const { return m_neigenvalues; }

        size_type &maximum_bond_dimension() { return m_max_dim; }
        const size_type &maximum_bond_dimension() const { return m_max_dim; }

        orthogonality::truncation_mode &truncation_mode() { return m_trunc_mode; }
        const orthogonality::truncation_mode &truncation_mode() const { return m_trunc_mode; }

        const size_type &Nonesite() const { return m_onesite_expansions; }
        const size_type &Ntwosite() const { return m_twosite_expansions; }

    protected:
        template <typename BufType>
        size_type twosite_workers(const BufType &buf) const
        {
            return static_cast<size_type>(ttns::total_worker_count(buf.HA.size(), m_opsum_nthreads, m_set_var_nthreads));
        }

        void resize_two_site_energy_buffers(size_type n, const hdata &a1, const hdata &a2, size_type mode)
        {
            CALL_AND_RETHROW(twosite::resize_two_site_buffers(m_2s_1, m_2s_2, n, a1, a2, mode));
        }

        size_type get_nunoccupied(const dmat_type &pops, real_type &scale_factor)
        {
            scale_factor = std::sqrt(twosite::sum_of_squares(pops));
            return twosite::count_below_threshold(pops, scale_factor, m_unoccupied_threshold, m_trunc_mode);
        }


#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving subspace expansion engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxmodes", m_inds.size())), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxtwosite", m_max_two_site_energy_terms)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("spawning_threshold", m_spawning_threshold)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("unoccupied_threshold", m_unoccupied_threshold)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("min_unoccupied", m_minimum_unoccupied)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("neigs", m_neigenvalues)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("onesite", m_onesite_expansions)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("twosite", m_twosite_expansions)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_capacity", m_maxcapacity)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_dim", m_max_dim)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("trunc_mode", m_trunc_mode)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("apply_when_no_unoccupied", m_only_apply_when_no_unoccupied)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eval_but_dont_apply", m_eval_but_dont_apply)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("energy_variance_expansion_enabled", m_energy_variance_expansion_enabled)), "Failed to serialise subspace expansions engine.");
        }

        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading subspace expansion engine.");
#endif
            size_type maxnmodes;
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxmodes", maxnmodes)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxtwosite", m_max_two_site_energy_terms)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("spawning_threshold", m_spawning_threshold)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("unoccupied_threshold", m_unoccupied_threshold)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("min_unoccupied", m_minimum_unoccupied)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("neigs", m_neigenvalues)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("onesite", m_onesite_expansions)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("twosite", m_twosite_expansions)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_capacity", m_maxcapacity)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_dim", m_max_dim)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("trunc_mode", m_trunc_mode)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("apply_when_no_unoccupied", m_only_apply_when_no_unoccupied)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eval_but_dont_apply", m_eval_but_dont_apply)), "Failed to serialise subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("energy_variance_expansion_enabled", m_energy_variance_expansion_enabled)), "Failed to serialise subspace expansions engine.");

            m_twosite = twosite();

            m_inds.resize(maxnmodes);
            m_coeffs.resize(maxnmodes);

            CALL_AND_HANDLE(m_2s_1.resize(m_max_two_site_energy_terms), "Failed to resize two site spf buffer.");
            CALL_AND_HANDLE(m_2s_2.resize(m_max_two_site_energy_terms), "Failed to resize two site mf buffer.");

            // m_allocated_neigenvalues is not archived and is whatever a fresh
            // object leaves it at (0), so reserve_buffers leaves m_U/m_V untouched
            // here exactly as this load() always has - ensure_eigenpair_capacity()
            // sizes them lazily on first real use, from the m_maxcapacity just
            // loaded above.
            CALL_AND_HANDLE(reserve_buffers(m_maxcapacity), "Failed to reserve the subspace expansion engine's scratch buffers.");
        }
#endif


    }; // class subspace_expansion
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_HPP_
