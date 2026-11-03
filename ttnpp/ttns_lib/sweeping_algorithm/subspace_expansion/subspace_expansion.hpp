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

#include "subspace_expansion_common.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include "../../core/capacity_basis.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include <limits>

namespace ttns
{
    template <typename T, typename backend>
    class subspace_expansion : public subspace_expansion_common<T, backend>
    {
    public:
        using base_type = subspace_expansion_common<T, backend>;
        using typename base_type::twosite;
        using typename base_type::mat_type;
        using typename base_type::size_type;
        using typename base_type::real_type;

        using environment_type = sop_environment<T, backend>;
        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_type = typename environment_type::environment_type;

        using dmat_type = linalg::diagonal_matrix<real_type, backend>;

        using hnode = ttn_node<T, backend>;
        using hdata = ttn_node_data<T, backend>;

        using bond_matrix_type = typename ttn<T, backend>::bond_matrix_type;

    protected:
        using base_type::m_twosite; using base_type::m_rvec; using base_type::m_inds; using base_type::m_coeffs;
        using base_type::m_2s_1; using base_type::m_2s_2; using base_type::m_U; using base_type::m_V; using base_type::m_S;
        using base_type::m_max_two_site_energy_terms; using base_type::m_spawning_threshold; using base_type::m_unoccupied_threshold;
        using base_type::m_minimum_unoccupied; using base_type::m_neigenvalues; using base_type::m_allocated_neigenvalues;
        using base_type::m_onesite_expansions; using base_type::m_twosite_expansions; using base_type::m_max_dim; using base_type::m_trunc_mode;
        using base_type::m_only_apply_when_no_unoccupied; using base_type::m_eval_but_dont_apply; using base_type::m_energy_variance_expansion_enabled;
        using base_type::m_sizing_full; using base_type::m_maxcapacity;
        using base_type::mark_rvec_scratch; using base_type::reserve_buffers; using base_type::bound_rules_out_spawn;
        using base_type::solve_variance_eigenpairs; using base_type::twosite_workers; using base_type::resize_two_site_energy_buffers;

    public:
        subspace_expansion() {}
        subspace_expansion(const ttn<T, backend> &A, const env_type &ham, size_type neigs)
        {
            CALL_AND_HANDLE(initialise(A, ham, neigs), "Failed to construct subspace_expansion.");
        }
        subspace_expansion(const subspace_expansion &o) = default;
        subspace_expansion(subspace_expansion &&o) = default;

        subspace_expansion &operator=(const subspace_expansion &o) = default;
        subspace_expansion &operator=(subspace_expansion &&o) = default;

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

                this->m_plans.resize(A.size());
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

        void grow_to_fit(const capacity_info &s)
        {
            if (s.maxcapacity <= m_maxcapacity){return;}
            CALL_AND_HANDLE(reserve_buffers(s.maxcapacity), "Failed to grow the subspace expansion engine's buffers to fit the state.");
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing subspace expansion engine.");
#endif
            try
            {
                this->clear_common();
                m_allocated_neigenvalues = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        // root_bond: the call is the backward loop's expansion on the move down: also expand a bond of the root (the forward loop leaves
        // those bonds alone) and keep the child's single particle matrices valid (zero padded)
        template <typename IntegType, typename BufType>
        bool down(hnode &A1, hnode &A2, bond_matrix_type &r, const dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale, bool root_bond = false)
        {
#ifdef TRACE_LOG
            logging::trace("performing downward sweeping subspace expansion.");
#endif
            try
            {
                // the variance operator M^dagger M is Hermitian whenever H is
                eigensolver.set_hermitian(op.hermitian());
                bool unoccupied_spawning = m_unoccupied_threshold > 0;
                bool subspace_spawning = m_spawning_threshold > 0 && m_energy_variance_expansion_enabled;

                if ((A2.is_root() && !root_bond) || A1.is_root())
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
                size_type max_add3 = (m_max_dim == 0) ? std::numeric_limits<size_type>::max() : (m_max_dim - A1().hrank());  // m_max_dim == 0 means unbounded; the guard above already ensures no underflow otherwise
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
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_lower(A1, hinf, h, op, m_2s_1, this->m_kets, m_inds, r, buf, &this->m_plans, twosite_workers(buf), true, &this->m_projection_context),
                                        "Failed to construct the component of the two site energy acting on the lower site.");
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_upper(A2, hinf, h, m_2s_2, m_inds, buf, &this->m_plans, twosite_workers(buf), true, &this->m_projection_context),
                                        "Failed to construct the component of the two site energy acting on the upper site.");

                        // now we compute the singular value using the sparse functions

                        mark_rvec_scratch();
                        CALL_AND_HANDLE(A2().generate_random_orthogonal(mode, buf.temp[0], rng, m_rvec), "Failed to generate othrogonal tensor.");

                        // now compute the eigenvectors using this
                        bool mconjm = true;
                        // the rows of m_V are the functions to append to the upper tensor (conjugated right singular vectors)
                        bool skip = false;
                        CALL_AND_RETHROW(skip = bound_rules_out_spawn(nterms, svd_scale));
                        if (!skip)
                        {
                            CALL_AND_HANDLE(nadd = solve_variance_eigenpairs(m_V, m_neigenvalues, max_add, mconjm, nterms, eigensolver, buf, svd_scale), "Failed to compute the two site variance eigenpairs.");
                        }

                        nadd = twosite::limit_spawned_directions(nadd, max_add, A1().shape(0), A1().shape(1));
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

                            // resize the Hamiltonian object stored at the child node to the correct size.  In the forward loop the values are
                            // recomputed before they are read.  In the backward loop (root_bond) the bond matrix is evolved with the child's
                            // single particle matrices before the child is updated: they are kept, zero padded like the child.
                            CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1), root_bond), "Failed to resize Hamiltonian matrices.");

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

                    // resize the Hamiltonian object stored at the child node to the correct size (values: see above)
                    CALL_AND_HANDLE(h().resize_matrices(r.shape(0), r.shape(1), root_bond), "Failed to resize Hamiltonian matrices.");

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
                // the variance operator M^dagger M is Hermitian whenever H is
                eigensolver.set_hermitian(op.hermitian());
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
                size_type max_add3 = (m_max_dim == 0) ? std::numeric_limits<size_type>::max() : (m_max_dim - A1().hrank());  // m_max_dim == 0 means unbounded; the guard above already ensures no underflow otherwise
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
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_upper(A2, hinf, h, m_2s_2, m_inds, buf, &this->m_plans, twosite_workers(buf), true, &this->m_projection_context),
                                        "Failed to construct the component of the two site energy acting on the upper site.");
                        CALL_AND_HANDLE(twosite::construct_two_site_energy_terms_lower(A1, hinf, h, op, m_2s_1, this->m_kets, m_inds, r, buf, &this->m_plans, twosite_workers(buf), true, &this->m_projection_context),
                                        "Failed to construct the component of the two site energy acting on the lower site.");

                        // CALL_AND_HANDLE(m_twosite.generate_orthogonal_trial_vector(A1(), A1().nmodes(), rng, m_rvec), "Failed to generate othrogonal tensor.");
                        mark_rvec_scratch();
                        CALL_AND_HANDLE(A1().generate_random_orthogonal(A1().nmodes(), buf.temp[0], rng, m_rvec), "Failed to generate othrogonal tensor.");

                        bool mconjm = false;

                        // the rows of m_U are the functions to append to the lower tensor (left singular vectors, U^T)
                        bool skip = false;
                        CALL_AND_RETHROW(skip = bound_rules_out_spawn(nterms, svd_scale));
                        if (!skip){CALL_AND_HANDLE(nadd = solve_variance_eigenpairs(m_U, m_neigenvalues, max_add, mconjm, nterms, eigensolver, buf, svd_scale), "Failed to compute the two site variance eigenpairs.");}

                        nadd = twosite::limit_spawned_directions(nadd, max_add, A2tens.shape(0) * A2tens.shape(2), A2tens.shape(1));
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
                    CALL_AND_HANDLE(A1().expand_bond(A1.nmodes(), add, buf.temp[0], rng), "Failed to expand A1 tensor.");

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

    protected:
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
            this->save_common(ar);
            CALL_AND_HANDLE(ar(cereal::make_nvp("energy_variance_expansion_enabled", m_energy_variance_expansion_enabled)), "Failed to serialise subspace expansions engine.");
        }

        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading subspace expansion engine.");
#endif
            const size_type maxnmodes = this->load_common(ar);
            CALL_AND_HANDLE(ar(cereal::make_nvp("energy_variance_expansion_enabled", m_energy_variance_expansion_enabled)), "Failed to serialise subspace expansions engine.");

            m_twosite = twosite();

            m_inds.resize(maxnmodes);
            m_coeffs.resize(maxnmodes);

            CALL_AND_HANDLE(m_2s_1.resize(m_max_two_site_energy_terms), "Failed to resize two site spf buffer.");
            CALL_AND_HANDLE(m_2s_2.resize(m_max_two_site_energy_terms), "Failed to resize two site mf buffer.");

            CALL_AND_HANDLE(reserve_buffers(m_maxcapacity), "Failed to reserve the subspace expansion engine's scratch buffers.");
        }
#endif


    }; // class subspace_expansion
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_HPP_
