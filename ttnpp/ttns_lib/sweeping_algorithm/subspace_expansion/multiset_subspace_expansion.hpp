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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_SUBSPACE_EXPANSION_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_SUBSPACE_EXPANSION_HPP_

#include "multiset_two_site_energy_variations.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include "../../ttn/multiset_helpers/multiset_action_selection.hpp"
#include "../../core/capacity_basis.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include <common/work_dispatcher.hpp>
#include <memory>
#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include <linalg/backends/residency_types.hpp>
#include <limits>

namespace ttns
{
    // Multiset generalisation of subspace_expansion
    template <typename T, typename backend>
    class ms_subspace_expansion
    {
    public:
        using twosite = two_site_variations<T, backend>;
        using ms_twosite = ms_two_site_variations<T, backend>;

        using vec_type = linalg::vector<T, backend>;
        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        using environment_type = sop_environment<T, backend, ms_ttn>;
        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_type = typename environment_type::environment_type;
        using sop_node_type = typename environment_type::sop_node_type;

        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        using dmat_type = linalg::diagonal_matrix<real_type, backend>;
        using ms_dmat_type = std::vector<dmat_type>;

        using hnode = ms_ttn_node<T, backend>;

        using bond_matrix_type = typename ms_ttn<T, backend>::bond_matrix_type;

    protected:
        two_site_variations<T, backend> m_twosite;

        vec_type m_rvec;
        mat_type m_trvec;
        mat_type m_trvec2;

        void mark_rvec_scratch() const
        {
            linalg::residency::mark_scratch<backend>(m_rvec);
        }

        linalg::vector<size_type> m_inds;
        linalg::vector<size_type> m_cis;
        linalg::vector<T> m_coeffs;
        std::vector<real_type> m_src_amp;
        std::vector<uint8_t> m_src_r_valid;
        // downward expansion only: the sets whose bond to the child was narrowed by the decomposition (empty when there is none)
        std::vector<uint8_t> m_src_in_transit;
        // downward expansion only: set while the call comes from the backward loop (see down)
        bool m_preserve_child_spf = false;
        // upward expansion only: when set, the sets with a zero entry are not expanded (they remain sources of cross-set terms)
        const std::vector<char> *m_up_set_mask = nullptr;
        triad_type m_2s_1;
        std::vector<linalg::tensor<T, 3, backend>> m_2s_2;

        size_type m_max_two_site_energy_terms = 0;
        real_type m_spawning_threshold = -1.0;
        real_type m_unoccupied_threshold = -1.0;
        size_type m_minimum_unoccupied = 0;
        size_type m_neigenvalues = 2;
        size_type m_revival_neigenvalues = 0;
        size_type m_allocated_neigenvalues = 0;
        std::vector<std::uint8_t> m_revived_mask;
        size_type m_onesite_expansions = 0;
        size_type m_twosite_expansions = 0;
        size_type m_maxcapacity = 0;
        size_type m_max_dim = 0;

        orthogonality::truncation_mode m_trunc_mode = orthogonality::truncation_mode::singular_values_truncation;

        mat_type m_U;
        linalg::diagonal_matrix<T, linalg::blas_backend> m_S;

        mat_type m_V;
        bool m_only_apply_when_no_unoccupied = false;
        bool m_eval_but_dont_apply = false;
        bool m_energy_variance_expansion_enabled = true;
        bool m_adaptive_spawn_rank = true;
        linalg::vector<T, backend> m_bound_norms;
        linalg::vector<T, linalg::blas_backend> m_bound_norms_host;
        size_type m_max_spawn_growth_rounds = 6;
        size_type m_max_spawn_krylov_dim = 64;
        size_type m_set_var_nthreads = 1;
        size_type m_opsum_nthreads = 1;
        bool m_sizing_full = true;

        using eigensolver_type = utils::arnoldi<T, backend>;
        using buffer_type = typename environment_type::buffer_type;
        std::vector<eigensolver_type> m_worker_eigensolvers;
        std::vector<buffer_type> m_worker_buffers;
        std::vector<std::shared_ptr<ms_subspace_expansion>> m_worker_expansions;
        std::vector<unsigned char> m_expanded_sets;

        struct set_expansion_plan
        {
            bool active = false;
            bool twosite_ready = false;
            size_type twosite_nadd = 0;
            mat_type candidate;
            bool unoccupied_ready = false;
            size_type unoccupied_add = 0;
            // the eigensolve was skipped: its start vector is drawn before the unoccupied padding, which reads the same stream
            bool deferred_start_vector = false;
        };
        std::vector<set_expansion_plan> m_expansion_plans;
        std::vector<linalg::random_engine<backend>> m_set_rngs;
        std::vector<std::uint8_t> m_set_rng_ready;
        const linalg::random_engine<backend> *m_stream_parent = nullptr;
        unsigned long long m_stream_base = 0;
        std::uint64_t m_stream_counter = 0;

        // The random stream of one set for the current expansion call, derived from the parent engine when it is first drawn from:
        // most sets of a call draw nothing, and seeding a stream costs more than the rest of their bookkeeping.
        struct set_stream
        {
            const linalg::random_engine<backend> *parent;
            linalg::random_engine<backend> *slot;
            std::uint8_t *ready;
            unsigned long long index;
            linalg::random_engine<backend> &operator()() const
            {
                if (!*ready)
                {
                    parent->derive_range(index, 1, slot);
                    *ready = 1;
                }
                return *slot;
            }
        };
        void refresh_set_streams(const linalg::random_engine<backend> &rng, size_type nset)
        {
            m_set_rngs.resize(nset);
            m_set_rng_ready.assign(nset, 0);
            m_stream_parent = &rng;
            m_stream_base = static_cast<unsigned long long>(m_stream_counter) * nset;
            ++m_stream_counter;
        }
        set_stream stream(size_type alpha) { return set_stream{m_stream_parent, &m_set_rngs[alpha], &m_set_rng_ready[alpha], m_stream_base + alpha}; }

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

            CALL_AND_HANDLE(m_twosite.set_worker_reserve(maxcapacity, matrix_element_buffer<T, backend>::workspace_size(maxcapacity)),
                            "Failed to reserve the two site variance object's per-worker scratch.");
            m_maxcapacity = maxcapacity;
        }

    public:
        ms_subspace_expansion() : m_twosite() {}
        ms_subspace_expansion(const ms_ttn<T, backend> &A, const env_type &ham, size_type neigs) : m_twosite()
        {
            CALL_AND_HANDLE(initialise(A, ham, neigs), "Failed to construct ms_subspace_expansion.");
        }
        ms_subspace_expansion(const ms_subspace_expansion &o) = default;
        ms_subspace_expansion(ms_subspace_expansion &&o) = default;

        ms_subspace_expansion &operator=(const ms_subspace_expansion &o) = default;
        ms_subspace_expansion &operator=(ms_subspace_expansion &&o) = default;

        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ms_ttn<T, backend> &A, const env_type &sop, size_type neigs)
        {
#ifdef TRACE_LOG
            logging::trace("initialising multiset subspace expansion engine.");
#endif
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the multiset subspace expansion engine.");
                m_neigenvalues = neigs;

                size_type maxcapacity = 0;
                size_type maxnmodes = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                    size_type nmodes = a.nmodes();
                    if (nmodes > maxnmodes)
                    {
                        maxnmodes = nmodes;
                    }
                }

                m_max_two_site_energy_terms = 0;
                for (const auto &hinf : sop.contraction_info())
                {
                    for (size_type row = 0; row < hinf().size(); ++row)
                    {
                        size_type nterms = ms_twosite::get_nterms(hinf(), row, sop);
                        if (nterms > m_max_two_site_energy_terms)
                        {
                            m_max_two_site_energy_terms = nterms;
                        }
                    }
                }

                CALL_AND_HANDLE(m_2s_1.resize(m_max_two_site_energy_terms), "Failed to resize two site spf buffer.");
                CALL_AND_HANDLE(m_2s_2.resize(m_max_two_site_energy_terms), "Failed to resize two site mf buffer.");

                m_inds.resize(m_max_two_site_energy_terms);
                m_cis.resize(m_max_two_site_energy_terms);
                m_coeffs.resize(m_max_two_site_energy_terms);

                m_S.resize(m_neigenvalues);
                m_allocated_neigenvalues = m_neigenvalues;

                CALL_AND_HANDLE(reserve_buffers(maxcapacity), "Failed to reserve the multiset subspace expansion engine's scratch buffers.");

                m_onesite_expansions = 0;
                m_twosite_expansions = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the multiset subspace expansion engine.");
            }
        }
        void grow_to_fit(const capacity_summary &s)
        {
            if (s.buffer_maxcapacity <= m_maxcapacity){return;}
            CALL_AND_HANDLE(reserve_buffers(s.buffer_maxcapacity), "Failed to grow the multiset subspace expansion engine's buffers to fit the state.");
            for (auto &buffer : m_worker_buffers){CALL_AND_HANDLE(buffer.reallocate(m_maxcapacity, 1), "Failed to grow a multiset subspace expansion worker buffer.");}
            for (auto &solver : m_worker_eigensolvers){CALL_AND_HANDLE(solver.resize(solver.krylov_dim(), m_maxcapacity), "Failed to grow a multiset subspace expansion worker eigensolver.");}
            for (auto &worker_ptr : m_worker_expansions)
            {
                if (worker_ptr){CALL_AND_HANDLE(worker_ptr->grow_to_fit(s), "Failed to grow a multiset subspace expansion worker engine.");}
            }
        }

        void clear()
        {
            try
            {
                for (size_type i = 0; i < m_2s_1.size(); ++i)
                {
                    CALL_AND_HANDLE(m_2s_1[i].clear(), "Failed to clear the rvec object.");
                    CALL_AND_HANDLE(m_2s_2[i].clear(), "Failed to clear the rvec object.");
                }
                CALL_AND_HANDLE(m_inds.clear(), "Failed to clear temporary inds array.");
                CALL_AND_HANDLE(m_cis.clear(), "Failed to clear temporary ci array.");
                CALL_AND_HANDLE(m_coeffs.clear(), "Failed to clear temporary coefficients array.");
                CALL_AND_HANDLE(m_rvec.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_trvec.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_trvec2.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_2s_1.clear(), "Failed to clear the rvec object.");
                CALL_AND_HANDLE(m_2s_2.clear(), "Failed to clear the rvec object.");
                m_onesite_expansions = 0;
                m_twosite_expansions = 0;
                m_maxcapacity = 0;
                m_worker_eigensolvers.clear();
                m_worker_buffers.clear();
                m_worker_expansions.clear();
                m_expanded_sets.clear();
                m_src_in_transit.clear();
                m_set_rngs.clear();
                m_set_rng_ready.clear();
                m_stream_parent = nullptr;
                m_stream_counter = 0;
                m_expansion_plans.clear();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the multiset subspace expansion engine.");
            }
        }

        //set up parallelism for the multiset expansion
        void set_expansion_nthreads(size_type opsum_nthreads, size_type set_var_nthreads)
        {
            m_opsum_nthreads = opsum_nthreads < 1 ? 1 : opsum_nthreads;
            m_set_var_nthreads = set_var_nthreads < 1 ? 1 : set_var_nthreads;
            m_twosite.set_nthreads(static_cast<size_type>(ttns::total_worker_count(0, m_opsum_nthreads, m_set_var_nthreads)));
            const size_type nworkers = m_set_var_nthreads;

            bool set_axis_serial = (nworkers <= 1);
#ifdef PYTTN_BUILD_CUDA
            if constexpr (std::is_same<backend, linalg::cuda_backend>::value) set_axis_serial = true;
#endif
            if (set_axis_serial)
            {
                m_worker_eigensolvers.clear();
                m_worker_buffers.clear();
                m_worker_expansions.clear();
                return;
            }

            m_worker_eigensolvers.resize(nworkers);
            m_worker_buffers.resize(nworkers);
            for (auto &buffer : m_worker_buffers)
            {
                buffer.reallocate(m_maxcapacity, 1);
            }

            m_worker_expansions.clear();
            m_worker_expansions.resize(nworkers);
            {
                auto solvers = std::move(m_worker_eigensolvers);
                auto buffers = std::move(m_worker_buffers);
                m_worker_eigensolvers.clear();
                m_worker_buffers.clear();

                for (auto &worker_ptr : m_worker_expansions)
                {
                    worker_ptr = std::make_shared<ms_subspace_expansion>(*this);
                    auto &worker = *worker_ptr;
                    worker.m_set_var_nthreads = 1;
                    worker.m_opsum_nthreads = 1;
                    worker.m_twosite.set_nthreads(1);
                    worker.m_worker_eigensolvers.clear();
                    worker.m_worker_buffers.clear();
                    worker.m_worker_expansions.clear();
                    worker.m_expanded_sets.clear();
                    worker.m_onesite_expansions = 0;
                    worker.m_twosite_expansions = 0;
                }

                m_worker_eigensolvers = std::move(solvers);
                m_worker_buffers = std::move(buffers);
            }
        }

        void set_worker_eigensolver(const eigensolver_type &solver)
        {
            for (auto &worker : m_worker_eigensolvers) worker = solver;
        }

        // Make sure all works have the same policy
        void sync_worker_policy(size_type nworkers)
        {
            for (size_type i = 0; i < nworkers; ++i)
            {
                auto &worker = *m_worker_expansions[i];
                worker.m_spawning_threshold = m_spawning_threshold;
                worker.m_unoccupied_threshold = m_unoccupied_threshold;
                worker.m_minimum_unoccupied = m_minimum_unoccupied;
                worker.m_only_apply_when_no_unoccupied = m_only_apply_when_no_unoccupied;
                worker.m_eval_but_dont_apply = m_eval_but_dont_apply;
                worker.m_energy_variance_expansion_enabled = m_energy_variance_expansion_enabled;
                worker.m_adaptive_spawn_rank = m_adaptive_spawn_rank;
                worker.m_max_spawn_growth_rounds = m_max_spawn_growth_rounds;
                worker.m_max_spawn_krylov_dim = m_max_spawn_krylov_dim;
                worker.m_trunc_mode = m_trunc_mode;
            }
        }

        // restricts the upward expansion to the sets with a nonzero entry (nullptr: all sets); the pointer must stay valid while it is set
        void set_up_expansion_set_mask(const std::vector<char> *mask) { m_up_set_mask = mask; }
        bool up_set_enabled(size_type alpha) const { return m_up_set_mask == nullptr || alpha >= m_up_set_mask->size() || (*m_up_set_mask)[alpha] != 0; }

        // root_bond: the call is the backward loop's expansion on the move down: also expand a bond of the root (the forward loop leaves
        // those bonds alone) and keep the child's single particle matrices valid (zero padded)
        template <typename IntegType, typename BufType>
        bool down(hnode &A1, hnode &A2, bond_matrix_type &r, const ms_dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale, bool root_bond = false)
        {
            if ((A2.is_root() && !root_bond) || A1.is_root())
            {
                return false;
            }
            m_preserve_child_spf = root_bond;
            return expand(true, A1, A2, r, pops, h, op, rng, eigensolver, buf, svd_scale);
        }

        template <typename IntegType, typename BufType>
        bool up(hnode &A1, hnode &A2, bond_matrix_type &r, const ms_dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
            return expand(false, A1, A2, r, pops, h, op, rng, eigensolver, buf, svd_scale);
        }

    protected:
        // down: the new functions are appended to the upper tensor A2 (move towards the leaves), otherwise to the lower tensor A1
        template <typename IntegType, typename BufType>
        bool expand(bool down, hnode &A1, hnode &A2, bond_matrix_type &r, const ms_dmat_type &pops, env_node_type &h, const env_type &op, linalg::random_engine<backend> &rng, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
#ifdef TRACE_LOG
            logging::trace("performing multiset subspace expansion.");
#endif
            try
            {
                size_type mode = A1.child_id();
                bool subspace_expanded = false;

                const auto &hinf_node = op.contraction_info()[h.id()];
                const auto *selection = A1().active_selection();

                real_type total_norm = prepare_sources(pops, A1.nset(), selection);

                // A root to leaf decomposition narrows the bond of a set whose matricisation is rank deficient (the bond was expanded
                // past what the upper tensor supports).  Its bond matrix is then rectangular and the child, with the child's environment
                // blocks, keeps the old dimension until it absorbs the bond matrix: such a set is no source of cross-set terms here.
                m_src_in_transit.clear();
                for (size_type ws = 0; down && ws < A1.nset(); ++ws)
                {
                    if (A2(ws).dim(mode) != A1(ws).hrank())
                    {
                        if (m_src_in_transit.empty()){m_src_in_transit.assign(A1.nset(), 0);}
                        m_src_in_transit[ws] = 1;
                    }
                }

                const size_type nactive = selection ? selection->active_output_count() : A1.nset();
                size_type nworkers = std::min(m_set_var_nthreads, nactive);
#ifdef PYTTN_BUILD_CUDA
                if constexpr (std::is_same<backend, linalg::cuda_backend>::value) nworkers = 1;
#endif
                refresh_set_streams(rng, A1.nset());
                m_expanded_sets.assign(A1.nset(), 0);
                m_expansion_plans.assign(A1.nset(), set_expansion_plan{});
                auto set_of = [&](size_type active_index) { return selection ? selection->active_output_rows()[active_index] : active_index; };
                auto skipped = [&](size_type alpha) { return !down && !up_set_enabled(alpha); };

                // Decide phase: one worker object per thread, or this object
                if (nworkers > 1)
                {
                    ASSERT(m_worker_expansions.size() >= nworkers && m_worker_eigensolvers.size() >= nworkers && m_worker_buffers.size() >= nworkers, "Set-parallel subspace expansion workers were not initialised.");
                    sync_worker_policy(nworkers);
                    for (size_type i = 0; i < nworkers; ++i)
                    {
                        m_worker_expansions[i]->m_onesite_expansions = 0;
                        m_worker_expansions[i]->m_twosite_expansions = 0;
                        m_worker_expansions[i]->m_src_amp = m_src_amp;
                        m_worker_expansions[i]->m_src_r_valid = m_src_r_valid;
                        m_worker_expansions[i]->m_src_in_transit = m_src_in_transit;
                    }
                    dispatch_work_items<backend>(nactive, nworkers, 0, [&](size_type active_index, size_type tid)
                    {
                        const size_type alpha = set_of(active_index);
                        if (skipped(alpha)){return;}
                        m_expansion_plans[alpha] = m_worker_expansions[tid]->decide_one_set(down, alpha, A1, A2, mode, pops[alpha], r, h, hinf_node, op, stream(alpha), m_worker_eigensolvers[tid], m_worker_buffers[tid], svd_scale, total_norm);
                    });
                    for (size_type i = 0; i < nworkers; ++i)
                    {
                        m_twosite_expansions += m_worker_expansions[i]->m_twosite_expansions;
                    }
                }
                else
                {
                    for (size_type active_index = 0; active_index < nactive; ++active_index)
                    {
                        const size_type alpha = set_of(active_index);
                        if (skipped(alpha)){continue;}
                        CALL_AND_HANDLE(m_expansion_plans[alpha] = decide_one_set(down, alpha, A1, A2, mode, pops[alpha], r, h, hinf_node, op, stream(alpha), eigensolver, buf, svd_scale, total_norm),
                                        "Failed to decide subspace expansion for one set index.");
                    }
                }
                // Apply phase: mutates A1/A2 for each set and, via resize_env_node_for_set, environment blocks shared between cross-coupled sets - kept  serial
                for (size_type active_index = 0; active_index < nactive; ++active_index)
                {
                    const size_type alpha = set_of(active_index);
                    bool expanded = false;
                    CALL_AND_HANDLE(expanded = apply_one_set(down, alpha, A1, A2, mode, r[alpha], h, hinf_node, stream(alpha), buf, m_expansion_plans[alpha]),
                                    "Failed to apply subspace expansion for one set index.");
                    m_expanded_sets[alpha] = expanded ? 1 : 0;
                    subspace_expanded = expanded || subspace_expanded;
                }
                return subspace_expanded;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to perform the multiset subspace expansion.");
            }
        }

    public:

        // accessor functions for the subspace expansion object 
        bool &only_apply_when_no_unoccupied() { return m_only_apply_when_no_unoccupied; }
        const bool &only_apply_when_no_unoccupied() const { return m_only_apply_when_no_unoccupied; }

        bool &eval_but_dont_apply() { return m_eval_but_dont_apply; }
        const bool &eval_but_dont_apply() const { return m_eval_but_dont_apply; }


        real_type &spawning_threshold() { return m_spawning_threshold; }
        const real_type &spawning_threshold() const { return m_spawning_threshold; }

        bool &energy_variance_expansion_enabled() { return m_energy_variance_expansion_enabled; }
        const bool &energy_variance_expansion_enabled() const { return m_energy_variance_expansion_enabled; }

        bool &adaptive_spawn_rank() { return m_adaptive_spawn_rank; }
        const bool &adaptive_spawn_rank() const { return m_adaptive_spawn_rank; }

        size_type &max_spawn_growth_rounds() { return m_max_spawn_growth_rounds; }
        const size_type &max_spawn_growth_rounds() const { return m_max_spawn_growth_rounds; }

        size_type &max_spawn_krylov_dim() { return m_max_spawn_krylov_dim; }
        const size_type &max_spawn_krylov_dim() const { return m_max_spawn_krylov_dim; }

        real_type &unoccupied_threshold() { return m_unoccupied_threshold; }
        const real_type &unoccupied_threshold() const { return m_unoccupied_threshold; }

        size_type &minimum_unoccupied() { return m_minimum_unoccupied; }
        const size_type &minimum_unoccupied() const { return m_minimum_unoccupied; }

        const size_type &neigenvalues() const { return m_neigenvalues; }

        size_type &revival_neigenvalues() { return m_revival_neigenvalues; }
        const size_type &revival_neigenvalues() const { return m_revival_neigenvalues; }
        void set_revived_mask(const std::vector<std::uint8_t> &mask) { m_revived_mask = mask; }
        void clear_revived_mask() { m_revived_mask.clear(); }

    private:
        size_type request_neigenvalues(size_type alpha) const
        {
            const bool revived = alpha < m_revived_mask.size() && m_revived_mask[alpha] != 0;
            return (revived && m_revival_neigenvalues > m_neigenvalues) ? m_revival_neigenvalues : m_neigenvalues;
        }

        void ensure_eigenpair_capacity(size_type req)
        {
            if (req <= m_allocated_neigenvalues)
            {
                return;
            }
            CALL_AND_HANDLE(m_S.resize(req), "Failed to resize singular value buffer for revival expansion.");
            CALL_AND_HANDLE(m_U.reallocate(req * m_maxcapacity), "Failed to reallocate U buffer for revival expansion.");
            CALL_AND_HANDLE(m_V.reallocate(req * m_maxcapacity), "Failed to reallocate V buffer for revival expansion.");
            m_allocated_neigenvalues = req;
        }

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

        // true when the norms of the two site terms rule out a spawn, whatever the eigensolver would return
        bool bound_rules_out_spawn(size_type nterms, real_type local_svd_scale)
        {
            return twosite::bound_rules_out_spawn(m_coeffs, m_2s_1, m_2s_2, nterms, m_bound_norms, m_bound_norms_host, m_trunc_mode, local_svd_scale, m_spawning_threshold);
        }

        template <typename IntegType, typename BufType>
        size_type solve_variance_eigenpairs(mat_type &vecs, size_type neigs_request, size_type max_add, bool mconjm, size_type nterms, IntegType &eigensolver, BufType &buf, real_type local_svd_scale)
        {
            const size_type solver_dim = eigensolver.dim();
            const size_type initial_krylov_dim = eigensolver.krylov_dim();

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
                nadd = twosite::count_truncation_survivors(m_S, neigs_evaluated, m_trunc_mode, local_svd_scale, m_spawning_threshold);

                size_type grown = grown_eigenpair_request(neigs_request, nadd, neigs_evaluated, max_request, round);
                if (grown == 0){break;}

                // The krylov subspace must hold at least as many vectors as eigenpairs requested
                size_type krylov_dim = grown + 2;
                if (krylov_dim > m_rvec.size()){krylov_dim = m_rvec.size();}

                if (krylov_dim > m_max_spawn_krylov_dim){krylov_dim = m_max_spawn_krylov_dim;}
                if (krylov_dim < eigensolver.krylov_dim()){krylov_dim = eigensolver.krylov_dim();}
                if (grown > krylov_dim){grown = krylov_dim;}
                if (grown <= neigs_request){break;}
                if (krylov_dim != eigensolver.krylov_dim()){CALL_AND_HANDLE(eigensolver.resize(krylov_dim, solver_dim), "Failed to enlarge the subspace eigensolver krylov subspace.");}
                neigs_request = grown;
            }

            if (eigensolver.krylov_dim() != initial_krylov_dim)
            {
                CALL_AND_HANDLE(eigensolver.resize(initial_krylov_dim, solver_dim), "Failed to restore the subspace eigensolver krylov subspace.");
            }
            // The eigensolver applies M^dagger M (mconjm) or conj(M M^dagger), with M the (lower, upper) two-site energy variation, so its
            // vectors are the complex conjugates of the functions the state would occupy on the upper (down spawn) or lower (up spawn)
            // tensor.  Both are conjugated here, once, so every caller receives the directions to append.
            if (nadd != 0){CALL_AND_HANDLE(vecs = linalg::conj(vecs), "Failed to conjugate the variance directions.");}
            return nadd;
        }

    public:

        size_type &maximum_bond_dimension() { return m_max_dim; }
        const size_type &maximum_bond_dimension() const { return m_max_dim; }

        orthogonality::truncation_mode &truncation_mode() { return m_trunc_mode; }
        const orthogonality::truncation_mode &truncation_mode() const { return m_trunc_mode; }

        const size_type &Nonesite() const { return m_onesite_expansions; }
        const size_type &Ntwosite() const { return m_twosite_expansions; }

    protected:
        // The tensor that receives the new functions ("grown": A2 along mode on the move down, A1 along its bond to the parent on
        // the move up) and the other tensor of the bond, which is zero padded.
        template <typename IntegType, typename BufType>
        set_expansion_plan decide_one_set(bool down, size_type alpha, hnode &A1, hnode &A2, size_type mode, const dmat_type &pops, const bond_matrix_type &rset, env_node_type &h, const sop_node_type &hinf_node, const env_type &op, set_stream rng, IntegType &eigensolver, BufType &buf, real_type svd_scale, real_type total_norm)
        {
            set_expansion_plan plan;
            bool unoccupied_spawning = m_unoccupied_threshold > 0;
            bool subspace_spawning = m_spawning_threshold > 0 && m_energy_variance_expansion_enabled;
            auto &a1 = A1(alpha);
            auto &a2 = A2(alpha);

            // first check if the mode we are interested in has the capacity to be expanded
            if ((down && a2.dim(mode) >= a2.max_dim(mode)) || a1.hrank() >= a1.max_hrank()){return plan;}
            if (m_max_dim != 0 && a1.hrank() >= m_max_dim){return plan;}

            size_type max_add = down ? a2.max_dim(mode) - a2.dim(mode) : a1.max_hrank() - a1.hrank();
            size_type max_add3 = (m_max_dim == 0) ? std::numeric_limits<size_type>::max() : (m_max_dim - a1.hrank());  // m_max_dim == 0 means unbounded; the guard above already ensures no underflow otherwise
            max_add = max_add < max_add3 ? max_add : max_add3;

            // (bond dimension, largest bond dimension the tensor supports) of the grown and of the other tensor
            auto A2tens = a2.as_rank_3(mode);
            const size_type dim1 = a1.shape(1), full1 = a1.shape(0), dim2 = A2tens.shape(1), full2 = A2tens.shape(0) * A2tens.shape(2);
            const size_type grown_dim = down ? dim2 : dim1, grown_full = down ? full2 : full1;
            const size_type other_dim = down ? dim1 : dim2, other_full = down ? full1 : full2;
            if (grown_dim >= grown_full){return plan;}

            size_type n_unocc;
            CALL_AND_HANDLE(n_unocc = get_nunoccupied(pops, total_norm), "Failed determine the number of unoccupied vectors");

            real_type local_svd_scale = svd_scale / total_norm;
            if (m_only_apply_when_no_unoccupied && n_unocc >= m_minimum_unoccupied){return plan;}
            plan.active = true;

            size_type max_add2 = grown_full - grown_dim;
            max_add = max_add < max_add2 ? max_add : max_add2;

            size_type required_terms = 0;
            if (n_unocc < m_minimum_unoccupied){required_terms = m_minimum_unoccupied - n_unocc;}
            if (required_terms > max_add){required_terms = max_add;}

            size_type nadd = 0;
            if (other_dim < other_full && other_dim != 1 && subspace_spawning)
            {
                const auto *selection = A1().active_selection();
                const std::vector<uint8_t> *in_transit = m_src_in_transit.empty() ? nullptr : &m_src_in_transit;
                size_type nterms = ms_twosite::get_nterms(hinf_node(), alpha, op, selection, in_transit);
                if (nterms != 0)
                {
                    ASSERT(m_2s_1.size() >= nterms, "Unable to store temporaries needed for computing the multiset two-site energy.  The buffers are not sufficient.");
                    CALL_AND_HANDLE(resize_two_site_energy_buffers(nterms, a1, a2, mode), "Failed to resize the objects needed to compute the two-site energy.");
                    CALL_AND_HANDLE(m_inds.resize(nterms), "Failed to resize indices array.");
                    CALL_AND_HANDLE(m_cis.resize(nterms), "Failed to resize block indices array.");
                    CALL_AND_HANDLE(m_coeffs.resize(nterms), "Failed to resize coefficients array.");

                    ms_twosite::set_indices(hinf_node(), alpha, m_inds, m_cis, m_coeffs, op, selection, in_transit);

                    CALL_AND_HANDLE(ms_twosite::construct_two_site_energy_terms_lower(A1, alpha, hinf_node, h, op, m_2s_1, buf.HA, buf.temp, buf.dense, m_inds, m_cis, rset, m_src_amp, m_src_r_valid, twosite_workers(buf), true, selection),
                                    "Failed to construct the component of the two site energy acting on the lower site.");
                    CALL_AND_HANDLE(ms_twosite::construct_two_site_energy_terms_upper(A2, alpha, hinf_node, h, m_2s_2, buf.HA, buf.temp, buf.temp2, buf.dense, m_inds, m_cis, twosite_workers(buf), true),
                                    "Failed to construct the component of the two site energy acting on the upper site.");

                    auto &grown = down ? a2 : a1;
                    const size_type grown_mode = down ? mode : A1.nmodes();
                    mat_type &vecs = down ? m_V : m_U;
                    CALL_AND_RETHROW(plan.deferred_start_vector = bound_rules_out_spawn(nterms, local_svd_scale));
                    if (!plan.deferred_start_vector)
                    {
                        mark_rvec_scratch();
                        CALL_AND_HANDLE(grown.generate_random_orthogonal(grown_mode, buf.temp[0], rng(), m_rvec), "Failed to generate othrogonal tensor.");
                        CALL_AND_HANDLE(nadd = solve_variance_eigenpairs(vecs, request_neigenvalues(alpha), max_add, down, nterms, eigensolver, buf, local_svd_scale), "Failed to compute the two site variance eigenpairs.");
                    }

                    // Applied to the number of directions spawned, not to the eigensolver request, so that a bond that stays within
                    // the bound is expanded exactly as before.  Past what the other tensor supports its next decomposition narrows
                    // the bond again and returns a rectangular bond matrix, which the bond update is not written for.
                    nadd = twosite::limit_spawned_directions(nadd, max_add, other_full, other_dim);
                    // the move up counts an evaluation only when it found directions to spawn
                    if (down || (nadd != 0 && !eval_only())){++m_twosite_expansions;}
                    if (nadd != 0 && !eval_only())
                    {
                        nadd = grown.prepare_bond_padding(grown_mode, vecs, nadd);
                        if (nadd != 0)
                        {
                            plan.twosite_ready = true;
                            plan.twosite_nadd = nadd;
                            plan.candidate = vecs;
                        }
                    }
                }
            }
            if (nadd < required_terms && unoccupied_spawning && !eval_only())
            {
                plan.unoccupied_ready = true;
                plan.unoccupied_add = required_terms - nadd;
            }
            return plan;
        }

        bool eval_only() const
        {
#ifdef ALLOW_EVAL_BUT_DONT_APPLY
            return m_eval_but_dont_apply;
#else
            return false;
#endif
        }

        template <typename BufType>
        bool apply_one_set(bool down, size_type alpha, hnode &A1, hnode &A2, size_type mode, mat_type &r, env_node_type &h, const sop_node_type &hinf_node, set_stream rng, BufType &buf, const set_expansion_plan &plan)
        {
            if (!plan.active)
            {
                return false;
            }
            auto &grown = down ? A2(alpha) : A1(alpha);
            auto &other = down ? A1(alpha) : A2(alpha);
            const size_type grown_mode = down ? mode : A1.nmodes(), other_mode = down ? A1.nmodes() : mode;
            const bool preserve_spf = down && m_preserve_child_spf;
            bool subspace_expanded = false;
            if (plan.twosite_ready)
            {
                mat_type candidate = plan.candidate;
                CALL_AND_HANDLE(other.expand_bond(other_mode, plan.twosite_nadd, buf.temp[0]), "Failed to zero pad the other tensor of the bond.");
                CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], plan.twosite_nadd), "Failed to expand R matrix.");
                CALL_AND_HANDLE(grown.append_bond_padding(grown_mode, plan.twosite_nadd, buf.temp[0], candidate), "Failed to append the new functions.");
                CALL_AND_HANDLE(resize_env_node_for_set(h, hinf_node, A1, alpha, preserve_spf), "Failed to resize Hamiltonian matrices.");
                subspace_expanded = true;
            }
            if (plan.unoccupied_ready)
            {
                size_type add = plan.unoccupied_add;
                if (plan.deferred_start_vector)
                {
                    mark_rvec_scratch();
                    CALL_AND_HANDLE(grown.generate_random_orthogonal(grown_mode, buf.temp[0], rng(), m_rvec), "Failed to draw the deferred start vector.");
                }
                CALL_AND_HANDLE(other.expand_bond(other_mode, add, buf.temp[0]), "Failed to zero pad the other tensor of the bond.");
                CALL_AND_HANDLE(twosite::expand_matrix(r, buf.temp[0], add), "Failed to expand R matrix.");
                CALL_AND_HANDLE(grown.expand_bond(grown_mode, add, buf.temp[0], rng()), "Failed to append random functions.");
                CALL_AND_HANDLE(resize_env_node_for_set(h, hinf_node, A1, alpha, preserve_spf), "Failed to resize Hamiltonian matrices.");
                subspace_expanded = true;
                ++m_onesite_expansions;
            }
            CALL_AND_HANDLE(buf.resize(grown.shape(0), grown.shape(1)), "Failed to resize working arrays.");
            return subspace_expanded;
        }

        template <typename BufType>
        size_type twosite_workers(const BufType &buf) const
        {
            return static_cast<size_type>(ttns::total_worker_count(buf.HA.size(), m_opsum_nthreads, m_set_var_nthreads));
        }

        void resize_two_site_energy_buffers(size_type n, const ttn_node_data<T, backend> &a1, const ttn_node_data<T, backend> &a2, size_type mode)
        {
            CALL_AND_RETHROW(twosite::resize_two_site_buffers(m_2s_1, m_2s_2, n, a1, a2, mode));
        }
        // preserve_spf: the blocks' single particle matrices keep their values, zero padded
        void resize_env_node_for_set(env_node_type &h, const sop_node_type &hinf_node, hnode &A, size_type alpha, bool preserve_spf = false)
        {
            const auto &hinf = hinf_node();

            for (size_type ci = 0; ci < hinf[alpha].size(); ++ci)
            {
                size_type col = hinf[alpha][ci].col();
                CALL_AND_HANDLE(h().resize_matrices(alpha, ci, A(alpha).hrank(), A(col).hrank(), preserve_spf), "Failed to resize Hamiltonian matrices.");
            }
            for (size_type beta = 0; beta < hinf.size(); ++beta)
            {
                if (beta == alpha)
                {
                    continue;
                }
                for (size_type ci = 0; ci < hinf[beta].size(); ++ci)
                {
                    if (hinf[beta][ci].col() == alpha)
                    {
                        CALL_AND_HANDLE(h().resize_matrices(beta, ci, A(beta).hrank(), A(alpha).hrank(), preserve_spf), "Failed to resize Hamiltonian matrices.");
                    }
                }
            }
        }

        size_type get_nunoccupied(const dmat_type &pops, real_type total_norm)
        {
            return twosite::count_below_threshold(pops, total_norm, m_unoccupied_threshold, m_trunc_mode, false);
        }

        // The amplitude of every set and whether it is a source of cross-set terms (m_src_amp, m_src_r_valid); returns the norm of the
        // active sets.  One read back of each set's populations serves these and the unoccupied counts that follow.
        real_type prepare_sources(const ms_dmat_type &pops, size_type nset, const multiset_action_selection *selection)
        {
            m_src_amp.resize(nset);
            m_src_r_valid.assign(nset, 1);
            real_type total_norm_sq = 0.0;
            for (size_type ws = 0; ws < nset; ++ws)
            {
                const real_type sq = twosite::sum_of_squares(pops[ws]);
                m_src_amp[ws] = std::sqrt(sq);
                if (selection == nullptr || selection->output_active(ws)){total_norm_sq += sq;}
                else{m_src_r_valid[ws] = 0;}
            }
            return std::sqrt(total_norm_sq);
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving multiset subspace expansion engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxmodes", m_inds.size())), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxtwosite", m_max_two_site_energy_terms)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("spawning_threshold", m_spawning_threshold)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("unoccupied_threshold", m_unoccupied_threshold)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("min_unoccupied", m_minimum_unoccupied)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("neigs", m_neigenvalues)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("onesite", m_onesite_expansions)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("twosite", m_twosite_expansions)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_capacity", m_maxcapacity)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_dim", m_max_dim)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("trunc_mode", m_trunc_mode)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("apply_when_no_unoccupied", m_only_apply_when_no_unoccupied)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eval_but_dont_apply", m_eval_but_dont_apply)), "Failed to serialise multiset subspace expansions engine.");
        }

        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading multiset subspace expansion engine.");
#endif
            size_type maxnmodes;
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxmodes", maxnmodes)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxtwosite", m_max_two_site_energy_terms)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("spawning_threshold", m_spawning_threshold)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("unoccupied_threshold", m_unoccupied_threshold)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("min_unoccupied", m_minimum_unoccupied)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("neigs", m_neigenvalues)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("onesite", m_onesite_expansions)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("twosite", m_twosite_expansions)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_capacity", m_maxcapacity)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("max_dim", m_max_dim)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("trunc_mode", m_trunc_mode)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("apply_when_no_unoccupied", m_only_apply_when_no_unoccupied)), "Failed to serialise multiset subspace expansions engine.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("eval_but_dont_apply", m_eval_but_dont_apply)), "Failed to serialise multiset subspace expansions engine.");

            m_twosite = twosite();

            m_inds.resize(maxnmodes);
            m_cis.resize(maxnmodes);
            m_coeffs.resize(maxnmodes);

            CALL_AND_HANDLE(m_2s_1.resize(m_max_two_site_energy_terms), "Failed to resize two site spf buffer.");
            CALL_AND_HANDLE(m_2s_2.resize(m_max_two_site_energy_terms), "Failed to resize two site mf buffer.");

            m_S.resize(m_neigenvalues);
            m_allocated_neigenvalues = m_neigenvalues;
            CALL_AND_HANDLE(reserve_buffers(m_maxcapacity), "Failed to reserve the multiset subspace expansion engine's scratch buffers.");
        }
#endif

    }; // class ms_subspace_expansion
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_MULTISET_SUBSPACE_EXPANSION_HPP_
