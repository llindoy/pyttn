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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_COMMON_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_COMMON_HPP_

#include "two_site_energy_variations.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include "../../core/matrix_element_buffer.hpp"
#include <common/work_dispatcher.hpp>

namespace ttns
{
    // What the single set and the multiset subspace expansions share: the expansion policy, the buffers of the two site energy
    // terms and the eigensolve of the two site variance that finds the directions to spawn.
    template <typename T, typename backend>
    class subspace_expansion_common
    {
    public:
        using twosite = two_site_variations<T, backend>;
        using vec_type = linalg::vector<T, backend>;
        using mat_type = linalg::matrix<T, backend>;
        using triad_type = std::vector<mat_type>;

        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

    protected:
        two_site_variations<T, backend> m_twosite;
        // the grouped gemms of the two site variance contractions, on a backend that batches them (a copy starts empty)
        expansion_contraction_batch<T, backend> m_expansion_batch;

        // the batch the two site variance terms and the expansion eigensolver use, or nullptr on a backend that does not batch them
        expansion_contraction_batch<T, backend> *expansion_batch()
        {
            if constexpr (batch_expansion_contractions<backend>::value){return &m_expansion_batch;}
            else{return nullptr;}
        }

        vec_type m_rvec;
        mat_type m_trvec;
        mat_type m_trvec2;

        void mark_rvec_scratch() const{m_rvec.set_scratch();}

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

        size_type m_opsum_nthreads = 1;
        size_type m_set_var_nthreads = 1;

        bool m_sizing_full = true;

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
            CALL_AND_HANDLE(m_twosite.set_worker_reserve(maxcapacity, matrix_element_buffer<T, backend>::workspace_size(maxcapacity)), "Failed to reserve the two site variance object's per-worker scratch.");
            m_maxcapacity = maxcapacity;
        }

        // the buffers both kinds of expansion clear
        void clear_common()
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
            m_expansion_batch.clear();
            m_onesite_expansions = 0;
            m_twosite_expansions = 0;
            m_maxcapacity = 0;
        }

        size_type grown_eigenpair_request(size_type request, size_type nadd, size_type neigs_evaluated, size_type max_request, size_type round) const
        {
            if (!m_adaptive_spawn_rank || round >= m_max_spawn_growth_rounds){return 0;}
            if (neigs_evaluated == 0 || nadd != neigs_evaluated || request >= max_request){return 0;}
            size_type grown = request + (request < 2 ? 2 : request);
            return grown > max_request ? max_request : grown;
        }

        // true when the norms of the two site terms rule out a spawn, whatever the eigensolver would return
        bool bound_rules_out_spawn(size_type nterms, real_type svd_scale)
        {
            return twosite::bound_rules_out_spawn(m_coeffs, m_2s_1, m_2s_2, nterms, m_bound_norms, m_bound_norms_host, m_trunc_mode, svd_scale, m_spawning_threshold, expansion_batch());
        }

        // Compute the dominant eigenpairs of the two site variance operator
        template <typename IntegType, typename BufType>
        size_type solve_variance_eigenpairs(mat_type &vecs, size_type neigs_request, size_type max_add, bool mconjm, size_type nterms, IntegType &eigensolver, BufType &buf, real_type svd_scale)
        {
            const size_type solver_dim = eigensolver.dim();
            const size_type initial_krylov_dim = eigensolver.krylov_dim();
            const size_type max_request = m_rvec.size() < max_add ? m_rvec.size() : max_add;
            if (neigs_request > initial_krylov_dim){neigs_request = initial_krylov_dim;}

            // the eigensolver applies m_twosite, which evaluates its action through the batch while this is attached
            struct batch_attachment
            {
                twosite &op;
                batch_attachment(twosite &o, expansion_contraction_batch<T, backend> *b) : op(o) { op.set_contraction_batch(b); }
                ~batch_attachment() { op.set_contraction_batch(nullptr); }
                batch_attachment(const batch_attachment &) = delete;
                batch_attachment &operator=(const batch_attachment &) = delete;
            } attachment(m_twosite, expansion_batch());

            size_type nadd = 0;
            for (size_type round = 0;; ++round)
            {
                ensure_eigenpair_capacity(neigs_request);
                eigensolver.neigs() = neigs_request;
                CALL_AND_HANDLE(vecs.resize(neigs_request, m_rvec.size()), "Failed to resize eigenvector array.");

                for (size_type i = 0; i < neigs_request; ++i){CALL_AND_HANDLE(vecs[i] = m_rvec, "Failed to copy rvec.");}

                size_type neigs_evaluated = 0;
                CALL_AND_HANDLE(neigs_evaluated = eigensolver(vecs, m_S, m_twosite, m_coeffs, m_2s_1, m_2s_2, nterms, m_trvec, m_trvec2, buf.temp[0], buf.temp2[0], mconjm), "Failed to compute sparse svd.");
                if (neigs_evaluated > m_S.shape(0)){neigs_evaluated = m_S.shape(0);}
                nadd = twosite::count_truncation_survivors(m_S, neigs_evaluated, m_trunc_mode, svd_scale, m_spawning_threshold);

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

            if (eigensolver.krylov_dim() != initial_krylov_dim){CALL_AND_HANDLE(eigensolver.resize(initial_krylov_dim, solver_dim), "Failed to restore the subspace eigensolver krylov subspace.");}
            // The eigensolver applies M^dagger M (mconjm) or conj(M M^dagger), with M the (lower, upper) two-site energy variation, so its
            // vectors are the complex conjugates of the functions the state would occupy on the upper (down spawn) or lower (up spawn)
            // tensor.  Both are conjugated here, once, so every caller receives the directions to append.
            if (nadd != 0){CALL_AND_HANDLE(vecs = linalg::conj(vecs), "Failed to conjugate the variance directions.");}
            return nadd;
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

    public:
        void set_sizing_full(bool full) { m_sizing_full = full; }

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

#ifdef CEREAL_LIBRARY_FOUND
    protected:
        // the settings both kinds of expansion archive, in this order
        template <typename archive>
        void save_common(archive& ar) const
        {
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
        }

        // returns the number of modes archived
        template <typename archive>
        size_type load_common(archive& ar)
        {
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
            return maxnmodes;
        }
#endif
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_SUBSPACE_EXPANSION_COMMON_HPP_
