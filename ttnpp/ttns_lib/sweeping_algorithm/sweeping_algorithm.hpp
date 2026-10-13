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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SWEEPING_ALGORITHM_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SWEEPING_ALGORITHM_HPP_

#include <common/timing_macro.hpp>
#include <common/zip.hpp>
#include <chrono>
#include <common/logging.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>

#include <linalg/backends/residency_types.hpp>

#include "../ttn/ttn.hpp"
#include "../ttn/ms_ttn.hpp"
#include "multiset_set_freezing.hpp"

/* Information about sweeping algorithms */
#include "sweeping_forward_decl.hpp"

namespace ttns
{

    // the generic single-site sweeping algorithm object.  This provides the core sweeping and updating schemes required for many different strategies for updating ttns.  To actually implement a specific algorithm
    // it is necessary to define and provide (as templates)
    //   Update: describing how site tensors and bond tensors are updated given the environment objects
    //   Environment: which computes and applies environment tensors to the tensor nodes and
    //   SubspaceExpansion: for potentially expanding the bond dimension when traversing the tree.
    //   classes.  By default no subspace expansion is performed.
    template <typename T, typename backend, template <typename, typename> class ttn_class = ttn,
              template <typename, typename, template <typename, typename> class, template <typename, typename, template <typename, typename> class> class> class Update = trivial_update,
              template <typename, typename, template <typename, typename> class> class Environment = empty_environment,
              template <typename, typename, template <typename, typename> class, template <typename, typename, template <typename, typename> class> class> class SubspaceExpansion = single_site>
    class sweeping_algorithm : public Update<T, backend, ttn_class, Environment>, public SubspaceExpansion<T, backend, ttn_class, Environment>,
                               public std::conditional_t<std::is_same<ttn_class<T, backend>, ms_ttn<T, backend>>::value, set_freezing<T, backend, ttn_class>, no_set_freezing<T, backend, ttn_class>>   //conditionally inherit set freezing
    {
    public:
        using update_type = Update<T, backend, ttn_class, Environment>;
        using subspace_type = SubspaceExpansion<T, backend, ttn_class, Environment>;
        using environment_type = Environment<T, backend, ttn_class>;
        using set_freezing_base = std::conditional_t<std::is_same<ttn_class<T, backend>, ms_ttn<T, backend>>::value, set_freezing<T, backend, ttn_class>, no_set_freezing<T, backend, ttn_class>>;

        using update_params = typename update_type::parameter_list;
        using subspace_params = typename subspace_type::parameter_list;
        using environment_params = typename environment_type::parameter_list;

        using vec_type = linalg::vector<T, backend>;
        using mat_type = linalg::matrix<T, backend>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_data_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;

        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        using ttn_type = ttn_class<T, backend>;
        using hnode = typename ttn_type::node_type;
        using hdata = typename hnode::value_type;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;
        using population_matrix_type = typename ttn_type::population_matrix_type;

        using buffer_type = typename environment_type::buffer_type;

    private:
        static constexpr auto const &update_class_info = update_type::class_info;
        static constexpr auto const &subspace_class_info = subspace_type::class_info;
        static constexpr auto const &environment_class_info = environment_type::class_info;
        static constexpr auto const &ttn_class_info = ttn_type::class_info;

    public:
        static constexpr std::string_view class_info = join_v<update_class_info, subspace_class_info, environment_class_info, ttn_class_info>;
    
    protected:
        environment_type m_env;
        size_type m_nh_evals = 0;

        bool m_env_set = false;

        size_type m_opsum_nthreads = 1;
        size_type m_set_var_nthreads = 1;

        bool m_validate_inputs = true;

        // whether or not nodes where chi saturates the local hilbert space dimension should be frozen
        bool m_freeze_saturated_nodes = true;
        // The backward loop of a step expands a bond on the move down, after the parent was evolved and decomposed towards the child and
        // before the child is evolved (parent-side functions, populated by the child's update that follows).  The set-bonds (lower node
        // id * nset + set) whose upper tensor already holds a complete basis on its side (a square matricisation: nothing can be appended
        // to it, e.g. the two bonds of a root with two children) are flagged here and expanded on the move up instead.
        std::vector<char> m_expand_on_move_up;
        std::vector<char> m_up_set_mask;

        env_container_type m_ham;

        // the last generation of the ttn state this is compatible with this object
        size_type m_last_synced_generation = 0;

        //memory diagnostics
        size_type m_synced_maxcapacity = 0;
        size_type m_synced_buffer_maxcapacity = 0;
        size_type m_synced_max_term = 0;
        size_type m_ngrowth_events = 0;

        //parameters for determining if we can trust the orthogonality centre.
        size_type m_trusted_canonical_generation = std::numeric_limits<size_type>::max();
        size_type m_trusted_canonical_centre = 0;
        bool m_trusted_canonical = false;
        bool m_frozen_gauge_stale = false;

        template <typename U, typename State, typename Env, typename HNode, typename Op, typename... Adaptive>
        static auto estimate_update(int, U *u, State &A, const Env &env, HNode &h, Op &op, size_type k, std::vector<real_type> &p, Adaptive &&...adaptive) -> decltype(u->estimate_population_growth(A, env, h, op, k, p, std::forward<Adaptive>(adaptive)...), size_type())
        { 
            return u->estimate_population_growth(A, env, h, op, k, p, std::forward<Adaptive>(adaptive)...); 
        }
        template <typename U, typename State, typename Env, typename HNode, typename Op, typename... Adaptive>
        static size_type estimate_update(long, U *, State &, const Env &, HNode &, Op &, size_type, std::vector<real_type> &, Adaptive &&...) { return 0; }
        template <typename U>
        static auto update_bond_selection(U *u, bond_matrix_type &r, const environment_type &env, env_node_type &h, env_type &op, const multiset_action_selection *selection, int) -> decltype(u->update_bond_tensor(r, env, h, op, selection), void())
        { 
            u->update_bond_tensor(r, env, h, op, selection); 
        }
        template <typename U>
        static auto update_bond_selection(U *u, bond_matrix_type &r, const environment_type &env, env_node_type &h, env_type &op, const multiset_action_selection *, long) -> decltype(u->update_bond_tensor(r, env, h, op), void())
        { 
            u->update_bond_tensor(r, env, h, op); 
        }
        template <typename U>
        static auto forward_revived_sets(U *u, const std::vector<std::uint8_t> &mask, int) -> decltype(u->set_revived_sets(mask), void())
        { 
            u->set_revived_sets(mask); 
        }
        template <typename U>
        static void forward_revived_sets(U *, const std::vector<std::uint8_t> &, long) {}

        template <typename U, typename S>
        static auto forward_grow_to_fit(U *u, const S &s, int) -> decltype(u->grow_to_fit(s), void())
        {
            u->grow_to_fit(s);
        }
        template <typename U, typename S>
        static void forward_grow_to_fit(U *, const S &, long) {}

        template <typename U>
        static auto forward_set_sizing_full(U *u, bool full, int) -> decltype(u->set_sizing_full(full), void())
        {
            u->set_sizing_full(full);
        }
        template <typename U>
        static void forward_set_sizing_full(U *, bool, long) {}

        template <typename U, typename Op>
        static auto capture_set_adjacency(U *u, const Op &op, int) -> decltype(op.set_coupling_adjacency(), void())
        {
            if (u->set_freezing_adjacency().size() != op.nset())
            {
                u->set_freezing_adjacency(op.set_coupling_adjacency());
            }
        }
        template <typename U, typename Op>
        static void capture_set_adjacency(U *, const Op &, long) {}

        bool trusted_canonical_at(const ttn_type &A) const
        {
            return m_trusted_canonical && A.has_orthogonality_centre() && A.orthogonality_centre() == m_trusted_canonical_centre && A.generation() == m_trusted_canonical_generation;
        }

        void record_trusted_canonical(const ttn_type &A)
        {
            m_trusted_canonical = A.has_orthogonality_centre();
            if (m_trusted_canonical)
            {
                m_trusted_canonical_centre = A.orthogonality_centre();
                m_trusted_canonical_generation = A.generation();
            }
        }

        void prepare_set_freezing(ttn_type &A, env_type &op)
        {
            auto estimate = [this, &A, &op](size_type k, std::vector<real_type> &predicted, std::size_t max_actions, const multiset_action_selection::mask_type &candidates, real_type tolerance) -> size_type
            {
                auto &centre_h = m_ham[A.orthogonality_centre()];
                return estimate_update(0, static_cast<update_type *>(this), A, m_env, centre_h, op, k, predicted, max_actions, candidates, tolerance);
            };
            if (this->freeze_sets_enabled())
            {
                capture_set_adjacency(static_cast<set_freezing_base *>(this), op, 0);
            }
            set_freezing_base::prepare_set_freezing(A, trusted_canonical_at(A), estimate);

            forward_revived_sets(static_cast<subspace_type *>(this), this->revived_set_mask(), 0);
        }

        void canonicalise_set_freezing_centre(ttn_type &A)
        {
            auto trusted_at = [this](const ttn_type &a) { return !m_frozen_gauge_stale && trusted_canonical_at(a); };
            auto record_trusted = [this](const ttn_type &a) { record_trusted_canonical(a); };
            set_freezing_base::canonicalise_set_freezing_centre(A, trusted_at, record_trusted);
        }

        void clear_set_freezing(ttn_type &A){set_freezing_base::clear_set_freezing(A);}

        bool is_node_frozen(const hnode &n) const { return m_freeze_saturated_nodes && n.is_frozen(); }

        using residency_policy = linalg::residency::policy<backend>;

        using side_scope = linalg::residency::current_side_scope<backend>;
        // The singular values a decomposition of the sweep leaves behind are read by the subspace expansion only (their norm also
        // later, as the amplitude of a set that has since been deselected).  Without an expansion policy nothing reads them, and a
        // decomposition that is a QR anyway (a bond at capacity) need not produce their placeholder.
        static constexpr orthogonality::spectrum sweep_spectrum = std::is_same<subspace_type, single_site<T, backend, ttn_class, Environment>>::value ? orthogonality::spectrum::unused : orthogonality::spectrum::values;
        // The decompositions no expansion follows (the forward loop's leaf to root one, and of the backward loop the leaf to root or the
        // root to leaf one, whichever is left without an expansion) only shift the orthogonality centre: of
        // their spectrum only the norm is ever read (the amplitude of a deselected set) and a QR does.
        static constexpr orthogonality::spectrum shift_spectrum = sweep_spectrum == orthogonality::spectrum::values ? orthogonality::spectrum::norm_only : sweep_spectrum;

        // whether the tensor of a node spans, in set i, its whole side of the bond to child mode: nothing can be appended to it there
        bool upper_tensor_complete(const hnode &A, size_type mode, size_type i) const
        {
            const auto &a = A.dataview(i);
            size_type rest = a.hrank();
            for (size_type k = 0; k < a.nmodes(); ++k){if (k != mode){rest *= a.dim(k);}}
            return a.dim(mode) >= rest;
        }

        // restricts the up expansion to the sets flagged in a mask, for the engines that expand set by set
        template <typename U, typename = void>
        struct has_up_set_mask : std::false_type{  };
        template <typename U>
        struct has_up_set_mask<U, std::void_t<decltype(std::declval<U &>().set_up_expansion_set_mask(static_cast<const std::vector<char> *>(nullptr)))>> : std::true_type{ };
        void set_up_set_mask(const std::vector<char> *mask)
        {
            if constexpr (has_up_set_mask<subspace_type>::value){static_cast<subspace_type *>(this)->set_up_expansion_set_mask(mask);}
            else{(void)mask;}
        }
        struct up_set_mask_guard
        {
            sweeping_algorithm &m_self;
            up_set_mask_guard(sweeping_algorithm &self, const std::vector<char> *mask) : m_self(self) { m_self.set_up_set_mask(mask); }
            ~up_set_mask_guard() { m_self.set_up_set_mask(nullptr); }
        };

        void configure_subspace_parallelism(){CALL_AND_RETHROW(subspace_type::set_expansion_nthreads(m_opsum_nthreads, m_set_var_nthreads));}


        template <typename U, typename = void>
        struct has_set_krylov_nthreads : std::false_type{  };
        template <typename U>
        struct has_set_krylov_nthreads<U, std::void_t<decltype(std::declval<U &>().set_krylov_nthreads(size_type(1)))>> : std::true_type{ };

        void configure_update_parallelism()
        {
            if constexpr (has_set_krylov_nthreads<update_type>::value){update_type::set_krylov_nthreads(m_set_var_nthreads);}
        }

        void configure_set_parallel_orthogonality(const ttn_type &A, size_type set_var_nthreads)
        {
            if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value){A.set_nthreads(set_var_nthreads);}
        }

        // the node where the orthogonality centre must currently rest 
        size_type frozen_boundary_target(const ttn_type &A) const { return m_freeze_saturated_nodes ? A.highest_unfrozen_node_id() : 0; }

        struct generation_pause_guard
        {
            ttn_type &a;
            explicit generation_pause_guard(ttn_type &a_) : a(a_) { a.pause_generation_tracking(); }
            ~generation_pause_guard() { a.resume_generation_tracking(); }
        };

    public:
        sweeping_algorithm() 
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" default constructing"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
        }
        sweeping_algorithm(const ttn_type &A, const env_type &ham, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" constructing with default addition params"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            m_validate_inputs = true;
            CALL_AND_HANDLE(initialise_default(A, ham, set_var_nthreads), "Failed to construct sweeping_algorithm using minimum parameters.");
        }

        sweeping_algorithm(const ttn_type &A, const env_type &ham, const update_params &upd, const environment_params &env, const subspace_params &sub, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" constructing with user specified additional parameters"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            m_validate_inputs = true;
            CALL_AND_HANDLE(initialise(A, ham, upd, env, sub, set_var_nthreads), "Failed to construct sweeping_algorithm.");
        }

        sweeping_algorithm(const ttn_type &A, const env_type &ham, update_params &&upd, environment_params &&env, subspace_params &&sub, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" default constructing"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            m_validate_inputs = true;
            CALL_AND_HANDLE(initialise(A, ham, std::forward<update_params>(upd), std::forward<environment_params>(env), std::forward<subspace_params>(sub), set_var_nthreads), "Failed to construct sweeping_algorithm.");
        }

        sweeping_algorithm(const sweeping_algorithm &o) = default;
        sweeping_algorithm(sweeping_algorithm &&o) = default;

        sweeping_algorithm &operator=(const sweeping_algorithm &o) = default;
        sweeping_algorithm &operator=(sweeping_algorithm &&o) = default;

    public:
        void grow_to_fit(const ttn_type &A)
        {
            try
            {
                const auto s = buffer_type::summarise(A);
                if (s.maxcapacity <= m_synced_maxcapacity && s.buffer_maxcapacity <= m_synced_buffer_maxcapacity && s.max_term <= m_synced_max_term){return;}

                CALL_AND_HANDLE(m_env.grow_to_fit(A, s), "Failed to grow the environment buffers to fit the state.");
                CALL_AND_HANDLE(forward_grow_to_fit(static_cast<subspace_type *>(this), s, 0), "Failed to grow the subspace expansion buffers to fit the state.");
                CALL_AND_HANDLE(forward_grow_to_fit(static_cast<update_type *>(this), s, 0), "Failed to grow the update engine buffers to fit the state.");

                if (s.maxcapacity > m_synced_maxcapacity){m_synced_maxcapacity = s.maxcapacity;}
                if (s.buffer_maxcapacity > m_synced_buffer_maxcapacity){m_synced_buffer_maxcapacity = s.buffer_maxcapacity;}
                if (s.max_term > m_synced_max_term){m_synced_max_term = s.max_term;}
                ++m_ngrowth_events;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to grow the sweeping algorithm's buffers to fit the state.");
            }
        }

        // How many times grow_to_fit has grown - diagnostic
        size_type capacity_growth_events() const { return m_ngrowth_events; }

        // The (maxcapacity, buffer_maxcapacity) the buffers are sized against
        std::array<size_type, 2> synced_capacity() const{return std::array<size_type, 2>{{m_synced_maxcapacity, m_synced_buffer_maxcapacity}};}
        bool sizing_full() const { return m_env.sizing_full(); }

        // Per worker chunk cap of the environment's batched Kronecker product
        // over a set of terms sharing a contraction pattern.  1 (the default)
        // is the untouched per-term path used throughout today; values > 1
        // route dense/sparse site, spf, mf and two-site-variance evaluation
        // through the batched primitives instead.  See environment_type::
        // set_term_batch_size for when a post-construction change takes
        // effect (immediately, not deferred to the next prepare_environment).
        size_type term_batch_size() const { return m_env.term_batch_size(); }
        void set_term_batch_size(size_type batch) { m_env.set_term_batch_size(batch); }

    protected:
        //record the capacity every buffer was sized with - used by grow to fit
        void sync_capacity_baseline(const ttn_type &A)
        {
            const auto s = buffer_type::summarise(A);
            m_synced_maxcapacity = s.maxcapacity;
            m_synced_buffer_maxcapacity = s.buffer_maxcapacity;
            m_synced_max_term = s.max_term;
        }
        template <typename P>
        static auto resolve_sizing_full(const P &p, bool default_full, int) -> decltype(p.allocate_full.value_or(default_full)){return p.allocate_full.value_or(default_full);}
        template <typename P>
        static bool resolve_sizing_full(const P &, bool default_full, long) { return default_full; }

        template <typename EnvInit, typename SubInit, typename UpdInit>
        void initialise_impl(const ttn_type &A, size_type set_var_nthreads, size_type opsum_nthreads, bool sizing_full,
                             EnvInit &&env_init, SubInit &&sub_init, UpdInit &&upd_init)
        {
            try
            {
                set_var_nthreads = set_var_nthreads < 1 ? 1 : set_var_nthreads;
                m_set_var_nthreads = set_var_nthreads;
                m_opsum_nthreads = opsum_nthreads < 1 ? 1 : opsum_nthreads;
                configure_set_parallel_orthogonality(A, set_var_nthreads);

                CALL_AND_HANDLE(forward_set_sizing_full(static_cast<subspace_type *>(this), sizing_full, 0), "Failed to set the subspace expansion engine's sizing basis.");
                CALL_AND_HANDLE(forward_set_sizing_full(static_cast<update_type *>(this), sizing_full, 0), "Failed to set the update engine's sizing basis.");
                CALL_AND_HANDLE(env_init(set_var_nthreads), "Failed to initialise environment object.");
                CALL_AND_HANDLE(sub_init(), "Failed to initialise subspace expansion object.");
                CALL_AND_HANDLE(configure_subspace_parallelism(), "Failed to configure subspace-expansion parallelism.");
                CALL_AND_HANDLE(upd_init(), "Failed to initialise the update object.");
                CALL_AND_HANDLE(configure_update_parallelism(), "Failed to configure update-engine parallelism.");

                CALL_AND_HANDLE(sync_capacity_baseline(A), "Failed to record the capacity the sweeping algorithm's buffers were sized from.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise sweeping algorithm object.");
            }
        }

    public:
        void initialise_default(const ttn_type &A, const env_type &ham, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" default initialisation"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            initialise_impl( A, set_var_nthreads, 1, A.allocate_full(), [&](size_type sv_nt) { m_env.initialise(A, ham, m_ham, sv_nt); }, [&]() { subspace_type::initialise(A, ham); }, [&]() { update_type::initialise(A); });
        }

        void initialise(const ttn_type &A, const env_type &ham, const update_params &upd, const environment_params &env, const subspace_params &sub, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" initialising with user specified additional parameters"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            initialise_impl( A, set_var_nthreads, env.opsum_nthreads, resolve_sizing_full(env, A.allocate_full(), 0), [&](size_type sv_nt) { m_env.initialise(A, ham, m_ham, env, sv_nt); }, [&]() { subspace_type::initialise(A, ham, sub); }, [&]() { update_type::initialise(A, upd); });
        }

        void initialise(const ttn_type &A, const env_type &ham, update_params &&upd, environment_params &&env, subspace_params &&sub, size_type set_var_nthreads = 1)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" initialising with user specified additional parameters"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            initialise_impl( A, set_var_nthreads, env.opsum_nthreads, resolve_sizing_full(env, A.allocate_full(), 0), [&](size_type sv_nt) { m_env.initialise(A, ham, m_ham, std::forward<environment_params>(env), sv_nt); }, [&]() { subspace_type::initialise(A, ham, sub); }, [&]() { update_type::initialise(A, upd); });
        }

        void clear()
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" clearing sweeping engine"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            try
            {
                // clear all of the structures needed for updating
                CALL_AND_HANDLE(update_type::clear(), "Failed to clear update type object.");
                CALL_AND_HANDLE(subspace_type::clear(), "Failed to clear update type object.");
                CALL_AND_HANDLE(m_env.clear(), "Failed to clear update type object.");
                m_nh_evals = 0;
                m_env_set = false;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

    public:
        environment_type &environment_engine() { return m_env; }
        const environment_type &environment_engine() const { return m_env; }

    public:
        /*
         * Functions for applying and preparing the sweeping algorithm
         */
        bool operator()(ttn_type &A, env_type &op, bool update_environment = false)
        {
            static constexpr std::string_view info{" performing sweeping engine step"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::debug(log_msg);
            
            try
            {
                CALL_AND_HANDLE(A.apply_residency_policy(), "Failed to apply the residency policy to the state.");

                A.setup_orthogonality();
                canonicalise_set_freezing_centre(A);

                // If the generation has changed we will need to trigger an environment update
                bool generation_changed = (A.generation() != m_last_synced_generation);

                // if needed update the environment. 
                if ((!A.is_orthogonalised() || update_environment || !m_env_set || generation_changed || m_frozen_gauge_stale || (this->m_previous_step_had_frozen_sets && op.is_time_dependent())))
                {
                    CALL_AND_HANDLE(prepare_environment(A, op), "Failed to setup environment for evolution");
                }
                m_frozen_gauge_stale = false;

                record_trusted_canonical(A);
                prepare_set_freezing(A, op);
                bool result;
                {
                    generation_pause_guard guard(A);
                    auto node_update = [this](hnode &_A, const environment_type &_env, env_node_type &_h, env_type &_op){CALL_AND_RETHROW(static_cast<update_type *>(this)->update_site_tensor(_A, _env, _h, _op));};
                    auto bond_update = [this, &A](bond_matrix_type &_r, const environment_type &_env, env_node_type &_h, env_type &_op)
                    {
                        const multiset_action_selection *selection = nullptr;
                        if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value){selection = this->set_bond_selection().bound() ? &this->set_bond_selection() : A.active_selection();}
                        CALL_AND_RETHROW(update_bond_selection(static_cast<update_type *>(this), _r, _env, _h, _op, selection, 0));
                    };
                    auto subspace_down = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng, bool _root_bond = false) -> bool
                    {
                        bool _expanded = false;
                        CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_down(_a1, _a2, _r, _s, _h, _op, _env, _rng, _root_bond));
                        if (_expanded){CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");}
                        return _expanded;
                    };
                    auto subspace_up = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_up(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        if (_expanded){CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");}
                        return _expanded;
                    };
                    auto env_down = [this](env_type &_op, hnode &_a1, env_node_type &_h){CALL_AND_RETHROW(this->m_env.update_env_down(_op, _a1, _h));};
                    auto env_up = [this](env_type &_op, hnode &_a1, env_node_type &_h){CALL_AND_RETHROW(this->m_env.update_env_up(_op, _a1, _h));};
                    CALL_AND_HANDLE(result = update(A, op, node_update, bond_update, subspace_down, subspace_up, env_down, env_up), "Failed to perform sweep step.");
                }
                const bool completed_with_frozen_sets = this->m_set_freezing_active;
                clear_set_freezing(A);

                this->m_previous_step_had_frozen_sets = completed_with_frozen_sets;
                A.force_mark_modified();
                m_last_synced_generation = A.generation();
                record_trusted_canonical(A);
                return result;
            }
            catch (const common::invalid_value &ex)
            {
                clear_set_freezing(A);
                m_trusted_canonical = false;
                logging::error(ex.what());
                RAISE_NUMERIC("Failed to apply sweeping algorithm.");
            }
            catch (const std::exception &ex)
            {
                clear_set_freezing(A);
                m_trusted_canonical = false;
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply sweeping algorithm.");
            }
        }

        /* The function for preparing the environment arrays for an updating step*/
        bool prepare_environment(ttn_type &A, env_type &op, bool attempt_expansion = false)
        {
            static constexpr std::string_view info{" preparing environment tensors for sweeping algorithm loop."};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::debug(log_msg);

            using common::rzip;
            using common::zip;

            if (!A.is_orthogonalised()){A.orthogonalise();}

            if (A.generation() != m_last_synced_generation)
            {
                CALL_AND_HANDLE(A.refresh_true_dims_and_frozen_state(), "Failed to refresh true dimensions and frozen state after external modification of the ttn.");
                CALL_AND_HANDLE(m_env.initialise(A, op, m_ham, environment_params(m_opsum_nthreads), m_set_var_nthreads), "Failed to reinitialise environment after external modification of the ttn.");
                CALL_AND_HANDLE(configure_subspace_parallelism(), "Failed to reconfigure subspace-expansion parallelism after reinitialising the environment.");
                CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers to fit the state.");
            }

            bool subspace_expanded = false;
            {
                generation_pause_guard guard(A);

                if (op.is_time_dependent()){CALL_AND_HANDLE(update_type::advance_hamiltonian(A, m_env, m_ham, op), "Failed to update time dependent Hamiltonian.")}
                CALL_AND_HANDLE(refresh_frozen_environment(A, op), "Failed to refresh the environment of frozen nodes.");

                // first iterate through the tree computing the single particle Hamiltonians.  Here we do not attempt to do any bond dimension adaptation
                // as as we are not time-evolving all information about the optimal unoccupied SHFs will be destroyed before it could be used.
                for (auto z : rzip(A, m_ham))
                {
                    const auto &a = std::get<0>(z);
                    auto &hspf = std::get<1>(z);
                    side_scope _side(a.residency_preference());
                    CALL_AND_HANDLE(m_env.update_env_up(op, a, hspf), "Failed to update the environment tensor.");
                }

                for (auto z : zip(A, m_ham))
                {
                    const auto &a = std::get<0>(z);
                    auto &hmf = std::get<1>(z);
                    if (!a.is_root())
                    {
                        side_scope _side(a.parent().residency_preference());
                        CALL_AND_HANDLE(m_env.update_env_down(op, a.parent(), hmf), "Failed to update the mean field environment tensor.");
                    }
                }

                // shift the orthogonality centre down to the boundary of the frozen and unfrozen nodes
                CALL_AND_HANDLE(shift_orthogonality_to_boundary(A, op), "Failed to shift the orthogonality centre to the frozen boundary.");

                // we keep attempting the subspace expansion initially until it stops expanding.
                if (attempt_expansion)
                {
                    auto node_noop = [](hnode &, const environment_type &, env_node_type &, env_type &) {};
                    auto r_noop = [](bond_matrix_type &, const environment_type &, env_node_type &, env_type &) {};

                    auto subspace_down = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng, bool _root_bond = false) -> bool
                    {
                        bool _expanded = false;
                        CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_down(_a1, _a2, _r, _s, _h, _op, _env, _rng, _root_bond));
                        if (_expanded){CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");}
                        return _expanded;
                    };
                    auto subspace_up = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_up(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        if (_expanded){CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");}
                        return _expanded;
                    };
                    auto env_down = [this](env_type &_op, hnode &_a1, env_node_type &_h){CALL_AND_RETHROW(this->m_env.update_env_down(_op, _a1, _h));};
                    auto env_up = [this](env_type &_op, hnode &_a1, env_node_type &_h){CALL_AND_RETHROW(this->m_env.update_env_up(_op, _a1, _h));};

                    while (attempt_expansion)
                    {
                        bool subspace_expanded_f = false;
                        CALL_AND_HANDLE(subspace_expanded_f = forward_loop_step(A, op, node_noop, r_noop, subspace_down, env_down, env_up), "Failed to perform backward branch of expansion step.");

                        // now perform the backwards loop step but without any evolution of nodes.  Here we apply the subspace expansion in order to
                        // construct optimal unoccupied SPFs used for the first step of the evolution.  This loop always expands on the move up
                        // (expand_down = false): without an evolution nothing populates the parent-side functions a down
                        // expansion appends, and the child's leaf to root decomposition that follows drops them again within the same loop,
                        // whereas the child-side functions of an up expansion are still held when the first step starts.
                        bool subspace_expanded_b = false;
                        CALL_AND_HANDLE(subspace_expanded_b = backward_loop_step(A, op, node_noop, r_noop, subspace_down, subspace_up, env_down, env_up, false) ,"Failed to perform subspace expansion step.");

                        if (subspace_expanded_f || subspace_expanded_b){subspace_expanded = true;}
                        if (!subspace_expanded_f && !subspace_expanded_b){attempt_expansion = false;}
                    }
                }

                if (subspace_expanded){CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after the initial subspace expansion loop.");}
            }
            A.force_mark_modified();
            m_env_set = true;
            m_last_synced_generation = A.generation();
            A.force_set_orthogonality_centre(frozen_boundary_target(A));
            return subspace_expanded;
        }

    protected:
        // Shift the orthogonality centre to the current frozen boundary updating the Hamiltonian as we do so
        void shift_orthogonality_to_boundary(ttn_type &A, env_type &op)
        {
            if (!m_freeze_saturated_nodes){return;}
            if (!A.has_orthogonality_centre()){CALL_AND_HANDLE(A.orthogonalise(), "Failed to orthogonalise ttn prior to shifting to the frozen boundary.");}
            size_type target = A.highest_unfrozen_node_id();
            size_type current = A.orthogonality_centre();
            if (current == target){return;}

            std::list<size_type> bond_path;
            CALL_AND_HANDLE(A.path(current, target, bond_path), "Failed to determine path to the frozen boundary.");
            for (const size_type &bond_index : bond_path)
            {
                size_type before = A.orthogonality_centre();
                CALL_AND_HANDLE(A.shift_orthogonality_centre(bond_index), "Failed to shift the orthogonality centre toward the frozen boundary.");
                size_type after = A.orthogonality_centre();
                if (!A[after].is_root() && A[after].parent().id() == before)
                {
                    side_scope _side(A[before].residency_preference());
                    CALL_AND_HANDLE(m_env.update_env_down(op, A[before], m_ham[after]), "Failed to refresh the environment tensor while shifting to the frozen boundary.");
                }
                else
                {
                    side_scope _side(A[before].residency_preference());
                    CALL_AND_HANDLE(m_env.update_env_up(op, A[before], m_ham[before]), "Failed to refresh the environment tensor while shifting to the frozen boundary.");
                }

                A.force_set_orthogonality_centre(after);
            }
        }

        // Refresh environment tensors that the regular sweep no longer touches for frozen node
        void refresh_frozen_environment(ttn_type &A, env_type &op)
        {
            using common::rzip;
            using common::zip;
            for (auto z : rzip(A, m_ham))
            {
                const auto &a = std::get<0>(z);
                auto &hspf = std::get<1>(z);
                if (is_node_frozen(a))
                {
                    side_scope _side(a.residency_preference());
                    CALL_AND_HANDLE(m_env.update_env_up(op, a, hspf), "Failed to refresh the environment tensor for a frozen node.");
                }
            }
            for (auto z : zip(A, m_ham))
            {
                const auto &a = std::get<0>(z);
                auto &hmf = std::get<1>(z);
                // refresh MF for every node whose parent is frozen
                if (!a.is_root() && is_node_frozen(a.parent()))
                {
                    side_scope _side(a.parent().residency_preference());
                    CALL_AND_HANDLE(m_env.update_env_down(op, a.parent(), hmf), "Failed to refresh the environment tensor for a node below a frozen parent.");
                }
            }
        }

        /* The generic updating function, here we pass in the functions that are called at the various different points of the updating algorithm.  This calls the forward and backward steps*/
        template <typename NodeFunc, typename RFunc, typename SubspaceFuncDown, typename SubspaceFuncUp, typename EnvFuncDown, typename EnvFuncUp>
        bool update(ttn_type &A, env_type &op, NodeFunc &&nf, RFunc &&rf, SubspaceFuncDown &&sfd, SubspaceFuncUp &&sfu, EnvFuncDown &&evd, EnvFuncUp &&evu)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" performing sweeping algorithm update step."};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            if (m_validate_inputs)
            {
                // ASSERT(has_same_structure(A, op), "Incompatible tensor and environment object.");
                ASSERT(A.is_orthogonalised(), "The input hierarchical tucker tensor must be in the orthogonalised form.");
            }

            bool subspace_expanded_f = false;

            // if the operator is time dependent then we need to advance it to the current time point and update the single particle function operators.
            // For updating schemes that do not have an explicit time dependence this
            if (op.is_time_dependent())
            {
                CALL_AND_HANDLE(update_type::advance_hamiltonian(A, m_env, m_ham, op), "Failed to update time dependent Hamiltonian.")
                CALL_AND_HANDLE(refresh_frozen_environment(A, op), "Failed to refresh the environment of frozen nodes.");

            }


            CALL_AND_HANDLE(subspace_expanded_f = forward_loop_step(A, op, nf, rf, sfd, evd, evu), "Failed to perform a step of the tdvp_engine object.  Exception raised when performing the forward loop half step.");
            CALL_AND_HANDLE(static_cast<update_type *>(this)->advance_half_step(), "Failed to advance the implementation specific objects.");

            // if the operator is time dependent then we need to advance it to the current time point and update the single particle function operators
            if (op.is_time_dependent())
            {
                CALL_AND_HANDLE(update_type::advance_hamiltonian(A, m_env, m_ham, op), "Failed to update time dependent Hamiltonian.");
                CALL_AND_HANDLE(refresh_frozen_environment(A, op), "Failed to refresh the environment of frozen nodes.");
            }

            // if the forward step failed due to a numerical issue we return that it failed.
            bool subspace_expanded_b = false;
            CALL_AND_HANDLE(
                subspace_expanded_b = backward_loop_step(A, op, std::forward<NodeFunc>(nf), std::forward<RFunc>(rf), sfd, std::forward<SubspaceFuncUp>(sfu), std::forward<EnvFuncDown>(evd), std::forward<EnvFuncUp>(evu), true),
                "Failed to perform a step of the tdvp_engine object.  Exception raised when performing the backward loop half step.");
            CALL_AND_HANDLE(static_cast<update_type *>(this)->advance_half_step(), "Failed to advance the implementation specific objects.");

            const size_type final_centre = frozen_boundary_target(A);
            if (this->m_set_step_selection.bound())
            {
                this->m_set_step_selection.validate_after_step(A.orthogonality_centre(), final_centre);
                if (this->set_freezing_was_active() && final_centre != this->m_set_step_selection.initial_centre()){m_frozen_gauge_stale = true;}
            }
            A.force_set_orthogonality_centre(final_centre);
            return subspace_expanded_f || subspace_expanded_b;
        }

        /* The forward euler tour update step */
        template <typename NodeFunc, typename RFunc, typename SubspaceFunc, typename EnvFuncDown, typename EnvFuncUp>
        bool forward_loop_step(ttn_type &psi, env_type &op, NodeFunc &&nf, RFunc &&rf, SubspaceFunc &&sf, EnvFuncDown &&evd, EnvFuncUp &&evu)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" performing forward loop"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif
            bool subspace_expanded = false;
            psi.euler_tour().reset_visits();

            auto &orthog = psi.orthogonality_engine();

            // traverse the tree in the order specified by m_traversal
            for (size_type id : psi.euler_tour())
            {
                // define aliases for all of the arguments at the current node
                auto &A = psi[id];
                auto &h = m_ham[id];

                size_type times_visited = psi.euler_tour().times_visited(id);
                psi.euler_tour().visit(id);
                
                //set the host device scope based on where A is located
                side_scope node_scope(A.residency_preference());

                // If this isn't our last time visiting we will need to apply a root to leaf node decomposition to
                // it so that we can propagate factors down the tree structure to its children.
                if (!psi.euler_tour().last_visit(id))
                {
                    // get the index of the child we will be performing the decomposition for
                    size_type mode = times_visited;

                    // if it is our first time visiting the node and we are not at the root node we need to apply the parent nodes root to leaf decomposition.
                    // if this node is frozen (a saturated, gauge-only basis transform) its parent never decomposed down into it below, so there
                    // is nothing to apply here either. 
                    if (psi.euler_tour().first_visit(id) && !A.is_root() && !is_node_frozen(A) && !is_node_frozen(A.parent()))
                    {
                        // now we apply the parents r matrix to this node
                        CALL_AND_HANDLE(A.apply_bond_matrix_from_parent(orthog), "Failed to apply bond matrix down tree.");
                    }

                    // evaluate the root to leaf decomposition provided we aren't at the leaf node and update the mean field hamiltonian.
                    // if the child at mode is already frozen, its bond already fully spans its subtree so shifting orthogonality/expanding/updating
                    // its environment further is pure gauge freedom with zero effect.
                    if (!A.is_leaf() && !is_node_frozen(A) && !is_node_frozen(A[mode]))
                    {
                        CALL_AND_HANDLE(A.decompose_down_and_apply_to_node(orthog, mode, real_type(0), 0, false, sweep_spectrum), "Failed to shift orthogonality down.");

                        bool seloc = false;
                        // as we descend the tree apply the subspace expansion
                        CALL_AND_HANDLE(seloc = sf(A[mode], A, psi.active_bond_matrix(), psi.active_population_matrix(), h[mode], op, m_env, psi.random_engine()), "Subspace expansion Failed.");
                        if (seloc)
                        {
                            subspace_expanded = true;
                        }

                        // now we can update the mean field Hamiltonian at the node.
                        CALL_AND_HANDLE(evd(op, A, h[mode]), "Failed to update the environment tensor.");
                    }
                }
                // if it is our final time accessing the node we need to perform the evolution steps
                else
                {
                    // a frozen node's bond already fully spans its subtree, so its tensor is a fixed, gauge-only basis
                    bool frozen = is_node_frozen(A);
                    if (!frozen)
                    {
                        CALL_AND_HANDLE(nf(A, m_env, h, op), "Failed to update node tensor.");

                        // now provided this node is not the root, and its parent is not frozen  we
                        // evaluate the leaf to root decomposition of this tensor and time evolve the coefficient tensor
                        // and apply it to its parent
                        bool parent_frozen = !A.is_root() && is_node_frozen(A.parent());
                        if (!A.is_root() && !parent_frozen)
                        {
                            // modify the apply routine to include subspace expansion of the child node
                            CALL_AND_HANDLE(A.decompose_up_and_apply_to_node(orthog, real_type(0), 0, false, shift_spectrum), "Failed to shift orthogonality down.");
                        }

                        // swap this out for a general update environment function call

                        // now we can update the single particle Hamiltonian at the node
                        CALL_AND_HANDLE(evu(op, A, h), "Failed to update the environment tensor.");

                        if (!A.is_root() && !parent_frozen)
                        {
                            CALL_AND_HANDLE(rf(psi.active_bond_matrix(), m_env, h, op), "Failed to update R coefficient tensor.");
                            CALL_AND_HANDLE(A.apply_bond_matrix_to_parent(orthog), "Failed to apply bond matrix down up.");
                        }

                        // refresh the frozen status now that this node's bond dimension/children are settled for this half step 
                        CALL_AND_HANDLE(A.update_frozen_state(), "Failed to update the cached frozen status of a node.");

                        // if that just caused A to transition to frozen, update its one remaining childs mean field Hamiltonian and
                        //move the orthogonality centre down to that child
                        if (is_node_frozen(A))
                        {
                            for (size_type mode = 0; mode < A.size(); ++mode)
                            {
                                if (!is_node_frozen(A[mode]))
                                {
                                    psi.force_set_orthogonality_centre(A.id());
                                    CALL_AND_HANDLE(psi.set_orthogonality_centre(A[mode].id()), "Failed to relocate the orthogonality centre into the newly active child.");
                                    CALL_AND_HANDLE(evd(op, A, h[mode]), "Failed to refresh the environment tensor for the newly parent-bond-frozen child.");
                                    psi.set_highest_active_node(A[mode].id());
                                }
                            }
                        }
                    }
                }
            }
            return subspace_expanded;
        }

        /* The backward euler tour update step */
        /* expand_down selects where a bond is expanded: on the move down (sfd, the steps of a sweep) or on the move up (sfu) */
        template <typename NodeFunc, typename RFunc, typename SubspaceFuncDown, typename SubspaceFuncUp, typename EnvFuncDown, typename EnvFuncUp>
        bool backward_loop_step(ttn_type &psi, env_type &op, NodeFunc &&nf, RFunc &&rf, SubspaceFuncDown &&sfd, SubspaceFuncUp &&sfu, EnvFuncDown &&evd, EnvFuncUp &&evu, bool expand_down)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" performing backward loop"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif

            bool subspace_expanded = false;
            psi.euler_tour().reset_visits();
            const size_type nset = psi.nset();
            m_expand_on_move_up.assign(psi.ntensors() * nset, 0);

            auto &orthog = psi.orthogonality_engine();

            // traverse the tree in the reverse of the order specified by m_traversal
            for (size_type id : reverse(psi.euler_tour()))
            {
                // define aliases for all of the arguments at the current node
                auto &A = psi[id];
                auto &h = m_ham[id];

                size_type times_visited = psi.euler_tour().times_visited(id);
                psi.euler_tour().visit(id);

                //set the host device scope based on where A is located
                side_scope node_scope(A.residency_preference());

                // if it is not our last time visiting the node we only need to update the single hole decomposition and mean field Hamiltonian
                if (!psi.euler_tour().last_visit(id))
                {
                    // get the index of the child we will be performing the decomposition for
                    size_type mode = A.nmodes() - (times_visited + 1);

                    // now if this is the first time we have accessed this node we firt need to apply its parent's decomposition,
                    // which is first backwards time evolved.  Following which we can time evolve this nodes coefficient matrix.
                    // if this node is itself frozen its parent never decomposed down into it (below), so there is nothing
                    // to time evolve/apply here either - see the freeze optimisation.
                    if (psi.euler_tour().first_visit(id) && !is_node_frozen(A))
                    {
                        // we only have a parent node if we aren't at the root node.  If the parent is frozen,
                        // the bond between them is permanently severed from both sides, so skip these parent-facing
                        // steps even though this node's own site update below still proceeds normally.
                        if (!A.is_root() && !is_node_frozen(A.parent()))
                        {
                            // time evolve the parents r matrix backwards in time through half a time step using this nodes representation of the full Hamiltonian
                            CALL_AND_HANDLE(rf(psi.active_bond_matrix(), m_env, h, op), "Failed to update R coefficient tensor.");

                            // now we apply the parents r matrix to this node
                            CALL_AND_HANDLE(A.apply_bond_matrix_from_parent(orthog), "Failed to apply bond matrix down tree.");
                        }

                        CALL_AND_HANDLE(nf(A, m_env, h, op), "Failed to update node tensor.");
                    }

                    // now provided this node isn't a leaf node we need to evaluate its root to leaf decomposition so that we can apply this result
                    // to its children.  Upon doing so we can now update the mean field operators at this node.  If the child at mode is already
                    // frozen we skip this entirely
                    if (!A.is_leaf() && !is_node_frozen(A) && !is_node_frozen(A[mode]))
                    {
                        // nothing can be appended to a tensor that is complete on its side of the bond: in the sets where it is, the bond
                        // is left to the move up; the other sets are expanded here (the expansion itself skips a complete tensor)
                        bool expand_here = false;
                        if (expand_down)
                        {
                            const size_type flag0 = A[mode].id() * nset;
                            for (size_type i = 0; i < nset; ++i)
                            {
                                const bool complete = upper_tensor_complete(A, mode, i);
                                m_expand_on_move_up[flag0 + i] = complete ? 1 : 0;
                                if (!complete){expand_here = true;}
                            }
                        }

                        // the populations of this decomposition are read by the expansion that follows it, when there is one
                        CALL_AND_HANDLE(A.decompose_down_and_apply_to_node(orthog, mode, real_type(0), 0, false, expand_here ? sweep_spectrum : shift_spectrum), "Failed to shift orthogonality down.");

                        // expand the bond as we descend, exactly as the forward loop does: functions are appended to this (just evolved)
                        // tensor, the child and the bond matrix are zero padded.  Unlike the forward loop this also covers the bonds of
                        // the root, which no later expansion of this loop reaches, and the bond matrix is evolved backwards with the
                        // child's single particle environment before the child is updated: the expansion keeps that environment valid
                        // (the matrices of the zero padded child are the zero padded matrices).
                        if (expand_here)
                        {
                            bool seloc = false;
                            CALL_AND_HANDLE(seloc = sfd(A[mode], A, psi.active_bond_matrix(), psi.active_population_matrix(), h[mode], op, m_env, psi.random_engine(), true), "Subspace expansion Failed.");
                            if (seloc)
                            {
                                subspace_expanded = true;
                            }
                        }

                        CALL_AND_HANDLE(evd(op, A, h[mode]), "Failed to update the environment tensor.");
                    }
                }
                // on the final time accessing we need to apply the leaf to root decomposition to construct the new single particle functions at this node.
                else
                {
                    bool frozen = is_node_frozen(A);
                    if (!frozen)
                    {
                        // with the expansion on the move up (expand_down == false, or a bond the move down had to leave) we attempt to
                        // expand the bond dimension here, but never if the parent is frozen; otherwise this decomposition only shifts
                        // the orthogonality centre
                        bool parent_frozen = !A.is_root() && is_node_frozen(A.parent());
                        if (!A.is_root() && !parent_frozen)
                        {
                            bool expand_here = !expand_down;
                            if (expand_down)
                            {
                                m_up_set_mask.assign(m_expand_on_move_up.begin() + A.id() * nset, m_expand_on_move_up.begin() + (A.id() + 1) * nset);
                                for (size_type i = 0; i < nset; ++i){if (m_up_set_mask[i] != 0){expand_here = true;}}
                            }
                            CALL_AND_HANDLE(A.decompose_up_and_apply_to_node(orthog, real_type(0), 0, false, expand_here ? sweep_spectrum : shift_spectrum), "Failed to shift orthogonality down.");

                            if (expand_here)
                            {
                                bool seloc = false;
                                // with the expansion on the move down only the sets flagged there are expanded here
                                up_set_mask_guard mask_guard(*this, expand_down ? &m_up_set_mask : nullptr);
                                CALL_AND_HANDLE(seloc = sfu(A, A.parent(), psi.active_bond_matrix(), psi.active_population_matrix(), h, op, m_env, psi.random_engine()), "Subspace expansion failed.");
                                if (seloc)
                                {
                                    subspace_expanded = true;
                                }
                            }

                            CALL_AND_HANDLE(A.apply_bond_matrix_to_parent(orthog), "Failed to apply bond matrix down up.");
                        }
                        // now we can update the single particle Hamiltonian at the node
                        CALL_AND_HANDLE(evu(op, A, h), "Failed to update the environment tensor.");

                        // refresh the  frozen status now that this node's bond dimension/children are settled for this half step.
                        CALL_AND_HANDLE(A.update_frozen_state(), "Failed to update the cached frozen status of a node.");

                        if (is_node_frozen(A))
                        {
                            for (size_type m = 0; m < A.size(); ++m)
                            {
                                if (!is_node_frozen(A[m]))
                                {
                                    // see the identical block in forward_loop_step for why this
                                    // relocation is necessary, not just the MF refresh.
                                    psi.force_set_orthogonality_centre(A.id());
                                    CALL_AND_HANDLE(psi.set_orthogonality_centre(A[m].id()), "Failed to relocate the orthogonality centre into the newly active child.");
                                    CALL_AND_HANDLE(evd(op, A, h[m]), "Failed to refresh the environment tensor for the newly parent-bond-frozen child.");
                                    psi.set_highest_active_node(A[m].id());
                                }
                            }
                        }
                    }
                }
            }
            return subspace_expanded;
        }

        bool &validate_inputs() { return m_validate_inputs; }
        const bool &validate_inputs() const { return m_validate_inputs; }

    public:
        size_type nh_applications() const { return m_nh_evals; }

        bool &freeze_saturated_nodes() { return m_freeze_saturated_nodes; }
        const bool &freeze_saturated_nodes() const { return m_freeze_saturated_nodes; }

        linalg::residency::transfer_stats residency_stats() const { return residency_policy::stats(); }
        void reset_residency_stats() { residency_policy::reset_stats(); }

#ifdef CEREAL_LIBRARY_FOUND
    template <typename archive>
    void save(archive& ar) const
    {
#ifdef TRACE_LOG
        static constexpr std::string_view info{" saving"};
        static constexpr auto log_msg = join_v<class_info, info>;
        logging::trace(log_msg);
#endif
        CALL_AND_HANDLE(ar(cereal::base_class<update_type>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the update object.");
        CALL_AND_HANDLE(ar(cereal::base_class<subspace_type>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the subspace object.");
        CALL_AND_HANDLE(ar(cereal::base_class<set_freezing_base>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the set-freezing policy.");

        CALL_AND_HANDLE(ar(cereal::make_nvp("env", m_env)), "Failed to serialise sweeping algorithm.  Failed to serialise environment.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("env_evals", m_nh_evals)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of environment evaluations.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("envset", m_env_set)), "Failed to serialise sweeping algorithm.  Failed to serialise whether the environment has been set.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("opsum_nthreads", m_opsum_nthreads)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of threads for operator sums.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("setvar_nthreads", m_set_var_nthreads)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of threads for set variables.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("validate", m_validate_inputs)), "Failed to serialise sweeping algorithm.  Failed to serialise whether or not to validate inputs.");
        // kept for archive compatibility; policy lives on the state since Part 2a
        size_type gpu_threshold_dummy = 0;
        size_type gpu_return_threshold_dummy = 0;
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_threshold", gpu_threshold_dummy)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency device threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_return_threshold", gpu_return_threshold_dummy)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency return threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("ham", m_ham)), "Failed to serialise sweeping algorithm.  Failed to serialise the current Hamiltonian matrix.");
    }

    template <typename archive>
    void load(archive& ar)
    {
#ifdef TRACE_LOG
        static constexpr std::string_view info{" loading"};
        static constexpr auto log_msg = join_v<class_info, info>;
        logging::trace(log_msg);
#endif
        CALL_AND_HANDLE(ar(cereal::base_class<update_type>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the update object.");
        CALL_AND_HANDLE(ar(cereal::base_class<subspace_type>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the subspace object.");
        CALL_AND_HANDLE(ar(cereal::base_class<set_freezing_base>(this)), "Failed to serialise sweeping algorithm.  Error when serialising the set-freezing policy.");

        CALL_AND_HANDLE(ar(cereal::make_nvp("env", m_env)), "Failed to serialise sweeping algorithm.  Failed to serialise environment.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("env_evals", m_nh_evals)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of environment evaluations.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("envset", m_env_set)), "Failed to serialise sweeping algorithm.  Failed to serialise whether the environment has been set.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("opsum_nthreads", m_opsum_nthreads)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of threads for operator sums.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("setvar_nthreads", m_set_var_nthreads)), "Failed to serialise sweeping algorithm.  Failed to serialise the number of threads for set variables.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("validate", m_validate_inputs)), "Failed to serialise sweeping algorithm.  Failed to serialise whether or not to validate inputs.");
        // kept for archive compatibility; policy lives on the state since Part 2a
        size_type gpu_threshold_dummy = 0;
        size_type gpu_return_threshold_dummy = 0;
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_threshold", gpu_threshold_dummy)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency device threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_return_threshold", gpu_return_threshold_dummy)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency return threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("ham", m_ham)), "Failed to serialise sweeping algorithm.  Failed to serialise the current Hamiltonian matrix.");

        CALL_AND_HANDLE(configure_subspace_parallelism(), "Failed to configure subspace-expansion parallelism after deserialisation.");
        CALL_AND_HANDLE(configure_update_parallelism(), "Failed to configure update-engine parallelism after deserialisation.");
    }
#endif

    }; // class sweeping_algorithm

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SWEEPING_ALGORITHM_HPP_//
