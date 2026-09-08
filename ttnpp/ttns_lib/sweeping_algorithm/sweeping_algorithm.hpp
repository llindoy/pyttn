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

/* The key updating algorithms */
#include "update/energy_debug_update.hpp"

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


//functionality for profiling
#ifdef PYTTN_PROFILE_SWEEP
    public:
        //Profiling sweeping: compile with -DPYTTN_PROFILE_SWEEP :
        mutable double m_prof_env_time = 0.0;
        mutable double m_prof_update_time = 0.0;
        mutable double m_prof_orthog_time = 0.0;
        mutable double m_prof_bond_time = 0.0;
        mutable size_type m_prof_env_calls = 0;
        mutable size_type m_prof_update_calls = 0;
        mutable size_type m_prof_orthog_calls = 0;
        void profile_reset() const
        {
            m_prof_env_time = m_prof_update_time = m_prof_orthog_time = m_prof_bond_time = 0.0;
            m_prof_env_calls = m_prof_update_calls = m_prof_orthog_calls = 0;
        }
        double profile_env_time() const { return m_prof_env_time; }
        double profile_update_time() const { return m_prof_update_time; }
        double profile_orthog_time() const { return m_prof_orthog_time; }
        double profile_bond_time() const { return m_prof_bond_time; }
        size_type profile_env_calls() const { return m_prof_env_calls; }
        size_type profile_update_calls() const { return m_prof_update_calls; }
        size_type profile_orthog_calls() const { return m_prof_orthog_calls; }

    protected:
#endif

        // whether or not nodes where chi saturates the local hilbert space dimension should be saturated
        bool m_freeze_saturated_nodes = true;

        //parameters for heterogeneous algorithm execution
        size_type m_gpu_threshold = 0;
        size_type m_gpu_return_threshold = size_type(1) << 14;

        env_container_type m_ham;

        // the last generation of the ttn state this is compatible with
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

        template <typename U, typename State, typename Env, typename HNode, typename Op>
        static auto estimate_update(U *u, State &A, const Env &env, HNode &h, Op &op, size_type k, std::vector<real_type> &p, int) -> decltype(u->estimate_population_growth(A, env, h, op, k, p), size_type())
        { 
            return u->estimate_population_growth(A, env, h, op, k, p); 
        }
        template <typename U, typename State, typename Env, typename HNode, typename Op>
        static size_type estimate_update(U *, State &, const Env &, HNode &, Op &, size_type, std::vector<real_type> &, long) { return 0; }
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
            auto estimate = [this, &A, &op](size_type k, std::vector<real_type> &predicted) -> size_type
            {
                auto &centre_h = m_ham[A.orthogonality_centre()];
                return estimate_update(static_cast<update_type *>(this), A, m_env, centre_h, op, k, predicted, 0);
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

        static constexpr bool residency_backend()
        {
#ifdef PYTTN_BUILD_CUDA
            return std::is_same<backend, linalg::cuda_backend>::value;
#else
            return false;
#endif
        }

        using residency_policy = linalg::residency::policy<backend>;

        static size_type node_element_count(const ttn_type &A, size_type id)
        {
            const auto &data = A[id]();
            if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value)
            {
                size_type n = 0;
                for (const auto &d : data){n += d.size();}
                return n;
            }
            else{return data.size();}
        }

        static const void *node_probe_buffer(const ttn_type &A, size_type id)
        {
            const auto &data = A[id]();
            if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value){return (data.empty() ? nullptr : static_cast<const void *>(data[0].buffer()));}
            else{return static_cast<const void *>(data.buffer());}
        }

        static linalg::residency::side node_side(const ttn_type &A, size_type id){return residency_policy::effective_side(node_probe_buffer(A, id));}

        static const void *node_probe_buffer(const hnode &n)
        {
            const auto &data = n();
            if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value){return (data.empty() ? nullptr : static_cast<const void *>(data[0].buffer()));}
            else{return static_cast<const void *>(data.buffer());}
        }

        using side_scope = linalg::residency::current_side_scope<backend>;

        //whether the local update occurs on GPU or CPU
        linalg::residency::preference node_placement(const hnode &n) const
        {
            if constexpr (residency_backend())
            {
                if (m_gpu_threshold == 0){return linalg::residency::preference::none;}
                const void *buf = node_probe_buffer(n);
                
                linalg::residency::preference p = residency_policy::get_preference(buf);
                if (p == linalg::residency::preference::none || p == linalg::residency::preference::either)
                {
                    p = (residency_policy::effective_side(buf) == linalg::residency::side::host ? linalg::residency::preference::host : linalg::residency::preference::device);
                }
                return p;
            }
            else
            {
                (void)n;
                return linalg::residency::preference::none;
            }
        }


        mutable linalg::residency::preference m_node_side = linalg::residency::preference::none;

        // The lower edge of the hysteresis band, never above the upper one.
        size_type return_threshold() const { return (m_gpu_return_threshold < m_gpu_threshold ? m_gpu_return_threshold : m_gpu_threshold); }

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
                CALL_AND_HANDLE(apply_residency_policy(A), "Failed to apply the residency policy to the state.");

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
                    auto node_update = [this](hnode &_A, const environment_type &_env, env_node_type &_h, env_type &_op)
                    {
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        m_node_side = node_placement(_A);
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(static_cast<update_type *>(this)->update_site_tensor(_A, _env, _h, _op));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_update_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
                        ++m_prof_update_calls;
#endif
                    };
                    auto bond_update = [this, &A](bond_matrix_type &_r, const environment_type &_env, env_node_type &_h, env_type &_op)
                    {
                        const multiset_action_selection *selection = nullptr;
                        if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value)
                        {
                            selection = this->set_bond_selection().bound() ? &this->set_bond_selection() : A.active_selection();
                        }
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        // the bond leaving the node just updated, so it belongs
                        // on that node's side
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(update_bond_selection(static_cast<update_type *>(this), _r, _env, _h, _op, selection, 0));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_bond_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
#endif
                    };
                    auto subspace_down = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        {
                            m_node_side = node_placement(_a1);
                            side_scope _side(m_node_side);
                            CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_down(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        }
                        if (_expanded)
                        {
                            CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");
                        }
                        return _expanded;
                    };
                    auto subspace_up = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        {
                            m_node_side = node_placement(_a1);
                            side_scope _side(m_node_side);
                            CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_up(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        }
                        if (_expanded)
                        {
                            CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");
                        }
                        return _expanded;
                    };
                    auto env_down = [this](env_type &_op, hnode &_a1, env_node_type &_h)
                    {
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        m_node_side = node_placement(_a1);
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(this->m_env.update_env_down(_op, _a1, _h));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_env_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
                        ++m_prof_env_calls;
#endif
                    };
                    auto env_up = [this](env_type &_op, hnode &_a1, env_node_type &_h)
                    {
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        m_node_side = node_placement(_a1);
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(this->m_env.update_env_up(_op, _a1, _h));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_env_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
                        ++m_prof_env_calls;
#endif
                    };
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

            if (!A.is_orthogonalised())
            {
                A.orthogonalise();
            }

            if (A.generation() != m_last_synced_generation)
            {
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
                    side_scope _side(node_placement(a));
                    CALL_AND_HANDLE(m_env.update_env_up(op, a, hspf), "Failed to update the environment tensor.");
                }

                for (auto z : zip(A, m_ham))
                {
                    const auto &a = std::get<0>(z);
                    auto &hmf = std::get<1>(z);
                    if (!a.is_root())
                    {
                        side_scope _side(node_placement(a.parent()));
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

                    auto subspace_down = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        {
                            m_node_side = node_placement(_a1);
                            side_scope _side(m_node_side);
                            CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_down(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        }
                        if (_expanded)
                        {
                            CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");
                        }
                        return _expanded;
                    };
                    auto subspace_up = [this, &A](hnode &_a1, hnode &_a2, bond_matrix_type &_r, population_matrix_type &_s, env_node_type &_h, env_type &_op, environment_type &_env, linalg::random_engine<backend> &_rng) -> bool
                    {
                        bool _expanded = false;
                        {
                            m_node_side = node_placement(_a1);
                            side_scope _side(m_node_side);
                            CALL_AND_RETHROW(_expanded = static_cast<subspace_type *>(this)->subspace_expansion_up(_a1, _a2, _r, _s, _h, _op, _env, _rng));
                        }
                        if (_expanded)
                        {
                            CALL_AND_HANDLE(grow_to_fit(A), "Failed to grow the working buffers after a subspace expansion.");
                        }
                        return _expanded;
                    };
                    auto env_down = [this](env_type &_op, hnode &_a1, env_node_type &_h)
                    {
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        m_node_side = node_placement(_a1);
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(this->m_env.update_env_down(_op, _a1, _h));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_env_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
                        ++m_prof_env_calls;
#endif
                    };
                    auto env_up = [this](env_type &_op, hnode &_a1, env_node_type &_h)
                    {
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0 = std::chrono::high_resolution_clock::now();
#endif
                        m_node_side = node_placement(_a1);
                        side_scope _side(m_node_side);
                        CALL_AND_RETHROW(this->m_env.update_env_up(_op, _a1, _h));
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_env_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0).count();
                        ++m_prof_env_calls;
#endif
                    };

                    while (attempt_expansion)
                    {
                        bool subspace_expanded_f = false;
                        CALL_AND_HANDLE(
                            subspace_expanded_f = forward_loop_step(A, op, node_noop, r_noop, subspace_down, env_down, env_up),
                            "Failed to perform backward branch of expansion step.");

                        // now perform the backwards loop step but without any evolution of nodes.  Here we apply the subspace expansion in order to
                        // construct optimal unoccupied SPFs used for the first step of the evolution
                        bool subspace_expanded_b = false;
                        CALL_AND_HANDLE(
                            subspace_expanded_b = backward_loop_step(A, op, node_noop, r_noop, subspace_up, env_down, env_up),
                            "Failed to perform subspace expansion step.");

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
                    side_scope _side(node_placement(A[before]));
                    CALL_AND_HANDLE(m_env.update_env_down(op, A[before], m_ham[after]), "Failed to refresh the environment tensor while shifting to the frozen boundary.");
                }
                else
                {
                    side_scope _side(node_placement(A[before]));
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
                    side_scope _side(node_placement(a));
                    CALL_AND_HANDLE(m_env.update_env_up(op, a, hspf), "Failed to refresh the environment tensor for a frozen node.");
                }
            }
            for (auto z : zip(A, m_ham))
            {
                const auto &a = std::get<0>(z);
                auto &hmf = std::get<1>(z);
                // refresh MF for EVERY node whose parent is frozen
                if (!a.is_root() && is_node_frozen(a.parent()))
                {
                    side_scope _side(node_placement(a.parent()));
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


            CALL_AND_HANDLE(
                subspace_expanded_f = forward_loop_step(A, op, std::forward<NodeFunc>(nf), std::forward<RFunc>(rf), std::forward<SubspaceFuncDown>(sfd), std::forward<EnvFuncDown>(evd), std::forward<EnvFuncUp>(evu)),
                "Failed to perform a step of the tdvp_engine object.  Exception raised when performing the forward loop half step.");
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
                subspace_expanded_b = backward_loop_step(A, op, std::forward<NodeFunc>(nf), std::forward<RFunc>(rf), std::forward<SubspaceFuncUp>(sfu), std::forward<EnvFuncDown>(evd), std::forward<EnvFuncUp>(evu)),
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
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0_orthog = std::chrono::high_resolution_clock::now();
#endif
                        CALL_AND_HANDLE(A.decompose_down_and_apply_to_node(orthog, mode), "Failed to shift orthogonality down.");
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_orthog_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0_orthog).count();
                        ++m_prof_orthog_calls;
#endif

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
#ifdef PYTTN_PROFILE_SWEEP
                            auto _t0_orthog = std::chrono::high_resolution_clock::now();
#endif
                            CALL_AND_HANDLE(A.decompose_up_and_apply_to_node(orthog), "Failed to shift orthogonality down.");
#ifdef PYTTN_PROFILE_SWEEP
                            m_prof_orthog_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0_orthog).count();
                            ++m_prof_orthog_calls;
#endif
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
        template <typename NodeFunc, typename RFunc, typename SubspaceFunc, typename EnvFuncDown, typename EnvFuncUp>
        bool backward_loop_step(ttn_type &psi, env_type &op, NodeFunc &&nf, RFunc &&rf, SubspaceFunc &&sf, EnvFuncDown &&evd, EnvFuncUp &&evu)
        {
#ifdef TRACE_LOG
            static constexpr std::string_view info{" performing backward loop"};
            static constexpr auto log_msg = join_v<class_info, info>;
            logging::trace(log_msg);
#endif

            bool subspace_expanded = false;
            psi.euler_tour().reset_visits();

            auto &orthog = psi.orthogonality_engine();

            // traverse the tree in the reverse of the order specified by m_traversal
            for (size_type id : reverse(psi.euler_tour()))
            {
                // define aliases for all of the arguments at the current node
                auto &A = psi[id];
                auto &h = m_ham[id];

                size_type times_visited = psi.euler_tour().times_visited(id);
                psi.euler_tour().visit(id);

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
#ifdef PYTTN_PROFILE_SWEEP
                        auto _t0_orthog = std::chrono::high_resolution_clock::now();
#endif
                        CALL_AND_HANDLE(A.decompose_down_and_apply_to_node(orthog, mode), "Failed to shift orthogonality down.");
#ifdef PYTTN_PROFILE_SWEEP
                        m_prof_orthog_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0_orthog).count();
                        ++m_prof_orthog_calls;
#endif

                        CALL_AND_HANDLE(evd(op, A, h[mode]), "Failed to update the environment tensor.");
                    }
                }
                // on the final time accessing we need to apply the leaf to root decomposition to construct the new single particle functions at this node.
                else
                {
                    bool frozen = is_node_frozen(A);
                    if (!frozen)
                    {
                        // in the backwards loop we attempt to expand the bond dimension when moving up the tree  but
                        // never if the parent is frozen 
                        bool parent_frozen = !A.is_root() && is_node_frozen(A.parent());
                        if (!A.is_root() && !parent_frozen)
                        {
#ifdef PYTTN_PROFILE_SWEEP
                            auto _t0_orthog = std::chrono::high_resolution_clock::now();
#endif
                            CALL_AND_HANDLE(A.decompose_up_and_apply_to_node(orthog), "Failed to shift orthogonality down.");
#ifdef PYTTN_PROFILE_SWEEP
                            m_prof_orthog_time += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t0_orthog).count();
                            ++m_prof_orthog_calls;
#endif

                            bool seloc = false;
                            CALL_AND_HANDLE(seloc = sf(A, A.parent(), psi.active_bond_matrix(), psi.active_population_matrix(), h, op, m_env, psi.random_engine()), "Subspace expansion failed.");
                            if (seloc)
                            {
                                subspace_expanded = true;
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

        size_type gpu_threshold() const { return m_gpu_threshold; }
        void gpu_threshold(size_type v)
        {
            m_gpu_threshold = v;
            if (v != 0 && m_gpu_return_threshold > v)
            {
                m_gpu_return_threshold = v;
            }
        }

        size_type gpu_return_threshold() const { return m_gpu_return_threshold; }
        void gpu_return_threshold(size_type v)
        {
            ASSERT(m_gpu_threshold == 0 || v <= m_gpu_threshold, "Failed to set the residency return threshold.  It must not exceed the device threshold.");
            m_gpu_return_threshold = v;
        }

        // Whether the policy is off, in which case a step is bit-for-bit the
        // device only step it was before the policy existed.
        bool gpu_only() const { return m_gpu_threshold == 0; }

        /*
         * Place every node of A on the side its size calls for.
         */
        void apply_residency_policy(const ttn_type &A)
        {
            if constexpr (residency_backend())
            {
                // if device only we just skip
                if (m_gpu_threshold == 0){return;}
                const size_type lower = return_threshold();
                for (size_type id = 0; id < A.size(); ++id)
                {
                    const size_type n = node_element_count(A, id);
                    linalg::residency::preference p = linalg::residency::preference::none;
                    if (n >= m_gpu_threshold){p = linalg::residency::preference::device;}
                    else if (n < lower){p = linalg::residency::preference::host;}
                    else{continue;}

                    const auto &data = A[id]();
                    if constexpr (std::is_same<ttn_type, ms_ttn<T, backend>>::value)
                    {
                        for (const auto &d : data){CALL_AND_RETHROW(residency_policy::set_preference(static_cast<const void *>(d.buffer()), p));}
                    }
                    else{CALL_AND_RETHROW(residency_policy::set_preference(static_cast<const void *>(data.buffer()), p));}
                }
            }
            else{(void)A;}
        }

        // The number of nodes that would be on the device
        size_type device_resident_nodes(const ttn_type &A) const
        {
            if constexpr (residency_backend())
            {
                size_type count = 0;
                for (size_type id = 0; id < A.size(); ++id){if (node_side(A, id) == linalg::residency::side::device){++count;}}
                return count;
            }
            else
            {
                (void)A;
                return 0;
            }
        }

        // The number of parent/child bonds whose two ends are currently on
        // different sides - the edges across which a sweep has to move data.
        size_type number_boundary_edges(const ttn_type &A) const
        {
            if constexpr (residency_backend())
            {
                size_type count = 0;
                for (size_type id = 1; id < A.size(); ++id)
                {
                    const size_type parent = A[id].parent().id();
                    if (node_side(A, id) != node_side(A, parent)){++count;}
                }
                return count;
            }
            else
            {
                (void)A;
                return 0;
            }
        }
        linalg::residency::preference node_preference(const ttn_type &A, size_type id) const
        {
            if constexpr (residency_backend()){return residency_policy::get_preference(node_probe_buffer(A, id));}
            else
            {
                (void)A;
                (void)id;
                return linalg::residency::preference::none;
            }
        }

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
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_threshold", m_gpu_threshold)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency device threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_return_threshold", m_gpu_return_threshold)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency return threshold.");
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
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_threshold", m_gpu_threshold)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency device threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("gpu_return_threshold", m_gpu_return_threshold)), "Failed to serialise sweeping algorithm.  Failed to serialise the residency return threshold.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("ham", m_ham)), "Failed to serialise sweeping algorithm.  Failed to serialise the current Hamiltonian matrix.");

        CALL_AND_HANDLE(configure_subspace_parallelism(), "Failed to configure subspace-expansion parallelism after deserialisation.");
        CALL_AND_HANDLE(configure_update_parallelism(), "Failed to configure update-engine parallelism after deserialisation.");
    }
#endif

    }; // class sweeping_algorithm

    template <typename T, typename backend>
    using one_site_debug = sweeping_algorithm<T, backend, ttn, energy_debug_engine, sop_environment, single_site>;

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SWEEPING_ALGORITHM_HPP_//
