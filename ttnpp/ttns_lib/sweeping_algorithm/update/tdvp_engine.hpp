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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_ENGINE_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_ENGINE_HPP_

#include <common/omp.hpp>
#include <string_view>
#include <utils/iterative_linear_algebra/expmv.hpp>
#include <utils/iterative_linear_algebra/node_order_estimate.hpp>

#include "../../core/capacity_basis.hpp"
#include "simple_update_parameter_list.hpp"
#include "update_buffer.hpp"

namespace ttns
{
    // implementation of the tdvp update for a standard ttn type
    template <typename T, typename backend>
    class tdvp_engine<T, backend, ttn, sop_environment>
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using environment_type = sop_environment<T, backend, ttn>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_data_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;

        using ttn_type = ttn<T, backend>;
        using hnode = typename ttn_type::node_type;
        using mat_type = linalg::matrix<T, backend>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using buffer_type = typename environment_type::buffer_type;
        using expmv_type = utils::expmv<T, backend, true>;

        using parameter_list = simple_update_parameter_list;

        static constexpr std::string_view class_info{"tdvp:"};
    protected:
        // the krylov subspace engine
        expmv_type m_expmv;
        utils::node_order_estimate m_order_est;
        utils::node_order_estimate m_bond_order_est;

        real_type m_dt;
        real_type m_t;
        T m_coeff;

        bool m_use_time_dependent_hamiltonian = true;
        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

    public:
        tdvp_engine() : m_dt(0), m_t(0), m_coeff(1) {}
        tdvp_engine(const ttn_type &A, size_type krylov_dim = 12, size_type ndt = 1) : m_dt(0), m_t(0), m_coeff(1)
        {
            CALL_AND_HANDLE(initialise(A, krylov_dim, ndt), "Failed to construct tdvp_engine.");
        }
        tdvp_engine(const tdvp_engine &o) = default;
        tdvp_engine(tdvp_engine &&o) = default;

        tdvp_engine &operator=(const tdvp_engine &o) = default;
        tdvp_engine &operator=(tdvp_engine &&o) = default;

        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ttn_type &A, size_type krylov_dim = 16, size_type ndt = 1)
        {
#ifdef TRACE_LOG
            logging::trace("initialising tdvp engine.");
#endif
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the projector_splitting_intgrator.");

                size_type maxcapacity = 0;
                size_type maxid = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity){maxcapacity = capacity;}
                    if (a.id() >= maxid){maxid = a.id() + 1;}
                }
                CALL_AND_HANDLE(m_expmv.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_expmv.nsteps() = ndt;
                m_order_est.resize(maxid);
                m_bond_order_est.resize(maxid);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the projector_spliting_engine object.");
            }
        }

        void initialise(const ttn_type &A, const parameter_list &o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }
        void initialise(const ttn_type &A, parameter_list &&o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }

        void grow_to_fit(const capacity_summary &s)
        {
            if (s.buffer_maxcapacity <= m_reserved_capacity)
            {
                return;
            }
            m_reserved_capacity = s.buffer_maxcapacity;
            CALL_AND_HANDLE(m_expmv.resize(m_expmv.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing tdvp engine.");
#endif
            try
            {
                CALL_AND_HANDLE(m_expmv.clear(), "Failed to clear the krylov subspace engine.");
                m_reserved_capacity = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        void advance_half_step() { m_t += m_dt / real_type(2.0); }

        T &coefficient() { return m_coeff; }
        const T &coefficient() const { return m_coeff; }

        real_type &t() { return m_t; }
        const real_type &t() const { return m_t; }

        real_type &dt() { return m_dt; }
        const real_type &dt() const { return m_dt; }

        real_type &expmv_tol() { return m_expmv.error_tolerance(); }
        const real_type &expmv_tol() const { return m_expmv.error_tolerance(); }

        size_t &krylov_steps() { return m_expmv.nsteps(); }
        const size_t &krylov_steps() const { return m_expmv.nsteps(); }

        const expmv_type &expmv() const { return m_expmv; }
        expmv_type &expmv() { return m_expmv; }

        const bool &use_time_dependent_hamiltonian() const { return m_use_time_dependent_hamiltonian; }
        bool &use_time_dependent_hamiltonian() { return m_use_time_dependent_hamiltonian; }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp site update.");
#endif
            try
            {
                if (!A.is_leaf())
                {
                    env.ceb.set_pointer(&(A()));
                    size_type order_used, dtsteps_used;
                    size_type guess = m_order_est.guess(h.id(), size_type(2));
                    size_type result;
                    CALL_AND_HANDLE(result = m_expmv(A().as_matrix(), m_dt / real_type(2.0), m_coeff, guess, order_used, dtsteps_used, env.ceb, h, op, env.buffer()), "Failed to evolve the branch coefficient matrix.");
                    m_order_est.observe(h.id(), order_used);
                    env.ceb.unset_pointer();
                    return result;
                }
                else
                {
                    // if we are at a leaf node we update its child operators.  This is simply done by calling the update yunction
                    CALL_AND_HANDLE(op.update(A.leaf_index(), m_t, m_dt / real_type(2.0)), "Failed to update primitive Hamiltonian object.");
                    size_type order_used, dtsteps_used;
                    size_type guess = m_order_est.guess(h.id(), size_type(2));
                    size_type result;
                    CALL_AND_HANDLE(result = m_expmv(A().as_matrix(), m_dt / real_type(2.0), m_coeff, guess, order_used, dtsteps_used, env.cel, h, op, env.buffer()), "Failed to evolve the leaf coefficient matrix.");
                    m_order_est.observe(h.id(), order_used);
                    return result;
                }
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("Failed to update node tensor.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to update node tensor.");
            }
        }

        void update_bond_tensor(bond_matrix_type &r, const environment_type &env, env_node_type &h, env_type &op, const multiset_action_selection * = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp bond tensor update.");
#endif
            try
            {
                size_type order_used, dtsteps_used;
                size_type guess = m_bond_order_est.guess(h.id(), size_type(2));
                CALL_AND_HANDLE(m_expmv(r, -m_dt / real_type(2.0), m_coeff, guess, order_used, dtsteps_used, env.fha, h, op, env.buffer()), "Failed to time evolve the r matrix backwards in time.");
                m_bond_order_est.observe(h.id(), order_used);
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("Failed to update R tensor.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to update R tensor.");
            }
        }

        void advance_hamiltonian(ttn_type &A, environment_type &env, env_container_type &h, env_type &op)
        {
            if (m_use_time_dependent_hamiltonian && op.is_time_dependent())
            {
#ifdef TRACE_LOG
                logging::trace("updating hamiltonian for tdvp engine.");
#endif
                op.update_coefficients(m_t + (m_dt / 4.0));
                if (op.has_time_dependent_operators())
                {
            
                    size_type centre = A.highest_unfrozen_node_id();
                    for (auto z : common::rzip(A, h))
                    {
                        const auto &a = std::get<0>(z);
                        auto &hspf = std::get<1>(z);
                        if (a.id() == centre){continue;}
                        CALL_AND_HANDLE(env.update_env_up(op, a, hspf, true), "Failed to update the environment tensor.");
                    }
                }
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving tdvp engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("expmv", m_expmv)), "Failed to serialise tdvp engine.  Failed to serialise expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("t", m_t)), "Failed to serialise tdvp engine.  Failed to serialise current time.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dt", m_dt)), "Failed to serialise tdvp engine.  Failed to serialise timestep.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("coeff", m_coeff)), "Failed to serialise tdvp engine.  Failed to serialise coeff.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("td", m_use_time_dependent_hamiltonian)), "Failed to serialise tdvp engine.  Failed to serialise use time-dependent Hamiltonian.");
        }

        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading tdvp engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("expmv", m_expmv)), "Failed to serialise tdvp engine.  Failed to serialise expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("t", m_t)), "Failed to serialise tdvp engine.  Failed to serialise current time.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dt", m_dt)), "Failed to serialise tdvp engine.  Failed to serialise timestep.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("coeff", m_coeff)), "Failed to serialise tdvp engine.  Failed to serialise coeff.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("td", m_use_time_dependent_hamiltonian)), "Failed to serialise tdvp engine.  Failed to serialise use time-dependent Hamiltonian.");
        }
#endif
    }; // class tdvp_engine

    // implementation of the tdvp update for a multiset ttn type
    template <typename T, typename backend>
    class tdvp_engine<T, backend, ms_ttn, sop_environment>
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using environment_type = sop_environment<T, backend, ms_ttn>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_data_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;

        using ttn_type = ms_ttn<T, backend>;
        using hnode = typename ttn_type::node_type;
        using mat_type = linalg::matrix<T, backend>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using buffer_type = typename environment_type::buffer_type;
        using expmv_type = utils::expmv<T, backend, true>;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"tdvp:"};

    protected:
        // the krylov subspace engine
        expmv_type m_expmv;
        utils::node_order_estimate m_order_est;
        utils::node_order_estimate m_bond_order_est;

        real_type m_dt;
        real_type m_t;
        T m_coeff;

        bool m_use_time_dependent_hamiltonian = true;

        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

        multiset_update_buffer<T, backend> mbuf;
        linalg::vector<T, backend> m_est_q, m_est_next, m_estimate, m_est_term;
        
    public:
        tdvp_engine() : m_dt(0), m_t(0), m_coeff(1) {}
        tdvp_engine(const ttn_type &A, size_type krylov_dim = 12, size_type ndt = 1) : m_dt(0), m_t(0), m_coeff(1)
        {
            CALL_AND_HANDLE(initialise(A, krylov_dim, ndt), "Failed to construct tdvp_engine.");
        }
        tdvp_engine(const tdvp_engine &o) = default;
        tdvp_engine(tdvp_engine &&o) = default;

        tdvp_engine &operator=(const tdvp_engine &o) = default;
        tdvp_engine &operator=(tdvp_engine &&o) = default;

        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ttn_type &A, size_type krylov_dim = 16, size_type ndt = 1)
        {
#ifdef TRACE_LOG
            logging::trace("initialising tdvp engine.");
#endif
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the projector_splitting_intgrator.");

                size_type maxcapacity = 0;
                size_type maxid = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity){maxcapacity = capacity;}
                    if (a.id() >= maxid){maxid = a.id() + 1;}
                }
                CALL_AND_HANDLE(m_expmv.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_expmv.nsteps() = ndt;
                m_order_est.resize(maxid);
                m_bond_order_est.resize(maxid);
                CALL_AND_RETHROW(mbuf.initialise(A, m_sizing_full));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the projector_spliting_engine object.");
            }
        }

        void initialise(const ttn_type &A, const parameter_list &o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }
        void initialise(const ttn_type &A, parameter_list &&o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }

        // Optional grow_to_fit hook (see sweeping_algorithm::forward_grow_to_fit).
        void grow_to_fit(const capacity_summary &s)
        {
            if (s.buffer_maxcapacity > m_reserved_capacity)
            {
                m_reserved_capacity = s.buffer_maxcapacity;
                CALL_AND_HANDLE(m_expmv.resize(m_expmv.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
            }
            CALL_AND_HANDLE(mbuf.grow_to_fit(s), "Failed to grow the multiset update buffer to fit the state.");
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing tdvp engine.");
#endif
            try
            {
                CALL_AND_RETHROW(mbuf.clear());
                CALL_AND_HANDLE(m_expmv.clear(), "Failed to clear the krylov subspace engine.");
                m_reserved_capacity = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        void advance_half_step() { m_t += m_dt / real_type(2.0); }

        T &coefficient() { return m_coeff; }
        const T &coefficient() const { return m_coeff; }

        real_type &t() { return m_t; }
        const real_type &t() const { return m_t; }

        real_type &dt() { return m_dt; }
        const real_type &dt() const { return m_dt; }

        real_type &expmv_tol() { return m_expmv.error_tolerance(); }
        const real_type &expmv_tol() const { return m_expmv.error_tolerance(); }

        size_t &krylov_steps() { return m_expmv.nsteps(); }
        const size_t &krylov_steps() const { return m_expmv.nsteps(); }

        const expmv_type &expmv() const { return m_expmv; }
        expmv_type &expmv() { return m_expmv; }

        // The flat multiset expmv orthogonalises on one thread between the set-parallel operator
        // applications; hand it the set-parallel worker count so those passes are chunked too.
        void set_krylov_nthreads(size_type n) { m_expmv.set_nthreads(n); }

        const bool &use_time_dependent_hamiltonian() const { return m_use_time_dependent_hamiltonian; }
        bool &use_time_dependent_hamiltonian() { return m_use_time_dependent_hamiltonian; }

        // The weight each set would have after one step, from `actions` terms of the Taylor series of the step applied to the
        // orthogonality centre, which is read in place.  With max_actions above actions the order is adaptive: terms are added, up
        // to max_actions, until the newest one puts no more than `tolerance` into any of the candidate sets.  A set k couplings away
        // from the populated ones is first reached by term k, so a fixed order is blind beyond that many couplings.
        size_type estimate_population_growth(ttn_type &A, const environment_type &env, env_node_type &h, env_type &op, size_type actions, std::vector<real_type> &predicted,
                                             size_type max_actions = 0, const multiset_action_selection::mask_type &candidates = {}, real_type tolerance = real_type(0))
        {
            predicted.clear();
            if (actions == 0 || !A.has_orthogonality_centre()) return 0;
            auto &centre = A[A.orthogonality_centre()];
            const auto q0 = centre().flat();
            const auto &layout = centre().layout();
            m_est_q = q0;
            m_estimate = q0;
            if (m_est_next.size() != q0.size()) m_est_next.resize(q0.size());
            size_type executed = 0;
            const auto set_weight = [&layout](const auto &v, size_type alpha)
            {
                const auto &block = layout[alpha];
                const linalg::reinterpreted_tensor<const T, 1, backend> part(block.size, false, v.buffer() + block.offset, block.size);
                return std::real(linalg::dot_product(linalg::conj(part), part));
            };
            const auto run = [&](const auto &action)
            {
                try
                {
                    action.set_pointer(&(centre()));
                    for (size_type j = 1; j <= std::max(actions, max_actions); ++j)
                    {
                        action(m_est_q, h, op, env.buffer(), m_est_next);
                        const real_type nrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_est_next), m_est_next)));
                        if (!std::isfinite(nrm)) break;
                        m_est_term = m_est_next;
                        T factor = T(1);
                        for (size_type p = 1; p <= j; ++p) factor *= (m_coeff * m_dt) / static_cast<real_type>(p);
                        m_est_term *= factor;
                        m_estimate += m_est_term;
                        m_est_q = m_est_next;
                        ++executed;
                        if (j >= actions && j < max_actions)
                        {
                            bool converged = true;
                            for (size_type alpha = 0; alpha < candidates.size() && converged; ++alpha)
                            {
                                converged = !candidates[alpha] || set_weight(m_est_term, alpha) <= tolerance;
                            }
                            if (converged){break;}
                        }
                    }
                    action.unset_pointer();

                    // the weights are accumulated set by set: they decide which sets are frozen
                    predicted.resize(layout.nset(), real_type(0));
                    for (size_type alpha = 0; alpha < layout.nset(); ++alpha)
                    {
                        predicted[alpha] = set_weight(m_estimate, alpha);
                        if (!std::isfinite(predicted[alpha]) || predicted[alpha] < real_type(0)) { predicted.clear(); return; }
                    }
                }
                // a numerical failure of the estimate leaves no prediction; any other failure of the action is an error
                catch (const common::invalid_value &)
                {
                    action.unset_pointer();
                    predicted.clear();
                }
                catch (...)
                {
                    action.unset_pointer();
                    throw;
                }
            };
            if (centre.is_leaf()){run(env.cel);} else{run(env.ceb);}
            return executed;
        }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp site update.");
#endif
            try
            {
                if (!A.is_leaf()){return evolve_site_tensor(A, env.ceb, env, h, op);}
                // if we are at a leaf node we update its child operators.  This is simply done by calling the update yunction
                CALL_AND_HANDLE(op.update(A.leaf_index(), m_t, m_dt / real_type(2.0)), "Failed to update primitive Hamiltonian object.");
                return evolve_site_tensor(A, env.cel, env, h, op);
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("Failed to update node tensor.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to update node tensor.");
            }
        }

    protected:
        // With every set updated the solver runs in place on the node's buffer; under a selection that leaves sets out, on a vector
        // of the updated sets, which is written back afterwards.
        template <typename action_type>
        size_type evolve_site_tensor(hnode &A, const action_type &action, const environment_type &env, env_node_type &h, env_type &op)
        {
            const auto *selection = A().active_selection();
            auto x = A().flat();
            action.set_pointer(&(A()));
            size_type nevals = 0, order_used, dtsteps_used;
            const size_type guess = m_order_est.guess(h.id(), size_type(2));
            const auto evolve = [&](auto &v){CALL_AND_HANDLE(nevals = m_expmv(v, m_dt / real_type(2.0), m_coeff, guess, order_used, dtsteps_used, action, h, op, env.buffer()), "Failed to evolve the coefficient matrix.");};
            if (selection == nullptr || selection->all_active()){evolve(x);}
            else
            {
                action.bind_selection(*selection, x, h, op, env.buffer());
                auto &y = mbuf.gather(A(), selection, true, action.has_source() ? 1 : 0);
                if (action.has_source()){action.scale_source(x, y);}
                evolve(y);
                mbuf.scatter(A(), selection, true);
            }
            m_order_est.observe(h.id(), order_used);
            action.unset_pointer();
            return nevals;
        }

    public:
        void update_bond_tensor(bond_matrix_type &r, const environment_type &env, env_node_type &h, env_type &op, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp bond tensor update.");
#endif
            try
            {
                auto &x = mbuf.gather(r, selection);

                env.fha.set_pointer(&(r));
                if (selection) env.fha.bind_selection(*selection);
                size_type order_used, dtsteps_used;
                size_type guess = m_bond_order_est.guess(h.id(), size_type(2));
                CALL_AND_HANDLE(m_expmv(x, -m_dt / real_type(2.0), m_coeff, guess, order_used, dtsteps_used, env.fha, h, op, env.buffer()), "Failed to time evolve the r matrix backwards in time.");
                m_bond_order_est.observe(h.id(), order_used);
                env.fha.unset_pointer();
                mbuf.scatter(r, selection);
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("Failed to update R tensor.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to update R tensor.");
            }
        }

        void advance_hamiltonian(ttn_type &A, environment_type &env, env_container_type &h, env_type &op)
        {
            if (m_use_time_dependent_hamiltonian && op.is_time_dependent())
            {
#ifdef TRACE_LOG
            logging::trace("updating time dependent hamiltonian.");
#endif
                op.update_coefficients(m_t + (m_dt / 4.0));

                if (op.has_time_dependent_operators())
                {
                    size_type centre = A.highest_unfrozen_node_id();
                    for (auto z : common::rzip(A, h))
                    {
                        const auto &a = std::get<0>(z);
                        auto &hspf = std::get<1>(z);
                        if (a.id() == centre){continue;}
                        CALL_AND_HANDLE(env.update_env_up(op, a, hspf, true), "Failed to update the environment tensor.");
                    }
                }
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving tdvp engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("expmv", m_expmv)), "Failed to serialise tdvp engine.  Failed to serialise expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("t", m_t)), "Failed to serialise tdvp engine.  Failed to serialise current time.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dt", m_dt)), "Failed to serialise tdvp engine.  Failed to serialise timestep.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("coeff", m_coeff)), "Failed to serialise tdvp engine.  Failed to serialise coeff.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("td", m_use_time_dependent_hamiltonian)), "Failed to serialise tdvp engine.  Failed to serialise use time-dependent Hamiltonian.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise tdvp engine.  Failed to serialise buffer.");
        }
        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading tdvp engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("expmv", m_expmv)), "Failed to serialise tdvp engine.  Failed to serialise expmv.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("t", m_t)), "Failed to serialise tdvp engine.  Failed to serialise current time.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dt", m_dt)), "Failed to serialise tdvp engine.  Failed to serialise timestep.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("coeff", m_coeff)), "Failed to serialise tdvp engine.  Failed to serialise coeff.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("td", m_use_time_dependent_hamiltonian)), "Failed to serialise tdvp engine.  Failed to serialise use time-dependent Hamiltonian.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise tdvp engine.  Failed to serialise buffer.");

        }
#endif

    }; // class tdvp_engine

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_TDVP_ENGINE_HPP_
