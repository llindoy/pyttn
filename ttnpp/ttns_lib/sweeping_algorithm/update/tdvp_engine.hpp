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

#include <cstdlib>
#ifdef PYTTN_PROFILE_SWEEP
#include <chrono>
#endif
#include <iostream>
#include <common/omp.hpp>
#include <string_view>
#include <utils/iterative_linear_algebra/expmv.hpp>

#include "../../core/capacity_basis.hpp"
#include "simple_update_parameter_list.hpp"

namespace ttns
{
// EXPMVDIAG: per-local-update Arnoldi cost.  expmv reports the Krylov dimension
// it actually needed (current_order()) and the call returns the matrix-vector
// evaluation count, so one line per local solve gives the iteration count AND
// the local problem size -- which is what distinguishes "more updates" from
// "harder updates".  Enabled only when PYTTN_EXPMVDIAG is set.  Diagnostic
// only: no behaviour change.  Free function so both engine classes can use it.
inline bool expmvdiag_enabled()
{
    static const bool on = (std::getenv("PYTTN_EXPMVDIAG") != nullptr);
    return on;
}

inline void expmvdiag_emit(const char *where, std::size_t order,
                           std::size_t nev, std::size_t dim)
{
    if (!expmvdiag_enabled()) { return; }
    std::cout << "EXPMV " << where << " order=" << order
              << " nevals=" << nev << " dim=" << dim << std::endl;
}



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
        // adaptive variant: variable order up to krylov_dim AND adaptive
        // sub-stepping so the error_tolerance (expmv_tol) is actually
        // enforced.  The fixed-substep variant (adaptive=false) proceeds
        // with whatever error the capped order gives, which sprays
        // population into near-vacuum sets of a multiset state whenever
        // ||H_eff*dt|| exceeds what the order cap resolves.
        using expmv_type = utils::expmv<T, backend, true>;

        using parameter_list = simple_update_parameter_list;

        static constexpr std::string_view class_info{"tdvp:"};
    protected:
        // the krylov subspace engine
        expmv_type m_expmv;

        real_type m_dt;
        real_type m_t;
        T m_coeff;

        bool m_use_time_dependent_hamiltonian = true;

        // The sizing basis this engine's krylov buffer was last built from (see
        // core/capacity_basis.hpp) - pushed here from sweeping_algorithm before
        // initialise() runs.  NOT serialised: like sop_environment::m_sizing_full,
        // it describes how a fresh build sizes buffers, not archived state.
        bool m_sizing_full = true;
        // The capacity m_expmv is currently reserved for, so grow_to_fit can tell
        // whether it actually needs to do anything.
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

        // See sop_environment::set_sizing_full: consulted the next time initialise()
        // builds this engine's buffer, and by grow_to_fit's caller thereafter.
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
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }
                CALL_AND_HANDLE(m_expmv.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_expmv.nsteps() = ndt;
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
        // Grow-only: a no-op whenever the state has not outgrown what m_expmv was
        // last sized for, which is always true in the default allocate_full mode.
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
                    CALL_AND_HANDLE(
                        return m_expmv(A().as_matrix(), m_dt / real_type(2.0), m_coeff, env.ceb, h, op, env.buffer()),
                               "Failed to evolve the branch coefficient matrix.");
                    env.ceb.unset_pointer();
                }
                else
                {
                    // if we are at a leaf node we update its child operators.  This is simply done by calling the update yunction
                    CALL_AND_HANDLE(op.update(A.leaf_index(), m_t, m_dt / real_type(2.0)), "Failed to update primitive Hamiltonian object.");
                    CALL_AND_HANDLE(
                        return m_expmv(A().as_matrix(), m_dt / real_type(2.0), m_coeff, env.cel, h, op, env.buffer()),
                               "Failed to evolve the leaf coefficient matrix.");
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
                CALL_AND_HANDLE(m_expmv(r, -m_dt / real_type(2.0), m_coeff, env.fha, h, op, env.buffer()), "Failed to time evolve the r matrix backwards in time.");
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
                        if (a.id() == centre)
                        {
                            continue;
                        }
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
        // adaptive variant: variable order up to krylov_dim AND adaptive
        // sub-stepping so the error_tolerance (expmv_tol) is actually
        // enforced.  The fixed-substep variant (adaptive=false) proceeds
        // with whatever error the capped order gives, which sprays
        // population into near-vacuum sets of a multiset state whenever
        // ||H_eff*dt|| exceeds what the order cap resolves.
        using expmv_type = utils::expmv<T, backend, true>;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"tdvp:"};

    protected:
        // the krylov subspace engine
        expmv_type m_expmv;

        real_type m_dt;
        real_type m_t;
        T m_coeff;

        bool m_use_time_dependent_hamiltonian = true;

        // See the single-set specialisation above for both of these.
        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

        multiset_update_buffer<T, backend> mbuf;
        linalg::vector<T, backend> m_est_q0, m_est_q, m_est_next, m_estimate, m_est_term, m_est_block;
        multiset_flat_layout m_est_layout;
        size_type m_est_layout_centre = 0;
        bool m_est_layout_valid = false;
        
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
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }
                CALL_AND_HANDLE(m_expmv.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_expmv.nsteps() = ndt;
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
                m_est_layout = multiset_flat_layout{};
                m_est_layout_valid = false;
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

        size_type estimate_population_growth(ttn_type &A, const environment_type &env, env_node_type &h, env_type &op, size_type actions, std::vector<real_type> &predicted)
        {
            predicted.clear();
            if (actions == 0 || !A.has_orthogonality_centre()) return 0;
            auto &centre = A[A.orthogonality_centre()];
            bool layout_matches = m_est_layout_valid && m_est_layout_centre == A.orthogonality_centre() &&
                                  m_est_layout.blocks.size() == centre().size();
            if (layout_matches)
            {
                for (size_type alpha = 0; alpha < centre().size(); ++alpha)
                {
                    const auto &block = m_est_layout.blocks[alpha];
                    if (block.size != centre()[alpha].size() ||
                        block.shape[0] != centre()[alpha].size(0) ||
                        block.shape[1] != centre()[alpha].size(1))
                    {
                        layout_matches = false;
                        break;
                    }
                }
            }
            if (!layout_matches)
            {
                m_est_layout = multiset_flat_layout{};
                m_est_layout.blocks.resize(centre().size());
                size_type offset = 0;
                for (size_type alpha = 0; alpha < centre().size(); ++alpha)
                {
                    m_est_layout.blocks[alpha].global_set_id = alpha;
                    m_est_layout.blocks[alpha].offset = offset;
                    m_est_layout.blocks[alpha].size = centre()[alpha].size();
                    m_est_layout.blocks[alpha].shape = {centre()[alpha].size(0), centre()[alpha].size(1)};
                    offset += m_est_layout.blocks[alpha].size;
                }
                m_est_layout.total_size = offset;
                m_est_layout.validate();
                m_est_layout_centre = A.orthogonality_centre();
                m_est_layout_valid = true;
            }
            const auto &layout = m_est_layout;
            const size_type offset = layout.total_size;

            ttn_type::flatten(centre(), m_est_q0);
            m_est_q = m_est_q0;
            m_estimate = m_est_q0;
            if (m_est_next.size() != offset) m_est_next.resize(offset);
            if (m_est_term.size() != offset) m_est_term.resize(offset);
            size_type executed = 0;
            try
            {
                if (!centre.is_leaf())
                {
                    env.ceb.set_pointer(&(centre()));
                    for (size_type j = 1; j <= actions; ++j)
                    {
                        env.ceb(m_est_q, h, op, env.buffer(), m_est_next);
                        const real_type nrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_est_next), m_est_next)));
                        if (!std::isfinite(nrm)) break;
                        m_est_term = m_est_next;
                        T factor = T(1);
                        for (size_type p = 1; p <= j; ++p) factor *= (m_coeff * m_dt) / static_cast<real_type>(p);
                        m_est_term *= factor;
                        m_estimate += m_est_term;
                        m_est_q = m_est_next;
                        ++executed;
                    }
                    env.ceb.unset_pointer();
                }
                else
                {
                    env.cel.set_pointer(&(centre()));
                    for (size_type j = 1; j <= actions; ++j)
                    {
                        env.cel(m_est_q, h, op, env.buffer(), m_est_next);
                        const real_type nrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_est_next), m_est_next)));
                        if (!std::isfinite(nrm)) break;
                        m_est_term = m_est_next;
                        T factor = T(1);
                        for (size_type p = 1; p <= j; ++p) factor *= (m_coeff * m_dt) / static_cast<real_type>(p);
                        m_est_term *= factor;
                        m_estimate += m_est_term;
                        m_est_q = m_est_next;
                        ++executed;
                    }
                    env.cel.unset_pointer();
                }

                predicted.resize(layout.nset(), real_type(0));
                for (size_type alpha = 0; alpha < layout.nset(); ++alpha)
                {
                    const auto &block = layout[alpha];
                    if (m_est_block.size() != block.size) m_est_block.resize(block.size);
                    linalg::backend_algebra<backend>::copy(m_estimate.buffer() + block.offset, block.size, m_est_block.buffer());
                    predicted[alpha] = std::real(linalg::dot_product(linalg::conj(m_est_block), m_est_block));
                    if (!std::isfinite(predicted[alpha]) || predicted[alpha] < real_type(0)) { predicted.clear(); return executed; }
                }
            }
            catch (...)
            {
                if (centre.is_leaf()) env.cel.unset_pointer(); else env.ceb.unset_pointer();
                predicted.clear();
            }
            return executed;
        }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp site update.");
#endif
            try
            {
                size_type nevals = 0;
#ifdef PYTTN_PROFILE_SWEEP
                auto _t_setup = std::chrono::high_resolution_clock::now();
#endif
                mbuf.setup(A());
#ifdef PYTTN_PROFILE_SWEEP
                linalg::arnoldi_profile::get().setup_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_setup).count();
#endif

                const auto *selection = A().empty() ? nullptr : A()[0].active_selection();
                if (!A.is_leaf())
                {
                    env.ceb.set_pointer(&(A()));
                    if (selection) env.ceb.bind_selection(*selection);
                    CALL_AND_HANDLE(
                        nevals += m_expmv(mbuf.A(), m_dt / real_type(2.0), m_coeff, env.ceb, h, op, env.buffer()),
                        "Failed to evolve the branch coefficient matrix.");
                    expmvdiag_emit("branch", m_expmv.current_order(), nevals, mbuf.A().size());
                    env.ceb.unset_pointer();
                }
                else
                {
                    // if we are at a leaf node we update its child operators.  This is simply done by calling the update yunction
                    CALL_AND_HANDLE(op.update(A.leaf_index(), m_t, m_dt / real_type(2.0)), "Failed to update primitive Hamiltonian object.");

                    env.cel.set_pointer(&(A()));
                    if (selection) env.cel.bind_selection(*selection);
                    CALL_AND_HANDLE(nevals += m_expmv(mbuf.A(), m_dt / real_type(2.0), m_coeff, env.cel, h, op, env.buffer()),
                        "Failed to evolve the leaf coefficient matrix.");
                    expmvdiag_emit("leaf", m_expmv.current_order(), nevals, mbuf.A().size());
                    env.cel.unset_pointer();
                }
#ifdef PYTTN_PROFILE_SWEEP
                auto _t_unpack = std::chrono::high_resolution_clock::now();
#endif
                if (selection) mbuf.restore_inactive(*selection);
                ttn_type::unpack(mbuf.A(), A());
#ifdef PYTTN_PROFILE_SWEEP
                linalg::arnoldi_profile::get().unpack_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_unpack).count();
#endif
                return nevals;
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

        // Bond matrices do not carry state context; this explicit pointer is
        // retained solely for that ownership gap.
        void update_bond_tensor(bond_matrix_type &r, const environment_type &env, env_node_type &h, env_type &op, const multiset_action_selection *selection = nullptr)
        {
#ifdef TRACE_LOG
            logging::trace("performing tdvp bond tensor update.");
#endif
            try
            {
#ifdef PYTTN_PROFILE_SWEEP
                auto _t_setup = std::chrono::high_resolution_clock::now();
#endif
                mbuf.setup(r);
#ifdef PYTTN_PROFILE_SWEEP
                linalg::arnoldi_profile::get().setup_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_setup).count();
#endif

                env.fha.set_pointer(&(r));
                if (selection) env.fha.bind_selection(*selection);
                CALL_AND_HANDLE(m_expmv(mbuf.A(), -m_dt / real_type(2.0), m_coeff, env.fha, h, op, env.buffer()), "Failed to time evolve the r matrix backwards in time.");
                env.fha.unset_pointer();
#ifdef PYTTN_PROFILE_SWEEP
                auto _t_unpack = std::chrono::high_resolution_clock::now();
#endif
                if (selection) mbuf.restore_inactive(*selection);
                ttn_type::unpack(mbuf.A(), r);
#ifdef PYTTN_PROFILE_SWEEP
                linalg::arnoldi_profile::get().unpack_s += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _t_unpack).count();
#endif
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
                        if (a.id() == centre)
                        {
                            continue;
                        }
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
