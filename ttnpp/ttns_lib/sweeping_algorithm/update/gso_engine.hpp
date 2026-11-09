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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_GSO_ENGINE_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_GSO_ENGINE_HPP_

#include <common/omp.hpp>

#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include <utils/iterative_linear_algebra/node_order_estimate.hpp>
#include "../../core/capacity_basis.hpp"
#include "simple_update_parameter_list.hpp"
#include "update_buffer.hpp"
#include "../../ttn/node_policy.hpp"

namespace ttns
{

    // A multiset node is optimised as one vector of all of its sets.
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class gso_engine<T, backend, ttn_class, sop_environment>
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using environment_type = sop_environment<T, backend, ttn_class>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_data_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;

        using ttn_type = ttn_class<T, backend>;
        using policy = node_policy<ttn_type>;
        using hnode = typename ttn_type::node_type;

        using mat_type = linalg::matrix<T, backend>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using matnode = typename tree<mat_type>::node_type;

        using buffer_type = typename environment_type::buffer_type;
        using eigensolver_type = utils::arnoldi<T, backend>;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"gso:"};

    protected:
        // the krylov subspace engine
        eigensolver_type m_eigensolver;
        utils::node_order_estimate m_order_est;

        T m_curr_E;

        // See tdvp_engine for both of these.
        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

    public:
        gso_engine() : m_curr_E(0) {m_eigensolver.mode() = utils::eigenvalue_target::smallest_real;}
        gso_engine(const ttn_type &A, size_type krylov_dim = 4) : m_curr_E(0)
        {
            m_eigensolver.mode() = utils::eigenvalue_target::smallest_real;
            CALL_AND_HANDLE(initialise(A, krylov_dim), "Failed to construct gso_engine.");
        }
        gso_engine(const gso_engine &o) = default;
        gso_engine(gso_engine &&o) = default;

        gso_engine &operator=(const gso_engine &o) = default;
        gso_engine &operator=(gso_engine &&o) = default;

        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ttn_type &A, size_type krylov_dim = 4)
        {
#ifdef TRACE_LOG
            logging::trace("initialising gso engine.");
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
                CALL_AND_HANDLE(m_eigensolver.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;
                m_order_est.resize(maxid);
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
        void grow_to_fit(const capacity_info &s)
        {
            if (s.buffer_maxcapacity > m_reserved_capacity)
            {
                m_reserved_capacity = s.buffer_maxcapacity;
                CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
            }
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing gso engine.");
#endif
            try
            {
                // the eigensolver's clear resets its target, which the engine keeps
                const utils::eigenvalue_target target = m_eigensolver.mode();
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to clear the krylov subspace engine.");
                m_eigensolver.mode() = target;
                m_reserved_capacity = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the projector_spliting_engine object.");
            }
        }

        void advance_half_step() {}

        const eigensolver_type &eigensolver() const { return m_eigensolver; }
        eigensolver_type &eigensolver() { return m_eigensolver; }

        real_type &eigensolver_tol() { return m_eigensolver.error_tolerance(); }
        const real_type &eigensolver_tol() const { return m_eigensolver.error_tolerance(); }

        real_type &eigensolver_reltol() { return m_eigensolver.rel_tol(); }
        const real_type &eigensolver_reltol() const { return m_eigensolver.rel_tol(); }

        utils::eigenvalue_target &mode() { return m_eigensolver.mode(); }
        const utils::eigenvalue_target &mode() const { return m_eigensolver.mode(); }

        const size_type &restarts() const { return m_eigensolver.max_iter(); }
        size_type &restarts() { return m_eigensolver.max_iter(); }

        T E() const { return m_curr_E; }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing gso site tensor update.");
#endif
            size_type ret = 0;
            size_type order_used, niters_used;
            size_type guess = m_order_est.guess(h.id(), size_type(2));
            // update the node tensor.  To do this we solve the effective eigenproblem
            const auto solve = [&](const auto &action)
            {
                action.set_pointer(&(A()));
                if constexpr (policy::has_selection){ASSERT(A().active_selection() == nullptr || A().active_selection()->all_active(), "The ground state optimisation updates every set.");}
                decltype(auto) x = policy::solver_view(A());
                m_eigensolver.set_hermitian(op.hermitian());
                // the eigensolver returns a complex eigenvalue, which is real for a real state
                std::complex<real_type> E(m_curr_E);
                CALL_AND_HANDLE(ret = m_eigensolver(x, E, guess, order_used, niters_used, action, h, op, env.buffer()), "Failed to evolve the coefficient matrix.");
                if constexpr (std::is_same<T, real_type>::value){m_curr_E = std::real(E);}
                else{m_curr_E = E;}
                action.unset_pointer();
            };
            solve(env.site);

            if (!ret && !m_eigensolver.krylov_hermitian()){utils::note_arnoldi_unconverged();}
            m_order_est.observe(h.id(), order_used);
            return ret;
        }

        void update_bond_tensor(bond_matrix_type & /* r */, const environment_type & /* env */, env_node_type & /* h */, env_type & /* op */, const multiset_action_selection * = nullptr) {}
        void advance_hamiltonian(ttn_type &, environment_type &, env_container_type &, env_type &) {}


#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive& ar) const
        {
#ifdef TRACE_LOG
            logging::trace("saving gso engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise ground state optimisation engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise ground state optimisation engine.  Failed to serialise current energy.");
            if constexpr (policy::has_selection)
            {
                // the archive keeps the multiset update buffer these engines used to hold
                multiset_update_buffer<T, backend> buf;
                CALL_AND_HANDLE(ar(cereal::make_nvp("buf", buf)), "Failed to serialise ground state optimisation engine.  Failed to serialise buffer.");
            }
        }
        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading gso engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise ground state optimisation engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise ground state optimisation engine.  Failed to serialise current energy.");
            if constexpr (policy::has_selection)
            {
                // the archive keeps the multiset update buffer these engines used to hold
                multiset_update_buffer<T, backend> buf;
                CALL_AND_HANDLE(ar(cereal::make_nvp("buf", buf)), "Failed to serialise ground state optimisation engine.  Failed to serialise buffer.");
            }
        }
#endif

    }; // class gso_engine

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_GSO_ENGINE_HPP_
