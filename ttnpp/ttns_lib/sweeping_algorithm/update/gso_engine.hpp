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

    // A multiset node is optimised as one vector of all of its sets, or, under a selection that leaves sets out, as one vector of the
    // updated sets alone (see updated_sets_only), which is rescaled to the joint weight they held before the solve and written back.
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
        std::conditional_t<policy::has_selection, multiset_update_buffer<T, backend>, std::nullptr_t> mbuf{};

        // See tdvp_engine for both of these.
        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

    public:
        gso_engine() : m_curr_E(0) {}
        gso_engine(const ttn_type &A, size_type krylov_dim = 4) : m_curr_E(0)
        {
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

                m_eigensolver.mode() = utils::eigenvalue_target::smallest_real;
                if constexpr (policy::has_selection){CALL_AND_RETHROW(mbuf.initialise(A, m_sizing_full));}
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
                CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
            }
            if constexpr (policy::has_selection){CALL_AND_HANDLE(mbuf.grow_to_fit(s), "Failed to grow the multiset update buffer to fit the state.");}
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing gso engine.");
#endif
            try
            {
                if constexpr (policy::has_selection){mbuf.clear();}
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to clear the krylov subspace engine.");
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
            // update the node tensor, in place.  To do this we solve the effective eigenproblem
            const auto solve = [&](const auto &action)
            {
                const auto eigensolve = [&](auto &x){CALL_AND_HANDLE(ret = m_eigensolver(x, m_curr_E, guess, order_used, niters_used, action, h, op, env.buffer()), "Failed to evolve the coefficient matrix.");};
                action.set_pointer(&(A()));
                decltype(auto) x = policy::solver_view(A());
                if constexpr (!policy::has_selection){eigensolve(x);}
                else
                {
                    const auto *selection = A().active_selection();
                    if (selection == nullptr || selection->all_active()){eigensolve(x);}
                    else
                    {
                        action.bind_selection(updated_sets_only(A().layout(), *selection), x, h, op, env.buffer());
                        // the solved sets keep the joint weight they held, so that the total norm is unchanged
                        auto &y = mbuf.gather(A(), selection, true);
                        const real_type weight = mbuf.gathered_weight();
                        eigensolve(y);
                        mbuf.rescale_gathered(weight);
                        mbuf.scatter(A(), selection, true);
                    }
                }
                action.unset_pointer();
            };
            if (!A.is_leaf()){solve(env.ceb);}
            else{solve(env.cel);}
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
            if constexpr (policy::has_selection){CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise ground state optimisation engine.  Failed to serialise buffer.");}
        }
        template <typename archive>
        void load(archive& ar)
        {
#ifdef TRACE_LOG
            logging::trace("loading gso engine.");
#endif
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise ground state optimisation engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise ground state optimisation engine.  Failed to serialise current energy.");
            if constexpr (policy::has_selection){CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise ground state optimisation engine.  Failed to serialise buffer.");}
        }
#endif

    }; // class gso_engine

}

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_GSO_ENGINE_HPP_
