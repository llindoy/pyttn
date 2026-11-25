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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SHIFT_INVERT_GSO_ENGINE_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SHIFT_INVERT_GSO_ENGINE_HPP_

#include <atomic>
#include <cstdio>

#include <common/omp.hpp>

#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include <utils/iterative_linear_algebra/bicgstabl.hpp>
#include "../../core/capacity_basis.hpp"
#include "simple_update_parameter_list.hpp"
#include "update_buffer.hpp"
#include "../../ttn/node_policy.hpp"

namespace ttns
{

    // Records a shift-invert update rejected because the old node tensor was the better eigenpair: warns on the first, reports the total at exit.
    inline void note_shift_invert_rejected_update()
    {
        struct counter
        {
            std::atomic<unsigned long long> n{0};
            ~counter()
            {
                if (n.load() > 0){std::fprintf(stderr, "pyttn shift invert: %llu node update(s) in this run were rejected because the old tensor bounded an eigenvalue nearer the target.\n", n.load());}
            }
        };
        static counter events;
        if (events.n.fetch_add(1, std::memory_order_relaxed) == 0)
        {
            logging::warn("shift invert: a node update was rejected because the old tensor, by its true residual, bounded an eigenvalue nearer the target; the linear solves may be below their round-off floor.  The total is reported at exit.");
        }
    }

    template <typename T, typename backend, template <typename, typename> class ttn_class, template <typename, typename, template <typename, typename> class> class Environment>
    class shift_invert_gso_engine;

    // for computing interior eigenstates using shift-invert arnoldi.  
    template <typename T, typename backend, template <typename, typename> class ttn_class>
    class shift_invert_gso_engine<T, backend, ttn_class, sop_environment>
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
        using hnode = typename ttn_type::node_type;
        using policy = node_policy<ttn_type>;

        using mat_type = linalg::matrix<T, backend>;
        using vec_type = linalg::vector<T, backend>;

        using scratch_type = std::conditional_t<policy::has_selection, vec_type, mat_type>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using matnode = typename tree<mat_type>::node_type;

        using buffer_type = typename environment_type::buffer_type;
        using eigensolver_type = utils::arnoldi<T, backend>;
        using linsolver_type = utils::bicgstabl<T, utils::preconditioner::identity, backend>;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"shift invert gso:"};

    protected:
         // evaluate r = (H_eff + shift) v
        template <typename action_type>
        struct shifted_action
        {
            const action_type *act = nullptr;
            T shift = T(0);
            scratch_type *vt = nullptr;
            scratch_type *rt = nullptr;

            template <typename vtype, typename htype, typename optype, typename btype, typename rtype>
            void operator()(const vtype &v, htype &h, optype &op, btype &buffer, rtype &r) const
            {
                auto vflat = vt->reinterpret_shape(vt->size());
                CALL_AND_HANDLE(vflat = v, "Failed to stage vector for shifted action.");
                CALL_AND_HANDLE((*act)(*vt, h, op, buffer, *rt), "Failed to apply the effective operator.");
                CALL_AND_HANDLE((*rt) += shift * (*vt), "Failed to apply the shift.");
                auto rflat = rt->reinterpret_shape(rt->size());
                CALL_AND_HANDLE(r = rflat, "Failed to unstage the shifted action result.");
            }
        };

         // evaluate r = (H_eff + shift)^{-1} v using BICGSTAB(l)
        template <typename action_type>
        struct inverse_action
        {
            shift_invert_gso_engine *eng = nullptr;
            const action_type *act = nullptr;

            template <typename vtype, typename htype, typename optype, typename btype, typename rtype>
            void operator()(const vtype &v, htype &h, optype &op, btype &buffer, rtype &r) const
            {
                CALL_AND_RETHROW(eng->solve_local(*act, v, h, op, buffer, r));
            }
        };

        template <typename action_type, typename vtype, typename htype, typename optype, typename btype, typename rtype>
        void solve_local(const action_type &act, const vtype &v, htype &h, optype &op, btype &buffer, rtype &r)
        {
            size_type N = v.size();
            // the solver vectors seen in the shape of v
            const auto staged = [&](auto &w)
            {
                if constexpr (policy::has_selection){return w.reinterpret_shape(N);}
                else{return w.reinterpret_shape(v.shape(0), v.shape(1));}
            };

            CALL_AND_RETHROW(resize_scratch(v, m_vt));
            CALL_AND_RETHROW(resize_scratch(v, m_rt));
            if (m_b.size() != N)
            {
                CALL_AND_HANDLE(m_b.resize(N), "Failed to resize linear solver rhs.");
                CALL_AND_HANDLE(m_x.resize(N), "Failed to resize linear solver solution.");
            }

            auto bview = staged(m_b);
            CALL_AND_HANDLE(bview = v, "Failed to stage the linear solver rhs.");
            CALL_AND_HANDLE(m_x = m_b, "Failed to initialise the linear solver guess.");

            shifted_action<action_type> sact;
            sact.act = &act;
            sact.shift = m_shift;
            sact.vt = &m_vt;
            sact.rt = &m_rt;

            bool converged = false;
            CALL_AND_HANDLE(converged = m_linsolver(m_x, m_b, sact, h, op, buffer), "Failed to apply the BiCGSTAB(l) linear solver.");
            if (!converged && m_require_converged_solves)
            {
                RAISE_EXCEPTION("The shift-invert linear solve failed to converge; increase linear_solver_max_iter, loosen linear_solver_tol, or increase the shift.");
            }

            real_type xnrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_x), m_x)));
            if (!std::isfinite(xnrm))
            {
                // Falling back to x = b turns the inverse into the identity; the energy recorded is the Rayleigh quotient of the kept tensor (see update_site_tensor).
                logging::error("A shift-invert linear solve returned a non-finite iterate and was discarded.  Loosen linear_solver_tol, increase linear_solver_max_iter, or increase the shift.");
                CALL_AND_HANDLE(m_x = m_b, "Failed to restore the linear solver guess after a non-finite solve.");
            }

            auto xview = staged(m_x);
            CALL_AND_HANDLE(r = xview, "Failed to unstage the linear solver solution.");
        }

        // shape a scratch tensor like v
        template <typename vtype>
        static void resize_scratch(const vtype &v, scratch_type &w)
        {
            if constexpr (policy::has_selection)
            {
                if (w.size() != v.size()){CALL_AND_HANDLE(w.resize(v.size()), "Failed to resize shifted action scratch.");}
            }
            else if (w.shape(0) != v.shape(0) || w.shape(1) != v.shape(1))
            {
                CALL_AND_HANDLE(w.resize(v.shape(0), v.shape(1)), "Failed to resize shifted action scratch.");
            }
        }

        // the true residual ||H v - theta v|| / ||v|| of v at its Rayleigh quotient theta, using m_rt
        template <typename action_type, typename htype, typename optype, typename btype>
        real_type true_residual(const action_type &act, const scratch_type &v, htype &h, optype &op, btype &buffer, T &theta)
        {
            CALL_AND_HANDLE(act(v, h, op, buffer, m_rt), "Failed to apply the effective operator.");
            auto vf = v.reinterpret_shape(v.size());
            auto rf = m_rt.reinterpret_shape(m_rt.size());
            const real_type nv2 = std::real(linalg::dot_product(linalg::conj(vf), vf));
            theta = linalg::dot_product(linalg::conj(vf), rf) / nv2;
            CALL_AND_HANDLE(rf -= theta * vf, "Failed to form the residual.");
            return std::sqrt(std::real(linalg::dot_product(linalg::conj(rf), rf)) / nv2);
        }

    protected:
        eigensolver_type m_eigensolver;
        mutable linsolver_type m_linsolver;

        scratch_type m_vt;
        scratch_type m_rt;
        // the node tensor before the update, which is kept if it is the better eigenpair
        scratch_type m_xold;
        vec_type m_b;
        vec_type m_x;

        T m_curr_E;
        T m_shift;
        bool m_require_converged_solves;

        bool m_sizing_full = true;
        size_type m_reserved_capacity = 0;

    public:
        shift_invert_gso_engine() : m_curr_E(0), m_shift(0), m_require_converged_solves(false) {}
        shift_invert_gso_engine(const ttn_type &A, size_type krylov_dim = 4) : m_curr_E(0), m_shift(0), m_require_converged_solves(false)
        {
            CALL_AND_HANDLE(initialise(A, krylov_dim), "Failed to construct shift_invert_gso_engine.");
        }
        shift_invert_gso_engine(const shift_invert_gso_engine &o) = default;
        shift_invert_gso_engine(shift_invert_gso_engine &&o) = default;

        shift_invert_gso_engine &operator=(const shift_invert_gso_engine &o) = default;
        shift_invert_gso_engine &operator=(shift_invert_gso_engine &&o) = default;

        void set_sizing_full(bool full) { m_sizing_full = full; }

        void initialise(const ttn_type &A, size_type krylov_dim = 4)
        {
#ifdef TRACE_LOG
            logging::trace("initialising shift invert gso engine.");
#endif
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the shift invert gso engine.");

                size_type maxcapacity = 0;
                for (const auto &a : A)
                {
                    size_type capacity = capacity_basis::buffer_capacity(a, m_sizing_full);
                    if (capacity > maxcapacity)
                    {
                        maxcapacity = capacity;
                    }
                }
                CALL_AND_HANDLE(m_eigensolver.resize(krylov_dim, maxcapacity), "Failed to initialise the krylov subspace engine object.");
                m_reserved_capacity = maxcapacity;

                // the arnoldi iteration runs on (H_eff + shift)^{-1}:
                m_eigensolver.mode() = utils::eigenvalue_target::largest_magnitude;
                m_eigensolver.invert_mode() = true;

                CALL_AND_HANDLE(m_linsolver.resize(m_linsolver_L, maxcapacity), "Failed to initialise the linear solver object.");
                m_linsolver.max_iter() = m_linsolver_max_iter;
                m_linsolver.tol() = m_linsolver_tol;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise the shift_invert_gso_engine object.");
            }
        }

        void initialise(const ttn_type &A, const parameter_list &o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }
        void initialise(const ttn_type &A, parameter_list &&o) { CALL_AND_RETHROW(initialise(A, o.krylov_dim)); }

        void grow_to_fit(const capacity_info &s)
        {
            if (s.buffer_maxcapacity > m_reserved_capacity)
            {
                m_reserved_capacity = s.buffer_maxcapacity;
                CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
                CALL_AND_HANDLE(m_linsolver.resize(m_linsolver_L, m_reserved_capacity), "Failed to grow the linear solver object.");
            }
        }

        void clear()
        {
#ifdef TRACE_LOG
            logging::trace("clearing shift invert gso engine.");
#endif
            try
            {
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to clear the krylov subspace engine.");
                CALL_AND_HANDLE(m_linsolver.clear(), "Failed to clear the linear solver engine.");
                m_vt.clear();
                m_rt.clear();
                m_xold.clear();
                m_b.clear();
                m_x.clear();
                m_reserved_capacity = 0;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear the shift_invert_gso_engine object.");
            }
        }

        void advance_half_step() {}

        const eigensolver_type &eigensolver() const { return m_eigensolver; }
        eigensolver_type &eigensolver() { return m_eigensolver; }

        real_type &eigensolver_tol() { return m_eigensolver.error_tolerance(); }
        const real_type &eigensolver_tol() const { return m_eigensolver.error_tolerance(); }

        real_type &eigensolver_reltol() { return m_eigensolver.rel_tol(); }
        const real_type &eigensolver_reltol() const { return m_eigensolver.rel_tol(); }

        const size_type &restarts() const { return m_eigensolver.max_iter(); }
        size_type &restarts() { return m_eigensolver.max_iter(); }

        // the spectral shift
        const T &shift() const { return m_shift; }
        T &shift() { return m_shift; }

        real_type &linear_solver_tol() { return m_linsolver.tol(); }
        const real_type &linear_solver_tol() const { return m_linsolver.tol(); }

        size_t &linear_solver_max_iter() { return m_linsolver.max_iter(); }
        const size_t &linear_solver_max_iter() const { return m_linsolver.max_iter(); }

        bool &require_converged_solves() { return m_require_converged_solves; }
        const bool &require_converged_solves() const { return m_require_converged_solves; }

        T E() const { return m_curr_E; }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing shift invert gso site tensor update.");
#endif
            size_type ret = 0;
            T Einv(0);

            // the eigensolver runs in place on the node tensor
            const auto solve = [&](const auto &action)
            {
                inverse_action<std::decay_t<decltype(action)>> iact;
                iact.eng = this;
                iact.act = &action;
                action.set_pointer(&(A()));
                if constexpr (policy::has_selection){ASSERT(A().active_selection() == nullptr || A().active_selection()->all_active(), "The shift invert optimisation updates every set.");}
                decltype(auto) x = policy::solver_view(A());
                m_eigensolver.set_hermitian(op.hermitian());
                // an inverse applied to a relative residual tol is Hermitian to about tol, so the check allows sqrt(tol)
                m_eigensolver.hermitian_tolerance() = std::max(std::sqrt(std::numeric_limits<real_type>::epsilon()), std::sqrt(m_linsolver.tol()));
                CALL_AND_HANDLE(resize_scratch(x, m_xold), "Failed to resize the old node tensor.");
                CALL_AND_HANDLE(resize_scratch(x, m_vt), "Failed to resize shifted action scratch.");
                CALL_AND_HANDLE(resize_scratch(x, m_rt), "Failed to resize shifted action scratch.");
                auto xf = x.reinterpret_shape(x.size());
                auto xof = m_xold.reinterpret_shape(m_xold.size());
                CALL_AND_HANDLE(xof = xf, "Failed to record the old node tensor.");

                CALL_AND_HANDLE(ret = m_eigensolver(x, Einv, iact, h, op, env.buffer()), "Failed to update the coefficient matrix.");

                // an eigenvalue lies within ||r|| of theta, so the tensor with the smaller |theta + shift| + ||r|| is kept
                auto vtf = m_vt.reinterpret_shape(m_vt.size());
                CALL_AND_HANDLE(vtf = xf, "Failed to stage the new node tensor.");
                T Enew(0), Eold(0);
                const real_type rnew = true_residual(action, m_vt, h, op, env.buffer(), Enew);
                const real_type rold = true_residual(action, m_xold, h, op, env.buffer(), Eold);
                // the energy is the Rayleigh quotient of the kept tensor, which inexact solves leave more accurate than the ritz value
                m_curr_E = Enew;
                if (std::abs(Eold + m_shift) + rold < std::abs(Enew + m_shift) + rnew || !std::isfinite(rnew))
                {
                    CALL_AND_HANDLE(xf = xof, "Failed to restore the old node tensor.");
                    m_curr_E = Eold;
                    note_shift_invert_rejected_update();
                }
                action.unset_pointer();
            };
            solve(env.site);
            return ret;
        }

        void update_bond_tensor(bond_matrix_type & /* r */, const environment_type & /* env */, env_node_type & /* h */, env_type & /* op */, const multiset_action_selection * = nullptr) {}
        void advance_hamiltonian(ttn_type &, environment_type &, env_container_type &, env_type &) {}

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
            if constexpr (policy::has_selection)
            {
                // the archive keeps the multiset update buffer these engines used to hold
                multiset_update_buffer<T, backend> buf;
                CALL_AND_HANDLE(ar(cereal::make_nvp("buf", buf)), "Failed to serialise shift invert gso engine.  Failed to serialise buffer.");
            }
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
            if constexpr (policy::has_selection)
            {
                // the archive keeps the multiset update buffer these engines used to hold
                multiset_update_buffer<T, backend> buf;
                CALL_AND_HANDLE(ar(cereal::make_nvp("buf", buf)), "Failed to serialise shift invert gso engine.  Failed to serialise buffer.");
            }
        }
#endif

    protected:
        // default BICGSTAB(l) params
        size_t m_linsolver_L = 2;
        size_t m_linsolver_max_iter = 200;
        real_type m_linsolver_tol = real_type(1e-10);

    }; // class shift_invert_gso_engine

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SHIFT_INVERT_GSO_ENGINE_HPP_
