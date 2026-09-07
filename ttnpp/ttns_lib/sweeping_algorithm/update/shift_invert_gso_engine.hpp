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

#include <common/omp.hpp>

#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include <utils/iterative_linear_algebra/bicgstabl.hpp>
#include "../../core/capacity_basis.hpp"
#include "simple_update_parameter_list.hpp"

namespace ttns
{

    template <typename T, typename backend, template <typename, typename> class ttn_class, template <typename, typename, template <typename, typename> class> class Environment>
    class shift_invert_gso_engine;

    /*
     * A local update engine for computing interior eigenstates of a (generally
     * non-Hermitian) operator by shift-invert Arnoldi iteration.  At each site the
     * local eigenproblem is solved for the eigenvalue of the effective operator
     * H_eff nearest to -shift: the Arnoldi eigensolver is run in invert mode on the
     * operator (H_eff + shift)^{-1}, whose action on a Krylov vector is evaluated
     * iteratively with a BiCGSTAB(l) linear solver using the same environment
     * contractions as the standard gso_engine.  The dominant use case is the
     * stationary state of a Liouville-space generator: passing the operator iG and
     * a small shift targets the eigenvalue of smallest magnitude, which plain Ritz
     * targeting cannot isolate from the surrounding slowly-decaying coherences.
     */
    template <typename T, typename backend>
    class shift_invert_gso_engine<T, backend, ttn, sop_environment>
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

        using matnode = typename tree<mat_type>::node_type;

        using buffer_type = typename environment_type::buffer_type;
        using eigensolver_type = utils::arnoldi<T, backend>;
        using linsolver_type = utils::bicgstabl<T, utils::preconditioner::identity, backend>;

        using site_action_leaf = typename environment_type::site_action_leaf;
        using site_action_branch = typename environment_type::site_action_branch;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"shift invert gso:"};

    protected:
        /*
         * Applies r = (H_eff + shift) v where the H_eff action is supplied by one of
         * the environment site-action functors.  The incoming vector is a rank-1 view
         * of a linear-solver work row, so it is staged through owned matrix scratch of
         * the current site shape rather than reinterpreted in place.
         */
        template <typename action_type>
        struct shifted_action
        {
            const action_type *act = nullptr;
            T shift = T(0);
            mat_type *vt = nullptr;
            mat_type *rt = nullptr;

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

        /*
         * Applies r = (H_eff + shift)^{-1} v by BiCGSTAB(l), for use as the operator
         * action inside the Arnoldi iteration.
         */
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
            size_type d0 = v.shape(0);
            size_type d1 = v.shape(1);
            size_type N = v.size();

            if (m_vt.shape(0) != d0 || m_vt.shape(1) != d1)
            {
                CALL_AND_HANDLE(m_vt.resize(d0, d1), "Failed to resize shifted action scratch.");
                CALL_AND_HANDLE(m_rt.resize(d0, d1), "Failed to resize shifted action scratch.");
            }
            if (m_b.size() != N)
            {
                CALL_AND_HANDLE(m_b.resize(N), "Failed to resize linear solver rhs.");
                CALL_AND_HANDLE(m_x.resize(N), "Failed to resize linear solver solution.");
            }

            auto bview = m_b.reinterpret_shape(d0, d1);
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

            // Asking for a tolerance below what the shifted system can deliver makes the
            // solve stall at the floating point noise floor, and the iterate it returns can
            // be non-finite - reported as converged or not, since the residual it tested is
            // itself noise.  Letting that through silently poisons the state and turns every
            // later sweep's eigenvalue into nan, so check unconditionally and fall back to
            // the right hand side (the node's current tensor): the sweep then makes no
            // progress here rather than destroying the state.  The achievable floor is
            // backend dependent - cuda's is roughly a decade looser than blas's - so this
            // cannot be pinned to a fixed tolerance.
            real_type xnrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_x), m_x)));
            if (!std::isfinite(xnrm))
            {
                logging::warn("A shift-invert linear solve returned a non-finite iterate and was discarded; loosen linear_solver_tol, increase linear_solver_max_iter, or increase the shift.");
                CALL_AND_HANDLE(m_x = m_b, "Failed to restore the linear solver guess after a non-finite solve.");
            }

            auto xview = m_x.reinterpret_shape(d0, d1);
            CALL_AND_HANDLE(r = xview, "Failed to unstage the linear solver solution.");
        }

    protected:
        eigensolver_type m_eigensolver;
        mutable linsolver_type m_linsolver;

        mat_type m_vt;
        mat_type m_rt;
        linalg::vector<T, backend> m_b;
        linalg::vector<T, backend> m_x;

        T m_curr_E;
        T m_shift;
        bool m_require_converged_solves;

        // See tdvp_engine's single-set specialisation for both of these.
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

                // the arnoldi iteration runs on (H_eff + shift)^{-1}: its dominant
                // (largest magnitude) eigenvalue corresponds to the eigenvalue of
                // H_eff nearest -shift, and invert mode reports it back inverted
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

        // Optional grow_to_fit hook (see sweeping_algorithm::forward_grow_to_fit).
        // m_eigensolver and m_linsolver are both sized from the same per-node
        // capacity, so one comparison against m_reserved_capacity guards both.
        void grow_to_fit(const capacity_summary &s)
        {
            if (s.buffer_maxcapacity <= m_reserved_capacity)
            {
                return;
            }
            m_reserved_capacity = s.buffer_maxcapacity;
            CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
            CALL_AND_HANDLE(m_linsolver.resize(m_linsolver_L, m_reserved_capacity), "Failed to grow the linear solver object.");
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

        // the spectral shift: the local solves target the eigenvalue of the
        // effective operator nearest to -shift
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
            if (!A.is_leaf())
            {
                env.ceb.set_pointer(&(A()));
                inverse_action<site_action_branch> iact;
                iact.eng = this;
                iact.act = &env.ceb;
                CALL_AND_HANDLE(
                    ret = m_eigensolver(A().as_matrix(), Einv, iact, h, op, env.buffer()),
                    "Failed to update the branch coefficient matrix.");
                env.ceb.unset_pointer();
            }
            else
            {
                inverse_action<site_action_leaf> iact;
                iact.eng = this;
                iact.act = &env.cel;
                CALL_AND_HANDLE(
                    ret = m_eigensolver(A().as_matrix(), Einv, iact, h, op, env.buffer()),
                    "Failed to update the leaf coefficient matrix.");
            }
            // invert mode reports the eigenvalue of (H_eff + shift); undo the shift
            m_curr_E = Einv - m_shift;
            return ret;
        }

        void update_bond_tensor(bond_matrix_type & /* r */, const environment_type & /* env */, env_node_type & /* h */, env_type & /* op */) {}
        void advance_hamiltonian(ttn_type &, environment_type &, env_container_type &, env_type &) {}

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
        }
#endif

    protected:
        // linear solver defaults applied at initialise time; BiCGSTAB(l) with a
        // modest l and a tolerance well below the Arnoldi residual target
        size_t m_linsolver_L = 2;
        size_t m_linsolver_max_iter = 200;
        real_type m_linsolver_tol = real_type(1e-10);

    }; // class shift_invert_gso_engine

    /*
     * The multiset specialisation: identical shift-invert local updates, run on the
     * flattened multiset site vector exactly as the multiset gso_engine does - the
     * multiset site-action functors consume the flat vector directly, so the staging
     * scratch is rank-1 rather than the single-set matrix staging.
     */
    template <typename T, typename backend>
    class shift_invert_gso_engine<T, backend, ms_ttn, sop_environment>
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
        using vec_type = linalg::vector<T, backend>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using matnode = typename tree<mat_type>::node_type;

        using buffer_type = typename environment_type::buffer_type;
        using eigensolver_type = utils::arnoldi<T, backend>;
        using linsolver_type = utils::bicgstabl<T, utils::preconditioner::identity, backend>;

        using site_action_leaf = typename environment_type::site_action_leaf;
        using site_action_branch = typename environment_type::site_action_branch;

        using parameter_list = simple_update_parameter_list;
        static constexpr std::string_view class_info{"shift invert gso:"};

    protected:
        template <typename action_type>
        struct shifted_action
        {
            const action_type *act = nullptr;
            T shift = T(0);
            vec_type *vt = nullptr;
            vec_type *rt = nullptr;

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

            if (m_vt.size() != N)
            {
                CALL_AND_HANDLE(m_vt.resize(N), "Failed to resize shifted action scratch.");
                CALL_AND_HANDLE(m_rt.resize(N), "Failed to resize shifted action scratch.");
            }
            if (m_b.size() != N)
            {
                CALL_AND_HANDLE(m_b.resize(N), "Failed to resize linear solver rhs.");
                CALL_AND_HANDLE(m_x.resize(N), "Failed to resize linear solver solution.");
            }

            auto bview = m_b.reinterpret_shape(N);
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

            // Asking for a tolerance below what the shifted system can deliver makes the
            // solve stall at the floating point noise floor, and the iterate it returns can
            // be non-finite - reported as converged or not, since the residual it tested is
            // itself noise.  Letting that through silently poisons the state and turns every
            // later sweep's eigenvalue into nan, so check unconditionally and fall back to
            // the right hand side (the node's current tensor): the sweep then makes no
            // progress here rather than destroying the state.  The achievable floor is
            // backend dependent - cuda's is roughly a decade looser than blas's - so this
            // cannot be pinned to a fixed tolerance.
            real_type xnrm = std::sqrt(std::real(linalg::dot_product(linalg::conj(m_x), m_x)));
            if (!std::isfinite(xnrm))
            {
                logging::warn("A shift-invert linear solve returned a non-finite iterate and was discarded; loosen linear_solver_tol, increase linear_solver_max_iter, or increase the shift.");
                CALL_AND_HANDLE(m_x = m_b, "Failed to restore the linear solver guess after a non-finite solve.");
            }

            auto xview = m_x.reinterpret_shape(N);
            CALL_AND_HANDLE(r = xview, "Failed to unstage the linear solver solution.");
        }

    protected:
        eigensolver_type m_eigensolver;
        mutable linsolver_type m_linsolver;

        vec_type m_vt;
        vec_type m_rt;
        vec_type m_b;
        vec_type m_x;

        T m_curr_E;
        T m_shift;
        bool m_require_converged_solves;
        multiset_update_buffer<T, backend> mbuf;

        // See the single-set specialisation above for both of these.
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
            try
            {
                CALL_AND_HANDLE(clear(), "Failed to clear the shift invert gso engine.");

                CALL_AND_RETHROW(mbuf.initialise(A, m_sizing_full));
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

        // Optional grow_to_fit hook (see sweeping_algorithm::forward_grow_to_fit).
        void grow_to_fit(const capacity_summary &s)
        {
            if (s.buffer_maxcapacity > m_reserved_capacity)
            {
                m_reserved_capacity = s.buffer_maxcapacity;
                CALL_AND_HANDLE(m_eigensolver.resize(m_eigensolver.krylov_dim(), m_reserved_capacity), "Failed to grow the krylov subspace engine object.");
                CALL_AND_HANDLE(m_linsolver.resize(m_linsolver_L, m_reserved_capacity), "Failed to grow the linear solver object.");
            }
            CALL_AND_HANDLE(mbuf.grow_to_fit(s), "Failed to grow the multiset update buffer to fit the state.");
        }

        void clear()
        {
            try
            {
                CALL_AND_HANDLE(m_eigensolver.clear(), "Failed to clear the krylov subspace engine.");
                CALL_AND_HANDLE(m_linsolver.clear(), "Failed to clear the linear solver engine.");
                mbuf.clear();
                m_vt.clear();
                m_rt.clear();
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
            size_type ret = 0;
            T Einv(0);

            mbuf.setup(A());
            if (!A.is_leaf())
            {
                env.ceb.set_pointer(&(A()));
                inverse_action<site_action_branch> iact;
                iact.eng = this;
                iact.act = &env.ceb;
                CALL_AND_HANDLE(
                    ret = m_eigensolver(mbuf.A(), Einv, iact, h, op, env.buffer()),
                    "Failed to update the branch coefficient matrix.");
                env.ceb.unset_pointer();
            }
            else
            {
                env.cel.set_pointer(&(A()));
                inverse_action<site_action_leaf> iact;
                iact.eng = this;
                iact.act = &env.cel;
                CALL_AND_HANDLE(
                    ret = m_eigensolver(mbuf.A(), Einv, iact, h, op, env.buffer()),
                    "Failed to update the leaf coefficient matrix.");
                env.cel.unset_pointer();
            }
            ttn_type::unpack(mbuf.A(), A());
            m_curr_E = Einv - m_shift;
            return ret;
        }

        void update_bond_tensor(bond_matrix_type & /* r */, const environment_type & /* env */, env_node_type & /* h */, env_type & /* op */) {}
        void advance_hamiltonian(ttn_type &, environment_type &, env_container_type &, env_type &) {}

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise shift invert gso engine.  Failed to serialise buffer.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("eigensolver", m_eigensolver)), "Failed to serialise shift invert gso engine.  Failed to serialise eigensolver.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("E", m_curr_E)), "Failed to serialise shift invert gso engine.  Failed to serialise current energy.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("shift", m_shift)), "Failed to serialise shift invert gso engine.  Failed to serialise shift.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("buf", mbuf)), "Failed to serialise shift invert gso engine.  Failed to serialise buffer.");
        }
#endif

    protected:
        size_t m_linsolver_L = 2;
        size_t m_linsolver_max_iter = 200;
        real_type m_linsolver_tol = real_type(1e-10);

    }; // class shift_invert_gso_engine<ms_ttn>

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_SHIFT_INVERT_GSO_ENGINE_HPP_
