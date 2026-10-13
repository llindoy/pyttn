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

#ifndef PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_

#include "op_to_ttno.hpp"
#include "../ttn/ttnAlgebra/ttnExpression.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <type_traits>
#include <vector>

namespace ttns
{

    //setting options for applying an operator to a ttn
    template <typename T>
    struct apply_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        // the fields shared with ttnExpression/msttnExpression: mode, nbond, tol, intermediate_bond_factor, nsweeps,
        // als_guess, full_contraction, nthreads, decomposition_mode and the randomised settings.  zipup is the default
        // mode here (expression_options's own default is exact): it honours tol/nbond, which eval_mode::exact ignores entirely.
        expression_options<T> expr = []{ expression_options<T> e; e.eval = eval_mode::zipup; return e; }();

        bool force_ttno = false;
        bool restrict_active = true;

        op_ttno_options<T> op_opts = op_ttno_options<T>();
    };

    namespace apply_detail
    {

        // The root of the smallest subtree holding every node flagged active, the deepest node above all of them.
        template <typename T, typename backend>
        std::size_t subtree_root(const ttn<T, backend> &A, const std::vector<bool> &active)
        {
            std::size_t id = 0;
            while (!A[id].is_leaf())
            {
                std::size_t count = 0;
                std::size_t next = id;
                for (std::size_t c = 0; c < A[id].size(); ++c)
                {
                    if (active[A[id][c].id()]){++count; next = A[id][c].id();}
                }
                if (count != 1){break;}
                id = next;
            }
            return id;
        }

        // Contract a ttno onto A, reporting the internal expression's randomised_statistics() through rsvd_stats when that is
        // non-null.  The zipup starts from the state's orthogonality centre, first moved to the node zipup_start chooses among those
        // the operator acts on, and records the centre where it leaves it.  With subtree set, the zipup or cbc acts only on the smallest
        // subtree holding the active nodes, the cbc leaving the orthogonality centre at its root.
        template <typename T, typename backend>
        void apply_ttno(ttn<T, backend> &A, const sop_operator<T, backend> &W, const apply_options<T> &o, const std::vector<bool> *active = nullptr, std::array<std::size_t, 4> *rsvd_stats = nullptr, bool subtree = false)
        {
            const bool has_mask = active != nullptr && !active->empty();
            if (subtree && !has_mask){RAISE_EXCEPTION("Failed to apply a ttno to a subtree.  The nodes it acts on were not given.");}
            if (subtree && o.expr.eval != eval_mode::zipup && o.expr.eval != eval_mode::cbc){RAISE_EXCEPTION("Failed to apply a ttno to a subtree.  Only the zipup and cbc act on a subtree.");}
            const std::size_t top = subtree ? subtree_root(A, *active) : 0;
            const bool zipup = (o.expr.eval == eval_mode::zipup);
            // the nodes the operator leaves alone are isometric towards those it acts on once the zipup's centre lies among them,
            // while the cbc restricts itself to them only on a state canonical about its root
            const bool masked = subtree || (o.restrict_active && has_mask && (zipup || A.is_orthogonalised_at_root()));
            // the zipup starts from the state's orthogonality centre, which is first moved among the nodes it acts on (to the end of
            // their chain when they form one, see zipup_start), and the cbc of a subtree needs every node outside it isometric towards
            // its root
            if (zipup)
            {
                std::vector<bool> region;
                if (masked)
                {
                    region = *active;
                    if (subtree)
                    {
                        for (std::size_t id = 0; id < A.size(); ++id)
                        {
                            std::size_t up = id;
                            // read through a const view: a mutable node access drops the state's recorded orthogonality centre
                            const ttn<T, backend> &cA = A;
                            while (up != top && !cA[up].is_root()){up = cA[up].parent().id();}
                            region[id] = region[id] && up == top;
                        }
                    }
                }
                const std::size_t start = zipup_start(A, region);
                if (!(A.has_orthogonality_centre() && A.orthogonality_centre() == start))
                {
                    CALL_AND_HANDLE(A.set_orthogonality_centre(start), "Failed to move the state's orthogonality centre to the node the zipup starts from.");
                }
            }
            else if (subtree && !(A.has_orthogonality_centre() && A.orthogonality_centre() == top))
            {
                CALL_AND_HANDLE(A.set_orthogonality_centre(top), "Failed to move the state's orthogonality centre to the root of the subtree the operator acts on.");
            }
            // the zipup and cbc update the nodes they act on in place, leaving every other node where it is
            const bool in_place = (o.expr.eval == eval_mode::zipup || o.expr.eval == eval_mode::cbc);

            ttnExpression<T, backend> expr;
            sop_ttn_contraction<ttn<T, backend>> term(W, A);
            if (masked)
            {
                term.set_active_mask(*active);
            }
            expr += term;
            expr.subtree_root() = top;

            // o.expr has no backend of its own, so a randomised_max_fraction the caller left at the "use the backend
            // default" sentinel must not overwrite the default this fresh expression already resolved against its own backend
            typename apply_options<T>::real_type resolved_max_fraction = expr.randomised_max_fraction();
            expr.options() = o.expr;
            if (o.expr.rsvd_max_fraction < typename apply_options<T>::real_type(0)){expr.randomised_max_fraction() = resolved_max_fraction;}
            // the state's own truncation settings carry into the evaluation
            expr.truncation_mode() = A.orthogonality_engine().truncation_mode();
            expr.minimum_truncated_bond() = A.minimum_truncated_bond();

            if (in_place)
            {
                CALL_AND_HANDLE(expr.evaluate(A), "Failed to evaluate the operator application.");
                // the zipup has recorded the centre where it left it
                if (!zipup){A.force_set_orthogonality_centre(top);}
            }
            else
            {
                ttn<T, backend> B;
                CALL_AND_HANDLE(expr.evaluate(B), "Failed to evaluate the operator application.");
                B.set_minimum_truncated_bond(A.minimum_truncated_bond());
                B.orthogonality_engine().truncation_mode() = A.orthogonality_engine().truncation_mode();
                CALL_AND_HANDLE(B.orthogonalise(), "Failed to orthogonalise after the operator application.");
                A = std::move(B);
            }
            if (rsvd_stats != nullptr)
            {
                auto stats = expr.randomised_statistics();
                std::copy(stats.begin(), stats.end(), rsvd_stats->begin());
            }
            // the assignment keeps A's own orthogonality engine, which holds the running total of the randomised decomposition counts
            A.orthogonality_engine().accumulate_randomised_stats(expr.randomised_statistics());
        }

        // If the op layer is a product of one body terms
        template <typename T, typename backend>
        bool is_disjoint_one_body_layer(const std::vector<Op<T, backend>> &ops)
        {
            std::vector<std::size_t> modes;
            modes.reserve(ops.size());
            for (const auto &op : ops)
            {
                if (op.ndim() != 1){return false;}
                modes.push_back(op.indices()[0]);
            }
            std::sort(modes.begin(), modes.end());
            return std::adjacent_find(modes.begin(), modes.end()) == modes.end();
        }

        // Whether the one-body matrix M is unitary
        template <typename T, typename backend>
        bool is_unitary(const linalg::matrix<T, backend> &M)
        {
            using size_type = typename linalg::traits<backend>::size_type;
            using real_type = typename linalg::get_real_type<T>::type;
            size_type d = M.shape(0);
            linalg::matrix<T, backend> gram = linalg::adjoint(M) * M;
            real_type frob2 = std::real(linalg::dot_product(linalg::conj(gram.reinterpret_shape(d * d)), gram.reinterpret_shape(d * d)));
            real_type tr = std::real(linalg::trace(gram));
            real_type err2 = frob2 - real_type(2) * tr + real_type(d);
            return std::abs(err2) < real_type(1e-10) * (real_type(d) + real_type(1));
        }

        //! Apply a layer of  one body operators
        template <typename T, typename backend>
        void apply_product_operator_layer(ttn<T, backend> &A, const std::vector<Op<T, backend>> &ops)
        {
            product_operator<T, backend> prod;
            bool all_unitary = true;
            for (const auto &op : ops)
            {
                CALL_AND_HANDLE(prod.mode_operators().push_back(site_operator<T, backend>(ops::dense_matrix_operator<T, backend>(op.matrix()), op.indices()[0])), "Failed to add a one body factor to the product operator.");
                if (all_unitary){all_unitary = is_unitary(op.matrix());}
            }

            CALL_AND_HANDLE(A.apply_product_operator(prod, false), "Failed to apply the disjoint one body layer to the state.");
            if (all_unitary){A.force_set_orthogonality_centre(0);}
            else{CALL_AND_HANDLE(A.set_orthogonality_centre(0), "Failed to restore the root orthogonality centre after a disjoint one body layer.");}
        }

        // Point a state's own decomposition engine at an application's settings for as long as the
        // application runs in place on it, restoring them afterwards.
        template <typename T, typename backend>
        class decomposition_scope
        {
        public:
            using real_type = typename apply_options<T>::real_type;
            using orth_type = typename std::remove_reference<decltype(std::declval<ttn<T, backend> &>().orthogonality_engine())>::type;
            using engine_type = typename std::remove_reference<decltype(std::declval<orth_type &>().eng())>::type;
            using size_type = typename engine_type::size_type;

            decomposition_scope(ttn<T, backend> &A, const apply_options<T> &o) : m_orth(A.orthogonality_engine())
            {
                engine_type &e = m_orth.eng();
                m_dmode = m_orth.decomposition_mode();
                m_min_dim = e.randomised_min_dimension();
                m_max_fraction = e.randomised_max_fraction();
                m_oversampling = e.randomised_oversampling();
                m_power_iterations = e.randomised_power_iterations();
                m_cap_factor = e.randomised_cap_factor();

                m_orth.decomposition_mode() = o.expr.dmode;
                e.randomised_min_dimension() = static_cast<size_type>(o.expr.rsvd_min_dim);
                if (o.expr.rsvd_max_fraction >= real_type(0)){e.randomised_max_fraction() = o.expr.rsvd_max_fraction;}
                e.randomised_oversampling() = static_cast<size_type>(o.expr.rsvd_p);
                e.randomised_power_iterations() = static_cast<size_type>(o.expr.rsvd_q);
                e.randomised_cap_factor() = o.expr.rsvd_cap_factor;
            }

            ~decomposition_scope()
            {
                engine_type &e = m_orth.eng();
                m_orth.decomposition_mode() = m_dmode;
                e.randomised_min_dimension() = m_min_dim;
                e.randomised_max_fraction() = m_max_fraction;
                e.randomised_oversampling() = m_oversampling;
                e.randomised_power_iterations() = m_power_iterations;
                e.randomised_cap_factor() = m_cap_factor;
            }

            decomposition_scope(const decomposition_scope &) = delete;
            decomposition_scope &operator=(const decomposition_scope &) = delete;

        protected:
            orth_type &m_orth;
            orthogonality::decomposition_mode m_dmode;
            size_type m_min_dim;
            real_type m_max_fraction;
            size_type m_oversampling;
            size_type m_power_iterations;
            real_type m_cap_factor;
        };

        template <typename T>
        op_ttno_options<T> op_opts_for_mode(const apply_options<T> &o)
        {
            op_ttno_options<T> opts = o.op_opts;
            if (o.expr.eval == eval_mode::als){opts.dense = false;}
            return opts;
        }

    } // namespace apply_detail

    // Apply a dense operator acting on any number of modes to a state.  rsvd_stats, when non-null,
    // receives the randomised_statistics() of the ttnExpression the application builds, and is left
    // untouched by the in-place one-body and exact two-body routes, which build no expression.  A lone
    // two-body operator is zipped up or compressed on the subtree between the two nodes it acts on.
    template <typename T, typename backend>
    ttn<T, backend> &apply_operator(ttn<T, backend> &A, const Op<T, backend> &op,
                                    const apply_options<T> &o = apply_options<T>(),
                                    std::array<std::size_t, 4> *rsvd_stats = nullptr)
    {
        if (!o.force_ttno && (op.ndim() == 1 || (op.ndim() == 2 && o.expr.eval == eval_mode::exact)))
        {
            apply_detail::decomposition_scope<T, backend> _dscope(A, o);
            CALL_AND_RETHROW(A.apply_operator(op));
            return A;
        }

        sop_operator<T, backend> W;
        std::vector<bool> active;
        CALL_AND_HANDLE((W = op_to_ttno<T, backend>(op, A, apply_detail::op_opts_for_mode(o), &active)), "Failed to build a ttno from the operator.");
        const bool subtree = !o.force_ttno && op.ndim() == 2 && (o.expr.eval == eval_mode::zipup || o.expr.eval == eval_mode::cbc);
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o, &active, rsvd_stats, subtree), "Failed to apply the operator to the state.");
        return A;
    }

    // Apply an ordered product of operators as a single ttno, in one sweep.  See apply_operator for
    // what rsvd_stats receives, and for the routes that leave it untouched.
    template <typename T, typename backend>
    ttn<T, backend> &apply_operators(ttn<T, backend> &A, const std::vector<Op<T, backend>> &ops,
                                     const apply_options<T> &o = apply_options<T>(),
                                     std::array<std::size_t, 4> *rsvd_stats = nullptr)
    {
        if (ops.empty()){return A;}
        if (ops.size() == 1){CALL_AND_RETHROW(return apply_operator(A, ops[0], o, rsvd_stats));}

        if (!o.force_ttno && apply_detail::is_disjoint_one_body_layer(ops))
        {
            apply_detail::decomposition_scope<T, backend> _dscope(A, o);
            CALL_AND_RETHROW(apply_detail::apply_product_operator_layer(A, ops));
            return A;
        }

        op_layer<T, backend> layer;
        for (const auto &op : ops){CALL_AND_HANDLE(layer.append(op), "Failed to add an operator to the layer.");}

        sop_operator<T, backend> W;
        std::vector<bool> active;
        CALL_AND_HANDLE((W = layer.build(A, apply_detail::op_opts_for_mode(o), &active)), "Failed to build a ttno from the layer of operators.");
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o, &active, rsvd_stats), "Failed to apply the layer of operators to the state.");
        return A;
    }

    //A lazy class for storing the application of an operator to a TTN.
    template <typename T, typename backend>
    class op_application
    {
    public:
        using size_type = std::size_t;

        op_application() {}

        op_application(const ttn<T, backend> &A, const Op<T, backend> &op)
            : m_state(std::make_shared<const ttn<T, backend>>(A))
        {
            CALL_AND_HANDLE(m_layer.append(op), "Failed to start an operator application.");
        }

        explicit op_application(const ttn<T, backend> &A)
            : m_state(std::make_shared<const ttn<T, backend>>(A)) {}

        op_application &append(const Op<T, backend> &op)
        {
            CALL_AND_HANDLE(m_layer.append(op), "Failed to add an operator to a deferred application.");
            return *this;
        }

        void evaluate(ttn<T, backend> &r) const
        {
            ASSERT(m_state != nullptr, "Failed to evaluate a deferred operator application.  No state is bound.");
            r = *m_state;
            m_rsvd_stats = {{0, 0, 0, 0}};
            CALL_AND_HANDLE(apply_operators(r, m_layer.operators(), m_opts, &m_rsvd_stats), "Failed to evaluate a deferred operator application.");
        }

        ttn<T, backend> evaluate() const
        {
            ttn<T, backend> r;
            CALL_AND_RETHROW(evaluate(r));
            return r;
        }

        size_type size() const { return m_layer.size(); }
        const op_layer<T, backend> &layer() const { return m_layer; }

        // Build the layer's ttno without applying it
        sop_operator<T, backend> ttno() const
        {
            ASSERT(m_state != nullptr, "Failed to build the ttno of a deferred operator application.  No state is bound.");
            CALL_AND_RETHROW(return m_layer.build(*m_state, m_opts.op_opts));
        }

        apply_options<T> &options() { return m_opts; }
        const apply_options<T> &options() const { return m_opts; }

        eval_mode &mode() { return m_opts.expr.eval; }
        const eval_mode &mode() const { return m_opts.expr.eval; }
        size_type &nbond() { return m_opts.expr.nbond; }
        const size_type &nbond() const { return m_opts.expr.nbond; }
        typename apply_options<T>::real_type &tol() { return m_opts.expr.tol; }
        const typename apply_options<T>::real_type &tol() const { return m_opts.expr.tol; }
        typename apply_options<T>::real_type &intermediate_bond_factor() { return m_opts.expr.inter_bond_factor; }
        const typename apply_options<T>::real_type &intermediate_bond_factor() const { return m_opts.expr.inter_bond_factor; }
        size_type &nsweeps() { return m_opts.expr.nsweeps; }
        const size_type &nsweeps() const { return m_opts.expr.nsweeps; }
        eval_mode &als_guess() { return m_opts.expr.als_guess; }
        const eval_mode &als_guess() const { return m_opts.expr.als_guess; }
        bool &full_contraction() { return m_opts.expr.full_contraction; }
        const bool &full_contraction() const { return m_opts.expr.full_contraction; }
        size_type &nthreads() { return m_opts.expr.nthreads; }
        const size_type &nthreads() const { return m_opts.expr.nthreads; }
        bool &restrict_active() { return m_opts.restrict_active; }
        const bool &restrict_active() const { return m_opts.restrict_active; }
        orthogonality::decomposition_mode &decomposition_mode() { return m_opts.expr.dmode; }
        const orthogonality::decomposition_mode &decomposition_mode() const { return m_opts.expr.dmode; }
        size_type &randomised_min_dimension() { return m_opts.expr.rsvd_min_dim; }
        const size_type &randomised_min_dimension() const { return m_opts.expr.rsvd_min_dim; }
        typename apply_options<T>::real_type &randomised_max_fraction() { return m_opts.expr.rsvd_max_fraction; }
        const typename apply_options<T>::real_type &randomised_max_fraction() const { return m_opts.expr.rsvd_max_fraction; }
        size_type &randomised_oversampling() { return m_opts.expr.rsvd_p; }
        const size_type &randomised_oversampling() const { return m_opts.expr.rsvd_p; }
        size_type &randomised_power_iterations() { return m_opts.expr.rsvd_q; }
        const size_type &randomised_power_iterations() const { return m_opts.expr.rsvd_q; }
        typename apply_options<T>::real_type &randomised_cap_factor() { return m_opts.expr.rsvd_cap_factor; }
        const typename apply_options<T>::real_type &randomised_cap_factor() const { return m_opts.expr.rsvd_cap_factor; }

        // Accept/decline/retry/skip counts of decomposition_mode::randomised on the most recent evaluate().
        const std::array<size_type, 4> &randomised_statistics() const { return m_rsvd_stats; }
        void reset_randomised_statistics() { m_rsvd_stats = {{0, 0, 0, 0}}; }

    protected:
        std::shared_ptr<const ttn<T, backend>> m_state;
        op_layer<T, backend> m_layer;
        apply_options<T> m_opts;
        mutable std::array<size_type, 4> m_rsvd_stats{{0, 0, 0, 0}};
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_
