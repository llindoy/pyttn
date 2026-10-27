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

        // the settings shared with ttnExpression/msttnExpression: mode, the truncation targets, intermediate_bond_factor, the als
        // settings, full_contraction, nthreads, decomposition_mode and the randomised settings.  zipup is the default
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

        // The nodes flagged in active that lie in the subtree rooted at top
        template <typename T, typename backend>
        std::vector<bool> subtree_mask(const ttn<T, backend> &A, const std::vector<bool> &active, std::size_t top)
        {
            std::vector<bool> region = active;
            for (std::size_t id = 0; id < A.size(); ++id)
            {
                std::size_t up = id;
                while (up != top && !A[up].is_root()){up = A[up].parent().id();}
                region[id] = region[id] && up == top;
            }
            return region;
        }

        // Move A's orthogonality centre to node c, unless it is there already
        template <typename T, typename backend>
        void place_centre(ttn<T, backend> &A, std::size_t c)
        {
            if (!(A.has_orthogonality_centre() && A.orthogonality_centre() == c)){CALL_AND_HANDLE(A.set_orthogonality_centre(c), "Failed to move the state's orthogonality centre to where the application starts.");}
        }

        // A's own decomposition settings with an application's decomposition mode and randomised settings
        template <typename T, typename backend>
        orthogonality::decomposition_settings<typename apply_options<T>::real_type> application_decomposition(const ttn<T, backend> &A, const apply_options<T> &o)
        {
            auto s = A.orthogonality_engine().settings();
            s.dmode = o.expr.decomp.dmode;
            s.rsvd = o.expr.decomp.rsvd;
            return s;
        }

        // Contract a ttno onto A.  The zipup starts from the state's orthogonality centre, first moved to the node zipup_start chooses among those
        // the operator acts on, and records the centre where it leaves it.  With subtree set, the zipup or cbc acts only on the smallest
        // subtree holding the active nodes, the cbc leaving the orthogonality centre at its root.
        template <typename T, typename backend>
        void apply_ttno(ttn<T, backend> &A, const sop_operator<T, backend> &W, const apply_options<T> &o, const std::vector<bool> *active = nullptr, bool subtree = false)
        {
            const bool has_mask = active != nullptr && !active->empty();
            if (subtree && !has_mask){RAISE_EXCEPTION("Failed to apply a ttno to a subtree.  The nodes it acts on were not given.");}
            if (subtree && o.expr.eval != eval_mode::zipup && o.expr.eval != eval_mode::cbc){RAISE_EXCEPTION("Failed to apply a ttno to a subtree.  Only the zipup and cbc act on a subtree.");}
            const std::size_t top = subtree ? subtree_root(A, *active) : 0;
            const bool zipup = (o.expr.eval == eval_mode::zipup);
            // the zipup and cbc update the nodes they act on in place, leaving every other node where it is
            const bool in_place = zipup || o.expr.eval == eval_mode::cbc;
            // the nodes the operator leaves alone are isometric towards those it acts on once the zipup's centre lies among them,
            // while the cbc restricts itself to them only on a state canonical about its root
            const bool masked = subtree || (o.restrict_active && has_mask && (zipup || A.is_orthogonalised_at_root()));
            // the zipup starts from the state's orthogonality centre, first moved among the nodes it acts on (to the end of their chain
            // when they form one, see zipup_start); the cbc of a subtree needs every node outside it isometric towards its root.  The
            // region is read through a const view, as a mutable node access drops the state's recorded orthogonality centre.
            const ttn<T, backend> &cA = A;
            if (zipup){place_centre(A, zipup_start(A, !masked ? std::vector<bool>() : subtree ? subtree_mask(cA, *active, top) : *active));}
            else if (subtree){place_centre(A, top);}

            ttnExpression<T, backend> expr;
            sop_ttn_contraction<ttn<T, backend>> term(W, A);
            if (masked)
            {
                term.set_active_mask(*active);
            }
            expr += term;
            expr.subtree_root() = top;

            // the caller's settings, the state's own truncation settings carrying into the evaluation, and a randomised max_fraction
            // left at its default resolved against this backend
            expr.options() = o.expr;
            expr.options().decomp = application_decomposition(A, o);
            expr.options().decomp.rsvd = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>::resolved(o.expr.decomp.rsvd);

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
        }

        // If the op layer is a product of one body terms
        template <typename T, typename backend>
        bool is_disjoint_one_body_layer(const Op<T, backend> *ops, std::size_t n)
        {
            std::vector<std::size_t> modes;
            modes.reserve(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                if (ops[i].ndim() != 1){return false;}
                modes.push_back(ops[i].indices()[0]);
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
        void apply_product_operator_layer(ttn<T, backend> &A, const Op<T, backend> *ops, std::size_t n)
        {
            product_operator<T, backend> prod;
            bool all_unitary = true;
            for (std::size_t i = 0; i < n; ++i)
            {
                const auto &op = ops[i];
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

            decomposition_scope(ttn<T, backend> &A, const apply_options<T> &o) : m_orth(A.orthogonality_engine()), m_prev(m_orth.settings())
            {
                m_orth.set_settings(application_decomposition(A, o));
            }
            ~decomposition_scope(){m_orth.set_settings(m_prev);}

            decomposition_scope(const decomposition_scope &) = delete;
            decomposition_scope &operator=(const decomposition_scope &) = delete;

        protected:
            orth_type &m_orth;
            orthogonality::decomposition_settings<real_type> m_prev;
        };

        template <typename T>
        op_ttno_options<T> op_opts_for_mode(const apply_options<T> &o)
        {
            op_ttno_options<T> opts = o.op_opts;
            if (o.expr.eval == eval_mode::als){opts.dense = false;}
            return opts;
        }

    } // namespace apply_detail

    namespace apply_detail
    {
        // Apply the n operators ops, in order, as one application.  In place where no ttno is needed: a lone one-body operator, a
        // lone two-body operator applied exactly, or one-body operators on distinct modes.  Otherwise as one ttno, a lone two-body
        // operator being zipped up or compressed on the subtree between the two nodes it acts on.
        template <typename T, typename backend>
        void apply_ops(ttn<T, backend> &A, const Op<T, backend> *ops, std::size_t n, const apply_options<T> &o)
        {
            if (n == 0){return;}
            const bool lone = n == 1;
            if (!o.force_ttno)
            {
                const bool lone_in_place = lone && (ops[0].ndim() == 1 || (ops[0].ndim() == 2 && o.expr.eval == eval_mode::exact));
                if (lone_in_place || (!lone && is_disjoint_one_body_layer(ops, n)))
                {
                    decomposition_scope<T, backend> _dscope(A, o);
                    if (lone_in_place){CALL_AND_RETHROW(A.apply_operator(ops[0]));}
                    else{CALL_AND_RETHROW(apply_product_operator_layer(A, ops, n));}
                    return;
                }
            }

            sop_operator<T, backend> W;
            std::vector<bool> active;
            if (lone){CALL_AND_HANDLE((W = op_to_ttno<T, backend>(ops[0], A, op_opts_for_mode(o), &active)), "Failed to build a ttno from the operator.");}
            else
            {
                op_layer<T, backend> layer;
                for (std::size_t i = 0; i < n; ++i){CALL_AND_HANDLE(layer.append(ops[i]), "Failed to add an operator to the layer.");}
                CALL_AND_HANDLE((W = layer.build(A, op_opts_for_mode(o), &active)), "Failed to build a ttno from the layer of operators.");
            }
            const bool subtree = !o.force_ttno && lone && ops[0].ndim() == 2 && (o.expr.eval == eval_mode::zipup || o.expr.eval == eval_mode::cbc);
            CALL_AND_HANDLE(apply_ttno(A, W, o, &active, subtree), "Failed to apply the operators to the state.");
        }
    } // namespace apply_detail

    // Apply a dense operator acting on any number of modes to a state
    template <typename T, typename backend>
    ttn<T, backend> &apply_operator(ttn<T, backend> &A, const Op<T, backend> &op, const apply_options<T> &o = apply_options<T>())
    {
        CALL_AND_RETHROW(apply_detail::apply_ops(A, &op, 1, o));
        return A;
    }

    // Apply an ordered product of operators as a single ttno, in one sweep
    template <typename T, typename backend>
    ttn<T, backend> &apply_operators(ttn<T, backend> &A, const std::vector<Op<T, backend>> &ops, const apply_options<T> &o = apply_options<T>())
    {
        CALL_AND_RETHROW(apply_detail::apply_ops(A, ops.data(), ops.size(), o));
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
            CALL_AND_HANDLE(apply_operators(r, m_layer.operators(), m_opts), "Failed to evaluate a deferred operator application.");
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

    protected:
        std::shared_ptr<const ttn<T, backend>> m_state;
        op_layer<T, backend> m_layer;
        apply_options<T> m_opts;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_
