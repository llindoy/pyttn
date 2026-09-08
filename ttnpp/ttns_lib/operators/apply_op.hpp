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

#include <memory>
#include <vector>

namespace ttns
{

    //setting options for applying an operator to a ttn
    template <typename T>
    struct apply_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        eval_mode mode = eval_mode::exact;
        std::size_t nbond = 0;
        real_type tol = real_type(0);
        std::size_t nsweeps = 1;
        eval_mode als_guess = eval_mode::none;
        bool full_contraction = false;
        std::size_t nthreads = 1;
        bool force_ttno = false;

        op_ttno_options<T> op_opts = op_ttno_options<T>();
    };

    namespace apply_detail
    {

        //! Contract a ttno onto A
        template <typename T, typename backend>
        void apply_ttno(ttn<T, backend> &A, const sop_operator<T, backend> &W, const apply_options<T> &o)
        {
            ttnExpression<T, backend> expr;
            expr += sop_ttn_contraction<ttn<T, backend>>(W, A);

            expr.mode() = o.mode;
            expr.nbond() = o.nbond;
            expr.tol() = o.tol;
            expr.nsweeps() = o.nsweeps;
            expr.als_guess() = o.als_guess;
            expr.full_contraction() = o.full_contraction;
            expr.nthreads() = o.nthreads;

            ttn<T, backend> B;
            CALL_AND_HANDLE(expr.evaluate(B), "Failed to evaluate the operator application.");

            // ttnExpression leaves the result without an orthogonality centre - unlike
            CALL_AND_HANDLE(B.orthogonalise(), "Failed to orthogonalise after the operator application.");
            A = std::move(B);
        }

    } // namespace apply_detail

    //! Apply a dense operator acting on any number of modes to a state.
    template <typename T, typename backend>
    ttn<T, backend> &apply_operator(ttn<T, backend> &A, const Op<T, backend> &op,
                                    const apply_options<T> &o = apply_options<T>())
    {
        if (op.ndim() <= 2 && !o.force_ttno)
        {
            bool zipup = (o.mode == eval_mode::zipup);
            CALL_AND_RETHROW(A.apply_operator(op, o.tol, o.nbond, zipup));
            return A;
        }

        sop_operator<T, backend> W;
        CALL_AND_HANDLE((W = op_to_ttno<T, backend>(op, A, o.op_opts)), "Failed to build a ttno from the operator.");
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o), "Failed to apply the operator to the state.");
        return A;
    }

    //! Apply an ordered product of operators as a single ttno, in one sweep.
    template <typename T, typename backend>
    ttn<T, backend> &apply_operators(ttn<T, backend> &A, const std::vector<Op<T, backend>> &ops,
                                     const apply_options<T> &o = apply_options<T>())
    {
        if (ops.empty()){return A;}
        if (ops.size() == 1){CALL_AND_RETHROW(return apply_operator(A, ops[0], o));}

        op_layer<T, backend> layer;
        for (const auto &op : ops){CALL_AND_HANDLE(layer.append(op), "Failed to add an operator to the layer.");}

        sop_operator<T, backend> W;
        CALL_AND_HANDLE((W = layer.build(A, o.op_opts)), "Failed to build a ttno from the layer of operators.");
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o), "Failed to apply the layer of operators to the state.");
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

        eval_mode &mode() { return m_opts.mode; }
        const eval_mode &mode() const { return m_opts.mode; }
        size_type &nbond() { return m_opts.nbond; }
        const size_type &nbond() const { return m_opts.nbond; }
        typename apply_options<T>::real_type &tol() { return m_opts.tol; }
        const typename apply_options<T>::real_type &tol() const { return m_opts.tol; }
        size_type &nsweeps() { return m_opts.nsweeps; }
        const size_type &nsweeps() const { return m_opts.nsweeps; }
        eval_mode &als_guess() { return m_opts.als_guess; }
        const eval_mode &als_guess() const { return m_opts.als_guess; }
        bool &full_contraction() { return m_opts.full_contraction; }
        const bool &full_contraction() const { return m_opts.full_contraction; }
        size_type &nthreads() { return m_opts.nthreads; }
        const size_type &nthreads() const { return m_opts.nthreads; }

    protected:
        std::shared_ptr<const ttn<T, backend>> m_state;
        op_layer<T, backend> m_layer;
        apply_options<T> m_opts;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_
