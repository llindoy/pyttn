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
#include <memory>
#include <vector>

namespace ttns
{

    //setting options for applying an operator to a ttn
    template <typename T>
    struct apply_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        // zipup by default: it honours tol/nbond, which eval_mode::exact ignores entirely
        eval_mode mode = eval_mode::zipup;
        std::size_t nbond = 0;
        real_type tol = real_type(0);
        std::size_t nsweeps = 1;
        eval_mode als_guess = eval_mode::none;
        bool full_contraction = false;
        std::size_t nthreads = 1;
        bool force_ttno = false;

        // Restrict the zipup/cbc/exact passes to the nodes the ttno actually acts on (those
        // with op_to_ttno.hpp's nacted[id] > 0), copying every other node verbatim from the
        // input rather than running it through the merge/decomposition machinery.  Only ever
        // takes effect when the input is root-canonical (checked in apply_detail::apply_ttno);
        // otherwise, or with this off, the evaluation is exactly today's unconditional
        // per-node sweep.  On by default; the switch exists to A/B the restriction against the
        // unrestricted path, not for routine use.
        bool restrict_active = true;

        op_ttno_options<T> op_opts = op_ttno_options<T>();
    };

    namespace apply_detail
    {

        //! Debug-only check that every non-root node of A is parent-isometric, i.e.
        //! as_matrix()^H * as_matrix() == I.  Compiles to an empty function unless
        //! DEBUG is defined (mirroring the project's ASSERT convention), so it costs
        //! nothing in release builds.  Used to validate the precondition under which
        //! apply_ttno replaces a full orthogonalisation sweep with just setting the
        //! orthogonality-centre flag at the root: zipup's pass A and cbc's pass C
        //! both already leave every non-root node in this state (they store the
        //! isometry U / Q from their own decomposition directly into the node).
        template <typename T, typename backend>
        void assert_parent_isometric(const ttn<T, backend> &A)
        {
#ifdef DEBUG
            using size_type = typename ttn<T, backend>::size_type;
            using real_type = typename linalg::get_real_type<T>::type;
            for (size_type i = 0; i < A.ntensors(); ++i)
            {
                const auto &node = A[i];
                if (node.is_root()){continue;}
                const auto &m = node.dataview(0).as_matrix();
                size_type n = m.shape(1);
                linalg::matrix<T, backend> gram = linalg::adjoint(m) * m;
                // ||gram - I||_F^2 = ||gram||_F^2 - 2*Re(trace(gram)) + n, avoiding any
                // need to materialise an identity matrix on either backend.
                real_type frob2 = std::real(linalg::dot_product(linalg::conj(gram.reinterpret_shape(n * n)), gram.reinterpret_shape(n * n)));
                real_type tr = std::real(linalg::trace(gram));
                real_type err2 = frob2 - real_type(2) * tr + real_type(n);
                ASSERT(std::abs(err2) < real_type(1e-8) * (real_type(n) + real_type(1)), "Node is not parent-isometric after a zipup/cbc operator application.  The redundant post-application orthogonalisation was skipped based on a violated precondition.");
            }
#endif
        }

        //! Contract a ttno onto A.  `active`, when given, is op_to_ttno.hpp's own per-node mask
        //! (nacted[id] > 0) computed as a byproduct of building W - passing it through lets the
        //! zipup/cbc/exact passes skip every node the ttno leaves untouched.  Only actually
        //! applied when o.restrict_active is set and A is root-canonical: every non-root node
        //! of a root-canonical ttn is already parent-isometric, so at an untouched node the
        //! merge/decomposition the restriction skips would - up to the isometry's own gauge
        //! freedom, see set_active_mask above - just have reproduced that node's own tensor;
        //! skipping it outright is exact up to that same gauge.  If the precondition does not
        //! hold (or no mask was requested, or the option is off), the term's mask is simply
        //! never set, its is_node_active() default stays "always true", and every downstream
        //! pass runs its full, unconditional sweep exactly as before.
        template <typename T, typename backend>
        void apply_ttno(ttn<T, backend> &A, const sop_operator<T, backend> &W, const apply_options<T> &o, const std::vector<bool> *active = nullptr)
        {
            ttnExpression<T, backend> expr;
            sop_ttn_contraction<ttn<T, backend>> term(W, A);
            if (o.restrict_active && active != nullptr && !active->empty() && A.is_orthogonalised_at_root())
            {
                term.set_active_mask(*active);
            }
            expr += term;

            expr.mode() = o.mode;
            expr.nbond() = o.nbond;
            expr.tol() = o.tol;
            expr.nsweeps() = o.nsweeps;
            expr.als_guess() = o.als_guess;
            expr.full_contraction() = o.full_contraction;
            expr.nthreads() = o.nthreads;
            // the state's own truncation settings carry into the evaluation, as its residency policy does
            expr.truncation_mode() = A.orthogonality_engine().truncation_mode();
            expr.minimum_truncated_bond() = A.minimum_truncated_bond();

            ttn<T, backend> B;
            CALL_AND_HANDLE(expr.evaluate(B), "Failed to evaluate the operator application.");
            B.set_minimum_truncated_bond(A.minimum_truncated_bond());
            B.orthogonality_engine().truncation_mode() = A.orthogonality_engine().truncation_mode();

            if (o.mode == eval_mode::zipup || o.mode == eval_mode::cbc)
            {
                // Pass A (zipup) stores its truncating SVD's U directly into every
                // non-root node; CBC's pass C likewise stores the isometry Q from its
                // final decomposition.  Either way the result is already parent-
                // isometric everywhere but the root, so a full B.orthogonalise() sweep
                // (which would re-derive exactly that) is redundant - only the
                // orthogonality-centre bookkeeping needs to be set.
                CALL_AND_HANDLE(assert_parent_isometric(B), "Parent-isometry precondition check failed after zipup/cbc operator application.");
                B.force_set_orthogonality_centre(0);
            }
            else
            {
                // exact/als give no such guarantee, so they keep the full sweep.
                CALL_AND_HANDLE(B.orthogonalise(), "Failed to orthogonalise after the operator application.");
            }
            A = std::move(B);
        }

        //! Whether every operator in `ops` is one-body and targets a distinct mode.
        //! When true, `op_layer::fuse_clusters` (`op_to_ttno.hpp`) would put every
        //! operator in its own singleton, bond-1 cluster - the whole TTNO
        //! construction (`build`, `decompose_op`, `assemble_ttno`) and its
        //! `ttnExpression` evaluation degenerate to nothing more than the plain
        //! one-body update already available on `ttn`.  This check is O(G log G)
        //! and touches only `Op::ndim()`/`indices()`, so it is cheap even when it
        //! declines (some multi-body operator, or two operators sharing a mode -
        //! that case is left to the TTNO path, which already fuses and multiplies
        //! same-mode operators together correctly).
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

        //! Whether the (small, square) one-body matrix M is unitary, M^dagger M == I,
        //! to a loose tolerance.  Backend-generic (no host indexing): computes
        //! ||M^dagger M - I||_F^2 = ||M^dagger M||_F^2 - 2*Re(trace(M^dagger M)) + d
        //! via dot_product/trace, mirroring apply_detail::assert_parent_isometric's
        //! own trick.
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

        //! Apply a layer of disjoint one-body operators via the plain product-operator
        //! path (no TTNO built at all).  Mathematically exact - the operators commute
        //! (disjoint support) so the application order does not matter, and a one-body
        //! operator can never need truncation (no bond dimension can change) - but not
        //! bit-identical to the TTNO route (a different contraction order).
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
            // shift_orthogonality=false: a one-body operator's result never depends on
            // the orthogonality centre (the leaf-local matrix multiply that applies it
            // is agnostic to gauge, and it cannot need truncation either way), so
            // paying for a real per-factor shift - up to G of them, each an O(path
            // length) sweep of QR/SVD bond shifts - would burn exactly the cost this
            // short circuit exists to avoid, for a bookkeeping flag nothing here reads.
            CALL_AND_HANDLE(A.apply_product_operator(prod, false), "Failed to apply the disjoint one body layer to the state.");
            if (all_unitary)
            {
                // every factor preserves isometry wherever it lands (unitary M means
                // (M Q)^dagger (M Q) == Q^dagger Q for any Q), so a root-canonical
                // input (the precondition every caller already relies on) is still
                // root-canonical after this layer - only the bookkeeping flag needs
                // setting, matching apply_ttno's postcondition at the same cost C6
                // already established is unnecessary to re-derive.
                A.force_set_orthogonality_centre(0);
            }
            else
            {
                // a non-unitary factor genuinely can break isometry where it lands, so
                // fall back to a real (but singular, not per-factor) re-canonicalisation.
                CALL_AND_HANDLE(A.set_orthogonality_centre(0), "Failed to restore the root orthogonality centre after a disjoint one body layer.");
            }
        }

        //! op_opts with `.dense` forced off for eval_mode::als.  rebuild_mf_indexing
        //! (populating each node's per-term mean-field indexing from its parent's
        //! spf_indexing) cannot run once a node is dense (sttn_node_data::term()
        //! asserts on a dense index) - assemble_ttno replaces it with a width-only
        //! set_dense_mf_width pass instead, mirroring ttn_to_sop.hpp's own opt.dense
        //! handling. The generic sop_environment_traits/mean_field_operator code
        //! that DMRG/TDVP (and, through them, the sweeping-algorithm ALS class) use
        //! is already dense-aware on that reduced information, but ttnExpression's
        //! own eval_mode::als (als_env/als_engine) has never been exercised against
        //! a dense-core TTNO - op_to_ttno is the first producer of one. Rather than
        //! assert that untested combination is safe, keep eval_mode::als on the
        //! pre-existing sparse cores it has always run against.
        template <typename T>
        op_ttno_options<T> op_opts_for_mode(const apply_options<T> &o)
        {
            op_ttno_options<T> opts = o.op_opts;
            if (o.mode == eval_mode::als){opts.dense = false;}
            return opts;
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
        std::vector<bool> active;
        CALL_AND_HANDLE((W = op_to_ttno<T, backend>(op, A, apply_detail::op_opts_for_mode(o), &active)), "Failed to build a ttno from the operator.");
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o, &active), "Failed to apply the operator to the state.");
        return A;
    }

    //! Apply an ordered product of operators as a single ttno, in one sweep.
    template <typename T, typename backend>
    ttn<T, backend> &apply_operators(ttn<T, backend> &A, const std::vector<Op<T, backend>> &ops,
                                     const apply_options<T> &o = apply_options<T>())
    {
        if (ops.empty()){return A;}
        if (ops.size() == 1){CALL_AND_RETHROW(return apply_operator(A, ops[0], o));}

        if (!o.force_ttno && apply_detail::is_disjoint_one_body_layer(ops))
        {
            CALL_AND_RETHROW(apply_detail::apply_product_operator_layer(A, ops));
            return A;
        }

        op_layer<T, backend> layer;
        for (const auto &op : ops){CALL_AND_HANDLE(layer.append(op), "Failed to add an operator to the layer.");}

        sop_operator<T, backend> W;
        std::vector<bool> active;
        CALL_AND_HANDLE((W = layer.build(A, apply_detail::op_opts_for_mode(o), &active)), "Failed to build a ttno from the layer of operators.");
        CALL_AND_HANDLE(apply_detail::apply_ttno(A, W, o, &active), "Failed to apply the layer of operators to the state.");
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
        bool &restrict_active() { return m_opts.restrict_active; }
        const bool &restrict_active() const { return m_opts.restrict_active; }

    protected:
        std::shared_ptr<const ttn<T, backend>> m_state;
        op_layer<T, backend> m_layer;
        apply_options<T> m_opts;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_APPLY_OP_HPP_
