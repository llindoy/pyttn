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

#ifndef PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TTN_EXPRESSION_HPP_
#define PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TTN_EXPRESSION_HPP_

#include <common/zip.hpp>
#include <list>
#include <memory>

#include "ttnExpression.hpp"
#include "../ms_ttn.hpp"
#include "../multiset_ttn_slice.hpp"
#include "../../operators/multiset_sop_operator.hpp"
#include "../../operators/sop_operator.hpp"

namespace ttns
{
    // The multiset analogue of ttnExpression
    template <typename T, typename backend>
    class msttnExpressionTermBase
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;

        msttnExpressionTermBase(const T &coeff) : m_coeff(coeff) {}
        virtual ~msttnExpressionTermBase() = default;

        // the number of sets 
        virtual size_type nset() const = 0;

        virtual bool valid_topology(const ms_ttn<T, backend> &o) const = 0;
        virtual bool valid_topology_and_dimensions(const ms_ttn<T, backend> &o) const = 0;
        virtual void setup_output_network_topology(ms_ttn<T, backend> &o) const = 0;
        virtual void contribute_row(size_type row, ttnExpression<T, backend> &expr) = 0;


        virtual bool residency_policy(std::optional<size_type> &, size_type &) const { return false; }

        const T &coeff() const { return m_coeff; }
        void operator*=(T c) { m_coeff *= c; }
        void operator/=(T c) { m_coeff /= c; }

        virtual std::unique_ptr<msttnExpressionTermBase<T, backend>> clone() const = 0;

    protected:
        T m_coeff;
    };

    // coeff * A for a ms_ttn
    template <typename T, typename backend>
    class ms_ttn_scal_op : public msttnExpressionTermBase<T, backend>
    {
    public:
        using base_type = msttnExpressionTermBase<T, backend>;
        using size_type = typename base_type::size_type;
        using ket_slice_type = multiset_ttn_slice<T, backend, true>;

        ms_ttn_scal_op(const ms_ttn<T, backend> &A, T coeff = T(1.0)) : base_type(coeff), m_ttn_ref(A) {}

        size_type nset() const override { return m_ttn_ref.nset(); }

        bool valid_topology(const ms_ttn<T, backend> &o) const override
        {
            return o.nset() == m_ttn_ref.nset() && has_same_structure(o, m_ttn_ref);
        }
        bool valid_topology_and_dimensions(const ms_ttn<T, backend> &o) const override
        {
            return valid_topology(o) && o.mode_dimensions() == m_ttn_ref.mode_dimensions();
        }
        void setup_output_network_topology(ms_ttn<T, backend> &o) const override
        {
            if (!valid_topology(o))
            {
                o = m_ttn_ref;
            }
        }

        void contribute_row(size_type row, ttnExpression<T, backend> &expr) override
        {
            expr += ttn_scal_op<ket_slice_type>(m_ttn_ref.slice(row), this->m_coeff);
        }

        bool residency_policy(std::optional<size_type> &threshold, size_type &return_threshold) const override
        {
            threshold = m_ttn_ref.explicit_gpu_threshold();
            return_threshold = m_ttn_ref.gpu_return_threshold();
            return true;
        }

        std::unique_ptr<msttnExpressionTermBase<T, backend>> clone() const override
        {
            return std::make_unique<ms_ttn_scal_op<T, backend>>(*this);
        }

    protected:
        const ms_ttn<T, backend> &m_ttn_ref;
    };

    template <typename T, typename backend>
    class ms_sop_ttn_contraction_term : public msttnExpressionTermBase<T, backend>
    {
    public:
        using base_type = msttnExpressionTermBase<T, backend>;
        using size_type = typename base_type::size_type;
        using ket_slice_type = multiset_ttn_slice<T, backend, true>;

        ms_sop_ttn_contraction_term(const multiset_sop_operator<T, backend> &op, const ms_ttn<T, backend> &A, T coeff = T(1.0))
            : base_type(coeff), m_operator(op), m_ttn_ref(A)
        {
        }

        size_type nset() const override { return m_operator.nset(); }

        bool valid_topology(const ms_ttn<T, backend> &o) const override
        {
            return o.nset() == m_ttn_ref.nset() && has_same_structure(o, m_ttn_ref);
        }
        bool valid_topology_and_dimensions(const ms_ttn<T, backend> &o) const override
        {
            return valid_topology(o) && o.mode_dimensions() == m_ttn_ref.mode_dimensions();
        }
        void setup_output_network_topology(ms_ttn<T, backend> &o) const override
        {
            if (!valid_topology(o))
            {
                o = m_ttn_ref;
            }
        }

        void contribute_row(size_type row, ttnExpression<T, backend> &expr) override
        {
            size_type nci = m_operator.nrow(row);
            m_scratch_ops.resize(nci);
            m_scratch_ket_slices.clear();
            m_scratch_ket_slices.reserve(nci);

            for (size_type ci = 0; ci < nci; ++ci)
            {
                size_type col = m_operator.column_index(row, ci);

                typename sop_operator<T, backend>::tree_type cinf_copy;
                CALL_AND_HANDLE(cinf_copy.construct_topology(m_operator.contraction_info()), "Failed to construct topology while materialising a single-set sop_operator from a multiset_sop_operator block.");
                for (auto z : common::zip(cinf_copy, m_operator.contraction_info()))
                {
                    std::get<0>(z)() = std::get<1>(z)()[row][ci];
                }

                m_scratch_ops[ci] = sop_operator<T, backend>(std::move(cinf_copy), m_operator.mode_operators(row, ci), m_operator.Eshift_val(row, ci));

                m_scratch_ket_slices.push_back(m_ttn_ref.slice(col));
                expr += sop_ttn_contraction<ket_slice_type>(m_scratch_ops[ci], m_scratch_ket_slices.back(), this->m_coeff);
            }
        }

        bool residency_policy(std::optional<size_type> &threshold, size_type &return_threshold) const override
        {
            threshold = m_ttn_ref.explicit_gpu_threshold();
            return_threshold = m_ttn_ref.gpu_return_threshold();
            return true;
        }

        std::unique_ptr<msttnExpressionTermBase<T, backend>> clone() const override
        {
            return std::make_unique<ms_sop_ttn_contraction_term<T, backend>>(m_operator, m_ttn_ref, this->m_coeff);
        }

    protected:
        const multiset_sop_operator<T, backend> &m_operator;
        const ms_ttn<T, backend> &m_ttn_ref;
        std::vector<sop_operator<T, backend>> m_scratch_ops;
        std::vector<ket_slice_type> m_scratch_ket_slices;
    };

    template <typename T, typename backend>
    class msttnExpression
    {
    public:
        using term_type = std::unique_ptr<msttnExpressionTermBase<T, backend>>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        msttnExpression() : m_size(0)
        {
            // this expression's backend resolves the "use the backend default" sentinel once, here, exactly as ttnExpression's own default constructor does
            if (m_opts.rsvd_max_fraction < real_type(0))
            {
                m_opts.rsvd_max_fraction = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>::default_randomised_max_fraction();
            }
        }

        msttnExpression(const msttnExpression &other) : m_size(other.m_size), m_opts(other.m_opts)
        {
            for (auto &&term : other.m_terms)
            {
                m_terms.push_back(term->clone());
            }
        }
        msttnExpression(msttnExpression &&other) = default;

        msttnExpression &operator=(const msttnExpression &other)
        {
            if (this != &other)
            {
                m_terms.clear();
                m_size = other.m_size;
                m_opts = other.m_opts;
                for (auto &&term : other.m_terms)
                {
                    m_terms.push_back(term->clone());
                }
            }
            return *this;
        }
        msttnExpression &operator=(msttnExpression &&other) = default;

        template <typename TermType>
        typename std::enable_if<std::is_base_of<msttnExpressionTermBase<T, backend>, TermType>::value, msttnExpression &>::type operator+=(const TermType &term)
        {
            if (m_size == 0)
            {
                m_size = term.nset();
            }
            else
            {
                ASSERT(term.nset() == m_size, "Cannot add term to msttnExpression.  The expression and term do not have the same nset.");
            }
            m_terms.push_back(std::make_unique<TermType>(term));
            return *this;
        }

        template <typename TermType>
        typename std::enable_if<std::is_base_of<msttnExpressionTermBase<T, backend>, TermType>::value, msttnExpression &>::type operator-=(const TermType &term)
        {
            if (m_size == 0)
            {
                m_size = term.nset();
            }
            else
            {
                ASSERT(term.nset() == m_size, "Cannot add term to msttnExpression.  The expression and term do not have the same nset.");
            }
            term_type _term = std::make_unique<TermType>(term);
            _term->operator*=(T(-1.0));
            m_terms.push_back(std::move(_term));
            return *this;
        }

        msttnExpression &operator+=(const msttnExpression &other)
        {
            if (m_size == 0)
            {
                m_size = other.m_size;
            }
            else
            {
                ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot add msttnExpression to msttnExpression.  The two expressions do not have the same nset.");
            }
            for (auto &&term : other.m_terms)
            {
                m_terms.push_back(term->clone());
            }
            return *this;
        }

        msttnExpression &operator-=(const msttnExpression &other)
        {
            if (m_size == 0)
            {
                m_size = other.m_size;
            }
            else
            {
                ASSERT(other.m_size == 0 || other.m_size == m_size, "Cannot subtract msttnExpression from msttnExpression.  The two expressions do not have the same nset.");
            }
            for (auto &&term : other.m_terms)
            {
                term_type _term = term->clone();
                _term->operator*=(T(-1.0));
                m_terms.push_back(std::move(_term));
            }
            return *this;
        }

        msttnExpression &operator*=(T coeff)
        {
            for (auto &&term : m_terms)
            {
                term->operator*=(coeff);
            }
            return *this;
        }

        msttnExpression &operator/=(T coeff)
        {
            for (auto &&term : m_terms)
            {
                term->operator/=(coeff);
            }
            return *this;
        }
        void evaluate(ms_ttn<T, backend> &r) const
        {
            ASSERT(m_terms.size() > 0, "Cannot evaluate an empty msttnExpression.");

            bool preserve_caller_value = (m_opts.eval == eval_mode::als && m_opts.als_guess == eval_mode::none);
            if (preserve_caller_value)
            {
                for (auto &&term : m_terms)
                {
                    ASSERT(term->valid_topology_and_dimensions(r), "Cannot fit msttnExpression to the provided ms_ttn trial for eval_mode::als (als_guess is eval_mode::none, so the trial's own topology, nset and physical dimensions must already match every term).");
                }
            }
            else
            {
                size_type index = 0;
                for (auto &&term : m_terms)
                {
                    if (index == 0)
                    {
                        term->setup_output_network_topology(r);
                    }
                    else
                    {
                        ASSERT(term->valid_topology(r), "The terms do not all generate a ms_ttn with the same topology/nset.");
                    }
                    ++index;
                }
            }

            ASSERT(r.nset() == m_size, "Failed to evaluate msttnExpression.  Output ms_ttn does not have a compatible number of sets.");
            if (!r.explicit_gpu_threshold())
            {
                std::optional<size_type> threshold;
                size_type return_threshold = 0;
                for (auto &&term : m_terms)
                {
                    if (term->residency_policy(threshold, return_threshold))
                    {
                        r.residency_policy(threshold, return_threshold);
                        break;
                    }
                }
            }
            r.apply_residency_policy();

            // the zipup of every row keeps the centre its operands share, which the result records as its orthogonality centre
            bool centred = (m_opts.eval == eval_mode::zipup);
            size_type centre = 0;
            for (size_type row = 0; row < m_size; ++row)
            {
                ttnExpression<T, backend> expr;
                for (auto &&term : m_terms)
                {
                    term->contribute_row(row, expr);
                }

                // every expression setting (mode, tol/nbond, truncation/decomposition settings, ...)
                // carries into each row's own ttnExpression unchanged
                expr.options() = m_opts;

                if (m_opts.eval == eval_mode::als)
                {
                    ttn<T, backend> trial;
                    if (m_opts.als_guess == eval_mode::none)
                    {
                        trial = r.slice(row);
                    }
                    CALL_AND_HANDLE(expr.evaluate(trial), "Failed to evaluate msttnExpression (ALS mode) for one row.");
                    auto out_slice = r.slice(row);
                    out_slice = trial;
                }
                else
                {
                    auto out_slice = r.slice(row);
                    CALL_AND_HANDLE(expr.evaluate(out_slice), "Failed to evaluate msttnExpression into output ms_ttn.");
                    size_type row_centre = 0;
                    if (centred){centred = expr.recorded_centre(row_centre) && (row == 0 || row_centre == centre);}
                    centre = row_centre;
                }
            }
            // rows that do not all leave their centre at one node leave the result without one
            if (centred){r.force_set_orthogonality_centre(centre);}
            else if (m_opts.eval == eval_mode::zipup){r.reset_orthogonality_centre();}

            // the ALS branch writes each row by assigning into a slice, which bypasses ttnExpression::evaluate's own refresh, so recompute the result's true dimensions and clear its frozen flags once here.
            CALL_AND_HANDLE(r.refresh_true_dims_and_unfreeze(), "Failed to refresh the true dimensions and unfreeze the nodes of the result ms_ttn after evaluating a msttnExpression into it.");
        }

        const eval_mode &mode() const { return m_opts.eval; }
        eval_mode &mode() { return m_opts.eval; }

        const size_type &nsweeps() const { return m_opts.nsweeps; }
        size_type &nsweeps() { return m_opts.nsweeps; }

        const real_type &tol() const { return m_opts.tol; }
        real_type &tol() { return m_opts.tol; }

        const size_type &nbond() const { return m_opts.nbond; }
        size_type &nbond() { return m_opts.nbond; }

        const eval_mode &als_guess() const { return m_opts.als_guess; }
        eval_mode &als_guess() { return m_opts.als_guess; }

        bool &full_contraction() { return m_opts.full_contraction; }
        const bool &full_contraction() const { return m_opts.full_contraction; }

        size_type &nthreads() { return m_opts.nthreads; }
        const size_type &nthreads() const { return m_opts.nthreads; }

        const orthogonality::truncation_mode &truncation_mode() const { return m_opts.trunc_mode; }
        orthogonality::truncation_mode &truncation_mode() { return m_opts.trunc_mode; }
        const size_type &minimum_truncated_bond() const { return m_opts.min_bond; }
        size_type &minimum_truncated_bond() { return m_opts.min_bond; }
        const bool &relative_truncation() const { return m_opts.rel_truncate; }
        bool &relative_truncation() { return m_opts.rel_truncate; }
        const bool &truncation_sweep() const { return m_opts.truncation_sweep; }
        bool &truncation_sweep() { return m_opts.truncation_sweep; }
        const bool &operator_weights() const { return m_opts.operator_weights; }
        bool &operator_weights() { return m_opts.operator_weights; }
        const bool &tree_zipup() const { return m_opts.use_tree_zipup; }
        bool &tree_zipup() { return m_opts.use_tree_zipup; }
        const real_type &intermediate_bond_factor() const { return m_opts.inter_bond_factor; }
        real_type &intermediate_bond_factor() { return m_opts.inter_bond_factor; }
        const orthogonality::decomposition_mode &decomposition_mode() const { return m_opts.dmode; }
        orthogonality::decomposition_mode &decomposition_mode() { return m_opts.dmode; }
        const size_type &randomised_min_dimension() const { return m_opts.rsvd_min_dim; }
        size_type &randomised_min_dimension() { return m_opts.rsvd_min_dim; }
        const real_type &randomised_max_fraction() const { return m_opts.rsvd_max_fraction; }
        real_type &randomised_max_fraction() { return m_opts.rsvd_max_fraction; }
        const size_type &randomised_oversampling() const { return m_opts.rsvd_p; }
        size_type &randomised_oversampling() { return m_opts.rsvd_p; }
        const size_type &randomised_power_iterations() const { return m_opts.rsvd_q; }
        size_type &randomised_power_iterations() { return m_opts.rsvd_q; }
        const real_type &randomised_cap_factor() const { return m_opts.rsvd_cap_factor; }
        real_type &randomised_cap_factor() { return m_opts.rsvd_cap_factor; }

        expression_options<T> &options() { return m_opts; }
        const expression_options<T> &options() const { return m_opts; }

    protected:
        std::list<term_type> m_terms;
        size_type m_size;
        expression_options<T> m_opts;
    };

    template <typename T, typename backend>
    ms_ttn<T, backend> &ms_ttn<T, backend>::operator=(const msttnExpression<T, backend> &expr)
    {
        msttnExpression<T, backend> tmp(expr);
        CALL_AND_RETHROW(tmp.evaluate(*this));
        return *this;
    }

} // namespace ttns

namespace ttns
{
    // msttnExpression's own += takes an ms_ttn_scal_op, not an ms_ttn directly (unlike ttnExpression's +=, which has an
    // ms_ttn-style overload of its own), so the macro's STATE=ms_ttn expansions need a ttn_scal_op-like wrapper first;
    // these thin operator+=/-= give it that shape without duplicating the macro's own overload set.
    template <typename T, typename backend>
    inline msttnExpression<T, backend> &operator+=(msttnExpression<T, backend> &lhs, const ms_ttn<T, backend> &rhs)
    {
        return lhs += ms_ttn_scal_op<T, backend>(rhs);
    }
    template <typename T, typename backend>
    inline msttnExpression<T, backend> &operator-=(msttnExpression<T, backend> &lhs, const ms_ttn<T, backend> &rhs)
    {
        return lhs -= ms_ttn_scal_op<T, backend>(rhs);
    }

    PYTTN_LAZY_EXPR_ARITH_OPS(msttnExpression, ms_ttn)
} // namespace ttns

#undef PYTTN_LAZY_EXPR_ARITH_OPS

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TTN_EXPRESSION_HPP_
