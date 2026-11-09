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
                // a block with no terms (one whose coefficients are all zero) contributes nothing, and its contraction has zero-sized nodes
                if (m_scratch_ops[ci].contraction_info()[0]().nterms() == 0 && std::abs(m_operator.Eshift_val(row, ci)) == 0){continue;}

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

    namespace ttn_algebra_detail
    {
        // the size of a msttnExpression's term: its number of sets
        struct set_count{template <typename term> static auto get(const term &t){return t.nset();}};
    }

    template <typename T, typename backend>
    class msttnExpression : public lazy_expression<T, backend, msttnExpressionTermBase<T, backend>, msttnExpression<T, backend>, ttn_algebra_detail::set_count>
    {
    public:
        using base_type = lazy_expression<T, backend, msttnExpressionTermBase<T, backend>, msttnExpression<T, backend>, ttn_algebra_detail::set_count>;
        using size_type = typename base_type::size_type;
        using base_type::operator+=;
        using base_type::operator-=;

        msttnExpression &operator+=(const ms_ttn<T, backend> &A){return *this += ms_ttn_scal_op<T, backend>(A);}
        msttnExpression &operator-=(const ms_ttn<T, backend> &A){return *this -= ms_ttn_scal_op<T, backend>(A);}

        void evaluate(ms_ttn<T, backend> &r) const
        {
            ASSERT(m_terms.size() > 0, "Cannot evaluate an empty msttnExpression.");
            CALL_AND_HANDLE((helper::prepare_output_structure<ms_ttn<T, backend>>::setup(r, m_terms, m_opts.eval == eval_mode::als && m_opts.als.guess == eval_mode::none)), "Failed to evaluate msttnExpression.");
            ASSERT(r.nset() == m_size, "Failed to evaluate msttnExpression.  Output ms_ttn does not have a compatible number of sets.");
            helper::copy_residency_policy(r, m_terms, true);
            r.apply_residency_policy();

            // the zipup of every row keeps the centre its operands share
            bool centred = (m_opts.eval == eval_mode::zipup);
            size_type centre = 0;
            for (size_type row = 0; row < m_size; ++row)
            {
                ttnExpression<T, backend> expr;
                for (auto &&term : m_terms)
                {
                    term->contribute_row(row, expr);
                }

                // every expression setting carries into each row's own ttnExpression unchanged
                expr.options() = m_opts;

                if (m_opts.eval == eval_mode::als)
                {
                    ttn<T, backend> trial;
                    if (m_opts.als.guess == eval_mode::none)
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

            // the ALS branch writes each row by assigning into a slice.
            CALL_AND_HANDLE(r.refresh_true_dims_and_unfreeze(), "Failed to refresh the true dimensions and unfreeze the nodes of the result ms_ttn after evaluating a msttnExpression into it.");
        }

    protected:
        using base_type::m_terms;
        using base_type::m_size;
        using base_type::m_opts;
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
    PYTTN_LAZY_EXPR_ARITH_OPS(msttnExpression, ms_ttn)
} // namespace ttns

#undef PYTTN_LAZY_EXPR_ARITH_OPS
#undef PYTTN_LAZY_EXPR_BINARY_OP

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_TTN_EXPRESSION_HPP_
