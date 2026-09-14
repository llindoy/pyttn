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

#ifndef PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_SOP_TTN_CONTRACTION_HPP_
#define PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_SOP_TTN_CONTRACTION_HPP_

#include <common/zip.hpp>

#include "ttnExpression.hpp"
#include "../ms_ttn.hpp"
#include "../multiset_ttn_slice.hpp"
#include "../../operators/multiset_sop_operator.hpp"
#include "../../operators/sop_operator.hpp"

namespace ttns
{
    template <typename T, typename backend>
    class ms_sop_ttn_contraction
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using ket_slice_type = multiset_ttn_slice<T, backend, true>;
        using term_type = sop_ttn_contraction<ket_slice_type>;

        ms_sop_ttn_contraction(const multiset_sop_operator<T, backend> &op, const ms_ttn<T, backend> &A, T coeff = T(1.0))
            : m_operator(op), m_ttn_ref(A), m_coeff(coeff)
        {
        }

        void evaluate(ms_ttn<T, backend> &r, eval_mode mode = eval_mode::exact, size_type nbond = 0, typename linalg::get_real_type<T>::type tol = 0,
                      size_type nsweeps = 1, eval_mode als_guess = eval_mode::none, bool full_contraction = false, size_type nthreads = 1) const
        {
            size_type nset = m_operator.nset();
            ASSERT(r.nset() == nset, "Failed to evaluate ms_sop_ttn_contraction.  Output ms_ttn does not have a compatible number of sets.");

            // Place the result ms_ttn the same way as the operand once, before any row is
            // evaluated - the rows are slices of r and read this policy through slice.obj().
            if (r.gpu_threshold() == 0 && m_ttn_ref.gpu_threshold() != 0)
            {
                r.copy_residency_policy(m_ttn_ref);
            }
            r.apply_residency_policy();

            for (size_type row = 0; row < nset; ++row)
            {
                size_type nci = m_operator.nrow(row);

                std::vector<sop_operator<T, backend>> ops(nci);
                std::vector<ket_slice_type> ket_slices;
                ket_slices.reserve(nci);

                ttnExpression<T, backend> expr;
                for (size_type ci = 0; ci < nci; ++ci)
                {
                    size_type col = m_operator.column_index(row, ci);

                    typename sop_operator<T, backend>::tree_type cinf_copy;
                    CALL_AND_HANDLE(cinf_copy.construct_topology(m_operator.contraction_info()), "Failed to construct topology while materialising a single-set sop_operator from a multiset_sop_operator block.");
                    for (auto z : common::zip(cinf_copy, m_operator.contraction_info()))
                    {
                        std::get<0>(z)() = std::get<1>(z)()[row][ci];
                    }

                    ops[ci] = sop_operator<T, backend>(std::move(cinf_copy), m_operator.mode_operators(row, ci), m_operator.Eshift_val(row, ci));

                    ket_slices.push_back(m_ttn_ref.slice(col));
                    expr += term_type(ops[ci], ket_slices.back(), m_coeff);
                }

                expr.mode() = mode;
                expr.full_contraction() = full_contraction;
                expr.nthreads() = nthreads;
                if (mode == eval_mode::zipup || mode == eval_mode::cbc)
                {
                    expr.nbond() = nbond;
                    expr.tol() = tol;
                }

                if (mode == eval_mode::als)
                {
                    expr.nsweeps() = nsweeps;
                    expr.als_guess() = als_guess;
                    expr.tol() = tol;
                    expr.nbond() = nbond;

                    ttn<T, backend> trial;
                    if (als_guess == eval_mode::none)
                    {
                        trial = r.slice(row);
                    }
                    CALL_AND_HANDLE(expr.evaluate(trial), "Failed to evaluate ms_sop_ttn_contraction (ALS mode) for one row.");

                    auto out_slice = r.slice(row);
                    out_slice = trial;
                }
                else
                {
                    auto out_slice = r.slice(row);
                    CALL_AND_HANDLE(expr.evaluate(out_slice), "Failed to evaluate ms_sop_ttn_contraction into output ms_ttn.");
                }
            }
        }

    protected:
        const multiset_sop_operator<T, backend> &m_operator;
        const ms_ttn<T, backend> &m_ttn_ref;
        T m_coeff;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_MS_SOP_TTN_CONTRACTION_HPP_
