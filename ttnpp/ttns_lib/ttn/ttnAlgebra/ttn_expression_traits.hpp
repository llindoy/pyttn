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

#ifndef PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_TRAITS_HPP_
#define PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_TRAITS_HPP_

#include "ttnExpression.hpp"
#include "msttnExpression.hpp"
#include "../../operators/sop_operator.hpp"
#include "../../operators/multiset_sop_operator.hpp"

namespace ttns
{
    template <typename ttn_type>
    class ttn_expression_traits; // primary template intentionally undefined

    template <typename T, typename backend>
    class ttn_expression_traits<ttn<T, backend>>
    {
    public:
        using ttn_type = ttn<T, backend>;
        using op_type = sop_operator<T, backend>;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename backend::size_type;

        static ttn_type apply_with_tol(const op_type &op, const ttn_type &psi, real_type tol, size_type nbond = 0)
        {
            ttnExpression<T, backend> expr;
            expr += sop_ttn_contraction<ttn_type>(op, psi);
            expr.mode() = eval_mode::als;
            expr.als_guess() = eval_mode::cbc;
            expr.tol() = tol;
            expr.nbond() = nbond;
            ttn_type result;
            CALL_AND_RETHROW(result = expr);
            result.normalise();
            result.truncate(tol);
            result.normalise();

            return result;
        }
    };

    template <typename T, typename backend>
    class ttn_expression_traits<ms_ttn<T, backend>>
    {
    public:
        using ttn_type = ms_ttn<T, backend>;
        using op_type = multiset_sop_operator<T, backend>;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename backend::size_type;

        static ttn_type apply_with_tol(const op_type &op, const ttn_type &psi, real_type tol, size_type nbond = 0)
        {
            msttnExpression<T, backend> expr;
            expr += ms_sop_ttn_contraction_term<T, backend>(op, psi);
            expr.mode() = eval_mode::als;
            expr.als_guess() = eval_mode::cbc;
            expr.tol() = tol;
            expr.nbond() = nbond;
            ttn_type result;
            CALL_AND_RETHROW(result = expr);
            result.normalise();
            return result;
        }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ALGEBRA_TTN_EXPRESSION_TRAITS_HPP_
