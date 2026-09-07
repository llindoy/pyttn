/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

#ifndef PYTTN_LINALG_ALGEBRA_OVERLOADS_TENSOR_CONTRACTIONS_HPP_
#define PYTTN_LINALG_ALGEBRA_OVERLOADS_TENSOR_CONTRACTIONS_HPP_

#include "expression_type_aliases.hpp"

#include <array>
#include <vector>

namespace linalg
{

    // contraction rank 2 - rank 3
    template <typename T1, typename T2, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const T1 &l, I1 il, const T2 &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        return rettype(static_cast<value_type>(1.0), l, r, il, ir);
    }

    // contraction rank 3 transpose of rank 2
    template <typename T1, typename T2, bool conjugate, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const T1 &l, I1 il, const trans_type<T2, conjugate> &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        CALL_AND_RETHROW(return rettype(r.coeff(), l, r.matrix(), il, (ir == 0 ? 1 : 0), false, conjugate));
    }

    template <typename T1, typename T2, bool conjugate, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const trans_type<T1, conjugate> &l, I1 il, const T2 &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        CALL_AND_RETHROW(return rettype(l.coeff(), r, l.matrix(), ir, (il == 0 ? 1 : 0), false, conjugate));
    }

    // contraction conj rank 3 - rank 2
    template <typename T1, typename T2, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const T1 &l, I1 il, const conj_type<T2> &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(1.0), l, r.obj(), il, ir, false, true));
    }

    template <typename T1, typename T2, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, const T2 &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(1.0), l.obj(), r, il, ir, true, false));
    }

    // contraction conj rank 3 - conj rank 2
    template <typename T1, typename T2, typename I1, typename I2>
    mtc1_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, const conj_type<T2> &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = mtc1_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(1.0), l.obj(), r.obj(), il, ir, true, true));
    }

    /*
     *  Contractions involving scalar multiples of tensors
     */

    // contraction rank 3 - scalar*rank 2
    template <typename T1, typename T2, typename T3, typename I1, typename I2>
    scal_mtc1_return_type<T1, T2, T3> contract(const scal_type<T1, T2> &l, I1 il, const T3 &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = scal_mtc1_return_type<T1, T2, T3>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(l.left()), l.right(), r, il, ir));
    }

    template <typename T1, typename T2, typename T3, typename I1, typename I2>
    scal_mtc1_return_type<T1, T2, T3> contract(const T2 &l, I1 il, const scal_type<T1, T3> &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = scal_mtc1_return_type<T1, T2, T3>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(r.left()), l, r.right(), il, ir));
    }

    // contraction scalar*rank 3 - scalar*rank 2
    template <typename T1, typename T2, typename T3, typename T4, typename I1, typename I2>
    scal_scal_mtc1_return_type<T1, T2, T3, T4> contract(const scal_type<T1, T2> &l, I1 il, const scal_type<T3, T4> &r, I2 ir)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value, "Failed to instantiate contraction indices are not integral.");
        using rettype = scal_scal_mtc1_return_type<T1, T2, T3, T4>;
        using value_type = typename rettype::value_type;
        CALL_AND_RETHROW(return rettype(static_cast<value_type>(l.left() * r.left()), l.right(), r.right(), il, ir));
    }

    /*
     *  contract_mode(M, X, mode): the n-mode product X x_mode M (Kolda-Bader notation) --
     *  contracts index 1 of the matrix/operator M against index `mode` of the rank 3 tensor
     *  X.  This is a named alias for contract(M, 1, X, mode), kept on the same
     *  tensor_contraction_1_mt expression machinery as contract -- it introduces no new
     *  numerics, it simply forwards.
     */

    // contract_mode rank 3 - rank 2
    template <typename T1, typename T2>
    mtc1_return_type<T1, T2> contract_mode(const T1 &m, const T2 &x, typename mtc1_type<T1, T2>::size_type mode = 1)
    {
        CALL_AND_RETHROW(return contract(m, 1, x, mode));
    }

    // contract_mode rank 3 - scalar*rank 2
    template <typename T1, typename T2, typename T3>
    scal_mtc1_return_type<T1, T2, T3> contract_mode(const scal_type<T1, T2> &m, const T3 &x, typename mtc1_type<T2, T3>::size_type mode = 1)
    {
        CALL_AND_RETHROW(return contract(m, 1, x, mode));
    }

    // contraction of rank 3 tensor with rank 3 tensor to form a rank 2 tensor
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4>
    ttc2_return_type<T1, T2> contract(const T1 &l, I1 il, I2 jl, const T2 &r, I3 ir, I4 jr)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        CALL_AND_RETHROW(return rettype(static_cast<value_type>(1.0), l, r, uncontracted_index, false, false));
    }

    //
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename working_array>
    ttc2_return_type<T1, T2> contract(const T1 &l, I1 il, I2 jl, const T2 &r, I3 ir, I4 jr, working_array &working)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        rettype ret_op;
        try
        {
            ret_op = rettype(static_cast<value_type>(1.0), l, r, uncontracted_index);
            ret_op.bind_working(working);
        }
        catch (...)
        {
            throw;
        }
        return ret_op;
    }

    // contraction rank 3 - conj rank 3
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array>
    ttc2_return_type<T1, T2> contract(const T1 &l, I1 il, I2 jl, const conj_type<T2> &r, I3 ir, I4 jr, conj_array &conj)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        rettype ret_op;
        try
        {
            ret_op = rettype(static_cast<value_type>(1.0), l, r.obj(), uncontracted_index, false, true);
            ret_op.bind_conjugate_workspace(conj);
        }
        catch (...)
        {
            throw;
        }
        return ret_op;
    }
    //
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array, typename working_array>
    ttc2_return_type<T1, T2> contract(const T1 &l, I1 il, I2 jl, const conj_type<T2> &r, I3 ir, I4 jr, conj_array &conj, working_array &working)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        try
        {
            rettype ret_op(static_cast<value_type>(1.0), l, r.obj(), uncontracted_index, false, true);
            ret_op.bind_conjugate_workspace(conj);
            ret_op.bind_working(working);
            return ret_op;
        }
        catch (...)
        {
            throw;
        }
    }

    // contraction conj rank 3 - rank 3
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array>
    ttc2_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, I2 jl, const T2 &r, I3 ir, I4 jr, conj_array &conj)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        try
        {
            rettype ret_op(static_cast<value_type>(1.0), l.obj(), r, uncontracted_index, true, false);
            ret_op.bind_conjugate_workspace(conj);
            return ret_op;
        }
        catch (...)
        {
            throw;
        }
    }
    //
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array, typename working_array>
    ttc2_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, I2 jl, const T2 &r, I3 ir, I4 jr, conj_array &conj, working_array &working)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");

        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;
        size_type uncontracted_index = 3 - (il + jl);

        try
        {
            rettype ret_op(static_cast<value_type>(1.0), l.obj(), r, uncontracted_index, true, false);
            ret_op.bind_conjugate_workspace(conj);
            ret_op.bind_working(working);
            return ret_op;
        }
        catch (...)
        {
            throw;
        }
    }

    // contraction conj rank 3 - conj rank 3
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array>
    ttc2_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, I2 jl, const conj_type<T2> &r, I3 ir, I4 jr, conj_array &conj)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");
        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;

        size_type uncontracted_index = 3 - (il + jl);

        try
        {
            rettype ret_op(static_cast<value_type>(1.0), l.obj(), r.obj(), uncontracted_index, true, true);
            ret_op.bind_conjugate_workspace(conj);
            return ret_op;
        }
        catch (...)
        {
            throw;
        }
    }
    //
    template <typename T1, typename T2, typename I1, typename I2, typename I3, typename I4, typename conj_array, typename working_array>
    ttc2_return_type<T1, T2> contract(const conj_type<T1> &l, I1 il, I2 jl, const conj_type<T2> &r, I3 ir, I4 jr, conj_array &conj, working_array &working)
    {
        static_assert(std::is_integral<I1>::value && std::is_integral<I2>::value && std::is_integral<I3>::value && std::is_integral<I4>::value, "Failed to instantiate contraction indices are not integral.");
        ASSERT(il == ir && jl == jr, "Invalid tensor contraction.  Currently contractions of two rank 3 tensors to form a rank 2 tensor require contractions over the same indices.");
        ASSERT(il != jl, "Invalid tensor contraction.  Cannot contract over the same index twice.");
        using rettype = ttc2_return_type<T1, T2>;
        using value_type = typename rettype::value_type;
        using size_type = typename rettype::size_type;

        size_type uncontracted_index = 3 - (il + jl);

        try
        {
            rettype ret_op(static_cast<value_type>(1.0), l.obj(), r.obj(), uncontracted_index, true, true);
            ret_op.bind_conjugate_workspace(conj);
            ret_op.bind_working(working);
            return ret_op;
        }
        catch (...)
        {
            throw;
        }
    }

    // template <typename T1, typename T2, typename I1, typename I2, typename D>
    // tensordot_expr<T1, T2, D>

    namespace internal
    {
        // the tensordot expression type obtained when contracting T1 and T2 over D indices
        // supplied as fixed size arrays.  The format policy is selected from the operand and
        // index container types.
        template <typename T1, typename T2, size_t D>
        using tensordot_expr_type = expression_templates::tensordot_expr<
            typename expression_templates::tensordot_format<T1, T2, std::array<int, D>, std::array<int, D>>::type>;

        // the tensordot expression type obtained when contracting T1 and T2 over a set of
        // indices whose size is only known at runtime.  Runtime sized index containers always
        // select the dynamic format regardless of the operands - contracting two fixed rank
        // tensors over runtime indices is perfectly legal and simply produces a dynamic rank
        // result, since the number of indices left over cannot be known until the call is made.
        template <typename T1, typename T2>
        using dyn_tensordot_expr_type = expression_templates::tensordot_expr<
            typename expression_templates::tensordot_format<T1, T2, std::vector<int>, std::vector<int>>::type>;
    } // namespace internal

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const T1 &A, const T2 &B, const strict_array<int, D> &Ainds, const strict_array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        std::array<int, D> _Ainds(Ainds);
        std::array<int, D> _Binds(Binds);
        return internal::tensordot_expr_type<T1, T2, D>(A, B, _Ainds, _Binds);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const T1 &A, const T2 &B, const std::array<int, D> &Ainds, const std::array<int, D> &Binds)
    {
        return internal::tensordot_expr_type<T1, T2, D>(A, B, Ainds, Binds);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const  conj_type<T1> &A, const T2 &B, const strict_array<int, D> &Ainds, const strict_array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        std::array<int, D> _Ainds(Ainds);
        std::array<int, D> _Binds(Binds);
        return internal::tensordot_expr_type<T1, T2, D>(A.obj(), B, _Ainds, _Binds, true);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const  conj_type<T1> &A, const T2 &B, const std::array<int, D> &Ainds, const std::array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        return internal::tensordot_expr_type<T1, T2, D>(A.obj(), B, Ainds, Binds, true);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const T1 &A, const conj_type<T2> &B, const strict_array<int, D> &Ainds, const strict_array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        std::array<int, D> _Ainds(Ainds);
        std::array<int, D> _Binds(Binds);
        return internal::tensordot_expr_type<T1, T2, D>(A, B.obj(), _Ainds, _Binds, false, true);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const T1 &A, const conj_type<T2> &B, const std::array<int, D> &Ainds, const std::array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        return internal::tensordot_expr_type<T1, T2, D>(A, B.obj(), Ainds, Binds, false, true);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const conj_type<T1> &A, const conj_type<T2> &B, const strict_array<int, D> &Ainds, const strict_array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        std::array<int, D> _Ainds(Ainds);
        std::array<int, D> _Binds(Binds);
        return internal::tensordot_expr_type<T1, T2, D>(A.obj(), B.obj(), _Ainds, _Binds, true, true);
    }

    template <typename T1, typename T2, size_t D>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::tensordot_expr_type<T1, T2, D>>::type
    tensordot(const conj_type<T1> &A, const conj_type<T2> &B, const std::array<int, D> &Ainds, const std::array<int, D> &Binds)
    {
        // static_assert(D1 == D2, "Invalid array sizes for tensordot.")
        return internal::tensordot_expr_type<T1, T2, D>(A.obj(), B.obj(), Ainds, Binds, true, true);
    }

    /*
     *  tensordot over contraction indices supplied at runtime.  These mirror the fixed size
     *  index overloads above one for one, but return an expression built on the dynamic
     *  format and so may only be assigned to a dynTensor.  The contents of the two index
     *  vectors - equal lengths, in bounds, no repeats - are validated by the expression
     *  constructor, which is shared with the fixed size index overloads.
     */

    template <typename T1, typename T2>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::dyn_tensordot_expr_type<T1, T2>>::type
    tensordot(const T1 &A, const T2 &B, const std::vector<int> &Ainds, const std::vector<int> &Binds)
    {
        return internal::dyn_tensordot_expr_type<T1, T2>(A, B, Ainds, Binds);
    }

    template <typename T1, typename T2>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::dyn_tensordot_expr_type<T1, T2>>::type
    tensordot(const conj_type<T1> &A, const T2 &B, const std::vector<int> &Ainds, const std::vector<int> &Binds)
    {
        return internal::dyn_tensordot_expr_type<T1, T2>(A.obj(), B, Ainds, Binds, true);
    }

    template <typename T1, typename T2>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::dyn_tensordot_expr_type<T1, T2>>::type
    tensordot(const T1 &A, const conj_type<T2> &B, const std::vector<int> &Ainds, const std::vector<int> &Binds)
    {
        return internal::dyn_tensordot_expr_type<T1, T2>(A, B.obj(), Ainds, Binds, false, true);
    }

    template <typename T1, typename T2>
    typename std::enable_if<is_linalg_object<T1>::value && is_linalg_object<T2>::value, internal::dyn_tensordot_expr_type<T1, T2>>::type
    tensordot(const conj_type<T1> &A, const conj_type<T2> &B, const std::vector<int> &Ainds, const std::vector<int> &Binds)
    {
        return internal::dyn_tensordot_expr_type<T1, T2>(A.obj(), B.obj(), Ainds, Binds, true, true);
    }
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_OVERLOADS_TENSOR_CONTRACTIONS_HPP_//
