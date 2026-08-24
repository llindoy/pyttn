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

#ifndef PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_ALGEBRA_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_ALGEBRA_HPP_

#include "multiset_sop_operator.hpp"
#include "sop_operator_algebra.hpp"

namespace ttns
{

    // Add two multiset sop operator objects to form a single multiset SOP objec
    template <typename T, typename backend>
    multiset_sop_operator<T, backend> ms_combine(const multiset_sop_operator<T, backend> &A, const multiset_sop_operator<T, backend> &B)
    {
        using size_type = std::size_t;

        ASSERT(A.nset() == B.nset(), "Failed to combine multiset_sop_operator objects.  The operators act on a different number of sets.");
        ASSERT(A.nmodes() == B.nmodes(), "Failed to combine multiset_sop_operator objects.  The operators act on a different number of modes.");
        ASSERT(A.contraction_info().size() == B.contraction_info().size(), "Failed to combine multiset_sop_operator objects.  The operators do not share the same tree topology.");

        multiset_sop_operator<T, backend> res(A);
        for (size_type i = 0; i < A.nset(); ++i)
        {
            ASSERT(A.nrow(i) == B.nrow(i), "Failed to combine multiset_sop_operator objects.  The operators do not share the same block structure.");
            for (size_type ci = 0; ci < A.nrow(i); ++ci)
            {
                ASSERT(A.column_index(i, ci) == B.column_index(i, ci), "Failed to combine multiset_sop_operator objects.  The operators do not share the same block structure.");
                CALL_AND_HANDLE(res.set_block(i, ci, combine(A.block(i, ci), B.block(i, ci))),
                                "Failed to combine a multiset_sop_operator block.");
            }
        }
        return res;
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_ALGEBRA_HPP_
