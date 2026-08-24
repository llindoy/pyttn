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

#ifndef PYTTN_TTNS_LIB_OPERATORS_MS_TTN_TO_SOP_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_MS_TTN_TO_SOP_HPP_

#include "ttn_to_sop.hpp"
#include "multiset_sop_operator.hpp"
#include "../ttn/ms_ttn_matrix.hpp"

#include <vector>

namespace ttns
{

    struct ms_ttn_to_sop_report
    {
        std::vector<ttn_to_sop_report> blocks;
        std::size_t total_terms = 0;
        std::size_t total_terms_dropped = 0;
    };

    // Multiset generalisation of ttn_to_sop
    template <typename T, typename backend>
    multiset_sop_operator<T, backend> ms_ttn_to_sop(const ms_ttn_matrix<T, backend> &V, const ttn_to_sop_options<T> &opt = ttn_to_sop_options<T>(), ms_ttn_to_sop_report *report = nullptr)
    {
        using size_type = std::size_t;
        size_type nset = V.nset();
        ASSERT(nset > 0, "Failed to promote ms_ttn_matrix to multiset_sop_operator.  The matrix is empty.");

        std::vector<std::vector<sop_operator<T, backend>>> blocks(nset, std::vector<sop_operator<T, backend>>(nset));
        std::vector<ttn_to_sop_report> block_reports(report != nullptr ? nset * nset : 0);

        for (size_type i = 0; i < nset; ++i)
        {
            for (size_type j = 0; j < nset; ++j)
            {
                if (report != nullptr)
                {
                    blocks[i][j] = ttn_to_sop(V(i, j), opt, &block_reports[i * nset + j]);
                }
                else
                {
                    blocks[i][j] = ttn_to_sop(V(i, j), opt);
                }
            }
        }

        if (report != nullptr)
        {
            report->blocks = std::move(block_reports);
            report->total_terms = 0;
            report->total_terms_dropped = 0;
            for (const auto &r : report->blocks)
            {
                report->total_terms += r.total_terms;
                report->total_terms_dropped += r.total_terms_dropped;
            }
        }

        return multiset_sop_operator<T, backend>(nset, blocks);
    }

    // Multiset counterparts of ttn_to_sop.hpp's materialise_to_sparse() / materialise_to_dense().  
    template <typename T, typename backend>
    multiset_sop_operator<T, backend> ms_materialise_to_sparse(const multiset_sop_operator<T, backend> &A)
    {
        using size_type = std::size_t;
        multiset_sop_operator<T, backend> res(A);
        for (size_type i = 0; i < A.nset(); ++i)
        {
            for (size_type ci = 0; ci < A.nrow(i); ++ci)
            {
                CALL_AND_HANDLE(res.set_block(i, ci, materialise_to_sparse(A.block(i, ci))),
                                "Failed to materialise a multiset sop_operator block to sparse form.");
            }
        }
        return res;
    }

    template <typename T, typename backend>
    multiset_sop_operator<T, backend> ms_materialise_to_dense(const multiset_sop_operator<T, backend> &A)
    {
        using size_type = std::size_t;
        multiset_sop_operator<T, backend> res(A);
        for (size_type i = 0; i < A.nset(); ++i)
        {
            for (size_type ci = 0; ci < A.nrow(i); ++ci)
            {
                CALL_AND_HANDLE(res.set_block(i, ci, materialise_to_dense(A.block(i, ci))),
                                "Failed to convert a multiset sop_operator block to dense form.");
            }
        }
        return res;
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_MS_TTN_TO_SOP_HPP_
