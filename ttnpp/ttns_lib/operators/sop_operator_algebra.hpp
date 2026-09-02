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

#ifndef PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_ALGEBRA_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_ALGEBRA_HPP_

#include "sop_operator.hpp"
#include <common/zip.hpp>

#include <vector>

namespace ttns
{
    template <typename T, typename backend>
    bool has_dense_section(const sop_operator<T, backend> &op)
    {
        for (const auto &n : op.contraction_info())
        {
            if (n().dense_width() > 0)
            {
                return true;
            }
        }
        return false;
    }

    // addition of two sop_operators to form a new sop_operator
    template <typename T, typename backend>
    sop_operator<T, backend> combine(const sop_operator<T, backend> &A, const sop_operator<T, backend> &B)
    {
        using op_type = sop_operator<T, backend>;
        using tree_type = typename op_type::tree_type;
        using container_type = typename op_type::container_type;
        using cinf_type = operator_contraction_info<T>;
        using size_type = size_t;

        ASSERT(A.nmodes() == B.nmodes(), "Failed to combine sop_operator objects.  The operators act on a different number of modes.");
        ASSERT(A.contraction_info().size() == B.contraction_info().size(), "Failed to combine sop_operator objects.  The operators do not share the same tree topology.");

        bool A_dense = has_dense_section(A);
        bool B_dense = has_dense_section(B);
        ASSERT(!(A_dense && B_dense), "Failed to combine sop_operator objects.  combine() cannot yet fuse two operators that both carry a dense section - call to_sparse_ttno() on at least one operand first.");

        const sop_operator<T, backend> &P = B_dense ? B : A;
        const sop_operator<T, backend> &Q = B_dense ? A : B;

        std::vector<size_type> offset(P.contraction_info().size(), 0);
        for (const auto &p : P.contraction_info())
        {
            offset[p.id()] = p().nterms();
        }

        std::vector<size_type> mode_offset(P.mode_operators().size(), 0);
        for (size_type nu = 0; nu < P.mode_operators().size(); ++nu)
        {
            mode_offset[nu] = P.mode_operators()[nu].size();
        }

        tree_type cinf;
        cinf.construct_topology(P.contraction_info());

        for (auto z : common::zip(cinf, P.contraction_info(), Q.contraction_info()))
        {
            auto &c = std::get<0>(z);
            auto &p = std::get<1>(z);
            auto &q = std::get<2>(z);
            ASSERT(p.id() == q.id() && p.is_leaf() == q.is_leaf() && p.size() == q.size(),
                   "Failed to combine sop_operator objects.  The operator tree topologies do not match.");

            std::vector<size_type> child_ids(p.size());
            for (size_type ci = 0; ci < p.size(); ++ci)
            {
                child_ids[ci] = p[ci].id();
            }
            std::vector<size_type> parent_child_ids;
            if (!p.is_root())
            {
                auto &pp = p.parent();
                parent_child_ids.resize(pp.size());
                for (size_type ci = 0; ci < pp.size(); ++ci)
                {
                    parent_child_ids[ci] = pp[ci].id();
                }
            }

            size_type p_dense_width = p().dense_width();
            if (p_dense_width > 0)
            {
                if (p().dense_raw().empty())
                {
                    c().set_dense(p().dense_tensor(), p().dense_child_dims());
                }
                else
                {
                    c().set_dense(p().dense_raw(), p().dense_child_dims(), p_dense_width);
                }
            }

            c().set_dense_mf_width(p().dense_mf_width());

            std::vector<cinf_type> terms;
            terms.reserve((p().nterms() - p_dense_width) + q().nterms());

            for (size_type i = p_dense_width; i < p().nterms(); ++i)
            {
                terms.push_back(p().term(i));
            }

            for (size_type i = 0; i < q().nterms(); ++i)
            {
                const auto &qt = q().term(i);

                auto sp = qt.spf_indexing();
                for (auto &term : sp)
                {
                    for (auto &pair : term)
                    {
                        if (p.is_leaf())
                        {
                            ASSERT(pair[0] < mode_offset.size(), "Failed to combine sop_operator objects.  A leaf spf index refers to a mode that is out of range.");
                            pair[1] += mode_offset[pair[0]];
                        }
                        else
                        {
                            pair[1] += offset[child_ids[pair[0]]];
                        }
                    }
                }

                auto mf = qt.mf_indexing();
                for (auto &mfi : mf)
                {
                    if (!p.is_root())
                    {
                        mfi.parent_index() += offset[p.parent().id()];
                    }
                    for (size_type s = 0; s < mfi.sibling_indices().size(); ++s)
                    {
                        auto sib = mfi.sibling_index(s);
                        sib[1] += offset[parent_child_ids[sib[0]]];
                        mfi.sibling_index(s) = sib;
                    }
                }
                terms.push_back(cinf_type(sp, mf, qt.raw_coeff(), qt.raw_spf_coeff(), qt.raw_mf_coeff(), qt.is_identity_spf(), qt.is_identity_mf()));
            }

            c().set_contraction_info(terms);
        }

        container_type mode_ops = P.mode_operators();
        for (size_type nu = 0; nu < mode_ops.size(); ++nu)
        {
            for (const auto &op : Q.mode_operators()[nu])
            {
                mode_ops[nu].push_back(op);
            }
        }

        T Eshift = P.Eshift() + Q.Eshift();
        return op_type(std::move(cinf), std::move(mode_ops), Eshift);
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_ALGEBRA_HPP_
