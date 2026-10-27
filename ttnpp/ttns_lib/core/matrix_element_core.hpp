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

#ifndef PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_
#define PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_

#include <linalg/linalg.hpp>
#include "observable_node.hpp"
#include "matrix_element_buffer.hpp"
#include <linalg/algebra/indexed/indexed.hpp>

namespace ttns
{

    // The contraction of one node of a matrix element: a block statement (see sop_terms) through the node's plan.
    template <typename T, typename backend>
    class matrix_element_engine
    {
    public:
        using hdata = ttn_node_data<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using site_op = site_operator<T, backend>;

        using ob_type = observable_node_data<T, backend>;
        using observable_node = typename tree<ob_type>::node_type;
        using boolnode = typename tree<bool>::node_type;

        using size_type = typename hdata::size_type;
        using op_base = ops::primitive<T, backend>;

    public:
        // res[r] = op(B) (x_j E_j) K, op the adjoint (conjugate) or the transpose.  At a branch E_j = res[j][r] the block of child j
        // (none where is_id says the child is the identity); at a leaf E_0 the site operator op or the matrix m (none: the identity).
        // One statement through the node's plan in plans (none: planned afresh), a variant of its own where a leaf has a factor.  A
        // leaf without a factor, and with site_product a leaf with a site operator, is instead contracted as one product.
        template <typename buffer_type>
        static inline void contract(buffer_type &buf, plan_storage<T, backend> *plans, bool conjugate, const hdata &b, const hdata &k, observable_node &res, size_type r, const boolnode *is_id, const site_op *op = nullptr, const mat *m = nullptr, bool site_product = false)
        {
            try
            {
                const bool leaf = res.is_leaf();
                ASSERT(op == nullptr || op->size() == k.dimen(), "The dimension of the operator must be the same as the dimension of the primitive dimensions of the ttn node.");
                CALL_AND_HANDLE(res()[r].resize(b.hrank(), k.hrank()), "Failed to resize matel object.");
                // a leaf without a factor is one product, cheaper than planning a statement for it
                if (leaf && m == nullptr && (op == nullptr || op->is_identity()))
                {
                    if (conjugate){CALL_AND_HANDLE(res()[r] = adjoint(b.as_matrix()) * k.as_matrix(), "Failed to apply the leaf node contraction.");}
                    else{CALL_AND_HANDLE(res()[r] = linalg::trans(b.as_matrix()) * k.as_matrix(), "Failed to apply the leaf node contraction.");}
                    return;
                }
                // and so, when asked for, is a leaf with a site operator once the operator is applied to the ket
                if (site_product && leaf && m == nullptr)
                {
                    auto &HA = buf.HA[0];
                    CALL_AND_HANDLE(op->apply(k.as_matrix(), HA), "Failed to apply the site operator to the ket.");
                    if (conjugate){CALL_AND_HANDLE(res()[r] = adjoint(b.as_matrix()) * HA, "Failed to apply the leaf node contraction.");}
                    else{CALL_AND_HANDLE(res()[r] = linalg::trans(b.as_matrix()) * HA, "Failed to apply the leaf node contraction.");}
                    return;
                }
                auto &s = buf.terms;
                s.begin(decltype(buf.terms)::statement::block, size_type(-1), {false, false, true, conjugate});
                s.gather_block(b, k, leaf);
                if (leaf){s.matrix(m); s.site(op);}
                else{for (size_type j = 0; j < k.nmodes(); ++j){s.matrix(is_id != nullptr && (*is_id)[j]() ? nullptr : &res[j]()[r]);}}
                auto &out = res()[r];
                s.result(out, out.shape(0), out.shape(1));
                const size_type variant = leaf ? 1 : 0;
                CALL_AND_RETHROW(s.evaluate(buf.action_context, plan_of(plans, res.id(), conjugate ? plan_kind::mel : plan_kind::trace, variant, buf.transient_plan), 1));
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("computing the contraction of a node of a matrix element.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the contraction of a node of a matrix element.");
            }
        }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MATRIX_ELEMENT_CORE_HPP_//
