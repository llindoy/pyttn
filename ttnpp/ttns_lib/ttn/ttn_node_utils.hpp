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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_

#include <vector>
#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>
#include <linalg/algebra/indexed/indexed.hpp>
#include "ttn_nodes/ttn_node.hpp"

namespace ttns
{
    namespace ttn_algebra_detail
    {
        // out = in with its axes permuted, both dense and row major: output axis j is input axis perm[j].  in and out are storage views
        // (linalg::buffer_view) of at least prod(dims) elements; the first prod(dims) elements of out are written.  The host route walks
        // the output contiguously, carrying the input offset from one index to the next, and copies outright when nothing moves.
        template <typename backend, typename in_view, typename out_view>
        inline void permute_axes(const in_view &in, const std::vector<typename backend::size_type> &dims, const std::vector<typename backend::size_type> &perm, const out_view &out)
        {
            using size_type = typename backend::size_type;
            const size_type R = dims.size();
            size_type n = 1;
            for (auto d : dims){n *= d;}
            if (n == 0){return;}
            auto in_n = linalg::subview(in, 0, n);
            auto out_n = linalg::subview(out, 0, n);
            bool identity = true;
            for (size_type j = 0; j < R; ++j){identity = identity && (perm[j] == j);}
            if (identity || R < 2)
            {
                linalg::dispatch<backend>([&](auto ops){ ops.copy(in_n.read(), n, out_n.write()); });
                return;
            }
            std::vector<size_type> istride(R, 1);
            for (size_type i = R - 1; i-- > 0;){istride[i] = istride[i + 1] * dims[i + 1];}
            if constexpr (std::is_same<backend, linalg::blas_backend>::value)
            {
                using U = typename std::remove_const<typename in_view::value_type>::type;
                const U *pin = in_n.read();
                U *pout = out_n.write();
                std::vector<size_type> od(R), os(R), idx(R, 0);
                for (size_type j = 0; j < R; ++j){od[j] = dims[perm[j]]; os[j] = istride[perm[j]];}
                const size_type L = od[R - 1];
                const size_type sL = os[R - 1];
                size_type inoff = 0;
                for (size_type o = 0; o < n; o += L)
                {
                    const U *p = pin + inoff;
                    if (sL == 1){std::copy(p, p + L, pout + o);}
                    else{for (size_type l = 0; l < L; ++l){pout[o + l] = p[l * sL];}}
                    // advance the outer output indices, last varying fastest
                    for (size_type j = R - 1; j-- > 0;)
                    {
                        ++idx[j];
                        inoff += os[j];
                        if (idx[j] < od[j]){break;}
                        inoff -= os[j] * od[j];
                        idx[j] = 0;
                    }
                }
            }
            else
            {
                std::vector<size_type> od(R), ostride(R, 1);
                for (size_type j = 0; j < R; ++j){od[j] = dims[perm[j]];}
                for (size_type j = R - 1; j-- > 0;){ostride[j] = ostride[j + 1] * od[j + 1];}
                CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.tensor_transpose(in_n.read(), dims, istride, out_n.write(), od, ostride, perm); }), "Failed to permute the axes of a tensor.");
            }
        }

        // a with the factors carried into it contracted along its child axes, factors[c] (r_c x A_c, null for none) along axis c, as
        // one statement (a chain of the factors applied to a) through ctx into out; a itself when no factor is carried.
        template <typename T, typename backend>
        const ttn_node_data<T, backend> &apply_child_factors_into(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors,
                                                                 ttn_node_data<T, backend> &out, linalg::indexed::context<T, backend> &ctx)
        {
            using namespace linalg::indexed;
            using size_type = typename backend::size_type;
            mode_chains<linalg::matrix<T, backend>> K;
            std::vector<size_type> dims(a.nmodes());
            size_type size = a.as_matrix().size(), pre = 1;
            for (size_type mode = 0; mode < a.nmodes(); ++mode)
            {
                dims[mode] = a.dim(mode);
                if (mode < factors.size() && factors[mode] != nullptr)
                {
                    const auto &R = *factors[mode];
                    ASSERT(R.shape(1) == dims[mode], "Failed to apply child factor.  The carried factor's column count does not match the merged tensor's child axis size.");
                    K.add(R, pre, dims[mode], R.shape(0), size / (pre * dims[mode]));
                    size = size / dims[mode] * R.shape(0);
                    dims[mode] = R.shape(0);
                }
                pre *= dims[mode];
            }
            if (K.steps.empty()){return a;}
            K.close();
            CALL_AND_HANDLE(out.resize(a.hrank(), dims), "Failed to resize the node tensor with the carried factors applied.");
            struct column
            {
                ttn_node_data<T, backend> &n;
                linalg::reinterpreted_tensor<T, 2, backend> operator[](std::size_t) const { auto &&m = n.as_matrix(); return m.reinterpret_shape(m.size(), 1); }
            } y{out};
            const index_set I{1};
            CALL_AND_HANDLE(linalg::indexed::evaluate(ctx, into(y)[I] = mode_chain(a.as_matrix().reinterpret_shape(a.as_matrix().size(), 1), K)), "Failed to contract the carried factors into a node tensor.");
            return out;
        }

        // The by-value form of apply_child_factors_into, for callers with no scratch of their own to reuse between calls.
        template <typename T, typename backend>
        ttn_node_data<T, backend> apply_child_factors(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors)
        {
            ttn_node_data<T, backend> out;
            linalg::indexed::context<T, backend> ctx;
            const ttn_node_data<T, backend> &result = apply_child_factors_into(a, factors, out, ctx);
            if (&result == &out){return out;}
            return a;
        }
    } // namespace ttn_algebra_detail
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_
