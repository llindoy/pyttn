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

        template <typename T, typename backend>
        const ttn_node_data<T, backend> &apply_child_factors_into(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors,
                                                                 ttn_node_data<T, backend> &buf0, ttn_node_data<T, backend> &buf1, std::vector<typename backend::size_type> &dims)
        {
            using size_type = typename backend::size_type;
            const ttn_node_data<T, backend> *cur = &a;
            ttn_node_data<T, backend> *bufs[2] = {&buf0, &buf1};
            size_type which = 0;
            for (size_type mode = 0; mode < cur->nmodes(); ++mode)
            {
                if (mode >= factors.size() || factors[mode] == nullptr){continue;}
                const auto &R = *factors[mode];
                ASSERT(R.shape(1) == cur->dim(mode), "Failed to apply child factor.  The carried factor's column count does not match the merged tensor's child axis size.");

                dims.resize(cur->nmodes());
                for (size_type i = 0; i < cur->nmodes(); ++i){dims[i] = (i == mode) ? R.shape(0) : cur->dim(i);}

                ttn_node_data<T, backend> &next = *bufs[which];
                next.resize(cur->hrank(), dims);
                auto pa_3 = cur->as_rank_3(mode);
                auto pt_3 = next.as_rank_3(mode);
                CALL_AND_HANDLE(pt_3 = contract_mode(R, pa_3), "Failed to contract carried factor into merged tensor.");
                cur = &next;
                which ^= 1;
            }
            return *cur;
        }

        // The by-value form of apply_child_factors_into, for callers with no scratch buffers of their own to reuse
        // between calls.
        template <typename T, typename backend>
        ttn_node_data<T, backend> apply_child_factors(const ttn_node_data<T, backend> &a, const std::vector<const linalg::matrix<T, backend> *> &factors)
        {
            ttn_node_data<T, backend> buf0, buf1;
            std::vector<typename backend::size_type> dims;
            const ttn_node_data<T, backend> &result = apply_child_factors_into(a, factors, buf0, buf1, dims);
            if (&result == &buf0){return std::move(buf0);}
            if (&result == &buf1){return std::move(buf1);}
            return a;
        }
    } // namespace ttn_algebra_detail
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODE_UTILS_HPP_
