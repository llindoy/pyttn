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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSORDOT_PLAN_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSORDOT_PLAN_HPP_

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../../../backends/dispatch.hpp"

namespace linalg
{
    namespace expression_templates
    {
        enum class tensordot_strategy
        {
            materialise_gemm,   //transpose to use gemm
            batched_gemm        //use a batched contraction
        };

        // How a tensordot is evaluated.  It depends only on the shapes and the contraction indices, so it is planned by
        // plan_tensordot, which is templated on the backend alone and compiled once per backend.
        template <typename backend_type>
        struct tensordot_plan
        {
            using size_type = typename traits<backend_type>::size_type;
            using ttype = typename backend_type::transform_type;

            bool evaluated = false;
            bool needs_transpose_a = true;
            bool needs_transpose_b = true;
            ttype opA = backend_type::op_t;
            ttype opB = backend_type::op_n;
            size_type m = 0;
            size_type n = 0;
            size_type k = 0;

            // whether each term enters the gemm transposed
            bool transA = true;
            bool transB = false;
            size_type arows = 0;
            size_type acols = 0;
            size_type brows = 0;
            size_type bcols = 0;

            // the number of elements of each term
            size_type asize = 0;
            size_type bsize = 0;

            //the startegy for performing the contraction
            tensordot_strategy strategy = tensordot_strategy::materialise_gemm;
            size_type batch = 0;
            size_type kbatch = 0;
            size_type stride_a = 0;
            size_type stride_b = 0;

            // transpose free batched description for cuda backend (cutensor)
            bool host_batched = false;
            ttype hb_opA = backend_type::op_n;
            ttype hb_opB = backend_type::op_t;
            size_type hb_batch = 0;
            size_type hb_kbatch = 0;
            size_type hb_stride_a = 0;
            size_type hb_stride_b = 0;

            // whether a workspace is required for evaluating conjugates
            bool conj_workspace = false;
            bool conj_workspace_on_a = false;

            std::vector<size_type> aperm;
            std::vector<size_type> bperm;
            std::vector<size_type> ashape;
            std::vector<size_type> bshape;
            std::vector<size_type> astride;
            std::vector<size_type> bstride;

            //The equivalent cutensor description of the plan
            std::vector<std::int64_t> cextA, cstrA;
            std::vector<std::int32_t> cmodeA;
            std::vector<std::int64_t> cextB, cstrB;
            std::vector<std::int32_t> cmodeB;
            std::vector<std::int64_t> cextC, cstrC;
            std::vector<std::int32_t> cmodeC;
        };

        namespace tensordot_planning
        {
            using size_type = std::size_t;

            // whether the contracted indices form a contiguous block starting at offset (and in which order)
            inline bool block_order(const size_type *cinds, size_type D, size_type offset, std::vector<size_type> &order)
            {
                order.assign(D, 0);
                std::vector<bool> filled(D, false);
                for (size_type i = 0; i < D; ++i)
                {
                    const size_type c = cinds[i];
                    if (c < offset || (c - offset) >= D){return false;}
                    const size_type slot = c - offset;
                    if (filled[slot]){return false;}
                    filled[slot] = true;
                    order[slot] = i;
                }
                return true;
            }

            inline bool is_block(const size_type *cinds, const std::vector<size_type> &order, size_type D, size_type offset)
            {
                for (size_type i = 0; i < D; ++i){if (cinds[order[i]] != offset + i){return false;}}
                return true;
            }

            // the number of leading contracted indices when the rest are trailing (0 if the indices do not split so)
            inline size_type split_block(const size_type *cinds, size_type D, size_type trank)
            {
                if (D < 2 || trank < D + 1){return 0;}

                std::vector<size_type> sorted(cinds, cinds + D);
                std::sort(sorted.begin(), sorted.end());

                size_type p = 0;
                while (p < D && sorted[p] == p){++p;}
                if (p == 0 || p == D){return 0;}

                const size_type q = D - p;
                for (size_type i = 0; i < q; ++i){if (sorted[p + i] != trank - q + i){return 0;}}
                return p;
            }

            //whether the two tensor splits agree for the batching
            inline bool splits_agree(const size_type *acinds, const size_type *bcinds, size_type D, size_type p, size_type arank, size_type brank)
            {
                for (size_type i = 0; i < D; ++i)
                {
                    const bool alead = (acinds[i] < p);
                    const bool blead = (bcinds[i] < p);
                    if (alead != blead){return false;}
                    if (alead){if (acinds[i] != bcinds[i]){return false;}}
                    else{if (arank - acinds[i] != brank - bcinds[i]){return false;}}
                }
                return true;
            }

            // The permutation that brings the contracted indices of an term to the front of the tensor
            inline std::vector<size_type> contraction_first_order(const size_type *cinds, const std::vector<size_type> &order, size_type D, size_type trank)
            {
                std::vector<size_type> perm;
                perm.reserve(trank);
                for (size_type i = 0; i < D; ++i){perm.push_back(cinds[order[i]]);}
                for (size_type i = 0; i < trank; ++i)
                {
                    if (std::find(perm.begin(), perm.end(), i) == perm.end()){perm.push_back(i);}
                }
                return perm;
            }

            inline std::vector<size_type> contiguous_stride(const std::vector<size_type> &shape)
            {
                std::vector<size_type> stride(shape.size(), 1);
                for (size_type i = shape.size(); i-- > 1;){stride[i - 1] = stride[i] * shape[i];}
                return stride;
            }
        } // namespace tensordot_planning

        // Plans the contraction of A (shape ashape) and B (shape bshape) over the index pairs (ainds[i], binds[i]).
        template <typename backend_type>
        void plan_tensordot(tensordot_plan<backend_type> &plan, const std::vector<std::size_t> &ashape, const std::vector<std::size_t> &bshape,
                            const std::size_t *ainds, const std::size_t *binds, std::size_t D, bool conjA, bool conjB, bool is_complex_value);

        template <typename backend_type>
        void plan_tensordot(tensordot_plan<backend_type> &plan, const std::vector<std::size_t> &ashape, const std::vector<std::size_t> &bshape,
                            const std::size_t *ainds, const std::size_t *binds, std::size_t D, bool conjA, bool conjB, bool is_complex_value)
        {
            using namespace tensordot_planning;
            const size_type arank = ashape.size();
            const size_type brank = bshape.size();

            size_type k = 1;
            for (size_type i = 0; i < D; ++i){k *= ashape[ainds[i]];}
            size_type asize = 1, bsize = 1;
            for (size_type s : ashape){asize *= s;}
            for (size_type s : bshape){bsize *= s;}

            plan.k = k;
            plan.asize = asize;
            plan.bsize = bsize;
            plan.m = (k == 0 ? 0 : asize / k);
            plan.n = (k == 0 ? 0 : bsize / k);

            const size_type m = plan.m;
            const size_type n = plan.n;

            // how the contracetd modes are ordered
            std::vector<size_type> order(D);
            for (size_type i = 0; i < D; ++i){order[i] = i;}

            //can we skip transpose
            std::vector<size_type> aorder, border;
            const bool a_can_skip_transpose = block_order(ainds, D, 0, aorder) || block_order(ainds, D, arank - D, aorder);
            const bool b_can_skip_transpose = block_order(binds, D, 0, border) || block_order(binds, D, brank - D, border);

            if (a_can_skip_transpose && b_can_skip_transpose){order = (aorder == border || m >= n) ? aorder : border;}
            else if (a_can_skip_transpose){order = aorder;}
            else if (b_can_skip_transpose){order = border;}

            // layout of each term given the ordering
            const bool a_front = is_block(ainds, order, D, 0);
            const bool a_back = !a_front && is_block(ainds, order, D, arank - D);
            const bool b_front = is_block(binds, order, D, 0);
            const bool b_back = !b_front && is_block(binds, order, D, brank - D);

            plan.needs_transpose_a = !(a_front || a_back);
            plan.needs_transpose_b = !(b_front || b_back);

            plan.transA = !a_back;
            plan.transB = b_back;

            plan.arows = plan.transA ? k : m;
            plan.acols = plan.transA ? m : k;
            plan.brows = plan.transB ? n : k;
            plan.bcols = plan.transB ? k : n;

            plan.strategy = tensordot_strategy::materialise_gemm;
            plan.batch = 0;
            plan.kbatch = 0;
            plan.stride_a = 0;
            plan.stride_b = 0;

            // the leading-block / trailing-block split that lets the contraction run as a batch of gemms
            const size_type ap = split_block(ainds, D, arank);
            const size_type bp = (ap == 0) ? 0 : split_block(binds, D, brank);
            const bool splits = ap != 0 && ap == bp && splits_agree(ainds, binds, D, ap, arank, brank);
            size_type nbatch = 1;
            if (splits){for (size_type i = 0; i < ap; ++i){nbatch *= ashape[i];}}
            const bool batchable = splits && nbatch != 0 && k % nbatch == 0;

            bool is_cuda = false;
#ifdef PYTTN_BUILD_CUDA
            is_cuda = std::is_same<backend_type, cuda_backend>::value;
#endif
            // batch the contraction if possible
            if (!is_cuda && batchable)
            {
                plan.strategy = tensordot_strategy::batched_gemm;
                plan.batch = nbatch;
                plan.kbatch = k / nbatch;
                plan.needs_transpose_a = false;
                plan.needs_transpose_b = false;
                plan.transA = false;
                plan.transB = true;
                plan.arows = m;
                plan.acols = plan.kbatch;
                plan.brows = n;
                plan.bcols = plan.kbatch;
                plan.stride_a = m * plan.kbatch;
                plan.stride_b = n * plan.kbatch;
            }
            if (is_cuda && batchable && asize != 0 && bsize != 0)
            {
                plan.host_batched = true;
                plan.hb_batch = nbatch;
                plan.hb_kbatch = k / nbatch;
                plan.hb_stride_a = m * plan.hb_kbatch;
                plan.hb_stride_b = n * plan.hb_kbatch;
                plan.hb_opA = conjA ? backend_type::op_c : backend_type::op_n;
                plan.hb_opB = conjB ? backend_type::op_h : backend_type::op_t;
            }

            // operation flags
            plan.opA = plan.transA ? (conjA ? backend_type::op_h : backend_type::op_t) : (conjA ? backend_type::op_c : backend_type::op_n);
            plan.opB = plan.transB ? (conjB ? backend_type::op_h : backend_type::op_t) : (conjB ? backend_type::op_c : backend_type::op_n);

            const bool a_needs_workspace = (plan.opA == backend_type::op_c);
            const bool b_needs_workspace = (plan.opB == backend_type::op_c);
            plan.conj_workspace = is_complex_value && (a_needs_workspace != b_needs_workspace);
            plan.conj_workspace_on_a = a_needs_workspace;

            // now get the permutations ready
            plan.aperm.clear();
            plan.ashape.clear();
            plan.astride.clear();
            plan.bperm.clear();
            plan.bshape.clear();
            plan.bstride.clear();
            if (plan.needs_transpose_a)
            {
                plan.aperm = contraction_first_order(ainds, order, D, arank);
                plan.ashape.resize(arank);
                for (size_type i = 0; i < arank; ++i){plan.ashape[i] = ashape[plan.aperm[i]];}
                plan.astride = contiguous_stride(plan.ashape);
            }
            if (plan.needs_transpose_b)
            {
                plan.bperm = contraction_first_order(binds, order, D, brank);
                plan.bshape.resize(brank);
                for (size_type i = 0; i < brank; ++i){plan.bshape[i] = bshape[plan.bperm[i]];}
                plan.bstride = contiguous_stride(plan.bshape);
            }
        }

#ifdef PYTTN_EXTERN_LINALG
        extern template void plan_tensordot<blas_backend>(tensordot_plan<blas_backend> &, const std::vector<std::size_t> &, const std::vector<std::size_t> &,
                                                          const std::size_t *, const std::size_t *, std::size_t, bool, bool, bool);
#ifdef PYTTN_BUILD_CUDA
        extern template void plan_tensordot<cuda_backend>(tensordot_plan<cuda_backend> &, const std::vector<std::size_t> &, const std::vector<std::size_t> &,
                                                          const std::size_t *, const std::size_t *, std::size_t, bool, bool, bool);
#endif
#endif
    } // namespace expression_templates
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_TENSORDOT_PLAN_HPP_
