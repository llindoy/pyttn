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

#ifndef PYTTN_TTNS_LIB_TTN_SOP_TTN_CONTRACTION_HPP_
#define PYTTN_TTNS_LIB_TTN_SOP_TTN_CONTRACTION_HPP_

#include <algorithm>

#include <linalg/linalg.hpp>
#include <linalg/backends/dispatch.hpp>

#include "ttn.hpp"
#include "ttn_node_utils.hpp"
#include <linalg/algebra/indexed/dense_core.hpp>
#include "../operators/sop_operator.hpp"

namespace ttns
{
    using linalg::indexed::dense_core_block_bytes;
    template <typename T, typename backend = linalg::blas_backend>
    using dense_core_workspace = linalg::indexed::dense_workspace<T, backend>;

    // The action of the dense section of the operator node op on the node tensor a, scaled by coeff and added to dest.  Legs
    // 0..n-1 are the children and leg n is the parent bond.  Along leg i the terms of an expression lie side by side on the
    // merged axis D_i, this operator's block starting at offset[i] and holding the core index r_i slowest and the ket index
    // k_i fastest.  A leg with a factor, F_i[b_i, D_i] for a child and F_n[D_n, b_n] for the parent bond, is contracted with
    // it and has the dest axis b_i; a leg without one (null, or beyond the end of factors) keeps the merged axis D_i.
    //
    //      S_i[r_i, b_i, k_i]       the operator's block of each factor, as the stack of its leg
    //      X[r_o.. | k_o.. | b_c..]  the zip of a, the core W and the stacks, o the legs without a factor and c those with one
    //      Z[l_0..l_n]              X with its axes in leg order, l_i = (r_i k_i) or b_i
    //      dest[offset + l] += coeff Z[l]
    //
    // The zip closes the legs whose factors shrink them most (r_i k_i / b_i) first: its running tensor is the result widened by
    // that ratio of every leg still to close, which is the square of the bond product for a Hadamard product.  dest is the storage
    // view (linalg::buffer_view) of the destination tensor.
    template <typename T, typename backend, typename Optype, typename Atype, typename dest_view>
    void add_dense_section(const Optype &op, const Atype &a, const T &coeff, const std::vector<const linalg::matrix<T, backend> *> &factors,
                           const std::vector<typename backend::size_type> &offset, const std::vector<typename backend::size_type> &dest_dims, dest_view dest,
                           dense_core_workspace<T, backend> &ws)
    {
        using size_type = typename backend::size_type;
        using engine = linalg::indexed::dense_core<T, backend>;
        const size_type n = a.nmodes();
        ASSERT(op.dense_child_dims().size() == n, "Failed to apply a dense section.  Its child dimensions do not match the node's number of children.");

        ws.r.assign(op.dense_child_dims().begin(), op.dense_child_dims().end());
        ws.r.push_back(op.dense_width());
        ws.k.assign(a.dims().begin(), a.dims().end());
        ws.k.push_back(a.hrank());
        ws.b.resize(n + 1);
        if (ws.stacks.size() < n + 1){ws.stacks.resize(n + 1);}

        std::vector<size_type> closed;
        for (size_type i = 0; i <= n; ++i)
        {
            const size_type r = ws.r[i], k = ws.k[i];
            ws.b[i] = r * k;
            if (i >= factors.size() || factors[i] == nullptr){continue;}
            const auto &F = *factors[i];
            const size_type b = F.shape(i < n ? 0 : 1);
            ASSERT(offset[i] + r * k <= F.shape(i < n ? 1 : 0), "Failed to apply a dense section.  A factor does not cover the operator's block of its axis.");
            CALL_AND_HANDLE(ws.stacks[i].resize(r, b * k), "Failed to resize a dense core operator stack.");
            if (i < n)
            {
                // the columns [b, (r k)] of the block, then S[r, b, k]
                CALL_AND_HANDLE(ws.y.resize(b, r * k), "Failed to resize the dense core scratch buffer.");
                linalg::dispatch<backend>([&](auto ops){ ops.copy_matrix_subblock(b, r * k, F.read() + offset[i], F.shape(1), ws.y.write(), r * k); });
                CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(ws.y.storage(), {b, r, k}, {1, 0, 2}, ws.stacks[i].storage()), "Failed to gather a carried factor as an operator stack.");
            }
            else
            {
                // the rows [(r k), b] of the block are contiguous
                CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(linalg::subview_from(F.storage(), offset[n] * b), {r, k, b}, {0, 2, 1}, ws.stacks[n].storage()), "Failed to gather the parent factor as an operator stack.");
            }
            ws.b[i] = b;
            closed.push_back(i);
        }
        std::stable_sort(closed.begin(), closed.end(), [&ws](size_type i, size_type j){return ws.b[i] * ws.r[j] * ws.k[j] < ws.b[j] * ws.r[i] * ws.k[i];});
        CALL_AND_HANDLE(engine::zip(a.as_matrix().storage(), op.dense_tensor(), closed, ws), "Failed to contract the dense core with the node tensor.");

        // X[r_o.. | k_o.. | b_c..] -> Z[l_0..l_n], and the position of the operator's block in dest
        const size_type nopen = n + 1 - closed.size();
        std::vector<size_type> xdims(nopen + n + 1), perm, stride(n + 1, 1);
        for (size_type i = n; i-- > 0;){stride[i] = stride[i + 1] * dest_dims[i + 1];}
        size_type start = 0;
        for (size_type i = 0, io = 0; i <= n; ++i)
        {
            const auto c = std::find(closed.begin(), closed.end(), i);
            if (c == closed.end())
            {
                ASSERT(offset[i] + ws.b[i] <= dest_dims[i], "Failed to apply a dense section.  The operator's block lies outside its axis.");
                xdims[io] = ws.r[i];
                xdims[nopen + io] = ws.k[i];
                perm.push_back(io);
                perm.push_back(nopen + io++);
                start += offset[i] * stride[i];
            }
            else
            {
                ASSERT(ws.b[i] == dest_dims[i], "Failed to apply a dense section.  A factor does not match its axis.");
                const size_type ic = 2 * nopen + static_cast<size_type>(c - closed.begin());
                xdims[ic] = ws.b[i];
                perm.push_back(ic);
            }
        }
        CALL_AND_HANDLE(ws.y.resize(1, ws.x.size()), "Failed to resize the dense core scratch buffer.");
        CALL_AND_HANDLE(ttn_algebra_detail::permute_axes<backend>(ws.x.storage(), xdims, perm, ws.y.storage()), "Failed to order the axes of a dense section's action.");
        CALL_AND_HANDLE(linalg::dispatch<backend>([&](auto ops){ ops.scatter_accumulate_block(typename linalg::device_type<T, backend>::type(coeff), start, ws.y.read(), ws.y.size() / ws.b[n], ws.b[n], dest.read_write(), ws.b, stride); }),
                        "Failed to accumulate the action of a dense section.");
    }

    template <typename T, typename backend>
    class sop_ttn_contraction_engine;

    template <typename T>
    class sop_ttn_contraction_engine<T, linalg::blas_backend>
    {
    public:
        using backend = linalg::blas_backend;
        using ttn_type = ttn<T, backend>;
        using size_type = typename ttn_type::size_type;

        template <typename ntype>
        static inline bool node_has_identity(const ntype &op)
        {
            bool has_identity = false;

            for (size_t ind = 0; ind < op.nterms(); ++ind)
            {
                if (op.is_identity_spf_at(ind))
                {
                    has_identity = true;
                }
            }
            return has_identity;
        }

        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_branch(const Optype &cinf, const Atype &a, Btype &b, bool include_constant_contribution, const T &Eshift, T coeff = T(1.0), const std::vector<size_type> &dest_dims_in = {}, const std::vector<size_type> &offset_in = {}, bool dense = true)
        {
            size_type N = cinf.size();
            const auto &op = cinf();

            // set up arrays containing the total number of child indices and also get the index
            // associated with the identity operator along each bond
            std::vector<size_type> opdims(N + 1);
            std::vector<size_type> Adims(N + 1);
            std::vector<size_type> idind(N);

            // determine whether we need to increment a new identity term and work out the operator hrank.
            bool identity_added = false;
            size_type ophrank = op.nterms();
            if (include_constant_contribution && !cinf.is_root())
            {
                identity_added = node_has_identity(op);
                ophrank += identity_added ? 0 : 1;
            }

            // now iterate through each of the child nodes of this node and determine their hrank and
            for (size_type i = 0; i < N; ++i)
            {
                opdims[i] = cinf[i]().nterms();
                bool child_identity_added = false;
                if (include_constant_contribution)
                {
                    child_identity_added = node_has_identity(cinf[i]());
                    opdims[i] += child_identity_added ? 0 : 1;
                }

                Adims[i] = a.dim(i);

                bool child_identity_present = node_has_identity(cinf[i]());
                if (child_identity_present)
                {
                    for (size_type ind = 0; ind < cinf[i]().nterms(); ++ind)
                    {
                        if (cinf[i]().is_identity_spf_at(ind))
                        {
                            idind[i] = ind;
                            break;
                        }
                    }
                }
                else
                {
                    idind[i] = cinf[i]().nterms();
                }
            }

            // now finish setting up the dimension arrays.
            Adims[N] = a.hrank();
            opdims[N] = ophrank;

            std::vector<size_type> dest_dims(N + 1);
            if (dest_dims_in.empty())
            {
                for (size_type i = 0; i < N + 1; ++i)
                {
                    dest_dims[i] = opdims[i] * Adims[i];
                }
            }
            else
            {
                ASSERT(dest_dims_in.size() == N + 1, "Invalid dest_dims size for sop_ttn_contraction_branch.");
                dest_dims = dest_dims_in;
            }

            std::vector<size_type> offset(N + 1, 0);
            if (!offset_in.empty())
            {
                ASSERT(offset_in.size() == N + 1, "Invalid offset size for sop_ttn_contraction_branch.");
                offset = offset_in;
            }

            // standard backward-pass stride computation from dest_dims - 
            std::vector<size_type> dest_stride(N + 1);
            dest_stride[N] = 1;
            for (size_type j = 1; j < N + 1; ++j)
            {
                size_type kd = N - j;
                dest_stride[kd] = dest_stride[kd + 1] * dest_dims[kd + 1];
            }

            // and store the index of the operator element
            std::vector<size_type> opind(N + 1);

            // get the matrix representation of A
            const auto &Ai = a.as_matrix();

            // the blas engine accumulates into the host elements directly
            auto *Bv = b.read_write();

            // the dense section, by direct contraction with its core
            const size_type dw = op.dense_width();
            if (dw > 0 && dense)
            {
                dense_core_workspace<T, backend> ws;
                CALL_AND_HANDLE(add_dense_section(op, a, cinf.is_root() ? coeff : T(1.0), std::vector<const linalg::matrix<T, backend> *>(), offset, dest_dims, b.storage(), ws),
                                "Failed to apply the dense section of the operator node.");
            }

            // now in this case we don't need to perform any contractions it is simply a sparse tensor, tensor kron prod
            for (size_type ind = dw; ind < op.nterms(); ++ind)
            {
                // the terms of the root are summed on its single parent index
                opind[N] = cinf.is_root() ? 0 : ind;

                T rcoeff = 1;
                if (cinf.is_root())
                {
                    rcoeff *= coeff * op[ind].coeff();
                }

                if (op[ind].is_identity_spf())
                {
                    // set the current indexing object.  This is done by first filling it with the identity terms then updating
                    // from the required spf_indexing object
                    std::copy_n(idind.begin(), N, opind.begin());

                    // expand out the index
                    size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);

                    // and add the identity block to the matrix
                    add_block(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
                }
                else
                {
                    for (size_type ri = 0; ri < op[ind].nspf_terms(); ++ri)
                    {
                        // set the current indexing object.  This is done by first filling it with the identity terms then updating
                        // from the required spf_indexing object
                        std::copy_n(idind.begin(), N, opind.begin());

                        // determine the multi-index associated with the operator node
                        const auto &spinds = op[ind].spf_indexing()[ri];
                        for (size_type ni = 0; ni < spinds.size(); ++ni)
                        {
                            size_type nu = spinds[ni][0];
                            size_type cri = spinds[ni][1];
                            opind[nu] = cri;
                        }

                        // expand out the index
                        size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);

                        // compute the coefficient from the operator term
                        T lcoeff = rcoeff * op[ind].spf_coeff(ri);

                        // set the block of the result
                        add_block(lcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
                    }
                }
            }

            // now if we need to augment with an identity term (constant contribution, non-root, and
            // no identity already present among the real terms), add it to the result matrix
            if (include_constant_contribution && !cinf.is_root() && !identity_added)
            {
                T rcoeff(1);

                // set up the operator index element
                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = op.nterms();

                // expand out the index
                size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);

                // and add the identity block to the matrix
                add_block(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
            }

            if (cinf.is_root() && include_constant_contribution)
            {
                T rcoeff = coeff * Eshift;

                // set up the operator index element
                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = 0;

                // expand out the index
                size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);

                // and add the identity block to the matrix
                add_block(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
            }
        }

        template <typename A1type, typename Bvtype>
        static inline void add_block(const T &lcoeff, size_type coeff_index, const A1type &Ai, Bvtype &Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            size_type N = Adims.size() - 1;
            std::vector<size_type> Aind(N + 1);
            // reset the a index array to zero
            std::fill(Aind.begin(), Aind.end(), 0);
            // now we iterate over the rows and oclumns of the Ai matrix
            for (size_type ad = 0; ad < Ai.shape(0); ++ad)
            {
                // set its final index
                for (size_type ah = 0; ah < Ai.shape(1); ++ah)
                {
                    Aind[N] = ah;

                    // now combine the coefficient index and the matrix index to get the output index
                    size_type index = coeff_index + expand_matrix_index(Aind, dest_stride);

                    // and set its value as the product of the two terms
                    Bv[index] += lcoeff * Ai(ad, ah);
                }

                // and increment the current index.
                // attempt to increment the current last index
                size_type mind = N - 1;
                ++Aind[mind];
                // while we have reached the limit of the currently active index
                while (Aind[mind] == Adims[mind])
                {
                    // reset it to zero
                    Aind[mind] = 0;
                    // and as long as we haven't reach the fron
                    if (mind != 0)
                    {
                        // decrement the index we are updating
                        mind = mind - 1;

                        // and increment that value
                        ++Aind[mind];
                    }
                    else
                    {
                        break;
                    }
                }
            }
        }

        static inline size_type expand_coeff_index(const std::vector<size_type> &opind, const std::vector<size_type> &Adims, const std::vector<size_type> &offset, const std::vector<size_type> &dest_stride)
        {
            size_type ret = 0;
            for (size_type i = 0; i < opind.size(); ++i)
            {
                ret += (offset[i] + opind[i] * Adims[i]) * dest_stride[i];
            }
            return ret;
        }

        static inline size_type expand_matrix_index(const std::vector<size_type> &Aind, const std::vector<size_type> &dest_stride)
        {
            size_type ret = 0;
            for (size_type i = 0; i < Aind.size(); ++i)
            {
                ret += Aind[i] * dest_stride[i];
            }
            return ret;
        }
    };

#ifdef PYTTN_BUILD_CUDA
    template <typename T>
    class sop_ttn_contraction_engine<T, linalg::cuda_backend>
    {
    public:
        using backend = linalg::cuda_backend;
        using ttn_type = ttn<T, backend>;
        using size_type = typename ttn_type::size_type;

        template <typename ntype>
        static inline bool node_has_identity(const ntype &op)
        {
            bool has_identity = false;
            // see the blas_backend version's comment - is_identity_spf_at is valid across both
            // sections of a hybrid sparse/dense node, op[ind] ASSERTs on a dense index.
            for (size_t ind = 0; ind < op.nterms(); ++ind)
            {
                if (op.is_identity_spf_at(ind))
                {
                    has_identity = true;
                }
            }
            return has_identity;
        }

        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_branch(const Optype &cinf, const Atype &a, Btype &b, bool include_constant_contribution, const T &Eshift, T coeff = T(1.0), const std::vector<size_type> &dest_dims_in = {}, const std::vector<size_type> &offset_in = {}, bool dense = true)
        {
            size_type N = cinf.size();
            const auto &op = cinf();

            std::vector<size_type> opdims(N + 1);
            std::vector<size_type> Adims(N + 1);
            std::vector<size_type> idind(N);

            bool identity_added = false;
            size_type ophrank = op.nterms();
            if (include_constant_contribution && !cinf.is_root())
            {
                identity_added = node_has_identity(op);
                ophrank += identity_added ? 0 : 1;
            }

            for (size_type i = 0; i < N; ++i)
            {
                opdims[i] = cinf[i]().nterms();
                bool child_identity_added = false;
                if (include_constant_contribution)
                {
                    child_identity_added = node_has_identity(cinf[i]());
                    opdims[i] += child_identity_added ? 0 : 1;
                }

                Adims[i] = a.dim(i);

                bool child_identity_present = node_has_identity(cinf[i]());
                if (child_identity_present)
                {
                    for (size_type ind = 0; ind < cinf[i]().nterms(); ++ind)
                    {
                        if (cinf[i]().is_identity_spf_at(ind))
                        {
                            idind[i] = ind;
                            break;
                        }
                    }
                }
                else
                {
                    idind[i] = cinf[i]().nterms();
                }
            }

            Adims[N] = a.hrank();
            opdims[N] = ophrank;

            std::vector<size_type> dest_dims(N + 1);
            if (dest_dims_in.empty())
            {
                for (size_type i = 0; i < N + 1; ++i)
                {
                    dest_dims[i] = opdims[i] * Adims[i];
                }
            }
            else
            {
                ASSERT(dest_dims_in.size() == N + 1, "Invalid dest_dims size for sop_ttn_contraction_branch.");
                dest_dims = dest_dims_in;
            }

            std::vector<size_type> offset(N + 1, 0);
            if (!offset_in.empty())
            {
                ASSERT(offset_in.size() == N + 1, "Invalid offset size for sop_ttn_contraction_branch.");
                offset = offset_in;
            }

            std::vector<size_type> dest_stride(N + 1);
            dest_stride[N] = 1;
            for (size_type j = 1; j < N + 1; ++j)
            {
                size_type kd = N - j;
                dest_stride[kd] = dest_stride[kd + 1] * dest_dims[kd + 1];
            }

            std::vector<size_type> opind(N + 1);

            const auto &Ai = a.as_matrix();
            auto Bv = b.storage();

            // the dense section, by direct contraction with its core
            const size_type dw = op.dense_width();
            if (dw > 0 && dense)
            {
                dense_core_workspace<T, backend> ws;
                CALL_AND_HANDLE(add_dense_section(op, a, cinf.is_root() ? coeff : T(1.0), std::vector<const linalg::matrix<T, backend> *>(), offset, dest_dims, Bv, ws),
                                "Failed to apply the dense section of the operator node.");
            }

            for (size_type ind = dw; ind < op.nterms(); ++ind)
            {
                // the terms of the root are summed on its single parent index
                opind[N] = cinf.is_root() ? 0 : ind;

                T rcoeff = 1;
                if (cinf.is_root())
                {
                    rcoeff *= coeff * op[ind].coeff();
                }

                if (op[ind].is_identity_spf())
                {
                    std::copy_n(idind.begin(), N, opind.begin());
                    size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);
                    add_block<backend>(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
                }
                else
                {
                    for (size_type ri = 0; ri < op[ind].nspf_terms(); ++ri)
                    {
                        std::copy_n(idind.begin(), N, opind.begin());
                        const auto &spinds = op[ind].spf_indexing()[ri];
                        for (size_type ni = 0; ni < spinds.size(); ++ni)
                        {
                            size_type nu = spinds[ni][0];
                            size_type cri = spinds[ni][1];
                            opind[nu] = cri;
                        }

                        size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);
                        T lcoeff = rcoeff * op[ind].spf_coeff(ri);
                        add_block<backend>(lcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
                    }
                }
            }

            if (include_constant_contribution && !cinf.is_root() && !identity_added)
            {
                T rcoeff(1);

                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = op.nterms();

                size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);
                add_block<backend>(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
            }

            if (cinf.is_root() && include_constant_contribution)
            {
                T rcoeff = coeff * Eshift;

                std::copy_n(idind.begin(), N, opind.begin());
                opind[N] = 0;

                size_type coeff_index = expand_coeff_index(opind, Adims, offset, dest_stride);
                add_block<backend>(rcoeff, coeff_index, Ai, Bv, Adims, dest_stride);
            }
        }

        template <typename BackendT, typename A1type, typename BvViewType>
        static inline void add_block(const T &lcoeff, size_type coeff_index, const A1type &Ai, BvViewType &Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            using device_T = typename linalg::device_type<T, BackendT>::type;
            device_T dlcoeff(lcoeff);
            CALL_AND_HANDLE(
                linalg::dispatch<BackendT>([&](auto ops){ ops.scatter_accumulate_block(dlcoeff, coeff_index, Ai.read(), Ai.shape(0), Ai.shape(1), Bv.read_write(), Adims, dest_stride); }),
                "Failed to scatter-accumulate block on cuda backend.");
        }

        static inline size_type expand_coeff_index(const std::vector<size_type> &opind, const std::vector<size_type> &Adims, const std::vector<size_type> &offset, const std::vector<size_type> &dest_stride)
        {
            size_type ret = 0;
            for (size_type i = 0; i < opind.size(); ++i)
            {
                ret += (offset[i] + opind[i] * Adims[i]) * dest_stride[i];
            }
            return ret;
        }
    };

#endif

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_SOP_TTN_CONTRACTION_HPP_//
