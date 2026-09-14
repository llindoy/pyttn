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

#include <linalg/linalg.hpp>
#include <common/work_dispatcher.hpp>

#include "ttn.hpp"
#include "../operators/sop_operator.hpp"

namespace ttns
{

    template <typename T, typename backend>
    class sop_ttn_contraction_engine;

    template <typename T>
    class sop_ttn_contraction_engine<T, linalg::blas_backend>
    {
    public:
        using backend = linalg::blas_backend;
        using sop_type = sop_operator<T, backend>;
        using ttn_type = ttn<T, backend>;
        using size_type = typename ttn_type::size_type;
        using real_type = typename ttn_type::real_type;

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

        // function for resizing the output tensor so that it is large enough to store the result of the contraction of op and A.
        // This also validates the sizes of op and A to ensure that all of the operators are valid sizes.
        static inline bool resize_output_network(const sop_type &Op, const ttn_type &A, ttn_type &B, real_type cutoff = real_type(1e-12))
        {
            const auto &cinf = Op.contraction_info();
            ASSERT(has_same_structure(cinf, A), "Cannot perform sop ttn contraction.  The input sop and ttn do not have the same tensor network topologies.");

            // if B does not have the same topology as A.  Then we will allocate an empty ttn using the construct topology function.
            // This sets up the node structure but doesn't ever allocate the node sizes.
            if (!has_same_structure(A, B))
            {
                B.reallocate(A);
                B.copy_mode_structure(A);
            }

            // B is placed the same way as A, and A's own nodes are (re-)stamped from their
            // current sizes before they are read below.
            B.copy_residency_policy(A);
            A.apply_residency_policy();

            bool include_constant_contribution = (std::abs(Op.Eshift()) > cutoff);

            // now we iterate over every node in the tensor networks and we use the sizes of op and A to determine the sizes of B.
            for (size_type i = 0; i < A.size(); ++i)
            {
                bool is_leaf = A[i].is_leaf();
                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();

                // determine the bond dimension pointing up the node and optionally add on the identity term if it isn't present
                // and the sop includes a constant contribution
                size_type ophrank = op().nterms();

                if (include_constant_contribution)
                {
                    ophrank += node_has_identity(op()) ? 0 : 1;
                }
                // if this is an interior node.  Then B is just the tensor kronecker product of the two nodes
                if (!is_leaf)
                {
                    try
                    {
                        size_type maxhrank = a.max_hrank();

                        size_type bhrank = a.hrank() * ophrank;

                        if (bhrank > maxhrank)
                        {
                            maxhrank = bhrank;
                        }

                        std::vector<size_type> dimen(A[i].size());
                        std::vector<size_type> maxdimen(A[i].size());
                        for (size_type cind = 0; cind < A[i].size(); ++cind)
                        {
                            // determine the bond dimension pointing downwards to the child node and optionally add on the identity term if it isn't present
                            // and the sop includes a constant contribution
                            size_type opmode_dim = op[cind]().nterms();
                            if (include_constant_contribution)
                            {
                                opmode_dim += node_has_identity(op[cind]()) ? 0 : 1;
                            }

                            // work out the bond dimensions pointing to each of the children nodes
                            dimen[cind] = a.dim(cind) * (opmode_dim);
                            maxdimen[cind] = a.dim(cind, true);
                            if (dimen[cind] > maxdimen[cind])
                            {
                                maxdimen[cind] = dimen[cind];
                            }
                        }

                        // allocate the new b array object
                        b.reallocate(maxhrank, maxdimen);
                        b.resize(bhrank, dimen);
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to determine size of output TN.  Error at branch node.");
                    }
                    B.stamp_node(i);
                }
                // if we are at a leaf node.  First we check to make sure we can perform the requested truncation then
                else
                {

                    try
                    {
                        size_type maxhrank = a.max_hrank();
                        size_type bhrank = a.hrank() * ophrank;

                        if (bhrank > maxhrank)
                        {
                            maxhrank = bhrank;
                        }

                        std::vector<size_type> dimen(1);
                        dimen[0] = a.dimen();

                        b.reallocate(maxhrank, dimen);
                        b.resize(bhrank, dimen);
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to determine size of output TN.  Error at branch node.");
                    }
                    B.stamp_node(i);
                }
            }

            return include_constant_contribution;
        }

        static inline void sop_ttn_contraction(const sop_type &Op, const ttn_type &A, ttn_type &B, T coeff = T(1.0), real_type cutoff = real_type(1e-12))
        {
            bool include_constant = false;
            CALL_AND_HANDLE(include_constant = resize_output_network(Op, A, B, cutoff), "Failed to perform sop ttn contraction.  Failed to resize output TTN.");

            const auto &cinf = Op.contraction_info();
            // now we know that B is the correct size we perform the exact contractions.
            // For all interior nodes.  This just corresponds to a kronecker product.
            // For all exterior nodes.  We actually need to perform the required contractions.

            dispatch_work_items<backend>(A.size(), backend::get_internal_dispatch_num_threads(), 0, [&](size_type i, size_type)
            {
                linalg::residency::current_side_scope<backend> _side(B.node_placement(i));

                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();
                // start by filling the output matrix with zeros
                b.as_matrix().fill_zeros();

                if (A[i].is_leaf())
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_leaf(Op, op(), a, b, include_constant), "Failed to perform leaf contraction.")
                }
                else
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_branch(op, a, b, include_constant, Op.Eshift(), coeff), "Failed to perform branch contraction.")
                }
            });

            //force orthogonalisation after the contraction
            CALL_AND_HANDLE(B.orthogonalise(true), "Failed to orthogonalise ttn after sop ttn contraction.");
        }

        static inline void sop_ttn_contraction_zip_up(const sop_type &Op, const ttn_type &A, ttn_type &B, T coeff = T(1.0), real_type tol = real_type(0), size_type nchi = 0, real_type cutoff = real_type(1e-12))
        {
            bool include_constant = false;
            CALL_AND_HANDLE(include_constant = resize_output_network(Op, A, B, cutoff), "Failed to perform sop ttn contraction.  Failed to resize output TTN.");

            const auto &cinf = Op.contraction_info();
            // now we know that B is the correct size we perform the exact contractions.
            // For all interior nodes.  This just corresponds to a kronecker product.
            // For all exterior nodes.  We actually need to perform the required contractions.

            for (size_type i = 0; i < A.size(); ++i)
            {
                linalg::residency::current_side_scope<backend> _side(B.node_placement(i));

                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();
                // start by filling the output matrix with zeros
                b.as_matrix().fill_zeros();

                if (A[i].is_leaf())
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_leaf(Op, op(), a, b, include_constant), "Failed to perform leaf contraction.")
                }
                else
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_branch(op, a, b, include_constant, Op.Eshift(), coeff), "Failed to perform branch contraction.")
                }
            }

            //force orthogonalisation after contraction
            CALL_AND_HANDLE(B.orthogonalise(true), "Failed to orthogonalise ttn after sop ttn contraction.");
        }

    public:
        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_leaf(const sop_type &Op, const Optype &op, const Atype &a, Btype &b, bool include_constant_contribution)
        {
            // allocate the HA matrix so that it is large enough to store contraction results
            linalg::matrix<T, backend> temp(a.as_matrix().shape());

            ASSERT(op.dense_width() == 0, "Failed to perform leaf contraction.  Leaf nodes carrying a dense section are not supported.");

            bool identity_added = false;
            size_type ophrank = op.nterms();
            if (include_constant_contribution)
            {
                identity_added = node_has_identity(op);
                ophrank += identity_added ? 0 : 1;
            }

            linalg::tensor<T, 3, backend> HA(ophrank, a.as_matrix().shape(0), a.as_matrix().shape(1));
            HA.fill_zeros();

            // compute the action of each of the primitive operators on each term.
            for (size_type ind = 0; ind < op.nterms(); ++ind)
            {
                // if the mode is the identity operator then we just add on the matrix value of our tensor
                if (op[ind].is_identity_spf())
                {
                    HA[ind] += a.as_matrix();
                }
                else
                {
                    // otherwise we iterate over all of the terms in this term apply the action of the operator
                    // onto the site tensor and add that to the result
                    for (size_type i = 0; i < op[ind].nspf_terms(); ++i)
                    {
                        auto &indices = op[ind].spf_indexing()[i][0];
                        CALL_AND_HANDLE(Op[indices[0]][indices[1]].apply(a.as_matrix(), temp), "Failed to apply leaf operator.");
                        HA[ind] += op[ind].spf_coeff(i) * temp;
                    }
                }
            }
            // if we have had to augment the operator with an additional identity term we add this at the end
            if (include_constant_contribution && !identity_added)
            {
                HA[op.nterms()] = a.as_matrix();
            }

            // and transpose the result so that we have the correct structure
            auto bv = b.as_matrix().reinterpret_shape(a.as_matrix().shape(0), ophrank, a.as_matrix().shape(1));
            bv = linalg::transpose(HA, {1, 0, 2});
        }

        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_branch(const Optype &cinf, const Atype &a, Btype &b, bool include_constant_contribution, const T &Eshift, T coeff = T(1.0), const std::vector<size_type> &dest_dims_in = {}, const std::vector<size_type> &offset_in = {}, size_type max_cols_per_chunk = 0)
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

            auto *Bv = b.buffer();

            const size_type dw = op.dense_width();
            if (dw > 0)
            {
                T rcoeff = cinf.is_root() ? coeff : T(1.0);
                CALL_AND_HANDLE(add_dense_block(op, rcoeff, Ai, Bv, Adims, offset, dest_stride, max_cols_per_chunk),
                                "Failed to scatter the dense section of the operator node.");
            }

            // now in this case we don't need to perform any contractions it is simply a sparse tensor, tensor kron prod
            for (size_type ind = dw; ind < op.nterms(); ++ind)
            {
                opind[N] = ind;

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

        // Bulk scatter of a node's dense section into the output tensor.
        template <typename Optype, typename A1type, typename Bvtype>
        static inline void add_dense_block(const Optype &op, const T &rcoeff, const A1type &Ai, Bvtype *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &offset, const std::vector<size_type> &dest_stride, size_type max_cols_per_chunk)
        {
            const size_type N = Adims.size() - 1;
            const auto &nd = op.dense_tensor();
            const auto &dims = op.dense_child_dims();
            const size_type dw = op.dense_width();
            const size_type nrows = nd.shape(0);

            ASSERT(dims.size() == N, "Failed to scatter the dense section.  The dense block's child dimensions do not match the node's number of children.");

            const size_type Arows = Ai.shape(0);
            const size_type Acols = Ai.shape(1);

            std::vector<size_type> adoff(Arows, 0);
            {
                std::vector<size_type> aind(N, 0);
                for (size_type ad = 0; ad < Arows; ++ad)
                {
                    size_type s = 0;
                    for (size_type i = 0; i < N; ++i)
                    {
                        s += aind[i] * dest_stride[i];
                    }
                    adoff[ad] = s;
                    for (size_type i = N; i-- > 0;)
                    {
                        if (++aind[i] < Adims[i])
                        {
                            break;
                        }
                        aind[i] = 0;
                    }
                }
            }

            // constant part of the destination index - this term's own placement offset
            size_type base0 = offset[N];
            for (size_type i = 0; i < N; ++i)
            {
                base0 += offset[i] * dest_stride[i];
            }

            const size_type chunk = (max_cols_per_chunk == 0 || max_cols_per_chunk > dw) ? dw : max_cols_per_chunk;
            const T *ndbuf = nd.buffer();
            const T *Abuf = Ai.buffer();

            for (size_type flat = 0; flat < nrows; ++flat)
            {
                size_type rem = flat;
                size_type cbase = 0;
                for (size_type i = N; i-- > 0;)
                {
                    size_type ci = rem % dims[i];
                    rem /= dims[i];
                    cbase += ci * Adims[i] * dest_stride[i];
                }

                const T *w = ndbuf + flat * dw;
                for (size_type o0 = 0; o0 < dw; o0 += chunk)
                {
                    const size_type nb = (chunk < dw - o0) ? chunk : (dw - o0);
                    for (size_type ad = 0; ad < Arows; ++ad)
                    {
                        Bvtype *dst = Bv + (base0 + cbase + adoff[ad] + o0 * Acols);
                        const T *arow = Abuf + ad * Acols;
                        for (size_type o = 0; o < nb; ++o)
                        {
                            const T wv = rcoeff * w[o0 + o];
                            if (wv == T(0))
                            {
                                continue;
                            }
                            Bvtype *row = dst + o * Acols;
                            for (size_type k = 0; k < Acols; ++k)
                            {
                                row[k] += wv * arow[k];
                            }
                        }
                    }
                }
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
        using sop_type = sop_operator<T, backend>;
        using ttn_type = ttn<T, backend>;
        using size_type = typename ttn_type::size_type;
        using real_type = typename ttn_type::real_type;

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

        static inline bool resize_output_network(const sop_type &Op, const ttn_type &A, ttn_type &B, real_type cutoff = real_type(1e-12))
        {
            const auto &cinf = Op.contraction_info();
            ASSERT(has_same_structure(cinf, A), "Cannot perform sop ttn contraction.  The input sop and ttn do not have the same tensor network topologies.");

            if (!has_same_structure(A, B))
            {
                B.reallocate(A);
                B.copy_mode_structure(A);
            }

            // B is placed the same way as A, and A's own nodes are (re-)stamped from their
            // current sizes before they are read below.
            B.copy_residency_policy(A);
            A.apply_residency_policy();

            bool include_constant_contribution = (std::abs(Op.Eshift()) > cutoff);

            for (size_type i = 0; i < A.size(); ++i)
            {
                bool is_leaf = A[i].is_leaf();
                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();

                size_type ophrank = op().nterms();

                if (include_constant_contribution)
                {
                    ophrank += node_has_identity(op()) ? 0 : 1;
                }
                if (!is_leaf)
                {
                    try
                    {
                        size_type maxhrank = a.max_hrank();

                        size_type bhrank = a.hrank() * ophrank;

                        if (bhrank > maxhrank)
                        {
                            maxhrank = bhrank;
                        }

                        std::vector<size_type> dimen(A[i].size());
                        std::vector<size_type> maxdimen(A[i].size());
                        for (size_type cind = 0; cind < A[i].size(); ++cind)
                        {
                            size_type opmode_dim = op[cind]().nterms();
                            if (include_constant_contribution)
                            {
                                opmode_dim += node_has_identity(op[cind]()) ? 0 : 1;
                            }

                            dimen[cind] = a.dim(cind) * (opmode_dim);
                            maxdimen[cind] = a.dim(cind, true);
                            if (dimen[cind] > maxdimen[cind])
                            {
                                maxdimen[cind] = dimen[cind];
                            }
                        }

                        b.reallocate(maxhrank, maxdimen);
                        b.resize(bhrank, dimen);
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to determine size of output TN.  Error at branch node.");
                    }
                    B.stamp_node(i);
                }
                else
                {
                    try
                    {
                        size_type maxhrank = a.max_hrank();
                        size_type bhrank = a.hrank() * ophrank;

                        if (bhrank > maxhrank)
                        {
                            maxhrank = bhrank;
                        }

                        std::vector<size_type> dimen(1);
                        dimen[0] = a.dimen();

                        b.reallocate(maxhrank, dimen);
                        b.resize(bhrank, dimen);
                    }
                    catch (const std::exception &ex)
                    {
                        logging::error(ex.what());
                        RAISE_EXCEPTION("Failed to determine size of output TN.  Error at branch node.");
                    }
                    B.stamp_node(i);
                }
            }

            return include_constant_contribution;
        }

        static inline void sop_ttn_contraction(const sop_type &Op, const ttn_type &A, ttn_type &B, T coeff = T(1.0), real_type cutoff = real_type(1e-12))
        {
            bool include_constant = false;
            CALL_AND_HANDLE(include_constant = resize_output_network(Op, A, B, cutoff), "Failed to perform sop ttn contraction.  Failed to resize output TTN.");

            const auto &cinf = Op.contraction_info();
            for (size_type i = 0; i < A.size(); ++i)
            {
                linalg::residency::current_side_scope<backend> _side(B.node_placement(i));

                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();
                b.as_matrix().fill_zeros();

                if (A[i].is_leaf())
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_leaf(Op, op(), a, b, include_constant), "Failed to perform leaf contraction.")
                }
                else
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_branch(op, a, b, include_constant, Op.Eshift(), coeff), "Failed to perform branch contraction.")
                }
            }

            CALL_AND_HANDLE(B.orthogonalise(true), "Failed to orthogonalise ttn after sop ttn contraction.");
        }

        static inline void sop_ttn_contraction_zip_up(const sop_type &Op, const ttn_type &A, ttn_type &B, T coeff = T(1.0), real_type tol = real_type(0), size_type nchi = 0, real_type cutoff = real_type(1e-12))
        {
            bool include_constant = false;
            CALL_AND_HANDLE(include_constant = resize_output_network(Op, A, B, cutoff), "Failed to perform sop ttn contraction.  Failed to resize output TTN.");

            const auto &cinf = Op.contraction_info();
            for (size_type i = 0; i < A.size(); ++i)
            {
                linalg::residency::current_side_scope<backend> _side(B.node_placement(i));

                const auto &op = cinf[i];
                const auto &a = A[i]();
                auto &b = B[i]();
                b.as_matrix().fill_zeros();

                if (A[i].is_leaf())
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_leaf(Op, op(), a, b, include_constant), "Failed to perform leaf contraction.")
                }
                else
                {
                    CALL_AND_HANDLE(sop_ttn_contraction_branch(op, a, b, include_constant, Op.Eshift(), coeff), "Failed to perform branch contraction.")
                }
            }

            CALL_AND_HANDLE(B.orthogonalise(true), "Failed to orthogonalise ttn after sop ttn contraction.");
        }

    public:
        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_leaf(const sop_type &Op, const Optype &op, const Atype &a, Btype &b, bool include_constant_contribution)
        {
            linalg::matrix<T, backend> temp(a.as_matrix().shape());

            ASSERT(op.dense_width() == 0, "Failed to perform leaf contraction.  Leaf nodes carrying a dense section are not supported.");

            bool identity_added = false;
            size_type ophrank = op.nterms();
            if (include_constant_contribution)
            {
                identity_added = node_has_identity(op);
                ophrank += identity_added ? 0 : 1;
            }

            linalg::tensor<T, 3, backend> HA(ophrank, a.as_matrix().shape(0), a.as_matrix().shape(1));
            HA.fill_zeros();

            for (size_type ind = 0; ind < op.nterms(); ++ind)
            {
                if (op[ind].is_identity_spf())
                {
                    HA[ind] += a.as_matrix();
                }
                else
                {
                    for (size_type i = 0; i < op[ind].nspf_terms(); ++i)
                    {
                        auto &indices = op[ind].spf_indexing()[i][0];
                        CALL_AND_HANDLE(Op[indices[0]][indices[1]].apply(a.as_matrix(), temp), "Failed to apply leaf operator.");
                        HA[ind] += op[ind].spf_coeff(i) * temp;
                    }
                }
            }
            if (include_constant_contribution && !identity_added)
            {
                HA[op.nterms()] = a.as_matrix();
            }

            auto bv = b.as_matrix().reinterpret_shape(a.as_matrix().shape(0), ophrank, a.as_matrix().shape(1));
            bv = linalg::transpose(HA, {1, 0, 2});
        }
        template <typename Optype, typename Atype, typename Btype>
        static inline void sop_ttn_contraction_branch(const Optype &cinf, const Atype &a, Btype &b, bool include_constant_contribution, const T &Eshift, T coeff = T(1.0), const std::vector<size_type> &dest_dims_in = {}, const std::vector<size_type> &offset_in = {}, size_type max_cols_per_chunk = 0)
        {
            size_type N = cinf.size();
            const auto &op = cinf();

            // max_cols_per_chunk is a host cache-blocking hint for the blas path; the whole dense
            // section goes in one kernel launch here, so it is accepted for signature parity
            // and otherwise unused.
            (void)max_cols_per_chunk;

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
            auto *Bv = b.buffer();

            const size_type dw = op.dense_width();
            if (dw > 0)
            {
                T rcoeff = cinf.is_root() ? coeff : T(1.0);
                CALL_AND_HANDLE(add_dense_block<backend>(op, rcoeff, Ai, Bv, Adims, offset, dest_stride),
                                "Failed to scatter the dense section of the operator node.");
            }

            for (size_type ind = dw; ind < op.nterms(); ++ind)
            {
                opind[N] = ind;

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

        // Bulk scatter of a node's dense section - the cuda counterpart of the blas
        // specialisation's add_dense_block.  The index algebra (base0, and the per-row/per-A-row
        // offsets) matches that function exactly; here everything but base0 is computed inside
        // the kernel, so a single launch covers the whole section.
        template <typename BackendT, typename Optype, typename A1type, typename BvPtrType>
        static inline void add_dense_block(const Optype &op, const T &rcoeff, const A1type &Ai, BvPtrType *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &offset, const std::vector<size_type> &dest_stride)
        {
            const size_type N = Adims.size() - 1;
            const auto &nd = op.dense_tensor();
            const auto &dims = op.dense_child_dims();

            ASSERT(dims.size() == N, "Failed to scatter the dense section.  The dense block's child dimensions do not match the node's number of children.");

            // constant part of the destination index - this term's own placement offset
            size_type base0 = offset[N];
            for (size_type i = 0; i < N; ++i)
            {
                base0 += offset[i] * dest_stride[i];
            }

            using device_T = typename linalg::device_type<T, BackendT>::type;
            device_T drcoeff(rcoeff);
            CALL_AND_HANDLE(
                (linalg::backend_algebra<BackendT>::scatter_accumulate_dense_block(drcoeff, base0, Ai.buffer(), Ai.shape(0), Ai.shape(1), nd.buffer(), nd.shape(0), op.dense_width(), Bv, Adims, dims, dest_stride)),
                "Failed to scatter-accumulate the dense section on cuda backend.");
        }

        template <typename BackendT, typename A1type, typename BvPtrType>
        static inline void add_block(const T &lcoeff, size_type coeff_index, const A1type &Ai, BvPtrType *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            using device_T = typename linalg::device_type<T, BackendT>::type;
            device_T dlcoeff(lcoeff);
            CALL_AND_HANDLE(
                (linalg::backend_algebra<BackendT>::scatter_accumulate_block(dlcoeff, coeff_index, Ai.buffer(), Ai.shape(0), Ai.shape(1), Bv, Adims, dest_stride)),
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
