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

#ifndef PYTTN_TTNS_LIB_OPERATORS_OP_TO_TTNO_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_OP_TO_TTNO_HPP_

#include "sop_operator.hpp"
#include "site_operators/matrix_operators.hpp"
#include "ttn_to_sop.hpp"
#include "../op.hpp"
#include "../ttn/ttn.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

namespace ttns
{

    template <typename T>
    struct op_ttno_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        //Relative tolerance for truncating the operator's own bond dimension
        real_type tol_op = real_type(0);

        //Hard cap on the operator's bond dimension. 
        std::size_t nbond_op = 0;

        //cutoff for discarding terms
        real_type term_cutoff = real_type(0);

        // Emit each branch node's operator core as a single dense block
        // (sop_operator::set_dense) instead of enumerating it as r_up*nb sparse
        // (index, coefficient) terms.  Leaves always stay sparse regardless (one
        // site_operator per operator-bond index).  A dense core is applied by
        // direct contraction (add_dense_section) in place of one scatter per
        // sparse entry; not compatible with term_cutoff (mirrors
        // ttn_to_sop_options::dense).
        bool dense = true;
    };

    namespace op_ttno_detail
    {

        //A single node's operator core
        template <typename T>
        struct node_core
        {
            std::vector<std::size_t> child_slots;
            std::vector<std::size_t> shape;
            std::vector<T> data;
            bool acted_leaf = false;
        };

        template <typename Shape>
        std::size_t product(const Shape &s, std::size_t begin, std::size_t end)
        {
            std::size_t p = 1;
            for (std::size_t i = begin; i < end; ++i){ p *= s[i];}
            return p;
        }

        //Truncate an SVD to the rank implied by the operator options
        template <typename T, typename real_type>
        std::size_t retained_rank(const linalg::diagonal_matrix<real_type, linalg::blas_backend> &S, const op_ttno_options<T> &opt)
        {
            std::size_t nsv = S.size();
            if (nsv == 0){return 0;}

            std::size_t chi = nsv;
            if (opt.tol_op > real_type(0))
            {
                real_type thresh = opt.tol_op * std::abs(S(0, 0));
                std::size_t nkeep = 0;
                while (nkeep < nsv && std::abs(S(nkeep, nkeep)) > thresh){++nkeep;}
                chi = nkeep == 0 ? 1 : nkeep;
            }
            if (opt.nbond_op > 0){chi = std::min(chi, opt.nbond_op);}
            return chi;
        }

        //Fuse each mode's (row, col) legs and reorder the modes into tree order..
        template <typename T, typename backend>
        std::vector<T> permute_to_tree_order(const Op<T, backend> &op, const std::vector<std::size_t> &tree_positions)
        {
            const auto &dims = op.dims();
            std::size_t n = dims.size();
            std::size_t D = 1;
            for (auto d : dims){D *= d;}

            // strides of the operator's own (ascending) index order, last mode fastest
            std::vector<std::size_t> src_stride(n, 1);
            for (std::size_t i = n - 1; i-- > 0;){src_stride[i] = src_stride[i + 1] * dims[i + 1];}

            // strides of the output, one fused axis per mode in tree order
            std::vector<std::size_t> dst_stride(n, 1);
            for (std::size_t p = n - 1; p-- > 0;)
            {
                std::size_t q = tree_positions[p + 1];
                dst_stride[p] = dst_stride[p + 1] * dims[q] * dims[q];
            }

            // the source matrix may live on the device; pull it to the host once
            linalg::matrix<T, linalg::blas_backend> host(op.matrix());

            std::vector<T> out(D * D, T(0));
            std::vector<std::size_t> s(n), sp(n);
            for (std::size_t row = 0; row < D; ++row)
            {
                std::size_t r = row;
                for (std::size_t i = 0; i < n; ++i)
                {
                    s[i] = r / src_stride[i];
                    r -= s[i] * src_stride[i];
                }
                for (std::size_t col = 0; col < D; ++col)
                {
                    std::size_t c = col;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        sp[i] = c / src_stride[i];
                        c -= sp[i] * src_stride[i];
                    }

                    std::size_t dest = 0;
                    for (std::size_t p = 0; p < n; ++p)
                    {
                        std::size_t q = tree_positions[p];
                        dest += (s[q] * dims[q] + sp[q]) * dst_stride[p];
                    }
                    out[dest] = host(row, col);
                }
            }
            return out;
        }

    } // namespace op_ttno_detail

    //Decompose a dense N-body operator into a TTNO, and return it as a sop_operator
    namespace op_ttno_detail
    {
        template <typename T>
        struct decomposition
        {
            std::vector<node_core<T>> cores;
            std::vector<std::size_t> nacted;
        };

        //! Decompose a dense operator into per-node cores
        template <typename T, typename backend>
        decomposition<T> decompose_op(const Op<T, backend> &op, const ttn<T, backend> &A, const op_ttno_options<T> &opt)
        {
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;
        using hmatrix = linalg::matrix<T, linalg::blas_backend>;

        ASSERT(op.valid_parameters(), "Failed to build a ttno from an Op.  The Op object is not correctly formed.");
        const auto &modes = op.indices();
        const auto &dims = op.dims();
        size_type N = modes.size();
        for (size_type i = 0; i < N; ++i)
        {
            ASSERT(modes[i] < A.nmodes(), "Failed to build a ttno from an Op.  Mode index out of bounds.");
            ASSERT(dims[i] == A.mode_dimensions()[modes[i]], "Failed to build a ttno from an Op.  Incompatible mode dimension.");
        }

        // Number of acted-on leaves beneath each node.
        std::vector<size_type> nacted(A.size(), 0);
        std::function<void(size_type)> count = [&](size_type id)
        {
            const auto &node = A.at(id);
            if (node.is_leaf())
            {
                size_type m = node.leaf_index();
                nacted[id] = (std::find(modes.begin(), modes.end(), m) != modes.end()) ? 1 : 0;
                return;
            }
            size_type total = 0;
            for (size_type c = 0; c < node.size(); ++c)
            {
                count(node[c].id());
                total += nacted[node[c].id()];
            }
            nacted[id] = total;
        };
        count(0);

        // the acted-on modes in tree order
        std::vector<size_type> tree_modes;
        tree_modes.reserve(N);
        std::function<void(size_type)> collect = [&](size_type id)
        {
            const auto &node = A.at(id);
            if (nacted[id] == 0){return;}
            if (node.is_leaf())
            {
                tree_modes.push_back(node.leaf_index());
                return;
            }
            for (size_type c = 0; c < node.size(); ++c){collect(node[c].id());}
        };
        collect(0);
        ASSERT(tree_modes.size() == N, "Failed to build a ttno from an Op.  Could not locate every acted-on mode in the tree.");

        // position within the Op's own ordering of each tree-ordered mode
        std::vector<size_type> tree_positions(N);
        for (size_type p = 0; p < N; ++p)
        {
            auto it = std::find(modes.begin(), modes.end(), tree_modes[p]);
            tree_positions[p] = static_cast<size_type>(std::distance(modes.begin(), it));
        }

        // fused per-mode dimension (d^2) in tree order
        std::vector<size_type> fused(N);
        for (size_type p = 0; p < N; ++p)
        {
            size_type d = dims[tree_positions[p]];
            fused[p] = d * d;
        }

        std::vector<T> Ohat = permute_to_tree_order(op, tree_positions);

        // Index of the acted-on leaves beneath each node. 
        std::vector<size_type> first_mode(A.size(), 0);
        {
            size_type running = 0;
            std::function<void(size_type)> assign = [&](size_type id)
            {
                const auto &node = A.at(id);
                first_mode[id] = running;
                if (nacted[id] == 0){return;}
                if (node.is_leaf())
                {
                    ++running;
                    return;
                }
                for (size_type c = 0; c < node.size(); ++c){assign(node[c].id());}
            };
            assign(0);
        }

        auto xdim = [&](size_type id)
        {
            size_type p = 1;
            for (size_type k = 0; k < nacted[id]; ++k){p *= fused[first_mode[id] + k];}
            return p;
        };

        std::vector<node_core<T>> cores(A.size());
        linalg::singular_value_decomposition<hmatrix, false> svd;

        // C holds (r_up, X_node) row-major, the node's acted legs contiguous and in tree order
        std::function<void(size_type, std::vector<T> &, size_type)> decompose = [&](size_type id, std::vector<T> &C, size_type r_up)
        {
            const auto &node = A.at(id);
            auto &core = cores[id];

            if (node.is_leaf())
            {
                size_type d = A.mode_dimensions()[node.leaf_index()];
                core.acted_leaf = true;
                core.shape = {r_up, d, d};
                core.data = std::move(C);
                return;
            }

            std::vector<size_type> kids;
            for (size_type c = 0; c < node.size(); ++c)
            {
                if (nacted[node[c].id()] > 0)
                {
                    kids.push_back(c);
                }
            }
            ASSERT(!kids.empty(), "Failed to build a ttno from an Op.  An in-subtree node has no in-subtree children.");

            size_type k = kids.size();
            if (k == 1)
            {
                // Pass-through: nothing to split, the core is an identity on the bond.  Handled
                // explicitly both to skip a pointless svd and because these are the common case
                // along the path from the acted-on leaves up to their common ancestor.
                core.child_slots = kids;
                core.shape = {r_up, r_up};
                core.data.assign(r_up * r_up, T(0));
                for (size_type a = 0; a < r_up; ++a)
                {
                    core.data[a * r_up + a] = T(1);
                }
                decompose(node[kids[0]].id(), C, r_up);
                return;
            }

            // cur_shape = (r_up, b_0..b_{j-1}, B_j..B_{k-1}); peel one child at a time
            std::vector<size_type> cur_shape;
            cur_shape.push_back(r_up);
            for (size_type j = 0; j < k; ++j)
            {
                cur_shape.push_back(xdim(node[kids[j]].id()));
            }

            std::vector<T> cur = std::move(C);
            std::vector<std::vector<T>> carried(k);
            std::vector<size_type> carried_rows(k);

            for (size_type j = 0; j < k; ++j)
            {
                size_type L = product(cur_shape, 0, j + 1);
                size_type B = cur_shape[j + 1];
                size_type R = product(cur_shape, j + 2, cur_shape.size());

                // matricise (L, B, R) -> (B, L*R)
                hmatrix Mj(B, L * R);
                for (size_type l = 0; l < L; ++l)
                {
                    for (size_type b = 0; b < B; ++b)
                    {
                        for (size_type r = 0; r < R; ++r)
                        {
                            Mj(b, l * R + r) = cur[(l * B + b) * R + r];
                        }
                    }
                }

                hmatrix U, Vh;
                linalg::diagonal_matrix<real_type, linalg::blas_backend> S;
                CALL_AND_HANDLE(svd(Mj, S, U, Vh, false), "Failed to compute the singular value decomposition of an operator core.");

                size_type chi = retained_rank(S, opt);

                carried[j].assign(B * chi, T(0));
                for (size_type b = 0; b < B; ++b)
                {
                    for (size_type a = 0; a < chi; ++a)
                    {
                        carried[j][b * chi + a] = U(b, a);
                    }
                }
                carried_rows[j] = B;

                // cur <- (S Vh) reshaped (chi, L, R) and transposed to (L, chi, R)
                std::vector<T> next(L * chi * R, T(0));
                for (size_type a = 0; a < chi; ++a)
                {
                    T sa = T(S(a, a));
                    for (size_type l = 0; l < L; ++l)
                    {
                        for (size_type r = 0; r < R; ++r)
                        {
                            next[(l * chi + a) * R + r] = sa * Vh(a, l * R + r);
                        }
                    }
                }
                cur = std::move(next);
                cur_shape[j + 1] = chi;
            }

            core.child_slots = kids;
            core.shape = cur_shape;
            core.data = std::move(cur);

            for (size_type j = 0; j < k; ++j)
            {
                // the child receives U^T, i.e. (b_j, B_j)
                size_type B = carried_rows[j];
                size_type chi = cur_shape[j + 1];
                std::vector<T> child(chi * B, T(0));
                for (size_type b = 0; b < B; ++b)
                {
                    for (size_type a = 0; a < chi; ++a)
                    {
                        child[a * B + b] = carried[j][b * chi + a];
                    }
                }
                decompose(node[kids[j]].id(), child, chi);
            }
        };

        decompose(0, Ohat, 1);

            decomposition<T> out;
            out.cores = std::move(cores);
            out.nacted = std::move(nacted);
            return out;
        }

    } // namespace op_ttno_detail

    //! Decompose a dense N-body operator into a TTNO
    namespace op_ttno_detail
    {
        template <typename T, typename backend>
        sop_operator<T, backend> assemble_ttno(const ttn<T, backend> &A,
                                               const std::vector<node_core<T>> &cores,
                                               const std::vector<std::size_t> &nacted,
                                               const op_ttno_options<T> &opt,
                                               std::vector<bool> *active)
        {
            using op_type = sop_operator<T, backend>;
            using tree_type = typename op_type::tree_type;
            using container_type = typename op_type::container_type;
            using cinf_type = operator_contraction_info<T>;
            using spf_index_type = typename cinf_type::spf_index_type;
            using mf_index_type = typename cinf_type::mf_index_type;
            using real_type = typename linalg::get_real_type<T>::type;
            using size_type = std::size_t;
            using hmatrix = linalg::matrix<T, linalg::blas_backend>;

            if (active != nullptr)
            {
                active->assign(A.size(), false);
                for (size_type id = 0; id < A.size(); ++id)
                {
                    (*active)[id] = nacted[id] > 0;
                }
            }

        // ---------------------------------------------------------------------- assembly
        tree_type cinf;
        cinf.construct_topology(A);
        container_type mode_ops(A.nmodes());

        // The one term of a node no operator acts on: the identity, written out as an operator like any other (the identity
        // matrix on a leaf, the product of the children's identities on a branch) and referred to by its parent as index 0 of
        // that child.  It is not flagged as an implicit identity: the environments of a sweep would then take its mean field
        // to be the identity too, which it is not below a node the operator does act on.
        const typename cinf_type::accum_coeff_int_type one(1, literal::coeff<T>(T(1.0)));
        auto product_term = [&one](const std::vector<std::array<size_type, 2>> &factors)
        {
            return cinf_type(spf_index_type(1, factors), mf_index_type(), literal::coeff<T>(T(1.0)), one, typename cinf_type::accum_coeff_int_type(), false, true);
        };

        for (size_type id = 0; id < A.size(); ++id)
        {
            const auto &node = A.at(id);
            std::vector<cinf_type> terms;

            if (nacted[id] == 0)
            {
                if (node.is_leaf())
                {
                    const size_type lp = node.leaf_index();
                    mode_ops[lp].clear();
                    mode_ops[lp].push_back(site_operator<T, backend>(ops::identity<T, backend>(node().dim(0)), lp));
                    terms.push_back(product_term({{{lp, 0}}}));
                    cinf.at(id)().set_contraction_info(terms);
                }
                else if (opt.dense)
                {
                    cinf.at(id)().set_dense(linalg::matrix<T, backend>(hmatrix(1, 1, T(1.0))), std::vector<size_type>(node.size(), size_type(1)));
                }
                else
                {
                    std::vector<std::array<size_type, 2>> factors(node.size());
                    for (size_type c = 0; c < node.size(); ++c){factors[c] = {{c, 0}};}
                    terms.push_back(product_term(factors));
                    cinf.at(id)().set_contraction_info(terms);
                }
                continue;
            }

            const auto &core = cores[id];

            if (node.is_leaf())
            {
                size_type lp = node.leaf_index();
                size_type d = core.shape[1];
                size_type r_up = core.shape[0];
                mode_ops[lp].clear();
                mode_ops[lp].reserve(r_up);
                terms.reserve(r_up);
                for (size_type a = 0; a < r_up; ++a)
                {
                    hmatrix W(d, d);
                    for (size_type s = 0; s < d; ++s)
                    {
                        for (size_type sp = 0; sp < d; ++sp)
                        {
                            W(s, sp) = core.data[(a * d + s) * d + sp];
                        }
                    }
                    mode_ops[lp].push_back(site_operator<T, backend>(ops::dense_matrix_operator<T, backend>(linalg::matrix<T, backend>(W)), lp));

                    spf_index_type sp_idx(1, std::vector<std::array<size_type, 2>>(1, std::array<size_type, 2>{{lp, a}}));
                    typename cinf_type::accum_coeff_int_type spf_c(1, literal::coeff<T>(T(1.0)));
                    terms.push_back(cinf_type(sp_idx, mf_index_type(), literal::coeff<T>(T(1.0)), spf_c,
                                              typename cinf_type::accum_coeff_int_type(), false, true));
                }
                cinf.at(id)().set_contraction_info(terms);
                continue;
            }

            size_type r_up = core.shape[0];
            size_type k = core.child_slots.size();
            std::vector<size_type> bdims(k);
            for (size_type j = 0; j < k; ++j)
            {
                bdims[j] = core.shape[j + 1];
            }
            size_type nb = product(bdims, 0, k);

            if (opt.dense)
            {
                ASSERT(opt.term_cutoff == real_type(0), "Failed to build a ttno from an Op/op_layer.  op_ttno_options::dense and ::term_cutoff are not supported together.");
                // set_dense (and the branch contraction's add_dense_section) need one
                // dimension per ACTUAL child of this state node, not just the ones
                // this cluster's core touches - core.child_slots omits children
                // with no acted-on leaf beneath them, which the sparse path below
                // lists at index 0, their identity.  Expand to the
                // full per-child list the same way kron_merge_core's own
                // full_shape() does, 1 at every untouched slot.  That does not
                // change nb or core.data's layout: a radix-1 digit has place value
                // 1 wherever it sits in a mixed-radix decomposition, so inserting
                // one changes neither the total count nor any other digit's stride.
                size_type nchildren = node.size();
                std::vector<size_type> full_bdims(nchildren, size_type(1));
                for (size_type j = 0; j < k; ++j)
                {
                    full_bdims[core.child_slots[j]] = bdims[j];
                }
                // core.data is laid out [a][flat] (a the outer/slower index, matching
                // the sparse enumeration below); set_dense wants the transpose of
                // that, (flat, a) - the same (children-combo, own operator bond)
                // convention ttn_to_sop's own dense branch core uses.
                hmatrix densecore(nb, r_up);
                for (size_type a = 0; a < r_up; ++a)
                {
                    for (size_type flat = 0; flat < nb; ++flat)
                    {
                        densecore(flat, a) = core.data[a * nb + flat];
                    }
                }
                cinf.at(id)().set_dense(linalg::matrix<T, backend>(densecore), full_bdims);
                continue;
            }

            real_type cmax(0);
            for (const auto &v : core.data)
            {
                cmax = std::max(cmax, std::abs(v));
            }
            real_type cutoff = opt.term_cutoff > real_type(0) ? opt.term_cutoff * cmax : real_type(0);

            terms.reserve(r_up);
            for (size_type a = 0; a < r_up; ++a)
            {
                spf_index_type sp_idx;
                typename cinf_type::accum_coeff_int_type spf_c;
                for (size_type flat = 0; flat < nb; ++flat)
                {
                    T val = core.data[a * nb + flat];
                    if (std::abs(val) <= cutoff)
                    {
                        continue;
                    }
                    // every child is listed, the ones no operator acts on at their identity (index 0)
                    std::vector<std::array<size_type, 2>> prod(node.size());
                    for (size_type c = 0; c < node.size(); ++c){prod[c] = {{c, 0}};}
                    size_type rem = flat;
                    for (size_type j = k; j-- > 0;)
                    {
                        prod[core.child_slots[j]] = {{core.child_slots[j], rem % bdims[j]}};
                        rem /= bdims[j];
                    }
                    sp_idx.push_back(prod);
                    spf_c.push_back(literal::coeff<T>(val));
                }
                terms.push_back(cinf_type(sp_idx, mf_index_type(), literal::coeff<T>(T(1.0)), spf_c,
                                          typename cinf_type::accum_coeff_int_type(), false, true));
            }
            cinf.at(id)().set_contraction_info(terms);
        }

        // The contraction still offsets by the root's operator index even though the expression
        // layer collapses that axis, so a root bond larger than one would write out of bounds.
        ASSERT(cinf.at(0)().nterms() == 1, "Failed to build a ttno from an Op.  The root operator bond must be one.");

        // rebuild_mf_indexing walks each node's parent's per-term spf_indexing
        // (sttn_node_data::term(), which ASSERTs a non-dense index), so it cannot
        // be run once any node in the tree is dense - mirrors ttn_to_sop.hpp's own
        // opt.dense handling: a lightweight width-only pass replaces it, setting
        // dense_mf_width on every node (sparse leaf or dense branch alike) whose
        // own parent is dense.
        if (opt.dense)
        {
            for (size_type id = 0; id < A.size(); ++id)
            {
                const auto &node = A.at(id);
                if (node.is_root()){continue;}
                const auto &pnd = cinf.at(node.parent().id())();
                if (pnd.dense_width() > 0)
                {
                    cinf.at(id)().set_dense_mf_width(pnd.dense_child_dims()[node.child_id()]);
                }
            }
        }
        else
        {
            CALL_AND_HANDLE(rebuild_mf_indexing<T>(cinf), "Failed to build the mean field indexing of the ttno.");
        }

        T Eshift(0.0);
        return op_type(std::move(cinf), std::move(mode_ops), Eshift);
        }

    } // namespace op_ttno_detail

    template <typename T, typename backend>
    sop_operator<T, backend> op_to_ttno(const Op<T, backend> &op, const ttn<T, backend> &A,
                                        const op_ttno_options<T> &opt = op_ttno_options<T>(),
                                        std::vector<bool> *active = nullptr)
    {
        using namespace op_ttno_detail;
        decomposition<T> dec = decompose_op(op, A, opt);
        return assemble_ttno<T, backend>(A, dec.cores, dec.nacted, opt, active);
    }



    namespace op_ttno_detail
    {

        //! Kronecker-merge two node cores that act on disjoint sets of leaves.
        //!
        //! Disjoint supports commute, so this is an outer product on every axis and never an
        //! operator product - which is why the order operators were appended in does not matter
        //! across clusters, only within one.  Axis `i` of the result indexes `a` slower than `b`.
        template <typename T>
        void kron_merge_core(node_core<T> &a, const node_core<T> &b, std::size_t nchild)
        {
            using size_type = std::size_t;

            auto full_shape = [&](const node_core<T> &c)
            {
                std::vector<size_type> sh(nchild + 1, 1);
                if (c.data.empty())
                {
                    return sh;
                }
                sh[0] = c.shape[0];
                for (size_type j = 0; j < c.child_slots.size(); ++j)
                {
                    sh[c.child_slots[j] + 1] = c.shape[j + 1];
                }
                return sh;
            };

            std::vector<size_type> sa = full_shape(a), sb = full_shape(b);
            if (b.data.empty())
            {
                return;
            }
            if (a.data.empty())
            {
                a = b;
                return;
            }

            size_type rank = nchild + 1;
            std::vector<size_type> sm(rank);
            for (size_type i = 0; i < rank; ++i)
            {
                sm[i] = sa[i] * sb[i];
            }

            std::vector<size_type> stride_m(rank, 1), stride_a(rank, 1), stride_b(rank, 1);
            for (size_type i = rank - 1; i-- > 0;)
            {
                stride_m[i] = stride_m[i + 1] * sm[i + 1];
                stride_a[i] = stride_a[i + 1] * sa[i + 1];
                stride_b[i] = stride_b[i + 1] * sb[i + 1];
            }
            size_type total = stride_m[0] * sm[0];

            std::vector<T> out(total, T(0));
            for (size_type idx = 0; idx < total; ++idx)
            {
                size_type rem = idx, ia = 0, ib = 0;
                for (size_type i = 0; i < rank; ++i)
                {
                    size_type d = rem / stride_m[i];
                    rem -= d * stride_m[i];
                    ia += (d / sb[i]) * stride_a[i];
                    ib += (d % sb[i]) * stride_b[i];
                }
                out[idx] = a.data[ia] * b.data[ib];
            }

            a.data = std::move(out);
            a.shape = sm;
            a.child_slots.resize(nchild);
            for (size_type j = 0; j < nchild; ++j)
            {
                a.child_slots[j] = j;
            }
        }

    } // namespace op_ttno_detail

    namespace op_ttno_detail
    {
        // Flattened connectivity of a state's tree.
        struct tree_links
        {
            std::vector<std::size_t> parent, child_id, depth, dim;
            std::vector<std::vector<std::size_t>> children;
            std::vector<bool> leaf;

            template <typename T, typename backend>
            explicit tree_links(const ttn<T, backend> &A)
            {
                std::size_t N = A.size();
                parent.assign(N, 0);
                child_id.assign(N, 0);
                depth.assign(N, 0);
                dim.assign(N, 0);
                children.assign(N, std::vector<std::size_t>());
                leaf.assign(N, false);
                std::function<void(std::size_t, std::size_t)> walk = [&](std::size_t id, std::size_t dep)
                {
                    const auto &node = A.at(id);
                    depth[id] = dep;
                    leaf[id] = node.is_leaf();
                    if (leaf[id]){dim[id] = A.mode_dimensions()[node.leaf_index()];}
                    for (std::size_t c = 0; c < node.size(); ++c)
                    {
                        std::size_t cid = node[c].id();
                        parent[cid] = id;
                        child_id[cid] = c;
                        children[id].push_back(cid);
                        walk(cid, dep + 1);
                    }
                };
                walk(0, 0);
            }

            std::size_t size() const { return parent.size(); }
        };

        // Builds a product of few-body operators as an operator ttn on the state's tree, with one d*d (ket x bra) leaf per mode.
        template <typename T>
        class operator_ttn_builder
        {
        public:
            using size_type = std::size_t;
            using real_type = typename linalg::get_real_type<T>::type;
            using hmatrix = linalg::matrix<T, linalg::blas_backend>;
            using hdiag = linalg::diagonal_matrix<real_type, linalg::blas_backend>;

            // Start from the identity, a bond one product of normalised vec(I) leaves with the norm held separately.
            template <typename backend>
            operator_ttn_builder(const ttn<T, backend> &A, const op_ttno_options<T> &opt) : m_tree(A), m_opt(opt)
            {
                size_type N = m_tree.size();
                m_x.resize(N);
                m_active.assign(N, false);
                m_lognorm = real_type(0);
                for (size_type id = 0; id < N; ++id)
                {
                    auto &c = m_x[id];
                    if (m_tree.leaf[id])
                    {
                        size_type d = m_tree.dim[id];
                        c.acted_leaf = true;
                        c.shape = {1, d, d};
                        c.data.assign(d * d, T(0));
                        for (size_type s = 0; s < d; ++s){c.data[s * d + s] = T(real_type(1) / std::sqrt(real_type(d)));}
                        m_lognorm += real_type(0.5) * std::log(real_type(d));
                    }
                    else
                    {
                        size_type nc = m_tree.children[id].size();
                        c.shape.assign(nc + 1, 1);
                        c.child_slots.resize(nc);
                        std::iota(c.child_slots.begin(), c.child_slots.end(), size_type(0));
                        c.data.assign(1, T(1));
                    }
                }
                m_centre = 0;
            }

            // Left multiply the operator held so far by op, then truncate the bonds that changed.
            template <typename backend>
            void apply(const Op<T, backend> &op, const ttn<T, backend> &A)
            {
                op_ttno_options<T> gopt;
                gopt.tol_op = zero_tolerance();
                gopt.dense = false;
                decomposition<T> g;
                CALL_AND_HANDLE(g = decompose_op(op, A, gopt), "Failed to decompose an operator onto the tree.");

                // the lowest common ancestor of the acted leaves
                size_type c = 0;
                while (!m_tree.leaf[c])
                {
                    size_type next = c, count = 0;
                    for (auto ch : m_tree.children[c])
                    {
                        if (g.nacted[ch] > 0){++count; next = ch;}
                    }
                    if (count != 1){break;}
                    c = next;
                }

                std::vector<size_type> region;
                std::function<void(size_type)> collect = [&](size_type id)
                {
                    region.push_back(id);
                    for (auto ch : m_tree.children[id])
                    {
                        if (g.nacted[ch] > 0){collect(ch);}
                    }
                };
                collect(c);
                for (auto id : region){m_active[id] = true;}
                for (size_type id = c; id != 0;){id = m_tree.parent[id]; m_active[id] = true;}

                CALL_AND_RETHROW(move_centre(c));
                for (auto id : region)
                {
                    if (m_tree.leaf[id]){ket_contract(m_x[id], g.cores[id]);}
                    else{kron_merge_core(m_x[id], g.cores[id], m_tree.children[id].size());}
                }

                // restore the canonical form about c, then truncate every bond below it against the global norm
                for (auto it = region.rbegin(); it != region.rend(); ++it)
                {
                    if (*it == c){continue;}
                    CALL_AND_RETHROW(shift(*it, 0, m_tree.parent[*it], 1 + m_tree.child_id[*it], false));
                }
                CALL_AND_RETHROW(normalise_centre());
                CALL_AND_RETHROW(truncate_below(c, g.nacted));
            }

            // Whether any operator applied so far acts on a leaf beneath each node.
            const std::vector<bool> &active() const { return m_active; }

            // Write the operator into X, root canonical, with either the whole norm on the root or every leaf scaled so untouched leaves are exactly the identity.
            void construct(ttn<T, linalg::blas_backend> &X, bool canonical)
            {
                CALL_AND_RETHROW(move_centre(0));
                size_type N = m_tree.size();
                real_type logroot = m_lognorm;
                std::vector<real_type> leaf_scale(N, real_type(1));
                if (!canonical)
                {
                    for (size_type id = 0; id < N; ++id)
                    {
                        if (!m_tree.leaf[id]){continue;}
                        leaf_scale[id] = std::sqrt(real_type(m_tree.dim[id]));
                        logroot -= std::log(leaf_scale[id]);
                    }
                }
                leaf_scale[0] *= std::exp(logroot);

                ntree<size_type> topo;
                topo.insert(1);
                std::function<void(typename ntree<size_type>::node_type &, size_type)> fill = [&](typename ntree<size_type>::node_type &tn, size_type id)
                {
                    if (m_tree.leaf[id])
                    {
                        tn.insert(m_tree.dim[id] * m_tree.dim[id]);
                        return;
                    }
                    for (auto ch : m_tree.children[id])
                    {
                        size_type k = tn.insert(m_x[ch].shape[0]);
                        fill(tn[k], ch);
                    }
                };
                fill(topo(), 0);

                CALL_AND_HANDLE((X = ttn<T, linalg::blas_backend>(topo, false)), "Failed to allocate the operator ttn.");
                ASSERT(X.size() == N, "Failed to construct the operator ttn.  Its tree does not match the state's.");
                for (size_type id = 0; id < N; ++id)
                {
                    const auto &c = m_x[id];
                    size_type r = c.shape[0];
                    size_type nb = c.data.size() / r;
                    auto &nd = X.at(id)();
                    ASSERT(nd.hrank() == r && nd.as_matrix().shape(0) == nb, "Failed to construct the operator ttn.  A node's shape does not match its core.");
                    hmatrix M(nb, r);
                    T scale(leaf_scale[id]);
                    for (size_type a = 0; a < r; ++a)
                    {
                        for (size_type f = 0; f < nb; ++f){M(f, a) = scale * c.data[a * nb + f];}
                    }
                    // an untouched leaf is written as the exact identity rather than the rescaled normalised one
                    if (!canonical && m_tree.leaf[id] && !m_active[id])
                    {
                        size_type d = m_tree.dim[id];
                        M.fill_zeros();
                        for (size_type s = 0; s < d; ++s){M(s * d + s, 0) = T(1);}
                    }
                    nd.as_matrix() = M;
                }
                X.force_set_orthogonality_centre(0);
            }

        protected:
            static real_type zero_tolerance() { return real_type(64) * std::numeric_limits<real_type>::epsilon(); }

            // The number of singular values kept, relative to the global norm the centre carries.
            size_type truncated_rank(const hdiag &S) const
            {
                size_type nsv = S.size();
                real_type norm2(0);
                for (size_type i = 0; i < nsv; ++i){norm2 += S(i, i) * S(i, i);}
                real_type thresh = std::max(m_opt.tol_op, zero_tolerance()) * std::sqrt(norm2);
                size_type chi = 0;
                while (chi < nsv && S(chi, chi) > thresh){++chi;}
                chi = std::max(chi, size_type(1));
                if (m_opt.nbond_op > 0){chi = std::min(chi, m_opt.nbond_op);}
                return chi;
            }

            // Contract W(b, a) into axis ax of a core.
            static void absorb(node_core<T> &core, size_type ax, const hmatrix &W)
            {
                size_type L = product(core.shape, 0, ax), B = core.shape[ax], R = product(core.shape, ax + 1, core.shape.size());
                size_type chi = W.shape(1);
                ASSERT(W.shape(0) == B, "Failed to absorb a bond matrix into an operator core.  Incompatible dimensions.");
                hmatrix P(B, L * R), Wt(chi, B), Q(chi, L * R);
                for (size_type l = 0; l < L; ++l)
                {
                    for (size_type b = 0; b < B; ++b)
                    {
                        for (size_type r = 0; r < R; ++r){P(b, l * R + r) = core.data[(l * B + b) * R + r];}
                    }
                }
                for (size_type b = 0; b < B; ++b)
                {
                    for (size_type a = 0; a < chi; ++a){Wt(a, b) = W(b, a);}
                }
                Q = Wt * P;
                core.data.assign(L * chi * R, T(0));
                for (size_type l = 0; l < L; ++l)
                {
                    for (size_type a = 0; a < chi; ++a)
                    {
                        for (size_type r = 0; r < R; ++r){core.data[(l * chi + a) * R + r] = Q(a, l * R + r);}
                    }
                }
                core.shape[ax] = chi;
            }

            // Move the orthogonality centre from u to its neighbour v across u's axis au and v's axis av.
            void shift(size_type u, size_type au, size_type v, size_type av, bool truncate)
            {
                auto &cu = m_x[u];
                size_type L = product(cu.shape, 0, au), B = cu.shape[au], R = product(cu.shape, au + 1, cu.shape.size());
                hmatrix M(B, L * R);
                for (size_type l = 0; l < L; ++l)
                {
                    for (size_type b = 0; b < B; ++b)
                    {
                        for (size_type r = 0; r < R; ++r){M(b, l * R + r) = cu.data[(l * B + b) * R + r];}
                    }
                }
                hmatrix U, Vh;
                hdiag S;
                CALL_AND_HANDLE(m_svd(M, S, U, Vh, false), "Failed to compute the singular value decomposition of an operator ttn core.");
                size_type chi = truncate ? truncated_rank(S) : S.size();

                cu.data.assign(L * chi * R, T(0));
                for (size_type l = 0; l < L; ++l)
                {
                    for (size_type a = 0; a < chi; ++a)
                    {
                        for (size_type r = 0; r < R; ++r){cu.data[(l * chi + a) * R + r] = Vh(a, l * R + r);}
                    }
                }
                cu.shape[au] = chi;

                hmatrix W(B, chi);
                for (size_type b = 0; b < B; ++b)
                {
                    for (size_type a = 0; a < chi; ++a){W(b, a) = U(b, a) * T(S(a, a));}
                }
                absorb(m_x[v], av, W);
                m_centre = v;
            }

            void move_centre(size_type target)
            {
                while (m_centre != target)
                {
                    // step down if the centre is an ancestor of the target, else up
                    size_type t = target;
                    while (m_tree.depth[t] > m_tree.depth[m_centre] + 1){t = m_tree.parent[t];}
                    if (m_tree.depth[t] == m_tree.depth[m_centre] + 1 && m_tree.parent[t] == m_centre)
                    {
                        CALL_AND_RETHROW(shift(m_centre, 1 + m_tree.child_id[t], t, 0, false));
                    }
                    else
                    {
                        size_type u = m_centre;
                        CALL_AND_RETHROW(shift(u, 0, m_tree.parent[u], 1 + m_tree.child_id[u], false));
                    }
                }
            }

            void normalise_centre()
            {
                auto &c = m_x[m_centre];
                real_type n2(0);
                for (const auto &v : c.data){n2 += std::norm(v);}
                ASSERT(n2 > real_type(0), "Failed to build an operator ttn.  The product of operators is zero.");
                real_type n = std::sqrt(n2);
                for (auto &v : c.data){v /= n;}
                m_lognorm += std::log(n);
            }

            void truncate_below(size_type id, const std::vector<size_type> &nacted)
            {
                for (auto ch : m_tree.children[id])
                {
                    if (nacted[ch] == 0){continue;}
                    size_type ax = 1 + m_tree.child_id[ch];
                    CALL_AND_RETHROW(shift(id, ax, ch, 0, true));
                    CALL_AND_RETHROW(truncate_below(ch, nacted));
                    CALL_AND_RETHROW(shift(ch, 0, id, ax, false));
                }
            }

            // Left multiply a leaf core (r, d, d) by a gate core (g, d, d) on its ket index.
            static void ket_contract(node_core<T> &x, const node_core<T> &g)
            {
                size_type ra = x.shape[0], d = x.shape[1], rg = g.shape[0];
                ASSERT(g.shape[1] == d && g.shape[2] == d, "Failed to contract an operator onto a leaf.  Incompatible dimensions.");
                std::vector<T> out(ra * rg * d * d, T(0));
                for (size_type a = 0; a < ra; ++a)
                {
                    for (size_type gi = 0; gi < rg; ++gi)
                    {
                        for (size_type s = 0; s < d; ++s)
                        {
                            for (size_type t = 0; t < d; ++t)
                            {
                                T gv = g.data[(gi * d + s) * d + t];
                                if (gv == T(0)){continue;}
                                const T *xr = &x.data[(a * d + t) * d];
                                T *orow = &out[((a * rg + gi) * d + s) * d];
                                for (size_type sp = 0; sp < d; ++sp){orow[sp] += gv * xr[sp];}
                            }
                        }
                    }
                }
                x.data = std::move(out);
                x.shape[0] = ra * rg;
            }

            tree_links m_tree;
            op_ttno_options<T> m_opt;
            std::vector<node_core<T>> m_x;
            std::vector<bool> m_active;
            size_type m_centre;
            real_type m_lognorm;
            linalg::singular_value_decomposition<hmatrix, false> m_svd;
        };

        // Build the operator ttn of an ordered product of operators, the first applied first.
        template <typename T, typename backend>
        ttn<T, linalg::blas_backend> build_operator_ttn(const std::vector<Op<T, backend>> &ops, const ttn<T, backend> &A, const op_ttno_options<T> &opt, bool canonical, std::vector<bool> *active)
        {
            operator_ttn_builder<T> builder(A, opt);
            for (const auto &op : ops){CALL_AND_HANDLE(builder.apply(op, A), "Failed to contract an operator onto the operator ttn.");}
            ttn<T, linalg::blas_backend> X;
            CALL_AND_RETHROW(builder.construct(X, canonical));
            if (active != nullptr){*active = builder.active();}
            return X;
        }

        // Convert an operator ttn with d*d leaves, whose untouched leaves hold exactly the identity, into a ttno.
        template <typename T, typename backend>
        sop_operator<T, backend> operator_ttn_to_ttno(const ttn<T, linalg::blas_backend> &X, const std::vector<bool> &active, const op_ttno_options<T> &opt)
        {
            ttn_to_sop_options<T> o;
            o.dense = opt.dense;
            o.leaf_operators = true;
            o.active = active;
            if (!opt.dense){o.tol = opt.term_cutoff;}
            else{ASSERT(opt.term_cutoff == typename op_ttno_options<T>::real_type(0), "Failed to build a ttno from an Op/op_layer.  op_ttno_options::dense and ::term_cutoff are not supported together.");}
            CALL_AND_RETHROW(return (ttn_to_sop<T, linalg::blas_backend, backend>(X, o)));
        }

    } // namespace op_ttno_detail

    //! An ordered product of dense operators, applied to a state as a single ttno.
    template <typename T, typename backend>
    class op_layer
    {
    public:
        using size_type = std::size_t;

        op_layer() {}

        op_layer &append(const Op<T, backend> &op)
        {
            ASSERT(op.valid_parameters(), "Failed to append an operator to a layer.  The Op object is not correctly formed.");
            m_ops.push_back(op);
            return *this;
        }

        size_type size() const { return m_ops.size(); }
        void clear() { m_ops.clear(); }

        //! Whether any operator in the layer acts on a leaf beneath each node of A.
        std::vector<bool> active_nodes(const ttn<T, backend> &A) const
        {
            std::vector<bool> acted(A.nmodes(), false);
            for (const auto &op : m_ops)
            {
                for (auto m : op.indices())
                {
                    ASSERT(m < A.nmodes(), "Failed to determine the active nodes of a layer.  Mode index out of bounds.");
                    acted[m] = true;
                }
            }
            std::vector<bool> active(A.size(), false);
            std::function<bool(size_type)> mark = [&](size_type id)
            {
                const auto &node = A.at(id);
                bool any = node.is_leaf() && acted[node.leaf_index()];
                for (size_type c = 0; c < node.size(); ++c){any = mark(node[c].id()) || any;}
                active[id] = any;
                return any;
            };
            mark(0);
            return active;
        }
        const std::vector<Op<T, backend>> &operators() const { return m_ops; }

        //! Build the single ttno representing the whole layer.
        sop_operator<T, backend> build(const ttn<T, backend> &A,
                                       const op_ttno_options<T> &opt = op_ttno_options<T>(),
                                       std::vector<bool> *active = nullptr) const
        {
            using namespace op_ttno_detail;
            ASSERT(!m_ops.empty(), "Failed to build a ttno from a layer.  The layer is empty.");

            // overlapping operators are contracted onto an operator ttn rather than multiplied densely.
            // (a valid ttn always has at least 3 nodes, so there is no tree too small to hold one.)
            if (has_overlap())
            {
                std::vector<bool> act;
                ttn<T, linalg::blas_backend> X;
                CALL_AND_RETHROW(X = build_operator_ttn(m_ops, A, opt, false, &act));
                if (active != nullptr){*active = act;}
                CALL_AND_RETHROW(return (operator_ttn_to_ttno<T, backend>(X, act, opt)));
            }

            std::vector<Op<T, backend>> fused = fuse_clusters();

            // decompose each cluster independently, then merge the cores
            std::vector<decomposition<T>> decs;
            decs.reserve(fused.size());
            for (const auto &f : fused)
            {
                decs.push_back(decompose_op(f, A, opt));
            }

            std::vector<size_type> nacted(A.size(), 0);
            for (const auto &d : decs)
            {
                for (size_type id = 0; id < A.size(); ++id)
                {
                    nacted[id] += d.nacted[id];
                }
            }

            std::vector<node_core<T>> cores(A.size());
            for (size_type id = 0; id < A.size(); ++id)
            {
                if (nacted[id] == 0)
                {
                    continue;
                }
                const auto &node = A.at(id);
                if (node.is_leaf())
                {
                    // supports are disjoint by construction, so exactly one cluster acts here
                    for (const auto &d : decs)
                    {
                        if (d.nacted[id] > 0)
                        {
                            cores[id] = d.cores[id];
                            break;
                        }
                    }
                    continue;
                }
                for (const auto &d : decs)
                {
                    if (d.nacted[id] > 0)
                    {
                        kron_merge_core(cores[id], d.cores[id], node.size());
                    }
                }
            }

            return assemble_ttno<T, backend>(A, cores, nacted, opt, active);
        }

        //! Build the layer as an operator ttn with d*d (ket x bra) leaves, root canonical in the Hilbert-Schmidt inner product unless canonical is false.
        ttn<T, linalg::blas_backend> operator_ttn(const ttn<T, backend> &A,
                                                 const op_ttno_options<T> &opt = op_ttno_options<T>(),
                                                 bool canonical = true,
                                                 std::vector<bool> *active = nullptr) const
        {
            ASSERT(!m_ops.empty(), "Failed to build an operator ttn from a layer.  The layer is empty.");
            CALL_AND_RETHROW(return op_ttno_detail::build_operator_ttn(m_ops, A, opt, canonical, active));
        }

        //! Build the layer's ttno through the operator ttn whether or not its operators overlap.
        sop_operator<T, backend> build_contracted(const ttn<T, backend> &A,
                                                  const op_ttno_options<T> &opt = op_ttno_options<T>(),
                                                  std::vector<bool> *active = nullptr) const
        {
            std::vector<bool> act;
            ttn<T, linalg::blas_backend> X;
            CALL_AND_RETHROW(X = operator_ttn(A, opt, false, &act));
            if (active != nullptr){*active = act;}
            CALL_AND_RETHROW(return (op_ttno_detail::operator_ttn_to_ttno<T, backend>(X, act, opt)));
        }

    protected:
        // Whether any two operators in the layer share a mode.
        bool has_overlap() const
        {
            std::vector<size_type> modes;
            for (const auto &op : m_ops){modes.insert(modes.end(), op.indices().begin(), op.indices().end());}
            std::sort(modes.begin(), modes.end());
            return std::adjacent_find(modes.begin(), modes.end()) != modes.end();
        }

        //! Only reached when has_overlap() is false, so no two operators share a mode and every
        //! operator is already its own group: return the operators unchanged.
        std::vector<Op<T, backend>> fuse_clusters() const
        {
            return m_ops;
        }

        std::vector<Op<T, backend>> m_ops;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_OP_TO_TTNO_HPP_
