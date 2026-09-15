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
        std::size_t max_cluster_dim = 4096;

        // Emit each branch node's operator core as a single dense block
        // (sop_operator::set_dense) instead of enumerating it as r_up*nb sparse
        // (index, coefficient) terms.  Leaves always stay sparse regardless (one
        // site_operator per operator-bond index).  On cuda this collapses the
        // per-node scatter from one kernel launch per sparse entry down to a
        // single scatter_accumulate_dense_block launch; not compatible with
        // term_cutoff (mirrors ttn_to_sop_options::dense).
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

        auto identity_term = []()
        {
            return cinf_type(spf_index_type(), mf_index_type(), literal::coeff<T>(T(1.0)),
                             typename cinf_type::accum_coeff_int_type(),
                             typename cinf_type::accum_coeff_int_type(), true, true);
        };

        for (size_type id = 0; id < A.size(); ++id)
        {
            const auto &node = A.at(id);
            std::vector<cinf_type> terms;

            if (nacted[id] == 0)
            {
                terms.push_back(identity_term());
                cinf.at(id)().set_contraction_info(terms);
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
                // set_dense (and the branch contraction's add_dense_block) need one
                // dimension per ACTUAL child of this state node, not just the ones
                // this cluster's core touches - core.child_slots may omit children
                // with no acted-on leaf beneath them, which the sparse path below
                // instead handles by simply never mentioning them in a term's
                // spf_indexing (implicitly bond-1/identity there).  Expand to the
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
                    std::vector<std::array<size_type, 2>> prod(k);
                    size_type rem = flat;
                    for (size_type j = k; j-- > 0;)
                    {
                        prod[j] = {{core.child_slots[j], rem % bdims[j]}};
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

        //! Embed `op` onto the (sorted) support `U`, acting as the identity on the modes of U it
        //! does not touch.
        template <typename T, typename backend>
        linalg::matrix<T, linalg::blas_backend> embed_on_support(const Op<T, backend> &op,
                                                                 const std::vector<std::size_t> &U,
                                                                 const std::vector<std::size_t> &Udims)
        {
            using size_type = std::size_t;
            size_type nu = U.size();
            std::vector<size_type> ustride(nu, 1);
            for (size_type i = nu - 1; i-- > 0;)
            {
                ustride[i] = ustride[i + 1] * Udims[i + 1];
            }
            size_type DU = ustride[0] * Udims[0];

            const auto &modes = op.indices();
            const auto &dims = op.dims();
            size_type n = modes.size();
            std::vector<size_type> ostride(n, 1);
            for (size_type i = n - 1; i-- > 0;)
            {
                ostride[i] = ostride[i + 1] * dims[i + 1];
            }

            // where each of the operator's own modes sits within U
            std::vector<size_type> slot(n);
            for (size_type i = 0; i < n; ++i)
            {
                slot[i] = static_cast<size_type>(std::distance(U.begin(), std::find(U.begin(), U.end(), modes[i])));
            }

            linalg::matrix<T, linalg::blas_backend> host(op.matrix());
            linalg::matrix<T, linalg::blas_backend> out(DU, DU);
            out.fill_zeros();

            std::vector<size_type> rd(nu), cd(nu);
            for (size_type r = 0; r < DU; ++r)
            {
                size_type rem = r;
                for (size_type i = 0; i < nu; ++i)
                {
                    rd[i] = rem / ustride[i];
                    rem -= rd[i] * ustride[i];
                }
                for (size_type c = 0; c < DU; ++c)
                {
                    size_type crem = c;
                    for (size_type i = 0; i < nu; ++i)
                    {
                        cd[i] = crem / ustride[i];
                        crem -= cd[i] * ustride[i];
                    }

                    // identity on every mode of U the operator does not act on
                    bool ok = true;
                    std::vector<bool> touched(nu, false);
                    for (size_type i = 0; i < n; ++i)
                    {
                        touched[slot[i]] = true;
                    }
                    for (size_type i = 0; i < nu && ok; ++i)
                    {
                        if (!touched[i] && rd[i] != cd[i])
                        {
                            ok = false;
                        }
                    }
                    if (!ok)
                    {
                        continue;
                    }

                    size_type ro = 0, co = 0;
                    for (size_type i = 0; i < n; ++i)
                    {
                        ro += rd[slot[i]] * ostride[i];
                        co += cd[slot[i]] * ostride[i];
                    }
                    out(r, c) = host(ro, co);
                }
            }
            return out;
        }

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
        const std::vector<Op<T, backend>> &operators() const { return m_ops; }

        //! Build the single ttno representing the whole layer.
        sop_operator<T, backend> build(const ttn<T, backend> &A,
                                       const op_ttno_options<T> &opt = op_ttno_options<T>(),
                                       std::vector<bool> *active = nullptr) const
        {
            using namespace op_ttno_detail;
            ASSERT(!m_ops.empty(), "Failed to build a ttno from a layer.  The layer is empty.");

            std::vector<Op<T, backend>> fused = fuse_clusters(opt);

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

    protected:
        //! Group the appended operators by support overlap and fuse each group, in order, into a
        //! single dense operator over the union of its supports.
        std::vector<Op<T, backend>> fuse_clusters(const op_ttno_options<T> &opt) const
        {
            using namespace op_ttno_detail;
            size_type n = m_ops.size();

            // union-find over "shares at least one mode"
            std::vector<size_type> parent(n);
            for (size_type i = 0; i < n; ++i)
            {
                parent[i] = i;
            }
            std::function<size_type(size_type)> find = [&](size_type x)
            {
                while (parent[x] != x)
                {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            for (size_type i = 0; i < n; ++i)
            {
                for (size_type j = i + 1; j < n; ++j)
                {
                    bool shares = false;
                    for (auto a : m_ops[i].indices())
                    {
                        if (std::find(m_ops[j].indices().begin(), m_ops[j].indices().end(), a) != m_ops[j].indices().end())
                        {
                            shares = true;
                            break;
                        }
                    }
                    if (shares)
                    {
                        parent[find(i)] = find(j);
                    }
                }
            }

            std::map<size_type, std::vector<size_type>> groups;
            for (size_type i = 0; i < n; ++i)
            {
                groups[find(i)].push_back(i);
            }

            std::vector<Op<T, backend>> out;
            out.reserve(groups.size());
            for (const auto &g : groups)
            {
                const auto &members = g.second;
                if (members.size() == 1)
                {
                    out.push_back(m_ops[members[0]]);
                    continue;
                }

                std::vector<size_type> U;
                for (auto m : members)
                {
                    for (auto a : m_ops[m].indices())
                    {
                        U.push_back(a);
                    }
                }
                std::sort(U.begin(), U.end());
                U.erase(std::unique(U.begin(), U.end()), U.end());

                std::vector<size_type> Udims(U.size());
                size_type DU = 1;
                for (size_type i = 0; i < U.size(); ++i)
                {
                    for (size_type k = 0; k < members.size(); ++k)
                    {
                        const auto &inds = m_ops[members[k]].indices();
                        auto it = std::find(inds.begin(), inds.end(), U[i]);
                        if (it != inds.end())
                        {
                            Udims[i] = m_ops[members[k]].dims()[std::distance(inds.begin(), it)];
                            break;
                        }
                    }
                    DU *= Udims[i];
                }
                ASSERT(DU <= opt.max_cluster_dim, "Failed to fuse a layer.  A group of operators with overlapping supports spans too large a space to fuse densely - split the layer, or raise max_cluster_dim.");

                // members are in append order, and append order is application order, so the
                // combined operator is the reverse-ordered matrix product
                linalg::matrix<T, linalg::blas_backend> acc = embed_on_support(m_ops[members[0]], U, Udims);
                for (size_type k = 1; k < members.size(); ++k)
                {
                    linalg::matrix<T, linalg::blas_backend> nxt = embed_on_support(m_ops[members[k]], U, Udims);
                    linalg::matrix<T, linalg::blas_backend> tmp(DU, DU);
                    tmp = nxt * acc;
                    acc = tmp;
                }
                out.push_back(Op<T, backend>(linalg::matrix<T, backend>(acc), U, Udims));
            }
            return out;
        }

        std::vector<Op<T, backend>> m_ops;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_OP_TO_TTNO_HPP_
