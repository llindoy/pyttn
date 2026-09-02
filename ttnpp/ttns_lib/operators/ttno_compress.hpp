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

#ifndef PYTTN_TTNS_LIB_OPERATORS_TTNO_COMPRESS_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_TTNO_COMPRESS_HPP_

#include "sop_operator.hpp"
#include "sop_operator_algebra.hpp"
#include "ttn_to_sop.hpp"
#include "site_operators/matrix_operators.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace ttns
{

    template <typename T>
    struct ttno_compress_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        // Singular value cut applied on every operator bond
        real_type tol = real_type(0.0);

        // Hard cap on every operator bond dimension
        std::size_t nbond = 0;

        // Tolerance used by the leaf-to-root half of the sweep, which orthogonalises every node
        // towards the root. 
        real_type zip_tol = real_type(0.0);

        // Representation of the result. 
        bool dense = true;
    };

    struct ttno_compress_report
    {
        std::size_t max_bond_before = 0;
        std::size_t max_bond_after = 0;
        std::size_t total_bond_before = 0;
        std::size_t total_bond_after = 0;

        double max_discarded_weight = 0.0;
        double max_zip_discarded_weight = 0.0;
    };

    namespace ttno_compress_detail
    {
        template <typename T>
        struct core_type
        {
            std::vector<std::size_t> child_dims;
            std::size_t nc = 0;
            linalg::matrix<T> W;
        };

        // A[a, (o*inner + i)*nc + k] = W[(o*dim + a)*inner + i, k]
        template <typename T>
        inline void matricise(const linalg::matrix<T> &W, std::size_t outer, std::size_t dim, std::size_t inner, std::size_t nc, linalg::matrix<T> &A)
        {
            CALL_AND_HANDLE(A.resize(dim, outer * inner * nc), "Failed to resize the matricised core.");
            for (std::size_t o = 0; o < outer; ++o)
            {
                for (std::size_t a = 0; a < dim; ++a)
                {
                    for (std::size_t i = 0; i < inner; ++i)
                    {
                        const std::size_t row = (o * dim + a) * inner + i;
                        const std::size_t base = (o * inner + i) * nc;
                        for (std::size_t k = 0; k < nc; ++k)
                        {
                            A(a, base + k) = W(row, k);
                        }
                    }
                }
            }
        }

        // The inverse of matricise, for a (possibly different) leg dimension dim.
        template <typename T>
        inline void unmatricise(const linalg::matrix<T> &A, std::size_t outer, std::size_t dim, std::size_t inner, std::size_t nc, linalg::matrix<T> &W)
        {
            CALL_AND_HANDLE(W.resize(outer * dim * inner, nc), "Failed to resize the unmatricised core.");
            for (std::size_t o = 0; o < outer; ++o)
            {
                for (std::size_t a = 0; a < dim; ++a)
                {
                    for (std::size_t i = 0; i < inner; ++i)
                    {
                        const std::size_t row = (o * dim + a) * inner + i;
                        const std::size_t base = (o * inner + i) * nc;
                        for (std::size_t k = 0; k < nc; ++k)
                        {
                            W(row, k) = A(a, base + k);
                        }
                    }
                }
            }
        }

        // Contracts a single leg of W with M (newdim x dim), leaving the other legs alone.
        template <typename T>
        inline void apply_axis(linalg::matrix<T> &W, std::size_t outer, std::size_t dim, std::size_t inner, std::size_t nc, const linalg::matrix<T> &M)
        {
            ASSERT(M.shape(1) == dim, "Failed to contract an operator core leg.  The transform does not match the leg dimension.");
            linalg::matrix<T> A, B;
            CALL_AND_HANDLE(matricise(W, outer, dim, inner, nc, A), "Failed to matricise an operator core.");
            CALL_AND_HANDLE(B.resize(M.shape(0), A.shape(1)), "Failed to resize the transformed core.");
            CALL_AND_HANDLE(B = M * A, "Failed to apply the transform to an operator core.");
            CALL_AND_HANDLE(unmatricise(B, outer, M.shape(0), inner, nc, W), "Failed to unmatricise an operator core.");
        }

        // Thin SVD plus the truncation rule shared by both halves of the sweep.  A numerical
        // floor is always applied on top of tol so that exactly null directions never survive.
        template <typename T>
        class svd_worker
        {
        public:
            using real_type = typename linalg::get_real_type<T>::type;

            std::size_t operator()(const linalg::matrix<T> &M, real_type tol, std::size_t nbond,
                                   linalg::matrix<T> &U, std::vector<real_type> &S, linalg::matrix<T> &Vh,
                                   real_type &discarded)
            {
                const std::size_t rows = M.shape(0);
                const std::size_t cols = M.shape(1);
                ASSERT(rows > 0 && cols > 0, "Failed to compute a truncated singular value decomposition.  The matrix is empty.");

                CALL_AND_HANDLE(m_svd(M, m_s, m_u, m_vh, false), "Failed to compute the singular value decomposition of an operator core.");

                const std::size_t k = std::min(rows, cols);
                real_type smax(0.0);
                for (std::size_t i = 0; i < k; ++i)
                {
                    smax = std::max(smax, std::abs(m_s(i, i)));
                }

                std::size_t m = 1;
                if (smax > real_type(0.0))
                {
                    real_type thresh = std::numeric_limits<real_type>::epsilon() * smax * static_cast<real_type>(std::max(rows, cols));
                    if (tol > real_type(0.0))
                    {
                        thresh = std::max(thresh, tol * smax);
                    }
                    std::size_t nkeep = 0;
                    // the singular values come back in descending order, so the first value at
                    // or below the threshold ends the retained block
                    while (nkeep < k && std::abs(m_s(nkeep, nkeep)) > thresh)
                    {
                        ++nkeep;
                    }
                    m = nkeep == 0 ? 1 : nkeep;
                }
                if (nbond != 0)
                {
                    m = std::min(m, nbond);
                }

                real_type dw(0.0);
                for (std::size_t i = m; i < k; ++i)
                {
                    dw += m_s(i, i) * m_s(i, i);
                }
                discarded = smax > real_type(0.0) ? std::sqrt(dw) / smax : real_type(0.0);

                CALL_AND_HANDLE(U.resize(rows, m), "Failed to resize the left singular vectors.");
                for (std::size_t i = 0; i < rows; ++i)
                {
                    for (std::size_t j = 0; j < m; ++j)
                    {
                        U(i, j) = m_u(i, j);
                    }
                }
                CALL_AND_HANDLE(Vh.resize(m, cols), "Failed to resize the right singular vectors.");
                for (std::size_t i = 0; i < m; ++i)
                {
                    for (std::size_t j = 0; j < cols; ++j)
                    {
                        Vh(i, j) = m_vh(i, j);
                    }
                }
                S.resize(m);
                for (std::size_t i = 0; i < m; ++i)
                {
                    S[i] = m_s(i, i);
                }
                return m;
            }

        protected:
            linalg::singular_value_decomposition<linalg::matrix<T>, false> m_svd;
            linalg::diagonal_matrix<real_type> m_s;
            linalg::matrix<T> m_u;
            linalg::matrix<T> m_vh;
        };

        template <typename T>
        inline void scale_rows(linalg::matrix<T> &A, const std::vector<typename linalg::get_real_type<T>::type> &S)
        {
            for (std::size_t i = 0; i < A.shape(0); ++i)
            {
                for (std::size_t j = 0; j < A.shape(1); ++j)
                {
                    A(i, j) *= S[i];
                }
            }
        }

        template <typename T>
        inline void scale_cols(linalg::matrix<T> &A, const std::vector<typename linalg::get_real_type<T>::type> &S)
        {
            for (std::size_t i = 0; i < A.shape(0); ++i)
            {
                for (std::size_t j = 0; j < A.shape(1); ++j)
                {
                    A(i, j) *= S[j];
                }
            }
        }
    } // namespace ttno_compress_detail

    // SVD rounding of a sum-of-products operator.
    template <typename T, typename backend>
    sop_operator<T, backend> compress_ttno(const sop_operator<T, backend> &A,
                                           const ttno_compress_options<T> &opt = ttno_compress_options<T>(),
                                           ttno_compress_report *report = nullptr)
    {
        using namespace ttno_compress_detail;

        using op_type = sop_operator<T, backend>;
        using tree_type = typename op_type::tree_type;
        using container_type = typename op_type::container_type;
        using cinf_type = operator_contraction_info<T>;
        using spf_index_type = typename cinf_type::spf_index_type;
        using mf_index_type = typename cinf_type::mf_index_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;

        ASSERT(!A.is_time_dependent(), "Failed to compress sop_operator.  The operator carries time-dependent coefficients or operators, which an SVD rounding cannot represent.");

        const auto &src = A.contraction_info();
        ASSERT(src.size() > 1, "Failed to compress sop_operator.  The operator tree must have at least one leaf and one branch node.");

        const size_type NOID = std::numeric_limits<size_type>::max();
        const real_type zip_tol = std::max(opt.zip_tol, real_type(0.0));

        std::vector<size_type> postorder;
        postorder.reserve(src.size());
        std::function<void(size_type)> dfs = [&](size_type id)
        {
            const auto &node = src.at(id);
            for (size_type n = 0; n < node.size(); ++n)
            {
                dfs(node[n].id());
            }
            postorder.push_back(id);
        };
        dfs(0);

        //identify where the identity operators is in the node.
        std::vector<size_type> iid(src.size(), NOID);
        for (size_type id = 0; id < src.size(); ++id)
        {
            const auto &nd = src.at(id)();
            for (size_type k = 0; k < nd.nterms(); ++k)
            {
                if (nd.is_identity_spf_at(k))
                {
                    if (iid[id] == NOID){iid[id] = k;}
                }
            }
        }

        std::vector<bool> synth(src.size(), false);
        {
            std::vector<bool> needs_id(src.size(), false);
            // preorder: ids are assigned so that a parent always precedes its children
            for (size_type id = 0; id < src.size(); ++id)
            {
                const auto &node = src.at(id);
                const auto &nd = node();
                synth[id] = needs_id[id] && iid[id] == NOID;
                const size_type nmodes = node.size();
                if (nmodes == 0){continue;}
                std::vector<bool> child_needs(nmodes, synth[id]);
                for (size_type k = nd.dense_width(); k < nd.nterms(); ++k)
                {
                    if (nd.is_identity_spf_at(k))
                    {
                        std::fill(child_needs.begin(), child_needs.end(), true);
                        continue;
                    }
                    for (const auto &prod : nd.term(k).spf_indexing())
                    {
                        if (prod.size() == nmodes)
                        {
                            continue;
                        }
                        std::vector<bool> seen(nmodes, false);
                        for (const auto &factor : prod)
                        {
                            ASSERT(factor[0] < nmodes, "Failed to compress sop_operator.  A branch factor references an invalid child index.");
                            seen[factor[0]] = true;
                        }
                        for (size_type ci = 0; ci < nmodes; ++ci)
                        {
                            if (!seen[ci])
                            {
                                child_needs[ci] = true;
                            }
                        }
                    }
                }
                for (size_type ci = 0; ci < nmodes; ++ci)
                {
                    if (child_needs[ci])
                    {
                        needs_id[node[ci].id()] = true;
                    }
                }
            }
        }

        // the bond index every node's identity maps onto once the synthetic columns are in
        std::vector<size_type> id_index(src.size(), NOID);
        for (size_type id = 0; id < src.size(); ++id)
        {
            id_index[id] = iid[id] != NOID ? iid[id] : (synth[id] ? src.at(id)().nterms() : NOID);
        }

        // Leaf to root decomposition step
        std::vector<core_type<T>> core(src.size());
        std::vector<size_type> mode_dim(A.nmodes(), 0);
        std::vector<linalg::matrix<T>> red(src.size());
        std::vector<size_type> borig(src.size(), 0);

        svd_worker<T> svd;
        linalg::matrix<T> U, Vh;
        std::vector<real_type> S;
        real_type discarded(0.0);
        real_type max_zip_discarded(0.0);

        for (size_type id : postorder)
        {
            const auto &node = src.at(id);
            const auto &nd = node();
            auto &c = core[id];

            const size_type nsrc = nd.nterms();
            const size_type nb = nsrc + (synth[id] ? 1 : 0);
            borig[id] = nb;

            if (node.is_leaf())
            {
                ASSERT(nd.dense_width() == 0, "Failed to compress sop_operator.  A leaf node carries a dense section, which the operator machinery does not support.");
                const size_type nu = node.leaf_index();
                ASSERT(nu < A.mode_operators().size(), "Failed to compress sop_operator.  A leaf's mode index is out of range of the operator's mode operators.");
                const auto &mops = A.mode_operators()[nu];
                ASSERT(mops.size() > 0, "Failed to compress sop_operator.  A leaf's mode carries no primitive operators.");

                const size_type d = mops[0].mode_dimension();
                mode_dim[nu] = d;

                // materialise every primitive of this mode once
                std::vector<linalg::matrix<T>> opdense(mops.size());
                std::vector<bool> have(mops.size(), false);

                c.child_dims.clear();
                c.nc = nb;
                CALL_AND_HANDLE(c.W.resize(d * d, nb), "Failed to allocate a leaf operator core.");
                c.W.fill_zeros();

                for (size_type k = 0; k < nsrc; ++k)
                {
                    if (nd.is_identity_spf_at(k))
                    {
                        T cf(1.0);
                        const auto &sc = nd.term(k).spf_coeff();
                        if (!sc.empty())
                        {
                            cf = T(0.0);
                            for (const auto &v : sc)
                            {
                                cf += v;
                            }
                        }
                        for (size_type s = 0; s < d; ++s)
                        {
                            c.W(s * d + s, k) += cf;
                        }
                        continue;
                    }

                    const auto &term = nd.term(k);
                    for (size_type i = 0; i < term.nspf_terms(); ++i)
                    {
                        const auto &prod = term.spf_indexing()[i];
                        ASSERT(prod.size() > 0, "Failed to compress sop_operator.  A leaf term carries an empty factor list.");
                        const size_type onu = prod[0][0];
                        const size_type oi = prod[0][1];
                        ASSERT(onu == nu, "Failed to compress sop_operator.  A leaf term references a mode other than its own.");
                        ASSERT(oi < mops.size(), "Failed to compress sop_operator.  A leaf term references a primitive operator that does not exist.");
                        if (!have[oi])
                        {
                            CALL_AND_HANDLE(opdense[oi] = mops[oi].todense(), "Failed to materialise a leaf primitive operator.");
                            ASSERT(opdense[oi].shape(0) == d && opdense[oi].shape(1) == d, "Failed to compress sop_operator.  A leaf's primitive operators do not all share the mode dimension.");
                            have[oi] = true;
                        }
                        const T cf = term.spf_coeff(i);
                        for (size_type r = 0; r < d; ++r)
                        {
                            for (size_type s = 0; s < d; ++s)
                            {
                                c.W(r * d + s, k) += cf * opdense[oi](r, s);
                            }
                        }
                    }
                }

                if (synth[id])
                {
                    for (size_type s = 0; s < d; ++s)
                    {
                        c.W(s * d + s, nsrc) = T(1.0);
                    }
                }
            }
            else
            {
                const size_type nmodes = node.size();
                c.child_dims.resize(nmodes);
                size_type nrows = 1;
                for (size_type ci = 0; ci < nmodes; ++ci)
                {
                    c.child_dims[ci] = core[node[ci].id()].nc;
                    nrows *= c.child_dims[ci];
                }

                // the node's own bond stays in the source basis for now 
                const bool at_root = node.is_root();
                const size_type ncols = at_root ? 1 : nb;

                linalg::matrix<T> W(nrows, ncols);
                W.fill_zeros();

                // scatter one source entry, whose counters index the children's *original* bonds,
                // into the core built over their reduced bonds
                std::vector<T> kron(nrows);
                auto build_kron = [&](const std::vector<size_type> &counters)
                {
                    size_type len = 1;
                    kron[0] = T(1.0);
                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        const auto &R = red[node[ci].id()];
                        const size_type m = c.child_dims[ci];
                        const size_type col = counters[ci];
                        // expand in place, back to front: the writes for prefix p land in
                        // [p*m, (p+1)*m), which never reaches a prefix still to be read
                        for (size_type p = len; p-- > 0;)
                        {
                            const T base = kron[p];
                            for (size_type a = 0; a < m; ++a)
                            {
                                kron[p * m + a] = base * R(a, col);
                            }
                        }
                        len *= m;
                    }
                };

                auto scatter = [&](size_type k, T val)
                {
                    for (size_type r = 0; r < nrows; ++r)
                    {
                        W(r, k) += val * kron[r];
                    }
                };

                auto accumulate = [&](const std::vector<size_type> &counters, size_type k, T val)
                {
                    build_kron(counters);
                    scatter(k, val);
                };

                auto set_identity_counter = [&](std::vector<size_type> &counters, size_type ci)
                {
                    const size_type cid = node[ci].id();
                    ASSERT(id_index[cid] != NOID, "Failed to compress sop_operator.  A product acts implicitly as the identity on a child that has no identity bond index.");
                    counters[ci] = id_index[cid];
                };

                auto fill_identity_counters = [&](std::vector<size_type> &counters)
                {
                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        set_identity_counter(counters, ci);
                    }
                };

                const size_type dw = nd.dense_width();
                if (dw > 0)
                {
                    linalg::matrix<T> D;
                    CALL_AND_HANDLE(D = nd.dense_tensor(), "Failed to read an operator node's dense section.");
                    const auto &dcd = nd.dense_child_dims();
                    ASSERT(dcd.size() == nmodes, "Failed to compress sop_operator.  A dense section's child dimensions do not match the node's number of children.");
                    size_type drows = 1;
                    for (auto v : dcd)
                    {
                        drows *= v;
                    }
                    std::vector<size_type> counters(nmodes, 0);
                    for (size_type flat_d = 0; flat_d < drows; ++flat_d)
                    {
                        size_type rem = flat_d;
                        for (size_type ci = nmodes; ci-- > 0;)
                        {
                            counters[ci] = rem % dcd[ci];
                            rem /= dcd[ci];
                        }
                        // the Kronecker expansion depends only on the row, so build it once and
                        // scatter every column of that row through it
                        bool built = false;
                        for (size_type k = 0; k < dw; ++k)
                        {
                            const T val = D(flat_d, k);
                            if (val == T(0.0))
                            {
                                continue;
                            }
                            if (!built)
                            {
                                build_kron(counters);
                                built = true;
                            }
                            scatter(at_root ? 0 : k, at_root ? nd.coeff_at(k) * val : val);
                        }
                    }
                }

                std::vector<size_type> counters(nmodes, 0);
                for (size_type k = dw; k < nsrc; ++k)
                {
                    const auto &term = nd.term(k);
                    const T tcoeff = at_root ? nd.coeff_at(k) : T(1.0);
                    const size_type kout = at_root ? 0 : k;

                    if (nd.is_identity_spf_at(k))
                    {
                        fill_identity_counters(counters);
                        T cf(1.0);
                        const auto &sc = term.spf_coeff();
                        if (!sc.empty())
                        {
                            cf = T(0.0);
                            for (const auto &v : sc)
                            {
                                cf += v;
                            }
                        }
                        accumulate(counters, kout, tcoeff * cf);
                        continue;
                    }

                    const auto &spidx = term.spf_indexing();
                    for (size_type j = 0; j < spidx.size(); ++j)
                    {
                        std::vector<bool> seen(nmodes, false);
                        for (const auto &factor : spidx[j])
                        {
                            const size_type ci = factor[0];
                            ASSERT(ci < nmodes, "Failed to compress sop_operator.  A branch factor references an invalid child index.");
                            ASSERT(!seen[ci], "Failed to compress sop_operator.  A branch factor list references the same child more than once.");
                            seen[ci] = true;
                            ASSERT(factor[1] < borig[node[ci].id()], "Failed to compress sop_operator.  A branch factor references a child bond index that does not exist.");
                            counters[ci] = factor[1];
                        }
                        // a child the product does not mention acts as the identity on that subtree
                        for (size_type ci = 0; ci < nmodes; ++ci)
                        {
                            if (!seen[ci])
                            {
                                set_identity_counter(counters, ci);
                            }
                        }
                        accumulate(counters, kout, tcoeff * term.spf_coeff(j));
                    }
                }

                if (synth[id])
                {
                    fill_identity_counters(counters);
                    accumulate(counters, at_root ? 0 : nsrc, T(1.0));
                }

                c.nc = ncols;
                c.W = W;
            }

            // the children's reduction maps have been folded in and are not needed again
            for (size_type ci = 0; ci < node.size(); ++ci)
            {
                red[node[ci].id()].clear();
            }

            if (node.is_root())
            {
                continue;
            }

            // this node's turn: replace its core by an isometry and keep the residual for its
            // parent to fold in when its own core is assembled
            CALL_AND_HANDLE(svd(c.W, zip_tol, opt.nbond, U, S, Vh, discarded), "Failed to orthogonalise an operator core.");
            max_zip_discarded = std::max(max_zip_discarded, discarded);
            scale_rows(Vh, S);
            red[id] = Vh;
            c.W = U;
            c.nc = S.size();
        }

        if (report != nullptr)
        {
            report->max_bond_before = 0;
            report->total_bond_before = 0;
            for (size_type id = 0; id < src.size(); ++id)
            {
                if (src.at(id).is_root())
                {
                    continue;
                }
                const size_type b = src.at(id)().nterms();
                report->max_bond_before = std::max(report->max_bond_before, b);
                report->total_bond_before += b;
            }
        }

        auto leg_extents = [&](size_type v, size_type ci, size_type &outer, size_type &inner)
        {
            outer = 1;
            inner = 1;
            const auto &dims = core[v].child_dims;
            for (size_type i = 0; i < ci; ++i)
            {
                outer *= dims[i];
            }
            for (size_type i = ci + 1; i < dims.size(); ++i)
            {
                inner *= dims[i];
            }
        };

        // root to leaf truncation
        real_type max_discarded(0.0);
        std::function<void(size_type)> descend = [&](size_type v)
        {
            const auto &node = src.at(v);
            for (size_type ci = 0; ci < node.size(); ++ci)
            {
                const size_type cid = node[ci].id();
                const bool child_is_leaf = src.at(cid).is_leaf();

                size_type outer = 1, inner = 1;
                leg_extents(v, ci, outer, inner);
                const size_type dim = core[v].child_dims[ci];
                const size_type nc = core[v].nc;

                linalg::matrix<T> Amat;
                CALL_AND_HANDLE(matricise(core[v].W, outer, dim, inner, nc, Amat), "Failed to matricise an operator core for truncation.");
                CALL_AND_HANDLE(svd(Amat, opt.tol, opt.nbond, U, S, Vh, discarded), "Failed to truncate an operator bond.");
                max_discarded = std::max(max_discarded, discarded);
                const size_type m = S.size();

                // the truncated basis is absorbed into the child, which stays an isometry
                linalg::matrix<T> Wc(core[cid].W.shape(0), m);
                CALL_AND_HANDLE(Wc = core[cid].W * U, "Failed to rotate a child operator core into the truncated basis.");

                if (child_is_leaf)
                {
                    // nothing below a leaf to visit, so the centre stays where it is
                    scale_rows(Vh, S);
                    core[cid].W = Wc;
                    core[cid].nc = m;
                    CALL_AND_HANDLE(unmatricise(Vh, outer, m, inner, nc, core[v].W), "Failed to rebuild an operator core after truncation.");
                    core[v].child_dims[ci] = m;
                    continue;
                }

                // move the orthogonality centre into the child, recurse, and bring it back
                scale_cols(Wc, S);
                core[cid].W = Wc;
                core[cid].nc = m;
                CALL_AND_HANDLE(unmatricise(Vh, outer, m, inner, nc, core[v].W), "Failed to rebuild an operator core after truncation.");
                core[v].child_dims[ci] = m;

                descend(cid);

                CALL_AND_HANDLE(svd(core[cid].W, real_type(0.0), 0, U, S, Vh, discarded), "Failed to move the orthogonality centre back towards the root.");
                const size_type k = S.size();
                scale_rows(Vh, S);
                core[cid].W = U;
                core[cid].nc = k;
                leg_extents(v, ci, outer, inner);
                CALL_AND_HANDLE(apply_axis(core[v].W, outer, m, inner, core[v].nc, Vh), "Failed to absorb an operator core's residual after descending.");
                core[v].child_dims[ci] = k;
            }
        };
        descend(0);

        // Write the rounded tensors back out as a sop_operator
        tree_type cinf;
        cinf.construct_topology(src);
        container_type mode_ops(A.nmodes());

        for (size_type id : postorder)
        {
            const auto &node = src.at(id);
            const auto &c = core[id];

            if (node.is_leaf())
            {
                const size_type nu = node.leaf_index();
                const size_type d = mode_dim[nu];
                mode_ops[nu].clear();
                mode_ops[nu].reserve(c.nc);

                std::vector<cinf_type> terms;
                terms.reserve(c.nc);
                for (size_type k = 0; k < c.nc; ++k)
                {
                    bool diagonal = true;
                    for (size_type r = 0; r < d && diagonal; ++r)
                    {
                        for (size_type s = 0; s < d; ++s)
                        {
                            if (r != s && c.W(r * d + s, k) != T(0.0))
                            {
                                diagonal = false;
                                break;
                            }
                        }
                    }

                    if (diagonal)
                    {
                        std::vector<T> diag(d);
                        for (size_type r = 0; r < d; ++r)
                        {
                            diag[r] = c.W(r * d + r, k);
                        }
                        mode_ops[nu].push_back(site_operator<T, backend>(ops::diagonal_matrix_operator<T, backend>(diag), nu));
                    }
                    else
                    {
                        linalg::matrix<T> M(d, d);
                        for (size_type r = 0; r < d; ++r)
                        {
                            for (size_type s = 0; s < d; ++s)
                            {
                                M(r, s) = c.W(r * d + s, k);
                            }
                        }
                        linalg::matrix<T, backend> Mb(M);
                        mode_ops[nu].push_back(site_operator<T, backend>(ops::dense_matrix_operator<T, backend>(Mb), nu));
                    }

                    spf_index_type sp(1, std::vector<std::array<size_type, 2>>(1, std::array<size_type, 2>{{nu, k}}));
                    typename cinf_type::accum_coeff_int_type spf_c(1, literal::coeff<T>(T(1.0)));
                    mf_index_type mf_placeholder;
                    terms.push_back(cinf_type(sp, mf_placeholder, literal::coeff<T>(T(1.0)), spf_c, typename cinf_type::accum_coeff_int_type(), false, true));
                }
                cinf.at(id)().set_contraction_info(terms);
                continue;
            }

            linalg::matrix<T, backend> Wb(c.W);
            CALL_AND_HANDLE(cinf.at(id)().set_dense(Wb, c.child_dims), "Failed to store a compressed operator core.");
        }

        // mean field widths, mirroring to_dense_ttno's second pass
        for (size_type id : postorder)
        {
            const auto &node = src.at(id);
            if (node.is_root())
            {
                continue;
            }
            const auto &pnd = cinf.at(node.parent().id())();
            ASSERT(pnd.dense_width() > 0, "Failed to compress sop_operator.  A branch node did not receive a dense section.");
            cinf.at(id)().set_dense_mf_width(pnd.dense_child_dims()[node.child_id()]);
        }

        if (report != nullptr)
        {
            report->max_bond_after = 0;
            report->total_bond_after = 0;
            for (size_type id = 0; id < src.size(); ++id)
            {
                if (src.at(id).is_root())
                {
                    continue;
                }
                const size_type b = core[id].nc;
                report->max_bond_after = std::max(report->max_bond_after, b);
                report->total_bond_after += b;
            }
            report->max_discarded_weight = static_cast<double>(max_discarded);
            report->max_zip_discarded_weight = static_cast<double>(max_zip_discarded);
        }

        op_type result(std::move(cinf), std::move(mode_ops), A.Eshift());
        if (opt.dense)
        {
            return result;
        }
        CALL_AND_HANDLE(return to_sparse_ttno(result), "Failed to expand the compressed operator back into sparse form.");
    }

    // combine() followed by compress_ttno()
    template <typename T, typename backend>
    sop_operator<T, backend> combine(const sop_operator<T, backend> &A, const sop_operator<T, backend> &B,
                                     const ttno_compress_options<T> &opt, ttno_compress_report *report = nullptr)
    {
        if (has_dense_section(A) && has_dense_section(B))
        {
            auto As = to_sparse_ttno(A);
            auto C = combine(As, B);
            CALL_AND_HANDLE(return compress_ttno(C, opt, report), "Failed to compress the combined operator.");
        }
        auto C = combine(A, B);
        CALL_AND_HANDLE(return compress_ttno(C, opt, report), "Failed to compress the combined operator.");
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_TTNO_COMPRESS_HPP_
