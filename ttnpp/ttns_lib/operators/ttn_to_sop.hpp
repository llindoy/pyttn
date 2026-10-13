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

#ifndef PYTTN_TTNS_LIB_OPERATORS_TTN_TO_SOP_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_TTN_TO_SOP_HPP_

#include "sop_operator.hpp"
#include "site_operators/matrix_operators.hpp"
#include "../ttn/ttn.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <type_traits>
#include <vector>

namespace ttns
{

    template <typename T>
    struct ttn_to_sop_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        real_type tol = real_type(0.0);
        std::size_t max_total_terms = 0;
        bool dense = false;

        std::map<std::size_t, linalg::matrix<T>> leaf_left;
        std::map<std::size_t, linalg::matrix<T>> leaf_right;

        bool leaf_operators = false;

        std::vector<bool> active;
    };

    struct ttn_to_sop_report
    {
        std::size_t total_terms = 0;
        std::size_t total_terms_dropped = 0;
    };

    // Fills in every node's mean-field indexing from its parent's spf indexing.

    template <typename T, typename tree_type>
    void rebuild_mf_indexing(tree_type &cinf)
    {
        using cinf_type = operator_contraction_info<T>;
        using mf_index_type = typename cinf_type::mf_index_type;
        using size_type = std::size_t;

        for (size_type id = 0; id < cinf.size(); ++id)
        {
            auto &node = cinf.at(id);
            if (node.is_root())
            {
                continue;
            }

            auto &pcnode = cinf.at(node.parent().id());
            size_type l = node.child_id();

            size_type own_nterms = node().nterms();
            std::vector<mf_index_type> mf_by_r(own_nterms);
            std::vector<typename cinf_type::accum_coeff_int_type> mfcoeff_by_r(own_nterms);

            for (size_type q = 0; q < pcnode().nterms(); ++q)
            {
                const auto &pt = pcnode().term(q);
                const auto &spidx = pt.spf_indexing();
                for (size_type j = 0; j < spidx.size(); ++j)
                {
                    const auto &prod = spidx[j];
                    bool found = false;
                    size_type r = 0;
                    std::vector<std::array<size_type, 2>> sib;
                    for (const auto &factor : prod)
                    {
                        if (factor[0] == l)
                        {
                            found = true;
                            r = factor[1];
                        }
                    }
                    if (!found)
                    {
                        continue;
                    }
                    for (const auto &factor : prod)
                    {
                        if (factor[0] != l)
                        {
                            sib.push_back(factor);
                        }
                    }
                    ASSERT(r < own_nterms, "Failed to rebuild mean field indexing.  A parent term references a child term index that does not exist.");
                    mf_by_r[r].push_back(mf_index<size_type>(q, sib));
                    mfcoeff_by_r[r].push_back(literal::coeff<T>(pt.spf_coeff(j)));
                }
            }

            std::vector<cinf_type> newterms(own_nterms);
            for (size_type r = 0; r < own_nterms; ++r)
            {
                const auto &old = node().term(r);
                typename cinf_type::accum_coeff_int_type spf_c;
                spf_c.reserve(old.spf_coeff().size());
                for (const auto &v : old.spf_coeff())
                {
                    spf_c.push_back(literal::coeff<T>(v));
                }
                newterms[r] = cinf_type(old.spf_indexing(), mf_by_r[r], literal::coeff<T>(old.coeff()), spf_c, mfcoeff_by_r[r], old.is_identity_spf(), mf_by_r[r].empty());
            }
            node().set_contraction_info(newterms);
        }
    }

    template <typename T, typename backend, typename obackend = backend>
    sop_operator<T, obackend> ttn_to_sop(const ttn<T, backend> &A, const ttn_to_sop_options<T> &opt = ttn_to_sop_options<T>(), ttn_to_sop_report *report = nullptr)
    {
        using op_type = sop_operator<T, obackend>;
        using tree_type = typename op_type::tree_type;
        using container_type = typename op_type::container_type;
        using cinf_type = operator_contraction_info<T>;
        using spf_index_type = typename cinf_type::spf_index_type;
        using mf_index_type = typename cinf_type::mf_index_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;

        tree_type cinf;
        cinf.construct_topology(A);

        container_type mode_ops(A.nmodes());

        std::vector<size_type> postorder;
        postorder.reserve(A.size());
        std::function<void(size_type)> dfs = [&](size_type id)
        {
            auto &node = A.at(id);
            for (size_type n = 0; n < node.size(); ++n)
            {
                dfs(node[n].id());
            }
            postorder.push_back(id);
        };
        dfs(0);

        size_type total_terms = 0, total_dropped = 0;
        ASSERT(opt.active.empty() || opt.active.size() == A.size(), "Failed to promote ttn to sop_operator.  ttn_to_sop_options::active must hold one flag per node.");

        // Pass A: bottom-up spf construction.
        for (size_type id : postorder)
        {
            auto &node = A.at(id);
            auto &nd = node();
            // the coefficients are read element by element, so from a host copy of the node (A may live on the device)
            const linalg::matrix<T> ndm(nd.as_matrix());
            std::vector<cinf_type> terms;

            if (!opt.active.empty() && !opt.active[id])
            {
                ASSERT(nd.hrank() == 1, "Failed to promote ttn to sop_operator.  A node flagged inactive must have bond dimension one.");
                terms.push_back(cinf_type(spf_index_type(), mf_index_type(), literal::coeff<T>(T(1.0)), typename cinf_type::accum_coeff_int_type(1, literal::coeff<T>(T(1.0))), typename cinf_type::accum_coeff_int_type(), true, true));
                ++total_terms;
                cinf.at(id)().set_contraction_info(terms);
                continue;
            }

            if (node.is_leaf() && opt.leaf_operators)
            {
                size_type lp = node.leaf_index();
                size_type n = nd.dim(0);
                size_type d = static_cast<size_type>(std::llround(std::sqrt(static_cast<double>(n))));
                ASSERT(d * d == n, "Failed to promote ttn to sop_operator.  ttn_to_sop_options::leaf_operators needs every leaf dimension to be a square.");
                ASSERT(opt.leaf_left.find(lp) == opt.leaf_left.end() && opt.leaf_right.find(lp) == opt.leaf_right.end(), "Failed to promote ttn to sop_operator.  ttn_to_sop_options::leaf_operators does not support leaf transforms.");
                size_type r = nd.hrank();
                mode_ops[lp].clear();
                mode_ops[lp].reserve(r);
                terms.reserve(r);
                for (size_type k = 0; k < r; ++k)
                {
                    linalg::matrix<T> M(d, d);
                    for (size_type s = 0; s < d; ++s)
                    {
                        for (size_type sp = 0; sp < d; ++sp){M(s, sp) = ndm(s * d + sp, k);}
                    }
                    mode_ops[lp].push_back(site_operator<T, obackend>(ops::dense_matrix_operator<T, obackend>(linalg::matrix<T, obackend>(M)), lp));

                    spf_index_type sp(1, std::vector<std::array<size_type, 2>>(1, std::array<size_type, 2>{{lp, k}}));
                    typename cinf_type::accum_coeff_int_type spf_c(1, literal::coeff<T>(T(1.0)));
                    terms.push_back(cinf_type(sp, mf_index_type(), literal::coeff<T>(T(1.0)), spf_c, typename cinf_type::accum_coeff_int_type(), false, true));
                    ++total_terms;
                }
            }
            else if (node.is_leaf())
            {
                size_type lp = node.leaf_index();
                size_type n = nd.dim(0);
                size_type r = nd.hrank();
                mode_ops[lp].clear();
                mode_ops[lp].reserve(r);
                terms.reserve(r);

                // an optional similarity transform of this leaf's operators
                auto lit = opt.leaf_left.find(lp);
                auto rit = opt.leaf_right.find(lp);
                bool has_left = (lit != opt.leaf_left.end());
                bool has_right = (rit != opt.leaf_right.end());
                bool transformed = has_left || has_right;
                if (has_left){ASSERT(lit->second.shape(0) == n && lit->second.shape(1) == n, "Failed to promote ttn to sop_operator.  A ttn_to_sop_options::leaf_left matrix does not have the same dimension as the leaf it acts on.");}
                if (has_right){ASSERT(rit->second.shape(0) == n && rit->second.shape(1) == n, "Failed to promote ttn to sop_operator.  A ttn_to_sop_options::leaf_right matrix does not have the same dimension as the leaf it acts on.");}

                for (size_type k = 0; k < r; ++k)
                {
                    std::vector<T> col(n);
                    for (size_type s = 0; s < n; ++s)
                    {
                        col[s] = ndm(s, k);
                    }

                    if (transformed)
                    {
                        linalg::matrix<T> M(n, n);
                        M.fill_zeros();
                        for (size_type s = 0; s < n; ++s)
                        {
                            for (size_type i = 0; i < n; ++i)
                            {
                                T lis = has_left ? lit->second(i, s) : (i == s ? T(1.0) : T(0.0));
                                if (lis == T(0.0)){continue;}
                                T lc = lis * col[s];
                                for (size_type j = 0; j < n; ++j)
                                {
                                    T rsj = has_right ? rit->second(s, j) : (s == j ? T(1.0) : T(0.0));
                                    M(i, j) += lc * rsj;
                                }
                            }
                        }
                        linalg::matrix<T, obackend> Mb(M);
                        mode_ops[lp].push_back(site_operator<T, obackend>(ops::dense_matrix_operator<T, obackend>(Mb), lp));
                    }
                    else if constexpr (std::is_same<obackend, linalg::blas_backend>::value)
                    {
                        mode_ops[lp].push_back(site_operator<T, obackend>(ops::diagonal_matrix_operator<T, obackend>(col), lp));
                    }
                    else
                    {
                        // a device diagonal is not built from host values directly, so it goes through a dense host matrix
                        linalg::matrix<T> M(n, n);
                        M.fill_zeros();
                        for (size_type s = 0; s < n; ++s){M(s, s) = col[s];}
                        mode_ops[lp].push_back(site_operator<T, obackend>(ops::dense_matrix_operator<T, obackend>(linalg::matrix<T, obackend>(M)), lp));
                    }

                    spf_index_type sp(1, std::vector<std::array<size_type, 2>>(1, std::array<size_type, 2>{{lp, k}}));
                    typename cinf_type::accum_coeff_int_type spf_c(1, literal::coeff<T>(T(1.0)));
                    mf_index_type mf_placeholder;
                    terms.push_back(cinf_type(sp, mf_placeholder, literal::coeff<T>(T(1.0)), spf_c, typename cinf_type::accum_coeff_int_type(), false, true));
                    ++total_terms;
                }
            }
            else
            {
                size_type nmodes = node.size();
                size_type r = nd.hrank();
                std::vector<size_type> child_ranks(nmodes);
                size_type nrows = 1;
                for (size_type ci = 0; ci < nmodes; ++ci)
                {
                    child_ranks[ci] = node[ci]().hrank();
                    nrows *= child_ranks[ci];
                }

                if (opt.dense)
                {
                    ASSERT(opt.tol == real_type(0.0), "Failed to promote ttn to sop_operator.  ttn_to_sop_options::dense and ::tol are not yet supported together.");
                    linalg::matrix<T> dense(nrows, r);
                    for (size_type k = 0; k < r; ++k)
                    {
                        for (size_type flat = 0; flat < nrows; ++flat)
                        {
                            dense(flat, k) = ndm(flat, k);
                        }
                    }
                    cinf.at(id)().set_dense(linalg::matrix<T, obackend>(dense), child_ranks);
                    total_terms += nrows * r;
                    if (opt.max_total_terms != 0 && total_terms > opt.max_total_terms)
                    {
                        RAISE_EXCEPTION("Failed to promote ttn to sop_operator.  The term count exceeds ttn_to_sop_options::max_total_terms.  Increase max_total_terms, or set/increase ttn_to_sop_options::tol to sparsify small entries.");
                    }
                    continue;
                }

                terms.reserve(r);
                std::vector<size_type> counters(nmodes, 0);
                for (size_type k = 0; k < r; ++k)
                {
                    real_type colnorm(0.0);
                    if (opt.tol > real_type(0.0))
                    {
                        for (size_type flat = 0; flat < nrows; ++flat)
                        {
                            colnorm += std::norm(ndm(flat, k));
                        }
                        colnorm = std::sqrt(colnorm);
                    }

                    spf_index_type sp;
                    typename cinf_type::accum_coeff_int_type spf_c;
                    for (size_type flat = 0; flat < nrows; ++flat)
                    {
                        size_type rem = flat;
                        for (size_type ci = nmodes; ci-- > 0;)
                        {
                            counters[ci] = rem % child_ranks[ci];
                            rem /= child_ranks[ci];
                        }
                        T val = ndm(flat, k);
                        if (opt.tol > real_type(0.0) && std::abs(val) <= opt.tol * colnorm)
                        {
                            ++total_dropped;
                            continue;
                        }
                        std::vector<std::array<size_type, 2>> term(nmodes);
                        for (size_type ci = 0; ci < nmodes; ++ci)
                        {
                            term[ci] = {ci, counters[ci]};
                        }
                        sp.push_back(std::move(term));
                        spf_c.push_back(literal::coeff<T>(val));
                        ++total_terms;
                    }
                    mf_index_type mf_placeholder;
                    terms.push_back(cinf_type(sp, mf_placeholder, literal::coeff<T>(T(1.0)), spf_c, typename cinf_type::accum_coeff_int_type(), false, true));
                }
            }

            if (opt.max_total_terms != 0 && total_terms > opt.max_total_terms)
            {
                RAISE_EXCEPTION("Failed to promote ttn to sop_operator.  The term count exceeds ttn_to_sop_options::max_total_terms.  Increase max_total_terms, or set/increase ttn_to_sop_options::tol to sparsify small entries.");
            }

            cinf.at(id)().set_contraction_info(terms);
        }


        if (opt.dense)
        {
            for (size_type id : postorder)
            {
                auto &node = A.at(id);
                if (node.is_root())
                {
                    continue;
                }
                const auto &pnd = cinf.at(node.parent().id())();
                if (pnd.dense_width() > 0)
                {
                    cinf.at(id)().set_dense_mf_width(pnd.dense_child_dims()[node.child_id()]);
                }
            }
        }
        if (!opt.dense)
        {
            CALL_AND_HANDLE(rebuild_mf_indexing<T>(cinf), "Failed to build the mean field indexing.");
        }

        if (report != nullptr)
        {
            report->total_terms = total_terms;
            report->total_terms_dropped = total_dropped;
        }

        T Eshift(0.0);
        return op_type(std::move(cinf), std::move(mode_ops), Eshift);
    }

    template <typename T, typename backend>
    sop_operator<T, backend> to_sparse_ttno(const sop_operator<T, backend> &A)
    {
        using op_type = sop_operator<T, backend>;
        using tree_type = typename op_type::tree_type;
        using cinf_type = operator_contraction_info<T>;
        using spf_index_type = typename cinf_type::spf_index_type;
        using mf_index_type = typename cinf_type::mf_index_type;
        using size_type = std::size_t;

        const auto &src = A.contraction_info();

        tree_type cinf;
        cinf.construct_topology(src);

        std::vector<size_type> postorder;
        postorder.reserve(src.size());
        std::function<void(size_type)> dfs = [&](size_type id)
        {
            auto &node = src.at(id);
            for (size_type n = 0; n < node.size(); ++n)
            {
                dfs(node[n].id());
            }
            postorder.push_back(id);
        };
        dfs(0);

        for (size_type id : postorder)
        {
            const auto &nd = src.at(id)();
            std::vector<cinf_type> terms;

            size_type dw = nd.dense_width();
            if (dw > 0)
            {
                const auto &dense = nd.dense_tensor();
                const auto &child_dims = nd.dense_child_dims();
                size_type nmodes = child_dims.size();
                size_type nrows = dense.shape(0);
                std::vector<size_type> counters(nmodes, 0);
                terms.reserve(dw);
                for (size_type k = 0; k < dw; ++k)
                {
                    spf_index_type sp;
                    typename cinf_type::accum_coeff_int_type spf_c;
                    for (size_type flat = 0; flat < nrows; ++flat)
                    {
                        size_type rem = flat;
                        for (size_type ci = nmodes; ci-- > 0;)
                        {
                            counters[ci] = rem % child_dims[ci];
                            rem /= child_dims[ci];
                        }

                        literal::coeff<T> val = literal::coeff<T>(dense(flat, k));
                        std::vector<std::array<size_type, 2>> term(nmodes);
                        for (size_type ci = 0; ci < nmodes; ++ci)
                        {
                            term[ci] = {ci, counters[ci]};
                        }
                        sp.push_back(std::move(term));
                        spf_c.push_back(val);
                    }
                    mf_index_type mf_placeholder;
                    terms.push_back(cinf_type(sp, mf_placeholder, literal::coeff<T>(T(1.0)), spf_c, typename cinf_type::accum_coeff_int_type(), false, true));
                }
            }

            for (size_type i = dw; i < nd.nterms(); ++i)
            {
                terms.push_back(nd.term(i));
            }

            cinf.at(id)().set_contraction_info(terms);
        }

        for (size_type id : postorder)
        {
            size_type p_old_dw = src.at(id)().dense_width();
            if (p_old_dw == 0)
            {
                continue;
            }
            const auto &node = src.at(id);
            auto &pcnode = cinf.at(id);

            for (size_type l = 0; l < node.size(); ++l)
            {
                size_type v_id = node[l].id();
                auto &vcnode = cinf.at(v_id);
                size_type v_nterms = vcnode().nterms();

                std::vector<mf_index_type> new_mf_by_r(v_nterms);
                std::vector<typename cinf_type::accum_coeff_int_type> new_mfcoeff_by_r(v_nterms);
                bool any_new = false;

                for (size_type q = 0; q < p_old_dw; ++q)
                {
                    const auto &pt = pcnode().term(q);
                    const auto &spidx = pt.spf_indexing();
                    for (size_type j = 0; j < spidx.size(); ++j)
                    {
                        const auto &prod = spidx[j];
                        bool found = false;
                        size_type r = 0;
                        std::vector<std::array<size_type, 2>> sib;
                        for (const auto &factor : prod)
                        {
                            if (factor[0] == l)
                            {
                                found = true;
                                r = factor[1];
                            }
                        }
                        if (!found)
                        {
                            continue;
                        }
                        for (const auto &factor : prod)
                        {
                            if (factor[0] != l)
                            {
                                sib.push_back(factor);
                            }
                        }
                        new_mf_by_r[r].push_back(mf_index<size_type>(q, sib));
                        new_mfcoeff_by_r[r].push_back(pt.raw_spf_coeff()[j]);
                        any_new = true;
                    }
                }

                if (!any_new)
                {
                    continue;
                }

                for (size_type r = 0; r < v_nterms; ++r)
                {
                    if (new_mf_by_r[r].empty())
                    {
                        continue;
                    }
                    const auto &old = vcnode().term(r);
                    auto merged_mf = old.mf_indexing();
                    merged_mf.insert(merged_mf.end(), new_mf_by_r[r].begin(), new_mf_by_r[r].end());

                    // Preserve  (possibly time-dependent) coefficients
                    typename cinf_type::accum_coeff_int_type merged_mfcoeff = old.raw_mf_coeff();
                    merged_mfcoeff.reserve(merged_mfcoeff.size() + new_mfcoeff_by_r[r].size());
                    for (const auto &c : new_mfcoeff_by_r[r])
                    {
                        merged_mfcoeff.push_back(c);
                    }

                    vcnode().term(r) = cinf_type(old.spf_indexing(), merged_mf, old.raw_coeff(), old.raw_spf_coeff(), merged_mfcoeff, old.is_identity_spf(), merged_mf.empty());
                }
            }
        }

        return op_type(std::move(cinf), A.mode_operators(), A.Eshift());
    }

    // converts a purely sparse sop_operator into an equivalent purely dense one 
    template <typename T, typename backend>
    sop_operator<T, backend> to_dense_ttno(const sop_operator<T, backend> &A)
    {
        using op_type = sop_operator<T, backend>;
        using tree_type = typename op_type::tree_type;
        using cinf_type = operator_contraction_info<T>;
        using size_type = std::size_t;
        using real_type = typename linalg::get_real_type<T>::type;

        const auto &src = A.contraction_info();

        const size_type NOID = std::numeric_limits<size_type>::max();

        std::vector<size_type> iid(src.size(), NOID);
        for (size_type id = 0; id < src.size(); ++id)
        {
            const auto &nd = src.at(id)();
            for (size_type k = 0; k < nd.nterms(); ++k)
            {
                if (nd.is_identity_spf_at(k))
                {
                    ASSERT(iid[id] == NOID, "Failed to convert sop_operator to dense form.  A node carries more than one identity term, so which aux index an implicit identity refers to is ambiguous.");
                    iid[id] = k;
                }
            }
        }

        std::vector<bool> need_explicit_id(src.size(), false);
        for (size_type id = 0; id < src.size(); ++id)
        {
            const auto &node = src.at(id);
            if (node.is_leaf())
            {
                continue;
            }
            const auto &nd = node();
            const size_type nmodes = node.size();
            for (size_type k = 0; k < nd.nterms(); ++k)
            {
                if (nd.is_identity_spf_at(k))
                {
                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        need_explicit_id[node[ci].id()] = true;
                    }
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
                        if (factor[0] < nmodes)
                        {
                            seen[factor[0]] = true;
                        }
                    }
                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        if (!seen[ci])
                        {
                            need_explicit_id[node[ci].id()] = true;
                        }
                    }
                }
            }
        }

        tree_type cinf;
        cinf.construct_topology(src);

        std::vector<size_type> postorder;
        postorder.reserve(src.size());
        std::function<void(size_type)> dfs = [&](size_type id)
        {
            auto &node = src.at(id);
            for (size_type n = 0; n < node.size(); ++n)
            {
                dfs(node[n].id());
            }
            postorder.push_back(id);
        };
        dfs(0);

        // Pass 1 (spf): build every branch node's dense block from its sparse terms
        for (size_type id : postorder)
        {
            const auto &node = src.at(id);
            const auto &nd = node();

            if (node.is_leaf())
            {
                std::vector<cinf_type> terms;
                terms.reserve(nd.nterms());
                for (size_type i = 0; i < nd.nterms(); ++i)
                {
                    terms.push_back(nd.term(i));
                }

                if (need_explicit_id[id])
                {
                    ASSERT(iid[id] != NOID, "Failed to convert sop_operator to dense form.  A product implicitly acts as the identity on a leaf whose term list contains no identity term, so there is no aux index to map that identity onto.");

                    const size_type nu = node.leaf_index();
                    const auto &mode_ops = A.mode_operators();
                    ASSERT(nu < mode_ops.size(), "Failed to convert sop_operator to dense form.  A leaf's mode index is out of range of the operator's mode operators.");

                    size_type idop = NOID;
                    for (size_type k = 0; k < mode_ops[nu].size(); ++k)
                    {
                        if (mode_ops[nu][k].is_identity())
                        {
                            idop = k;
                            break;
                        }
                    }
                    ASSERT(idop != NOID, "Failed to convert sop_operator to dense form.  A leaf's identity term must be made explicit, but no identity primitive operator is bound for that mode.");

                    const auto &old = terms[iid[id]];
                    literal::coeff<T> c(T(1.0));
                    if (!old.raw_spf_coeff().empty())
                    {
                        c = old.raw_spf_coeff()[0];
                        for (size_type j = 1; j < old.raw_spf_coeff().size(); ++j)
                        {
                            c += old.raw_spf_coeff()[j];
                        }
                    }

                    std::vector<std::array<size_type, 2>> fac;
                    fac.push_back({{nu, idop}});
                    typename cinf_type::spf_index_type sp;
                    sp.push_back(fac);
                    typename cinf_type::accum_coeff_int_type spc;
                    spc.push_back(c);

                    terms[iid[id]] = cinf_type(sp, old.mf_indexing(), old.raw_coeff(), spc, old.raw_mf_coeff(), false, old.is_identity_mf());
                }

                cinf.at(id)().set_contraction_info(terms);
                continue;
            }

            ASSERT(nd.dense_width() == 0, "Failed to convert sop_operator to dense form.  Node already carries a dense section - this function expects a purely sparse operator.");

            size_type nmodes = node.size();
            size_type r = nd.nterms();

            std::vector<size_type> child_dims(nmodes);
            std::vector<size_type> child_id(nmodes);
            size_type nrows = 1;
            for (size_type ci = 0; ci < nmodes; ++ci)
            {
                child_dims[ci] = src.at(node[ci].id())().nterms();
                child_id[ci] = iid[node[ci].id()];
                nrows *= child_dims[ci];
            }

            // Flattened row of the "identity on every child" entry
            auto flat_from = [&](const std::vector<size_type> &counters)
            {
                size_type flat = 0;
                for (size_type ci = 0; ci < nmodes; ++ci)
                {
                    flat = flat * child_dims[ci] + counters[ci];
                }
                return flat;
            };

            // Accumulate (possibly time-dependent) coefficient expressions,
            std::vector<literal::coeff<T>> raw(nrows * r);

            // A term's own coefficient belongs to the term as a whole, not to each node
            // it passes through: the sparse contraction applies op[ind].coeff() only at
            // the root (sop_ttn_contraction.hpp's "if (cinf.is_root()) rcoeff *= coeff *
            // op[ind].coeff()"), and reads a non-root node's coeff() nowhere.  Folding it
            // into every node's dense block would therefore apply it once per level -
            // squaring it on a two-level tree, cubing it on three.  The dense consumer
            // applies no per-term coefficient of its own (only the global scaling, at the
            // root), so the root's block is where it has to be baked in.
            const bool fold_term_coeff = node.is_root();

            for (size_type k = 0; k < r; ++k)
            {
                const auto &term = nd.term(k);

                // A whole-node identity term: no factor list at all
                if (nd.is_identity_spf_at(k))
                {
                    std::vector<size_type> counters(nmodes, 0);
                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        ASSERT(child_id[ci] != NOID, "Failed to convert sop_operator to dense form.  A whole-node identity term needs the identity aux index of every child, but one of them has no identity term.");
                        counters[ci] = child_id[ci];
                    }

                    literal::coeff<T> c(T(1.0));
                    if (!term.raw_spf_coeff().empty())
                    {
                        c = term.raw_spf_coeff()[0];
                        for (size_type j = 1; j < term.raw_spf_coeff().size(); ++j)
                        {
                            c += term.raw_spf_coeff()[j];
                        }
                    }

                    raw[flat_from(counters) * r + k] += fold_term_coeff ? term.raw_coeff() * c : c;
                    continue;
                }

                const auto &spidx = term.spf_indexing();
                for (size_type j = 0; j < spidx.size(); ++j)
                {
                    const auto &prod = spidx[j];

                    std::vector<bool> seen(nmodes, false);
                    std::vector<size_type> counters(nmodes, 0);
                    for (const auto &factor : prod)
                    {
                        size_type ci = factor[0];
                        ASSERT(ci < nmodes, "Failed to convert sop_operator to dense form.  Factor references an invalid child index.");
                        ASSERT(!seen[ci], "Failed to convert sop_operator to dense form.  Factor list references the same child more than once.");
                        seen[ci] = true;
                        counters[ci] = factor[1];
                    }

                    for (size_type ci = 0; ci < nmodes; ++ci)
                    {
                        if (!seen[ci])
                        {
                            ASSERT(child_id[ci] != NOID, "Failed to convert sop_operator to dense form.  A product implicitly acts as the identity on a child whose term list contains no identity term, so there is no aux index to map that identity onto.");
                            counters[ci] = child_id[ci];
                        }
                    }

                    raw[flat_from(counters) * r + k] += fold_term_coeff ? term.raw_coeff() * term.raw_spf_coeff()[j] : term.raw_spf_coeff()[j];
                }
            }

            // Dense sections are purely numeric - fold the (possibly accumulated)
            // coefficient expressions down to numbers now, rejecting any genuinely
            // time-dependent term rather than silently evaluating it at t=0.
            linalg::matrix<T, linalg::blas_backend> dense_coeffs(nrows, r);
            for (size_type flat = 0; flat < nrows; ++flat)
            {
                for (size_type k = 0; k < r; ++k)
                {
                    const auto &c = raw[flat * r + k];
                    ASSERT(!c.is_time_dependent(), "Failed to convert sop_operator to dense form.  Dense TTNO sections only support numeric coefficients; time-dependent term coefficients cannot be folded into a dense core.");
                    dense_coeffs(flat, k) = c(real_type(0.0));
                }
            }

            cinf.at(id)().set_dense(linalg::matrix<T, backend>(dense_coeffs), child_dims);
        }

        // Pass 2 (mf)
        for (size_type id : postorder)
        {
            const auto &node = src.at(id);
            if (node.is_root())
            {
                continue;
            }
            const auto &pnd = cinf.at(node.parent().id())();
            if (pnd.dense_width() == 0)
            {
                continue;
            }
            size_type dmw = pnd.dense_child_dims()[node.child_id()];
            auto &vnode = cinf.at(id)();
            vnode.set_dense_mf_width(dmw);
            if (!node.is_leaf())
            {
                continue;
            }
            for (size_type r = 0; r < dmw && r < vnode.nterms(); ++r)
            {
                const auto &old = vnode.term(r);
                vnode.term(r) = cinf_type(old.spf_indexing(), typename cinf_type::mf_index_type(), old.raw_coeff(), old.raw_spf_coeff(), typename cinf_type::accum_coeff_int_type(), old.is_identity_spf(), true);
            }
        }

        return op_type(std::move(cinf), A.mode_operators(), A.Eshift());
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_TTN_TO_SOP_HPP_
