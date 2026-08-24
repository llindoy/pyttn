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

#ifndef PYTTN_TTNS_LIB_TTN_TTNALGEBRA_TREE_CROSS_INTERPOLATION_HPP_
#define PYTTN_TTNS_LIB_TTN_TTNALGEBRA_TREE_CROSS_INTERPOLATION_HPP_

#include "../ttn.hpp"
#include <linalg/decompositions/maxvol/prrlu.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace ttns
{

    template <typename T>
    struct tci_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        // Relative pivot-magnitude tolerance used by prrLU at every edge
        real_type tol = real_type(1e-10);

        // Hard cap on the bond dimension (rank) of any edge.  0 = unlimited
        std::size_t nbond = 0;

        // Number of enrichment+nesting sweeps performed by run().
        std::size_t max_sweeps = 20;

        // Number of random "global pivot" proposals added to each side of every
        // edge's superblock on each sweep of run(). Need as nodes in ttn's don't need
        // to carry physical degrees of freedom
        std::size_t n_random_pivots = 4;

        // Number of additional pure nested sweeps performed by run() after convergence
        std::size_t nesting_sweeps = 2;

        linalg::pivot_strategy search = linalg::pivot_strategy::rook;

        // Guard against accidentally requesting a superblock evaluation larger than this many entries (0 = unlimited).
        std::size_t max_superblock_size = 0;

        bool cache = true;
        unsigned int seed = 0;
    };

    // Tree generalisation of maxvol-based tensor cross interpolation (TCI).
    //
    // Given a black-box function f(i_1,...,i_d) -> value (one integer index per
    // leaf of a TTN topology), adaptively constructs a ttn<T,backend> that
    // interpolates the corresponding tensor, by selecting "pivot" multi-indices
    // per bond via rank-revealing LU (prrLU, ttnpp/linalg/decompositions/maxvol).
    template <typename T, typename backend = linalg::blas_backend>
    class tree_cross_interpolation
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = std::size_t;
        using backend_type = backend;
        using ttn_type = ttn<T, backend>;
        using function_type = std::function<T(const std::vector<size_type> &)>;
        using pivot_t = std::vector<size_type>;

        tree_cross_interpolation() {}

        tree_cross_interpolation(const ttn_type &prototype, function_type f, tci_options<T> opts = tci_options<T>())
        {
            initialise(prototype, f, opts);
        }

        void initialise(const ttn_type &prototype, function_type f, tci_options<T> opts = tci_options<T>())
        {
            ASSERT(bool(f), "Failed to initialise tree cross interpolation.  The function object is not callable.");
            m_options = opts;
            m_f = f;
            m_rng.seed(opts.seed);
            m_cache.clear();
            m_neval = 0;
            m_nsweeps = 0;
            m_converged = false;
            m_prototype = prototype;
            build_topology(prototype);
            m_last_edge_error.assign(m_nnodes, real_type(0.0));
            init_pivots();
        }

        void clear()
        {
            *this = tree_cross_interpolation();
        }

        void set_function(function_type f)
        {
            ASSERT(bool(f), "Failed to set tree cross interpolation function.  The function object is not callable.");
            m_f = f;
            m_cache.clear();
        }

        void set_initial_pivot(const std::vector<size_type> &idx)
        {
            ASSERT(idx.size() == m_d, "Failed to set initial pivot for tree cross interpolation.  The pivot does not have the correct number of leaf indices.");
            m_I.assign(m_nnodes, std::vector<pivot_t>());
            m_J.assign(m_nnodes, std::vector<pivot_t>());
            for (size_type id = 0; id < m_nnodes; ++id)
            {
                if (id == m_root_id)
                {
                    continue;
                }
                m_I[id] = {restrict(idx, m_subtree_leaves[id])};
                m_J[id] = {restrict(idx, m_complement_leaves[id])};
            }
        }

        // Perform one full sweep (post-order update, leaves -> root; then pre-order update, root -> leaves) with nprop random enrichment proposals appended to every edge's superblock. 
        real_type step(size_type nprop)
        {
            real_type maxerr(0.0);
            for (size_type id : m_postorder)
            {
                if (id != m_root_id)
                {
                    maxerr = std::max(maxerr, update_edge(id, nprop));
                }
            }
            for (size_type id : m_preorder)
            {
                if (id != m_root_id)
                {
                    maxerr = std::max(maxerr, update_edge(id, nprop));
                }
            }
            ++m_nsweeps;
            m_last_sweep_error = maxerr;
            return maxerr;
        }

        // Run to convergence (up to maximum number of sweeps)
        bool run()
        {
            m_converged = false;
            for (size_type s = 0; s < m_options.max_sweeps; ++s)
            {
                real_type err = step(m_options.n_random_pivots);
                if (err < m_options.tol)
                {
                    m_converged = true;
                    break;
                }
            }
            for (size_type s = 0; s < m_options.nesting_sweeps; ++s)
            {
                step(0);
            }
            return m_converged;
        }

        // Assemble the current pivot sets into an interpolating ttn into A
        void construct(ttn_type &A) const
        {
            for (size_type id = 0; id < m_nnodes; ++id)
            {
                auto rows = row_candidates(id);
                std::vector<pivot_t> cols;
                size_type rank;
                if (id == m_root_id)
                {
                    cols.assign(1, pivot_t(m_d, 0));
                    rank = 1;
                }
                else
                {
                    cols = m_J[id];
                    rank = m_J[id].size();
                }
                ASSERT(rank > 0, "Failed to construct tree cross interpolation ttn.  An edge has zero pivots - the sweep likely never ran or converged to a degenerate (identically zero) function.");

                linalg::matrix<T, backend_type> P(rows.size(), cols.size());
                for (size_type a = 0; a < rows.size(); ++a)
                {
                    for (size_type b = 0; b < cols.size(); ++b)
                    {
                        P(a, b) = eval(combine_at(id, rows[a], cols[b]));
                    }
                }

                linalg::matrix<T, backend_type> core;
                if (id == m_root_id)
                {
                    core = P;
                }
                else
                {
                    linalg::matrix<T, backend_type> Ahat(rank, rank), Ainv;
                    for (size_type i = 0; i < rank; ++i)
                    {
                        for (size_type j = 0; j < rank; ++j)
                        {
                            Ahat(i, j) = eval(combine_at(id, m_I[id][i], m_J[id][j]));
                        }
                    }
                    invert_square(Ahat, Ainv);
                    core.resize(P.shape(0), rank);
                    for (size_type a = 0; a < P.shape(0); ++a)
                    {
                        for (size_type j = 0; j < rank; ++j)
                        {
                            T acc(0.0);
                            for (size_type k = 0; k < rank; ++k)
                            {
                                acc += P(a, k) * Ainv(k, j);
                            }
                            core(a, j) = acc;
                        }
                    }
                }

                std::vector<size_type> mode_dims;
                if (m_is_leaf[id])
                {
                    mode_dims.push_back(m_leaf_dim[id]);
                }
                else
                {
                    for (auto c : m_children[id])
                    {
                        mode_dims.push_back(m_I[c].size());
                    }
                }

                auto &node_data = A.at(id)();
                node_data.resize(cols.size(), mode_dims);
                node_data.as_matrix() = core;
            }
        }

        ttn_type construct() const
        {
            ttn_type A = m_prototype;
            construct(A);
            return A;
        }

        // Current rank of every non-root edge, keyed by tree node id
        std::map<size_type, size_type> bond_dimensions() const
        {
            std::map<size_type, size_type> ret;
            for (size_type id = 0; id < m_nnodes; ++id)
            {
                if (id != m_root_id)
                {
                    ret[id] = m_I[id].size();
                }
            }
            return ret;
        }

        size_type nfunction_evaluations() const { return m_neval; }
        real_type last_pivot_error() const { return m_last_sweep_error; }
        size_type nsweeps() const { return m_nsweeps; }
        bool converged() const { return m_converged; }

        // Constructs the current interpolant and compares it against f at n random multi-indices 
        real_type sample_error(size_type n) const
        {
            ttn_type A = construct();
            real_type maxerr(0.0);
            std::mt19937_64 rng(m_options.seed + 98765u);
            for (size_type t = 0; t < n; ++t)
            {
                pivot_t idx(m_d);
                for (size_type p = 0; p < m_d; ++p)
                {
                    idx[p] = std::uniform_int_distribution<size_type>(0, m_leaf_dim_at_pos[p] - 1)(rng);
                }
                T approx = approx_value(A, idx);
                T exact = m_f(idx);
                maxerr = std::max(maxerr, static_cast<real_type>(std::abs(approx - exact)));
            }
            return maxerr;
        }

    protected:
        void build_topology(const ttn_type &A)
        {
            m_nnodes = A.size();
            m_d = A.nmodes();
            m_root_id = A.at(size_type(0)).id();

            m_parent.assign(m_nnodes, m_root_id);
            m_children.assign(m_nnodes, std::vector<size_type>());
            m_is_leaf.assign(m_nnodes, false);
            m_leaf_index.assign(m_nnodes, 0);
            m_leaf_dim.assign(m_nnodes, 0);
            m_leaf_dim_at_pos.assign(m_d, 0);
            m_subtree_leaves.assign(m_nnodes, std::vector<size_type>());
            m_complement_leaves.assign(m_nnodes, std::vector<size_type>());
            m_postorder.clear();
            m_preorder.clear();
            m_postorder.reserve(m_nnodes);
            m_preorder.reserve(m_nnodes);

            dfs_build(A, m_root_id);

            for (size_type id = 0; id < m_nnodes; ++id)
            {
                std::vector<bool> mask(m_d, false);
                for (auto p : m_subtree_leaves[id])
                {
                    mask[p] = true;
                }
                for (size_type p = 0; p < m_d; ++p)
                {
                    if (!mask[p])
                    {
                        m_complement_leaves[id].push_back(p);
                    }
                }
            }
        }

        void dfs_build(const ttn_type &A, size_type id)
        {
            auto &node = A.at(id);
            if (!node.is_root())
            {
                m_parent[id] = node.parent().id();
            }
            m_preorder.push_back(id);
            if (node.is_leaf())
            {
                m_is_leaf[id] = true;
                size_type lp = node.leaf_index();
                size_type dim = node().dim(0);
                m_leaf_index[id] = lp;
                m_leaf_dim[id] = dim;
                m_leaf_dim_at_pos[lp] = dim;
                m_subtree_leaves[id].push_back(lp);
            }
            else
            {
                for (size_type n = 0; n < node.size(); ++n)
                {
                    size_type cid = node[n].id();
                    m_children[id].push_back(cid);
                    dfs_build(A, cid);
                    for (auto p : m_subtree_leaves[cid])
                    {
                        m_subtree_leaves[id].push_back(p);
                    }
                }
            }
            m_postorder.push_back(id);
        }

        void init_pivots()
        {
            pivot_t x0(m_d, 0);
            init_pivots(x0);
        }

        void init_pivots(const pivot_t &x0)
        {
            set_initial_pivot(x0);
        }

        static pivot_t restrict(const pivot_t &full, const std::vector<size_type> &positions)
        {
            pivot_t out(full.size(), 0);
            for (auto p : positions)
            {
                out[p] = full[p];
            }
            return out;
        }

        static void overlay(pivot_t &out, const pivot_t &src, const std::vector<size_type> &positions)
        {
            for (auto p : positions)
            {
                out[p] = src[p];
            }
        }

        pivot_t combine_at(size_type node_id, const pivot_t &sub_part, const pivot_t &comp_part) const
        {
            pivot_t full(m_d, 0);
            overlay(full, sub_part, m_subtree_leaves[node_id]);
            overlay(full, comp_part, m_complement_leaves[node_id]);
            return full;
        }

        //candidate subtree-side pivots at edge (v,parent(v)).
        std::vector<pivot_t> row_candidates(size_type v) const
        {
            if (m_is_leaf[v])
            {
                size_type lp = m_leaf_index[v];
                size_type n = m_leaf_dim[v];
                std::vector<pivot_t> rows(n);
                for (size_type s = 0; s < n; ++s)
                {
                    pivot_t idx(m_d, 0);
                    idx[lp] = s;
                    rows[s] = std::move(idx);
                }
                return rows;
            }
            std::vector<pivot_t> rows(1, pivot_t(m_d, 0));
            for (size_type c : m_children[v])
            {
                const auto &Ic = m_I[c];
                std::vector<pivot_t> next;
                next.reserve(rows.size() * Ic.size());
                for (auto &base : rows)
                {
                    for (auto &piv : Ic)
                    {
                        pivot_t combo = base;
                        overlay(combo, piv, m_subtree_leaves[c]);
                        next.push_back(std::move(combo));
                    }
                }
                rows = std::move(next);
            }
            return rows;
        }

        //  candidate complement-side pivots at edge (v,parent(v)), built from parent(v)'s own complement pivots crossed with v's siblings' current subtree pivots.
        std::vector<pivot_t> col_candidates(size_type v) const
        {
            size_type p = m_parent[v];
            std::vector<pivot_t> cols;
            if (p == m_root_id)
            {
                cols.assign(1, pivot_t(m_d, 0));
            }
            else
            {
                cols = m_J[p];
            }

            for (size_type u : m_children[p])
            {
                if (u == v)
                {
                    continue;
                }
                const auto &Iu = m_I[u];
                std::vector<pivot_t> next;
                next.reserve(cols.size() * Iu.size());
                for (auto &base : cols)
                {
                    for (auto &piv : Iu)
                    {
                        pivot_t combo = base;
                        overlay(combo, piv, m_subtree_leaves[u]);
                        next.push_back(std::move(combo));
                    }
                }
                cols = std::move(next);
            }
            return cols;
        }

        void enrich(std::vector<pivot_t> &cands, const std::vector<size_type> &positions, size_type nprop)
        {
            if (nprop == 0 || positions.empty())
            {
                return;
            }
            std::set<pivot_t> seen(cands.begin(), cands.end());
            size_type added = 0;
            size_type attempts = 0;
            size_type max_attempts = nprop * 20 + 20;
            while (added < nprop && attempts < max_attempts)
            {
                ++attempts;
                pivot_t cand(m_d, 0);
                for (auto p : positions)
                {
                    cand[p] = std::uniform_int_distribution<size_type>(0, m_leaf_dim_at_pos[p] - 1)(m_rng);
                }
                if (seen.insert(cand).second)
                {
                    cands.push_back(cand);
                    ++added;
                }
            }
        }

        T eval(const pivot_t &idx) const
        {
            if (m_options.cache)
            {
                auto it = m_cache.find(idx);
                if (it != m_cache.end())
                {
                    return it->second;
                }
                T val = m_f(idx);
                ++m_neval;
                m_cache.emplace(idx, val);
                return val;
            }
            ++m_neval;
            return m_f(idx);
        }

        real_type update_edge(size_type v, size_type nprop)
        {
            auto rows = row_candidates(v);
            auto cols = col_candidates(v);
            enrich(rows, m_subtree_leaves[v], nprop);
            enrich(cols, m_complement_leaves[v], nprop);

            if (m_options.max_superblock_size != 0 && rows.size() * cols.size() > m_options.max_superblock_size)
            {
                RAISE_EXCEPTION("Failed to update tree cross interpolation pivots.  The requested superblock exceeds max_superblock_size.");
            }

            linalg::matrix<T, backend_type> M(rows.size(), cols.size());
            for (size_type a = 0; a < rows.size(); ++a)
            {
                for (size_type b = 0; b < cols.size(); ++b)
                {
                    M(a, b) = eval(combine_at(v, rows[a], cols[b]));
                }
            }

            linalg::prrlu<T> plu;
            typename linalg::prrlu<T>::result res;
            plu(M, res, m_options.tol, m_options.nbond, m_options.search);

            if (res.rank == 0)
            {
                return m_last_edge_error[v];
            }

            std::vector<pivot_t> newI(res.rank), newJ(res.rank);
            for (size_type i = 0; i < res.rank; ++i)
            {
                newI[i] = rows[res.rows[i]];
                newJ[i] = cols[res.cols[i]];
            }
            m_I[v] = std::move(newI);
            m_J[v] = std::move(newJ);

            real_type err = (res.first_pivot > real_type(0.0)) ? res.first_rejected / res.first_pivot : real_type(0.0);
            m_last_edge_error[v] = err;
            return err;
        }

        static void invert_square(const linalg::matrix<T, backend_type> &M, linalg::matrix<T, backend_type> &Minv)
        {
            size_type r = M.shape(0);
            linalg::matrix<T, backend_type> W = M;
            Minv.resize(r, r);
            Minv.fill_zeros();
            for (size_type i = 0; i < r; ++i)
            {
                Minv(i, i) = T(1.0);
            }
            for (size_type k = 0; k < r; ++k)
            {
                size_type piv = k;
                real_type best = std::abs(W(k, k));
                for (size_type i = k + 1; i < r; ++i)
                {
                    real_type val = std::abs(W(i, k));
                    if (val > best)
                    {
                        best = val;
                        piv = i;
                    }
                }
                ASSERT(best > real_type(0.0), "Failed to invert pivot matrix in tree cross interpolation.  The selected pivot submatrix is singular.");
                if (piv != k)
                {
                    for (size_type j = 0; j < r; ++j)
                    {
                        std::swap(W(piv, j), W(k, j));
                        std::swap(Minv(piv, j), Minv(k, j));
                    }
                }
                T pv = W(k, k);
                for (size_type j = 0; j < r; ++j)
                {
                    W(k, j) /= pv;
                    Minv(k, j) /= pv;
                }
                for (size_type i = 0; i < r; ++i)
                {
                    if (i == k)
                    {
                        continue;
                    }
                    T factor = W(i, k);
                    if (factor == T(0.0))
                    {
                        continue;
                    }
                    for (size_type j = 0; j < r; ++j)
                    {
                        W(i, j) -= factor * W(k, j);
                        Minv(i, j) -= factor * Minv(k, j);
                    }
                }
            }
        }

        // Bottom-up contraction of an already-constructed ttn at a fixed multi-index idx.
        T approx_value(const ttn_type &A, const pivot_t &idx) const
        {
            std::vector<std::vector<T>> vecs(m_nnodes);
            for (size_type id : m_postorder)
            {
                auto &nd = A.at(id)();
                if (m_is_leaf[id])
                {
                    size_type lp = m_leaf_index[id];
                    size_type s = idx[lp];
                    size_type r = nd.hrank();
                    std::vector<T> v(r);
                    for (size_type k = 0; k < r; ++k)
                    {
                        v[k] = nd(s, k);
                    }
                    vecs[id] = std::move(v);
                }
                else
                {
                    size_type r = nd.hrank();
                    std::vector<size_type> child_ranks;
                    size_type nrows = 1;
                    for (auto c : m_children[id])
                    {
                        child_ranks.push_back(vecs[c].size());
                        nrows *= vecs[c].size();
                    }
                    std::vector<T> v(r, T(0.0));
                    std::vector<size_type> counters(child_ranks.size(), 0);
                    for (size_type flat = 0; flat < nrows; ++flat)
                    {
                        size_type rem = flat;
                        for (size_type ci = child_ranks.size(); ci-- > 0;)
                        {
                            counters[ci] = rem % child_ranks[ci];
                            rem /= child_ranks[ci];
                        }
                        T w(1.0);
                        for (size_type ci = 0; ci < child_ranks.size(); ++ci)
                        {
                            w *= vecs[m_children[id][ci]][counters[ci]];
                        }
                        for (size_type k = 0; k < r; ++k)
                        {
                            v[k] += w * nd(flat, k);
                        }
                    }
                    vecs[id] = std::move(v);
                }
            }
            return vecs[m_root_id][0];
        }

        tci_options<T> m_options;
        function_type m_f;
        std::mt19937_64 m_rng;
        mutable std::map<pivot_t, T> m_cache;
        mutable size_type m_neval = 0;
        size_type m_nsweeps = 0;
        bool m_converged = false;
        real_type m_last_sweep_error = real_type(0.0);

        ttn_type m_prototype;

        size_type m_nnodes = 0;
        size_type m_d = 0;
        size_type m_root_id = 0;
        std::vector<size_type> m_parent;
        std::vector<std::vector<size_type>> m_children;
        std::vector<bool> m_is_leaf;
        std::vector<size_type> m_leaf_index;
        std::vector<size_type> m_leaf_dim;
        std::vector<size_type> m_leaf_dim_at_pos;
        std::vector<std::vector<size_type>> m_subtree_leaves;
        std::vector<std::vector<size_type>> m_complement_leaves;
        std::vector<size_type> m_postorder;
        std::vector<size_type> m_preorder;

        std::vector<std::vector<pivot_t>> m_I;
        std::vector<std::vector<pivot_t>> m_J;
        std::vector<real_type> m_last_edge_error;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_TREE_CROSS_INTERPOLATION_HPP_
