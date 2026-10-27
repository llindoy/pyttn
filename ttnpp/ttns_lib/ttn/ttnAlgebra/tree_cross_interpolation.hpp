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
#include <linalg/decompositions/lu_decomposition/lu_decomposition.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

namespace ttns
{

    template <typename T>
    struct tci_options
    {
        using real_type = typename linalg::get_real_type<T>::type;

        // Pivot-magnitude tolerance used by prrLU at every edge, relative to the largest |f| seen so far (normalize_error) or to the
        // first pivot of each edge's superblock
        real_type tol = real_type(1e-10);
        bool normalize_error = true;

        // Hard cap on the bond dimension (rank) of any edge.  0 = unlimited
        std::size_t nbond = 0;

        // Number of enrichment+nesting sweeps performed by run().
        std::size_t max_sweeps = 20;

        // Number of uniformly random proposals added to each side of every edge's superblock on each sweep of run()
        std::size_t n_random_pivots = 0;

        // Global error search after each sweep of run(): the number of starting points, the rounds of one-leaf-at-a-time climbing
        // of |f - f~| from each, and the most points inserted as global pivots per sweep
        std::size_t n_global_starts = 4;
        std::size_t global_search_rounds = 2;
        std::size_t max_global_pivots = 4;

        // Spare pivots kept per edge past its accepted rank during the sweeps of run(), offered to the neighbouring superblocks and
        // promoted into the edge's pivots when a neighbour selects one
        std::size_t pool_size = 0;

        // Number of consecutive clean sweeps (every edge error below tol and the global search grows no edge) run() requires to converge
        std::size_t clean_sweeps = 2;

        // Number of additional pure nested sweeps performed by run() after convergence
        std::size_t nesting_sweeps = 2;

        linalg::pivot_strategy search = linalg::pivot_strategy::full;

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
    // per bond via rank-revealing LU (prrLU, ttnpp/linalg/decompositions/maxvol).  Sweeps only recombine the neighbours' pivots, so
    // after each one a global search for large |f - f~| inserts new points as nested pivot pairs at every edge.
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
            m_plu.seed(opts.seed);
            m_cache.clear();
            m_neval = 0;
            m_scale = real_type(0.0);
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

        // Reset every edge's pivots to the single global pivot idx (none if f(idx) = 0)
        void set_initial_pivot(const std::vector<size_type> &idx)
        {
            ASSERT(idx.size() == m_d, "Failed to set initial pivot for tree cross interpolation.  The pivot does not have the correct number of leaf indices.");
            m_I.assign(m_nnodes, std::vector<pivot_t>());
            m_J.assign(m_nnodes, std::vector<pivot_t>());
            m_SI.assign(m_nnodes, std::vector<pivot_t>());
            m_SJ.assign(m_nnodes, std::vector<pivot_t>());
            insert_global_pivot(idx);
        }

        // Insert the full multi-index x as a global pivot: at every non-root edge v add the pair (x|sub(v), x|comp(v)) when the edge
        // residual there exceeds tol*scale.  Where one half is already a pivot the new half is paired with the nested candidate of
        // largest residual.  Returns the number of edges whose rank grew.
        size_type insert_global_pivot(const pivot_t &x)
        {
            ASSERT(x.size() == m_d, "Failed to insert global pivot for tree cross interpolation.  The pivot does not have the correct number of leaf indices.");
            eval(x);
            real_type thresh = m_options.tol * m_scale;
            size_type grown = 0;
            std::vector<size_type> row_new, col_new;
            for (size_type v = 0; v < m_nnodes; ++v)
            {
                if (v == m_root_id || (m_options.nbond != 0 && m_I[v].size() >= m_options.nbond))
                {
                    continue;
                }
                pivot_t xs = restrict(x, m_subtree_leaves[v]), xc = restrict(x, m_complement_leaves[v]);
                bool hasI = contains(m_I[v], xs), hasJ = contains(m_J[v], xc);
                if (hasI && hasJ)
                {
                    continue;
                }
                if (hasI)
                {
                    col_new.push_back(v);
                }
                else if (hasJ)
                {
                    row_new.push_back(v);
                }
                else
                {
                    if (std::abs(edge_residual(v, xs, xc)) > thresh)
                    {
                        m_I[v].push_back(xs);
                        m_J[v].push_back(xc);
                        ++grown;
                    }
                }
            }
            // the partners are chosen after every both-new pair is in place so the candidates include them
            for (size_type v : col_new)
            {
                grown += add_partner(v, restrict(x, m_complement_leaves[v]), false, thresh);
            }
            for (size_type v : row_new)
            {
                grown += add_partner(v, restrict(x, m_subtree_leaves[v]), true, thresh);
            }
            return grown;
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

        // Run to convergence (up to maximum number of sweeps): clean_sweeps consecutive sweeps whose edge errors are below tol and
        // whose global search grows no edge
        bool run()
        {
            m_converged = false;
            m_use_spares = m_options.pool_size > 0;
            size_type nclean = 0;
            for (size_type s = 0; s < m_options.max_sweeps; ++s)
            {
                real_type err = step(m_options.n_random_pivots);
                size_type grown = global_search();
                nclean = (err < m_options.tol && grown == 0) ? nclean + 1 : 0;
                if (nclean >= std::max<size_type>(m_options.clean_sweeps, 1))
                {
                    m_converged = true;
                    break;
                }
            }
            m_use_spares = false;
            m_SI.assign(m_nnodes, std::vector<pivot_t>());
            m_SJ.assign(m_nnodes, std::vector<pivot_t>());
            for (size_type s = 0; s < m_options.nesting_sweeps; ++s)
            {
                step(0);
            }
            return m_converged;
        }

        // TCI2-style search for large interpolation errors: from n_global_starts points (random, or an existing pivot with one leaf
        // index perturbed) climb |f - f~| one leaf index at a time, then insert up to max_global_pivots of the endpoints whose error
        // exceeds tol*scale.  Returns the number of edges whose rank grew.
        size_type global_search()
        {
            if (m_options.n_global_starts == 0)
            {
                return 0;
            }
            ttn_type A = construct();
            std::vector<std::pair<real_type, pivot_t>> found;
            for (size_type s = 0; s < m_options.n_global_starts; ++s)
            {
                pivot_t x = start_point(s % 2 == 1);
                real_type err = std::abs(eval(x) - approx_value(A, x));
                for (size_type round = 0; round < m_options.global_search_rounds; ++round)
                {
                    bool moved = false;
                    for (size_type p = 0; p < m_d; ++p)
                    {
                        size_type start = x[p], best = x[p];
                        for (size_type q = 0; q < m_leaf_dim_at_pos[p]; ++q)
                        {
                            x[p] = q;
                            real_type e = std::abs(eval(x) - approx_value(A, x));
                            if (e > err)
                            {
                                err = e;
                                best = q;
                            }
                        }
                        moved = moved || (best != start);
                        x[p] = best;
                    }
                    if (!moved)
                    {
                        break;
                    }
                }
                if (err > m_options.tol * m_scale)
                {
                    found.emplace_back(err, x);
                }
            }
            std::sort(found.begin(), found.end(), [](const auto &a, const auto &b)
                      { return a.first > b.first; });
            size_type grown = 0, ninserted = 0;
            std::set<pivot_t> seen;
            for (auto &fx : found)
            {
                if (ninserted < m_options.max_global_pivots && seen.insert(fx.second).second)
                {
                    grown += insert_global_pivot(fx.second);
                    ++ninserted;
                }
            }
            return grown;
        }

        // Assemble the current pivot sets into an interpolating ttn into A
        void construct(ttn_type &A) const
        {
            for (size_type id = 0; id < m_nnodes; ++id)
            {
                if (id != m_root_id && m_I[id].empty())
                {
                    construct_zero(A);
                    return;
                }
            }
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
                linalg::matrix<T, backend_type> P(rows.size(), cols.size());
                for (size_type a = 0; a < rows.size(); ++a)
                {
                    for (size_type b = 0; b < cols.size(); ++b)
                    {
                        P(a, b) = eval(combine_at(id, rows[a], cols[b]));
                    }
                }

                // core = P Ahat^{-1}, with Ahat = f(I, J) the pivot matrix of this edge
                if (id != m_root_id)
                {
                    linalg::matrix<T, backend_type> Ahat(rank, rank);
                    for (size_type i = 0; i < rank; ++i)
                    {
                        for (size_type j = 0; j < rank; ++j)
                        {
                            Ahat(i, j) = eval(combine_at(id, m_I[id][i], m_J[id][j]));
                        }
                    }
                    linalg::lu_decomposition<linalg::matrix<T, backend_type>> lu;
                    linalg::vector<typename linalg::traits<backend_type>::int_type, backend_type> ipiv;
                    lu(Ahat, ipiv);
                    lu.solve(Ahat, ipiv, P);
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
                node_data.as_matrix() = P;
            }
        }

        // The rank-1 zero ttn, returned when some edge has no pivots (f vanishes on every candidate)
        void construct_zero(ttn_type &A) const
        {
            for (size_type id = 0; id < m_nnodes; ++id)
            {
                std::vector<size_type> mode_dims(m_is_leaf[id] ? 1 : m_children[id].size(), 1);
                if (m_is_leaf[id])
                {
                    mode_dims[0] = m_leaf_dim[id];
                }
                auto &node_data = A.at(id)();
                node_data.resize(1, mode_dims);
                node_data.as_matrix().fill_zeros();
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

        // The row (subtree) or column pivots of edge c, followed by its spares if requested
        std::vector<pivot_t> with_spares(size_type c, bool is_row, bool spares) const
        {
            std::vector<pivot_t> out = is_row ? m_I[c] : m_J[c];
            if (spares)
            {
                const auto &S = is_row ? m_SI[c] : m_SJ[c];
                out.insert(out.end(), S.begin(), S.end());
            }
            return out;
        }

        //candidate subtree-side pivots at edge (v,parent(v)).
        std::vector<pivot_t> row_candidates(size_type v, bool spares = false) const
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
                const auto Ic = with_spares(c, true, spares);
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
        std::vector<pivot_t> col_candidates(size_type v, bool spares = false) const
        {
            size_type p = m_parent[v];
            std::vector<pivot_t> cols;
            if (p == m_root_id)
            {
                cols.assign(1, pivot_t(m_d, 0));
            }
            else
            {
                cols = with_spares(p, false, spares);
            }

            for (size_type u : m_children[p])
            {
                if (u == v)
                {
                    continue;
                }
                const auto Iu = with_spares(u, true, spares);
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
            }
            T val = m_f(idx);
            ++m_neval;
            m_scale = std::max(m_scale, static_cast<real_type>(std::abs(val)));
            if (m_options.cache)
            {
                m_cache.emplace(idx, val);
            }
            return val;
        }

        // A uniformly random multi-index, or an existing pivot with one leaf index redrawn
        pivot_t start_point(bool perturb)
        {
            pivot_t x(m_d);
            std::vector<size_type> edges;
            for (size_type v = 0; v < m_nnodes; ++v)
            {
                if (v != m_root_id && !m_I[v].empty())
                {
                    edges.push_back(v);
                }
            }
            if (perturb && !edges.empty())
            {
                size_type v = edges[std::uniform_int_distribution<size_type>(0, edges.size() - 1)(m_rng)];
                size_type k = std::uniform_int_distribution<size_type>(0, m_I[v].size() - 1)(m_rng);
                x = combine_at(v, m_I[v][k], m_J[v][k]);
                size_type p = std::uniform_int_distribution<size_type>(0, m_d - 1)(m_rng);
                x[p] = std::uniform_int_distribution<size_type>(0, m_leaf_dim_at_pos[p] - 1)(m_rng);
                return x;
            }
            for (size_type p = 0; p < m_d; ++p)
            {
                x[p] = std::uniform_int_distribution<size_type>(0, m_leaf_dim_at_pos[p] - 1)(m_rng);
            }
            return x;
        }

        static bool contains(const std::vector<pivot_t> &set, const pivot_t &x)
        {
            return std::find(set.begin(), set.end(), x) != set.end();
        }

        // LU factors of the pivot matrix A = f(I_v, J_v) of edge v, whose cross interpolation is f~(i, j) = f(i, J_v) A^{-1} f(I_v, j)
        struct edge_factors
        {
            linalg::matrix<T, backend_type> A;
            linalg::vector<typename linalg::traits<backend_type>::int_type, backend_type> ipiv;
            linalg::lu_decomposition<linalg::matrix<T, backend_type>> lu;
        };

        void factor_edge(size_type v, edge_factors &e) const
        {
            size_type r = m_I[v].size();
            e.A.resize(r, r);
            for (size_type i = 0; i < r; ++i)
            {
                for (size_type j = 0; j < r; ++j)
                {
                    e.A(i, j) = eval(combine_at(v, m_I[v][i], m_J[v][j]));
                }
            }
            if (r > 0)
            {
                e.lu(e.A, e.ipiv);
            }
        }

        // For a row x: w = f(x, J_v) A^{-1}, so that f~(x, j) = w f(I_v, j).  For a column x: c = A^{-1} f(I_v, x), so that f~(i, x) = f(i, J_v) c.
        std::vector<T> edge_coeffs(size_type v, edge_factors &e, const pivot_t &x, bool is_row) const
        {
            size_type r = m_I[v].size();
            linalg::matrix<T, backend_type> b(1, r);
            for (size_type k = 0; k < r; ++k)
            {
                b(0, k) = is_row ? eval(combine_at(v, x, m_J[v][k])) : eval(combine_at(v, m_I[v][k], x));
            }
            if (r > 0)
            {
                e.lu.solve(e.A, e.ipiv, b, is_row ? 'N' : 'T');
            }
            std::vector<T> c(r);
            for (size_type k = 0; k < r; ++k)
            {
                c[k] = b(0, k);
            }
            return c;
        }

        // Residual f - f~ of edge v at (row xs, column xc)
        T edge_residual(size_type v, const pivot_t &xs, const pivot_t &xc) const
        {
            edge_factors e;
            factor_edge(v, e);
            auto c = edge_coeffs(v, e, xc, false);
            T res = eval(combine_at(v, xs, xc));
            for (size_type k = 0; k < c.size(); ++k)
            {
                res -= eval(combine_at(v, xs, m_J[v][k])) * c[k];
            }
            return res;
        }

        // Add the new row (is_row) or column xnew to edge v, paired with the nested candidate on the other side of largest residual
        size_type add_partner(size_type v, const pivot_t &xnew, bool is_row, real_type thresh)
        {
            edge_factors e;
            factor_edge(v, e);
            auto c = edge_coeffs(v, e, xnew, is_row);
            auto &other = is_row ? m_J[v] : m_I[v];
            auto cands = is_row ? col_candidates(v) : row_candidates(v);
            real_type best = thresh;
            size_type pick = cands.size();
            for (size_type a = 0; a < cands.size(); ++a)
            {
                if (contains(other, cands[a]))
                {
                    continue;
                }
                T res = is_row ? eval(combine_at(v, xnew, cands[a])) : eval(combine_at(v, cands[a], xnew));
                for (size_type k = 0; k < c.size(); ++k)
                {
                    res -= c[k] * (is_row ? eval(combine_at(v, m_I[v][k], cands[a])) : eval(combine_at(v, cands[a], m_J[v][k])));
                }
                if (std::abs(res) > best)
                {
                    best = std::abs(res);
                    pick = a;
                }
            }
            if (pick == cands.size())
            {
                return 0;
            }
            (is_row ? m_I[v] : m_J[v]).push_back(xnew);
            other.push_back(cands[pick]);
            return 1;
        }

        real_type update_edge(size_type v, size_type nprop)
        {
            auto rows = row_candidates(v, m_use_spares);
            auto cols = col_candidates(v, m_use_spares);
            enrich(rows, m_subtree_leaves[v], nprop);
            enrich(cols, m_complement_leaves[v], nprop);

            if (m_options.max_superblock_size != 0 && rows.size() * cols.size() > m_options.max_superblock_size)
            {
                RAISE_EXCEPTION("Failed to update tree cross interpolation pivots.  The requested superblock exceeds max_superblock_size.");
            }

            if (rows.empty() || cols.empty())
            {
                m_I[v].clear();
                m_J[v].clear();
                m_SI[v].clear();
                m_SJ[v].clear();
                m_last_edge_error[v] = real_type(0.0);
                return real_type(0.0);
            }

            linalg::matrix<T, backend_type> M(rows.size(), cols.size());
            for (size_type a = 0; a < rows.size(); ++a)
            {
                for (size_type b = 0; b < cols.size(); ++b)
                {
                    M(a, b) = eval(combine_at(v, rows[a], cols[b]));
                }
            }

            real_type scale = m_options.normalize_error ? m_scale : real_type(0.0);
            typename linalg::prrlu<T>::result res;
            m_plu(M, res, m_options.tol, m_options.nbond, m_options.search, scale, m_use_spares ? m_options.pool_size : 0);

            m_I[v].clear();
            m_J[v].clear();
            m_SI[v].clear();
            m_SJ[v].clear();
            for (size_type i = 0; i < res.rows.size(); ++i)
            {
                (i < res.rank ? m_I[v] : m_SI[v]).push_back(rows[res.rows[i]]);
                (i < res.rank ? m_J[v] : m_SJ[v]).push_back(cols[res.cols[i]]);
            }
            // pivots built from a neighbour's spares promote those spares into the neighbour's pivots
            for (size_type i = 0; m_use_spares && i < res.rank; ++i)
            {
                pivot_t row = m_I[v][i], col = m_J[v][i];
                nest_row(v, row);
                nest_col(v, col);
            }

            real_type ref = (scale > real_type(0.0)) ? scale : res.first_pivot;
            real_type err = (ref > real_type(0.0)) ? res.first_rejected / ref : real_type(0.0);
            m_last_edge_error[v] = err;
            return err;
        }

        // Make the children of v hold the parts of its row x, promoting their spares where needed
        void nest_row(size_type v, const pivot_t &x)
        {
            for (size_type c : m_children[v])
            {
                promote(c, restrict(x, m_subtree_leaves[c]), true);
            }
        }

        // Make the parent and siblings of v hold the parts of its column x, promoting their spares where needed
        void nest_col(size_type v, const pivot_t &x)
        {
            size_type p = m_parent[v];
            if (p != m_root_id)
            {
                promote(p, restrict(x, m_complement_leaves[p]), false);
            }
            for (size_type u : m_children[p])
            {
                if (u != v)
                {
                    promote(u, restrict(x, m_subtree_leaves[u]), true);
                }
            }
        }

        // If x is a spare row (is_row) or column of edge c, move that spare pair into c's pivots and nest it in turn.  Each call
        // consumes a spare, so the recursion terminates.
        void promote(size_type c, const pivot_t &x, bool is_row)
        {
            auto &S = is_row ? m_SI[c] : m_SJ[c];
            auto it = std::find(S.begin(), S.end(), x);
            if (it == S.end() || contains(is_row ? m_I[c] : m_J[c], x) || (m_options.nbond != 0 && m_I[c].size() >= m_options.nbond))
            {
                return;
            }
            size_type k = it - S.begin();
            pivot_t row = m_SI[c][k], col = m_SJ[c][k];
            m_SI[c].erase(m_SI[c].begin() + k);
            m_SJ[c].erase(m_SJ[c].begin() + k);
            m_I[c].push_back(row);
            m_J[c].push_back(col);
            nest_row(c, row);
            nest_col(c, col);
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
        struct pivot_hash
        {
            std::size_t operator()(const pivot_t &p) const
            {
                std::size_t h = p.size();
                for (auto v : p)
                {
                    h ^= std::hash<size_type>()(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                }
                return h;
            }
        };

        linalg::prrlu<T> m_plu;
        mutable std::unordered_map<pivot_t, T, pivot_hash> m_cache;
        mutable size_type m_neval = 0;
        mutable real_type m_scale = real_type(0.0);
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
        std::vector<std::vector<pivot_t>> m_SI;
        std::vector<std::vector<pivot_t>> m_SJ;
        bool m_use_spares = false;
        std::vector<real_type> m_last_edge_error;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTNALGEBRA_TREE_CROSS_INTERPOLATION_HPP_
