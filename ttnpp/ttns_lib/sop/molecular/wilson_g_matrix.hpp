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

#ifndef PYTTN_TTNS_LIB_SOP_MOLECULAR_WILSON_G_MATRIX_HPP_
#define PYTTN_TTNS_LIB_SOP_MOLECULAR_WILSON_G_MATRIX_HPP_

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "zmatrix.hpp"

namespace ttns
{
    namespace molecular
    {

        // Grid-index oracle for the contravariant Wilson G matrix of a z-matrix, G = B M^-1 B^T,
        // built directly from the B matrix and never inverted - not the covariant metric, and no
        // matrix inverse lives here. Maps a grid multi-index straight to an element (index -> q ->
        // x(q) -> s-vectors -> G_ij) entirely in C++, and hands out std::function objects of the
        // callback type tree_cross_interpolation expects; every functor shares one memo of evaluated
        // geometries and s-vectors.
        //
        // Handle semantics: copies share the underlying z-matrix, grids and memo, so a functor stays
        // valid as long as any copy of the oracle (or the functor itself) survives. Not thread safe -
        // the memo is mutated on evaluation.
        template <typename T>
        class wilson_g_matrix
        {
        public:
            using size_type = std::size_t;
            using index_type = std::vector<size_type>;
            using zmatrix_type = zmatrix<T>;

        protected:
            // The cartesian geometry, plus the packed Wilson s-vectors of every coordinate (12
            // entries per coordinate, of which the first 3*nsupport are used).
            struct point_data
            {
                std::vector<T> x;
                std::vector<T> grad;
            };

            struct state
            {
                zmatrix_type z;
                std::vector<std::vector<T>> grids;
                std::vector<size_type> leaf_to_coordinate;
                std::map<index_type, point_data> memo;
                size_type memo_capacity = 1048576;
                size_type nevaluations = 0;
                size_type nrequests = 0;
                bool use_memo = true;
                std::vector<T> qbuf;
                point_data scratch;
            };

        public:
            wilson_g_matrix() : m_state(std::make_shared<state>()) {}

            wilson_g_matrix(const zmatrix_type &z, const std::vector<std::vector<T>> &grids)
                : m_state(std::make_shared<state>())
            {
                ASSERT(grids.size() == z.ncoordinates(), "Failed to construct molecular G matrix oracle.  One grid must be supplied per internal coordinate.");
                for (size_type i = 0; i < grids.size(); ++i)
                {
                    ASSERT(grids[i].size() > 0, "Failed to construct molecular G matrix oracle.  Every grid must contain at least one point.");
                }
                m_state->z = z;
                m_state->grids = grids;
                m_state->qbuf.resize(z.ncoordinates());
                m_state->leaf_to_coordinate.resize(z.ncoordinates());
                for (size_type i = 0; i < z.ncoordinates(); ++i)
                {
                    m_state->leaf_to_coordinate[i] = i;
                }
            }

            const zmatrix_type &zmat() const { return m_state->z; }
            size_type ncoordinates() const { return m_state->z.ncoordinates(); }
            size_type natoms() const { return m_state->z.natoms(); }
            const std::vector<std::vector<T>> &grids() const { return m_state->grids; }
            const std::vector<T> &grid(size_type i) const
            {
                ASSERT(i < m_state->grids.size(), "Failed to access oracle grid.  Index out of bounds.");
                return m_state->grids[i];
            }

            // Permutation taking a tree_cross_interpolation leaf index to the internal coordinate it
            // carries. Defaults to the identity, which a topology built directly over the z-matrix's
            // coordinate ordering requires.
            void set_leaf_order(const std::vector<size_type> &leaf_to_coordinate)
            {
                ASSERT(leaf_to_coordinate.size() == ncoordinates(), "Failed to set oracle leaf order.  One coordinate index must be supplied per leaf.");
                std::vector<bool> seen(ncoordinates(), false);
                for (size_type l : leaf_to_coordinate)
                {
                    ASSERT(l < ncoordinates(), "Failed to set oracle leaf order.  Coordinate index out of bounds.");
                    ASSERT(!seen[l], "Failed to set oracle leaf order.  The leaf order must be a permutation of the coordinates.");
                    seen[l] = true;
                }
                m_state->leaf_to_coordinate = leaf_to_coordinate;
                m_state->memo.clear();
            }

            const std::vector<size_type> &leaf_order() const { return m_state->leaf_to_coordinate; }

            void set_memo_capacity(size_type n) { m_state->memo_capacity = n; }
            size_type memo_capacity() const { return m_state->memo_capacity; }
            void set_use_memo(bool b)
            {
                m_state->use_memo = b;
                if (!b)
                {
                    m_state->memo.clear();
                }
            }
            bool use_memo() const { return m_state->use_memo; }
            void clear_memo() { m_state->memo.clear(); }
            size_type memo_size() const { return m_state->memo.size(); }

            // Distinct geometries actually embedded, and oracle element requests served - their
            // ratio is the saving the shared memo delivers.
            size_type ngeometry_evaluations() const { return m_state->nevaluations; }
            size_type nrequests() const { return m_state->nrequests; }
            void reset_counters()
            {
                m_state->nevaluations = 0;
                m_state->nrequests = 0;
            }

            // Maps a tree_cross_interpolation leaf multi-index to the internal coordinate vector.
            void coordinates_at(const index_type &idx, T *q) const
            {
                const state &s = *m_state;
                ASSERT(idx.size() == s.leaf_to_coordinate.size(), "Failed to evaluate molecular oracle.  The multi-index does not have one entry per coordinate.");
                for (size_type l = 0; l < idx.size(); ++l)
                {
                    size_type i = s.leaf_to_coordinate[l];
                    ASSERT(idx[l] < s.grids[i].size(), "Failed to evaluate molecular oracle.  Grid index out of bounds.");
                    q[i] = s.grids[i][idx[l]];
                }
            }

            std::vector<T> coordinates_at(const index_type &idx) const
            {
                std::vector<T> q(ncoordinates());
                coordinates_at(idx, q.data());
                return q;
            }

            // The metric element G_ij at a grid multi-index.
            T metric_element_at(size_type i, size_type j, const index_type &idx) const
            {
                const state &s = *m_state;
                ASSERT(i < s.z.ncoordinates() && j < s.z.ncoordinates(), "Failed to evaluate molecular oracle.  Coordinate index out of bounds.");
                ++m_state->nrequests;
                if (s.z.structurally_zero(i, j))
                {
                    return T(0);
                }
                const point_data &p = point(idx);
                return s.z.metric_element_from_gradients(i, p.grad.data() + 12 * i, j, p.grad.data() + 12 * j);
            }

            // Omega_i at a grid multi-index. Omega is local, so this never embeds a geometry.
            T omega_at(size_type i, const index_type &idx) const
            {
                ++m_state->nrequests;
                state &s = *m_state;
                coordinates_at(idx, s.qbuf.data());
                return s.z.omega(i, s.qbuf.data());
            }

            // The cartesian geometry at a grid multi-index.
            const std::vector<T> &geometry_at(const index_type &idx) const { return point(idx).x; }

            // A tree_cross_interpolation callback evaluating G_ij, converted to the interpolation
            // value type U (typically std::complex<T>). Holds a copy of this handle, keeping the
            // z-matrix, grids and shared memo alive.
            template <typename U>
            std::function<U(const index_type &)> metric_function(size_type i, size_type j) const
            {
                ASSERT(i < ncoordinates() && j < ncoordinates(), "Failed to build molecular oracle function.  Coordinate index out of bounds.");
                wilson_g_matrix self(*this);
                return [self, i, j](const index_type &idx) -> U
                { return static_cast<U>(self.metric_element_at(i, j, idx)); };
            }

            // A tree_cross_interpolation callback evaluating Omega_i.
            template <typename U>
            std::function<U(const index_type &)> omega_function(size_type i) const
            {
                ASSERT(i < ncoordinates(), "Failed to build molecular oracle function.  Coordinate index out of bounds.");
                wilson_g_matrix self(*this);
                return [self, i](const index_type &idx) -> U
                { return static_cast<U>(self.omega_at(i, idx)); };
            }

        protected:
            // Evaluated geometry and s-vectors at a multi-index, embedding it only if not memoised.
            const point_data &point(const index_type &idx) const
            {
                state &s = *m_state;
                if (s.use_memo)
                {
                    auto it = s.memo.find(idx);
                    if (it != s.memo.end())
                    {
                        return it->second;
                    }
                    if (s.memo.size() >= s.memo_capacity)
                    {
                        s.memo.clear();
                    }
                    auto res = s.memo.emplace(idx, point_data());
                    evaluate_point(idx, res.first->second);
                    return res.first->second;
                }
                evaluate_point(idx, s.scratch);
                return s.scratch;
            }

            void evaluate_point(const index_type &idx, point_data &p) const
            {
                state &s = *m_state;
                size_type nc = s.z.ncoordinates();
                coordinates_at(idx, s.qbuf.data());
                p.x.resize(3 * s.z.natoms());
                p.grad.resize(12 * nc);
                s.z.embed(s.qbuf.data(), p.x.data());
                for (size_type i = 0; i < nc; ++i)
                {
                    s.z.coordinate(i).gradient(p.x.data(), p.grad.data() + 12 * i);
                }
                ++s.nevaluations;
            }

        protected:
            std::shared_ptr<state> m_state;
        };

    } // namespace molecular
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_MOLECULAR_WILSON_G_MATRIX_HPP_
