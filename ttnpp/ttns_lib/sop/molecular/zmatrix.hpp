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

#ifndef PYTTN_TTNS_LIB_SOP_MOLECULAR_ZMATRIX_HPP_
#define PYTTN_TTNS_LIB_SOP_MOLECULAR_ZMATRIX_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "internal_coordinates.hpp"

namespace ttns
{
    namespace molecular
    {

        // A z-matrix: a sequential internal-coordinate description of a molecular geometry, plus the
        // cartesian embedding it defines, the Wilson B matrix and kinetic-energy metric
        //
        //      G_ij(q) = sum_a  s_i^a . s_j^a / m_a
        //
        // and the analytic logarithmic derivative of its volume element.
        //
        // Atom 0 sits at the origin, atom 1 on the +z axis, atom 2 in the xz half plane with x >= 0,
        // and every later atom k is placed from a bond partner a, an angle partner b and a dihedral
        // partner c (all with index < k) by the standard natural-extension-reference-frame
        // construction. References need not be sequential - star-shaped referencing is supported.
        //
        // The coordinate vector q is ordered exactly as the atoms are added,
        //
        //      [r_1, r_2, theta_2, r_3, theta_3, tau_3, ...],
        //
        // with each bend independently parametrised by theta or by u = cos(theta) - see
        // bend_variable. add_linear_bend() appends a further, auxiliary coordinate on top of an
        // already-placed set of atoms: it is not part of the placement chain, so it does not change
        // natoms() and is simply ignored by embed().
        template <typename T>
        class zmatrix
        {
        public:
            using size_type = std::size_t;
            using coordinate_type = internal_coordinate<T>;

            // The reference atoms and bend parametrisation used to place one atom.
            struct entry
            {
                size_type a = 0;
                size_type b = 0;
                size_type c = 0;
                bend_variable var = bend_variable::theta;
            };

        public:
            zmatrix() {}

            // First atom of the molecule, placed at the origin.
            void add_atom(T mass)
            {
                ASSERT(m_mass.empty(), "Failed to add atom to z-matrix.  Only the first atom may be added without reference atoms.");
                validate_mass(mass);
                m_mass.push_back(mass);
                m_entries.push_back(entry());
                m_coffset.push_back(0);
            }

            // Second atom, placed a distance r along +z from its bond partner a.
            void add_atom(T mass, size_type a)
            {
                ASSERT(m_mass.size() == 1, "Failed to add atom to z-matrix.  Only the second atom is placed from a single reference atom.");
                ASSERT(a == 0, "Failed to add atom to z-matrix.  The second atom must be bonded to the first.");
                validate_mass(mass);
                size_type k = m_mass.size();
                entry e;
                e.a = a;
                m_mass.push_back(mass);
                m_entries.push_back(e);
                m_coffset.push_back(m_coords.size());
                m_coords.push_back(coordinate_type::make_bond(k, a));
                m_placed.push_back(k);
            }

            // Third atom, placed in the xz half plane from a bond partner a and an angle partner b.
            void add_atom(T mass, size_type a, size_type b, bend_variable var = bend_variable::theta)
            {
                ASSERT(m_mass.size() == 2, "Failed to add atom to z-matrix.  Only the third atom is placed from two reference atoms.");
                ASSERT(a < 2 && b < 2 && a != b, "Failed to add atom to z-matrix.  The third atom's two reference atoms must be the first two atoms.");
                validate_mass(mass);
                size_type k = m_mass.size();
                entry e;
                e.a = a;
                e.b = b;
                e.var = var;
                m_mass.push_back(mass);
                m_entries.push_back(e);
                m_coffset.push_back(m_coords.size());
                m_coords.push_back(coordinate_type::make_bond(k, a));
                m_coords.push_back(coordinate_type::make_bend(k, a, b, var));
                m_placed.push_back(k);
                m_placed.push_back(k);
            }

            // General atom, placed from a bond partner a, an angle partner b and a dihedral partner c.
            void add_atom(T mass, size_type a, size_type b, size_type c, bend_variable var = bend_variable::theta)
            {
                ASSERT(m_mass.size() >= 3, "Failed to add atom to z-matrix.  Three reference atoms may only be used from the fourth atom onwards.");
                size_type k = m_mass.size();
                ASSERT(a < k && b < k && c < k, "Failed to add atom to z-matrix.  Every reference atom must already have been placed.");
                ASSERT(a != b && a != c && b != c, "Failed to add atom to z-matrix.  The three reference atoms must be distinct.");
                validate_mass(mass);
                entry e;
                e.a = a;
                e.b = b;
                e.c = c;
                e.var = var;
                m_mass.push_back(mass);
                m_entries.push_back(e);
                m_coffset.push_back(m_coords.size());
                m_coords.push_back(coordinate_type::make_bond(k, a));
                m_coords.push_back(coordinate_type::make_bend(k, a, b, var));
                m_coords.push_back(coordinate_type::make_torsion(k, a, b, c));
                m_placed.push_back(k);
                m_placed.push_back(k);
                m_placed.push_back(k);
            }

            // Appends a linear-bend coordinate on three already-placed atoms i, j (vertex), k. Unlike
            // add_atom(), this places no new atom: it is a redundant coordinate, a function of the
            // geometry the placement chain already defines, and embed() ignores its q entry.
            void add_linear_bend(size_type i, size_type j, size_type k, const std::array<T, 3> &direction)
            {
                ASSERT(i < natoms() && j < natoms() && k < natoms(), "Failed to add linear bend coordinate to z-matrix.  Every atom of a linear bend must already have been placed.");
                m_coords.push_back(coordinate_type::make_linear_bend(i, j, k, direction));
            }

            void clear()
            {
                m_mass.clear();
                m_entries.clear();
                m_coffset.clear();
                m_coords.clear();
                m_placed.clear();
            }

            size_type natoms() const { return m_mass.size(); }
            size_type ncoordinates() const { return m_coords.size(); }
            const std::vector<T> &masses() const { return m_mass; }
            T mass(size_type a) const
            {
                ASSERT(a < m_mass.size(), "Failed to access z-matrix mass.  Index out of bounds.");
                return m_mass[a];
            }
            const std::vector<coordinate_type> &coordinates() const { return m_coords; }
            const coordinate_type &coordinate(size_type i) const
            {
                ASSERT(i < m_coords.size(), "Failed to access z-matrix coordinate.  Index out of bounds.");
                return m_coords[i];
            }
            // The atom whose placement coordinate i defines; out of bounds for a coordinate (e.g. a
            // linear bend) that does not place an atom.
            size_type placed_atom(size_type i) const
            {
                ASSERT(i < m_placed.size(), "Failed to access z-matrix coordinate.  Index out of bounds.");
                return m_placed[i];
            }
            const entry &reference(size_type k) const
            {
                ASSERT(k < m_entries.size(), "Failed to access z-matrix reference atoms.  Index out of bounds.");
                return m_entries[k];
            }

            // Cartesian geometry defined by the internal coordinates q; x holds 3*natoms() entries in
            // row major (atom, component) order. Any trailing linear-bend entries of q are ignored.
            void embed(const T *q, T *x) const
            {
                ASSERT(natoms() > 0, "Failed to embed z-matrix.  The z-matrix is empty.");
                x[0] = T(0);
                x[1] = T(0);
                x[2] = T(0);
                if (natoms() < 2)
                {
                    return;
                }

                // atom 1 sits on the +z axis
                x[3] = T(0);
                x[4] = T(0);
                x[5] = q[0];
                ASSERT(q[0] > T(0), "Failed to embed z-matrix.  Bond lengths must be strictly positive.");
                if (natoms() < 3)
                {
                    return;
                }

                // atom 2 sits in the xz half plane
                {
                    const entry &e = m_entries[2];
                    T r = q[m_coffset[2]];
                    ASSERT(r > T(0), "Failed to embed z-matrix.  Bond lengths must be strictly positive.");
                    T ct, st;
                    bend_sin_cos(e.var, q[m_coffset[2] + 1], ct, st);

                    const T *xa = x + 3 * e.a;
                    T d[3], e1[3];
                    detail::sub3(x + 3 * e.b, xa, d);
                    detail::scale3(T(1) / detail::norm3(d), d, e1);
                    x[6] = xa[0] + r * st;
                    x[7] = xa[1];
                    x[8] = xa[2] + r * ct * e1[2];
                }

                for (size_type k = 3; k < natoms(); ++k)
                {
                    const entry &e = m_entries[k];
                    size_type o = m_coffset[k];
                    T r = q[o];
                    ASSERT(r > T(0), "Failed to embed z-matrix.  Bond lengths must be strictly positive.");
                    T ct, st;
                    bend_sin_cos(e.var, q[o + 1], ct, st);
                    T tau = q[o + 2];
                    place_atom(x + 3 * e.a, x + 3 * e.b, x + 3 * e.c, r, ct, st, tau, x + 3 * k);
                }
            }

            // The inverse of embed(): recovers the internal coordinates of a cartesian geometry.
            void internals(const T *x, T *q) const
            {
                for (size_type i = 0; i < m_coords.size(); ++i)
                {
                    q[i] = m_coords[i].value(x);
                }
            }

            // The Wilson B matrix at x, of shape (ncoordinates(), 3*natoms()); dense in storage but
            // structurally sparse, since only a coordinate's own support atoms are nonzero.
            void b_matrix(const T *x, T *B) const
            {
                size_type nc = ncoordinates();
                size_type nx = 3 * natoms();
                std::fill(B, B + nc * nx, T(0));
                T g[12];
                for (size_type i = 0; i < nc; ++i)
                {
                    const coordinate_type &ci = m_coords[i];
                    ci.gradient(x, g);
                    for (size_type n = 0; n < ci.nsupport(); ++n)
                    {
                        T *row = B + i * nx + 3 * ci.atom(n);
                        row[0] = g[3 * n];
                        row[1] = g[3 * n + 1];
                        row[2] = g[3 * n + 2];
                    }
                }
            }

            // Whether G_ij vanishes identically by structure - i.e. coordinates i and j share no atom.
            bool structurally_zero(size_type i, size_type j) const
            {
                ASSERT(i < m_coords.size() && j < m_coords.size(), "Failed to query metric sparsity.  Coordinate index out of bounds.");
                return m_coords[i].disjoint(m_coords[j]);
            }

            // The (i,j) coordinate pairs, i <= j, for which G_ij is not structurally zero.
            std::vector<std::pair<size_type, size_type>> nonzero_elements() const
            {
                std::vector<std::pair<size_type, size_type>> res;
                for (size_type i = 0; i < m_coords.size(); ++i)
                {
                    for (size_type j = i; j < m_coords.size(); ++j)
                    {
                        if (!structurally_zero(i, j))
                        {
                            res.push_back(std::make_pair(i, j));
                        }
                    }
                }
                return res;
            }

            // A single element of the kinetic-energy metric at x, summed over the atoms shared by
            // the two coordinates alone.
            T metric_element(size_type i, size_type j, const T *x) const
            {
                ASSERT(i < m_coords.size() && j < m_coords.size(), "Failed to evaluate metric element.  Coordinate index out of bounds.");
                T gi[12], gj[12];
                m_coords[i].gradient(x, gi);
                m_coords[j].gradient(x, gj);
                return contract(m_coords[i], gi, m_coords[j], gj);
            }

            // As above, from s-vectors already evaluated (by internal_coordinate::gradient()) at a
            // common geometry.
            T metric_element_from_gradients(size_type i, const T *gi, size_type j, const T *gj) const
            {
                ASSERT(i < m_coords.size() && j < m_coords.size(), "Failed to evaluate metric element.  Coordinate index out of bounds.");
                return contract(m_coords[i], gi, m_coords[j], gj);
            }

            // The full metric at x, of shape (ncoordinates(), ncoordinates()).
            void metric(const T *x, T *G) const
            {
                size_type nc = ncoordinates();
                std::vector<T> grads(12 * nc, T(0));
                for (size_type i = 0; i < nc; ++i)
                {
                    m_coords[i].gradient(x, grads.data() + 12 * i);
                }
                for (size_type i = 0; i < nc; ++i)
                {
                    for (size_type j = i; j < nc; ++j)
                    {
                        T v = contract(m_coords[i], grads.data() + 12 * i, m_coords[j], grads.data() + 12 * j);
                        G[i * nc + j] = v;
                        G[j * nc + i] = v;
                    }
                }
            }

            // Omega_i = d ln|J| / d q_i of the z-matrix volume element J(q) = C * prod_k r_k^2 *
            // prod_k sin(theta_k); local, since every placed atom contributes its own spherical
            // Jacobian regardless of referencing. A bond gives 2/r, a theta bend gives cot(theta);
            // a cos(theta) bend, a torsion and a linear bend all give zero.
            T omega(size_type i, const T *q) const
            {
                ASSERT(i < m_coords.size(), "Failed to evaluate Omega.  Coordinate index out of bounds.");
                const coordinate_type &c = m_coords[i];
                if (c.kind() == coordinate_kind::bond)
                {
                    ASSERT(q[i] > T(0), "Failed to evaluate Omega.  Bond lengths must be strictly positive.");
                    return T(2) / q[i];
                }
                if (c.kind() == coordinate_kind::bend && c.variable() == bend_variable::theta)
                {
                    T s = std::sin(q[i]);
                    ASSERT(s != T(0), "Failed to evaluate Omega.  The theta parametrisation of a bend is singular at a linear geometry.");
                    return std::cos(q[i]) / s;
                }
                return T(0);
            }

            void omega(const T *q, T *out) const
            {
                for (size_type i = 0; i < m_coords.size(); ++i)
                {
                    out[i] = omega(i, q);
                }
            }

        protected:
            void validate_mass(T mass) const
            {
                ASSERT(mass > T(0), "Failed to add atom to z-matrix.  Atomic masses must be strictly positive.");
            }

            // Resolves a bend's stored value (theta or u = cos(theta)) into cos and sin.
            static void bend_sin_cos(bend_variable var, T val, T &ct, T &st)
            {
                if (var == bend_variable::cos_theta)
                {
                    ASSERT(val >= T(-1) && val <= T(1), "Failed to evaluate bend.  A cos(theta) parametrised bend must lie in [-1, 1].");
                    ct = val;
                    st = std::sqrt(std::max(T(0), T(1) - val * val));
                }
                else
                {
                    ct = std::cos(val);
                    st = std::sin(val);
                }
            }

            // Natural extension reference frame: places d at distance r from a, angle theta to the
            // a->b direction, dihedral tau about the a-b axis measured from c.
            static void place_atom(const T *xa, const T *xb, const T *xc, T r, T ct, T st, T tau, T *d)
            {
                T ab[3], e1[3], w[3], p[3], e2[3], e3[3];
                detail::sub3(xb, xa, ab);
                T nab = detail::norm3(ab);
                ASSERT(nab > T(0), "Failed to embed z-matrix.  A bond and angle reference atom pair is coincident.");
                detail::scale3(T(1) / nab, ab, e1);

                detail::sub3(xc, xb, w);
                T proj = detail::dot3(w, e1);
                for (std::size_t i = 0; i < 3; ++i)
                {
                    p[i] = w[i] - proj * e1[i];
                }
                T np = detail::norm3(p);
                ASSERT(np > T(0), "Failed to embed z-matrix.  The bond, angle and dihedral reference atoms of an atom are collinear, so its dihedral is undefined.");
                detail::scale3(T(1) / np, p, e2);
                detail::cross3(e1, e2, e3);

                T cta = std::cos(tau);
                T sta = std::sin(tau);
                for (std::size_t i = 0; i < 3; ++i)
                {
                    d[i] = xa[i] + r * (ct * e1[i] + st * (cta * e2[i] - sta * e3[i]));
                }
            }

            // Sums s_i^a . s_j^a / m_a over the atoms shared by two coordinates.
            T contract(const coordinate_type &ci, const T *gi, const coordinate_type &cj, const T *gj) const
            {
                T res(0);
                for (size_type n = 0; n < ci.nsupport(); ++n)
                {
                    size_type a = ci.atom(n);
                    size_type m = cj.support_index(a);
                    if (m == cj.nsupport())
                    {
                        continue;
                    }
                    res += detail::dot3(gi + 3 * n, gj + 3 * m) / m_mass[a];
                }
                return res;
            }

        protected:
            std::vector<T> m_mass;
            std::vector<entry> m_entries;
            std::vector<size_type> m_coffset;
            std::vector<coordinate_type> m_coords;
            std::vector<size_type> m_placed;
        };

    } // namespace molecular
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_MOLECULAR_ZMATRIX_HPP_
