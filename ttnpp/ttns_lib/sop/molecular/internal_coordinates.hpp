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

#ifndef PYTTN_TTNS_LIB_SOP_MOLECULAR_INTERNAL_COORDINATES_HPP_
#define PYTTN_TTNS_LIB_SOP_MOLECULAR_INTERNAL_COORDINATES_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>

#include <common/exception_handling.hpp>

// Primitive internal coordinates of a z-matrix (bond, bend, torsion, linear bend): each knows the
// (at most four) atoms it depends on and evaluates its value and Wilson s-vectors from those atoms'
// cartesian positions alone, which is what makes the resulting metric structurally sparse.
namespace ttns
{
    namespace molecular
    {

        enum class coordinate_kind
        {
            bond,
            bend,
            torsion,
            linear_bend
        };

        // A bend is parametrised either by theta itself, or by u = cos(theta); u removes the
        // 1/sin(theta) singularity of the s-vector and the sin(theta) factor of the volume element,
        // at the cost of a non-uniform grid.
        enum class bend_variable
        {
            theta,
            cos_theta
        };

        namespace detail
        {
            template <typename T>
            inline void sub3(const T *a, const T *b, T *r)
            {
                r[0] = a[0] - b[0];
                r[1] = a[1] - b[1];
                r[2] = a[2] - b[2];
            }

            template <typename T>
            inline T dot3(const T *a, const T *b)
            {
                return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            }

            template <typename T>
            inline void cross3(const T *a, const T *b, T *r)
            {
                r[0] = a[1] * b[2] - a[2] * b[1];
                r[1] = a[2] * b[0] - a[0] * b[2];
                r[2] = a[0] * b[1] - a[1] * b[0];
            }

            template <typename T>
            inline T norm3(const T *a)
            {
                return std::sqrt(dot3(a, a));
            }

            template <typename T>
            inline void scale3(T s, const T *a, T *r)
            {
                r[0] = s * a[0];
                r[1] = s * a[1];
                r[2] = s * a[2];
            }
        } // namespace detail

        // Atom order: bond {i,j}; bend/linear_bend {i,j,k} with vertex j; torsion {i,j,k,l}, the
        // dihedral about the j-k axis, in (-pi, pi]. Two coordinates with disjoint atom support have
        // G_ij == 0 identically, at every geometry.
        template <typename T>
        class internal_coordinate
        {
        public:
            using size_type = std::size_t;

        public:
            internal_coordinate() : m_kind(coordinate_kind::bond), m_var(bend_variable::theta), m_nsupport(0), m_atoms{{0, 0, 0, 0}}, m_direction{{T(0), T(0), T(0)}} {}

            static internal_coordinate make_bond(size_type i, size_type j)
            {
                ASSERT(i != j, "Failed to construct bond coordinate.  The two atom indices must differ.");
                internal_coordinate res;
                res.m_kind = coordinate_kind::bond;
                res.m_nsupport = 2;
                res.m_atoms = {{i, j, 0, 0}};
                return res;
            }

            static internal_coordinate make_bend(size_type i, size_type j, size_type k, bend_variable var)
            {
                ASSERT(i != j && j != k && i != k, "Failed to construct bend coordinate.  The three atom indices must be distinct.");
                internal_coordinate res;
                res.m_kind = coordinate_kind::bend;
                res.m_var = var;
                res.m_nsupport = 3;
                res.m_atoms = {{i, j, k, 0}};
                return res;
            }

            static internal_coordinate make_torsion(size_type i, size_type j, size_type k, size_type l)
            {
                ASSERT(i != j && i != k && i != l && j != k && j != l && k != l, "Failed to construct torsion coordinate.  The four atom indices must be distinct.");
                internal_coordinate res;
                res.m_kind = coordinate_kind::torsion;
                res.m_nsupport = 4;
                res.m_atoms = {{i, j, k, l}};
                return res;
            }

            // q = (unit(x_i-x_j) + unit(x_k-x_j)).e for a direction e fixed at construction (not a
            // function of geometry) - regular at exact linearity, which is its whole purpose.
            static internal_coordinate make_linear_bend(size_type i, size_type j, size_type k, const std::array<T, 3> &direction)
            {
                ASSERT(i != j && j != k && i != k, "Failed to construct linear bend coordinate.  The three atom indices must be distinct.");
                T n = detail::norm3(direction.data());
                ASSERT(n > T(0), "Failed to construct linear bend coordinate.  The direction must be non-zero.");
                internal_coordinate res;
                res.m_kind = coordinate_kind::linear_bend;
                res.m_nsupport = 3;
                res.m_atoms = {{i, j, k, 0}};
                detail::scale3(T(1) / n, direction.data(), res.m_direction.data());
                return res;
            }

            coordinate_kind kind() const { return m_kind; }
            bend_variable variable() const { return m_var; }
            // Meaningful only for kind() == linear_bend; the fixed unit direction it projects onto.
            const std::array<T, 3> &direction() const { return m_direction; }
            size_type nsupport() const { return m_nsupport; }
            const std::array<size_type, 4> &atoms() const { return m_atoms; }
            size_type atom(size_type n) const
            {
                ASSERT(n < m_nsupport, "Failed to access support atom of internal coordinate.  Index out of bounds.");
                return m_atoms[n];
            }

            // Position of atom a within this coordinate's support, or nsupport() if absent.
            size_type support_index(size_type a) const
            {
                for (size_type n = 0; n < m_nsupport; ++n)
                {
                    if (m_atoms[n] == a)
                    {
                        return n;
                    }
                }
                return m_nsupport;
            }

            bool contains(size_type a) const { return support_index(a) != m_nsupport; }

            // Whether this coordinate and other share no atoms - their metric element vanishes.
            bool disjoint(const internal_coordinate &other) const
            {
                for (size_type n = 0; n < m_nsupport; ++n)
                {
                    if (other.contains(m_atoms[n]))
                    {
                        return false;
                    }
                }
                return true;
            }

            std::string label() const
            {
                switch (m_kind)
                {
                case coordinate_kind::bond:
                    return "bond";
                case coordinate_kind::bend:
                    return (m_var == bend_variable::theta) ? "bend" : "bend(cos)";
                case coordinate_kind::linear_bend:
                    return "linear_bend";
                default:
                    return "torsion";
                }
            }

            // Value from the cartesian geometry x (3*natoms entries, atom-major).
            T value(const T *x) const
            {
                switch (m_kind)
                {
                case coordinate_kind::bond:
                    return bond_value(x);
                case coordinate_kind::bend:
                    return bend_value(x);
                case coordinate_kind::linear_bend:
                    return linear_bend_value(x);
                default:
                    return torsion_value(x);
                }
            }

            // Wilson s-vectors: g[3*n+c] = dq/dx[atom(n)][c] for n = 0 .. nsupport()-1; g must hold
            // 3*nsupport() entries.
            void gradient(const T *x, T *g) const
            {
                switch (m_kind)
                {
                case coordinate_kind::bond:
                    bond_gradient(x, g);
                    return;
                case coordinate_kind::bend:
                    bend_gradient(x, g);
                    return;
                case coordinate_kind::linear_bend:
                    linear_bend_gradient(x, g);
                    return;
                default:
                    torsion_gradient(x, g);
                    return;
                }
            }

        protected:
            const T *pos(const T *x, size_type n) const { return x + 3 * m_atoms[n]; }

            T bond_value(const T *x) const
            {
                T d[3];
                detail::sub3(pos(x, 0), pos(x, 1), d);
                return detail::norm3(d);
            }

            void bond_gradient(const T *x, T *g) const
            {
                T d[3];
                detail::sub3(pos(x, 0), pos(x, 1), d);
                T r = detail::norm3(d);
                ASSERT(r > T(0), "Failed to evaluate bond s-vectors.  The two atoms are coincident.");
                for (size_type c = 0; c < 3; ++c)
                {
                    g[c] = d[c] / r;
                    g[3 + c] = -g[c];
                }
            }

            // cos(theta) at the vertex, plus the two bond lengths and unit vectors.
            T bend_frame(const T *x, T *u, T *v, T &ra, T &rb) const
            {
                T a[3], b[3];
                detail::sub3(pos(x, 0), pos(x, 1), a);
                detail::sub3(pos(x, 2), pos(x, 1), b);
                ra = detail::norm3(a);
                rb = detail::norm3(b);
                ASSERT(ra > T(0) && rb > T(0), "Failed to evaluate bend coordinate.  A bonded pair of atoms is coincident.");
                detail::scale3(T(1) / ra, a, u);
                detail::scale3(T(1) / rb, b, v);
                return detail::dot3(u, v);
            }

            T bend_value(const T *x) const
            {
                T u[3], v[3], ra, rb;
                T c = bend_frame(x, u, v, ra, rb);
                if (m_var == bend_variable::cos_theta)
                {
                    return c;
                }
                // guard against acos of a value marginally outside [-1, 1] from rounding
                if (c > T(1))
                {
                    c = T(1);
                }
                if (c < T(-1))
                {
                    c = T(-1);
                }
                return std::acos(c);
            }

            // s_theta = -s_u/sin(theta); the u branch is evaluated directly (never as
            // -sin(theta)*s_theta) so it stays finite at a linear geometry, where s_theta diverges.
            void bend_gradient(const T *x, T *g) const
            {
                T u[3], v[3], ra, rb;
                T c = bend_frame(x, u, v, ra, rb);

                T su[6];
                for (size_type ci = 0; ci < 3; ++ci)
                {
                    su[ci] = (v[ci] - c * u[ci]) / ra;
                    su[3 + ci] = (u[ci] - c * v[ci]) / rb;
                }

                T scale(1);
                if (m_var == bend_variable::theta)
                {
                    T s = std::sqrt(std::max(T(0), T(1) - c * c));
                    ASSERT(s > T(0), "Failed to evaluate bend s-vectors.  The theta parametrisation of a bend is singular at a linear geometry - use the cos_theta parametrisation instead.");
                    scale = T(-1) / s;
                }

                for (size_type ci = 0; ci < 3; ++ci)
                {
                    g[ci] = scale * su[ci];
                    g[6 + ci] = scale * su[3 + ci];
                    g[3 + ci] = -(g[ci] + g[6 + ci]);
                }
            }

            // q = (u+v).e, u = unit(x_i-x_j), v = unit(x_k-x_j), e the fixed direction.
            T linear_bend_value(const T *x) const
            {
                T a[3], b[3], u[3], v[3];
                detail::sub3(pos(x, 0), pos(x, 1), a);
                detail::sub3(pos(x, 2), pos(x, 1), b);
                T ra = detail::norm3(a);
                T rb = detail::norm3(b);
                ASSERT(ra > T(0) && rb > T(0), "Failed to evaluate linear bend coordinate.  A bonded pair of atoms is coincident.");
                detail::scale3(T(1) / ra, a, u);
                detail::scale3(T(1) / rb, b, v);
                return detail::dot3(u, m_direction.data()) + detail::dot3(v, m_direction.data());
            }

            // dq/dx_i = (e - (u.e)u)/|x_i-x_j|, dq/dx_k likewise on v, dq/dx_j = -(sum). Never
            // divide by sin(theta) here - staying regular through theta = pi is the entire point.
            void linear_bend_gradient(const T *x, T *g) const
            {
                T a[3], b[3], u[3], v[3];
                detail::sub3(pos(x, 0), pos(x, 1), a);
                detail::sub3(pos(x, 2), pos(x, 1), b);
                T ra = detail::norm3(a);
                T rb = detail::norm3(b);
                ASSERT(ra > T(0) && rb > T(0), "Failed to evaluate linear bend s-vectors.  A bonded pair of atoms is coincident.");
                detail::scale3(T(1) / ra, a, u);
                detail::scale3(T(1) / rb, b, v);
                const T *e = m_direction.data();
                T ue = detail::dot3(u, e);
                T ve = detail::dot3(v, e);
                for (size_type c = 0; c < 3; ++c)
                {
                    g[c] = (e[c] - ue * u[c]) / ra;
                    g[6 + c] = (e[c] - ve * v[c]) / rb;
                    g[3 + c] = -(g[c] + g[6 + c]);
                }
            }

            // Blondel-Karplus frame of the dihedral (i,j,k,l).
            void torsion_frame(const T *x, T *F, T *G, T *H, T *A, T *B) const
            {
                detail::sub3(pos(x, 0), pos(x, 1), F);
                detail::sub3(pos(x, 1), pos(x, 2), G);
                detail::sub3(pos(x, 3), pos(x, 2), H);
                detail::cross3(F, G, A);
                detail::cross3(H, G, B);
            }

            T torsion_value(const T *x) const
            {
                T F[3], G[3], H[3], A[3], B[3];
                torsion_frame(x, F, G, H, A, B);

                // tau = atan2( (n1 x n2).b2hat, n1.n2 ) with n1 = A, n2 = B, b2 = -G.
                T gn = detail::norm3(G);
                ASSERT(gn > T(0), "Failed to evaluate torsion coordinate.  The central pair of atoms is coincident.");
                T cr[3];
                detail::cross3(A, B, cr);
                return std::atan2(-detail::dot3(cr, G) / gn, detail::dot3(A, B));
            }

            void torsion_gradient(const T *x, T *g) const
            {
                T F[3], G[3], H[3], A[3], B[3];
                torsion_frame(x, F, G, H, A, B);

                T gn = detail::norm3(G);
                T a2 = detail::dot3(A, A);
                T b2 = detail::dot3(B, B);
                ASSERT(gn > T(0), "Failed to evaluate torsion s-vectors.  The central pair of atoms is coincident.");
                ASSERT(a2 > T(0) && b2 > T(0), "Failed to evaluate torsion s-vectors.  A torsion is undefined at a geometry with a linear bond angle in either of its two planes.");

                T fg = detail::dot3(F, G);
                T hg = detail::dot3(H, G);
                T ca = gn / a2;
                T cb = gn / b2;
                T da = fg / (a2 * gn);
                T db = hg / (b2 * gn);

                for (size_type c = 0; c < 3; ++c)
                {
                    g[c] = -ca * A[c];
                    g[3 + c] = ca * A[c] + da * A[c] - db * B[c];
                    g[6 + c] = db * B[c] - da * A[c] - cb * B[c];
                    g[9 + c] = cb * B[c];
                }
            }

        protected:
            coordinate_kind m_kind;
            bend_variable m_var;
            size_type m_nsupport;
            std::array<size_type, 4> m_atoms;
            std::array<T, 3> m_direction;
        };

    } // namespace molecular
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_MOLECULAR_INTERNAL_COORDINATES_HPP_
