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

#include "molecular.hpp"
#include "../../pyttn_typedef.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <string>
#include <vector>

namespace
{
    using real_type = pyttn_real_type;
    using complex_type = std::complex<pyttn_real_type>;
    using backend_type = linalg::blas_backend;

    using zmatrix_type = ttns::molecular::zmatrix<real_type>;
    using coordinate_type = ttns::molecular::internal_coordinate<real_type>;
    using g_matrix_type = ttns::molecular::wilson_g_matrix<real_type>;
    using fitter_type = ttns::molecular::metric_fitter<complex_type, real_type, backend_type>;
    using tci_type = typename fitter_type::tci_type;
    using ttn_type = typename fitter_type::ttn_type;

    using array_type = py::array_t<real_type, py::array::c_style | py::array::forcecast>;

    // A batch of coordinate vectors, accepted either as a single (n,) vector or as an (npoints, n)
    // stack.  Whichever was supplied, the leading axis is dropped again on output.
    struct batch
    {
        array_type arr;
        std::size_t npoints;
        std::size_t stride;
        bool single;
        const real_type *data;
    };

    batch as_batch(const array_type &a, std::size_t expected, const std::string &what)
    {
        batch b;
        b.arr = a;
        std::size_t got = 0;
        if (a.ndim() == 1)
        {
            got = static_cast<std::size_t>(a.shape(0));
            b.npoints = 1;
            b.single = true;
        }
        else if (a.ndim() == 2)
        {
            got = static_cast<std::size_t>(a.shape(1));
            b.npoints = static_cast<std::size_t>(a.shape(0));
            b.single = false;
        }
        else
        {
            RAISE_EXCEPTION_STR(what + "  The input array must be one or two dimensional.");
        }
        if (got != expected)
        {
            RAISE_EXCEPTION_STR(what + "  Expected a trailing axis of length " + std::to_string(expected) + " but got " + std::to_string(got) + ".");
        }
        b.stride = expected;
        b.data = b.arr.data();
        return b;
    }

    // Validates a user supplied coordinate index unconditionally - the ASSERTs of the underlying
    // headers are compiled out if the library is ever built with NOEXCEPT.
    void check_coordinate(std::size_t i, std::size_t nc, const std::string &what)
    {
        if (i >= nc)
        {
            RAISE_EXCEPTION_STR(what + "  Coordinate index " + std::to_string(i) + " is out of bounds for a z-matrix with " + std::to_string(nc) + " coordinates.");
        }
    }

    // Allocates the (npoints, tail...) result of a batched evaluator, dropping the leading axis if
    // the caller supplied a single point.
    array_type make_result(const batch &b, const std::vector<py::ssize_t> &tail)
    {
        std::vector<py::ssize_t> shape;
        if (!b.single)
        {
            shape.push_back(static_cast<py::ssize_t>(b.npoints));
        }
        for (auto s : tail)
        {
            shape.push_back(s);
        }
        if (shape.empty())
        {
            shape.push_back(1);
        }
        return array_type(shape);
    }
} // namespace

void initialise_molecular(py::module &m)
{
    using namespace ttns;
    using namespace ttns::molecular;
    using size_type = std::size_t;

    py::enum_<bend_variable>(m, "bend_variable", "How a z-matrix bend is parametrised.")
        .value("theta", bend_variable::theta, "The valence angle itself, in radians.  Its Wilson s-vector diverges as 1/sin(theta) at a linear geometry, and its volume element carries a sin(theta) factor (Omega = cot(theta)).")
        .value("cos_theta", bend_variable::cos_theta, "u = cos(theta).  Both the s-vector (s_u = -sin(theta) s_theta) and the volume element (Omega = 0) stay regular at a linear geometry.");

    py::enum_<coordinate_kind>(m, "coordinate_kind", "The primitive internal coordinate types of a z-matrix.")
        .value("bond", coordinate_kind::bond, "An interatomic distance.")
        .value("bend", coordinate_kind::bend, "A valence angle (or its cosine - see bend_variable).")
        .value("torsion", coordinate_kind::torsion, "A dihedral angle, in (-pi, pi].")
        .value("linear_bend", coordinate_kind::linear_bend, "The transverse displacement of a chain's vertex atom, projected onto a fixed direction.  Regular at exact linearity, where bend and torsion are not.");

    py::class_<coordinate_type>(m, "internal_coordinate")
        .def_property_readonly("kind", [](const coordinate_type &o)
                               { return o.kind(); }, R"mydelim(
            :returns: Which primitive coordinate type this is
            :rtype: coordinate_kind
        )mydelim")
        .def_property_readonly("variable", [](const coordinate_type &o)
                               { return o.variable(); }, R"mydelim(
            :returns: The bend parametrisation.  Meaningful only when kind is coordinate_kind.bend
            :rtype: bend_variable
        )mydelim")
        .def_property_readonly("atoms", [](const coordinate_type &o)
                               {
                                std::vector<size_type> res(o.nsupport());
                                for(size_type i = 0; i < o.nsupport(); ++i){res[i] = o.atom(i);}
                                return res; }, R"mydelim(
            :returns: The atoms this coordinate depends upon - two for a bond, three for a bend or linear bend (the vertex second), four for a torsion
            :rtype: list[int]
        )mydelim")
        .def_property_readonly("direction", [](const coordinate_type &o)
                               {
                                array_type res(3);
                                auto r = res.mutable_unchecked<1>();
                                const auto& d = o.direction();
                                r(0) = d[0]; r(1) = d[1]; r(2) = d[2];
                                return res; }, R"mydelim(
            :returns: The fixed unit direction a linear bend is projected onto.  Meaningful only when kind is coordinate_kind.linear_bend
            :rtype: np.ndarray
        )mydelim")
        .def("contains", [](const coordinate_type &o, size_type a)
             { return o.contains(a); }, py::arg("atom"), R"mydelim(
            :param atom: An atom index
            :type atom: int
            :returns: Whether this coordinate depends on that atom
            :rtype: bool
        )mydelim")
        .def("disjoint", [](const coordinate_type &o, const coordinate_type &b)
             { return o.disjoint(b); }, py::arg("other"), R"mydelim(
            :param other: Another internal coordinate
            :type other: internal_coordinate
            :returns: Whether the two coordinates share no atoms, in which case their metric element vanishes identically
            :rtype: bool
        )mydelim")
        .def("__repr__", [](const coordinate_type &o)
             {
                std::string res = o.label() + "(";
                for(size_type i = 0; i < o.nsupport(); ++i){res += (i == 0 ? "" : ", ") + std::to_string(o.atom(i));}
                return res + ")"; })
        .doc() = R"mydelim(
            A single primitive internal coordinate, which evaluates both its value and its Wilson
            s-vectors from the cartesian coordinates of its own (at most four) atoms alone.
        )mydelim";

    py::class_<zmatrix_type>(m, "zmatrix")
        .def(py::init<>())
        .def("add_atom", [](zmatrix_type &o, real_type mass, py::object a, py::object b, py::object c, bend_variable var)
             {
                if(a.is_none())
                {
                    ASSERT(b.is_none() && c.is_none(), "Failed to add atom to z-matrix.  A bond reference atom must be given whenever an angle or dihedral reference atom is.");
                    o.add_atom(mass);
                }
                else if(b.is_none())
                {
                    ASSERT(c.is_none(), "Failed to add atom to z-matrix.  An angle reference atom must be given whenever a dihedral reference atom is.");
                    o.add_atom(mass, a.cast<size_type>());
                }
                else if(c.is_none())
                {
                    o.add_atom(mass, a.cast<size_type>(), b.cast<size_type>(), var);
                }
                else
                {
                    o.add_atom(mass, a.cast<size_type>(), b.cast<size_type>(), c.cast<size_type>(), var);
                } },
             py::arg("mass"), py::arg("a") = py::none(), py::arg("b") = py::none(), py::arg("c") = py::none(), py::arg("bend") = bend_variable::theta,
             R"mydelim(
            Appends an atom to the z-matrix, adding the internal coordinates that place it.  The
            first atom takes no reference atoms and sits at the origin, the second takes only a bond
            reference (and is placed on the +z axis), the third takes a bond and an angle reference
            (and is placed in the xz half plane with x >= 0), and every later atom takes all three.
            Every reference atom must already have been added, but need not be the immediately
            preceding one - star shaped referencing is supported.

            :param mass: The mass of the atom, in whatever units the metric is wanted in
            :type mass: float
            :param a: The bond reference atom.  Defaults to None (first atom only)
            :type a: int, optional
            :param b: The angle reference atom.  Defaults to None (first two atoms only)
            :type b: int, optional
            :param c: The dihedral reference atom.  Defaults to None (first three atoms only)
            :type c: int, optional
            :param bend: Whether this atom's bend is parametrised by theta or by cos(theta). Defaults to bend_variable.theta
            :type bend: bend_variable, optional
        )mydelim")
        .def("add_linear_bend", [](zmatrix_type &o, size_type i, size_type j, size_type k, const array_type &direction)
             {
                ASSERT(direction.ndim() == 1 && static_cast<size_type>(direction.shape(0)) == 3, "Failed to add linear bend coordinate to z-matrix.  The direction must be an array of shape (3,).");
                const real_type* d = direction.data();
                std::array<real_type, 3> e{{d[0], d[1], d[2]}};
                o.add_linear_bend(i, j, k, e); },
             py::arg("i"), py::arg("j"), py::arg("k"), py::arg("direction"),
             R"mydelim(
            Appends a linear bend coordinate: the transverse displacement of the vertex atom j, away
            from the i-j-k chain, projected onto a fixed direction.  Regular at exact linearity, where
            the ordinary bend at j is not.  Unlike add_atom(), this places no new atom - i, j and k
            must already have been added, and the coordinate is a redundant function of the geometry
            the other coordinates already define; embed() ignores its own entry of q.

            :param i: The first terminal atom
            :type i: int
            :param j: The vertex atom
            :type j: int
            :param k: The second terminal atom
            :type k: int
            :param direction: The fixed direction the bend is projected onto, of shape (3,).  Normalised on construction
            :type direction: array_like
        )mydelim")
        .def("clear", [](zmatrix_type &o)
             { o.clear(); }, "Resets the z-matrix to its empty state.")
        .def_property_readonly("natoms", [](const zmatrix_type &o)
                               { return o.natoms(); }, R"mydelim(
            :returns: The number of atoms
            :rtype: int
        )mydelim")
        .def_property_readonly("ncoordinates", [](const zmatrix_type &o)
                               { return o.ncoordinates(); }, R"mydelim(
            :returns: The number of internal coordinates - 3*natoms - 6 for natoms >= 3
            :rtype: int
        )mydelim")
        .def_property_readonly("masses", [](const zmatrix_type &o)
                               {
                                array_type res(static_cast<py::ssize_t>(o.natoms()));
                                auto r = res.mutable_unchecked<1>();
                                for(size_type i = 0; i < o.natoms(); ++i){r(static_cast<py::ssize_t>(i)) = o.mass(i);}
                                return res; }, R"mydelim(
            :returns: The atomic masses, of shape (natoms,)
            :rtype: np.ndarray
        )mydelim")
        .def("coordinate", [](const zmatrix_type &o, size_type i)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to access z-matrix coordinate.");
                return o.coordinate(i); }, py::arg("i"), R"mydelim(
            :param i: A coordinate index
            :type i: int
            :returns: The i'th internal coordinate
            :rtype: internal_coordinate
        )mydelim")
        .def("coordinates", [](const zmatrix_type &o)
             { return o.coordinates(); }, R"mydelim(
            :returns: Every internal coordinate, in the order they appear in q
            :rtype: list[internal_coordinate]
        )mydelim")
        .def("__len__", [](const zmatrix_type &o)
             { return o.ncoordinates(); })
        .def("embed", [](const zmatrix_type &o, const array_type &q)
             {
                auto b = as_batch(q, o.ncoordinates(), "Failed to embed z-matrix.  The coordinate array must have one entry per internal coordinate.");
                array_type res = make_result(b, {static_cast<py::ssize_t>(o.natoms()), 3});
                real_type* rd = res.mutable_data();
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.embed(b.data + p*b.stride, rd + p*3*o.natoms());
                }
                return res; },
             py::arg("q"), R"mydelim(
            Builds the cartesian geometry defined by a set of internal coordinates.

            :param q: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :type q: np.ndarray
            :returns: The cartesian geometry, of shape (natoms, 3) or (npoints, natoms, 3)
            :rtype: np.ndarray
        )mydelim")
        .def("internals", [](const zmatrix_type &o, const array_type &x)
             {
                auto b = as_batch(x, 3*o.natoms(), "Failed to evaluate z-matrix internal coordinates.  The geometry array must have 3*natoms entries.");
                array_type res = make_result(b, {static_cast<py::ssize_t>(o.ncoordinates())});
                real_type* rd = res.mutable_data();
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.internals(b.data + p*b.stride, rd + p*o.ncoordinates());
                }
                return res; },
             py::arg("x"), R"mydelim(
            The inverse of embed(): recovers the internal coordinates of a cartesian geometry.  Note
            that the geometry array is flattened over its last two axes, so an (natoms, 3) array is
            accepted directly.

            :param x: The cartesian geometry, of shape (3*natoms,) or (npoints, 3*natoms)
            :type x: np.ndarray
            :returns: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :rtype: np.ndarray
        )mydelim")
        .def("b_matrix", [](const zmatrix_type &o, const array_type &q)
             {
                auto b = as_batch(q, o.ncoordinates(), "Failed to evaluate the Wilson B matrix.  The coordinate array must have one entry per internal coordinate.");
                size_type nb = o.ncoordinates()*3*o.natoms();
                array_type res = make_result(b, {static_cast<py::ssize_t>(o.ncoordinates()), static_cast<py::ssize_t>(3*o.natoms())});
                real_type* rd = res.mutable_data();
                std::vector<real_type> x(3*o.natoms());
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.embed(b.data + p*b.stride, x.data());
                    o.b_matrix(x.data(), rd + p*nb);
                }
                return res; },
             py::arg("q"), R"mydelim(
            The Wilson B matrix, B_i,3a+c = d q_i / d x_a,c, evaluated at the geometry embedded from
            q.  Rows are dense in storage but structurally sparse: only the atoms of a coordinate's
            own support are nonzero.

            :param q: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :type q: np.ndarray
            :returns: The B matrix, of shape (ncoordinates, 3*natoms) or (npoints, ncoordinates, 3*natoms)
            :rtype: np.ndarray
        )mydelim")
        .def("metric", [](const zmatrix_type &o, const array_type &q)
             {
                auto b = as_batch(q, o.ncoordinates(), "Failed to evaluate the metric.  The coordinate array must have one entry per internal coordinate.");
                size_type nc = o.ncoordinates();
                array_type res = make_result(b, {static_cast<py::ssize_t>(nc), static_cast<py::ssize_t>(nc)});
                real_type* rd = res.mutable_data();
                std::vector<real_type> x(3*o.natoms());
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.embed(b.data + p*b.stride, x.data());
                    o.metric(x.data(), rd + p*nc*nc);
                }
                return res; },
             py::arg("q"), R"mydelim(
            The kinetic energy metric G_ij(q) = sum_a s_i^a . s_j^a / m_a, summed over the atoms
            shared by the two coordinates.

            :param q: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :type q: np.ndarray
            :returns: The metric, of shape (ncoordinates, ncoordinates) or (npoints, ncoordinates, ncoordinates)
            :rtype: np.ndarray
        )mydelim")
        .def("metric_element", [](const zmatrix_type &o, size_type i, size_type j, const array_type &q)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to evaluate a metric element.");
                check_coordinate(j, o.ncoordinates(), "Failed to evaluate a metric element.");
                auto b = as_batch(q, o.ncoordinates(), "Failed to evaluate a metric element.  The coordinate array must have one entry per internal coordinate.");
                array_type res = make_result(b, {});
                real_type* rd = res.mutable_data();
                std::vector<real_type> x(3*o.natoms());
                if(o.structurally_zero(i, j))
                {
                    for(size_type p = 0; p < b.npoints; ++p){rd[p] = real_type(0);}
                    return res;
                }
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.embed(b.data + p*b.stride, x.data());
                    rd[p] = o.metric_element(i, j, x.data());
                }
                return res; },
             py::arg("i"), py::arg("j"), py::arg("q"), R"mydelim(
            A single element of the kinetic energy metric.

            :param i: The first coordinate index
            :type i: int
            :param j: The second coordinate index
            :type j: int
            :param q: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :type q: np.ndarray
            :returns: G_ij, of shape (1,) or (npoints,)
            :rtype: np.ndarray
        )mydelim")
        .def("omega", [](const zmatrix_type &o, const array_type &q)
             {
                auto b = as_batch(q, o.ncoordinates(), "Failed to evaluate Omega.  The coordinate array must have one entry per internal coordinate.");
                array_type res = make_result(b, {static_cast<py::ssize_t>(o.ncoordinates())});
                real_type* rd = res.mutable_data();
                for(size_type p = 0; p < b.npoints; ++p)
                {
                    o.omega(b.data + p*b.stride, rd + p*o.ncoordinates());
                }
                return res; },
             py::arg("q"), R"mydelim(
            The analytic logarithmic derivative Omega_i = d ln|J| / d q_i of the z-matrix volume
            element.  The volume element factorises as J = C prod_k r_k^2 prod_k sin(theta_k), so
            Omega is local: 2/r for a bond, cot(theta) for a theta parametrised bend, and zero for
            both a cos(theta) parametrised bend and a torsion.

            :param q: The internal coordinates, of shape (ncoordinates,) or (npoints, ncoordinates)
            :type q: np.ndarray
            :returns: Omega, of shape (ncoordinates,) or (npoints, ncoordinates)
            :rtype: np.ndarray
        )mydelim")
        .def("structurally_zero", [](const zmatrix_type &o, size_type i, size_type j)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to query metric sparsity.");
                check_coordinate(j, o.ncoordinates(), "Failed to query metric sparsity.");
                return o.structurally_zero(i, j); }, py::arg("i"), py::arg("j"), R"mydelim(
            :param i: The first coordinate index
            :type i: int
            :param j: The second coordinate index
            :type j: int
            :returns: Whether G_ij vanishes identically because the two coordinates have disjoint atom supports
            :rtype: bool
        )mydelim")
        .def("structural_sparsity", [](const zmatrix_type &o)
             {
                size_type nc = o.ncoordinates();
                py::array_t<bool> res({static_cast<py::ssize_t>(nc), static_cast<py::ssize_t>(nc)});
                auto r = res.mutable_unchecked<2>();
                for(size_type i = 0; i < nc; ++i)
                {
                    for(size_type j = 0; j < nc; ++j)
                    {
                        r(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j)) = !o.structurally_zero(i, j);
                    }
                }
                return res; },
             R"mydelim(
            :returns: The structural sparsity pattern of the metric - True where G_ij may be nonzero, of shape (ncoordinates, ncoordinates)
            :rtype: np.ndarray
        )mydelim")
        .def("nonzero_elements", [](const zmatrix_type &o)
             { return o.nonzero_elements(); }, R"mydelim(
            :returns: The (i, j) pairs with i <= j for which G_ij is not structurally zero
            :rtype: list[tuple[int, int]]
        )mydelim")
        .def("__repr__", [](const zmatrix_type &o)
             { return std::string("zmatrix(natoms=") + std::to_string(o.natoms()) + ", ncoordinates=" + std::to_string(o.ncoordinates()) + ")"; })
        .doc() = R"mydelim(
            A z-matrix: a sequential internal coordinate description of a molecular geometry,
            together with the cartesian embedding it defines, the Wilson B matrix and kinetic energy
            metric that follow from it, and the analytic logarithmic derivative of its volume
            element.  The coordinate vector is ordered exactly as the atoms are added, as
            [r_1, r_2, theta_2, r_3, theta_3, tau_3, ...].
        )mydelim";

    py::class_<g_matrix_type>(m, "wilson_g_matrix")
        .def(py::init([](const zmatrix_type &z, const std::vector<std::vector<real_type>> &grids)
                      { return g_matrix_type(z, grids); }),
             py::arg("zmatrix"), py::arg("grids"),
             R"mydelim(
            Constructs the grid index oracle of a z-matrix's Wilson G matrix.

            :param zmatrix: The z-matrix defining the geometry, G matrix and Omega
            :type zmatrix: zmatrix
            :param grids: One grid of points per internal coordinate, each in that coordinate's own variable (so a cos(theta) parametrised bend takes a grid of cosines)
            :type grids: list[list[float]]
        )mydelim")
        .def_property_readonly("zmatrix", [](const g_matrix_type &o)
                               { return o.zmat(); }, R"mydelim(
            :returns: A copy of the z-matrix this oracle wraps
            :rtype: zmatrix
        )mydelim")
        .def_property_readonly("ncoordinates", [](const g_matrix_type &o)
                               { return o.ncoordinates(); }, R"mydelim(
            :returns: The number of internal coordinates, which is also the number of leaves a prototype ttn must have
            :rtype: int
        )mydelim")
        .def_property_readonly("grids", [](const g_matrix_type &o)
                               { return o.grids(); }, R"mydelim(
            :returns: The per coordinate grids
            :rtype: list[list[float]]
        )mydelim")
        .def_property_readonly("mode_dimensions", [](const g_matrix_type &o)
                               {
                                std::vector<size_type> res(o.ncoordinates());
                                for(size_type l = 0; l < o.ncoordinates(); ++l){res[l] = o.grid(o.leaf_order()[l]).size();}
                                return res; }, R"mydelim(
            :returns: The number of grid points carried by each leaf, in leaf order - the local Hilbert space dimensions a prototype ttn must be built with
            :rtype: list[int]
        )mydelim")
        .def("set_leaf_order", [](g_matrix_type &o, const std::vector<size_type> &leaf_to_coordinate)
             { o.set_leaf_order(leaf_to_coordinate); }, py::arg("leaf_to_coordinate"), R"mydelim(
            Sets the permutation taking a tree cross interpolation leaf index to the internal
            coordinate it carries.  Defaults to the identity, which is what a topology built directly
            over the coordinate ordering of the z-matrix requires.

            :param leaf_to_coordinate: A permutation of range(ncoordinates)
            :type leaf_to_coordinate: list[int]
        )mydelim")
        .def_property_readonly("leaf_order", [](const g_matrix_type &o)
                               { return o.leaf_order(); }, R"mydelim(
            :returns: The permutation taking a leaf index to the internal coordinate it carries
            :rtype: list[int]
        )mydelim")
        .def("coordinates_at", [](const g_matrix_type &o, const std::vector<size_type> &idx)
             {
                std::vector<real_type> q = o.coordinates_at(idx);
                array_type res(static_cast<py::ssize_t>(q.size()));
                std::copy(q.begin(), q.end(), res.mutable_data());
                return res; },
             py::arg("multi_index"), R"mydelim(
            :param multi_index: One grid index per leaf, in leaf order
            :type multi_index: list[int]
            :returns: The internal coordinate vector that multi-index selects
            :rtype: np.ndarray
        )mydelim")
        .def("geometry_at", [](const g_matrix_type &o, const std::vector<size_type> &idx)
             {
                const std::vector<real_type>& x = o.geometry_at(idx);
                array_type res({static_cast<py::ssize_t>(x.size()/3), static_cast<py::ssize_t>(3)});
                std::copy(x.begin(), x.end(), res.mutable_data());
                return res; },
             py::arg("multi_index"), R"mydelim(
            :param multi_index: One grid index per leaf, in leaf order
            :type multi_index: list[int]
            :returns: The cartesian geometry at that multi-index, of shape (natoms, 3)
            :rtype: np.ndarray
        )mydelim")
        .def("metric_element_at", [](const g_matrix_type &o, size_type i, size_type j, const std::vector<size_type> &idx)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to evaluate the molecular oracle.");
                check_coordinate(j, o.ncoordinates(), "Failed to evaluate the molecular oracle.");
                return o.metric_element_at(i, j, idx); },
             py::arg("i"), py::arg("j"), py::arg("multi_index"), R"mydelim(
            :param i: The first coordinate index
            :type i: int
            :param j: The second coordinate index
            :type j: int
            :param multi_index: One grid index per leaf, in leaf order
            :type multi_index: list[int]
            :returns: G_ij at that grid point
            :rtype: float
        )mydelim")
        .def("omega_at", [](const g_matrix_type &o, size_type i, const std::vector<size_type> &idx)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to evaluate the molecular oracle.");
                return o.omega_at(i, idx); },
             py::arg("i"), py::arg("multi_index"), R"mydelim(
            :param i: A coordinate index
            :type i: int
            :param multi_index: One grid index per leaf, in leaf order
            :type multi_index: list[int]
            :returns: Omega_i at that grid point
            :rtype: float
        )mydelim")
        .def("metric_function", [](const g_matrix_type &o, size_type i, size_type j)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to build the molecular oracle function.");
                check_coordinate(j, o.ncoordinates(), "Failed to build the molecular oracle function.");
                return o.metric_function<complex_type>(i, j); },
             py::arg("i"), py::arg("j"), R"mydelim(
            Exposes the G_ij grid callback as a python callable.

            This is intended for testing and for use from python driven loops only.  A callable
            obtained this way and handed back to a tci object crosses the python boundary once per
            evaluation - use fit_metric_element() instead, which keeps the whole sweep in C++.

            :param i: The first coordinate index
            :type i: int
            :param j: The second coordinate index
            :type j: int
            :returns: A callable f(multi_index) -> complex
            :rtype: Callable[[list[int]], complex]
        )mydelim")
        .def("fit_metric_element", [](const g_matrix_type &o, size_type i, size_type j, const ttn_type &prototype, const tci_options<complex_type> &opts)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to fit a molecular metric element.");
                check_coordinate(j, o.ncoordinates(), "Failed to fit a molecular metric element.");
                return fitter_type::fit_metric_element(o, i, j, prototype, opts); },
             py::arg("i"), py::arg("j"), py::arg("prototype"), py::arg("options") = tci_options<complex_type>(),
             R"mydelim(
            Runs a tree cross interpolation fit of the metric element G_ij over this oracle's grids,
            entirely in C++.  The function object handed to the interpolation engine is constructed
            on the C++ side and is never converted to (or called through) a python callable, so no
            part of the sweep - which may take millions of evaluations - crosses the python boundary.

            :param i: The first coordinate index
            :type i: int
            :param j: The second coordinate index
            :type j: int
            :param prototype: A ttn with the desired topology, with one leaf per internal coordinate and leaf dimensions matching mode_dimensions.  Its bond dimensions are irrelevant
            :type prototype: ttn_complex
            :param options: Options controlling the sweep. Defaults to tci_options_complex()
            :type options: tci_options_complex, optional
            :returns: The converged interpolation engine - call construct() on it for the fitted ttn, and bond_dimensions()/nfunction_evaluations()/converged() for its diagnostics
            :rtype: tci_complex
        )mydelim")
        .def("fit_omega", [](const g_matrix_type &o, size_type i, const ttn_type &prototype, const tci_options<complex_type> &opts)
             {
                check_coordinate(i, o.ncoordinates(), "Failed to fit a molecular Omega.");
                return fitter_type::fit_omega(o, i, prototype, opts); },
             py::arg("i"), py::arg("prototype"), py::arg("options") = tci_options<complex_type>(),
             R"mydelim(
            Runs a tree cross interpolation fit of Omega_i over this oracle's grids, entirely in C++.
            Omega is a function of q_i alone, so this always converges at bond dimension one - it is
            provided so that the covariant kinetic energy operator can be assembled from a single,
            uniform set of ttn factors.

            :param i: A coordinate index
            :type i: int
            :param prototype: A ttn with the desired topology
            :type prototype: ttn_complex
            :param options: Options controlling the sweep. Defaults to tci_options_complex()
            :type options: tci_options_complex, optional
            :returns: The converged interpolation engine
            :rtype: tci_complex
        )mydelim")
        .def("set_memo_capacity", [](g_matrix_type &o, size_type n)
             { o.set_memo_capacity(n); }, py::arg("n"),
             "Sets the maximum number of grid points held in the shared geometry memo.  The memo is emptied whenever it would exceed this. (Default: 1048576)")
        .def_property_readonly("memo_capacity", [](const g_matrix_type &o)
                               { return o.memo_capacity(); }, "The maximum number of grid points held in the shared geometry memo.")
        .def("set_use_memo", [](g_matrix_type &o, bool b)
             { o.set_use_memo(b); }, py::arg("use_memo"),
             "Enables or disables the shared geometry memo.  Disabling it re-embeds the geometry on every request, and is only useful for benchmarking the raw per point cost.")
        .def_property_readonly("use_memo", [](const g_matrix_type &o)
                               { return o.use_memo(); }, "Whether the shared geometry memo is in use.")
        .def("clear_memo", [](g_matrix_type &o)
             { o.clear_memo(); }, "Empties the shared geometry memo.")
        .def_property_readonly("memo_size", [](const g_matrix_type &o)
                               { return o.memo_size(); }, "The number of grid points currently held in the shared geometry memo.")
        .def_property_readonly("ngeometry_evaluations", [](const g_matrix_type &o)
                               { return o.ngeometry_evaluations(); }, R"mydelim(
            :returns: The number of distinct geometries actually embedded (and differentiated) so far
            :rtype: int
        )mydelim")
        .def_property_readonly("nrequests", [](const g_matrix_type &o)
                               { return o.nrequests(); }, R"mydelim(
            :returns: The number of oracle element requests served so far.  Its ratio to ngeometry_evaluations is the saving the shared memo delivers
            :rtype: int
        )mydelim")
        .def("reset_counters", [](g_matrix_type &o)
             { o.reset_counters(); }, "Resets the geometry evaluation and request counters.")
        .def("__repr__", [](const g_matrix_type &o)
             { return std::string("wilson_g_matrix(natoms=") + std::to_string(o.natoms()) + ", ncoordinates=" + std::to_string(o.ncoordinates()) + ")"; })
        .doc() = R"mydelim(
            A grid index oracle for the contravariant Wilson G matrix of a z-matrix, G = B M^-1 B^T -
            built directly from the B matrix and never inverted, so this is not the covariant metric
            and there is no matrix inverse here.

            Given one grid of points per internal coordinate, this maps a grid multi-index straight
            to an element - index -> q -> x(q) -> Wilson s-vectors -> G_ij - without leaving C++, and
            hands out function objects of exactly the callback type that tree_cross_interpolation
            expects.  Every functor handed out by one oracle shares a single memo of evaluated
            geometries and s-vectors, so a grid point visited while fitting one element costs nothing
            when the fit of another element revisits it.

            This is a handle: copies share the underlying z-matrix, grids and memo.  It is not thread
            safe.
        )mydelim";
}
