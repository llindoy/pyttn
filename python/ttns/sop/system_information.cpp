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

#include "system_information.hpp"

namespace
{
    // Copies a host vector/matrix of doubles into a freshly allocated numpy array.
    py::array_t<double> vector_to_numpy(const linalg::vector<double> &v)
    {
        py::array_t<double> res(static_cast<py::ssize_t>(v.size()));
        auto r = res.mutable_unchecked<1>();
        for (size_t i = 0; i < v.size(); ++i)
        {
            r(static_cast<py::ssize_t>(i)) = v(i);
        }
        return res;
    }

    py::array_t<double> matrix_to_numpy(const linalg::matrix<double> &m)
    {
        py::array_t<double> res({static_cast<py::ssize_t>(m.shape(0)), static_cast<py::ssize_t>(m.shape(1))});
        auto r = res.mutable_unchecked<2>();
        for (size_t i = 0; i < m.shape(0); ++i)
        {
            for (size_t j = 0; j < m.shape(1); ++j)
            {
                r(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j)) = m(i, j);
            }
        }
        return res;
    }

    // Binds the discrete variable representation basis hierarchy.  These objects are attached to a
    // primitive_mode_data by dvr_mode(), and are what the default operator dictionary uses to
    // build the "q"/"q^n" and "d1"/"d1T"/"d2"/"d2T" operators of a dvr mode.  The conventions are
    // identical to those of the pyttn.molecules.dvr reference implementation.
    void initialise_dvr_basis(py::module &m)
    {
        using namespace ttns;
        using basis_type = dvr::dvr_basis<double>;

        py::class_<basis_info, std::shared_ptr<basis_info>>(m, "basis_info", R"mydelim(
            The abstract base class of any additional basis information attached to a primitive mode.
        )mydelim");

        py::class_<basis_type, basis_info, std::shared_ptr<basis_type>>(m, "dvr_basis")
            .def("__len__", [](const basis_type &o)
                 { return o.dimen(); })
            .def_property_readonly("npoints", [](const basis_type &o)
                                   { return o.dimen(); }, R"mydelim(
                :returns: The number of DVR points
                :rtype: int
            )mydelim")
            .def_property_readonly("kind", [](const basis_type &o)
                                   { return o.kind(); }, R"mydelim(
                :returns: The name of the DVR family
                :rtype: str
            )mydelim")
            .def("grid", [](const basis_type &o)
                 { return vector_to_numpy(o.grid()); }, R"mydelim(
                :returns: The quadrature points of the DVR, of shape (N,)
                :rtype: np.ndarray
            )mydelim")
            .def("weights", [](const basis_type &o)
                 { return vector_to_numpy(o.weights()); }, R"mydelim(
                :returns: The quadrature weights of the DVR, of shape (N,)
                :rtype: np.ndarray
            )mydelim")
            .def("d1", [](const basis_type &o)
                 { linalg::matrix<double> mat; o.d1q(mat); return matrix_to_numpy(mat); }, R"mydelim(
                :returns: The DVR representation of the first derivative operator, of shape (N, N)
                :rtype: np.ndarray
            )mydelim")
            .def("d2", [](const basis_type &o)
                 { linalg::matrix<double> mat; o.d2q(mat); return matrix_to_numpy(mat); }, R"mydelim(
                :returns: The DVR representation of the second derivative operator, of shape (N, N)
                :rtype: np.ndarray
            )mydelim")
            .def("__repr__", [](const basis_type &o)
                 { return o.kind() + std::string("_dvr(N=") + std::to_string(o.dimen()) + std::string(")"); })
            .doc() = R"mydelim(
              A one dimensional discrete variable representation.
            )mydelim";

        using hermite_type = dvr::hermite_dvr<double>;
        py::class_<hermite_type, basis_type, std::shared_ptr<hermite_type>>(m, "hermite_dvr")
            .def(py::init([](size_t npoints, double q0, py::object scale, py::object mass, py::object omega)
                          {
                double s = 1.0;
                if (!scale.is_none())
                {
                    s = scale.cast<double>();
                }
                else if (!mass.is_none() && !omega.is_none())
                {
                    s = std::sqrt(mass.cast<double>() * omega.cast<double>());
                }
                else if (!mass.is_none() || !omega.is_none())
                {
                    throw std::runtime_error("specify either scale, or both mass and omega, for a hermite DVR");
                }
                return std::make_shared<hermite_type>(npoints, q0, s); }),
                 py::arg("npoints"), py::arg("q0") = 0.0, py::arg("scale") = py::none(), py::arg("mass") = py::none(), py::arg("omega") = py::none(),
                 R"mydelim(
                Constructs the harmonic oscillator (Gauss-Hermite) DVR of an unbounded coordinate

                :param npoints: The number of DVR points
                :type npoints: int
                :param q0: The centre of the reference oscillator. Defaults to 0
                :type q0: float, optional
                :param scale: The inverse length parameter of the reference oscillator.  Defaults to None, in which case it is taken from mass and omega, or set to 1
                :type scale: float, optional
                :param mass: The reduced mass of the coordinate. Defaults to None
                :type mass: float, optional
                :param omega: The angular frequency of the reference oscillator. Defaults to None
                :type omega: float, optional
            )mydelim")
            .def_property_readonly("q0", [](const hermite_type &o)
                                   { return o.q0(); }, "The centre of the reference oscillator")
            .def_property_readonly("scale", [](const hermite_type &o)
                                   { return o.scale(); }, "The inverse length parameter of the reference oscillator");

        using sine_type = dvr::sine_dvr<double>;
        py::class_<sine_type, basis_type, std::shared_ptr<sine_type>>(m, "sine_dvr")
            .def(py::init([](size_t npoints, double a, double b)
                          { return std::make_shared<sine_type>(npoints, a, b); }),
                 py::arg("npoints"), py::arg("a"), py::arg("b"),
                 R"mydelim(
                Constructs the particle-in-a-box (sine) DVR of a coordinate confined to [a, b]

                :param npoints: The number of DVR points
                :type npoints: int
                :param a: The lower end of the box
                :type a: float
                :param b: The upper end of the box
                :type b: float
            )mydelim")
            .def_property_readonly("a", [](const sine_type &o)
                                   { return o.a(); }, "The lower end of the box")
            .def_property_readonly("b", [](const sine_type &o)
                                   { return o.b(); }, "The upper end of the box");

        using legendre_type = dvr::legendre_dvr<double>;
        py::class_<legendre_type, basis_type, std::shared_ptr<legendre_type>>(m, "legendre_dvr")
            .def(py::init([](size_t npoints)
                          { return std::make_shared<legendre_type>(npoints); }),
                 py::arg("npoints"),
                 R"mydelim(
                Constructs the Gauss-Legendre DVR of a coordinate confined to [-1, 1]

                :param npoints: The number of DVR points
                :type npoints: int
            )mydelim");

        using exponential_type = dvr::exponential_dvr<double>;
        py::class_<exponential_type, basis_type, std::shared_ptr<exponential_type>>(m, "exponential_dvr")
            .def(py::init([](size_t npoints, double length, double origin)
                          { return std::make_shared<exponential_type>(npoints, length, origin); }),
                 py::arg("npoints"), py::arg("length") = 2.0 * M_PI, py::arg("origin") = 0.0,
                 R"mydelim(
                Constructs the periodic (exponential) DVR of an angular coordinate

                :param npoints: The number of DVR points, which must be odd
                :type npoints: int
                :param length: The period of the coordinate. Defaults to 2*pi
                :type length: float, optional
                :param origin: The lower end of the period. Defaults to 0
                :type origin: float, optional
            )mydelim")
            .def_property_readonly("length", [](const exponential_type &o)
                                   { return o.length(); }, "The period of the coordinate")
            .def_property_readonly("origin", [](const exponential_type &o)
                                   { return o.origin(); }, "The lower end of the period");
    }
} // namespace

void initialise_system_info(py::module &m)
{
    using namespace ttns;
    py::enum_<mode_type>(m, "mode_type", py::arithmetic(), "The type of a mode")
        .value("fermion_mode", mode_type::FERMION_MODE, "Flag for setting a mode to be a fermion")
        .value("boson_mode", mode_type::BOSON_MODE, "Flag for setting a mode to be a boson")
        .value("spin_mode", mode_type::SPIN_MODE, "Flag for setting a mode to be a spin degree of freedom")
        .value("tls_mode", mode_type::QUBIT_MODE, "Flag for setting a mode to be a two-level system degree of freedom")
        .value("generic_mode", mode_type::GENERIC_MODE, "Flag for setting a mode to be an unknown generic mode")
        .value("nlevel_mode", mode_type::NLEVEL_MODE, "Flag for setting a mode to be an unknown generic mode")
        .value("dvr_mode", mode_type::DVR_MODE, "Flag for setting a mode to be discretised by a discrete variable representation")
        .def("__str__", [](const mode_type &o)
             {std::stringstream oss;   oss << o; return oss.str(); });

    initialise_dvr_basis(m);

    py::class_<primitive_mode_data>(m, "primitive_mode_data")
        .def(py::init(), "Constructs an empty primitive_mode_data object")
        .def(py::init<size_t>(), R"mydelim(
            Constructs a primitive_mode_data object with a generic_mode mode_type of a given dimensionality

            :param d: Local Hilbert space dimension of mode
            :type d: int
        )mydelim")

        .def(py::init<size_t, mode_type>(), R"mydelim(
            Constructs a primitive_mode_data object with a given mode_type of a given dimensionality

            :param d: Local Hilbert space dimension of mode
            :type d: int       
            :param type: The type of the mode
            :type type: mode_type                              
        )mydelim")
        .def(py::init<const primitive_mode_data &>(), R"mydelim(
            Copy constructs a primitive_mode_data object from another primitive_mode_data object

            :param other: The other primitive mode data type
            :type other: primitive_mode_data
        )mydelim")
        .def("assign", [](primitive_mode_data &self, const primitive_mode_data &o)
             { self = o; }, R"mydelim(
                Assign the value of the primitive_mode_data object from another primitive_mode_data object
        
                :param in: The input primitive mode data
                :type in: primitive_mode_data
        )mydelim")
        .def("__copy__", [](const primitive_mode_data &o)
             { return primitive_mode_data(o); })
        .def("__deepcopy__", [](const primitive_mode_data &o, py::dict)
             { return primitive_mode_data(o); }, py::arg("memo"))
        .def("fermionic", &primitive_mode_data::fermionic, R"mydelim(
            :returns: whether the mode is fermionic
            :rtype: bool
        )mydelim")
        .def("__str__", [](const primitive_mode_data &o)
             {std::stringstream oss;   oss << o; return oss.str(); })

#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const primitive_mode_data & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](primitive_mode_data & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const primitive_mode_data& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<primitive_mode_data>(t);}
         ))  
#endif  

        .def_property("type", static_cast<const mode_type &(primitive_mode_data::*)() const>(&primitive_mode_data::type), [](primitive_mode_data &o, mode_type i)
                      { o.type() = i; }, "The type of the mode. That is whether it is fermionic, bosonic, spin, tls, generic.")
        .def_property_readonly("basis", [](const primitive_mode_data &o)
                               { return o.info(); }, R"mydelim(
                The additional basis information attached to the mode, or None if it has none.  For a dvr mode this is the dvr_basis object it was constructed from.

                :returns: The basis information
                :rtype: basis_info or None
        )mydelim")
        .def_property("lhd", static_cast<const size_t &(primitive_mode_data::*)() const>(&primitive_mode_data::lhd), [](primitive_mode_data &o, size_t i)
                      { o.lhd() = i; }, R"mydelim(
                Return the local Hilbert space dimension of the composite mode.  This is the product of the local Hilbert space dimensions of the primitive modes

                :returns: The Local Hilbert Space Dimension
                :rtype: int
        )mydelim")
        .doc() = R"mydelim(
          A class for handling information about the primitive modes making up a system

          :param `*args`: A variable length list of arguments. Valid options are
              
              - none - in this case we call the default constructor of the primitive_mode_data objcet.
              - **d** (int) - Construct a primitive_mode_data object with a generic_mode mode_type with a Local Hilbert space dimension of d
              - **d** (int),  **type** (:class:`mode_type`) -  Construct a primitive_mode_data object with a type mode_type with a Local Hilbert space dimension of d
              - **other** (:class:`primitive_mode_data`) - Copy constructs a primitive_mode_data object from another primitive_mode_data object

          :type `*args`: [Arguments (variable number and type)]
        )mydelim";

    py::class_<mode_data>(m, "mode_data")
        .def(py::init(), "Default construct an empty mode data object.")
        .def(py::init<size_t>(), R"mydelim(
            Construct a mode data object consisting of a single generic primitive mode with a given local Hilbert space dimension

            :param d: Local Hilbert Space dimension
            :type d: int        )mydelim")
        .def(py::init<size_t, mode_type>(), R"mydelim(
            Construct a mode data object consisting of a single mode primitive mode with a given local Hilbert space dimension

            :param d: Local Hilbert Space dimension
            :type d: int
            :param type: The type of mode to construct
            :type type: mode_type
        )mydelim")

        .def(py::init<const mode_data &>(), R"mydelim(
            Construct a mode data object from another mode data object

            :param data: The mode data object to construct from
            :type data: mode_data
        )mydelim")

        .def(py::init<const primitive_mode_data &>(), R"mydelim(
            Construct a mode data object consisting of a single primitive mode 

            :param data: The value of the primitive mode to use
            :type data: primitive_mode_data
        )mydelim")

        .def(py::init<const std::vector<primitive_mode_data> &>(), R"mydelim(
            Construct a mode data object from a vector of primitive_mode_data objects 

            :param data: A list of primitive mode data objects that form the composite mode
            :type data: list[primitive_mode_data]
        )mydelim")

        .def("assign", [](mode_data &self, const mode_data &o)
             { self = o; }, R"mydelim(
            Assign the value of the mode data object from another mode data object

            :param data:  The mode data object used to assing this value
            :type data: mode_data
        )mydelim")
        .def("assign", [](mode_data &self, const primitive_mode_data &o)
             { self = o; }, R"mydelim(
            Assign the value of the mode data object so that it contains a single primitive mode data object

            :param data: The primitive mode data object used to assing this value
            :type data: primitive_mode_data
        )mydelim")

        .def("assign", [](mode_data &self, const std::vector<primitive_mode_data> &o)
             { self = o; }, R"mydelim(
            Assign the value of the mode data object so that it contains a list single primitive mode data object

            :param data: The list of primitive_mode_data objects used to set the value of this object.
            :type data: list[primitive_mode_data]
        )mydelim")

        .def("append", static_cast<void (mode_data::*)(const primitive_mode_data &)>(&mode_data::append), R"mydelim(
            Append a primitive mode to the current mode

            :param data: The primitive mode information to append to this object
            :type data: primitive_mode_data
        )mydelim")
        .def("__len__", &mode_data::nmodes, R"mydelim(
            :returns: The number of primitive modes in the composite mode
            :rtype: int
        )mydelim")
        .def("nmodes", &mode_data::nmodes, R"mydelim(
            :returns: The number of primitive modes in the composite mode
            :rtype: int
        )mydelim")
        .def("__getitem__", static_cast<primitive_mode_data &(mode_data::*)(size_t)>(&mode_data::operator[]), py::return_value_policy::reference, py::keep_alive<0, 1>(),
             R"mydelim(
                :param i: The index of the mode to access
                :type i: int

                :return: The primitive_mode_data object in location i
                :rtype:  primitive_mode_data
        )mydelim")
        .def("__setitem__", [](mode_data &o, size_t i, const primitive_mode_data &mode)
             { o[i] = mode; },
             R"mydelim(
            Set the value of the primitive_mode_data object at position i in the mode_data object

            :param i: The index of the mode to acces
            :type i : int
            :param mode: The primitive_mode_data object used to construct the new mode
            :type mode: primitive_mode_data

        )mydelim")

        .def("append", static_cast<void (mode_data::*)(const mode_data &)>(&mode_data::append), R"mydelim(
            Append all primitive modes contained in another mode data object to the current mode

            :param data: The mode data object containing a list of primitive modes to append to this object
            :type data: mode_data
        )mydelim")

        .def("__copy__", [](const mode_data &o)
             { return mode_data(o); })
        .def("__deepcopy__", [](const mode_data &o, py::dict)
             { return mode_data(o); }, py::arg("memo"))
        .def("__str__", [](const mode_data &o)
             {std::stringstream oss;   oss << o; return oss.str(); })

#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const mode_data & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](mode_data & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const mode_data& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<mode_data>(t);}
         ))  
#endif  

        .def("liouville_space", &mode_data::liouville_space, R"mydelim(
            Constructs a new mode_data object that corresponds to a Liouville space representation of this object.  This is done
            by taking each mode and appending a dual space operator following this mode of the same type. 

            :returns: Liouville space mode_data object
            :rtype: mode_data
        )mydelim")

        .def("contains_fermion", &mode_data::contains_fermion, R"mydelim(
            :returns: whether a mode is fermionic
            :rtype: bool
        )mydelim")
        .def("lhd", static_cast<size_t (mode_data::*)() const>(&mode_data::lhd), R"mydelim(
            Return the local Hilbert space dimension of the composite mode.  This is the product of the local Hilbert space dimensions of the primitive modes

            :returns:  The Local Hilbert Space Dimension
            :rtype: int
        )mydelim")
        .doc() = R"mydelim(
          A class for handling information about composite modes used to represent the system information. 
          This class stores a set of primitive_mode_data defining each individual mode that forms this composite,
          and provides several helper functions for determining the properties of the underlying modes. 

          :param `*args`: A variable length list of arguments. Valid options are
            - none - in this case we call the default constructor of the mode_data objcet.
            - **d** (int) - Construct a mode_data object with a generic_mode mode_type with a Local Hilbert space dimension of d
            - **d** (int),  **type** (:class:`mode_type`) -  Construct a mode_data object with a type mode_type with a Local Hilbert space dimension of d
            - **other** (:class:`mode_data`) - Copy constructs a mode_data object from another mode_data object
            - **other** (:class:`primitive_mode_data`) - Constructs a mode_data object containing a single primitive_mode_data object
            - **other** (list[:class:`primitive_mode_data`]) - Constructs a mode_data object containing a list of primitive_mode_data object

          :type `*args`: [Arguments (variable number and type)]
        )mydelim";

    m.def("fermion_mode", &fermion_mode, R"mydelim(
      Create a new mode_data object for a mode with Fermionic Exchange Statistics

      :returns: fermionic mode data object
      :rtype: mode_data
      )mydelim");
    m.def("boson_mode", &boson_mode, R"mydelim(
      Create a new mode_data object for a mode with Fermionic Exchange Statistics

      :param N: The local Hilbert space dimension to use for the mode
      :type N: int

      :returns: bosonic mode data object
      :rtype: mode_data
      )mydelim");

    m.def("qubit_mode", &qubit_mode, R"mydelim(
      Create a new mode_data object for a qubit.  That is a two level system that Pauli operators can act upon

      :returns: qubit mode data object
      :rtype: mode_data
      )mydelim");
    m.def("tls_mode", &qubit_mode, R"mydelim(
      Create a new mode_data object for a qubit.  That is a two level system that Pauli operators can act upon

      :returns: qubit mode data object
      :rtype: mode_data
      )mydelim");
    m.def("spin_mode", &spin_mode, R"mydelim(
      Create a new mode_data object for a spin-(N-1)/2 

      :param N: The local Hilbert space dimension to use for the mode
      :type N: int

      :returns: spin mode data object
      :rtype: mode_data
      )mydelim");
    m.def("generic_mode", &generic_mode, R"mydelim(
      Create a new genric mode mode_data object with arbitrary Hilbert space dimension.  When using such a mode it is necessary
      for the user to define all operators acting on this mode.

      :param N: The local Hilbert space dimension to use for the mode
      :type N: int

      :returns: generic mode data object
      :rtype: mode_data
      )mydelim");
    m.def("dvr_mode", &dvr_mode, py::arg("basis"), R"mydelim(
      Create a new primitive_mode_data object for a mode discretised by a discrete variable representation.
      The local Hilbert space dimension is the number of DVR points, and the basis is stored on the mode
      so that the default operator dictionary can build its "q", "q^n", "d1", "d1T", "d2" and "d2T" operators.

      :param basis: The DVR basis defining the mode
      :type basis: dvr_basis

      :returns: dvr mode data object
      :rtype: primitive_mode_data
      )mydelim");
    m.def("nlevel_mode", &nlevel_mode, R"mydelim(
      Create a new nlevel system mode mode_data object with arbitrary Hilbert space dimension.  When using such a mode it is necessary
      for the user to define all operators acting on this mode.

      :param N: The local Hilbert space dimension to use for the mode
      :type N: int

      :returns: nlevel mode data object
      :rtype: mode_data
      )mydelim");
    py::class_<system_modes>(m, "system_modes")
        .def(py::init(), "Construct an empty system_modes object.")
        .def(py::init<size_t>(), R"mydelim(
            Construct a system_modes object containing N modes

            :param N: The number of modes defining the system
            :type N: int
        )mydelim")

        .def(py::init<size_t, size_t>(), R"mydelim(
            Construct a system_modes object containing N modes, where each mode is a generic mode of sizes d

            :param N: The number of modes defining the system
            :type N: int                            
            :param d:The local Hilbert space dimension of the modes
            :type d: int
        )mydelim")

        .def(py::init<size_t, size_t, const std::vector<size_t> &>(), R"mydelim(
            Construct a system_modes object containing N modes, where each mode is a generic mode of sizes d.  Additionally
            provide a user defined ordering of the modes

            :param N: The number of modes defining the system
            :type N: int                            
            :param d:The local Hilbert space dimension of the modes
            :type d: int
            :param ordering: The ordering of modes
            :type ordering: list[int]
        )mydelim")
        .def(py::init<const system_modes &>(), R"mydelim(
            Copy construct the system mode from another system mode

            :param other: The other system_modes object
            :type other: system_modes
        )mydelim")
        .def(py::init<const primitive_mode_data &>(), R"mydelim(
            Construt a system containing one primitive mode 

            :param mode: The single primitive mode information
            :type mode: primitive_mode_data
        )mydelim")
        .def(py::init<const mode_data &>(), R"mydelim(
            Construct a system containing one composite mode 

            :param mode: The single composite mode information
            :type mode: mode_data
        )mydelim")
        .def(py::init<const std::vector<mode_data> &>(), R"mydelim(

            Construct a system from a vector of modes 
            :param mode: The list of composite mode information
            :type mode: list[mode_data]
        )mydelim")
        .def(py::init<const std::vector<mode_data> &, const std::vector<size_t> &>(), R"mydelim(
            Construct a system from a vector of modes and user defined mode ordering

            Construct a system from a vector of modes 
            :param mode: The list of composite mode information
            :type mode: list[mode_data]
            :param ordering: The ordering of modes
            :type ordering: list[int]
        )mydelim")
        .def("assign", [](system_modes &self, const system_modes &o)
             { self = o; }, R"mydelim(
            Assign the value of the system_modes object from another system mode

            :param other: The other system_modes object
            :type other: system_modes        
            )mydelim")
        .def("__copy__", [](const system_modes &o)
             { return system_modes(o); })
        .def("__deepcopy__", [](const system_modes &o, py::dict)
             { return system_modes(o); }, py::arg("memo"))
        .def("nmodes", &system_modes::nmodes, R"mydelim(
            :returns: The number of composite modes in the system
            :rtype: int
        )mydelim")
        .def("nprimitive_modes", &system_modes::nprimitive_modes, R"mydelim(
            :returns: The number of primitive modes in the system
            :rtype: int
        )mydelim")
        .def("resize", &system_modes::resize, R"mydelim(
            Resize the internal buffers so that the system_modes object can contain N modes

            :param N: The number of composite modes the system is allowed to contain
            :type N: int
        )mydelim")
        .def("clear", &system_modes::clear, "Deallocate all internal storage of the system modes object")
        .def("liouville_space", &system_modes::liouville_space, R"mydelim(
            Constructs a new system_modes object that corresponds to a Liouville space representation of this object.  This is done
            by taking each mode and appending a dual space operator following this mode of the same type. 

            :returns: Liouville space system_modes object
            :rtype: system_modes
        )mydelim")

        .def("append", &system_modes::append_system, R"mydelim(
            Append the set of modes contained in the system_modes object to the back of this system.  This function preserves the ordering
            of the modes in the two system objects but shifts the index in the new modes so that they occur after the current modes

            :param sys: The new system modes to append to the end of this object
            :type sys: system_modes
        )mydelim")

        .def("contains_fermion", &system_modes::contains_fermion, R"mydelim(
            :returns: whether a mode is fermionic
            :rtype: bool
        )mydelim")

        .def("add_mode", static_cast<void (system_modes::*)(const primitive_mode_data &)>(&system_modes::add_mode), R"mydelim(
            Append a new mode to the end of the system constructed from a single primitive_mode_data

            :param mode: The mode to append
            :type mode: primitive_mode_data
        )mydelim")

        .def("add_mode", static_cast<void (system_modes::*)(const primitive_mode_data &, size_t)>(&system_modes::add_mode), R"mydelim(
            Append a new mode to the end of the system constructed from a single primitive_mode_data.  Providing and integer giving the index of this new mode in the system

            :param mode: The mode to append
            :type mode: primitive_mode_data
            :param index: The index of this mode
            :type index: int
        )mydelim")

        .def("add_mode", static_cast<void (system_modes::*)(const mode_data &)>(&system_modes::add_mode), R"mydelim(
            Append a new mode to the end of the system specified in a mode_data object.

            :param mode: The mode to append
            :type mode: mode_data        
            )mydelim")
        .def("add_mode", static_cast<void (system_modes::*)(const mode_data &, size_t)>(&system_modes::add_mode), R"mydelim(
            Append a new mode to the end of the system specified in a mode_data object.  Providing and integer giving the index of this new mode in the system
            
            :param mode: The mode to append
            :type mode: mode_data       
            :param index: The index of this mode
            :type index: int
        )mydelim")
        .def("__str__", [](const system_modes &o)
             {std::stringstream oss;   oss << o; return oss.str(); })
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const system_modes & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](system_modes & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const system_modes& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<system_modes>(t);}
         ))  
#endif  


        .def("__len__", &system_modes::nmodes, R"mydelim(
            :returns: The number of composite modes in the system
            :rtype: int
        )mydelim")
        .def("__getitem__", static_cast<mode_data &(system_modes::*)(size_t)>(&system_modes::operator[]), py::return_value_policy::reference, py::keep_alive<0, 1>(),
             R"mydelim(
                :Parameters:    - **i** (int) - The index of the mode to access

                :Returns:       The mode_data object in location i
                :Return Type:   :class:`mode_data`
        )mydelim")
        .def("__setitem__", [](system_modes &o, size_t j, const mode_data &i)
             { o[j] = i; },
             R"mydelim(
                Set the value of the mode data object at position i to the mode_data object specified by mode

                :param i: The index of the mode to access
                :type i: int
                :param mode: The new value to set this mode to
                :type mode: mode_data

        )mydelim")
        .def("__setitem__", [](system_modes &o, size_t j, const primitive_mode_data &i)
             { o[j] = i; },
             R"mydelim(
                Set the value of the mode data object at position i to the mode_data object containing a single primitive mode defined by the variable mode
                :param i: The index of the mode to access
                :type i: int
                :param mode: The new value to set this mode to
                :type mode: primitive_mode_data

        )mydelim")
        .def("__setitem__", [](system_modes &o, size_t j, const std::vector<primitive_mode_data> &i)
             { o[j] = i; },
             R"mydelim(
                Set the value of the mode data object at position i to the mode_data object containing a list of primitive mode defined by the variable mode
                :param i: The index of the mode to access
                :type i: int
                :param mode: The new value to set this mode to
                :type mode: iist[primitive_mode_data]

        )mydelim")
        .def("mode_dimensions", [](const system_modes &o)
             {
                std::vector<size_t> dims;
                o.get_mode_dimensions(dims);
                return dims; },
             R"mydelim(
                Returns a list containing the local Hilbert space dimensions of each mode in the system.
                :Returns:       The local Hilbert space dimensions of each mode of the system
                :Return Type:   list(int)
        )mydelim")
        .def("mode", static_cast<const mode_data &(system_modes::*)(size_t) const>(&system_modes::mode), py::return_value_policy::reference, py::keep_alive<0, 1>(),
             R"mydelim(
                Returns a reference to the mode_data object at position i

                :Parameters:    - **i** (int) - The index of the mode to access

                :Returns:       A reference to the mode_data object in location i
                :Return Type:   :class:`mode_data`
        )mydelim")
        .def("primitive_mode", static_cast<const primitive_mode_data &(system_modes::*)(size_t) const>(&system_modes::primitive_mode), py::return_value_policy::reference, py::keep_alive<0, 1>(),
             R"mydelim(
                Returns a reference to the ith primitive_mode_data object in the system

                :Parameters:    - **i** (int) - The index of the mode to access

                :Returns:       A reference to the primitive_mode_data object in location i
                :Return Type:   :class:`primitive_mode_data`
        )mydelim")
        .def("set_primitive_mode", [](system_modes &o, size_t i, const primitive_mode_data &d)
             { o.primitive_mode(i) = d; },
             R"mydelim(
                Set the value of the ith primitive mode to the mode_data in the system.  This does not necessarily correspond to a primitive mode in the ith composite mode

                :param i: The index of the primitive mode to access
                :type i: int
                :param mode: A list primitive_mode_data object used to construct the new mode
                :type mode: list[:class:`primitive_mode_data`]

        )mydelim")
        .def("as_combined_mode", &system_modes::as_combined_mode, R"mydelim(
            Constructs a single combined mode_data object from the system_modes object

            :returns: The composite mode containing all primitive modes in this system
            :rtype: mode_data
        )mydelim")
        .def("mode_index", [](const system_modes &o, size_t i)
             { return o.mode_index(i); })
        .def("primitive_mode_index", [](const system_modes &o, size_t i)
             { return o.primitive_mode_index(i); })
        .def_property("mode_indices", &system_modes::mode_indices, &system_modes::set_mode_indices, "The user defined mode ordering for each of the modes in the system")
        .doc() = R"mydelim(
          A class for handling the specification of all modes in the system.  This stores a list of each composite mode and an
          optional user supplied ordering of the modes

          :param `*args`: A variable length list of arguments. Valid options are
              
              - none - in this case we call the default constructor of the system_modes object.
              - **N** (int) - Construct a system_modes object containing N modes
              - **N** (int), **d** (int) -  Construct a system_modes object containing N modes, where each mode is a generic mode of sizes d
              - **N** (int), **d** (int), **ordering** (list[int]) -  Construct a system_modes object containing N modes, where each mode is a generic mode of sizes d.  Additionally provide a user defined ordering of the modes
              - **other** (:class:`system_modes`) - Copy constructs a system_modes object from another system_modes object
              - **other** (:class:`primitive_mode_data`) - Constructs a system_modes object containing a single primitive mode
              - **other** (:class:`mode_data`) - Construct a system_modes object containing a single composite mode
              - **other** (list[:class:`mode_data`]) - Constructs a system_modes object from a list of composite modes
              - **other** (list[:class:`mode_data`]), **ordering** (list[int]) - Constructs a system_modes object from a list of composite modes.  Additionally provide a user defined ordering of the modes

          :type `*args`: [Arguments (variable number and type)]
        )mydelim";

    m.def("combine_systems", &combine_systems, R"mydelim(
      A function for creating a new system_modes object by composing two system_modes objects together.  This
      function appends the second system_modes objects modes to the first and additionally, where user defined
      mode orderings have been specified, shifts the ordering of the modes correspond to the second object. By 
      the number of modes in the first object.

      :param sysA: The first system mode variable
      :type sysA: system_modes
      :param sysB: The second system mode variable
      :type sysB: system_modes

      :returns: The combined system_modes object.
      :rtype: system_modes

        )mydelim");
}