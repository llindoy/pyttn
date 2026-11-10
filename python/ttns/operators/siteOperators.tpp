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

#ifndef PYTHON_BINDING_TTNS_SITE_OPERATORS_TPP
#define PYTHON_BINDING_TTNS_SITE_OPERATORS_TPP

#include "product_operator.tpp"


namespace py = pybind11;

// The constructor of a site operator from Args, its mode set when one is given
template <typename siteop, typename... Args>
auto init_with_mode()
{
    return py::init([](Args... args, std::optional<size_t> mode){ auto o = std::make_unique<siteop>(args...); if (mode){o->mode() = *mode;} return o; });
}

template <typename T, typename backend>
void init_site_operators(py::module &m, const std::string &label)
{
    using namespace ttns;
    using prim = ops::primitive<T, backend>;
    using ident = ops::identity<T, backend>;
    using dmat = ops::dense_matrix_operator<T, backend>;
    using spmat = ops::sparse_matrix_operator<T, backend>;
    using diagmat = ops::diagonal_matrix_operator<T, backend>;

    using size_type = typename prim::size_type;
    using real_type = typename prim::real_type;

    using matrix_type = linalg::matrix<T, backend>;
    using matrix_ref = typename prim::matrix_ref;
    using const_matrix_ref = typename prim::const_matrix_ref;
    using vector_ref = typename prim::vector_ref;
    using const_vector_ref = typename prim::const_vector_ref;

    using conv = linalg::pybuffer_converter<backend>;

    using siteop = site_operator<T, backend>;
    using opdict = operator_dictionary<T, backend>;
    // the base primitive operator type
    py::class_<siteop>(m, (std::string("site_operator_") + label).c_str())
        .def(init_with_mode<siteop>(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const siteop &>(), py::arg(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const ident &>(), py::arg(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const dmat &>(), py::arg(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const spmat &>(), py::arg(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const diagmat &>(), py::arg(), py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const sOP &, const system_modes &, bool>(), py::arg(), py::arg(), py::arg("use_sparse") = true, py::arg("mode") = py::none())
        .def(init_with_mode<siteop, const sOP &, const system_modes &, const opdict &, bool>(), py::arg(), py::arg(), py::arg(), py::arg("use_sparse") = true, py::arg("mode") = py::none())

        .def("initialise", static_cast<void (siteop::*)(const sOP &, const system_modes &, bool)>(&siteop::initialise), py::arg(), py::arg(), py::arg("use_sparse") = true)
        .def("initialise", static_cast<void (siteop::*)(const sOP &, const system_modes &, const opdict &, bool)>(&siteop::initialise), py::arg(), py::arg(), py::arg(), py::arg("use_sparse") = true)

        .def("complex_dtype", [](const siteop &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const siteop &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })

        .def("transpose", &siteop::transpose)
        .def("todense", [](const siteop& op){return op.todense();})
        .def("todense", [](const siteop& op, const std::vector<size_type>& mode_dims){return op.todense(mode_dims);})

        .def("clear", &siteop::clear)

        .def("assign", [](siteop &op, const siteop &o)
             { return op = o; })
        .def("assign", [](siteop &op, const ident &o)
             { return op = o; })
        .def("assign", [](siteop &op, const dmat &o)
             { return op = o; })
        .def("assign", [](siteop &op, const spmat &o)
             { return op = o; })
        .def("assign", [](siteop &op, const diagmat &o)
             { return op = o; })

        .def("bind", [](siteop &op, const ident &o)
             { return op.bind(o); })
        .def("bind", [](siteop &op, const dmat &o)
             { return op.bind(o); })
        .def("bind", [](siteop &op, const spmat &o)
             { return op.bind(o); })
        .def("bind", [](siteop &op, const diagmat &o)
             { return op.bind(o); })

        .def("__copy__", [](const siteop &o)
             { return siteop(o); })
        .def("__deepcopy__", [](const siteop &o, py::dict)
             { return siteop(o); }, py::arg("memo"))
        .def("size", &siteop::size)
        .def("is_identity", &siteop::is_identity)
        .def("is_resizable", &siteop::is_resizable)
        .def_property("mode", static_cast<size_t (siteop::*)() const>(&siteop::mode), [](siteop &o, size_t val)
                      { o.mode() = val; })

        .def("resize", &siteop::resize)
        .def("apply", static_cast<void (siteop::*)(const_matrix_ref, matrix_ref)>(&siteop::apply))
        .def("apply", static_cast<void (siteop::*)(const_matrix_ref, matrix_ref, real_type, real_type)>(&siteop::apply))
        .def("apply", static_cast<void (siteop::*)(const_vector_ref, vector_ref)>(&siteop::apply))
        .def("apply", static_cast<void (siteop::*)(const_vector_ref, vector_ref, real_type, real_type)>(&siteop::apply))
        .def("__str__", &siteop::to_string)
        .def("backend", [](const siteop &)
             { return linalg::traits<backend>::label(); })
    #ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const siteop & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](siteop & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const siteop& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<siteop>(t);}
         ))  
#endif  
             
             ;

    // the base primitive operator type
    py::class_<prim>(m, (std::string("primitive_") + label).c_str())
        .def("size", &prim::size)
        .def("size", &prim::size)
        .def("size", &prim::size)
        .def("is_identity", &prim::is_identity)
        .def("is_resizable", &prim::is_resizable)
        .def("resize", &prim::resize)
        .def("clone", &prim::clone)
        .def("transpose", &prim::transpose)
        .def("complex_dtype", [](const prim &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const prim &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("__str__", &prim::to_string)
        .def("backend", [](const prim &)
             { return linalg::traits<backend>::label(); });

    // a type for storing a trivial representation of the identity operator
    py::class_<ident, prim>(m, (std::string("identity_") + label).c_str())
        .def(py::init())
        .def(py::init<size_type>())
        .def("complex_dtype", [](const ident &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const ident &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const ident & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](ident & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const ident& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<ident>(t);}
         ))  
#endif  
             
             ;

    // a dense matrix representation of the operator
    py::class_<dmat, prim>(m, (std::string("matrix_") + label).c_str())
        .def(py::init())
        .def(py::init<matrix_type>())
        .def(py::init([](py::buffer &b)
                      {
                    linalg::matrix<T, backend> mat;
                    conv::copy_to_tensor(b, mat);
                    return dmat(mat); }))
        .def("complex_dtype", [](const dmat &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const dmat &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("matrix", &dmat::mat)
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const dmat & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](dmat & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const dmat& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<dmat>(t);}
         ))  
#endif          
        
        ;

    // a csr matrix representation of an operator
    using csr_type = linalg::csr_matrix<T, backend>;
    using index_type = typename csr_type::index_type;
    py::class_<spmat, prim>(m, (std::string("sparse_matrix_") + label).c_str())
        .def(py::init())
        .def(py::init<const std::vector<T> &, const std::vector<index_type> &, const std::vector<index_type> &, size_t>(), py::arg(), py::arg(), py::arg(), py::arg("ncols") = 0)
        .def(py::init<const csr_type &>())
        .def("complex_dtype", [](const spmat &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const spmat &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("matrix", &spmat::mat)
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const spmat & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](spmat & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const spmat& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<spmat>(t);}
         ))  
#endif          
        
        ;

    // a diagonal matrix representation of an operator
    using diag_type = linalg::diagonal_matrix<T, backend>;
    py::class_<diagmat, prim>(m, (std::string("diagonal_matrix_") + label).c_str())
        .def(py::init())
        .def(py::init<const diag_type &>())
        .def(py::init([](py::buffer &b)
                      {
                    diag_type mat;
                    conv::copy_to_diagonal_matrix(b, mat);
                    return diagmat(mat); }))
        .def(py::init<const std::vector<T> &>())
        .def(py::init<const std::vector<T> &, size_t>())
        .def(py::init<const std::vector<T> &, size_t, size_t>())
        .def(py::init<const linalg::tensor<T, 1> &>())
        .def(py::init<const linalg::tensor<T, 1> &, size_t>())
        .def(py::init<const linalg::tensor<T, 1> &, size_t, size_t>())
        .def("complex_dtype", [](const diagmat &)
             { return !std::is_same<T, real_type>::value; })
         .def_property_readonly("dtype", [](const diagmat &){
               if constexpr (std::is_same<T, real_type>::value){return py::dtype::of<real_type>();}
               else{return py::dtype::of<T>();} })
        .def("matrix", &diagmat::mat)
#ifdef CEREAL_LIBRARY_FOUND
         .def("save", 
            [](const diagmat & a, const std::string& ofname, bool as_binary){serialisation_utilities::save_obj(a, ofname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
        .def("load", 
            [](diagmat & a, const std::string& ifname, bool as_binary){serialisation_utilities::load_obj(a, ifname, as_binary);},
            py::arg(), py::arg("as_binary")=true)
         .def(py::pickle(
            [](const diagmat& a){return serialisation_utilities::__getstate__(a);},
            [](py::tuple t){return serialisation_utilities::__setstate__<diagmat>(t);}
         ))  
#endif  
        
        ;
}

template <typename real_type, typename backend>
void initialise_site_operators_types(py::module &m)
{
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_site_operators<real_type, backend>(m, "real");
#endif
    init_site_operators<complex_type, backend>(m, "complex");
}

#endif // PYTHON_BINDING_TTNS_SITE_OPERATORS_HPP
