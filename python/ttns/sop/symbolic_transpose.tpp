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

#ifndef PYTHON_BINDING_TTNS_SOP_SYMBOLIC_TRANSPOSE_TPP
#define PYTHON_BINDING_TTNS_SOP_SYMBOLIC_TRANSPOSE_TPP

#include "symbolic_transpose.hpp"
#include "../../common_bindings.hpp"
#include "../../pyttn_typedef.hpp"

namespace py = pybind11;

template <typename In> struct symbolic_transpose_output{using type = In;};
template <> struct symbolic_transpose_output<ttns::sOP>{using type = ttns::sNBO<std::complex<pyttn_real_type>>;};
template <> struct symbolic_transpose_output<ttns::sPOP>{using type = ttns::sNBO<std::complex<pyttn_real_type>>;};
template <typename In, typename value_type> struct symbolic_transpose_dict_output;
template <template <typename > class Op, typename v1, typename v2> struct symbolic_transpose_dict_output<Op<v1>, v2>{using type = Op<decltype(v1()*v2())>;};
template <typename value_type> struct symbolic_transpose_dict_output<ttns::sOP, value_type>{using type = ttns::sNBO<value_type>;};
template <typename value_type> struct symbolic_transpose_dict_output<ttns::sPOP, value_type>{using type = ttns::sNBO<value_type>;};

template <typename In>
struct bind_symbolic_transpose
{
    static inline void apply (py::class_<ttns::symbolic_transpose>& cls, const char * = nullptr)
    {
        using Out = typename symbolic_transpose_output<In>::type;
        cls.def_static("apply", [](const In& in, const ttns::system_modes& sys){Out out; ttns::symbolic_transpose::apply(in, sys, out); return out;} );
    }
};

// Bundles a dictionary's scalar type and backend into a single type, so that
// bind_symbolic_transpose_dict (needing both, plus the variadic In) can still be driven through
// python_bindings::bind_all, which only supports a single "Fixed" template parameter.
template <typename T, typename Backend>
struct opdict_traits { using value_type = T; using backend_type = Backend; };

template <typename Fixed, typename In>
struct bind_symbolic_transpose_dict
{
    static inline void apply(py::class_<ttns::symbolic_transpose>& cls, const char * = nullptr)
    {
        using namespace ttns;
        using T = typename Fixed::value_type;
        using backend = typename Fixed::backend_type;
        using opdict = operator_dictionary<T, backend>;
        using Out = typename symbolic_transpose_dict_output<In, T>::type;

        cls.def_static("apply", [](const In& in, const opdict& dictin, const ttns::system_modes& sys, opdict& dictout, const std::string& suffix){Out out; ttns::symbolic_transpose::apply(in, dictin, sys, out, dictout, suffix); return out;},
                                py::arg(), py::arg(), py::arg(), py::arg(), py::arg("suffix") = std::string("~"));
    }
};

// Binds every (value_type, In-type) operator_dictionary<T, backend> overload onto an
// already-created symbolic_transpose class - called once per backend that needs it (the plain,
// dictionary-free overloads bound by initialise_symbolic_transpose_types don't depend on backend,
// so they are only ever bound once, regardless of how many backends add dict overloads here).
template <typename backend>
void initialise_symbolic_transpose_dict_types(py::class_<ttns::symbolic_transpose> &cls)
{
    using namespace ttns;
    using real_type = pyttn_real_type;
    using complex_type = std::complex<real_type>;

    python_bindings::bind_all<bind_symbolic_transpose_dict, symbolic_transpose, opdict_traits<real_type, backend>, sOP, sPOP, sNBO<complex_type>, sSOP<complex_type>, SOP<complex_type>, sNBO<real_type>, sSOP<real_type>, SOP<real_type>>(cls);
    python_bindings::bind_all<bind_symbolic_transpose_dict, symbolic_transpose, opdict_traits<complex_type, backend>, sOP, sPOP, sNBO<complex_type>, sSOP<complex_type>, SOP<complex_type>, sNBO<real_type>, sSOP<real_type>, SOP<real_type>>(cls);
}

// Creates the symbolic_transpose class, binds the plain overloads, and the blas_backend
// dictionary overloads.  Returns the class object so a CUDA build can extend it with
// linalg::cuda_backend dictionary overloads too (symbolic_transpose is a single shared class
// with overload resolution across backends, unlike e.g. ttndo_trace's per-backend classes, so
// CUDA support is added onto this same class rather than bound into a separate cuda submodule).
inline py::class_<ttns::symbolic_transpose> initialise_symbolic_transpose_types(py::module &m)
{
    using namespace ttns;
    using real_type = pyttn_real_type;
    using complex_type = std::complex<real_type>;

    auto cls = py::class_<symbolic_transpose>(m, "symbolic_transpose");
    python_bindings::bind_all<bind_symbolic_transpose, symbolic_transpose, sOP, sPOP, sNBO<complex_type>, sSOP<complex_type>, SOP<complex_type>, sNBO<real_type>, sSOP<real_type>, SOP<real_type>>(cls);
    initialise_symbolic_transpose_dict_types<linalg::blas_backend>(cls);
    return cls;
}

#endif // PYTHON_BINDING_TTNS_SOP_SYMBOLIC_TRANSPOSE_TPP
