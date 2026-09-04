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

#ifndef PYTHON_BINDING_TTNS_TTN_TO_SOP_TPP
#define PYTHON_BINDING_TTNS_TTN_TO_SOP_TPP

#include "ttn_to_sop.hpp"

namespace py = pybind11;

// Converts a {leaf index: 2-D numpy array} dict into the per leaf transform map stored by
// ttn_to_sop_options, and back.  The arrays are copied, so a later mutation of the numpy array
// does not silently change the options object.
template <typename T>
void leaf_transform_from_dict(const py::dict &d, std::map<std::size_t, linalg::matrix<T>> &res)
{
    res.clear();
    for (const auto &item : d)
    {
        std::size_t key = item.first.cast<std::size_t>();
        py::buffer b = item.second.cast<py::buffer>();
        linalg::matrix<T> mat;
        using converter = linalg::pybuffer_converter<linalg::blas_backend>;
        try
        {
            converter::template copy_to_tensor<T, 2>(b, mat);
        }
        catch (const std::exception &ex)
        {
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to set a ttn_to_sop_options leaf transform.  Failed to convert the matrix.");
        }
        ASSERT(mat.shape(0) == mat.shape(1), "Failed to set a ttn_to_sop_options leaf transform.  The matrix must be square.");
        res[key] = mat;
    }
}

template <typename T>
py::dict leaf_transform_to_dict(const std::map<std::size_t, linalg::matrix<T>> &m)
{
    using numpy_type = typename linalg::numpy_converter<T>::type;
    py::dict res;
    for (const auto &kv : m)
    {
        const auto &mat = kv.second;
        py::array_t<numpy_type> arr({static_cast<py::ssize_t>(mat.shape(0)), static_cast<py::ssize_t>(mat.shape(1))});
        auto r = arr.template mutable_unchecked<2>();
        for (std::size_t i = 0; i < mat.shape(0); ++i)
        {
            for (std::size_t j = 0; j < mat.shape(1); ++j)
            {
                r(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j)) = static_cast<numpy_type>(mat(i, j));
            }
        }
        res[py::cast(kv.first)] = arr;
    }
    return res;
}

inline void initialise_ttn_to_sop_report(py::module &m)
{
    using namespace ttns;
    py::class_<ttn_to_sop_report>(m, "ttn_to_sop_report", "Reports how many sum-of-products terms a ttn_to_sop() promotion produced, and how many were pruned by tol.")
        .def(py::init<>())
        .def_readonly("total_terms", &ttn_to_sop_report::total_terms, "Total number of sum-of-products terms in the promoted operator, summed over every node.")
        .def_readonly("total_terms_dropped", &ttn_to_sop_report::total_terms_dropped, "Total number of internal-node tensor entries dropped by ttn_to_sop_options.tol during the sparse expansion.")
        .def("__repr__", [](const ttn_to_sop_report &r)
             { return "ttn_to_sop_report(total_terms=" + std::to_string(r.total_terms) + ", total_terms_dropped=" + std::to_string(r.total_terms_dropped) + ")"; });
}

// ms_ttn_to_sop_report is likewise plain (non-templated) - register once.
inline void initialise_ms_ttn_to_sop_report(py::module &m)
{
    using namespace ttns;
    py::class_<ms_ttn_to_sop_report>(m, "ms_ttn_to_sop_report", "Reports how many sum-of-products terms an ms_ttn_to_sop() promotion produced across every (i,j) block, and how many were pruned by tol.")
        .def(py::init<>())
        .def_readonly("blocks", &ms_ttn_to_sop_report::blocks, "One ttn_to_sop_report per (i,j) block, row-major (nset*nset entries).")
        .def_readonly("total_terms", &ms_ttn_to_sop_report::total_terms, "Total number of sum-of-products terms across every block.")
        .def_readonly("total_terms_dropped", &ms_ttn_to_sop_report::total_terms_dropped, "Total number of entries dropped by tol across every block.")
        .def("__repr__", [](const ms_ttn_to_sop_report &r)
             { return "ms_ttn_to_sop_report(total_terms=" + std::to_string(r.total_terms) + ", total_terms_dropped=" + std::to_string(r.total_terms_dropped) + ")"; });
}

// The backend-generic half of the ttn->sop surface: everything that acts on an already
// built sop_operator/multiset_sop_operator rather than on a ttn.  Registered for every
// backend.  ttn_to_sop()/ms_ttn_to_sop() themselves live in init_ttn_to_sop_from_ttn
// below and are blas-only.
template <typename T, typename backend>
void init_ttn_to_sop_materialise(py::module &m)
{
    using namespace ttns;

    using sop_type = sop_operator<T, backend>;
    using ms_sop_type = multiset_sop_operator<T, backend>;
    (void)sizeof(sop_type);
    m.def(
        "combine", [](const sop_type &A, const sop_type &B)
        { return combine(A, B); },
        py::arg("A"), py::arg("B"),
        R"mydelim(
          Returns a new sop_operator representing A + B. A and B must share the same tree topology 

          :param A: The first operand.
          :type A: sop_operator_complex
          :param B: The second operand.
          :type B: sop_operator_complex
          :returns: A new operator representing A + B.
          :rtype: sop_operator_complex
          )mydelim");

    m.def("to_sparse_ttno", &to_sparse_ttno<T, backend>, py::arg("A"),
          R"mydelim(
          Expands every dense section of A back into a sparse sum-of-products. 

          :param A: The operator to materialise (fine to call on an already fully sparse operator too - it is returned unchanged).
          :type A: sop_operator_complex
          :returns: An equivalent, fully sparse operator.
          :rtype: sop_operator_complex
          )mydelim");

    m.def("to_dense_ttno", &to_dense_ttno<T, backend>, py::arg("A"),
          R"mydelim(
          Converts a purely sparse sop_operator into an equivalent purely dense one

          :param A: The purely sparse operator to convert.
          :type A: sop_operator_complex
          :returns: An equivalent, fully dense operator.
          :rtype: sop_operator_complex
          :raises RuntimeError: if A is not exactly dense-representable.
          )mydelim");

    m.def("to_sparse_msttno", &to_sparse_msttno<T, backend>, py::arg("A"),
          R"mydelim(
          Expands every dense section of every (row, col) block of A back into the sparse sum-of-products form.

          :param A: The multiset operator to materialise (safe to call on an already fully sparse operator).
          :type A: multiset_sop_operator_complex
          :returns: An equivalent, fully sparse multiset operator.
          :rtype: multiset_sop_operator_complex
          )mydelim");

    m.def("to_dense_msttno", &to_dense_msttno<T, backend>, py::arg("A"),
          R"mydelim(
          Converts every dense section of every (row, col) block of A back into dense form.

          :param A: The purely sparse multiset operator to convert.
          :type A: multiset_sop_operator_complex
          :returns: An equivalent, fully dense multiset operator.
          :rtype: multiset_sop_operator_complex
          :raises RuntimeError: if any block is not exactly dense-representable.
          )mydelim");

    m.def("ms_combine", &ms_combine<T, backend>, py::arg("A"), py::arg("B"),
          R"mydelim(
          Returns a new multiset_sop_operator representing A + B
          
          :param A: The first operand.
          :type A: multiset_sop_operator_complex
          :param B: The second operand.
          :type B: multiset_sop_operator_complex
          :returns: A new multiset operator representing A + B.
          :rtype: multiset_sop_operator_complex
          )mydelim");

    (void)sizeof(ms_sop_type);
}

// The blas-only half.  ttn_to_sop() reads a ttn's node coefficients element by element on
// the host, and ms_ttn_to_sop() takes an ms_ttn_matrix, which only the (blas-only) tci
// bindings register - so neither is instantiated for the cuda backend.
template <typename T, typename backend>
void init_ttn_to_sop_from_ttn(py::module &m, const std::string &label)
{
    using namespace ttns;

    using real_type = typename linalg::get_real_type<T>::type;
    using ttn_type = ttn<T, backend>;
    using sop_type = sop_operator<T, backend>;
    using ms_ttn_matrix_type = ms_ttn_matrix<T, backend>;
    using ms_sop_type = multiset_sop_operator<T, backend>;
    using opts_type = ttn_to_sop_options<T>;

    py::class_<opts_type>(m, (std::string("ttn_to_sop_options_") + label).c_str(), "Options controlling a ttn_to_sop() promotion.")
        .def(py::init<>())
        .def_readwrite("tol", &opts_type::tol,
                        "Relative (per internal-node-column) pruning tolerance applied to the sparse expansion of every internal node's core tensor. "
                        "0 (default) keeps every nonzero entry exactly - a genuine sparse-tensor representation of the dense core, not an approximation.")
        .def_readwrite("max_total_terms", &opts_type::max_total_terms,
                        "Optional guard against accidentally promoting a much larger ttn than intended: 0 (default) = unlimited, building operators of any size; otherwise ttn_to_sop raises rather than building an operator with more than this many total terms.")
        .def_readwrite("dense", &opts_type::dense,
                        "When True, every internal node's core tensor is written directly into a dense storage block instead of being expanded into sparse sum-of-products terms (no term enumeration at all for those nodes; leaves are unaffected). "
                        "DMRG, TDVP, ALS, matrix_element and subspace expansion all act on a dense section directly, for both single-set and multiset (ms_ttn_to_sop) operators; to_sparse_ttno()/to_sparse_msttno() remain available as an equivalent fully sparse form, and are the regression oracle the dense paths are verified against. "
                        "combine()/ms_combine() support fusing a dense=True result with a fully sparse operator directly (in either argument order); combining two dense-bearing operators raises. Not yet combinable with tol > 0 (raises).")
        .def_property(
            "leaf_left", [](const opts_type &o)
            { return leaf_transform_to_dict<T>(o.leaf_left); },
            [](opts_type &o, const py::dict &d)
            { leaf_transform_from_dict<T>(d, o.leaf_left); },
            "Optional per leaf left multiplying matrices, as a dict mapping a leaf (mode) index to a square 2-D numpy array. "
            "Where a leaf has an entry, its promoted diagonal operator diag(col) is replaced by the dense operator leaf_left[lp] diag(col) leaf_right[lp], with a missing side taken to be the identity. "
            "This turns a ttn fitted to a coefficient function g(q) into a kinetic energy term such as D1^T diag(g(q)) D1 without refitting.")
        .def_property(
            "leaf_right", [](const opts_type &o)
            { return leaf_transform_to_dict<T>(o.leaf_right); },
            [](opts_type &o, const py::dict &d)
            { leaf_transform_from_dict<T>(d, o.leaf_right); },
            "Optional per leaf right multiplying matrices, as a dict mapping a leaf (mode) index to a square 2-D numpy array.  See leaf_left.")
        .def("__repr__", [label](const opts_type &o)
             { return std::string("ttn_to_sop_options_") + label + "(tol=" + std::to_string(static_cast<double>(o.tol)) + ", max_total_terms=" + std::to_string(o.max_total_terms) + ", dense=" + (o.dense ? "True" : "False") + ", nleaf_left=" + std::to_string(o.leaf_left.size()) + ", nleaf_right=" + std::to_string(o.leaf_right.size()) + ")"; });

    m.def(
        "ttn_to_sop", [](const ttn_type &A, const opts_type &opt)
        { return ttn_to_sop(A, opt); },
        py::arg("A"), py::arg("options") = opts_type(),
        R"mydelim(
          Promotes a converged ttn (e.g. the result of tree cross interpolation
          fitting a potential energy surface on a grid) directly into a
          sop_operator, for use as a Hamiltonian term in TDVP/DMRG.

          :param A: The converged Tree Tensor Network to promote.
          :type A: ttn_complex
          :param options: Options controlling sparsification and a term-count guard.
          :type options: ttn_to_sop_options_complex, optional
          :returns: The promoted operator.
          :rtype: sop_operator_complex
          )mydelim");
    m.def(
        "ttn_to_sop", [](const ttn_type &A, const opts_type &opt, ttn_to_sop_report &report)
        { return ttn_to_sop(A, opt, &report); },
        py::arg("A"), py::arg("options"), py::arg("report"),
        "As ttn_to_sop(A, options), but also fills report with the resulting term counts.");

    m.def(
        "ms_ttn_to_sop", [](const ms_ttn_matrix_type &V, const opts_type &opt)
        { return ms_ttn_to_sop(V, opt); },
        py::arg("V"), py::arg("options") = opts_type(),
        R"mydelim(
          Promotes an nset x nset matrix of independently (an ms_ttn_matrix) into a multiset_sop_operator

          :param V: The nset x nset matrix of converged potential-surface ttns to promote.
          :type V: ms_ttn_matrix_complex
          :param options: Options controlling sparsification and a term-count guard, applied identically to every block.
          :type options: ttn_to_sop_options_complex, optional
          :returns: The promoted multiset operator.
          :rtype: multiset_sop_operator_complex
          )mydelim");
    m.def(
        "ms_ttn_to_sop", [](const ms_ttn_matrix_type &V, const opts_type &opt, ms_ttn_to_sop_report &report)
        { return ms_ttn_to_sop(V, opt, &report); },
        py::arg("V"), py::arg("options"), py::arg("report"),
        "As ms_ttn_to_sop(V, options), but also fills report with the resulting per-block and total term counts.");

}

template <typename real_type, typename backend>
void initialise_ttn_to_sop_types(py::module &m)
{
    using namespace ttns;
    using complex_type = std::complex<real_type>;

    initialise_ttn_to_sop_report(m);
    initialise_ms_ttn_to_sop_report(m);

#ifdef BUILD_REAL_TTN
    init_ttn_to_sop_from_ttn<real_type, backend>(m, "real");
    init_ttn_to_sop_materialise<real_type, backend>(m);
#endif
    init_ttn_to_sop_from_ttn<complex_type, backend>(m, "complex");
    init_ttn_to_sop_materialise<complex_type, backend>(m);
}

// The cuda counterpart.  The report and options classes are backend-independent C++ types,
// so they are registered once by initialise_ttn_to_sop_types above and must not be
// registered again here - pybind11 rejects a second py::class_ for the same type.
template <typename real_type, typename backend>
void initialise_ttn_to_sop_materialise_types(py::module &m)
{
    using namespace ttns;
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_ttn_to_sop_materialise<real_type, backend>(m);
#endif
    init_ttn_to_sop_materialise<complex_type, backend>(m);
}

#endif // PYTHON_BINDING_TTNS_TTN_TO_SOP_TPP
