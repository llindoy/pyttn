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

// ttno_compress_report is a plain (non-templated) struct - register it once.
inline void initialise_ttno_compress_report(py::module &m)
{
    using namespace ttns;
    py::class_<ttno_compress_report>(m, "ttno_compress_report", "Reports what a compress_ttno() rounding did to the operator's bond dimensions, and how much weight it discarded.")
        .def(py::init<>())
        .def_readonly("max_bond_before", &ttno_compress_report::max_bond_before, "Largest operator bond dimension before rounding.")
        .def_readonly("max_bond_after", &ttno_compress_report::max_bond_after, "Largest operator bond dimension after rounding.")
        .def_readonly("total_bond_before", &ttno_compress_report::total_bond_before, "Sum of every operator bond dimension before rounding.")
        .def_readonly("total_bond_after", &ttno_compress_report::total_bond_after, "Sum of every operator bond dimension after rounding.")
        .def_readonly("max_discarded_weight", &ttno_compress_report::max_discarded_weight,
                      "Largest relative discarded weight, sqrt(sum of discarded singular values squared)/(largest singular value), over the root-to-leaf half of the sweep.  "
                      "The rest of the tree is isometric there, so this is the exact relative Hilbert-Schmidt error each bond's truncation introduced.")
        .def_readonly("max_zip_discarded_weight", &ttno_compress_report::max_zip_discarded_weight,
                      "The same measure over the leaf-to-root half, which sees only each subtree's own singular values and so indicates rather than bounds the error.  "
                      "It stays zero unless zip_tol is raised above its default of 0.")
        .def("__repr__", [](const ttno_compress_report &r)
             { return "ttno_compress_report(max_bond_before=" + std::to_string(r.max_bond_before) + ", max_bond_after=" + std::to_string(r.max_bond_after) + ", total_bond_before=" + std::to_string(r.total_bond_before) + ", total_bond_after=" + std::to_string(r.total_bond_after) + ", max_discarded_weight=" + std::to_string(r.max_discarded_weight) + ", max_zip_discarded_weight=" + std::to_string(r.max_zip_discarded_weight) + ")"; });
}

// compress_ttno() and the compressing combine() overload.  Blas-only, for the same reason
// ttn_to_sop() is: the rounding sweep reads the operator's cores out element by element on the
// host.
template <typename T, typename backend>
void init_ttno_compress(py::module &m)
{
    using namespace ttns;

    using real_type = typename linalg::get_real_type<T>::type;
    using sop_type = sop_operator<T, backend>;

    auto make_options = [](real_type tol, std::size_t nbond, bool dense, real_type zip_tol)
    {
        ttno_compress_options<T> opt;
        opt.tol = tol;
        opt.nbond = nbond;
        opt.dense = dense;
        opt.zip_tol = zip_tol;
        return opt;
    };

    m.def(
        "compress_ttno", [make_options](const sop_type &A, real_type tol, std::size_t nbond, bool dense, real_type zip_tol, ttno_compress_report *report)
        { return compress_ttno(A, make_options(tol, nbond, dense, zip_tol), report); },
        py::arg("A"), py::arg("tol") = real_type(0.0), py::arg("nbond") = std::size_t(0), py::arg("dense") = true,
        py::arg("zip_tol") = real_type(0.0), py::arg("report") = py::none(),
        R"mydelim(
          SVD rounding of a sum-of-products operator.

          combine() concatenates term lists, so summing N operators adds their bond dimensions
          with no recompression at all.  This rounds the resulting TTNO back down with the
          standard two-half tree sweep - leaf-to-root orthogonalisation, then a root-to-leaf SVD
          truncation in which every bond is truncated with the rest of the tree isometric, so
          the discarded singular values are the exact Hilbert-Schmidt error.  Sparse, dense and
          mixed operators are all accepted, and the result is an ordinary sop_operator that
          dmrg/tdvp/matrix_element and a further combine() consume directly.

          Rounding cannot preserve time-dependent coefficients, so a time-dependent operator is
          rejected rather than silently frozen at t = 0.  Eshift is carried through unchanged.
          Hermiticity is not structurally guaranteed after a truncation, though the error it
          picks up is of the order of the discarded weight.

          :param A: The operator to round.
          :type A: sop_operator_complex
          :param tol: Singular value cut on every bond, relative to that bond's largest singular value.  0 (default) applies no tolerance based cut, leaving an exact (lossless) rank reduction.
          :type tol: float, optional
          :param nbond: Hard cap on every operator bond dimension.  0 (default) = uncapped.
          :type nbond: int, optional
          :param dense: When True (default) the result stores every branch core in a dense section, which is how it is cheapest to contract.  False expands those back into sparse sum-of-products terms, which is what combine() needs to add the result to another operator that already carries a dense section.
          :type dense: bool, optional
          :param zip_tol: Tolerance for the leaf-to-root half of the sweep, which orthogonalises every node towards the root.  That half sees only each subtree's own singular values, so any cut it makes is one-directional in a way the root-to-leaf half's is not; it therefore defaults to 0, an exact reduction to each subtree's numerical rank, leaving the root-to-leaf half as the only place a truncation decision is taken.  Raising it shrinks the intermediates on very large sums at the cost of exactly that bias.
          :type zip_tol: float, optional
          :param report: Optional report object, filled with the before/after bond dimensions and the discarded weights.
          :type report: ttno_compress_report, optional
          :returns: The rounded operator.
          :rtype: sop_operator_complex
          )mydelim");

    m.def(
        "combine", [make_options](const sop_type &A, const sop_type &B, real_type tol, std::size_t nbond, bool dense, real_type zip_tol, ttno_compress_report *report)
        { return combine(A, B, make_options(tol, nbond, dense, zip_tol), report); },
        py::arg("A"), py::arg("B"), py::arg("tol"), py::arg("nbond") = std::size_t(0), py::arg("dense") = true,
        py::arg("zip_tol") = real_type(0.0), py::arg("report") = py::none(),
        R"mydelim(
          combine(A, B) followed by compress_ttno(), which is how a long sum is accumulated
          without the bond dimension growing additively at every step.  Either operand may carry
          a dense section - combine() alone cannot fuse two of them, so one is expanded first.

          :param A: The first operand.
          :type A: sop_operator_complex
          :param B: The second operand.
          :type B: sop_operator_complex
          :param tol: Singular value cut on every bond, relative to that bond's largest singular value.
          :type tol: float
          :param nbond: Hard cap on every operator bond dimension.  0 (default) = uncapped.
          :type nbond: int, optional
          :param dense: Representation of the result.  See compress_ttno().
          :type dense: bool, optional
          :param zip_tol: Tolerance for the leaf-to-root half of the rounding sweep.  See compress_ttno().
          :type zip_tol: float, optional
          :param report: Optional report object.
          :type report: ttno_compress_report, optional
          :returns: A new operator representing A + B, rounded.
          :rtype: sop_operator_complex
          )mydelim");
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

    // a lambda, not &combine<T, backend>: ttno_compress.hpp adds a compressing overload of
    // combine(), so the bare template-id no longer names a single function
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
    initialise_ttno_compress_report(m);

#ifdef BUILD_REAL_TTN
    init_ttn_to_sop_from_ttn<real_type, backend>(m, "real");
    init_ttn_to_sop_materialise<real_type, backend>(m);
    init_ttno_compress<real_type, backend>(m);
#endif
    init_ttn_to_sop_from_ttn<complex_type, backend>(m, "complex");
    init_ttn_to_sop_materialise<complex_type, backend>(m);
    init_ttno_compress<complex_type, backend>(m);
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
