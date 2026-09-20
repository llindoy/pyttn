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

#ifndef PYTHON_BINDING_TTN_EXPRESSION_TPP
#define PYTHON_BINDING_TTN_EXPRESSION_TPP

#include "ttnExpression.hpp"
#include "../../../common_bindings.hpp"

namespace py = pybind11;

inline void initialise_ttn_expression_enum(py::module &m)
{
    using namespace ttns;
    py::enum_<eval_mode>(m, "eval_mode")
        .value("exact", eval_mode::exact, "Exact (uncompressed) evaluation - every term's contribution is placed block-diagonally at each node, with no truncation.")
        .value("zipup", eval_mode::zipup, "Bottom-up zip-up evaluation - each node's exact merge is immediately SVD-truncated, carrying the remainder factor up to the parent.")
        .value("als", eval_mode::als, "Alternating-least-squares sweeping evaluation - fits a fixed bond-dimension trial to the expression via a DMRG-style one-site sweep (see the als class and ttnExpression.als_guess).")
        .value("cbc", eval_mode::cbc, "Cholesky-Based Compression (arXiv:2601.19650) - a deterministic, non-iterative three-pass evaluation that reaches truncate()-comparable fidelity without eval_mode.als's sweep-count/local-minima risk. Bond dimension is fixed via tol/nbond, exactly like eval_mode.zipup.")
        .value("none", eval_mode::none, "No evaluation - the expression is not evaluated.");

}

template <typename T, typename backend>
void init_ttn_expression(py::module &m, const std::string &label)
{
    using namespace ttns;
    using _ttn = ttn<T, backend>;
    using sop = sop_operator<T, backend>;
    using real_type = typename linalg::get_real_type<T>::type;
    using size_type = typename ttnExpressionTermBase<T, backend>::size_type;

    using _ttn_scal_op = ttn_scal_op<_ttn>;
    using _sop_ttn_contraction = sop_ttn_contraction<_ttn>;
    using _ttnExpression = ttnExpression<T, backend>;

    using _ms_ttn = ms_ttn<T, backend>;
    using _mssop = multiset_sop_operator<T, backend>;
    using _ms_sop_ttn_contraction = ms_sop_ttn_contraction<T, backend>;

    using _ms_ttn_scal_op = ms_ttn_scal_op<T, backend>;
    using _ms_sop_ttn_contraction_term = ms_sop_ttn_contraction_term<T, backend>;
    using _msttnExpression = msttnExpression<T, backend>;

    using numpy_type = typename linalg::numpy_converter<T>::type;

    py::class_<_ttn_scal_op>(m, (std::string("ttn_scal_op_") + label).c_str())
        .def(py::init<const _ttn &, T>(), py::arg(), py::arg("coeff") = T(1.0))
        .def(py::init([](const _ttn &A, const numpy_type &coeff)
                       { return _ttn_scal_op(A, T(coeff)); }),
             py::arg(), py::arg("coeff") = numpy_type(1))
        .def("backend", [](const _ttn_scal_op &)
             { return linalg::traits<backend>::label(); })
        .doc() = R"mydelim(
          A single scaled-ttn term (coeff * A) usable as a term in a :class:`ttnExpression`.
          )mydelim";

    py::class_<_sop_ttn_contraction>(m, (std::string("sop_ttn_contraction_") + label).c_str())
        .def(py::init<const sop &, const _ttn &, T>(), py::arg(), py::arg(), py::arg("coeff") = T(1.0))
        .def(py::init([](const sop &op, const _ttn &A, const numpy_type &coeff)
                       { return _sop_ttn_contraction(op, A, T(coeff)); }),
             py::arg(), py::arg(), py::arg("coeff") = numpy_type(1))
        .def("backend", [](const _sop_ttn_contraction &)
             { return linalg::traits<backend>::label(); })
        .doc() = R"mydelim(
          A single (coeff * sop_operator @ A) contraction term usable as a term in a :class:`ttnExpression`.
          )mydelim";

    py::class_<_ms_sop_ttn_contraction>(m, (std::string("ms_sop_ttn_contraction_") + label).c_str())
        .def(py::init<const _mssop &, const _ms_ttn &, T>(), py::arg(), py::arg(), py::arg("coeff") = T(1.0))
        .def(py::init([](const _mssop &op, const _ms_ttn &A, const numpy_type &coeff)
                       { return _ms_sop_ttn_contraction(op, A, T(coeff)); }),
             py::arg(), py::arg(), py::arg("coeff") = numpy_type(1))
        .def("evaluate", [](const _ms_sop_ttn_contraction &a, _ms_ttn &r, eval_mode mode, size_type nbond, real_type tol, size_type nsweeps, eval_mode als_guess, bool full_contraction, size_type nthreads)
             { a.evaluate(r, mode, nbond, tol, nsweeps, als_guess, full_contraction, nthreads); },
             py::arg("r"), py::arg("mode") = eval_mode::exact, py::arg("nbond") = size_type(0), py::arg("tol") = real_type(0),
             py::arg("nsweeps") = size_type(1), py::arg("als_guess") = eval_mode::none,
             py::arg("full_contraction") = false, py::arg("nthreads") = size_type(1),
             "Evaluate coeff * (multiset_sop_operator @ ms_ttn) "
             "For cross-set (row != col) operator coupling r must already have the same topology/nset as the ms_ttn this was constructed against. "
             "When mode is eval_mode.als: nsweeps is the number of ALS sweeps per row; "
             "als_guess, The mode used to evaluate the initial guess for the ALS sweep.")
        .def("backend", [](const _ms_sop_ttn_contraction &)
             { return linalg::traits<backend>::label(); })
        .doc() = R"mydelim(
          The action of a multiset_sop_operator on an ms_ttn, evaluated directly via :meth:`evaluate` 
          )mydelim";

    py::class_<_ms_ttn_scal_op>(m, (std::string("ms_ttn_scal_op_") + label).c_str())
        .def(py::init<const _ms_ttn &, T>(), py::arg(), py::arg("coeff") = T(1.0))
        .def(py::init([](const _ms_ttn &A, const numpy_type &coeff)
                       { return _ms_ttn_scal_op(A, T(coeff)); }),
             py::arg(), py::arg("coeff") = numpy_type(1))
        .doc() = R"mydelim(
          A single scaled-ms_ttn term (coeff * A) usable as a term in a :class:`msttnExpression` -
          the whole-ms_ttn analogue of :class:`ttn_scal_op`.
          )mydelim";

    py::class_<_ms_sop_ttn_contraction_term>(m, (std::string("ms_sop_ttn_contraction_term_") + label).c_str())
        .def(py::init<const _mssop &, const _ms_ttn &, T>(), py::arg(), py::arg(), py::arg("coeff") = T(1.0))
        .def(py::init([](const _mssop &op, const _ms_ttn &A, const numpy_type &coeff)
                       { return _ms_sop_ttn_contraction_term(op, A, T(coeff)); }),
             py::arg(), py::arg(), py::arg("coeff") = numpy_type(1))
        .doc() = R"mydelim(
          A single (coeff * multiset_sop_operator @ A) contraction term.
          )mydelim";

    auto mscls = py::class_<_msttnExpression>(m, (std::string("msttnExpression_") + label).c_str());
    mscls.def(py::init())
        .def(py::init<const _msttnExpression &>())

        .def("__iadd__", [](_msttnExpression &a, const _ms_ttn_scal_op &b) -> _msttnExpression &
             { return a += b; }, py::return_value_policy::reference)
        .def("__iadd__", [](_msttnExpression &a, const _ms_sop_ttn_contraction_term &b) -> _msttnExpression &
             { return a += b; }, py::return_value_policy::reference)
        .def("__iadd__", [](_msttnExpression &a, const _ms_ttn &b) -> _msttnExpression &
             { return a += _ms_ttn_scal_op(b); }, py::return_value_policy::reference)
        .def("__iadd__", [](_msttnExpression &a, const _msttnExpression &b) -> _msttnExpression &
             { return a += b; }, py::return_value_policy::reference)

        .def("__isub__", [](_msttnExpression &a, const _ms_ttn_scal_op &b) -> _msttnExpression &
             { return a -= b; }, py::return_value_policy::reference)
        .def("__isub__", [](_msttnExpression &a, const _ms_sop_ttn_contraction_term &b) -> _msttnExpression &
             { return a -= b; }, py::return_value_policy::reference)
        .def("__isub__", [](_msttnExpression &a, const _ms_ttn &b) -> _msttnExpression &
             { return a -= _ms_ttn_scal_op(b); }, py::return_value_policy::reference)
        .def("__isub__", [](_msttnExpression &a, const _msttnExpression &b) -> _msttnExpression &
             { return a -= b; }, py::return_value_policy::reference)

        .def("__imul__", [](_msttnExpression &a, const real_type &b)
             { return a *= T(b); })
        .def("__imul__", [](_msttnExpression &a, const numpy_type &b)
             { return a *= T(b); })
        .def("__itruediv__", [](_msttnExpression &a, const real_type &b)
             { return a /= T(b); })
        .def("__itruediv__", [](_msttnExpression &a, const numpy_type &b)
             { return a /= T(b); })

        .def("__add__", [](const _msttnExpression &a, const _msttnExpression &b)
             { return a + b; })
        .def("__add__", [](const _msttnExpression &a, const _ms_ttn &b)
             { return a + b; })
        .def("__radd__", [](const _msttnExpression &a, const _ms_ttn &b)
             { return b + a; })
        .def("__sub__", [](const _msttnExpression &a, const _msttnExpression &b)
             { return a - b; })
        .def("__sub__", [](const _msttnExpression &a, const _ms_ttn &b)
             { return a - b; })
        .def("__rsub__", [](const _msttnExpression &a, const _ms_ttn &b)
             { return b - a; })

        .def("evaluate", [](const _msttnExpression &a, _ms_ttn &r)
             { a.evaluate(r); },
             py::arg("r"),
             "Evaluate this expression into r. If r does not already have the same topology/nset "
             "as this expression's own terms, it is reconstructed from the first term automatically "
             "(mirroring plain ttnExpression's own no-arg evaluate) - except under eval_mode.als "
             "with als_guess None, where r is the caller's own trial and a mismatch "
             "raises instead of silently discarding it.")
        .def("evaluate", [](const _msttnExpression &a)
             { _ms_ttn r; a.evaluate(r); return r; },
             "Evaluate this expression, auto-constructing and returning a new ms_ttn matching the "
             "topology/nset of this expression's own terms.")

        .def("backend", [](const _msttnExpression &)
             { return linalg::traits<backend>::label(); })

        .doc() = R"mydelim(
          A lazy sum of ms_ttn_scal_op/ms_sop_ttn_contraction_term terms - the whole-ms_ttn
          analogue of :class:`ttnExpression` - evaluated into a concrete :class:`ms_ttn` via
          :meth:`evaluate` according to :attr:`mode` (``exact``, ``zipup``, ``als`` or ``cbc``).
          Genuine cross-set (row != col) operator coupling from any
          :class:`ms_sop_ttn_contraction_term` is fully supported. If no ms_ttn is given to
          :meth:`evaluate`, one is auto-constructed from this expression's own first term
          (mirroring :class:`ttnExpression`'s own no-arg evaluate); otherwise the given ms_ttn is
          reconstructed to match if it doesn't already, except under eval_mode.als with
          als_guess not equal to eval_mode.none, where it is the caller's own trial and a mismatch raises.
          )mydelim";

    BIND_RW_PROPERTY(mscls, _msttnExpression, eval_mode, mode, "The evaluation mode used by evaluate() - one of eval_mode.exact, eval_mode.zipup, eval_mode.als, eval_mode.cbc.");
    BIND_RW_PROPERTY(mscls, _msttnExpression, size_type, nsweeps, "The number of ALS sweeps to perform (per row) when mode is eval_mode.als. (Default: 1)");
    BIND_RW_PROPERTY(mscls, _msttnExpression, real_type, tol, "The singular value truncation tolerance used when mode is eval_mode.zipup or eval_mode.cbc (and, if als_guess is not eval_mode.none, for the ALS warm start).");
    BIND_RW_PROPERTY(mscls, _msttnExpression, size_type, nbond, "The maximum bond dimension used when mode is eval_mode.zipup or eval_mode.cbc (and, if als_guess is not eval_mode.none, for the ALS warm start).");
    BIND_RW_PROPERTY(mscls, _msttnExpression, eval_mode, als_guess, "When mode is eval_mode.als: The mode used to evaluate the initial guess for the ALS sweep.");
    BIND_RW_PROPERTY(mscls, _msttnExpression, bool, full_contraction, "When mode is eval_mode.zipup or eval_mode.cbc: if False (default), more than 2 simultaneous terms are combined via pairwise (binary-tree) reduction instead of one node-level merge across every term at once - this keeps every intermediate tensor bounded by nbond regardless of how many terms there are, instead of scaling combinatorially with term count. If True, reproduces the original 'combine every term at once' behaviour unconditionally.");
    BIND_RW_PROPERTY(mscls, _msttnExpression, size_type, nthreads, "Degree of parallelism for the independent per-pair evaluations within one level of pairwise reduction (irrelevant when full_contraction is True, or when a row has 2 or fewer simultaneous terms). (Default: 1, fully serial)");

    auto cls = py::class_<_ttnExpression>(m, (std::string("ttnExpression_") + label).c_str());
    cls.def(py::init())
        .def(py::init<const _ttnExpression &>())

        .def("__iadd__", [](_ttnExpression &a, const _ttn_scal_op &b) -> _ttnExpression &
             { return a += b; }, py::return_value_policy::reference)
        .def("__iadd__", [](_ttnExpression &a, const _sop_ttn_contraction &b) -> _ttnExpression &
             { return a += b; }, py::return_value_policy::reference)
        .def("__iadd__", [](_ttnExpression &a, const _ttn &b) -> _ttnExpression &
             { return a += b; }, py::return_value_policy::reference)
        .def("__iadd__", [](_ttnExpression &a, const _ttnExpression &b) -> _ttnExpression &
             { return a += b; }, py::return_value_policy::reference)

        .def("__isub__", [](_ttnExpression &a, const _ttn_scal_op &b) -> _ttnExpression &
             { return a -= b; }, py::return_value_policy::reference)
        .def("__isub__", [](_ttnExpression &a, const _sop_ttn_contraction &b) -> _ttnExpression &
             { return a -= b; }, py::return_value_policy::reference)
        .def("__isub__", [](_ttnExpression &a, const _ttn &b) -> _ttnExpression &
             { return a -= b; }, py::return_value_policy::reference)
        .def("__isub__", [](_ttnExpression &a, const _ttnExpression &b) -> _ttnExpression &
             { return a -= b; }, py::return_value_policy::reference)

        .def("__imul__", [](_ttnExpression &a, const real_type &b)
             { return a *= T(b); })
        .def("__imul__", [](_ttnExpression &a, const numpy_type &b)
             { return a *= T(b); })
        .def("__itruediv__", [](_ttnExpression &a, const real_type &b)
             { return a /= T(b); })
        .def("__itruediv__", [](_ttnExpression &a, const numpy_type &b)
             { return a /= T(b); })

        .def("__add__", [](const _ttnExpression &a, const _ttnExpression &b)
             { return a + b; })
        .def("__add__", [](const _ttnExpression &a, const _ttn &b)
             { return a + b; })
        .def("__radd__", [](const _ttnExpression &a, const _ttn &b)
             { return b + a; })
        .def("__sub__", [](const _ttnExpression &a, const _ttnExpression &b)
             { return a - b; })
        .def("__sub__", [](const _ttnExpression &a, const _ttn &b)
             { return a - b; })
        .def("__rsub__", [](const _ttnExpression &a, const _ttn &b)
             { return b - a; })

        .def("evaluate", [](_ttnExpression &a, _ttn &r)
             { a.evaluate(r); })
        .def("evaluate", [](_ttnExpression &a)
             { _ttn r; a.evaluate(r); return r; })
        .def("evaluate", [](_ttnExpression &a, multiset_ttn_slice<T, backend, false> &r)
             { a.evaluate(r); },
             "Evaluate this expression directly into one set of an ms_ttn (via ms_ttn.slice(i)) - "
             "every term's own reference ttn must already match that slice's topology; there is no "
             "cross-set operator coupling here (each set is evaluated entirely independently).")

        .def("backend", [](const _ttnExpression &)
             { return linalg::traits<backend>::label(); })

        .doc() = R"mydelim(
          A lazy sum of ttn/sop_ttn_contraction terms, evaluated into a concrete
          :class:`ttn` via :meth:`evaluate` according to :attr:`mode` (``exact``, ``zipup``
          or ``als``).
          )mydelim";

    BIND_RW_PROPERTY(cls, _ttnExpression, eval_mode, mode, "The evaluation mode used by evaluate() - one of eval_mode.exact, eval_mode.zipup, eval_mode.als, eval_mode.cbc.");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, nsweeps, "The number of ALS sweeps to perform when mode is eval_mode.als. (Default: 1)");
    BIND_RW_PROPERTY(cls, _ttnExpression, real_type, tol, "The singular value truncation tolerance used when mode is eval_mode.zipup (and, if als_guess is not eval_mode.none, for the ALS warm start).");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, nbond, "The maximum bond dimension used when mode is eval_mode.zipup (and, if als_guess is not eval_mode.none, for the ALS warm start).");
    BIND_RW_PROPERTY(cls, _ttnExpression, orthogonality::truncation_mode, truncation_mode, "The criterion the zipup and cbc truncations apply to the singular values: truncation_mode.singular_values_truncation (the default) keeps every value above tol; truncation_mode.discarded_norm_truncation drops the smallest while the norm of everything dropped stays within tol (the convention OQuPy uses).");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, minimum_truncated_bond, "The narrowest bond this evaluation's truncations may leave, where the matricisation they decompose has the rows to complete the padded columns to an orthonormal set.  (Default: 2)");
    BIND_RW_PROPERTY(cls, _ttnExpression, orthogonality::decomposition_mode, decomposition_mode, "How the truncating decompositions of the zipup and cbc evaluations are computed (cbc's first two passes; its third only isometrises and is always exact).  decomposition_mode.randomised tries a randomised SVD with a rank guessed from the previous node, accepts it only if an explicit residual meets the truncation criterion, doubles the rank otherwise, and falls back to the exact SVD once the rank plus oversampling passes randomised_max_fraction of the smaller dimension.  (Default: decomposition_mode.qr_first)");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, randomised_min_dimension, "Matrices whose smaller dimension is below this always use the exact SVD. (Default: 64)");
    BIND_RW_PROPERTY(cls, _ttnExpression, real_type, randomised_max_fraction, "The randomised attempt gives up once its rank plus oversampling passes this fraction of the smaller dimension. (Default: 0.35 on the blas backend, 0.65 on cuda)");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, randomised_oversampling, "The oversampling of the randomised sketch. (Default: 8)");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, randomised_power_iterations, "The number of power iterations of the randomised sketch. (Default: 1)");
    cls.def("clear_terms", &_ttnExpression::clear_terms, "Remove every term, keeping the settings and the scratch storage, so an expression evaluated repeatedly with a changing term reuses its buffers.");
    cls.def("randomised_statistics", [](const _ttnExpression &e)
            { auto r = e.randomised_statistics(); py::dict d; d["accepted"] = r[0]; d["declined"] = r[1]; d["retries"] = r[2]; d["skipped"] = r[3]; return d; },
            "Counts from the randomised decomposition, summed over the workers: accepted, declined to the exact SVD, rank doublings, and requests not eligible.");
    cls.def("reset_randomised_statistics", &_ttnExpression::reset_randomised_statistics);
    cls.def("fused_branch_statistics", [](const _ttnExpression &e)
            { auto r = e.fused_branch_statistics(); py::dict d; d["fused"] = r[0]; d["raw"] = r[1]; return d; },
            "Counts of the branch merges of the zipup/cbc passes, summed over this expression's own workers: those taken by the fused block-by-block contraction, and those that fell back to the full merged tensor.");
    cls.def("reset_fused_branch_statistics", &_ttnExpression::reset_fused_branch_statistics);
    BIND_RW_PROPERTY(cls, _ttnExpression, bool, truncation_sweep, "When mode is eval_mode.zipup: follow the contraction with a canonical truncation sweep of the result, using truncation_mode, so that every bond is cut against its true singular values.  The sweep's tolerance is always relative, as ttn.truncate's is. (Default: False)");
    BIND_RW_PROPERTY(cls, _ttnExpression, bool, fused_branch_force, "Take the fused branch contraction at every eligible node, ignoring the cost estimate that otherwise chooses between it and the full merged tensor.  For testing and benchmarking. (Default: False)");
    BIND_RW_PROPERTY(cls, _ttnExpression, bool, fused_branch_contraction, "Whether the zipup and cbc contract each child's carried factor into a branch node block by block, instead of first building the node's full merged tensor and then folding the factors in.  Used only where estimated cheaper and only for terms that can list their blocks. (Default: True)");
    BIND_RW_PROPERTY(cls, _ttnExpression, bool, relative_truncation, "Whether tol is relative - to the largest singular value for truncation_mode.discarded_norm_truncation, to the total norm otherwise - rather than absolute. (Default: False)");
    BIND_RW_PROPERTY(cls, _ttnExpression, eval_mode, als_guess, "When mode is eval_mode.als: The mode used to evaluate the initial guess for the ALS sweep.");
    BIND_RW_PROPERTY(cls, _ttnExpression, bool, full_contraction, "When mode is eval_mode.zipup or eval_mode.cbc: if False (default), more than 2 simultaneous terms are combined via pairwise (binary-tree) reduction instead of one node-level merge across every term at once - this keeps every intermediate tensor bounded by nbond regardless of how many terms there are, instead of scaling combinatorially with term count. If True, reproduces the original 'combine every term at once' behaviour unconditionally.");
    BIND_RW_PROPERTY(cls, _ttnExpression, size_type, nthreads, "Degree of parallelism for the independent per-pair evaluations within one level of pairwise reduction (irrelevant when full_contraction is True, or when there are 2 or fewer terms). (Default: 1, fully serial)");
}

template <typename real_type, typename backend>
void initialise_ttn_expression_types(py::module &m)
{
    using namespace ttns;
    using complex_type = std::complex<real_type>;

#ifdef BUILD_REAL_TTN
    init_ttn_expression<real_type, backend>(m, "real");
#endif
    init_ttn_expression<complex_type, backend>(m, "complex");
}

#endif // PYTHON_BINDING_TTN_EXPRESSION_TPP
