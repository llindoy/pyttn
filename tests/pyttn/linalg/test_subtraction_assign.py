# This files is part of the pyTTN package.
# (C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

"""Tests for ``res -= expr`` on the linalg contraction expression templates.

``res = expr``, ``res += expr`` and ``res -= expr`` are each a *single* evaluation of
the expression rather than a contraction into a temporary followed by a second pass:
the backends form ``coeff*op(A)op(B) + beta*res``, with ``beta`` scaling whatever the
destination already holds.  A subtraction therefore has to be ``beta = +1`` with the
expression's own prefactor negated.  Forwarding ``beta = -1`` with an unnegated
prefactor instead leaves the destination holding ``expr - res``, which is the negation
of the intended result - a defect that four contraction bases shared
(matrix_multiplication_base, matrix_vector_multiplication_base, contraction_332 and
contraction_1_mt), and which every derived product inherited through them.

Each family below routes its subtraction through one of those bases:

    gemm           matrix_matrix_product_base
    gemv           matrix_vector_product_base
    contract332    tensor_contraction_332      (axis 1 is the batched m_outer case)
    contract_mode  tensor_contraction_1_mt     (the expression used by the subspace
                                                expansion residual)
    transpose      permutations/transpose_expression.hpp - the dense matrix trans(A)
                   and adjoint(A) expressions.  A separate expression class from the
                   four contraction bases above, but sharing the identical backend
                   contract (``out = alpha*op(A) + beta*out``) and the identical
                   defect: subtraction_applicative forwarded beta = -1 without
                   negating the expression's own coefficient.

The oracle is numpy throughout, and the destination is always seeded with nonzero data
so that a sign error on ``res`` cannot cancel.  ``assign`` and ``add`` are checked
alongside ``sub`` so a regression that changed all three would not be mistaken for a
correct subtraction.

Like test_dyntensor.py and test_tensordot.py, this whole module is skipped outright
unless pyttn was built with PYTTN_BUILD_SELFTEST=1.
"""

import numpy as np
import pytest

_linalg_selftest = pytest.importorskip(
    "pyttn._linalg_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

# See test_tensordot.py: cuda tests gate on the selftest module's own build time flag and
# runtime device probe, not on pyttn.testing.requires_cuda, since a login node with no GPU
# attached would otherwise fail rather than skip.
_CUDA_BUILT = bool(getattr(_linalg_selftest, "cuda_built", False))


def _cuda_device_available() -> bool:
    """Whether this module can actually run its cuda arm here and now."""
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_linalg_selftest.cuda_device_available())
    except Exception:
        return False


_CUDA_RUNNABLE = _cuda_device_available()

_BACKENDS = [
    pytest.param("blas", id="blas"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(
            not _CUDA_RUNNABLE,
            reason=(
                "the _linalg_selftest module has no cuda arm built into it"
                if not _CUDA_BUILT
                else "no usable cuda device on this host"
            ),
        ),
    ),
]

_DTYPES = [
    pytest.param(np.float64, id="f64"),
    pytest.param(np.complex128, id="c128"),
]

_RTOL = 1e-12
_ATOL = 1e-13


def _rand(rng, shape, dtype):
    """Nonzero, order one data of the requested dtype."""
    out = rng.standard_normal(shape)
    if np.dtype(dtype) == np.complex128:
        out = out + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(out.astype(dtype))


# ---------------------------------------------------------------------------------------
#  Each case names the family, the operand shapes, the axis argument, and a numpy oracle
#  for the value of the expression itself (not of the assignment).
# ---------------------------------------------------------------------------------------
def _oracle_gemm(a, b, _axis):
    return a @ b


def _oracle_gemv(a, b, _axis):
    return a @ b


def _oracle_contract332(a, b, axis):
    """Contract the two axes that are not ``axis``, leaving (a.shape[axis], b.shape[axis])."""
    contracted = [i for i in range(3) if i != axis]
    return np.tensordot(a, b, axes=(contracted, contracted))


def _oracle_contract_mode(a, b, axis):
    """The n-mode product b x_axis a: axis ``axis`` of b is replaced by a's row index."""
    return np.moveaxis(np.tensordot(a, b, axes=([1], [axis])), 0, axis)


def _oracle_transpose(a, b, axis):
    """axis 0 is trans(a), axis 1 is adjoint(a) = conj(a).T.  ``b`` is unused - the
    transpose family only has one operand, kept as a placeholder so it shares the
    (family, axis, a, b, c0, oracle) case shape with every other family."""
    del b
    return a.conj().T if axis == 1 else a.T


# family, axis, a shape, b shape, c0 shape, oracle
_CASES = [
    ("gemm", 1, (3, 4), (4, 5), (3, 5), _oracle_gemm),
    ("gemv", 1, (3, 4), (4,), (3,), _oracle_gemv),
    # axis is the uncontracted index.  1 is the batched m_outer branch, which is the one
    # that needs a working buffer on cuda; 0 and 2 are the plain single gemm branches.
    ("contract332", 0, (2, 3, 4), (5, 3, 4), (2, 5), _oracle_contract332),
    ("contract332", 1, (2, 3, 4), (2, 5, 4), (3, 5), _oracle_contract332),
    ("contract332", 2, (2, 3, 4), (2, 3, 5), (4, 5), _oracle_contract332),
    ("contract_mode", 0, (6, 2), (2, 3, 4), (6, 3, 4), _oracle_contract_mode),
    ("contract_mode", 1, (5, 3), (2, 3, 4), (2, 5, 4), _oracle_contract_mode),
    ("contract_mode", 2, (7, 4), (2, 3, 4), (2, 3, 7), _oracle_contract_mode),
    # axis 0 = trans(a), axis 1 = adjoint(a).  b's shape is a placeholder (ignored).
    ("transpose", 0, (3, 4), (1, 1), (4, 3), _oracle_transpose),
    ("transpose", 1, (3, 4), (1, 1), (4, 3), _oracle_transpose),
]

_CASE_PARAMS = [
    pytest.param(
        case,
        id=(
            f"{case[0]}-axis{case[1]}"
            if case[0].startswith("contract")
            else f"{case[0]}-{'trans' if case[1] == 0 else 'adjoint'}"
            if case[0] == "transpose"
            else case[0]
        ),
    )
    for case in _CASES
]


def _operands(case, dtype, seed):
    _family, axis, ashape, bshape, cshape, oracle = case
    rng = np.random.default_rng(seed)
    a = _rand(rng, ashape, dtype)
    b = _rand(rng, bshape, dtype)
    c0 = _rand(rng, cshape, dtype)
    expected = oracle(a, b, axis)
    assert expected.shape == cshape, "the test's own oracle disagrees with the seeded shape"
    return a, b, c0, expected


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", _CASE_PARAMS)
def test_subtraction_assign_matches_numpy(case, dtype, backend):
    """``res -= expr`` leaves ``res - expr``, not ``expr - res``."""
    family, axis, _as, _bs, _cs, _oracle = case
    a, b, c0, expected = _operands(case, dtype, seed=20260905)

    got = _linalg_selftest.subtraction_check(
        family=family, a=a, b=b, c0=c0, mode="sub", axis=axis, backend=backend
    )

    np.testing.assert_allclose(got, c0 - expected, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", _CASE_PARAMS)
def test_subtraction_is_not_the_mirrored_difference(case, dtype, backend):
    """Guard the specific defect: ``beta = -1`` would give ``expr - res``.

    ``c0`` and the expression are independent random data, so ``res - expr`` and
    ``expr - res`` differ everywhere; this fails loudly and specifically if the sign
    convention is ever reintroduced, rather than only showing up as a tolerance miss
    somewhere downstream.
    """
    family, axis, _as, _bs, _cs, _oracle = case
    a, b, c0, expected = _operands(case, dtype, seed=20260905)

    got = _linalg_selftest.subtraction_check(
        family=family, a=a, b=b, c0=c0, mode="sub", axis=axis, backend=backend
    )

    mirrored = expected - c0
    assert not np.allclose(got, mirrored, rtol=1e-8, atol=1e-10), (
        f"{family} evaluated `res -= expr` as `expr - res`"
    )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("case", _CASE_PARAMS)
def test_assign_and_add_are_unaffected(case, dtype, backend):
    """The other two assignment forms keep their meaning.

    ``assign`` overwrites and ``add`` accumulates; only the subtraction's beta changed,
    so a regression that perturbed these as well would be a different bug.
    """
    family, axis, _as, _bs, _cs, _oracle = case
    a, b, c0, expected = _operands(case, dtype, seed=20260905)

    assigned = _linalg_selftest.subtraction_check(
        family=family, a=a, b=b, c0=c0, mode="assign", axis=axis, backend=backend
    )
    added = _linalg_selftest.subtraction_check(
        family=family, a=a, b=b, c0=c0, mode="add", axis=axis, backend=backend
    )

    np.testing.assert_allclose(assigned, expected, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(added, c0 + expected, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_repeated_subtraction_accumulates(dtype, backend):
    """Two subtractions in a row remove the expression twice.

    A ``beta = -1`` subtraction is not merely sign flipped, it is not even idempotent in
    the way an accumulation should be: applying it twice would give ``expr - (expr - res)
    = res``, i.e. the destination would come back unchanged.  Driving the accumulation
    through the entry point twice pins the accumulating behaviour itself.
    """
    case = ("contract_mode", 1, (5, 3), (2, 3, 4), (2, 5, 4), _oracle_contract_mode)
    a, b, c0, expected = _operands(case, dtype, seed=7)

    once = _linalg_selftest.subtraction_check(
        family="contract_mode", a=a, b=b, c0=c0, mode="sub", axis=1, backend=backend
    )
    twice = _linalg_selftest.subtraction_check(
        family="contract_mode", a=a, b=b, c0=once, mode="sub", axis=1, backend=backend
    )

    np.testing.assert_allclose(twice, c0 - 2.0 * expected, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------------------
#  Construction time conjugate-workspace binding for dense gemv
#  (matrix_vector_multiplication_base.hpp).
#
#  matrix_vector_product_base's second constructor takes a working buffer and binds it
#  immediately - reached via ``matmul(l, r, working)`` - for callers that know up front
#  the conjugating (op_c) branch will need one.  Its body called
#  bind_conjugate_working(working), an undeclared member (only bind_conjugate_workspace()
#  exists), so instantiating this constructor was a hard compile error: trans(A)*x,
#  conj(A)*x and adjoint(A)*x could not be evaluated at all with a working buffer bound at
#  construction time, regardless of assignment mode.  This is a separate defect from the
#  subtraction sign one above, sharing only the fact that it was found alongside it.
#
#  A is kept square so trans(A)*x, conj(A)*x and adjoint(A)*x all accept the same x - trans
#  and adjoint transpose the shape (requiring x the length of A's first axis), conj does
#  not (requiring x the length of A's second axis).
# ---------------------------------------------------------------------------------------

_GEMV_KINDS = ["trans", "conj", "adjoint"]


def _oracle_conj_gemv(a, x, kind):
    if kind == "trans":
        return a.T @ x
    if kind == "conj":
        return a.conj() @ x
    if kind == "adjoint":
        return a.conj().T @ x
    raise ValueError(f"unknown kind {kind!r}")


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", _GEMV_KINDS)
def test_conj_gemv_construction_time_workspace(kind, dtype, backend):
    """trans(A)*x / conj(A)*x / adjoint(A)*x evaluate correctly with a working buffer
    bound at construction time, for assign, add and sub alike."""
    rng = np.random.default_rng(20260905)
    a = _rand(rng, (4, 4), dtype)
    x = _rand(rng, (4,), dtype)
    y0 = _rand(rng, (4,), dtype)
    expected = _oracle_conj_gemv(a, x, kind)

    assigned = _linalg_selftest.conj_gemv_check(kind=kind, a=a, x=x, y0=y0, mode="assign", backend=backend)
    added = _linalg_selftest.conj_gemv_check(kind=kind, a=a, x=x, y0=y0, mode="add", backend=backend)
    subbed = _linalg_selftest.conj_gemv_check(kind=kind, a=a, x=x, y0=y0, mode="sub", backend=backend)

    np.testing.assert_allclose(assigned, expected, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(added, y0 + expected, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(subbed, y0 - expected, rtol=_RTOL, atol=_ATOL)
