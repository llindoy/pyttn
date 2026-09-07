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

"""Degenerate-extent strided batches, via ``pyttn._linalg_selftest.contract_mode_check``.

``contract(M, il, X, axis)`` - the n-mode product every ``kron_prod`` in the sweep is
built from - lowers, for ``axis == 1``, to a single strided batched gemm
(``tensor_contraction_1_mt::eval_contraction``, the ``m_batched`` branch):

    batch     = X.shape[0]      (the modes BEFORE the contracted one)
    m         = X.shape[2]      (the modes AFTER it)
    n, k      = the operator's two extents
    strideB   = 0               (one operator, shared by every batch element)

so contracting the LAST mode of a node whose hrank is 1 gives ``m == 1``: ``batch``
products of a single row.  cuBLAS gives each of those a 32x16 output tile over a 1xn
result, which at the root of a chi = 256 multiset tree is 7x slower than doing the same
arithmetic as one gemm.  ``backend_algebra<cuda_backend>::batched_gemm`` therefore folds
the batch index into the destination's column index and issues ONE gemm when

  * ``m == 1``, the operator is shared, each batch element's row is contiguous in k,
    each batch element's result is contiguous in n, and the operator's transform is
    expressible as a cublas op (``op_h`` is not: it would need conjugate-without-
    transpose, which a gemm has no operation for), or
  * ``n == 1`` with the roles of the two operands exchanged, or
  * ``batch == 1``, which is not a batch at all.

Everything else stays on the batched call.  This module checks the folded and unfolded
routes give the same answer as numpy, on both backends, for every operand form and every
degenerate extent - including the ones that must NOT fold (``op_h``, ``k == 1``, and an
``n == 1`` whose batched operand is the tensor rather than the operator), which are here
to catch a guard that fires when it should not rather than to exercise a fast path.

The fold is a cuda-backend-only change: the blas backend's strided batch is a loop of
gemms with no degeneracy problem, and its arm below is the control that the expression
layer itself is unchanged.

Like test_dyntensor.py, this whole module is skipped unless pyttn was built with
PYTTN_BUILD_SELFTEST=1.
"""

import numpy as np
import pytest

_linalg_selftest = pytest.importorskip(
    "pyttn._linalg_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

_CUDA_BUILT = bool(getattr(_linalg_selftest, "cuda_built", False))


def _cuda_device_available() -> bool:
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_linalg_selftest.cuda_device_available())
    except Exception:
        return False


_CUDA_RUNNABLE = _cuda_device_available()

requires_cuda_dyntensor = pytest.mark.skipif(
    not _CUDA_RUNNABLE,
    reason=(
        "the _linalg_selftest module has no cuda arm built into it"
        if not _CUDA_BUILT
        else "no usable cuda device on this host"
    ),
)

_BACKENDS = ["blas"] + (["cuda"] if _CUDA_RUNNABLE else [])

_RTOL = 1e-12
_ATOL = 1e-13

# kind -> (operator index contracted, conjugate the operator, conjugate the tensor)
_KINDS = {
    "n": (1, False, False),
    "t": (0, False, False),
    "h": (0, True, False),
    "c": (1, True, False),
    "xc": (1, False, True),
}


def _random(shape, dtype, rng):
    if dtype == np.complex128:
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    return rng.normal(size=shape).astype(dtype)


def _operator_shape(kind, d, dout):
    """The operator's shape: its contracted index is ``il``, the other is the result's."""
    il, _, _ = _KINDS[kind]
    return (dout, d) if il == 1 else (d, dout)


def _oracle(kind, m, x, r0, mode, axis):
    """``sum_d op(M)[q, d] * op(X)[.., d, ..]``, with ``op`` from the kind, accumulated
    into ``r0`` the way ``mode`` says.

    Written with an explicit ``np.tensordot`` over the two named axes and a transpose
    back into place, rather than an einsum over a runtime index string, so the oracle
    does not re-implement the pairing logic under test."""
    il, conj_m, conj_x = _KINDS[kind]
    mm = np.conj(m) if conj_m else m
    xx = np.conj(x) if conj_x else x
    # contract M's axis `il` against X's axis `axis`; tensordot leaves the result as
    # (X's other axes in order, M's other axis last), so move it back to `axis`
    prod = np.tensordot(xx, mm, axes=([axis], [il]))
    got = np.moveaxis(prod, -1, axis)
    if mode == "assign":
        return got
    if mode == "add":
        return r0 + got
    if mode == "sub":
        return r0 - got
    raise ValueError(mode)


def _run(kind, npre, d, dout, npost, dtype, mode, axis, backend, seed):
    """Contract ``axis`` of a ``(npre, d, npost)`` tensor against the operator.

    ``d`` is the contracted extent, so for the axis 0 and axis 2 controls the operator's
    contracted extent is that axis's own; the caller passes a tensor whose axes all match
    there.  The destination's shape is the tensor's with ``axis`` replaced by ``dout``."""
    rng = np.random.default_rng(seed)
    xshape = (npre, d, npost)
    assert xshape[axis] == d, "the contracted axis must have extent d"
    x = _random(xshape, dtype, rng)
    m = _random(_operator_shape(kind, d, dout), dtype, rng)
    rshape = tuple(dout if i == axis else e for i, e in enumerate(xshape))
    r0 = _random(rshape, dtype, rng)
    expect = _oracle(kind, m, x, r0, mode, axis)
    got = _linalg_selftest.contract_mode_check(kind, m, x, r0, mode, axis, backend)
    assert got.shape == expect.shape
    assert got.dtype == expect.dtype
    np.testing.assert_allclose(got, expect, rtol=_RTOL, atol=_ATOL)


# The degenerate shapes, named by which guard they exercise.  (npre, d, dout, npost):
#   npre  == batch      npost == m      dout == n      d == k
_SHAPES = {
    # m == 1: the root's LAST child mode at hrank 1 - the shape this unit is about
    "m1": (6, 4, 5, 1),
    "m1_square": (8, 4, 4, 1),
    "m1_wide_batch": (17, 3, 6, 1),
    # batch == 1: the root's FIRST child mode - a batch of one is a plain gemm
    "batch1": (1, 4, 5, 3),
    "batch1_m1": (1, 4, 5, 1),
    # n == 1: a result mode of extent one.  The batched operand here is the TENSOR, not
    # the operator, so the n == 1 fold's strideA == 0 precondition does not hold and this
    # must stay on the batched call - it is a guard-does-not-misfire check.
    "n1": (6, 4, 1, 3),
    "n1_m1": (6, 4, 1, 1),
    # k == 1: a contracted extent of one.  The result is rank 3 in (m, n, batch), so it
    # is not a gemm at all and never folds.
    "k1": (6, 1, 5, 3),
    "k1_m1": (6, 1, 5, 1),
    "all1": (1, 1, 1, 1),
    # the non-degenerate control
    "full": (6, 4, 5, 3),
}


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("kind", sorted(_KINDS))
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_contract_mode_degenerate_extents(shape, kind, dtype, backend):
    """Every degenerate extent, every operand form, both dtypes, both backends."""
    npre, d, dout, npost = _SHAPES[shape]
    _run(kind, npre, d, dout, npost, dtype, "assign", 1, backend, hash((shape, kind)) % 9973)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("mode", ["assign", "add", "sub"])
@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_contract_mode_accumulation_is_honoured(kind, mode, backend):
    """alpha and beta are the folded gemm's own, so ``+=``/``-=`` must stay one call and
    still scale the destination exactly once."""
    _run(kind, 6, 4, 5, 1, np.complex128, mode, 1, backend, 4242)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_contract_mode_axis_controls(kind, axis, backend):
    """Axes 0 and 2 take the single-gemm route rather than the batched one, and must be
    unaffected by a guard that only ever looks at a batched call."""
    # every axis of the tensor has the contracted extent, so the same operator is legal
    # against any of the three
    _run(kind, 4, 4, 4, 4, np.complex128, "assign", axis, backend, 77)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("kind", sorted(_KINDS))
@pytest.mark.parametrize("shape", sorted(_SHAPES))
@requires_cuda_dyntensor
def test_cuda_matches_blas(shape, kind, dtype):
    """The two backends agree to a tight tolerance on every shape in the table.

    The fold changes the summation blocking cuBLAS chooses, so this is an agreement
    check and not a bit-identity one; the blas arm is the unfolded reference."""
    npre, d, dout, npost = _SHAPES[shape]
    rng = np.random.default_rng(hash((shape, kind, str(dtype))) % 9973)
    x = _random((npre, d, npost), dtype, rng)
    m = _random(_operator_shape(kind, d, dout), dtype, rng)
    r0 = _random((npre, dout, npost), dtype, rng)
    host = _linalg_selftest.contract_mode_check(kind, m, x, r0, "assign", 1, "blas")
    dev = _linalg_selftest.contract_mode_check(kind, m, x, r0, "assign", 1, "cuda")
    np.testing.assert_allclose(dev, host, rtol=_RTOL, atol=_ATOL)
