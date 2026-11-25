"""Decompositions of node tensors holding subnormal entries, or entries whose squares underflow, must stay finite."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn.ttnpp as tp
from pyttn import Op, ntreeBuilder, ttn
from pyttn.ttnpp import eval_mode

# A 4 x 2 leaf tensor captured from a SIAM Trotter circuit run, where the product state's bond
# filler had been multiplied down into the subnormal range: MKL's gesdd and gelqf return NaN with
# info 0 for exactly these bytes, which the LAPACK wrappers now condition away.
SUBNORMAL = np.array(
    [
        [0.0, 0.98217382963620836 + 0.18797491422457341j],
        [0.0, 0.0],
        [0.0, -4.9406564584124654e-324j],
        [0.0, 0.0],
    ],
    dtype=np.complex128,
)
UNDERFLOW = np.array(
    [
        [0.99999999999999767 - 4.1584777463862948e-18j, -4.7322087446671188e-271 + 1.9678784755952885e-288j],
        [0.0, 0.0],
        [-4.5032113377933503e-35 + 3.0814879110195668e-33j, 2.1310136071789856e-305 - 1.458224403911284e-303j],
        [0.0, 0.0],
    ],
    dtype=np.complex128,
)
MATRICES = {"subnormal": SUBNORMAL, "underflow": UNDERFLOW}
D = 4


def _state(name, leaf):
    A = ttn(ntreeBuilder.mps_tree([D, D], 2), dtype=np.complex128)
    A.set_state([0, 0])
    np.array(A[leaf].as_matrix(), copy=False)[...] = MATRICES[name]
    A.truncation_mode = tp.truncation_mode.discarded_norm_truncation
    return A


def _dense(A):
    return np.array(A.todense()).ravel()


def _assert_finite(A):
    for i in range(A.ntensors()):
        assert np.all(np.isfinite(np.array(A[i].as_matrix()))), "node %d holds non-finite entries" % i


@pytest.mark.parametrize("leaf", [1, 2])
@pytest.mark.parametrize("name", sorted(MATRICES))
def test_orthogonalise_is_finite(name, leaf):
    A = _state(name, leaf)
    before = _dense(A)
    A.orthogonalise()
    _assert_finite(A)
    assert np.allclose(_dense(A), before, atol=1e-12)


@pytest.mark.parametrize("leaf", [1, 2])
@pytest.mark.parametrize("name", sorted(MATRICES))
def test_truncate_is_finite(name, leaf):
    A = _state(name, leaf)
    before = _dense(A)
    A.truncate(1e-12, 0, True)
    _assert_finite(A)
    assert np.allclose(_dense(A), before, atol=1e-12)


@pytest.mark.parametrize("mode", [eval_mode.zipup, eval_mode.cbc], ids=["zipup", "cbc"])
@pytest.mark.parametrize("leaf", [1, 2])
@pytest.mark.parametrize("name", sorted(MATRICES))
def test_apply_gate_is_finite(name, leaf, mode):
    A = _state(name, leaf)
    A.set_orthogonality_centre(0)
    before = _dense(A)
    gate = Op(np.eye(D * D, dtype=np.complex128), [0, 1], [D, D], dtype=np.complex128)
    A.apply_operators([gate], mode=mode, tol=1e-12, nbond=0, force_ttno=True)
    _assert_finite(A)
    assert np.allclose(_dense(A), before, atol=1e-12)
