import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import ttn
from pyttn.ttnpp import ms_tci_complex, tci_options_complex

# Python port of src/ms_tci_test.cpp - ms_tree_cross_interpolation (vector mode:
# f(i,inds) -> ms_ttn; matrix mode: f(i,j,inds) -> ms_ttn_matrix) and
# ms_ttn_matrix.flatten(), exercised through the real pybind11 bindings.

PROTO_TOPO = "(1(1(4))(1(1(3))(1(3)))(1(3)))"
TRUTH_TOPO = "(1(2(4))(3(2(3))(2(3)))(2(3)))"
DIMS = [4, 3, 3, 3]


def _contract(node, idx, leaf_counter):
    d = node.data()
    if node.is_leaf():
        s = idx[leaf_counter[0]]
        leaf_counter[0] += 1
        mat = np.asarray(d.as_matrix())
        return mat[s, :]
    r = d.hrank(False)
    nmodes = d.nmodes()
    childvecs = [_contract(node.child(c), idx, leaf_counter) for c in range(nmodes)]
    mat = np.asarray(d.as_matrix()).reshape([len(cv) for cv in childvecs] + [r])
    out = childvecs[0]
    out = np.tensordot(out, mat, axes=([0], [0]))
    for cv in childvecs[1:]:
        out = np.tensordot(cv, out, axes=([0], [0]))
    return out


def _value(A, idx):
    return complex(_contract(A.node(0), idx, [0])[0])


def _random_idx(rng):
    return [int(rng.integers(0, d)) for d in DIMS]


def _tci_opts():
    opts = tci_options_complex()
    opts.tol = 1e-11
    opts.n_random_pivots = 6
    opts.max_sweeps = 15
    opts.nesting_sweeps = 2
    opts.seed = 3
    return opts


def test_ms_tci_vector_mode():
    nset = 3
    truths = []
    for i in range(nset):
        V = ttn(TRUTH_TOPO, dtype=complex)
        V.set_seed(1000 + i)
        V.random()
        truths.append(V)

    def f(i, idx):
        return _value(truths[i], idx)

    mstci = ms_tci_complex()
    mstci.initialise_vector(nset, PROTO_TOPO, f, _tci_opts())
    assert mstci.is_vector_mode()
    assert mstci.run()

    result = mstci.construct_vector()
    assert result.nset() == nset

    rng = np.random.default_rng(5)
    maxerr = 0.0
    for i in range(nset):
        extracted = ttn(result.slice(i))
        for _ in range(10):
            idx = _random_idx(rng)
            maxerr = max(maxerr, abs(_value(extracted, idx) - _value(truths[i], idx)))
    assert maxerr < 1e-8, f"vector mode: recovered slice does not match ground truth (err={maxerr})"


def test_ms_tci_matrix_mode_and_flatten():
    nset = 3
    truths = [[None] * nset for _ in range(nset)]
    for i in range(nset):
        for j in range(nset):
            V = ttn(TRUTH_TOPO, dtype=complex)
            V.set_seed(2000 + i * nset + j)
            V.random()
            truths[i][j] = V

    def f(i, j, idx):
        return _value(truths[i][j], idx)

    mstci = ms_tci_complex()
    mstci.initialise_matrix(nset, PROTO_TOPO, f, _tci_opts())
    assert mstci.is_matrix_mode()
    assert mstci.run()

    result = mstci.construct_matrix()
    assert result.nset() == nset

    rng = np.random.default_rng(6)
    maxerr = 0.0
    for i in range(nset):
        for j in range(nset):
            recovered = result[i, j]
            for _ in range(5):
                idx = _random_idx(rng)
                maxerr = max(maxerr, abs(_value(recovered, idx) - _value(truths[i][j], idx)))
    assert maxerr < 1e-8, f"matrix mode: recovered (i,j) entry does not match ground truth (err={maxerr})"

    flat = result.flatten()
    assert flat.nset() == nset * nset
    maxerr_flat = 0.0
    for i in range(nset):
        for j in range(nset):
            extracted = ttn(flat.slice(i * nset + j))
            for _ in range(3):
                idx = _random_idx(rng)
                maxerr_flat = max(maxerr_flat, abs(_value(extracted, idx) - _value(truths[i][j], idx)))
    assert maxerr_flat < 1e-8, f"flatten(): row-major slice i*nset+j mismatch (err={maxerr_flat})"


def test_ms_tci_setitem():
    nset = 2
    from pyttn.ttnpp import ms_ttn_matrix_complex

    M = ms_ttn_matrix_complex(nset, PROTO_TOPO)
    A = ttn(PROTO_TOPO, dtype=complex)
    A.set_seed(1)
    A.random()
    M[0, 1] = A
    got = M[0, 1]
    idx = [0, 0, 0, 0]
    assert abs(_value(got, idx) - _value(A, idx)) < 1e-12
