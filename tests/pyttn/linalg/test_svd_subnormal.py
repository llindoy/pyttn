"""Entries that are subnormal, or whose products underflow, must not reach LAPACK: MKL 2026.1 gesdd and gesvd return NaN with info 0 for them,
and a basis that is not finite must end the search for a vector orthogonal to it instead of looping for ever."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import ntreeBuilder, ttn
from pyttn.linalg import OrthogonalVector, matrix, random_engine

fh = float.fromhex


def _node(tiny):
    """the 4 x 2 node tensor of a Holstein chain of 32 sites on which the decomposition of an adaptive sweep returned NaN"""
    A = np.zeros((4, 2), dtype=np.complex128)
    A[0, 0] = complex(fh("0x1.fffffffb5fcf2p-1"), fh("0x1.f89c9c362444fp-63"))
    A[0, 1] = complex(fh("0x1.3de8342b3ffffp-555"), fh("-0x1.f69d42e77fffep-558"))
    A[2, 1] = tiny
    return A


@pytest.mark.parametrize("tiny", [fh("0x0.0000000000063p-1022"), 1e-310, 2.3e-308, 1e-170, 0.0])
@pytest.mark.parametrize("leaf", [1, 2])
def test_decomposition_of_a_node_with_a_subnormal_entry_is_finite(tiny, leaf):
    A = ttn(ntreeBuilder.mps_tree([4, 4], 2), dtype=np.complex128)
    A.set_state([0, 0])
    np.array(A[leaf].as_matrix(), copy=False)[...] = _node(tiny)
    before = np.array(A.todense()).ravel()
    A.orthogonalise()
    for i in range(A.ntensors()):
        assert np.all(np.isfinite(np.array(A[i].as_matrix()))), "node %d is not finite" % i
    assert np.allclose(np.array(A.todense()).ravel(), before, atol=1e-12)
    A.truncate(1e-12, 0, True)
    assert np.all(np.isfinite(np.array(A.todense())))


def _leaf(entries, dim, bond=2):
    A = np.zeros((dim, bond), dtype=np.complex128)
    for (i, j), v in entries.items():
        A[i, j] = v
    return A


# Matrices without a subnormal entry on which MKL's gesvd returned NaN (info 0) or did not converge: products of their entries
# underflow.  The first two are inputs of the host decomposition of the device build (Holstein chain of 32 sites, P3HT), the
# third is from a Trotter circuit run.
SQUARE_UNDERFLOW = {
    "holstein32": _leaf({(0, 0): 5.40469042217660130e-14 - 5.33064854331598634e-05j, (1, 0): 3.34557765341124515e-154 - 1.57701870276717323e-155j,
                         (2, 0): -2.89338237641480715e-162 - 6.12107228169311364e-161j, (3, 0): -7.95123315689514518e-168 + 3.76788996555962430e-169j,
                         (4, 0): 2.54755080291182137e-176 + 5.36333218815196808e-175j, (0, 1): -1.00662048017999160e-172 + 9.41332852149470480e-175j}, 16),
    "p3ht": _leaf({(0, 0): -2.17104428586089229e-42 + 1.19312798911734292e-38j, (6, 0): 2.90578212131106283e-174 + 4.95303854812091592e-173j,
                   (0, 1): -1.13888719330288976e-176 + 7.19250149678353785e-177j}, 12),
    "circuit": _leaf({(0, 0): 0.99999999999999767 - 4.1584777463862948e-18j, (0, 1): -4.7322087446671188e-271 + 1.9678784755952885e-288j,
                      (2, 0): -4.5032113377933503e-35 + 3.0814879110195668e-33j, (2, 1): 2.1310136071789856e-305 - 1.458224403911284e-303j}, 4),
}


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("leaf", [1, 2])
@pytest.mark.parametrize("name", sorted(SQUARE_UNDERFLOW))
def test_decomposition_of_a_node_whose_squares_underflow_is_finite_and_accurate(name, leaf, transpose):
    M = SQUARE_UNDERFLOW[name]
    if transpose:
        M = np.ascontiguousarray(M[::-1, ::-1])
    dim = M.shape[0]
    A = ttn(ntreeBuilder.mps_tree([dim, dim], 2), dtype=np.complex128)
    A.set_state([0, 0])
    np.array(A[leaf].as_matrix(), copy=False)[...] = M
    before = np.array(A.todense()).ravel()
    scale = np.max(np.abs(M))
    A.orthogonalise()
    for i in range(A.ntensors()):
        assert np.all(np.isfinite(np.array(A[i].as_matrix()))), "node %d is not finite" % i
    after = np.array(A.todense()).ravel()
    assert np.max(np.abs(after - before)) <= 1e-12 * scale
    # singular values across the bond, against numpy's of the state before the decomposition
    sv_ref = np.linalg.svd(before.reshape(dim, dim), compute_uv=False)
    A.truncate(0.0, 0, True)
    assert np.all(np.isfinite(np.array(A.todense())))
    sv = np.linalg.svd(np.array(A.todense()).reshape(dim, dim), compute_uv=False)
    assert np.max(np.abs(sv - sv_ref)) <= 1e-12 * scale


def test_generate_gives_up_on_a_basis_that_is_not_finite():
    basis = np.zeros((2, 4), dtype=np.complex128)
    basis[0, 0] = 1.0
    basis[1, :] = np.nan
    with pytest.raises(Exception):
        OrthogonalVector.generate(matrix(basis, dtype=np.complex128, backend="blas"), random_engine("blas"))
