import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import matrix_element, ms_ttn
from pyttn.ttnpp import ms_ttn_matrix_complex, ms_ttn_to_sop, ms_ttn_to_sop_report
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

# Python port of src/ms_ttn_to_sop_test.cpp - the multiset generalisation of
# ttn_to_sop (nset*nset independent single-set promotions assembled via
# multiset_sop_operator's new raw block-matrix constructor), exercised through
# the real pybind11 bindings.
#
# Ground truth: for a product-basis multiset state localised entirely in
# electronic/set index s0 (ms_ttn.set_state(s0, occ)), <psi|H|psi> must equal
# V_{s0,s0}(occ); and for bra/ket in DIFFERENT sets s0 != s1 with the SAME
# spatial occupation, <bra(s0,occ)|H|ket(s1,occ)> must equal V_{s0,s1}(occ)
# (H's (s0,s1) block is diagonal in the spatial basis by construction), while
# mismatched spatial occupations must vanish.

TOPO = "(1(2(3))(2(3))(2(4)))"
DIMS = [3, 3, 4]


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


@pytest.fixture(scope="module")
def matrix_and_operator():
    nset = 3
    V = ms_ttn_matrix_complex(nset, TOPO)
    rng_seed = 9001
    for i in range(nset):
        for j in range(nset):
            A = V[i, j]
            A.set_seed(rng_seed)
            A.random()
            V[i, j] = A
            rng_seed += 1

    rep = ms_ttn_to_sop_report()
    H = ms_ttn_to_sop(V, ttn_to_sop_options(), rep)
    return nset, V, H, rep


def test_ms_ttn_to_sop_report(matrix_and_operator):
    nset, V, H, rep = matrix_and_operator
    assert rep.total_terms > 0
    assert len(rep.blocks) == nset * nset


def test_ms_ttn_to_sop_diagonal_block(matrix_and_operator):
    nset, V, H, rep = matrix_and_operator
    rng = np.random.default_rng(4242)
    maxerr = 0.0
    for _ in range(15):
        s0 = int(rng.integers(0, nset))
        occ = [int(rng.integers(0, d)) for d in DIMS]

        psi = ms_ttn(nset, TOPO, dtype=complex)
        psi.set_state(s0, occ)

        mel = matrix_element(psi, nbuffers=1)
        e = mel(H, psi)
        exact = _value(V[s0, s0], occ)
        maxerr = max(maxerr, abs(e - exact))
    assert maxerr < 1e-8, f"<psi(s0)|H|psi(s0)> != V(s0,s0)(occ) (max err={maxerr})"


def test_ms_ttn_to_sop_offdiagonal_block(matrix_and_operator):
    nset, V, H, rep = matrix_and_operator
    rng = np.random.default_rng(1234)
    maxerr_offdiag = 0.0
    maxerr_offocc = 0.0
    for _ in range(15):
        s0 = int(rng.integers(0, nset))
        s1 = int(rng.integers(0, nset))
        if s1 == s0:
            s1 = (s1 + 1) % nset
        occ = [int(rng.integers(0, d)) for d in DIMS]

        bra = ms_ttn(nset, TOPO, dtype=complex)
        bra.set_state(s0, occ)
        ket = ms_ttn(nset, TOPO, dtype=complex)
        ket.set_state(s1, occ)

        mel = matrix_element(bra, ket, nbuffers=1)
        e = mel(H, bra, ket)
        exact = _value(V[s0, s1], occ)
        maxerr_offdiag = max(maxerr_offdiag, abs(e - exact))

        occ2 = list(occ)
        occ2[0] = (occ2[0] + 1) % DIMS[0]
        ket2 = ms_ttn(nset, TOPO, dtype=complex)
        ket2.set_state(s1, occ2)
        mel2 = matrix_element(bra, ket2, nbuffers=1)
        e2 = mel2(H, bra, ket2)
        maxerr_offocc = max(maxerr_offocc, abs(e2))

    assert maxerr_offdiag < 1e-8, f"<bra(s0,occ)|H|ket(s1,occ)> != V(s0,s1)(occ) (max err={maxerr_offdiag})"
    assert maxerr_offocc < 1e-8, f"cross-set matrix element should vanish for mismatched occupations (max |e|={maxerr_offocc})"
