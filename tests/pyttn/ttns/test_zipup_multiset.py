"""Tests of the zipup of a multiset ttn, whose rows each keep the orthogonality centre their operands share."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import SOP, ms_ttn, multiset_SOP, multiset_sop_operator, ntreeBuilder, sOP, system_modes, tls_mode
from pyttn import ttnpp as tp

N = 6
CHI = 8
NSET = 2


def _topology(name):
    if name == "mps":
        return ntreeBuilder.mps_tree([2] * N, CHI)
    return ntreeBuilder.mlmctdh_tree([2] * N, 2, CHI)


def _operator(A):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    sop = SOP(N)
    for i in range(N):
        sop += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    H = multiset_SOP(NSET, N)
    H[0, 0] += sop
    H[1, 1] += sop
    H[0, 1] += -0.6
    H[1, 0] += -0.6
    return multiset_sop_operator(H, A, sysinf)


def _state(topo, centre):
    A = ms_ttn(NSET, _topology(topo), dtype=np.complex128)
    A.set_seed(31)
    A.random()
    A.set_orthogonality_centre(centre)
    return A


def _apply(H, A, topo, mode, nbond=1000):
    C = ms_ttn(NSET, _topology(topo), dtype=np.complex128)
    expr = tp.msttnExpression_complex()
    expr += tp.ms_sop_ttn_contraction_term_complex(H, A)
    expr.mode = mode
    expr.nbond = nbond
    expr.evaluate(C)
    return C


@pytest.mark.parametrize("topo", ["mps", "binary"])
@pytest.mark.parametrize("centre", [0, 3])
def test_a_multiset_zipup_keeps_the_centre_of_its_operand(topo, centre):
    """Every row distributes its operands' bond weights from their shared centre and collects back to it, so the result keeps it."""
    A = _state(topo, centre)
    H = _operator(A)
    exact = _apply(H, A, topo, tp.eval_mode.exact)
    got = _apply(H, A, topo, tp.eval_mode.zipup)
    assert np.max(np.abs(np.asarray(got.todense()) - np.asarray(exact.todense()))) < 1e-10
    assert got.has_orthogonality_centre() and got.orthogonality_centre() == centre
    assert abs(got.norm() - np.linalg.norm(np.asarray(got.todense()))) < 1e-10
