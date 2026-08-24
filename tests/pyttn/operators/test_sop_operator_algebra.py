import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import SOP, matrix_element, sOP, sop_operator, spin_mode, system_modes, ttn
from pyttn.ttnpp import combine

# Python port of src/sop_operator_algebra_test.cpp - the first "add two
# sop_operators" facility in this codebase (combine()), exercised through the
# real pybind11 bindings.  Ground truth is entirely pre-existing, independently
# trusted machinery: SOP<T>-string-built operators and matrix_element.


def _field_sop(N, h):
    sop = SOP(N)
    for i in range(N):
        sop += -h * sOP("sx", i)
    return sop


def _coupling_sop(N, J, bonds):
    sop = SOP(N)
    for i, j in bonds:
        sop += -J * sOP("sz", i) * sOP("sz", j)
    return sop


@pytest.mark.parametrize(
    "label, N, topo, bonds",
    [
        ("MPS chain", 5, "(1(2(2))(2(2(2))(2(2(2))(2(2(2))(1(2))))))", [(0, 1), (1, 2), (2, 3), (3, 4)]),
        ("star topology (arity 3)", 3, "(1(1(2))(1(2))(1(2)))", [(0, 1), (0, 2), (1, 2)]),
        ("mixed-arity multi-level topology", 4, "(1(1(2))(1(1(2))(1(2)))(1(2)))", [(0, 1), (1, 2), (2, 3), (0, 3), (1, 3)]),
    ],
)
def test_combine_linearity(label, N, topo, bonds):
    sopA = _field_sop(N, 1.3)
    sopB = _coupling_sop(N, 0.7, bonds)

    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = spin_mode(2)

    opA = sop_operator(sopA, ref, sysinf)
    opB = sop_operator(sopB, ref, sysinf)
    opC = combine(opA, opB)
    opC_rev = combine(opB, opA)

    rng = np.random.default_rng(2026)
    maxerr = 0.0
    maxerr_rev = 0.0
    for _ in range(6):
        psi = ttn(topo, dtype=complex)
        psi.set_seed(int(rng.integers(1, 1 << 30)))
        psi.random()

        mel = matrix_element(psi, nbuffers=1)
        eA = mel(opA, psi)
        eB = mel(opB, psi)
        eC = mel(opC, psi)
        eC_rev = mel(opC_rev, psi)

        maxerr = max(maxerr, abs(eC - (eA + eB)))
        maxerr_rev = max(maxerr_rev, abs(eC_rev - (eA + eB)))

    assert maxerr < 1e-9, f"{label}: combine(A,B) linearity failed (err={maxerr})"
    assert maxerr_rev < 1e-9, f"{label}: combine(B,A) disagrees with combine(A,B) (err={maxerr_rev})"


def test_combine_eshift_adds():
    N = 4
    topo = "(1(1(2))(1(2))(1(2))(1(2)))"
    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = spin_mode(2)

    opA = sop_operator(_field_sop(N, 1.0), ref, sysinf)
    opB = sop_operator(_coupling_sop(N, 1.0, [(0, 1), (1, 2), (2, 3)]), ref, sysinf)
    opA.set_Eshift(complex(0.5, 0.0))
    opB.set_Eshift(complex(-0.2, 0.0))
    opC = combine(opA, opB)

    assert abs(opC.Eshift - (opA.Eshift + opB.Eshift)) < 1e-12
