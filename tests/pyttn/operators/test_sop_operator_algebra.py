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


def _product_basis(topo, dims):
    """Every product basis state of the tree, for brute-force densification."""
    total = int(np.prod(dims))
    basis = []
    for flat in range(total):
        occ, rem = [], flat
        for d in reversed(dims):
            occ.append(rem % d)
            rem //= d
        b = ttn(topo, dtype=complex)
        b.set_state(occ[::-1])
        basis.append(b)
    return basis


def _densify(op, basis):
    mel = matrix_element(basis[0], nbuffers=1)
    n = len(basis)
    out = np.zeros((n, n), dtype=complex)
    for j in range(n):
        for i in range(n):
            out[i, j] = mel(op, basis[i], basis[j])
    return out


@pytest.mark.parametrize(
    "label, N, topo, sopA_terms, sopB_terms",
    [
        # A is a single one-site product: its leaf bond dimension (1) is smaller
        # than the number of site operators bound to mode 0 (sx plus the
        # identity), which combine() used to conflate when shifting B's leaf
        # operator indices.
        (
            "single-site A",
            2,
            "(1(2)(2))",
            [(0.7, [("sx", 0)])],
            [(0.5, [("sx", 0), ("sx", 1)])],
        ),
        # both operands carry two distinct non-identity operators per site:
        # three site operators per mode against only two bond terms.
        (
            "two operators per site",
            3,
            "(1(2)(1(2)(2)))",
            [(0.9, [("sx", i)]) for i in range(3)] + [(0.4, [("sz", i)]) for i in range(3)],
            [(0.7, [("sz", i), ("sz", i + 1)]) for i in range(2)],
        ),
    ],
)
def test_combine_matches_sum_of_densified_operands(label, N, topo, sopA_terms, sopB_terms):
    def build(terms):
        s = SOP(N)
        for coeff, ops in terms:
            t = coeff
            for lab, mode in ops:
                t = t * sOP(lab, mode)
            s += t
        return s

    ref = ttn(topo, dtype=complex)
    ref.set_seed(1)
    ref.random()
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = spin_mode(2)

    opA = sop_operator(build(sopA_terms), ref, sysinf)
    opB = sop_operator(build(sopB_terms), ref, sysinf)

    basis = _product_basis(topo, [2] * N)
    dA = _densify(opA, basis)
    dB = _densify(opB, basis)
    for order, (X, Y) in (("A+B", (opA, opB)), ("B+A", (opB, opA))):
        dC = _densify(combine(X, Y), basis)
        err = float(np.max(np.abs(dC - (dA + dB))))
        assert err < 1e-10, f"{label}: combine {order} != A + B (max err={err})"
