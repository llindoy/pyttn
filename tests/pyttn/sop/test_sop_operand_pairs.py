import operator

import numpy as np
import pytest

from pyttn import sOP, coeff, system_modes, boson_mode

SYS = system_modes(2)
SYS[0] = boson_mode(3)
SYS[1] = boson_mode(3)
ID = np.eye(9)


def operands():
    return {
        "sOP": sOP("adag", 0),
        "sPOP": sOP("a", 0) * sOP("n", 0) * sOP("adag", 1),
        "sNBO_r": 0.5 * (sOP("n", 0) * sOP("a", 0)),
        "sNBO_c": (0.5 + 1j) * (sOP("a", 0) * sOP("adag", 1)),
        "sSOP_r": sOP("a", 0) + 2.0 * (sOP("adag", 0) * sOP("a", 1)),
        "sSOP_c": 1j * sOP("adag", 0) + sOP("n", 1) * sOP("a", 0),
        "float": 1.5,
        "complex": 0.5 - 2j,
        "coeff_r": coeff(0.7, dtype=np.float64),
        "coeff_c": coeff(0.3 + 0.2j),
    }


OPERATORS = ["sOP", "sPOP", "sNBO_r", "sNBO_c", "sSOP_r", "sSOP_c"]
BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def dense(x):
    if isinstance(x, (float, complex)):
        return x * ID
    if type(x).__name__.startswith("coeff"):
        return complex(x(0.0)) * ID
    return np.asarray(x.todense(SYS))


def expected_type(lhs, op, rhs):
    dtype = "complex" if any(n.endswith("_c") or n == "complex" for n in (lhs, rhs)) else "real"
    kinds = {lhs.split("_")[0], rhs.split("_")[0]}
    if op != "*" or "sSOP" in kinds:
        return "sSOP_" + dtype
    if kinds <= {"sOP", "sPOP"}:
        return "sPOP"
    return "sNBO_" + dtype


PAIRS = [(l, o, r) for o in BINARY for l in operands() for r in operands() if l in OPERATORS or r in OPERATORS]


@pytest.mark.parametrize("lhs,op,rhs", PAIRS)
def test_operand_pair(lhs, op, rhs):
    """Every sum, difference and product of an operator with an operator, scalar or coeff has its type and its matrix."""
    o = operands()
    a, b = o[lhs], o[rhs]
    r = BINARY[op](a, b)
    assert type(r).__name__ == expected_type(lhs, op, rhs)
    ref = dense(a) @ dense(b) if op == "*" else BINARY[op](dense(a), dense(b))
    np.testing.assert_allclose(dense(r), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lhs,c", [("sSOP_r", 0.5), ("sSOP_c", 0.5j)])
def test_inplace_product_order(lhs, c):
    """An in-place product of sums multiplies on the right."""
    a = operands()[lhs]
    b = c * sOP("a", 0) + sOP("n", 0) * sOP("adag", 1)
    ref = dense(a) @ dense(b)
    assert np.max(np.abs(ref - dense(b) @ dense(a))) > 1e-3
    a *= b
    np.testing.assert_allclose(dense(a), ref, rtol=1e-12, atol=1e-12)
