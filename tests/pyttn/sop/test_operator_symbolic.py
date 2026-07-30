import os
os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest
from pyttn import system_modes, tls_mode, convert_to_dense, ntreeBuilder, ttn, sop_operator, matrix_element, tdvp
from pyttn import sOP, SOP
from pyttn.ttns.sop.sSOPExt import coeff_real, coeff_complex



sxmat = np.array([[0, 1], [1, 0]])
symat = np.array([[0, -1.0j], [1.0j, 0]])
szmat = np.array([[1, 0], [0, -1]])

spmat = (sxmat + 1.0j * symat) / 2.0
smmat = (sxmat - 1.0j * symat) / 2.0

s00 = np.zeros((2, 2))
s01 = np.zeros((2, 2))
s10 = np.zeros((2, 2))
s11 = np.zeros((2, 2))
s00[0, 0] = 1
s01[0, 1] = 1
s10[1, 0] = 1
s11[1, 1] = 1

ops = [
    ["s+", spmat],
    ["s-", smmat],
    ["sx", sxmat],
    ["sy", symat],
    ["sz", szmat],
    ["|0><0|", s00],
    ["|0><1|", s01],
    ["|1><0|", s10],
    ["|1><1|", s11],
]

two_body_ops = []
for op1 in ops:
    for op2 in ops:
        two_body_ops.append([op1, op2])


@pytest.mark.parametrize("op", ops)
def test_sOP(op):
    # test whether it works when we are dealing with a single mode
    def test_1(label, mat):
        sysinf = system_modes(1)
        sysinf[0] = tls_mode()

        H = sOP(label, 0)
        mat2 = convert_to_dense(H, sysinf)
        assert np.allclose(np.array(mat2), mat)

    # test whether it works when we are dealing with a single mode
    def test_2(label, mat, mi):
        mi = mi % 3
        sysinf = system_modes(1)
        sysinf[0] = [tls_mode(), tls_mode(), tls_mode()]

        Id = np.identity(2)

        if mi == 0:
            mat = np.kron(mat, np.kron(Id, Id))
        elif mi == 1:
            mat = np.kron(Id, np.kron(mat, Id))
        elif mi == 2:
            mat = np.kron(Id, np.kron(Id, mat))

        H = sOP(label, mi)
        mat2 = convert_to_dense(H, sysinf)
        assert np.allclose(np.array(mat2), mat)

    test_1(op[0], op[1])

    # test whether the boson operators works when created as a composite mode at various positions
    for mi in range(3):
        test_2(op[0], op[1], mi)


@pytest.mark.parametrize("op1, op2", two_body_ops)
def test_sPOP(op1, op2):
    # test whether it works when we are dealing with a single mode
    def test_1(label, label2, mat, mat2):
        sysinf = system_modes(1)
        sysinf[0] = [tls_mode(), tls_mode()]

        H = sOP(label, 0) * sOP(label2, 1)
        conv = convert_to_dense(H, sysinf)
        assert np.allclose(np.array(conv), np.kron(mat, mat2))

    for op1 in ops:
        for op2 in ops:
            test_1(op1[0], op2[0], op1[1], op2[1])


@pytest.mark.parametrize("op1, op2", two_body_ops)
def test_sNBO(op1, op2):
    # test whether it works when we are dealing with a single mode
    def test_1(label, label2, mat, mat2):
        sysinf = system_modes(1)
        sysinf[0] = [tls_mode(), tls_mode()]

        H = 2.0 * sOP(label, 0) * sOP(label2, 1)
        conv = convert_to_dense(H, sysinf)

        assert np.allclose(np.array(conv), 2.0 * np.kron(mat, mat2))

    for op1 in ops:
        for op2 in ops:
            test_1(op1[0], op2[0], op1[1], op2[1])  #


@pytest.mark.parametrize("op1, op2", two_body_ops)
def test_sSOP(op1, op2):
    # test whether it works when we are dealing with a single mode
    def test_1(label, label2, mat, mat2):
        sysinf = system_modes(1)
        sysinf[0] = [tls_mode(), tls_mode(), tls_mode()]

        H = (
            2.0 * sOP(label, 0) * sOP(label2, 1)
            + 1.0j * sOP(label, 0) * sOP(label2, 2)
            + 3 * sOP(label, 2)
        )
        conv = convert_to_dense(H, sysinf)

        id = np.identity(2)
        res = (
            2.0 * np.kron(mat, np.kron(mat2, id))
            + 1.0j * np.kron(mat, np.kron(id, mat2))
            + 3.0 * np.kron(id, np.kron(id, mat))
        )
        assert np.allclose(np.array(conv), res)

    for op1 in ops:
        for op2 in ops:
            test_1(op1[0], op2[0], op1[1], op2[1])  #


@pytest.mark.parametrize("op1, op2", two_body_ops)
def test_SOP(op1, op2):
    # test whether it works when we are dealing with a single mode
    def test_1(label, label2, mat, mat2):
        sysinf = system_modes(1)
        sysinf[0] = [tls_mode(), tls_mode(), tls_mode()]

        H = SOP(3)
        H = (
            2.0 * sOP(label, 0) * sOP(label2, 1)
            + 1.0j * sOP(label, 0) * sOP(label2, 2)
            + 3 * sOP(label, 2)
        )
        conv = convert_to_dense(H, sysinf)

        id = np.identity(2)
        res = (
            2.0 * np.kron(mat, np.kron(mat2, id))
            + 1.0j * np.kron(mat, np.kron(id, mat2))
            + 3.0 * np.kron(id, np.kron(id, mat))
        )
        assert np.allclose(np.array(conv), res)

    for op1 in ops:
        for op2 in ops:
            test_1(op1[0], op2[0], op1[1], op2[1])  #


# =============================================================================
# Scalar/coeff addition and subtraction
# =============================================================================


def _sysinfo_1():
    sysinf = system_modes(1)
    sysinf[0] = tls_mode()
    return sysinf


@pytest.mark.parametrize("scalar", [2.5, -1.0, 2.0j, 1.0 + 2.0j])
def test_sOP_scalar_add_sub(scalar):
    sysinf = _sysinfo_1()
    sz = sOP("sz", 0)
    Id = np.identity(2)

    assert np.allclose(convert_to_dense(sz + scalar, sysinf), szmat + scalar * Id)
    assert np.allclose(convert_to_dense(scalar + sz, sysinf), szmat + scalar * Id)
    assert np.allclose(convert_to_dense(sz - scalar, sysinf), szmat - scalar * Id)
    assert np.allclose(convert_to_dense(scalar - sz, sysinf), scalar * Id - szmat)


@pytest.mark.parametrize("coeff_cls,value", [(coeff_real, 2.5), (coeff_complex, 1.0 + 2.0j)])
def test_sOP_coeff_add_sub(coeff_cls, value):
    sysinf = _sysinfo_1()
    sz = sOP("sz", 0)
    c = coeff_cls(value)
    Id = np.identity(2)

    assert np.allclose(convert_to_dense(sz + c, sysinf), szmat + value * Id)
    assert np.allclose(convert_to_dense(c + sz, sysinf), szmat + value * Id)
    assert np.allclose(convert_to_dense(sz - c, sysinf), szmat - value * Id)
    assert np.allclose(convert_to_dense(c - sz, sysinf), value * Id - szmat)


def test_sPOP_scalar_add_sub():
    sysinf = system_modes(1)
    sysinf[0] = [tls_mode(), tls_mode()]
    pop = sOP("sz", 0) * sOP("sz", 1)
    expected = np.kron(szmat, szmat)
    Id = np.identity(4)

    assert np.allclose(convert_to_dense(pop + 1.5, sysinf), expected + 1.5 * Id)
    assert np.allclose(convert_to_dense(1.5 + pop, sysinf), expected + 1.5 * Id)
    assert np.allclose(convert_to_dense(pop - 1.5, sysinf), expected - 1.5 * Id)
    assert np.allclose(convert_to_dense(1.5 - pop, sysinf), 1.5 * Id - expected)


def test_sNBO_scalar_add_sub():
    sysinf = system_modes(1)
    sysinf[0] = [tls_mode(), tls_mode()]
    nbo = 2.0 * sOP("sz", 0) * sOP("sz", 1)
    expected = 2.0 * np.kron(szmat, szmat)
    Id = np.identity(4)

    assert np.allclose(convert_to_dense(nbo + 0.5, sysinf), expected + 0.5 * Id)
    assert np.allclose(convert_to_dense(0.5 + nbo, sysinf), expected + 0.5 * Id)
    assert np.allclose(convert_to_dense(nbo - 0.5, sysinf), expected - 0.5 * Id)
    assert np.allclose(convert_to_dense(0.5 - nbo, sysinf), 0.5 * Id - expected)


def test_sSOP_scalar_add_sub():
    sysinf = system_modes(1)
    sysinf[0] = [tls_mode(), tls_mode()]
    ssop = sOP("sz", 0) + sOP("sz", 1)
    Id = np.identity(2)
    expected = np.kron(szmat, Id) + np.kron(Id, szmat)
    Id4 = np.identity(4)

    assert np.allclose(convert_to_dense(ssop + 1.0, sysinf), expected + 1.0 * Id4)
    assert np.allclose(convert_to_dense(1.0 + ssop, sysinf), expected + 1.0 * Id4)
    assert np.allclose(convert_to_dense(ssop - 1.0, sysinf), expected - 1.0 * Id4)
    assert np.allclose(convert_to_dense(1.0 - ssop, sysinf), 1.0 * Id4 - expected)


def _eval_sop_shift(sop_expr, sysinf):
    """convert_to_dense doesn't reflect SOP.Eshift (a side-channel, not a term) - evaluate
    via sop_operator/matrix_element instead, which does."""
    topo = ntreeBuilder.mps_tree([2, 2], 4)
    A = ttn(topo, dtype=np.complex128)
    A.set_state([0, 0])
    h = sop_operator(sop_expr, A, sysinf)
    mel = matrix_element(A)
    return np.real(mel(h, A))


def test_SOP_scalar_add_sub_via_dynamics():
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()

    H = SOP(2)
    H += sOP("sz", 0)
    H += sOP("sz", 1)
    # <sz0 + sz1> on |00> is 2.0

    assert _eval_sop_shift(H + 2.5, sysinf) == pytest.approx(2.0 + 2.5)
    assert _eval_sop_shift(2.5 + H, sysinf) == pytest.approx(2.0 + 2.5)
    assert _eval_sop_shift(H - 1.0, sysinf) == pytest.approx(2.0 - 1.0)
    assert _eval_sop_shift(1.0 - H, sysinf) == pytest.approx(1.0 - 2.0)


@pytest.mark.parametrize("coeff_cls,value", [(coeff_real, 2.5), (coeff_complex, 2.5)])
def test_SOP_coeff_add_sub_via_dynamics(coeff_cls, value):
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()

    H = SOP(2)
    H += sOP("sz", 0)
    H += sOP("sz", 1)
    c = coeff_cls(value)

    assert _eval_sop_shift(H + c, sysinf) == pytest.approx(2.0 + value)
    assert _eval_sop_shift(c + H, sysinf) == pytest.approx(2.0 + value)
    assert _eval_sop_shift(H - c, sysinf) == pytest.approx(2.0 - value)
    assert _eval_sop_shift(c - H, sysinf) == pytest.approx(value - 2.0)


# =============================================================================
# Integer power
#
# Note: `convert_to_dense` doesn't correctly multiply repeated factors on the *same*
# mode within a single product term (a pre-existing characteristic of sPOP/prodOP's
# dense conversion, unrelated to power) - repeated-mode products (exactly what
# squaring a single-mode operator produces) are verified via product_operator/
# sop_operator + matrix_element instead, which handle them correctly.
# =============================================================================


def _eval_product(expr, sysinf):
    topo = ntreeBuilder.mps_tree([2, 2], 4)
    A = ttn(topo, dtype=np.complex128)
    A.set_state([0, 0])
    from pyttn import product_operator
    op = product_operator(expr, sysinf)
    mel = matrix_element(A)
    return np.real(mel(op, A))


def test_sOP_integer_power():
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()
    sz = sOP("sz", 0)
    assert _eval_product(sz**2, sysinf) == pytest.approx(1.0)
    assert _eval_product(sz**3, sysinf) == pytest.approx(1.0)  # <sz> on |0> is 1


def test_sPOP_integer_power():
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()
    pop = sOP("sz", 0) * sOP("sz", 1)
    assert _eval_product(pop**2, sysinf) == pytest.approx(1.0)


def test_sNBO_integer_power():
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()
    nbo = 2.0 * sOP("sz", 0) * sOP("sz", 1)
    assert _eval_product(nbo**2, sysinf) == pytest.approx(4.0)


def test_sSOP_integer_power():
    # sSOP squaring produces cross terms - compile to a SOP (via +=, which sums sSOP's
    # terms into a fresh SOP) and evaluate through sop_operator/matrix_element.
    sysinf = system_modes(2)
    sysinf[0] = tls_mode()
    sysinf[1] = tls_mode()
    ssop = sOP("sz", 0) + sOP("sz", 1)
    ssop2 = ssop**2
    H = SOP(2)
    H += ssop2
    # (sz0+sz1)**2 = sz0**2 + sz0*sz1 + sz1*sz0 + sz1**2 -> <.> on |00> is 1+1+1+1 = 4
    assert _eval_sop_shift(H, sysinf) == pytest.approx(4.0)


def test_SOP_has_no_pow():
    # SOP<T> (the compiled representation) has no SOP*SOP multiplication, so power isn't
    # available at that level - build the power via sSOP/sOP/sPOP/sNBO and compile instead.
    H = SOP(2)
    H += sOP("sz", 0)
    with pytest.raises(TypeError):
        H**2


@pytest.mark.parametrize("op", [sOP("sz", 0), sOP("sz", 0) * sOP("sz", 1)])
def test_integer_power_rejects_non_positive(op):
    with pytest.raises(ValueError):
        op**0
    with pytest.raises(ValueError):
        op**-1
    with pytest.raises(TypeError):
        op**1.5


# =============================================================================
# Dynamics-level sanity check
#
# Adding a constant to a Hamiltonian must not change the time evolution of any
# physical observable (it only ever contributes an unobservable global phase);
# it should shift the energy expectation value by exactly that constant.
# =============================================================================


def test_scalar_shifted_hamiltonian_matches_unshifted_dynamics():
    N = 3
    J, h_field, shift = 1.0, 0.7, 3.25

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()

    def _tfim():
        H = SOP(N)
        for i in range(N):
            H += -h_field * sOP("sx", i)
        for i in range(N - 1):
            H += -J * sOP("sz", i) * sOP("sz", i + 1)
        return H

    H_plain = _tfim()
    H_shifted = _tfim() + shift

    topo = ntreeBuilder.mps_tree([2] * N, 8)
    A1 = ttn(topo, dtype=np.complex128)
    A1.random()
    A1.normalise()
    A2 = copy.deepcopy(A1)

    h1 = sop_operator(H_plain, A1, sysinf)
    h2 = sop_operator(H_shifted, A2, sysinf)

    op_sz0 = sOP("sz", 0)
    from pyttn import site_operator
    sz0 = site_operator(op_sz0, sysinf)

    mel1 = matrix_element(A1)
    mel2 = matrix_element(A2)

    sweep1 = tdvp(A1, h1, krylov_dim=12)
    sweep1.dt = 0.05
    sweep1.coefficient = -1.0j
    sweep2 = tdvp(A2, h2, krylov_dim=12)
    sweep2.dt = 0.05
    sweep2.coefficient = -1.0j

    energy1_t0 = np.real(mel1(h1, A1))
    energy2_t0 = np.real(mel2(h2, A2))
    assert energy2_t0 == pytest.approx(energy1_t0 + shift, abs=1e-8)

    sz_plain, sz_shifted = [], []
    for _ in range(6):
        sweep1.step(A1, h1)
        sweep2.step(A2, h2)
        sz_plain.append(np.real(mel1(sz0, A1)))
        sz_shifted.append(np.real(mel2(sz0, A2)))

    # the constant shift must not perturb the physical <sz0> trajectory at all
    assert np.allclose(sz_plain, sz_shifted, atol=1e-8)

    # ... but it must still shift the energy expectation by exactly `shift`, throughout
    energy1 = np.real(mel1(h1, A1))
    energy2 = np.real(mel2(h2, A2))
    assert energy2 == pytest.approx(energy1 + shift, abs=1e-6)