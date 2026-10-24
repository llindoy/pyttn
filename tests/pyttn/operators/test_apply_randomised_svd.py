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

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn.ttnpp as tp
from pyttn import (
    Op,
    OpApplication,
    TrotterSequence,
    matrix_element,
    ntreeBuilder,
    tls_mode,
    ttn,
)
from pyttn.ttns.sop import OperatorBuilder, SystemInfo

D = 4
N = 8
CAPACITY = 24
NPRODUCTS = 6
WEIGHT_DECAY = 0.4
TOL = 1e-3

RSVD_KW = {
    "randomised_min_dimension": 6,
    "randomised_max_fraction": 0.9,
    "randomised_oversampling": 4,
    "randomised_power_iterations": 2,
}


def _low_rank_state(seed=5):
    """A normalised sum_k WEIGHT_DECAY**k |product_state_k>, truncated back to its own rank after
    every addition so that every bond stays within CAPACITY.

    :param seed: Seed of the product states' configurations.
    :type seed: int, optional
    """
    rng = np.random.default_rng(seed)
    topo = ntreeBuilder.mps_tree([D] * N, CAPACITY)
    A = None
    for k in range(NPRODUCTS):
        B = ttn(topo, dtype=np.complex128)
        B.set_state([int(rng.integers(0, D)) for _ in range(N)])
        term = WEIGHT_DECAY**k * B
        A = term if A is None else A + term
        A.truncate(tol=1e-14)
    A.normalise()
    return A


def _gate(modes, rng):
    """A Haar-random unitary Op acting on the given modes.

    :param modes: Modes the gate acts on.
    :type modes: list[int]
    :param rng: Source of the random matrix.
    :type rng: numpy.random.Generator
    """
    d = D ** len(modes)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(M)
    return Op(
        Q * (np.diag(R) / np.abs(np.diag(R))),
        list(modes),
        [D] * len(modes),
        dtype=np.complex128,
    )


def _weak_gate(modes, rng, theta=1e-5):
    """A weakly entangling unitary Op, exp(-i theta H) for a random Hermitian H.

    :param modes: Modes the gate acts on.
    :type modes: list[int]
    :param rng: Source of the random matrix.
    :type rng: numpy.random.Generator
    :param theta: The strength of the gate. (Default: 1e-5)
    :type theta: float, optional
    """
    d = D ** len(modes)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    w, V = np.linalg.eigh(0.5 * (M + M.conj().T))
    return Op(
        np.ascontiguousarray((V * np.exp(-1j * theta * w)) @ V.conj().T),
        list(modes),
        [D] * len(modes),
        dtype=np.complex128,
    )


def _dense(A):
    """The dense amplitude vector of a state.

    :param A: The state to densify.
    :type A: ttn
    """
    return np.array(A.todense()).ravel()


def _overlap(A, B):
    """|<A|B>| of two normalised states.

    :param A: The first state.
    :type A: ttn
    :param B: The second state.
    :type B: ttn
    """
    return abs(np.vdot(_dense(A), _dense(B)))


def _norm(A):
    """The 2-norm of a state's dense amplitude vector.

    :param A: The state to measure.
    :type A: ttn
    """
    return float(np.linalg.norm(_dense(A)))


def _sz_expectation(A):
    """<A|sz_0|A> for a diagonal one-body observable on the first mode.

    :param A: The state to measure.
    :type A: ttn
    """
    sz = Op(
        np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128),
        [0],
        [D],
        dtype=np.complex128,
    )
    return float(np.real(matrix_element(A, nbuffers=1)(sz @ A, A)))


def _applied(op, mode=None, force_ttno=False, nbond=0, tol=TOL, **kwargs):
    """A fresh low-rank state with one operator applied to it through the chosen route.

    :param op: The operator to apply.
    :type op: Op
    :param mode: The decomposition mode, left at its default when None.
    :type mode: decomposition_mode, optional
    :param force_ttno: Whether to apply the operator through its ttno rather than in place.
    :type force_ttno: bool, optional
    :param nbond: Hard bond cap on the result, 0 leaving it uncapped.
    :type nbond: int, optional
    :param tol: Singular value truncation tolerance.
    :type tol: float, optional
    :param `**kwargs`: Further randomised options to pass as keywords.
    """
    A = _low_rank_state()
    if mode is not None:
        kwargs["decomposition_mode"] = mode
    A.apply_operator(
        op,
        mode=tp.eval_mode.zipup,
        tol=tol,
        nbond=nbond,
        force_ttno=force_ttno,
        **kwargs,
    )
    return A


def _application(A, ops, mode=None, **kwargs):
    """An OpApplication accumulating ops onto A, with tol and the given options set.

    :param A: The state the operators are applied to.
    :type A: ttn
    :param ops: The operators, applied in order.
    :type ops: list[Op]
    :param mode: The decomposition mode, left at its default when None.
    :type mode: decomposition_mode, optional
    :param `**kwargs`: Further randomised options to set as properties.
    """
    app = OpApplication(A, ops[0], dtype=np.complex128, backend="blas")
    for op in ops[1:]:
        app.append(op)
    app.mode = tp.eval_mode.zipup
    app.tol = TOL
    if mode is not None:
        app.decomposition_mode = mode
    for name, value in kwargs.items():
        setattr(app, name, value)
    return app


# ------------------------------------------------------------ apply_operators (the op layer route)


def test_apply_operators_randomised_agrees_with_the_exact_decomposition():
    rng = np.random.default_rng(5)
    ops = [_gate([2, 3], rng), _gate([3, 4], rng)]

    A_exact = _low_rank_state()
    A_rsvd = _low_rank_state()
    A_exact.apply_operators(
        ops,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.qr_first,
    )
    A_rsvd.apply_operators(
        ops,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.randomised,
        **RSVD_KW,
    )

    assert _overlap(A_exact, A_rsvd) == pytest.approx(1.0, abs=TOL)
    assert _sz_expectation(A_exact) == pytest.approx(_sz_expectation(A_rsvd), abs=TOL)


def test_op_application_reports_the_randomised_statistics():
    # a weak gate leaves each bond at about the state's rank, well inside the matricisation, so the sketches are accepted
    rng = np.random.default_rng(21)
    ops = [_weak_gate([2, 3], rng), _weak_gate([3, 4], rng)]

    exact = _application(_low_rank_state(), ops, tp.decomposition_mode.qr_first)
    rsvd = _application(
        _low_rank_state(), ops, tp.decomposition_mode.randomised, **RSVD_KW
    )
    B_exact = exact.evaluate()
    B_rsvd = rsvd.evaluate()

    assert rsvd.randomised_statistics()["accepted"] > 0, rsvd.randomised_statistics()
    assert exact.randomised_statistics() == {
        "accepted": 0,
        "declined": 0,
        "retries": 0,
        "skipped": 0,
    }
    assert _overlap(B_exact, B_rsvd) == pytest.approx(1.0, abs=TOL)


# --------------------------------------------------- apply_operator (the in-place two-body route)


def test_a_truncating_two_body_gate_is_routed_through_its_ttno_to_honour_the_randomised_mode():
    """The in-place two-body application cannot honour decomposition_mode.randomised, so asking for
    it applies the gate through its ttno instead - a different route, still correct to tol."""
    rng = np.random.default_rng(9)
    op = _weak_gate([2, 3], rng)

    A_inplace = _low_rank_state()
    A_rsvd = _low_rank_state()
    A_inplace.apply_operator(op, mode=tp.eval_mode.zipup, tol=TOL)
    A_rsvd.apply_operator(
        op,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.randomised,
        **RSVD_KW,
    )

    assert not np.array_equal(_dense(A_inplace), _dense(A_rsvd))
    assert _overlap(A_inplace, A_rsvd) == pytest.approx(1.0, abs=TOL)


def test_a_single_two_body_gate_accepts_the_randomised_decomposition():
    """The zipup truncates each bond to nbond as it goes, so its sketches meet the cap, and a cap
    factor lets them be accepted there."""
    rng = np.random.default_rng(11)
    ops = [_gate([2, 3], rng)]

    exact = _application(
        _low_rank_state(),
        ops,
        tp.decomposition_mode.qr_first,
        nbond=8,
        intermediate_bond_factor=1.0,
    )
    rsvd = _application(
        _low_rank_state(),
        ops,
        tp.decomposition_mode.randomised,
        nbond=8,
        intermediate_bond_factor=1.0,
        randomised_cap_factor=1.5,
        **RSVD_KW,
    )
    exact.evaluate()
    rsvd.evaluate()

    assert rsvd.randomised_statistics()["accepted"] > 0, rsvd.randomised_statistics()
    assert exact.randomised_statistics() == {
        "accepted": 0,
        "declined": 0,
        "retries": 0,
        "skipped": 0,
    }


def test_a_one_body_gate_truncates_nothing_so_the_randomised_mode_changes_nothing():
    rng = np.random.default_rng(13)
    op = _gate([2], rng)

    A_exact = _low_rank_state()
    A_rsvd = _low_rank_state()
    A_exact.apply_operator(op, mode=tp.eval_mode.zipup, tol=TOL)
    A_rsvd.apply_operator(
        op,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.randomised,
        **RSVD_KW,
    )

    np.testing.assert_allclose(_dense(A_exact), _dense(A_rsvd), rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------------------- a binding bond cap


@pytest.mark.parametrize("nbond", [8, 16, 24, 0])
def test_a_bond_cap_keeps_the_weight_the_exact_decomposition_keeps(nbond):
    """A cap that binds certifies no sketch, so on one and the same route a randomised truncation
    must keep the weight the exact truncation to the same cap keeps, below, at and above the rank."""
    op = _gate([2, 3], np.random.default_rng(11))

    A_exact = _applied(op, tp.decomposition_mode.qr_first, force_ttno=True, nbond=nbond)
    A_rsvd = _applied(
        op, tp.decomposition_mode.randomised, force_ttno=True, nbond=nbond, **RSVD_KW
    )

    assert _norm(A_rsvd) == pytest.approx(_norm(A_exact), abs=TOL)
    assert _overlap(A_exact, A_rsvd) == pytest.approx(
        _norm(A_exact) * _norm(A_rsvd), abs=TOL
    )


def test_a_bond_cap_without_a_tolerance_is_never_randomised():
    """Nothing can certify a sketch against a bond cap alone, so such a truncation is always exact."""
    op = _gate([2, 3], np.random.default_rng(11))

    A_exact = _applied(
        op, tp.decomposition_mode.qr_first, force_ttno=True, nbond=8, tol=0.0
    )
    A_rsvd = _applied(
        op,
        tp.decomposition_mode.randomised,
        force_ttno=True,
        nbond=8,
        tol=0.0,
        **RSVD_KW,
    )

    np.testing.assert_allclose(_dense(A_exact), _dense(A_rsvd), rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------------------------- the defaults


@pytest.mark.parametrize("modes", [[2], [2, 3], [2, 3, 4]])
def test_the_defaults_match_not_passing_them(modes):
    rng = np.random.default_rng(17)
    op = _gate(modes, rng)

    A_default = _low_rank_state()
    A_explicit = _low_rank_state()
    A_default.apply_operator(op, mode=tp.eval_mode.zipup, tol=TOL)
    A_explicit.apply_operator(
        op,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.qr_first,
        randomised_min_dimension=64,
        randomised_max_fraction=-1.0,
        randomised_oversampling=8,
        randomised_power_iterations=1,
    )

    np.testing.assert_allclose(_dense(A_default), _dense(A_explicit), rtol=1e-10, atol=1e-12)


def test_the_defaults_of_apply_operators_match_not_passing_them():
    rng = np.random.default_rng(19)
    ops = [_gate([2, 3], rng), _gate([3, 4], rng)]

    A_default = _low_rank_state()
    A_explicit = _low_rank_state()
    A_default.apply_operators(ops, mode=tp.eval_mode.zipup, tol=TOL)
    A_explicit.apply_operators(
        ops,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.qr_first,
        randomised_min_dimension=64,
        randomised_max_fraction=-1.0,
        randomised_oversampling=8,
        randomised_power_iterations=1,
    )

    np.testing.assert_allclose(_dense(A_default), _dense(A_explicit), rtol=1e-10, atol=1e-12)


def test_a_misspelt_keyword_is_rejected():
    rng = np.random.default_rng(3)
    A = _low_rank_state()
    op = _gate([1, 2], rng)
    with pytest.raises(TypeError, match="decomposition_modee"):
        A.apply_operator(op, decomposition_modee=tp.decomposition_mode.randomised)
    with pytest.raises(TypeError, match="randomised_min_dimensionn"):
        A.apply_operators([op], randomised_min_dimensionn=4)


def test_a_misspelt_op_application_property_is_rejected():
    app = OpApplication(
        _low_rank_state(),
        _gate([1, 2], np.random.default_rng(1)),
        dtype=np.complex128,
        backend="blas",
    )
    with pytest.raises(AttributeError):
        app.decomposition_modee = tp.decomposition_mode.randomised


# ----------------------------------------------------------------------------------- TrotterSequence


def _spin_chain(n, rng):
    """A random transverse-field Ising generator and its system information on n two-level modes.

    :param n: The number of modes.
    :type n: int
    :param rng: Source of the random coefficients.
    :type rng: numpy.random.Generator
    """
    sysinf = SystemInfo()
    for i in range(n):
        sysinf[f"s{i}"] = tls_mode()
    b = OperatorBuilder()
    expr = None
    for i in range(n):
        term = float(rng.normal()) * b.op("sz", f"s{i}")
        expr = term if expr is None else expr + term
    for i in range(n - 1):
        expr = expr + float(rng.normal()) * (
            b.op("sx", f"s{i}") * b.op("sx", f"s{i + 1}")
        )
    return b.wrap(expr), sysinf


def test_trotter_sequence_apply_forwards_the_randomised_options():
    """TrotterSequence.apply forwards its keywords straight to apply_operators, so a misspelling is
    rejected and randomised_min_dimension above every bond reproduces the exact result."""
    n = 6
    rng = np.random.default_rng(31)
    generator, sysinf = _spin_chain(n, rng)
    sequence = TrotterSequence.build(
        generator, sysinf, dt=0.1, order=2, ordering=[f"s{i}" for i in range(n)]
    )

    A = ttn(ntreeBuilder.mps_tree([2] * n, 8), dtype=np.complex128)
    A.set_seed(7)
    A.random()
    A.normalise()
    A_exact = ttn(A)
    A_rsvd = ttn(A)

    sequence.apply(A_exact, tol=1e-8, decomposition_mode=tp.decomposition_mode.qr_first)
    sequence.apply(
        A_rsvd,
        tol=1e-8,
        decomposition_mode=tp.decomposition_mode.randomised,
        randomised_min_dimension=1000,
    )

    assert _overlap(A_exact, A_rsvd) == pytest.approx(1.0, abs=1e-8)

    with pytest.raises(TypeError, match="randomised_max_fractionn"):
        sequence.apply(A_exact, randomised_max_fractionn=0.5)


# ------------------------------------------------------------------------------- the zipup's truncations


def _layer_on_every_mode(rng):
    """Two-body gates covering every mode, so that the zipup visits every node.

    :param rng: Source of the random gates.
    :type rng: numpy.random.Generator
    """
    return [_gate([i, i + 1], rng) for i in range(0, N - 1, 2)]


def test_the_zipup_truncates_each_bond_once():
    """Every bond of the chain is truncated once, each in a single pass along it, the leaves hanging off the chain
    factorising onto their bonds exactly."""
    A = _low_rank_state()
    leaves = [i for i in range(A.ntensors()) if A.node(i).is_leaf()]
    expected = A.ntensors() - len(leaves) - 1
    A.reset_randomised_statistics()
    A.apply_operators(
        _layer_on_every_mode(np.random.default_rng(3)),
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.randomised,
        randomised_min_dimension=10**6,
        force_ttno=True,
    )
    stats = A.randomised_statistics()
    assert stats["accepted"] + stats["declined"] + stats["skipped"] == expected, stats


def test_the_zipup_truncation_can_be_randomised():
    """The zipup's truncation of each bond takes the randomised path, and stays as accurate as the exact one."""
    ops = _layer_on_every_mode(np.random.default_rng(5))
    A = _low_rank_state()
    B = _low_rank_state()
    A.apply_operators(ops, mode=tp.eval_mode.zipup, tol=TOL, force_ttno=True)
    B.reset_randomised_statistics()
    B.apply_operators(
        ops,
        mode=tp.eval_mode.zipup,
        tol=TOL,
        decomposition_mode=tp.decomposition_mode.randomised,
        force_ttno=True,
        **RSVD_KW,
    )
    stats = B.randomised_statistics()
    assert stats["accepted"] + stats["declined"] > 0, stats
    assert float(np.linalg.norm(_dense(A) - _dense(B))) < 20 * TOL


def test_a_cap_bound_sketch_is_accepted_only_with_a_cap_factor():
    """At a binding bond cap the default rule declines the sketch, and a cap factor accepts sketches as faithful as the exact truncation."""
    ops = _layer_on_every_mode(np.random.default_rng(7))
    kw = {"mode": tp.eval_mode.zipup, "tol": 1e-12, "nbond": 6, "force_ttno": True}
    exact = _low_rank_state()
    exact.apply_operators(ops, **kw)
    runs = {}
    for factor in (0.0, 1.5):
        A = _low_rank_state()
        A.reset_randomised_statistics()
        A.apply_operators(ops, decomposition_mode=tp.decomposition_mode.randomised, randomised_cap_factor=factor, **kw, **RSVD_KW)
        runs[factor] = (A, A.randomised_statistics())
    # the default rule accepts only sketches the tolerance certifies, which the cap rules out wherever it binds
    assert runs[1.5][1]["accepted"] > runs[0.0][1]["accepted"], (runs[0.0][1], runs[1.5][1])
    assert runs[1.5][0].maximum_bond_dimension() <= 6
    reference = _low_rank_state()
    reference.apply_operators(ops, mode=tp.eval_mode.zipup, tol=0.0, nbond=0, force_ttno=True)
    ref = _dense(reference)
    f_exact = abs(np.vdot(ref, _dense(exact))) / np.linalg.norm(ref) ** 2
    f_rsvd = abs(np.vdot(ref, _dense(runs[1.5][0]))) / np.linalg.norm(ref) ** 2
    assert f_rsvd >= f_exact - 0.05, (f_rsvd, f_exact)
