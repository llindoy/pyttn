"""Tests that a bond cap on the ttno application route is only ever enforced where the
singular values carry the environment's weight."""

import numpy as np
import pytest

from pyttn import Op, ntreeBuilder, ttn
from pyttn.ttnpp import eval_mode

D = 3
N = 6
CAP = 12
NPROD = 4
DECAY = 0.4
TOL = 1e-3
CAPS = (2, 4, 6, 8, 12)
# cbc cuts each bond against the Schmidt values of the first pass's subspace rather than the
# state's own, so it is allowed to fall this far short of the canonical truncation
MARGIN = 0.05


def _state(compress, seed=5):
    rng = np.random.default_rng(seed)
    topo = ntreeBuilder.mps_tree([D] * N, CAP)
    A = None
    for k in range(NPROD):
        B = ttn(topo, dtype=np.complex128)
        B.set_state([int(rng.integers(0, D)) for _ in range(N)])
        t = DECAY**k * B
        A = t if A is None else A + t
        A.truncate(tol=1e-14)
    A.normalise()
    if compress:
        A.set_orthogonality_centre(0)
        A.truncate(1e-12, 0, True)
        A.normalise()
    A.set_orthogonality_centre(0)
    return A


def _gate(modes, seed):
    rng = np.random.default_rng(seed)
    d = D ** len(modes)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(M)
    U = Q * (np.diag(R) / np.abs(np.diag(R)))
    return U, list(modes), Op(U, list(modes), [D] * len(modes), dtype=np.complex128)


def _dense(A):
    return np.array(A.todense()).ravel()


def _applied(compress, gates, mode, nbond, tol=TOL, **kwargs):
    A = _state(compress)
    A.apply_operators(
        [g[2] for g in gates],
        mode=mode,
        tol=tol,
        nbond=nbond,
        force_ttno=True,
        **kwargs,
    )
    return _dense(A)


def _sequential(compress, gates, nbond):
    A = _state(compress)
    for g in gates:
        A.apply_operator(g[2], mode=eval_mode.zipup, tol=TOL, nbond=nbond)
    return _dense(A)


def _reference(compress, gates, nbond):
    A = _state(compress)
    A.apply_operators(
        [g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=0, force_ttno=True
    )
    A.set_orthogonality_centre(0)
    A.truncate(TOL, nbond, True)
    return _dense(A)


def _exact(compress, gates):
    v = _dense(_state(compress))
    for U, modes, _ in gates:
        m = U.reshape([D] * (2 * len(modes)))
        t = v.reshape([D] * N)
        t = np.tensordot(m, t, axes=(list(range(len(modes), 2 * len(modes))), modes))
        t = np.moveaxis(t, list(range(len(modes))), modes)
        v = t.ravel()
    return v


G1 = _gate([2, 3], 11)
G2 = _gate([4, 5], 12)
LAYERS = {"single": [G1], "layer": [G1, G2]}
MODES = {"zipup": eval_mode.zipup, "cbc": eval_mode.cbc}


@pytest.mark.parametrize("compress", [True, False], ids=["true_rank", "filler_bonds"])
@pytest.mark.parametrize("layer", list(LAYERS))
@pytest.mark.parametrize("mname", list(MODES))
def test_norm_is_monotone_in_the_bond_cap(compress, layer, mname):
    """The result's norm never falls when the cap is raised."""
    norms = [
        np.linalg.norm(_applied(compress, LAYERS[layer], MODES[mname], nb))
        for nb in CAPS
    ]
    assert all(b >= a - 1e-9 for a, b in zip(norms, norms[1:])), norms


@pytest.mark.parametrize("compress", [True, False], ids=["true_rank", "filler_bonds"])
@pytest.mark.parametrize("layer", list(LAYERS))
@pytest.mark.parametrize("mname", ["cbc"])
def test_capped_application_matches_a_canonical_truncation(compress, layer, mname):
    """At every cap the result is nearly as accurate as an uncapped contraction truncated canonically.
    Only the cbc has that guarantee: the zipup truncates each bond once against the state's weights
    alone, blind to the operator's, so a binding cap can cost it far more."""
    ops = LAYERS[layer]
    exact = _exact(compress, ops)
    for nb in CAPS:
        got = _applied(compress, ops, MODES[mname], nb)
        ref = _reference(compress, ops, nb)
        seq = _sequential(compress, ops, nb)
        f = abs(np.vdot(exact, got)) / np.linalg.norm(exact) ** 2
        assert f >= abs(np.vdot(exact, ref)) / np.linalg.norm(exact) ** 2 - MARGIN
        assert f >= abs(np.vdot(exact, seq)) / np.linalg.norm(exact) ** 2 - MARGIN


@pytest.mark.parametrize("layer", list(LAYERS))
@pytest.mark.parametrize("mname", list(MODES))
def test_a_cap_above_every_true_rank_is_exact(layer, mname):
    """A cap wider than every true rank changes nothing, filler bonds and active mask included."""
    ops = LAYERS[layer]
    exact = _exact(False, ops)
    got = _applied(False, ops, MODES[mname], CAP, tol=0.0)
    assert np.linalg.norm(got - exact) < 1e-12


@pytest.mark.parametrize("compress", [True, False], ids=["true_rank", "filler_bonds"])
@pytest.mark.parametrize("layer", list(LAYERS))
@pytest.mark.parametrize("mname", list(MODES))
def test_an_uncapped_application_is_exact(compress, layer, mname):
    """With nbond 0 and no tolerance the contraction is exact, so it cannot drift."""
    ops = LAYERS[layer]
    got = _applied(compress, ops, MODES[mname], 0, tol=0.0)
    assert np.linalg.norm(got - _exact(compress, ops)) < 1e-12


@pytest.mark.parametrize("mname", list(MODES))
def test_the_intermediate_bond_factor_is_forwarded(mname):
    """The intermediate cap is accepted by the apply route and bounds the result's bonds."""
    ops = LAYERS["layer"]
    A = _state(False)
    A.apply_operators(
        [g[2] for g in ops],
        mode=MODES[mname],
        tol=TOL,
        nbond=6,
        force_ttno=True,
        intermediate_bond_factor=2.0,
    )
    assert A.maximum_bond_dimension() <= 6
    exact = _exact(False, ops)
    f = abs(np.vdot(exact, _dense(A))) / np.linalg.norm(exact) ** 2
    assert f > 0.5


def test_a_misspelt_option_is_rejected():
    """A misspelt option name raises rather than being silently ignored."""
    A = _state(False)
    with pytest.raises(TypeError):
        A.apply_operators(
            [g[2] for g in LAYERS["single"]],
            nbond=6,
            force_ttno=True,
            intermediate_bond_facter=2.0,
        )
