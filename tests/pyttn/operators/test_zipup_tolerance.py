"""Tests of the zipup (a single pass along a chain, and distribution and collection of bond weights on a branched tree) and of
the zipup and cbc of a lone two-body operator on the subtree it acts on."""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest
from scipy.linalg import expm

import pyttn.ttnpp as tp
from pyttn import Op, OpLayer, ntreeBuilder, ttn
from pyttn.ttnpp import eval_mode

D = 2
N = 10
CHI = 32
TOL = 1e-5
TM = tp.truncation_mode.discarded_norm_truncation


def _topology(name):
    if name == "mps":
        return ntreeBuilder.mps_tree([D] * N, CHI)
    return ntreeBuilder.mlmctdh_tree([D] * N, 2, CHI)


def _gate(modes, seed, theta=None):
    rng = np.random.default_rng(seed)
    d = D ** len(modes)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    if theta is None:
        Q, R = np.linalg.qr(M)
        U = Q * (np.diag(R) / np.abs(np.diag(R)))
    else:
        U = expm(-1j * theta * (M + M.conj().T) / 2)
    return U, list(modes), Op(U, list(modes), [D] * len(modes), dtype=np.complex128)


def _layer(kind, parity, seed):
    theta = None if kind == "haar" else 0.3
    return [_gate([i, i + 1], seed + i, theta) for i in range(parity, N - 1, 2)]


def _state(name):
    A = ttn(_topology(name), dtype=np.complex128)
    A.set_state([i % 2 for i in range(N)])
    A.truncation_mode = TM
    A.minimum_truncated_bond = 1
    for k in range(8):
        A.apply_operators([g[2] for g in _layer("weak", k % 2, 100 * k)], mode=eval_mode.exact, force_ttno=True)
        A.truncate(1e-13, 0, True)
        A.normalise()
    A.set_orthogonality_centre(0)
    return A


def _copy(A):
    # a copy does not carry the state's truncation settings over
    B = type(A)(A)
    B.truncation_mode = TM
    B.minimum_truncated_bond = 1
    return B


def _dense(A):
    return np.array(A.todense()).ravel()


def _exact(v, gates):
    for U, modes, _ in gates:
        m = U.reshape([D] * (2 * len(modes)))
        t = v.reshape([D] * N)
        t = np.tensordot(m, t, axes=(list(range(len(modes), 2 * len(modes))), modes))
        t = np.moveaxis(t, list(range(len(modes))), modes)
        v = t.ravel()
    return v


def _centre_is_consistent(A):
    """Whether the norm read off the recorded orthogonality centre is the state's norm."""
    return A.has_orthogonality_centre() and abs(A.norm() - np.linalg.norm(_dense(A))) < 1e-10


def _fidelity(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


TOPOLOGIES = ["mps", "binary"]
LAYER_CASES = [(t, k, p) for t in TOPOLOGIES for k in ("haar", "weak") for p in (0, 1)]


@pytest.mark.parametrize("topo,kind,parity", LAYER_CASES)
def test_an_untruncated_zipup_is_exact(topo, kind, parity):
    """With no tolerance and no cap the zipup contracts the layer exactly."""
    A = _state(topo)
    gates = _layer(kind, parity, 7000)
    ref = _exact(_dense(A), gates)
    A.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=0.0, nbond=0, force_ttno=True)
    assert np.linalg.norm(_dense(A) - ref) < 1e-10


@pytest.mark.parametrize("topo,kind,parity", LAYER_CASES)
def test_a_truncating_zipup_stays_close_to_the_exact_result(topo, kind, parity):
    """Each bond the zipup truncates discards at most the tolerance, so the result stays within a few tolerances per bond."""
    A = _state(topo)
    gates = _layer(kind, parity, 7000)
    ref = _exact(_dense(A), gates)
    A.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=0, force_ttno=True)
    assert np.linalg.norm(_dense(A) - ref) < 4 * (A.ntensors() - 1) * TOL
    assert _centre_is_consistent(A)


@pytest.mark.parametrize("topo", TOPOLOGIES)
def test_a_zipup_honours_the_bond_cap(topo):
    """The bond cap is enforced by the truncation on the way back up every bond."""
    A = _state(topo)
    gates = _layer("haar", 0, 7000)
    for nb in (2, 4, 8):
        B = _copy(A)
        B.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=nb, force_ttno=True)
        assert B.maximum_bond_dimension() <= nb


@pytest.mark.parametrize("topo", TOPOLOGIES)
def test_a_zipup_starts_from_the_state_centre(topo):
    """A zipup starting from a centre at the far end of the tree lands as close to the exact result as one starting from the root."""
    A = _state(topo)
    # every mode is acted on, so every node is visited and the zipup can start from any of them
    gates = _layer("haar", 0, 7000)
    ref = _exact(_dense(A), gates)
    B = _copy(A)
    B.set_orthogonality_centre(B.ntensors() - 1)
    A.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=0, force_ttno=True)
    B.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=0, force_ttno=True)
    bound = 4 * (A.ntensors() - 1) * TOL
    for C in (A, B):
        assert np.linalg.norm(_dense(C) - ref) < bound
        assert _centre_is_consistent(C)


def _spine(A):
    """The nodes of an mps other than its leaves, which the zipup sweeps along in one pass."""
    return [i for i in range(A.ntensors()) if not A.node(i).is_leaf()]


@pytest.mark.parametrize("pair", [(4, 5), (1, 8)])
def test_a_zipup_on_a_chain_starts_at_its_nearer_end(pair):
    """On a chain the zipup starts from the end of the acted-on spine nearer the centre, and keeps a centre already there."""
    A = _state("mps")
    layer = OpLayer(dtype=np.complex128)
    layer.append(_gate(pair, 3)[2])
    active = list(layer.active_nodes(A))
    start = A.zipup_start(active)
    assert active[start] and not A.node(start).is_leaf()
    spine = [i for i in _spine(A) if active[i]]
    edges = A.bond_dimensions().keys()
    degree = sum(1 for i in spine if (i, start) in edges or (start, i) in edges)
    assert degree <= 1
    B = _copy(A)
    B.set_orthogonality_centre(start)
    assert B.zipup_start(active) == start
    assert A.zipup_start() == A.zipup_start([True] * A.ntensors())


def test_a_zipup_on_a_branched_tree_starts_at_the_centre():
    """Where the acted-on nodes branch, the zipup keeps the centre where it is when that lies among them."""
    A = _state("binary")
    for centre in (0, 1, 9):
        B = _copy(A)
        B.set_orthogonality_centre(centre)
        assert B.zipup_start() == centre


def test_a_zipup_on_a_chain_is_a_single_sweep():
    """From a centre at one end of a chain the zipup runs once to the other end, truncating each spine bond once, and its truncation
    sweep then carries the centre back to the start, cutting each spine bond once more against its true singular values."""
    A = _state("mps")
    spine = _spine(A)
    start = A.zipup_start()
    assert start in spine
    A.set_orthogonality_centre(start)
    A.reset_randomised_statistics()
    gates = _layer("haar", 0, 7000)
    ref = _exact(_dense(A), gates)
    A.apply_operators(
        [g[2] for g in gates],
        mode=eval_mode.zipup,
        tol=TOL,
        nbond=0,
        force_ttno=True,
        decomposition_mode=tp.decomposition_mode.randomised,
        randomised_min_dimension=10**6,
    )
    # every truncating decomposition is counted, here always as skipped; the exact factorisations of the leaves are not
    stats = A.randomised_statistics()
    assert stats["accepted"] + stats["declined"] + stats["skipped"] == len(spine) - 1, stats
    assert A.orthogonality_centre() == start
    assert _centre_is_consistent(A)
    assert np.linalg.norm(_dense(A) - ref) < 4 * (A.ntensors() - 1) * TOL


@pytest.mark.parametrize("centre", [0, 1, 9])
def test_a_zipup_on_a_branched_tree_keeps_the_centre(centre):
    """On a branched tree the zipup distributes the bond weights from the centre and collects back to it, which keeps the centre."""
    A = _state("binary")
    A.set_orthogonality_centre(centre)
    gates = _layer("haar", 0, 7000)
    ref = _exact(_dense(A), gates)
    A.apply_operators([g[2] for g in gates], mode=eval_mode.zipup, tol=TOL, nbond=0, force_ttno=True)
    assert A.orthogonality_centre() == centre
    assert _centre_is_consistent(A)
    assert np.linalg.norm(_dense(A) - ref) < 4 * (A.ntensors() - 1) * TOL


def test_a_zipup_on_a_branched_tree_leaves_no_bond_wider_than_its_true_rank():
    """On a branched tree each truncation sees the state's weights on both sides of its bond, so no bond comes out wider than the
    result's true rank.  (A single pass along a chain sees only the side behind it, and may leave bonds near its end wider.)"""
    A = _state("binary")
    for k in range(4):
        A.apply_operators([g[2] for g in _layer("haar", k % 2, 7000 + 13 * k)], mode=eval_mode.zipup, tol=1e-12, nbond=0, force_ttno=True)
        B = _copy(A)
        B.truncate(1e-12, 0, True)
        assert A.maximum_bond_dimension() <= B.maximum_bond_dimension()


@pytest.mark.parametrize("mname", ["zipup", "cbc"])
def test_an_exact_two_body_operator_is_unchanged(mname):
    """Without a tolerance or cap the subtree route reproduces the exact in-place contraction."""
    A = _state("binary")
    gate = _gate((2, 7), 91)
    B = _copy(A)
    A.apply_operator(gate[2], mode=eval_mode.exact)
    B.apply_operator(gate[2], mode=getattr(eval_mode, mname), tol=0.0, nbond=0)
    assert np.linalg.norm(_dense(A) - _dense(B)) < 1e-10


@pytest.mark.parametrize("topo", TOPOLOGIES)
@pytest.mark.parametrize("nbond", [0, 8])
def test_the_gram_route_matches_the_exact_truncation(topo, nbond):
    """Truncating each bond from the eigendecomposition of its Gram matrix keeps the same bonds and state as the exact route."""
    A = _state(topo)
    ops = [g[2] for g in _layer("haar", 0, 7000)]
    B = _copy(A)
    A.apply_operators(ops, mode=eval_mode.zipup, tol=TOL, nbond=nbond, force_ttno=True)
    B.apply_operators(ops, mode=eval_mode.zipup, tol=TOL, nbond=nbond, force_ttno=True, decomposition_mode=tp.decomposition_mode.gram)
    assert A.bond_dimensions() == B.bond_dimensions()
    assert np.linalg.norm(_dense(A) - _dense(B)) < 1e-8
    assert _centre_is_consistent(B)


def test_the_gram_route_is_accurate_to_its_floor():
    """Below the Gram matrix's resolution the gram route falls back to the exact svd, so a tolerance there is still honoured."""
    A = _state("mps")
    gates = _layer("weak", 1, 7000)
    ops = [g[2] for g in gates]
    ref = _exact(_dense(A), gates)
    B = _copy(A)
    B.apply_operators(ops, mode=eval_mode.zipup, tol=1e-15, nbond=0, force_ttno=True, decomposition_mode=tp.decomposition_mode.gram)
    assert np.linalg.norm(_dense(B) - ref) < 1e-6


@pytest.mark.parametrize("topo", TOPOLOGIES)
def test_a_state_in_gram_mode_truncates_as_the_exact_route_does(topo):
    """The state's decomposition_mode governs the truncations its centre moves make, so truncate in gram mode keeps the same
    bonds and state as in the exact mode."""
    A = _state(topo)
    A.apply_operators([g[2] for g in _layer("haar", 0, 7000)], mode=eval_mode.zipup, tol=0.0, nbond=0, force_ttno=True)
    B = _copy(A)
    B.decomposition_mode = tp.decomposition_mode.gram
    assert B.decomposition_mode == tp.decomposition_mode.gram
    A.truncate(tol=TOL)
    B.truncate(tol=TOL)
    assert A.bond_dimensions() == B.bond_dimensions()
    assert np.linalg.norm(_dense(A) - _dense(B)) < 1e-8
