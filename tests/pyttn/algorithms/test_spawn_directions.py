"""Directions appended by the adaptive subspace expansion of complex-valued states.

A sweep expands a bond in two places, both on the move down: functions are appended to the upper tensor of the bond.
The forward loop does so before the lower tensor is reached, the backward loop after the upper tensor was updated and
before the lower one is.  A bond whose upper tensor already spans its side (nothing can be appended to it) is expanded
by the backward loop on the move up instead, where functions are appended to the lower tensor (the fallback).

Tested for the single set and the multiset engines:

1. Orthonormality and norm.  After every step the state is normalised and every tensor away from the orthogonality
   centre is an isometry towards it, appended functions included (for a multiset state set by set).

2. The functions appended in the backward loop are the dominant two-site variance directions.  Three modes on a star
   (a root and three leaf tensors); M = H psi as a matrix over (other modes, this mode).  The bond of the first leaf
   is expanded last, on the root, and only the update of that leaf follows.  With a small time step the state at the
   end of the step is the state of the expansion up to O(dt), the functions held on the root side before the
   expansion are its dominant singular vectors over that side and the appended ones are the remaining, weakly
   populated ones.  They must span the dominant left singular vectors of Q Q^+ M conj(N), Q the unoccupied functions
   the root can reach and N the unoccupied functions of the leaf; the agreement is O(dt), a conjugated or otherwise
   wrong direction is off by order one.  The reference is built from the dense state and a dense Hamiltonian
   assembled in numpy, nothing else.

3. Survival.  The functions the backward loop appends are populated by the update of the lower tensor that follows:
   after the step the state has, in each appended function, the weight dt/2 times the singular value it was chosen
   for (first order in dt), and a further step that only moves the orthogonality centre through both loops (no time,
   no expansion) leaves them in place.

4. The fallback: bonds of a tensor that is complete on its side still grow, and the norm is conserved step by step.

What this does not prove: (2) and (3) check the bonds of the root of a three-mode model, where the eigensolver is
exact; the forward loop's directions, bonds between inner tensors, deeper trees and the directions of the fallback
were compared with the same reference outside the test suite, where the state inside a sweep can be dumped.  (3) does
not measure how long an appended function keeps its direction under the evolution that follows.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    ttn,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import requires_cuda  # noqa: E402

N, NB = 4, 4
DT = 0.05


def _builder(tree):
    if tree:
        return lambda chi: ntreeBuilder.mlmctdh_tree([NB] * N, 2, chi)
    return lambda chi: ntreeBuilder.mps_tree([NB] * N, chi)


def _modes():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(NB)
    return sysinf


def _chain_terms(H, phi, shift=0.0):
    # an anharmonic boson chain with nearest neighbour hopping carrying the Peierls phase
    for i in range(N):
        H += (1.0 + 0.1 * i + shift) * sOP("n", i)
        H += 0.3 * sOP("n", i) * sOP("n", i)
    hop = 0.8 * np.exp(1.0j * phi)
    for i in range(N - 1):
        H += hop * sOP("adag", i) * sOP("a", i + 1)
        H += np.conj(hop) * sOP("adag", i + 1) * sOP("a", i)
    return H


def _single_set(phi, tree, chi0=2, chi=12, backend="blas"):
    build = _builder(tree)
    A = ttn(build(chi0), build(chi), dtype=np.complex128, backend=backend)
    sysinf = _modes()
    h = sop_operator(_chain_terms(SOP(N), phi), A, sysinf)
    return A, h, sysinf


NSET = 3


def _multiset(phi, tree, chi0=2, chi=12, backend="blas"):
    build = _builder(tree)
    A = ms_ttn(NSET, build(chi0), build(chi), dtype=np.complex128, backend=backend)
    sysinf = _modes()
    H = multiset_SOP(NSET, N)
    for s in range(NSET):
        H[s, s] = _chain_terms(H[s, s], phi, shift=0.2 * s)
        H[s, s] += 0.5 * (s + 1) * (sOP("adag", s) + sOP("a", s))
    for s in range(NSET - 1):
        H[s, s + 1] += 0.6
        H[s + 1, s] += 0.6
    h = ms_sop_operator(H, A, sysinf)
    return A, h, sysinf


def _engine(A, h, spawning_threshold, padding):
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=12, subspace_krylov_dim=16, subspace_neigs=2)
    sweep.spawning_threshold = spawning_threshold
    sweep.unoccupied_threshold = 1e-6 if padding else -1.0
    sweep.minimum_unoccupied = 1 if padding else 0
    sweep.expmv_tol = 1e-12
    sweep.dt = DT
    sweep.coefficient = -1.0j
    return sweep


@pytest.mark.parametrize("tree", [False, True], ids=["mps", "tree"])
@pytest.mark.parametrize("multiset", [False, True], ids=["single_set", "multiset"])
@pytest.mark.parametrize("padding", [False, True], ids=["variance_only", "with_padding"])
@pytest.mark.parametrize("backend", ["blas", pytest.param("cuda", marks=requires_cuda)])
def test_appended_functions_are_orthonormal(multiset, tree, padding, backend):
    A, h, _ = (_multiset if multiset else _single_set)(2.0, tree, backend=backend)
    A.set_seed(11)
    A.random()
    sweep = _engine(A, h, 1e-5, padding)
    bond0 = int(A.maximum_bond_dimension())
    for _ in range(4):
        sweep.step(A, h)
        assert abs(float(np.real(A.norm())) - 1.0) < 1e-10
    assert int(A.maximum_bond_dimension()) > bond0, "the run should have expanded a bond"
    if backend != "blas":
        return              # the tensors of a device state are not readable as arrays
    # last: reading the node tensors drops the state's record of its orthogonality centre
    centre = A.orthogonality_centre()
    for node in range(1, A.ntensors()):
        if node == centre:
            continue
        for mat in ([A[node][s] for s in range(NSET)] if multiset else [A[node]]):
            f = np.array(mat.as_matrix(), copy=True)
            err = np.linalg.norm(f.conj().T @ f - np.eye(f.shape[1]))
            assert err <= 1e-12, f"the functions of node {node} are not orthonormal: {err:.2e}"


D3 = 6


def _star_terms(shift, drive):
    # (coefficient, [(operator, mode), ...]) for three modes; complex couplings, so no basis makes the problem real
    hop = 0.8 * np.exp(2.0j)
    terms = []
    for i in range(3):
        terms.append((1.0 + 0.15 * i + shift, [("n", i)]))
        terms.append((0.3 - 0.05 * i, [("n", i), ("n", i)]))
    for i, j in ((0, 1), (1, 2), (0, 2)):
        terms.append((hop * (1.0 + 0.2 * i), [("adag", i), ("a", j)]))
        terms.append((np.conj(hop) * (1.0 + 0.2 * i), [("adag", j), ("a", i)]))
    terms.append((0.4j, [("adag", 0), ("adag", 0), ("a", 1)]))
    terms.append((-0.4j, [("adag", 1), ("a", 0), ("a", 0)]))
    terms.append((drive, [("adag", 0)]))
    terms.append((drive, [("a", 0)]))
    return terms


def _dense(terms):
    a = np.diag(np.sqrt(np.arange(1, D3)), 1)
    ops = {"a": a, "adag": a.T.copy(), "n": a.T @ a}
    H = np.zeros((D3 ** 3, D3 ** 3), dtype=np.complex128)
    for c, factors in terms:
        loc = [np.eye(D3) for _ in range(3)]
        for name, mode in factors:
            loc[mode] = loc[mode] @ ops[name]
        H += c * np.kron(np.kron(loc[0], loc[1]), loc[2])
    return H


def _symbolic(H, terms):
    for c, factors in terms:
        prod = sOP(factors[0][0], factors[0][1])
        for name, mode in factors[1:]:
            prod = prod * sOP(name, mode)
        H += c * prod
    return H


def _orth(X, tol):
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    return u[:, sv > tol]


def _subspace_distance(X, Y):
    # sine of the largest principal angle between the column spaces of two isometries of equal rank
    c = np.clip(np.linalg.svd(X.conj().T @ Y, compute_uv=False), 0.0, 1.0)
    return float(np.sqrt(1.0 - c.min() ** 2))


def _star_model(multiset):
    """The three-mode star (a root and three leaf tensors) in a random complex state: (A, h, dense H, nset)."""
    build = lambda chi: ntreeBuilder.mlmctdh_tree([D3] * 3, 3, chi)
    sysinf = system_modes(3)
    for i in range(3):
        sysinf[i] = boson_mode(D3)
    D = D3 ** 3
    if multiset:
        nset = 3
        A = ms_ttn(nset, build(2), build(D3), dtype=np.complex128)
        H = multiset_SOP(nset, 3)
        Hd = np.zeros((nset * D, nset * D), dtype=np.complex128)
        for s in range(nset):
            terms = _star_terms(0.2 * s, 0.3 * (s + 1))
            H[s, s] = _symbolic(H[s, s], terms)
            Hd[s * D:(s + 1) * D, s * D:(s + 1) * D] = _dense(terms)
        for s in range(nset - 1):
            H[s, s + 1] += 0.6
            H[s + 1, s] += 0.6
            Hd[s * D:(s + 1) * D, (s + 1) * D:(s + 2) * D] = 0.6 * np.eye(D)
            Hd[(s + 1) * D:(s + 2) * D, s * D:(s + 1) * D] = 0.6 * np.eye(D)
        A.set_seed(7)
        A.random()
        h = ms_sop_operator(H, A, sysinf)
    else:
        nset = 1
        A = ttn(build(2), build(D3), dtype=np.complex128)
        terms = _star_terms(0.0, 0.3)
        Hd = _dense(terms)
        A.set_seed(7)
        A.random()
        h = sop_operator(_symbolic(SOP(3), terms), A, sysinf)
    return A, h, Hd, nset


def _star_engine(A, h, dt, spawning_threshold=1e-7):
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=12, subspace_krylov_dim=16, subspace_neigs=1)
    sweep.spawning_threshold = spawning_threshold
    sweep.unoccupied_threshold = -1.0
    sweep.minimum_unoccupied = 0
    sweep.adaptive_spawn_rank = False
    sweep.expmv_tol = 1e-12
    sweep.dt = dt
    sweep.coefficient = -1.0j
    return sweep


def _star_state(A, multiset, nset):
    """The dense state (nset, D3, D3, D3) and the leaf tensors [set][mode] as (D3, bond) matrices."""
    psi = np.asarray(A.todense()).reshape(nset, D3, D3, D3)
    leaves = []
    for s in range(nset):
        per_set = []
        for node in (1, 2, 3):
            data = A[node][s] if multiset else A[node]
            per_set.append(np.array(data.as_matrix(), copy=True).reshape(D3, -1))
        leaves.append(per_set)
    return psi, leaves


DT_SMALL = 1e-4
# measured at DT_SMALL (single set / multiset): distance to the prescribed subspace 3.4e-4 / 6.7e-4 (it is O(dt); to the
# conjugated directions 0.91 .. 0.996), weight relative to the first order prediction within 6e-5 of 1, part lost by a loop
# that only moves the orthogonality centre 7e-13 / 2.5e-12
DOWN_DIRECTION_TOL = 1e-2
WEIGHT_TOL = 5e-3
SURVIVAL_TOL = 1e-9


def _split(P):
    """Singular vectors of a state matrix (rows: the other modes, columns: this mode) split by weight: the functions
    held before the last expansion (weight of order one) and the ones it appended (weight of order dt)."""
    u, sv, vh = np.linalg.svd(P, full_matrices=False)
    n = int(np.sum(sv > 1e-2 * sv[0]))
    k = int(np.sum(sv > 1e-9 * sv[0])) - n
    return u[:, :n], vh[:n].T, u[:, n:n + k]


def _down_check(psi_s, hpsi_s, leaves_s, mode):
    """(number appended, distance to the prescribed subspace, distance to its conjugate, gap, appended functions) for
    the root side of the bond of one mode, expanded last in the backward loop."""
    others = [m for m in range(3) if m != mode]
    P = np.transpose(psi_s, others + [mode]).reshape(D3 * D3, D3)
    M = np.transpose(hpsi_s, others + [mode]).reshape(D3 * D3, D3)
    occ_other, occ_this, held = _split(P)
    k = held.shape[1]
    frame = np.kron(leaves_s[others[0]], leaves_s[others[1]])          # what the root can reach
    Q = _orth(frame - occ_other @ (occ_other.conj().T @ frame), 1e-6)
    Nc = _orth(np.eye(D3) - occ_this @ occ_this.conj().T, 1e-6)
    X = Q @ (Q.conj().T @ (M @ Nc.conj()))
    u, sv, _ = np.linalg.svd(X, full_matrices=False)
    if k == 0 or k > len(sv):
        return k, float("nan"), float("nan"), float("nan"), held
    gap = sv[k] / sv[k - 1] if k < len(sv) else 0.0
    return k, _subspace_distance(held, u[:, :k]), _subspace_distance(held, u[:, :k].conj()), gap, held


@pytest.mark.parametrize("multiset", [False, True], ids=["single_set", "multiset"])
def test_backward_loop_down_expansion_appends_the_variance_directions(multiset):
    A, h, Hd, nset = _star_model(multiset)
    sweep = _star_engine(A, h, DT_SMALL, spawning_threshold=1e-9)
    sweep.step(A, h)
    psi, leaves = _star_state(A, multiset, nset)
    Hpsi = (Hd @ psi.ravel()).reshape(psi.shape)
    checked = 0
    for s in range(nset):
        k, dist, dist_conj, gap, _ = _down_check(psi[s], Hpsi[s], leaves[s], 0)
        if k == 0 or not gap < 0.9:
            continue
        assert dist < DOWN_DIRECTION_TOL, f"set {s}: appended functions are not the variance directions (distance {dist:.2e}, to the conjugated ones {dist_conj:.2e})"
        checked += 1
    assert checked > 0, "no backward-loop expansion was checked"


def _outside(N, frame):
    """Norm of the part of the orthonormal functions N outside the span of the columns of frame (0 kept, 1 lost)."""
    Q = _orth(frame, 1e-9)
    return float(np.linalg.norm(N - Q @ (Q.conj().T @ N), 2))


def _survival(multiset):
    """One step that expands, then a step that only moves the orthogonality centre through both loops (no time, no
    expansion).  Returns, for the bond of the first leaf (expanded last in the backward loop), the largest part over
    the sets of the appended functions no longer held afterwards, the change of the state, and the weights the appended
    functions had in the state relative to the first order prediction dt/2 * (their two-site variance singular value)."""
    A, h, Hd, nset = _star_model(multiset)
    sweep = _star_engine(A, h, DT_SMALL, spawning_threshold=1e-9)
    sweep.step(A, h)
    psi, leaves = _star_state(A, multiset, nset)
    Hpsi = (Hd @ psi.ravel()).reshape(psi.shape)
    appended, weights = [], []
    for s in range(nset):
        P = psi[s].reshape(D3, D3 * D3).T                               # rows: modes 1 and 2, columns: mode 0
        occ_other, occ_this, held = _split(P)
        if held.shape[1] > 0:
            frame = np.kron(leaves[s][1], leaves[s][2])
            Q = _orth(frame - occ_other @ (occ_other.conj().T @ frame), 1e-6)
            Nc = _orth(np.eye(D3) - occ_this @ occ_this.conj().T, 1e-6)
            M = Hpsi[s].reshape(D3, D3 * D3).T
            sv = np.linalg.svd(Q @ (Q.conj().T @ (M @ Nc.conj())), compute_uv=False)
            w = np.linalg.svd(held.conj().T @ P, compute_uv=False)
            weights.append(float(w[0] / (0.5 * DT_SMALL * sv[0])))
        appended.append(held)
    sweep.spawning_threshold = -1.0
    sweep.dt = 0.0
    sweep.step(A, h)
    psi2, leaves2 = _star_state(A, multiset, nset)
    lost, nchecked = 0.0, 0
    for s in range(nset):
        if appended[s].shape[1] == 0:
            continue
        lost = max(lost, _outside(appended[s], psi2[s].reshape(D3, D3 * D3).T))
        nchecked += 1
    assert nchecked > 0, "no backward-loop expansion was checked"
    return lost, float(np.linalg.norm(psi2 - psi)), weights


@pytest.mark.parametrize("multiset", [False, True], ids=["single_set", "multiset"])
def test_backward_loop_down_expansion_is_populated_and_kept(multiset):
    lost, dpsi, weights = _survival(multiset)
    # the update of the lower tensor gives the appended functions the weight of the variance they were chosen for ...
    assert len(weights) > 0 and all(abs(w - 1.0) < WEIGHT_TOL for w in weights), f"weights of the appended functions relative to dt/2 * singular value: {weights}"
    # ... so moving the orthogonality centre across the bond and back keeps them
    assert dpsi < 1e-10 and lost < SURVIVAL_TOL, f"functions appended on the move down are no longer held one loop later (lost part {lost:.2e}, state change {dpsi:.2e})"


NORM_TOL = 1e-12


@pytest.mark.parametrize("tree", [False, True], ids=["mps", "tree"])
@pytest.mark.parametrize("multiset", [False, True], ids=["single_set", "multiset"])
@pytest.mark.parametrize("backend", ["blas", pytest.param("cuda", marks=requires_cuda)])
def test_backward_loop_down_expansion_conserves_the_norm(multiset, tree, backend):
    # the bond matrix is evolved backwards with the child's single particle matrices right after the expansion zero padded the
    # child: they have to be the zero padded matrices, anything else moves weight into the padding and loses it
    A, h, _ = (_multiset if multiset else _single_set)(2.0, tree, backend=backend)
    A.set_seed(11)
    A.random()
    sweep = _engine(A, h, 1e-5, False)
    bond0 = int(A.maximum_bond_dimension())
    for _ in range(4):
        n0 = float(np.real(A.norm()))
        sweep.step(A, h)
        drift = abs(float(np.real(A.norm())) - n0)
        assert drift <= NORM_TOL, f"norm drift {drift:.2e} in a step"
    assert int(A.maximum_bond_dimension()) > bond0, "the run should have expanded a bond"


def _run(make, configure, nsteps):
    # the norm is checked step by step
    A, h = make()
    sweep = configure(A, h)
    for _ in range(nsteps):
        n0 = float(np.real(A.norm()))
        sweep.step(A, h)
        drift = abs(float(np.real(A.norm())) - n0)
        assert drift <= NORM_TOL, f"norm drift {drift:.2e} in a step"
    return A


@pytest.mark.parametrize("backend", ["blas", pytest.param("cuda", marks=requires_cuda)])
def test_backward_loop_fallback_expands_a_complete_upper_tensor(backend):
    # every bond starts at dimension one: the root spans its side of both of its bonds in every set, nothing can be appended to
    # it, and those bonds grow through the move up (unoccupied padding); all other expansions of the backward loop are on the
    # move down
    def make():
        A, h, _ = _multiset(2.0, True, chi0=1, backend=backend)
        A.set_state([1.0] + [0.0] * (NSET - 1), [[0] * N for _ in range(NSET)])
        return A, h

    A = _run(make, lambda A, h: _engine(A, h, 1e-7, True), 6)
    # the forward loop leaves the bonds of the root alone and the move down cannot grow them before the fallback did
    assert max(max(A[0][s].dims()) for s in range(NSET)) > 1, "no bond of the root was expanded through the fallback"


NSITE = 6


def _holstein(backend):
    # one set per site, a single populated set: the bonds of the populated sets grow first, so on a shared bond the upper tensor
    # is complete in some sets while it has room in others
    sysinf = system_modes(NSITE)
    for i in range(NSITE):
        sysinf[i] = boson_mode(6)
    H = multiset_SOP(NSITE, NSITE)
    for i in range(NSITE):
        for j in range(NSITE):
            H[i, i] += 1.0 * sOP("n", j)
        H[i, i] += 1.0 * (sOP("adag", i) + sOP("a", i))
    for i in range(NSITE - 1):
        H[i, i + 1] += 1.0
        H[i + 1, i] += 1.0
    A = ms_ttn(NSITE, ntreeBuilder.mps_tree([6] * NSITE, 2), ntreeBuilder.mps_tree([6] * NSITE, 12), dtype=np.complex128, backend=backend)
    c = [0.0] * NSITE
    c[NSITE // 2] = 1.0
    A.set_state(c, [[0] * NSITE for _ in range(NSITE)])
    return A, ms_sop_operator(H, A, sysinf)


@pytest.mark.parametrize("backend", ["blas", pytest.param("cuda", marks=requires_cuda)])
def test_backward_loop_routes_a_shared_bond_set_by_set(backend):
    # the sets with room on the upper tensor are expanded on the move down although another set of the same bond is complete
    # there (that set alone is offered to the move up)
    A = _run(lambda: _holstein(backend), lambda A, h: _engine(A, h, 1e-6, False), 10)
    assert int(A.maximum_bond_dimension()) > 2, "the run should have expanded a bond"
