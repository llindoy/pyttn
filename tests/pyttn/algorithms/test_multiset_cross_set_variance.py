"""The cross-set terms of the multiset two-site variance against a single-set twin.

Two sets with the same diagonal Hamiltonian H0, coupled by an operator V, started in the symmetric combination with
identical tensors, stay identical: each is the single-set wavefunction of H0 + V scaled by 1/sqrt(2).  The driving
matrix of a set is then that of the single-set model scaled by 1/sqrt(2), so with the spawning threshold scaled
alike the multiset run must take the single-set run's spawn decisions.  That holds only if a cross-set term is
contracted over the bond of its source set; the earlier projection of both of its factors onto the bond of the row
set through environment blocks of the bond changed the decisions.

With a Peierls phase on the coupling, H[0, 1] = exp(i phi) V and H[1, 0] = exp(-i phi) V, the state (psi, exp(-i phi) psi)
is the same twin, so the phased model must take the same decisions as well (the earlier device was not covariant under
set-dependent phases).  On the chain the trajectories are equal step by step.  On the binary tree the two sets draw
different random start vectors in the eigensolver and follow the single-set trajectory to within two functions per step.
"""
import os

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

N, NB, CAP, NSTEPS = 5, 4, 16, 8
THRESHOLD = 1e-5
PHI = 0.7


def _x(j):
    return sOP("adag", j) + sOP("a", j)


def _h0():
    terms = [(1.0 + 0.1 * j) * sOP("n", j) for j in range(N)]
    for j in range(N - 1):
        terms.append(0.4 * sOP("adag", j) * sOP("a", j + 1))
        terms.append(0.4 * sOP("adag", j + 1) * sOP("a", j))
    terms.append(0.7 * _x(0))
    return terms


def _v():
    # a constant, operators below and above every bond of the chain, and two-body terms that straddle bonds
    return [0.6, 0.5 * _x(1), 0.3 * sOP("n", 3), 0.25 * _x(0) * _x(4), 0.2 * sOP("n", 2) * _x(3)]


def _topology(tree, chi):
    return ntreeBuilder.mlmctdh_tree([NB] * N, 2, chi) if tree else ntreeBuilder.mps_tree([NB] * N, chi)


def _run(multiset, tree=False, phase=False):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(NB)
    if multiset:
        H = multiset_SOP(2, N)
        for s in range(2):
            for term in _h0():
                H[s, s] += term
        for row, col, ph in ((0, 1, np.exp(1.0j * PHI)), (1, 0, np.exp(-1.0j * PHI))):
            for term in _v():
                H[row, col] += complex(ph) * term if phase else term
        A = ms_ttn(2, _topology(tree, 2), _topology(tree, CAP), dtype=np.complex128)
        coeff = np.array([1.0, np.exp(-1.0j * PHI) if phase else 1.0]) / np.sqrt(2.0)
        A.set_state(coeff, [[0] * N for _ in range(2)])
        h = ms_sop_operator(H, A, sysinf)
    else:
        H = SOP(N)
        for term in _h0() + _v():
            H += term
        A = ttn(_topology(tree, 2), _topology(tree, CAP), dtype=np.complex128)
        A.set_state([0] * N)
        h = sop_operator(H, A, sysinf)
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=10, subspace_krylov_dim=8, subspace_neigs=2)
    sweep.spawning_threshold = THRESHOLD / np.sqrt(2.0) if multiset else THRESHOLD
    sweep.unoccupied_threshold = -1.0
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.1
    sweep.coefficient = -1.0j
    bonds, weights = [], []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        if multiset:
            bonds.append([int(b) for b in A.maximum_bond_dimension_per_set()])
            weights.append(np.asarray(A.set_weights(), dtype=float))
        else:
            bonds.append(int(A.maximum_bond_dimension()))
    return bonds, np.array(weights)


@pytest.mark.parametrize("phase", [False, True], ids=["real", "peierls"])
@pytest.mark.parametrize("tree", [False, True], ids=["mps", "tree"])
def test_symmetric_two_set_model_spawns_as_its_single_set_twin(tree, phase):
    single, _ = _run(False, tree)
    multiset, weights = _run(True, tree, phase)
    assert single[-1] > single[0], "the single-set model should have spawned"
    if tree:
        # measured: at most 1 with the backward loop expanding on the move up, at most 2 with the (default) move down
        assert max(abs(b - ref) for row, ref in zip(multiset, single) for b in row) <= 2, (multiset, single)
        np.testing.assert_allclose(weights, 0.5, rtol=0, atol=1e-3)
    else:
        assert multiset == [[b, b] for b in single]
        # 2e-9 without the phase, 2.5e-7 with it.  Not a solver tolerance (unchanged at expmv_tol 1e-14) and 1e-14 with
        # spawning off: the phase makes the sets differ in rounding, so they spawn different, equally valid directions
        # and their projection errors differ.  That is not bounded by a tolerance (1.8e-7 at threshold 1e-7), hence 1e-5.
        np.testing.assert_allclose(weights, 0.5, rtol=0, atol=1e-5)
