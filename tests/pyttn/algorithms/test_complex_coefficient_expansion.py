"""Subspace expansion with complex Hamiltonian coefficients.

A hopping term with a Peierls phase, J exp(i phi) on an open chain, is unitarily equivalent to the real
hopping J: the gauge transformation is a product of local phases, so populations, set weights and the
singular values that decide the spawning are the same in both models.  The downward sweep's two-site
variance operator used conj(c_r) where c_r was needed, which made it non-Hermitian for complex c_r and
lost spawns.  The multiset chain is the regression test: with the variance spawning as the only way to
grow a bond its complex and real runs agree to 1e-13 (1e-9 with the wrong coefficient).  The tree and the
single set runs depend on the random start vectors of the eigensolver at the level of their truncation
error, so they are consistency checks with the tolerance of that error.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from pyttn import (
    SOP,
    boson_mode,
    matrix_element,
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

PHI = 2.0
NSTEPS = 24
DT = 0.05


def _bonds(A, nset=None):
    # no node traversal during the run: the largest bond dimension, per set for a multiset state
    if nset is None:
        return [int(A.maximum_bond_dimension())]
    return [int(x) for x in A.maximum_bond_dimension_per_set()]


def _configure(sweep, threshold=1e-5):
    # variance spawning only: no unoccupied padding
    sweep.spawning_threshold = threshold
    sweep.unoccupied_threshold = -1.0
    sweep.minimum_unoccupied = 0
    sweep.dt = DT
    sweep.coefficient = -1.0j


def _single_set(phi, tree=False):
    N, nb = 5, 3
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(nb)
    H = SOP(N)
    for i in range(N):
        H += (1.0 + 0.1 * i) * sOP("n", i)
        H += 0.3 * sOP("n", i) * sOP("n", i)
    hop = 0.8 * np.exp(1.0j * phi)
    for i in range(N - 1):
        H += hop * sOP("adag", i) * sOP("a", i + 1)
        H += np.conj(hop) * sOP("adag", i + 1) * sOP("a", i)
    build = (lambda chi: ntreeBuilder.mlmctdh_tree([nb] * N, 2, chi)) if tree else (lambda chi: ntreeBuilder.mps_tree([nb] * N, chi))
    A = ttn(build(2), build(9), dtype=np.complex128)
    A.set_state([1, 0, 2, 0, 1])
    h = sop_operator(H, A, sysinf)
    nops = []
    for i in range(N):
        n_i = SOP(N)
        n_i += sOP("n", i)
        nops.append(sop_operator(n_i, A, sysinf))
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=12, subspace_krylov_dim=6, subspace_neigs=2)
    _configure(sweep)
    mel = matrix_element(A, nbuffers=1)
    obs, bonds = [], []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        obs.append([float(np.real(mel(o, A))) for o in nops])
        bonds.append(_bonds(A))
    return np.array(obs), bonds


def _multiset(phi, tree):
    nset, nb = 6, 4
    sysinf = system_modes(nset)
    for i in range(nset):
        sysinf[i] = boson_mode(nb)
    H = multiset_SOP(nset, nset)
    hop = 1.0 * np.exp(1.0j * phi)
    for i in range(nset - 1):
        H[i, i + 1] += hop
        H[i + 1, i] += np.conj(hop)
    for i in range(nset):
        for j in range(nset):
            H[i, i] += 1.0 * sOP("n", j)
        H[i, i] += 0.7 * (sOP("adag", i) + sOP("a", i))
    build = (lambda chi: ntreeBuilder.mlmctdh_tree([nb] * nset, 2, chi)) if tree else (lambda chi: ntreeBuilder.mps_tree([nb] * nset, chi))
    A = ms_ttn(nset, build(2), build(12), dtype=np.complex128)
    coeff = np.zeros(nset)
    coeff[nset // 2] = 1.0
    A.set_state(coeff, [[0] * nset for _ in range(nset)])
    h = ms_sop_operator(H, A, sysinf)
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=12, subspace_krylov_dim=6, subspace_neigs=2)
    _configure(sweep, 1e-4)
    obs, bonds = [], []
    for _ in range(16):
        sweep.step(A, h)
        obs.append(np.asarray(A.set_weights(), dtype=float))
        bonds.append(_bonds(A, nset))
    return np.array(obs), bonds


def test_multiset_peierls_phase_matches_real_twin():
    obs_real, bonds_real = _multiset(0.0, False)
    obs_cplx, bonds_cplx = _multiset(PHI, False)
    assert max(max(b) for b in bonds_real) > 2, "the real model should have spawned"
    assert bonds_cplx == bonds_real, "spawning of the complex model differs from its real twin"
    np.testing.assert_allclose(obs_cplx, obs_real, rtol=0, atol=1e-11)


def test_multiset_tree_peierls_phase_is_consistent_with_real_twin():
    obs_real, _ = _multiset(0.0, True)
    obs_cplx, _ = _multiset(PHI, True)
    np.testing.assert_allclose(obs_cplx, obs_real, rtol=0, atol=2e-4)


def test_single_set_peierls_phase_is_consistent_with_real_twin():
    obs_real, bonds_real = _single_set(0.0)
    obs_cplx, _ = _single_set(PHI)
    assert bonds_real[-1][0] > 2, "the real model should have spawned"
    np.testing.assert_allclose(obs_cplx, obs_real, rtol=0, atol=5e-6)
