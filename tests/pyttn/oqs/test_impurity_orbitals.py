import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest
import scipy as sp

import pyttn
from pyttn import oqs
from pyttn import ttnpp as tp
from pyttn.ttns.operators.build import build_operator

W = 10.0


def bath(nb):
    return oqs.OrthopolDiscretisation(nb, -W, W)(lambda w: np.where(np.abs(w) < W, np.sqrt(np.abs(W**2 - w**2)) / W, 0.0))


def ed_ground_energy(hs, nimp, U, Uprime, nelec):
    """Return the ground-state energy of the impurity model in the (n_dn, n_up) sector by exact diagonalisation."""
    M = hs[0].shape[0]
    blocks, occs = [], []
    for h, n in zip(hs, nelec):
        states = [x for x in range(1 << M) if bin(x).count("1") == n]
        idx = {x: i for i, x in enumerate(states)}
        rows, cols, vals = [], [], []
        for x in states:
            for p, q in zip(*np.nonzero(h)):
                if not (x >> q) & 1:
                    continue
                y = x ^ (1 << q)
                if (y >> p) & 1:
                    continue
                sign = (-1) ** (bin(x & ((1 << q) - 1)).count("1") + bin(y & ((1 << p) - 1)).count("1"))
                rows.append(idx[y | (1 << p)])
                cols.append(idx[x])
                vals.append(sign * h[p, q])
        blocks.append(sp.sparse.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2))
        occs.append(np.array([[(x >> p) & 1 for p in range(M)] for x in states], dtype=float))
    I0, I1 = sp.sparse.identity(blocks[0].shape[0]), sp.sparse.identity(blocks[1].shape[0])
    diag = np.zeros((blocks[0].shape[0], blocks[1].shape[0]))
    for (s, a), (t, b), w in oqs.interaction_pairs(nimp, U, Uprime):
        na = occs[s][:, a][:, None] if s == 0 else occs[s][:, a][None, :]
        nb_ = occs[t][:, b][:, None] if t == 0 else occs[t][:, b][None, :]
        diag += w * na * nb_
    H = sp.sparse.kron(blocks[0], I1) + sp.sparse.kron(I0, blocks[1]) + sp.sparse.diags(diag.ravel())
    return sp.sparse.linalg.eigsh(H, k=1, which="SA")[0][0]


def ground_state(bases, nimp, U, Uprime, nelec, chi=32, nsweeps=8):
    """Return the DMRG ground-state energy, state, system_modes, index map and matrix_element in the given orbital bases."""
    H, sysinf, index = oqs.impurity_sop([b.h for b in bases], nimp, U, Uprime)
    nf, ne = [b.nfilled for b in bases], [b.nempty for b in bases]
    A = pyttn.ttn(oqs.impurity_tree(nimp, nf, ne, 1), oqs.impurity_tree(nimp, nf, ne, chi), dtype=np.complex128)
    A.set_state(oqs.occupation_state(bases, nelec))
    h = pyttn.sop_operator(H, A, sysinf)
    # adaptive DMRG grows from the product state; Krylov-seeded bonds left it stalled at 1e-3 errors in some bases
    sweep = pyttn.dmrg(A, h, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    mel = pyttn.matrix_element(A)
    for _ in range(nsweeps):
        sweep(A, h)
    return np.real(mel(h, A)), A, h, sysinf, index, mel


def particle_numbers(rhos):
    return [int(round(np.real(np.trace(r)))) for r in rhos]


def test_hartree_fock_is_exact_at_U0():
    g, w = bath(5)
    h = oqs.star_hamiltonian(0.7, w, g)
    e, C = np.linalg.eigh(h)
    (rho, _), E = oqs.hartree_fock(h, 1, 0.0)
    assert abs(E - 2 * np.sum(e[e < 0])) < 1e-10
    basis = oqs.natural_orbitals(h, rho, 1)
    assert np.allclose(basis.U.conj().T @ basis.U, np.eye(h.shape[0]))
    assert np.allclose(np.linalg.eigvalsh(basis.h), e)
    # a Slater determinant leaves one bath orbital per impurity partially occupied
    assert np.sum((basis.occupations[1:] > 1e-8) & (basis.occupations[1:] < 1 - 1e-8)) == 1


def test_U0_ground_state_and_greens_function_match_single_particle():
    g, w = bath(5)
    h = oqs.star_hamiltonian(0.7, w, g)
    e, C = np.linalg.eigh(h)
    rhos, _ = oqs.hartree_fock(h, 1, 0.0)
    nelec = particle_numbers(rhos)
    dt, nstep = 0.05, 20
    t = dt * np.arange(nstep + 1)
    G_exact = (np.abs(C[0, e > 0]) ** 2 * np.exp(-1j * np.outer(t, e[e > 0]))).sum(axis=1)
    for bases in ([oqs.star_basis(h, 1)] * 2, [oqs.natural_orbitals(h, r, 1) for r in rhos]):
        E, A, hop, sysinf, index, mel = ground_state(bases, 1, 0.0, 0.0, nelec)
        assert abs(E - 2 * np.sum(e[e < 0])) < 1e-9
        rho = oqs.one_body_density_matrix(A, sysinf, index, mel)
        assert np.max(np.abs(rho[0] - bases[0].rotate(rhos[0]))) < 1e-8

        op = pyttn.SOP(2 * h.shape[0])
        op += pyttn.fOP("cdag", index[0, 0])
        op.jordan_wigner(sysinf)
        B = copy.deepcopy(A)
        B.apply_operator(build_operator(op, sysinf))
        B0 = copy.deepcopy(B)
        # unfilled Krylov bonds left adaptive TDVP with a 1e-3 error from the first step, so the seed fills them
        tp.krylov_initialise(B, hop, dt, order=2, max_chi=32)
        sweep = pyttn.tdvp(B, hop, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
        sweep.spawning_threshold = 1e-8
        sweep.dt, sweep.coefficient = dt, -1.0j
        G = [mel(B0, B)]
        for _ in range(nstep):
            sweep.step(B, hop)
            G.append(mel(B0, B))
        assert np.max(np.abs(np.array(G) * np.exp(1j * E * t) - G_exact)) < 1e-6


@pytest.mark.parametrize("nimp, U, Uprime, t12", [(1, 4.0, 0.0, 0.0), (2, 3.0, 1.0, 0.5)])
def test_bases_agree_with_exact_diagonalisation(nimp, U, Uprime, t12):
    nb = 5 if nimp == 1 else 4
    g, w = bath(nb)
    if nimp == 1:
        h = oqs.star_hamiltonian(-U / 2, w, g)
    else:
        V = np.stack([g, g * np.cos(np.arange(nb))], axis=1) / np.sqrt(2)
        h = oqs.star_hamiltonian([-1.5, -1.0], w, V, t_imp=[[0, t12], [t12, 0]])
    rhos, _ = oqs.hartree_fock(h, nimp, U, Uprime, polarisation=0.1)
    nelec = particle_numbers(rhos)
    E_ed = ed_ground_energy((h, h), nimp, U, Uprime, nelec)

    hf = [oqs.natural_orbitals(h, r, nimp) for r in rhos]
    energies = {}
    for name, bases in (("star", [oqs.star_basis(h, nimp)] * 2), ("hf", hf)):
        energies[name], A, _, sysinf, index, mel = ground_state(bases, nimp, U, Uprime, nelec, chi=8 if name == "hf" else 32)
    # refine with the density matrix of the low bond dimension ground state in the Hartree-Fock basis
    rho = oqs.one_body_density_matrix(A, sysinf, index, mel)
    refined = [oqs.natural_orbitals(b.h, r, nimp) for b, r in zip(hf, rho)]
    energies["refined"] = ground_state(refined, nimp, U, Uprime, nelec)[0]
    energies["hf"] = ground_state(hf, nimp, U, Uprime, nelec)[0]
    for name, E in energies.items():
        assert abs(E - E_ed) < 1e-8, name
