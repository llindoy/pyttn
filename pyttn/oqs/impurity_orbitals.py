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

"""Single-particle bases for Anderson impurity models: star geometry, Hartree-Fock and correlated natural orbitals.

Orbitals of one spin are numbered with the impurity orbitals first, followed by the bath orbitals; spin 0 is down and
spin 1 is up. Density matrices follow rho[i, j] = <c^dag_i c_j>, and a basis matrix U holds the new orbitals as
columns, d^dag_p = sum_i U[i, p] c^dag_i, so the one-body matrix transforms as U^dag h U.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import scipy as sp

from pyttn.ttns import SOP, fOP, fermion_mode, matrix_element, ntree, ntreeBuilder, system_modes
from pyttn.ttns.operators.build import build_operator


@dataclass
class OrbitalBasis:
    """A single-spin orbital basis: impurity orbitals, then filled and empty bath orbitals ordered from the impurity outwards."""

    U: np.ndarray
    occupations: np.ndarray
    h: np.ndarray
    nimp: int
    nfilled: int

    @property
    def nempty(self) -> int:
        """The number of empty bath orbitals."""
        return self.h.shape[0] - self.nimp - self.nfilled

    def rotate(self, rho: np.ndarray) -> np.ndarray:
        """Return the density matrix rho of the parent basis expressed in this basis."""
        return self.U.T @ rho @ self.U.conj()


def star_hamiltonian(eps_imp, eps_k, V_k, t_imp=None) -> np.ndarray:
    """Return the single-spin star one-body matrix, with a list of per-impurity (eps_k, V_k) giving separate baths and a (nbath, nimp) V_k a shared one."""
    eps_imp = np.atleast_1d(np.asarray(eps_imp, dtype=float))
    nimp = eps_imp.shape[0]
    if isinstance(eps_k, (list, tuple)):
        eps = np.concatenate([np.asarray(e, dtype=float) for e in eps_k])
        V = sp.linalg.block_diag(*[np.reshape(v, (-1, 1)) for v in V_k])
    else:
        eps = np.asarray(eps_k, dtype=float)
        V = np.reshape(V_k, (eps.shape[0], -1))
    if V.shape != (eps.shape[0], nimp):
        raise ValueError(f"star_hamiltonian: couplings of shape {V.shape} do not match {eps.shape[0]} bath and {nimp} impurity orbitals.")
    h = np.zeros((nimp + eps.shape[0],) * 2, dtype=np.result_type(V, float))
    h[:nimp, :nimp] = np.diag(eps_imp) + (0 if t_imp is None else np.asarray(t_imp))
    h[nimp:, nimp:] = np.diag(eps)
    h[nimp:, :nimp] = V
    h[:nimp, nimp:] = V.conj().T
    return h


def interaction_pairs(nimp: int, U, Uprime=0.0) -> list:
    """Return the impurity interaction U n_up n_dn per impurity plus Uprime n_i n_j per impurity pair as ((spin, orb), (spin, orb), W) terms."""
    U = np.broadcast_to(U, (nimp,))
    Up = np.broadcast_to(Uprime, (nimp, nimp))
    pairs = [((0, i), (1, i), U[i]) for i in range(nimp)]
    pairs += [((s, i), (t, j), Up[i, j]) for i in range(nimp) for j in range(i + 1, nimp) for s in (0, 1) for t in (0, 1)]
    return [p for p in pairs if p[2] != 0]


def _spin_pair(h):
    return (h, h) if isinstance(h, np.ndarray) else tuple(h)


def _occupy(e, beta):
    if beta is None:
        return (e < 0).astype(float)
    return 0.5 * (1 - np.tanh(0.5 * beta * e))


def hartree_fock(h, nimp: int, U, Uprime=0.0, beta=None, polarisation=0.0, mixing=0.2, tol=1e-10, maxiter=2000):
    """Return the self-consistent Hartree-Fock density matrices (rho_dn, rho_up) at chemical potential zero and the Hartree-Fock energy."""
    hs = _spin_pair(h)
    pairs = interaction_pairs(nimp, U, Uprime)

    def fock(gam):
        F = [hh.astype(np.result_type(hh, gam[0])) for hh in hs]
        for (s, a), (t, b), w in pairs:
            F[s][a, a] += w * gam[t][b, b]
            F[t][b, b] += w * gam[s][a, a]
            if s == t:
                F[s][a, b] -= w * gam[s][a, b]
                F[s][b, a] -= w * gam[s][b, a]
        return F

    def density(F):
        out = []
        for Fs in F:
            e, C = np.linalg.eigh(Fs)
            out.append((C * _occupy(e, beta)) @ C.conj().T)
        return out

    # gam[s][a, b] = <c^dag_b c_a> transforms like h, so the impurity shifts of +-polarisation only seed a broken-symmetry guess
    shift = np.zeros(hs[0].shape[0])
    shift[:nimp] = polarisation
    gam = density([hs[0] + np.diag(shift), hs[1] - np.diag(shift)])
    for _ in range(maxiter):
        new = density(fock(gam))
        err = max(np.max(np.abs(n - g)) for n, g in zip(new, gam))
        gam = [mixing * n + (1 - mixing) * g for n, g in zip(new, gam)]
        if err < tol:
            break
    else:
        warnings.warn(f"hartree_fock: not converged after {maxiter} iterations (change {err:.2e}).", stacklevel=2)

    E = sum(np.real(np.trace(hh @ g)) for hh, g in zip(hs, gam))
    for (s, a), (t, b), w in pairs:
        E += w * np.real(gam[s][a, a] * gam[t][b, b] - (gam[s][a, b] * gam[s][b, a] if s == t else 0))
    return (gam[0].T, gam[1].T), E


def natural_orbitals(h: np.ndarray, rho: np.ndarray, nimp: int, tol: float = 1e-8) -> OrbitalBasis:
    """Return the basis that diagonalises the bath block of rho, keeping the impurity orbitals and ordering filled and empty bath orbitals by closeness of their occupation to 1/2."""
    gam = np.asarray(rho).T
    occ, W = np.linalg.eigh(gam[nimp:, nimp:])
    hb = W.conj().T @ h[nimp:, nimp:] @ W
    # orbitals with equal occupations (exactly 0 or 1 for a Slater determinant) are only fixed up to a rotation, which is chosen to diagonalise h
    start = 0
    for stop in range(1, len(occ) + 1):
        if stop == len(occ) or occ[stop] - occ[stop - 1] > tol:
            if stop - start > 1:
                _, R = np.linalg.eigh(hb[start:stop, start:stop])
                W[:, start:stop] = W[:, start:stop] @ R
            start = stop
    e = np.real(np.einsum("ip,ij,jp->p", W.conj(), h[nimp:, nimp:], W))
    dist = np.round(np.abs(occ - 0.5) / tol)
    filled = [p for p in np.lexsort((np.abs(e), dist)) if occ[p] > 0.5]
    empty = [p for p in np.lexsort((np.abs(e), dist)) if occ[p] <= 0.5]
    Ub = sp.linalg.block_diag(np.eye(nimp), W[:, filled + empty])
    occupations = np.concatenate([np.real(np.diag(gam)[:nimp]), occ[filled + empty]])
    return OrbitalBasis(Ub, occupations, Ub.conj().T @ h @ Ub, nimp, len(filled))


def star_basis(h: np.ndarray, nimp: int) -> OrbitalBasis:
    """Return the star basis with bath levels below zero as the filled orbitals, each group ordered by closeness to zero energy, and impurity occupations of 1/2."""
    occ = np.concatenate([np.full(nimp, 0.5), (np.real(np.diag(h)[nimp:]) < 0).astype(float)])
    return natural_orbitals(h, np.diag(occ), nimp)


def occupation_state(bases, nelec) -> list:
    """Return the product state, in impurity_sop's default leaf order, that fills the nelec = (n_dn, n_up) most occupied orbitals of bases = (basis_dn, basis_up)."""
    state = []
    for basis, n in zip(bases, nelec):
        occ = np.zeros(basis.h.shape[0], dtype=int)
        occ[np.argsort(-basis.occupations, kind="stable")[: int(n)]] = 1
        state += occ.tolist()
    return state


def impurity_sop(h, nimp: int, U, Uprime=0.0, jw_order=None, leaf_order=None, tol: float = 1e-10):
    """Return the Jordan-Wigner transformed SOP, its system_modes and the (spin, orbital) to SOP index map of the impurity model with one-body matrices h = (h_dn, h_up), dropping elements below tol relative to the largest."""
    hs = _spin_pair(h)
    M = hs[0].shape[0]
    if jw_order is None:
        jw_order = [(0, p) for p in reversed(range(M))] + [(1, p) for p in range(M)]
    if leaf_order is None:
        leaf_order = [(s, p) for s in (0, 1) for p in range(M)]
    index = {tuple(o): i for i, o in enumerate(jw_order)}
    leaf = {tuple(o): i for i, o in enumerate(leaf_order)}

    sysinf = system_modes(2 * M)
    for i in range(2 * M):
        sysinf[i] = fermion_mode()
    sysinf.mode_indices = [leaf[tuple(o)] for o in jw_order]

    H = SOP(2 * M)
    for s, hh in enumerate(hs):
        for p, q in zip(*np.nonzero(np.abs(hh) > tol * np.max(np.abs(hh)))):
            if p == q:
                H += np.real(hh[p, p]) * fOP("n", index[s, p])
            else:
                H += hh[p, q] * fOP("cdag", index[s, p]) * fOP("c", index[s, q])
    for a, b, w in interaction_pairs(nimp, U, Uprime):
        H += w * fOP("n", index[a]) * fOP("n", index[b])
    H.jordan_wigner(sysinf)
    return H, sysinf, index


def one_body_density_matrix(A, sysinf, index: dict, mel=None):
    """Return (rho_dn, rho_up) with rho[i, j] = <c^dag_i c_j> measured from the state A, skipping the vanishing opposite-spin pairs."""
    mel = matrix_element(A) if mel is None else mel
    norm = mel(A, A)
    M = len(index) // 2
    rho = [np.zeros((M, M), dtype=np.complex128) for _ in range(2)]
    for s in (0, 1):
        for p in range(M):
            for q in range(p, M):
                op = SOP(2 * M)
                op += fOP("n", index[s, p]) if p == q else fOP("cdag", index[s, p]) * fOP("c", index[s, q])
                op.jordan_wigner(sysinf)
                rho[s][p, q] = mel(build_operator(op, sysinf), A) / norm
                rho[s][q, p] = np.conj(rho[s][p, q])
    return tuple(rho)


def impurity_tree(nimp: int, nfilled, nempty, chi: int, degree: int = 1) -> ntree:
    """Return a tree with one branch per spin holding the impurity leaves and a filled and an empty bath subtree, in impurity_sop's default leaf order."""
    nfilled, nempty = np.broadcast_to(nfilled, (2,)), np.broadcast_to(nempty, (2,))
    topo = ntree("(1)")
    for s in (0, 1):
        topo().insert(chi)
        spin = topo()[s]
        for i in range(nimp):
            spin.insert(2)
            spin[i].insert(2)
        if nfilled[s] + nempty[s] > 0:
            spin.insert(chi)
            for n in (nfilled[s], nempty[s]):
                if n == 0:
                    continue
                if degree == 1:
                    ntreeBuilder.mps_subtree(spin[nimp], [2] * int(n), chi, min(chi, 2))
                else:
                    spin[nimp].insert(chi)
                    ntreeBuilder.mlmctdh_subtree(spin[nimp][spin[nimp].size() - 1], [2] * int(n), degree, chi)
    ntreeBuilder.sanitise(topo)
    return topo
