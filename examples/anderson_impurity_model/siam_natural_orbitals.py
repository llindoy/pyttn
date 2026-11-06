# This files is part of the pyTTN package.
#(C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

import argparse
import copy
import os

os.environ["OMP_NUM_THREADS"] = "1"

import h5py
import numpy as np

import pyttn
from pyttn import oqs
from pyttn import ttnpp as tp
from pyttn.ttns.operators.build import build_operator


def ground_state(bases, U, nelec, chi, nsweeps):
    """Return the DMRG ground state of the SIAM in the orbital bases (down, up) with its operator, modes, index map and energy."""
    H, sysinf, index = oqs.impurity_sop([b.h for b in bases], 1, U)
    nf, ne = [b.nfilled for b in bases], [b.nempty for b in bases]
    A = pyttn.ttn(oqs.impurity_tree(1, nf, ne, 1), oqs.impurity_tree(1, nf, ne, chi), dtype=np.complex128)
    A.set_state(oqs.occupation_state(bases, nelec))
    h = pyttn.sop_operator(H, A, sysinf)
    sweep = pyttn.dmrg(A, h, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    mel = pyttn.matrix_element(A)
    for i in range(nsweeps):
        sweep(A, h)
        print("dmrg sweep", i, np.real(mel(h, A)), A.maximum_bond_dimension(), flush=True)
    return A, h, sysinf, index, np.real(mel(h, A))


def correlation(A, h, sysinf, index, E, op, dt, nstep, chi, spawning_threshold):
    """Return <A| op^dag e^{-i(H-E)t} op |A> on the time grid by adaptive TDVP from a Krylov-seeded op|A>."""
    sop = pyttn.SOP(len(index))
    sop += pyttn.fOP(op, index[1, 0])
    sop.jordan_wigner(sysinf)
    B = copy.deepcopy(A)
    B.apply_operator(build_operator(sop, sysinf))
    B0 = copy.deepcopy(B)
    tp.krylov_initialise(B, h, dt, order=2, max_chi=min(chi, 32))
    sweep = pyttn.tdvp(B, h, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
    sweep.spawning_threshold = spawning_threshold
    sweep.dt, sweep.coefficient = dt, -1.0j
    mel = pyttn.matrix_element(B)
    G = [mel(B0, B)]
    for i in range(nstep):
        sweep.step(B, h)
        G.append(mel(B0, B) * np.exp(1j * E * (i + 1) * dt))
        if i % 10 == 0:
            print(op, (i + 1) * dt, G[-1], B.maximum_bond_dimension(), flush=True)
    return np.array(G)


def siam_greens_function(Nb, Gamma, W, U, epsd, chi, chi_refine, dt, tmax, nsweeps, spawning_threshold, ofname):
    """Compute the impurity greater and lesser Green's functions of the SIAM in the refined natural-orbital basis."""
    # a semicircular hybridisation of width Gamma at the Fermi level, discretised over the whole band
    g, w = oqs.OrthopolDiscretisation(Nb, -W, W)(lambda x: np.where(np.abs(x) < W, Gamma * np.sqrt(np.abs(W**2 - x**2)) / W, 0.0))
    h = oqs.star_hamiltonian(epsd, w, g)

    # Hartree-Fock natural orbitals, refined with the density matrix of a low bond dimension ground state in that basis
    rhos, Ehf = oqs.hartree_fock(h, 1, U)
    nelec = [int(round(np.real(np.trace(r)))) for r in rhos]
    hf = [oqs.natural_orbitals(h, r, 1) for r in rhos]
    A, _, sysinf, index, _ = ground_state(hf, U, nelec, chi_refine, nsweeps)
    rho = oqs.one_body_density_matrix(A, sysinf, index)
    refined = [oqs.natural_orbitals(b.h, r, 1) for b, r in zip(hf, rho)]
    print("Hartree-Fock energy", Ehf, "refined occupations", np.round(refined[1].occupations, 4))

    A, h_op, sysinf, index, E = ground_state(refined, U, nelec, chi, nsweeps)
    nstep = int(round(tmax / dt))
    Ggt = correlation(A, h_op, sysinf, index, E, "cdag", dt, nstep, chi, spawning_threshold)
    # <c^dag c(t)> is the complex conjugate of <c^dag e^{-i(H-E)t} c>
    Glt = np.conj(correlation(A, h_op, sysinf, index, E, "c", dt, nstep, chi, spawning_threshold))

    with h5py.File(ofname, "w") as h5:
        h5.create_dataset("t", data=dt * np.arange(nstep + 1))
        h5.create_dataset("G_greater", data=-1j * Ggt)
        h5.create_dataset("G_lesser", data=1j * Glt)
        h5.create_dataset("E", data=E)
        h5.create_dataset("occupations_up", data=refined[1].occupations)
        h5.create_dataset("U_up", data=hf[1].U @ refined[1].U)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Impurity Green's function of the single impurity Anderson model in the refined natural-orbital basis.")
    parser.add_argument("--N", type=int, default=21, help="number of bath orbitals per spin")
    parser.add_argument("--Gamma", type=float, default=1.0)
    parser.add_argument("--W", type=float, default=10.0)
    parser.add_argument("--U", type=float, default=8.0)
    parser.add_argument("--epsd", type=float, default=None, help="impurity level, defaults to -U/2")
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--chi_refine", type=int, default=16)
    parser.add_argument("--nsweeps", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--tmax", type=float, default=5.0)
    parser.add_argument("--spawning_threshold", type=float, default=1e-7)
    parser.add_argument("--fname", type=str, default="siam_natural_orbitals.h5")
    args = parser.parse_args()
    epsd = -args.U / 2 if args.epsd is None else args.epsd
    siam_greens_function(args.N, args.Gamma, args.W, args.U, epsd, args.chi, args.chi_refine, args.dt, args.tmax, args.nsweeps, args.spawning_threshold, args.fname)
