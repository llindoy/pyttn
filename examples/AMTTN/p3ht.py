"""Adaptive multiset TDVP for the P3HT:PCBM heterojunction model of Tamura, Burghardt et al.

A chain of nfrag oligothiophene fragments in contact with a fullerene.  Each fragment n carries a local exciton LE_n and a
charge-separated state CS_n, which are the 2*nfrag sets of a multiset MPS (set 2n = LE_n, set 2n+1 = CS_n) over the
8*nfrag + 9 vibrational modes: one interface mode R, 8 fullerene modes and 8 oligothiophene modes per fragment.  The
initial state is LE_0 with every mode in its vacuum.  The Hamiltonian is in hartree; --dt and --tmax are in fs.

    python p3ht.py --nfrag 13 --chi 40 --tol 1e-4 --freeze-tol 1e-8 --freeze-budget 5e-5

Output (HDF5): t (fs), populations (step, set), maxchi (step, set), runtime (s, cumulative from the first step).
"""

import argparse
import time

import h5py
import numpy as np

from pyttn import SOP, boson_mode, ms_sop_operator, ms_ttn, multiset_SOP, ntreeBuilder, sOP, system_modes, tdvp
from pyttn import ttnpp as tp

FS = 41.341374575751  # atomic units of time per fs
MEV = 3.67493049512081e-5  # hartree per meV

EPS_LE = 100 * MEV
EPS_CS = np.array([0.0, 33.6, 47.4, 56.0, 61.8, 65.7, 68.4, 70.0, 70.9, 71.2, 71.1, 70.5, 69.5]) * MEV  # 70 meV beyond 13 fragments
J_LE = 100 * MEV  # LE_n - LE_n+1
T_CS = -120 * MEV  # CS_n - CS_n+1
L_LECS = -200 * MEV  # LE_0 - CS_0
W_R = 10 * MEV
W_F = np.array([33.264, 55.892, 79.933, 93.952, 141.11, 177.853, 184.269, 200.025]) * MEV
W_OT = np.array([401.283, 397.773, 182.714, 178.531, 134.550, 111.848, 42.621, 18.316]) * MEV
G_R_CS0 = 30 / np.sqrt(2.0) * MEV
G_R_LECS = -10 / np.sqrt(2.0) * MEV
G_F = np.array([9.86, -23.732, -13.629, 28.026, -17.511, -40.280, 65.701, 45.246]) * MEV
G_OT_CS = np.array([7.017, -0.077, -67.849, 57.668, -40.145, 11.68, -10.784, -12.309]) * MEV
G_OT_LE = np.array([4.035, 2.921, -129.712, 46.885, -32.908, 36.591, -20.211, -7.77]) * MEV


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nfrag", type=int, default=13, help="number of oligothiophene fragments")
    ap.add_argument("--chi", type=int, default=40, help="maximum bond dimension")
    ap.add_argument("--tol", type=float, default=1e-4, help="spawning threshold on the singular values")
    ap.add_argument("--fixed", action="store_true", help="fixed bond dimension chi with no expansion")
    ap.add_argument("--freeze-tol", type=float, default=0.0, help="freeze sets whose weight is below this (0: off)")
    ap.add_argument("--freeze-budget", type=float, default=None, help="predicted weight that unfreezes a set (default: freeze-tol)")
    ap.add_argument("--cuda", action="store_true", help="run on the GPU")
    ap.add_argument("--dt", type=float, default=0.125)
    ap.add_argument("--tmax", type=float, default=200.0)
    ap.add_argument("--output", default="p3ht.h5")
    return ap.parse_args()


def hamiltonian(nfrag):
    """Mode order: R, the fullerene modes, the first six modes of every fragment, then the last two of every fragment."""
    nmodes = 9 + 8 * nfrag
    nset = 2 * nfrag

    def ot_mode(n, k):
        return 9 + (6 * n + k if k < 6 else 6 * nfrag + 2 * n + k - 6)

    sysinf = system_modes(nmodes)
    sysinf[0] = boson_mode(128)
    for i in range(1, nmodes):
        sysinf[i] = boson_mode(30)

    # the bare oscillators are the same in every set
    Hvib = SOP(nmodes)
    Hvib += W_R * sOP("n", 0)
    for k in range(8):
        Hvib += W_F[k] * sOP("n", 1 + k)
        for n in range(nfrag):
            Hvib += W_OT[k] * sOP("n", ot_mode(n, k))

    H = multiset_SOP(nset, nmodes)
    for n in range(nfrag):
        le, cs = 2 * n, 2 * n + 1
        H[le, le] += EPS_LE
        H[cs, cs] += EPS_CS[n] if n < 13 else 70 * MEV
        if n < nfrag - 1:
            H[le, le + 2] += J_LE
            H[le + 2, le] += J_LE
            H[cs, cs + 2] += T_CS
            H[cs + 2, cs] += T_CS
        for k in range(8):
            xf = sOP("adag", 1 + k) + sOP("a", 1 + k)
            xot = sOP("adag", ot_mode(n, k)) + sOP("a", ot_mode(n, k))
            H[cs, cs] += G_F[k] * xf
            H[cs, cs] += G_OT_CS[k] * xot
            H[le, le] += G_OT_LE[k] * xot
    xr = sOP("adag", 0) + sOP("a", 0)
    for a, b in ((0, 1), (1, 0)):
        H[a, b] += L_LECS
        H[a, b] += G_R_LECS * xr
    H[1, 1] += G_R_CS0 * xr
    return sysinf, H, Hvib


def initial_state(args, sysinf, H, Hvib, dt):
    """Bond dimension 2 product state grown by a Krylov initialisation; a fixed run is then padded to chi."""
    nset, nmodes = 2 * args.nfrag, sysinf.nmodes()
    dims = np.asarray(sysinf.mode_dimensions(), dtype=int)
    local = np.full(nmodes, 12, dtype=int)  # optimised local basis sizes
    local[0] = 24
    capacity = ntreeBuilder.mps_tree(dims, args.chi, local)
    start = ntreeBuilder.mps_tree(dims, 2, np.full(nmodes, 6, dtype=int))
    A = ms_ttn(nset, start, capacity, dtype=np.complex128)
    coeff = np.zeros(nset)
    coeff[0] = 1.0
    A.set_state(coeff, [[0] * nmodes for _ in range(nset)])
    h = ms_sop_operator(H, A, sysinf, common_diagonal=Hvib)
    tp.krylov_initialise(A, h, dt, order=4)
    if args.fixed:
        A.pad_to(ms_ttn(nset, capacity, dtype=np.complex128))
    if args.cuda:
        A = A.to_device()
        h = ms_sop_operator(H, A, sysinf, common_diagonal=Hvib)
    return A, h


def integrator(args, A, h, dt):
    if args.fixed:
        sweep = tdvp(A, h, krylov_dim=24, expansion="onesite")
    else:
        ftol = args.freeze_tol
        ptol = ftol if args.freeze_budget is None else args.freeze_budget
        sweep = tdvp(A, h, krylov_dim=24, expansion="subspace", subspace_krylov_dim=24, subspace_neigs=6,
                     freeze_sets=ftol > 0,
                     freeze_weight_relative_tolerance=ftol, freeze_weight_absolute_tolerance=ftol,
                     freeze_predicted_relative_tolerance=ptol, freeze_predicted_absolute_tolerance=ptol)
        sweep.spawning_threshold = args.tol
        sweep.unoccupied_threshold = args.tol
        sweep.truncation_mode = tp.truncation_mode.singular_values_truncation
    sweep.expmv_tol = 1e-10
    sweep.coefficient = -1.0j
    sweep.dt = dt
    return sweep


def main():
    args = parse_args()
    if args.cuda:
        from pyttn.ttnpp.cuda.linalg import backend
        backend.initialise(0, 1)
    dt = args.dt * FS
    sysinf, H, Hvib = hamiltonian(args.nfrag)
    A, h = initial_state(args, sysinf, H, Hvib, dt)
    sweep = integrator(args, A, h, dt)

    nset = 2 * args.nfrag
    nsteps = int(round(args.tmax / args.dt))
    t = np.arange(nsteps + 1) * args.dt
    pops = np.zeros((nsteps + 1, nset))
    maxchi = np.zeros((nsteps + 1, nset), dtype=int)
    runtime = np.zeros(nsteps + 1)

    def measure(k):
        pops[k] = np.real(A.set_weights())
        maxchi[k] = A.maximum_bond_dimension_per_set()
        runtime[k] = time.time() - t0

    def write():
        with h5py.File(args.output, "w") as f:
            for name, data in (("t", t), ("populations", pops), ("maxchi", maxchi), ("runtime", runtime)):
                f.create_dataset(name, data=data)
            f.attrs.update({k: v for k, v in vars(args).items() if v is not None})

    t0 = time.time()
    measure(0)
    for k in range(1, nsteps + 1):
        if k == 1:
            # the first step is taken as 10 logarithmically spaced substeps
            told = 0.0
            for tk in np.logspace(np.log10(dt) - 5, np.log10(dt), 10):
                sweep.dt = tk - told
                sweep.step(A, h)
                told = tk
            sweep.dt = dt
        else:
            sweep.step(A, h)
        measure(k)
        print("t=%.3f fs  norm=%.10f  maxchi=%d  runtime=%.1f s" % (t[k], pops[k].sum(), maxchi[k].max(), runtime[k]), flush=True)
        if k % 10 == 0 or k == nsteps:
            write()


if __name__ == "__main__":
    main()
