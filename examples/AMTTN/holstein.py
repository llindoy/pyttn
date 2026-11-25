"""Adaptive multiset TDVP for one electron on an open Holstein chain.

    H = J sum_i (|i><i+1| + h.c.) + w0 sum_j b_j^dag b_j + g w0 sum_i |i><i| (b_i^dag + b_i),   w0 = 1

Each electronic site is one set of a multiset MPS over the N phonon modes, so the set weights are the site populations.
The electron starts on the centre site with every phonon in its vacuum.  Times are in units of 1/w0.

    python holstein.py --g 2 --N 51 --nbose 64 --chi 32 --tol 1e-4 --freeze-tol 1e-6

Output (HDF5): t, populations (step, site), maxchi (step, site), runtime (s, cumulative from the first step).
"""

import argparse
import time

import h5py
import numpy as np

from pyttn import boson_mode, ms_sop_operator, ms_ttn, multiset_SOP, ntreeBuilder, sOP, system_modes, tdvp
from pyttn import ttnpp as tp


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g", type=float, default=1.0, help="electron-phonon coupling")
    ap.add_argument("--J", type=float, default=1.0, help="nearest-neighbour hopping")
    ap.add_argument("--N", type=int, default=25, help="chain length")
    ap.add_argument("--nbose", type=int, default=32, help="phonon Fock cutoff")
    ap.add_argument("--chi", type=int, default=32, help="maximum bond dimension")
    ap.add_argument("--tol", type=float, default=1e-4, help="spawning threshold on the singular values")
    ap.add_argument("--fixed", action="store_true", help="fixed bond dimension chi with no expansion")
    ap.add_argument("--freeze-tol", type=float, default=0.0, help="freeze sets whose weight is below this (0: off)")
    ap.add_argument("--freeze-budget", type=float, default=None, help="predicted weight that unfreezes a set (default: freeze-tol)")
    ap.add_argument("--cuda", action="store_true", help="run on the GPU")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--tmax", type=float, default=50.0)
    ap.add_argument("--output", default="holstein.h5")
    return ap.parse_args()


def hamiltonian(args):
    """One boson mode and one set per site."""
    N = args.N
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(args.nbose)
    H = multiset_SOP(N, N)
    for i in range(N - 1):
        H[i, i + 1] += args.J
        H[i + 1, i] += args.J
    for i in range(N):
        for j in range(N):
            H[i, i] += sOP("n", j)
        H[i, i] += args.g * (sOP("adag", i) + sOP("a", i))
    return sysinf, H


def initial_state(args, sysinf, H):
    """Bond dimension 2 product state grown by a Krylov initialisation; a fixed run is then padded to chi."""
    N = args.N
    dims = sysinf.mode_dimensions()
    capacity = ntreeBuilder.mps_tree(dims, args.chi, lhd=min(args.chi, args.nbose))
    start = ntreeBuilder.mps_tree(dims, 2, lhd=2)
    A = ms_ttn(N, start, capacity, dtype=np.complex128)
    coeff = np.zeros(N)
    coeff[N // 2] = 1.0
    A.set_state(coeff, [[0] * N for _ in range(N)])
    h = ms_sop_operator(H, A, sysinf)
    tp.krylov_initialise(A, h, args.dt, order=4)
    if args.fixed:
        A.pad_to(ms_ttn(N, capacity, dtype=np.complex128))
    if args.cuda:
        A = A.to_device()
        h = ms_sop_operator(H, A, sysinf)
    return A, h


def integrator(args, A, h):
    if args.fixed:
        sweep = tdvp(A, h, krylov_dim=24, expansion="onesite")
    else:
        ftol = args.freeze_tol
        ptol = ftol if args.freeze_budget is None else args.freeze_budget
        sweep = tdvp(A, h, krylov_dim=24, expansion="subspace", subspace_krylov_dim=6, subspace_neigs=2,
                     freeze_sets=ftol > 0,
                     freeze_weight_relative_tolerance=ftol, freeze_weight_absolute_tolerance=ftol,
                     freeze_predicted_relative_tolerance=ptol, freeze_predicted_absolute_tolerance=ptol)
        sweep.spawning_threshold = args.tol
        sweep.unoccupied_threshold = args.tol
        sweep.truncation_mode = tp.truncation_mode.singular_values_truncation
    sweep.expmv_tol = 1e-10
    sweep.coefficient = -1.0j
    sweep.dt = args.dt
    return sweep


def main():
    args = parse_args()
    if args.cuda:
        from pyttn.ttnpp.cuda.linalg import backend
        backend.initialise(0, 1)
    sysinf, H = hamiltonian(args)
    A, h = initial_state(args, sysinf, H)
    sweep = integrator(args, A, h)

    nsteps = int(round(args.tmax / args.dt))
    t = np.arange(nsteps + 1) * args.dt
    pops = np.zeros((nsteps + 1, args.N))
    maxchi = np.zeros((nsteps + 1, args.N), dtype=int)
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
            for tk in np.logspace(np.log10(args.dt) - 5, np.log10(args.dt), 10):
                sweep.dt = tk - told
                sweep.step(A, h)
                told = tk
            sweep.dt = args.dt
        else:
            sweep.step(A, h)
        measure(k)
        print("t=%.3f  norm=%.10f  maxchi=%d  runtime=%.1f s" % (t[k], pops[k].sum(), maxchi[k].max(), runtime[k]), flush=True)
        if k % 20 == 0 or k == nsteps:
            write()


if __name__ == "__main__":
    main()
