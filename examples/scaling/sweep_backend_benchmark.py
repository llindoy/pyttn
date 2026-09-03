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

"""Per-step timing of the sweeping algorithms on the blas and cuda backends.

Three workloads are provided, chosen to exercise the single-set and multiset sweep
engines on realistic pyTTN problems:

- ``sbm_tdvp`` / ``sbm_dmrg``: single-set :class:`ttn` on the star spin-boson model
  (one two-level system coupled to ``N`` discretised bath modes), either as a
  degree-``degree`` balanced bath tree or as an MPS.
- ``holstein_tdvp``: multiset :class:`ms_ttn` TDVP on the one-dimensional Holstein model
  with ``N`` electronic sites (sets) and ``N`` bosonic modes, with pairs of bosonic modes
  combined into a single leaf.

With ``--adaptive`` the tdvp cases use the subspace-expansion (adaptive bond dimension)
scheme, starting from bond dimension ``--chi0`` with capacity ``--chi``.

Each run reports the setup time, the mean/standard deviation of the per-step wall time
(after ``--warmup`` discarded steps) and one observable that can be compared across
backends, and appends a row to ``--csv``.  The script is written to be run under
``nsys profile`` on the cuda backend.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

import pyttn
from pyttn import (
    boson_mode,
    dmrg,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    oqs,
    sOP,
    site_operator,
    sop_operator,
    system_modes,
    tdvp,
    ttn,
    utils,
)


def _cuda_env():
    # the environment is initialised lazily by the first cuda-backend object
    return pyttn.ttnpp.cuda.linalg.backend.environment()


def _sync(backend):
    if backend == "cuda" and _cuda_env().is_initialised():
        _cuda_env().stream_synchronise()


def _timed(fn, backend):
    _sync(backend)
    t1 = time.perf_counter()
    out = fn()
    _sync(backend)
    return out, time.perf_counter() - t1


def build_sbm(N, chi, nbose, ansatz, degree, backend, nbmax=1, nhilbmax=1024, alpha=0.5,
              wc=5.0, s=1.0, eps=0.0, delta=1.0, Nw=10.0, chi0=None):
    def J(w):
        return np.abs(np.pi / 2 * alpha * wc * np.power(np.abs(w) / wc, s)
                      * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0)

    bath = oqs.BosonicBath(J, beta=None)
    g, w = bath.discretise(oqs.OrthopolDiscretisation(N, bath.find_wmin(Nw * wc), Nw * wc))
    discbath = oqs.DiscreteBosonicBath(g, w)
    discbath.truncate_modes(utils.DepthTruncation(nbose))

    sysinf = system_modes(1)
    sysinf[0] = pyttn.tls_mode()
    if nbmax > 1:
        bsys = discbath.system_information(utils.ModeCombination(nbmax, nhilbmax))
    else:
        bsys = discbath.system_information()
    sysinf = pyttn.combine_systems(sysinf, bsys)

    H = pyttn.SOP(sysinf.nprimitive_modes())
    H += eps / 2 * sOP("sz", 0) + delta / 2 * sOP("sx", 0)
    H = discbath.add_system_bath_hamiltonian(H, sOP("sz", 0), geom="star")

    # with chi0 set, the state starts at bond dimension chi0 and may grow to the capacity chi
    chi_init = chi if chi0 is None else chi0
    if ansatz == "mps":
        dims = sysinf.mode_dimensions()
        topo = ntreeBuilder.mps_tree(dims, chi_init)
        capacity = ntreeBuilder.mps_tree(dims, chi)
    else:
        topo = pyttn.ntree("(1(2(2)))")
        capacity = pyttn.ntree("(1(2(2)))")
        discbath.add_bath_tree(topo(), degree, chi_init, min(chi_init, nbose))
        discbath.add_bath_tree(capacity(), degree, chi, min(chi, nbose))

    A = ttn(topo, capacity, dtype=np.complex128, backend=backend)
    A.set_state([0 for _ in range(sysinf.nmodes())])
    h = sop_operator(H, A, sysinf)
    op = site_operator(sOP("sz", 0), sysinf, backend=backend)
    mel = matrix_element(A)
    return A, h, (lambda: np.real(mel(op, A, A)))


def build_holstein(N, chi, nbose, ansatz, degree, backend, nbmax=2, nhilbmax=1024, g=1.0,
                   w0=1.0, J=1.0, chi0=None):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(nbose)
    if nbmax > 1:
        sysinf = utils.ModeCombination(nbmax, nhilbmax)(sysinf)

    H = multiset_SOP(N, N)
    for i in range(N):
        j = (i + 1) % N
        H[i, j] += J
        H[j, i] += J
    for i in range(N):
        for j in range(N):
            H[i, i] += w0 * sOP("n", j)
        H[i, i] += g * (sOP("adag", i) + sOP("a", i))

    dims = sysinf.mode_dimensions()
    chi_init = chi if chi0 is None else chi0
    if ansatz == "mps":
        topo = ntreeBuilder.mps_tree(dims, chi_init)
        capacity = ntreeBuilder.mps_tree(dims, chi)
    else:
        topo = ntreeBuilder.mlmctdh_tree(dims, degree, chi_init)
        capacity = ntreeBuilder.mlmctdh_tree(dims, degree, chi)

    A = ms_ttn(N, topo, capacity, dtype=np.complex128, backend=backend)
    coeff = np.zeros(N, dtype=np.float64)
    coeff[N // 2] = 1
    A.set_state(coeff, [[0 for _ in range(sysinf.nmodes())] for _ in range(N)])
    h = ms_sop_operator(H, A, sysinf)
    mel = matrix_element(A)
    return A, h, (lambda: np.real(mel(A.slice(N // 2))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", choices=["sbm_tdvp", "sbm_dmrg", "holstein_tdvp"])
    p.add_argument("--backend", default="blas", choices=["blas", "cuda"])
    p.add_argument("--ansatz", default="ttn", choices=["ttn", "mps"])
    p.add_argument("--degree", type=int, default=2)
    p.add_argument("--N", type=int, default=32)
    p.add_argument("--chi", type=int, default=32)
    p.add_argument("--nbose", type=int, default=8)
    p.add_argument("--nbmax", type=int, default=None,
                   help="modes combined per leaf (default: 1 for sbm, 2 for holstein)")
    p.add_argument("--krylov_dim", type=int, default=12)
    p.add_argument("--adaptive", action="store_true",
                   help="subspace-expansion tdvp: start at --chi0 and grow towards --chi")
    p.add_argument("--chi0", type=int, default=4)
    p.add_argument("--spawning_threshold", type=float, default=1e-6)
    p.add_argument("--unoccupied_threshold", type=float, default=1e-4)
    p.add_argument("--subspace_krylov_dim", type=int, default=6)
    p.add_argument("--subspace_neigs", type=int, default=2)
    p.add_argument("--dt", type=float, default=0.025)
    p.add_argument("--nsteps", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--csv", type=str, default=None)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()

    if args.backend == "cuda" and not _cuda_env().is_initialised():
        _cuda_env().init(0)

    builder = build_holstein if args.case == "holstein_tdvp" else build_sbm
    if args.nbmax is None:
        args.nbmax = 2 if args.case == "holstein_tdvp" else 1
    if args.adaptive and args.case == "sbm_dmrg":
        p.error("--adaptive is only supported for the tdvp cases")
    (A, h, observe), t_setup = _timed(
        lambda: builder(args.N, args.chi, args.nbose, args.ansatz, args.degree, args.backend,
                        nbmax=args.nbmax, chi0=args.chi0 if args.adaptive else None),
        args.backend,
    )

    if args.case == "sbm_dmrg":
        sweep = dmrg(A, h, krylov_dim=args.krylov_dim)
        observe = sweep.E
    else:
        if args.adaptive:
            sweep = tdvp(A, h, krylov_dim=args.krylov_dim, expansion="subspace",
                         subspace_krylov_dim=args.subspace_krylov_dim,
                         subspace_neigs=args.subspace_neigs)
            sweep.spawning_threshold = args.spawning_threshold
            sweep.unoccupied_threshold = args.unoccupied_threshold
            sweep.minimum_unoccupied = 0
        else:
            sweep = tdvp(A, h, krylov_dim=args.krylov_dim)
        sweep.dt = args.dt
        sweep.coefficient = -1.0j
        sweep.expmv_tol = 1e-10

    times = []
    for i in range(args.warmup + args.nsteps):
        _, ti = _timed(lambda: sweep.step(A, h), args.backend)
        obs = observe()
        print(f"step {i:3d}  {ti:9.4f} s  obs={obs:+.10f}  maxchi={A.maximum_bond_dimension()}",
              flush=True)
        if i >= args.warmup:
            times.append(ti)

    times = np.asarray(times)
    row = dict(
        case=args.case, backend=args.backend, ansatz=args.ansatz, degree=args.degree, N=args.N,
        chi=args.chi, nbose=args.nbose, nbmax=args.nbmax, krylov_dim=args.krylov_dim,
        adaptive=int(args.adaptive), chi0=args.chi0 if args.adaptive else "",
        maxchi=A.maximum_bond_dimension(),
        threads=os.environ.get("OMP_NUM_THREADS", ""), setup_s=f"{t_setup:.4f}",
        step_mean_s=f"{times.mean():.5f}", step_std_s=f"{times.std():.5f}",
        obs=f"{obs:.12f}", tag=args.tag,
    )
    print("RESULT " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    sys.exit(main())
