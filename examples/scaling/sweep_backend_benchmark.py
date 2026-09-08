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

On the cuda backend, the heterogeneous residency policy (see
``pyttn.ttns.algorithms._residency_kwargs``) can be exercised with ``--gpu-threshold``
/ ``--gpu-return-threshold`` (passed straight through to the ``tdvp``/``dmrg`` factory
as ``gpu_threshold=``/``gpu_return_threshold=``), or with the ``--heterogeneous`` convenience
flag, which opts into the planned ``(32768, 16384)`` band (``gpu_only=False``) and may
not be combined with an explicit ``--gpu-threshold``.  These are silently unused on
the blas backend (a single memory space has no such policy).  After the warmup steps
the residency registry's transfer counters are reset; the timed portion then reports
``sweep.residency_stats()`` (cumulative ``bytes_host_to_device``/``bytes_device_to_host``/``n_syncs``) and
``sweep.device_resident_nodes(A)``/``sweep.number_boundary_edges(A)`` as measured after
the last timed step, and adds them (blank on blas) plus ``nnodes`` (the tree's node
count) to the CSV row.

Usage::

    python sweep_backend_benchmark.py sbm_tdvp --backend cuda --N 64 --chi 32 \\
        --nbose 8 --heterogeneous --nsteps 3 --warmup 1 --csv results.csv
    python sweep_backend_benchmark.py holstein_tdvp --backend cuda --N 16 --chi 16 \\
        --nbose 8 --nbmax 2 --gpu-threshold 4096 --gpu-return-threshold 2048
    python sweep_backend_benchmark.py sbm_tdvp --backend blas --N 8 --chi 4 --nbose 4 \\
        --nsteps 1 --warmup 0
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
    is_ms_ttn,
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


def _count_nodes(A):
    """Depth-first node count of the tree ``A`` occupies (``ttn`` or ``ms_ttn``).

    There is no bound ``nnodes()``/``__len__`` on either class that returns this
    (``__len__`` returns ``nmodes()``, the number of primitive modes), so this
    walks the tree the same way ``heterogeneous_golden.node_element_counts`` does.
    """
    is_multiset = is_ms_ttn(A)

    def rec(node):
        n = 1
        data = node.data()
        nmodes = data[0].nmodes() if is_multiset else data.nmodes()
        if not node.is_leaf():
            for c in range(nmodes):
                n += rec(node.child(c))
        return n

    return rec(A.node(0))


def _residency_kwargs(args):
    """Resolve ``--gpu-threshold``/``--gpu-return-threshold``/``--heterogeneous`` into the
    ``tdvp``/``dmrg`` factory's residency kwargs.

    Only meaningful on the cuda backend (the blas backend has no residency
    policy, and passing a nonzero ``gpu_threshold`` there raises by design -
    see ``pyttn.ttns.algorithms._residency_kwargs``), so this returns ``{}``
    on blas regardless of what was requested.
    """
    if args.backend != "cuda":
        return {}
    if args.heterogeneous:
        kwargs = {"gpu_only": False}
    else:
        kwargs = {"gpu_threshold": args.gpu_threshold}
    if args.gpu_return_threshold is not None:
        kwargs["gpu_return_threshold"] = args.gpu_return_threshold
    return kwargs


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
    p.add_argument("--step-csv", type=str, default=None,
                   help="append ONE ROW PER STEP (step index, maxchi, wall time and, on cuda, "
                        "the placement and transfer counters measured over that step) to this "
                        "file. For the adaptive gate, where the rows have to be compared at the "
                        "same point of the maxchi trajectory rather than on their totals.")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--gpu-threshold", type=int, default=0,
                   help="cuda only: heterogeneous residency policy device threshold "
                        "(elements), passed to tdvp()/dmrg() as gpu_threshold=. "
                        "0 (default) disables the policy (pure device). Mutually "
                        "exclusive with --heterogeneous.")
    p.add_argument("--gpu-return-threshold", type=int, default=None,
                   help="cuda only: heterogeneous residency policy host threshold "
                        "(elements), passed as gpu_return_threshold=. Default: "
                        "the C++ default (16384), or the --heterogeneous band's 16384.")
    p.add_argument("--residency-trace", action="store_true",
                   help="cuda only: turn the residency registry's diagnostic trace on for the "
                        "timed steps (it is reset alongside the transfer counters after the "
                        "warmup) and print it to stderr at the end. The trace captures a "
                        "backtrace per transfer, so the step times of a traced run are NOT "
                        "comparable with an untraced one.")
    p.add_argument("--trace-top", type=int, default=25,
                   help="cuda only: how many call sites each --residency-trace histogram prints.")
    p.add_argument("--trace-frames", type=int, default=14,
                   help="cuda only: how many stack frames of each traced call site to print.")
    p.add_argument("--freeze-sets", action="store_true",
                   help="holstein_tdvp only: enable multiset set freezing (tdvp(freeze_sets=True)) "
                        "so that sets carrying negligible weight drop out of the sweep.")
    p.add_argument("--heterogeneous", action="store_true",
                   help="cuda only: convenience for the planned heterogeneous band "
                        "(gpu_only=False, i.e. gpu_threshold=32768, "
                        "gpu_return_threshold=16384 unless --gpu-return-threshold "
                        "overrides it). Errors if combined with an explicit "
                        "--gpu-threshold.")
    p.add_argument("--sweep-threads", type=int, default=1,
                   help="tdvp(num_threads=): workers over the operator sum / set blocks.")
    p.add_argument("--set-var-threads", type=int, default=1,
                   help="tdvp(set_var_num_threads=): workers over the set variable "
                        "(multiset, fixed-chi tdvp only).")
    p.add_argument("--nstreams", type=int, default=1,
                   help="cuda only: streams given to the cuda environment; workers above "
                        "1 only run concurrently on the device when this is > 1.")
    args = p.parse_args()

    if args.heterogeneous and args.gpu_threshold:
        p.error("--heterogeneous and an explicit --gpu-threshold are mutually exclusive "
                 "(--heterogeneous already selects the planned gpu_threshold)")

    if args.backend == "cuda":
        # backend.environment() lazily initialises with ONE stream, so the
        # environment must be created explicitly before anything touches it.
        pyttn.ttnpp.cuda.linalg.backend.initialise(0, args.nstreams)
        nstreams = pyttn.ttnpp.cuda.linalg.backend.nstreams()
        if nstreams != args.nstreams:
            p.error(f"cuda environment has {nstreams} streams, requested {args.nstreams}")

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

    residency_kwargs = dict(_residency_kwargs(args), num_threads=args.sweep_threads)
    if args.set_var_threads > 1:
        if args.adaptive or args.case == "sbm_dmrg":
            p.error("--set-var-threads is only accepted by the fixed-chi tdvp factory")
        residency_kwargs["set_var_num_threads"] = args.set_var_threads
    if args.freeze_sets:
        if args.case != "holstein_tdvp":
            p.error("--freeze-sets applies to the multiset holstein_tdvp case only")
        residency_kwargs = dict(residency_kwargs, freeze_sets=True,
                                freeze_weight_absolute_tolerance=1e-8,
                                freeze_predicted_absolute_tolerance=1e-8,
                                freeze_estimator_actions=1)
    if args.case == "sbm_dmrg":
        sweep = dmrg(A, h, krylov_dim=args.krylov_dim, **residency_kwargs)
        observe = sweep.E
    else:
        if args.adaptive:
            sweep = tdvp(A, h, krylov_dim=args.krylov_dim, expansion="subspace",
                         subspace_krylov_dim=args.subspace_krylov_dim,
                         subspace_neigs=args.subspace_neigs, **residency_kwargs)
            sweep.spawning_threshold = args.spawning_threshold
            sweep.unoccupied_threshold = args.unoccupied_threshold
            sweep.minimum_unoccupied = 0
        else:
            sweep = tdvp(A, h, krylov_dim=args.krylov_dim, **residency_kwargs)
        sweep.dt = args.dt
        sweep.coefficient = -1.0j
        sweep.expmv_tol = 1e-10

    times = []
    step_rows = []
    for i in range(args.warmup + args.nsteps):
        if args.backend == "cuda" and i == args.warmup:
            sweep.reset_residency_stats()
            if args.residency_trace:
                pyttn.ttnpp.cuda.residency_trace_reset()
                pyttn.ttnpp.cuda.residency_trace(True)
        if args.backend == "cuda" and args.step_csv:
            # the counters are cumulative, so a per-step figure is a difference
            before = sweep.residency_stats()
        _, ti = _timed(lambda: sweep.step(A, h), args.backend)
        if args.backend == "cuda" and args.residency_trace and i >= args.warmup:
            # so that the trace can report its counts per step
            pyttn.ttnpp.cuda.residency_trace_mark_step()
        obs = observe()
        maxchi = A.maximum_bond_dimension()
        extra = ""
        if args.step_csv:
            row = dict(tag=args.tag, case=args.case, backend=args.backend,
                       threads=os.environ.get("OMP_NUM_THREADS", ""),
                       gpu_threshold=("" if args.backend != "cuda" else sweep.gpu_threshold),
                       step=i, warmup=int(i < args.warmup), maxchi=maxchi,
                       t_s=f"{ti:.5f}", obs=f"{obs:.12f}")
            if args.backend == "cuda":
                after = sweep.residency_stats()
                row.update(
                    device_nodes=sweep.device_resident_nodes(A),
                    boundary_edges=sweep.number_boundary_edges(A),
                    bytes_host_to_device=after["bytes_host_to_device"] - before["bytes_host_to_device"],
                    bytes_device_to_host=after["bytes_device_to_host"] - before["bytes_device_to_host"],
                    n_syncs=after["n_syncs"] - before["n_syncs"],
                    scratch_crossings=after["scratch_crossings"] - before["scratch_crossings"],
                )
                extra = (f"  device_nodes={row['device_nodes']}"
                         f"  boundary_edges={row['boundary_edges']}"
                         f"  n_syncs={row['n_syncs']}"
                         f"  scratch_crossings={row['scratch_crossings']}")
            else:
                row.update(device_nodes="", boundary_edges="", bytes_host_to_device="", bytes_device_to_host="",
                           n_syncs="", scratch_crossings="")
            step_rows.append(row)
        print(f"step {i:3d}  {ti:9.4f} s  obs={obs:+.10f}  maxchi={maxchi}{extra}",
              flush=True)
        if i >= args.warmup:
            times.append(ti)

    if args.step_csv and step_rows:
        new = not os.path.exists(args.step_csv)
        with open(args.step_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(step_rows[0]))
            if new:
                w.writeheader()
            w.writerows(step_rows)

    if args.backend == "cuda" and args.residency_trace:
        # off before the dump, so that the dump's own registry lock acquisition
        # is not counted into the phase totals it is about to print
        pyttn.ttnpp.cuda.residency_trace(False)
        pyttn.ttnpp.cuda.residency_trace_dump(args.trace_top, args.trace_frames)

    if args.backend == "cuda":
        residency_stats = sweep.residency_stats()
        device_nodes = sweep.device_resident_nodes(A)
        boundary_edges = sweep.number_boundary_edges(A)
        gpu_threshold = sweep.gpu_threshold
        gpu_return_threshold = sweep.gpu_return_threshold
        print(f"residency  gpu_threshold={gpu_threshold}  gpu_return_threshold={gpu_return_threshold}  "
              f"device_nodes={device_nodes}  boundary_edges={boundary_edges}  "
              f"bytes_host_to_device={residency_stats['bytes_host_to_device']}  bytes_device_to_host={residency_stats['bytes_device_to_host']}  "
              f"n_syncs={residency_stats['n_syncs']}  "
              f"scratch_crossings={residency_stats['scratch_crossings']}  "
              f"scoped_fast={residency_stats['scoped_fast']}  "
              f"host_fast={residency_stats['host_fast']}", flush=True)
    else:
        residency_stats = {"bytes_host_to_device": "", "bytes_device_to_host": "", "n_syncs": "", "scratch_crossings": "",
                           "scoped_fast": "", "host_fast": ""}
        device_nodes = ""
        boundary_edges = ""
        gpu_threshold = ""
        gpu_return_threshold = ""

    times = np.asarray(times)
    row = dict(
        case=args.case, backend=args.backend, ansatz=args.ansatz, degree=args.degree, N=args.N,
        chi=args.chi, nbose=args.nbose, nbmax=args.nbmax, krylov_dim=args.krylov_dim,
        adaptive=int(args.adaptive), chi0=args.chi0 if args.adaptive else "",
        maxchi=A.maximum_bond_dimension(), nnodes=_count_nodes(A),
        threads=os.environ.get("OMP_NUM_THREADS", ""), setup_s=f"{t_setup:.4f}",
        step_mean_s=f"{times.mean():.5f}", step_std_s=f"{times.std():.5f}",
        obs=f"{obs:.12f}", tag=args.tag,
        gpu_threshold=gpu_threshold, gpu_return_threshold=gpu_return_threshold,
        device_nodes=device_nodes, boundary_edges=boundary_edges,
        bytes_host_to_device=residency_stats["bytes_host_to_device"], bytes_device_to_host=residency_stats["bytes_device_to_host"],
        n_syncs=residency_stats["n_syncs"],
        scratch_crossings=residency_stats["scratch_crossings"],
        scoped_fast=residency_stats["scoped_fast"],
        host_fast=residency_stats["host_fast"],
        nstreams=(pyttn.ttnpp.cuda.linalg.backend.nstreams() if args.backend == "cuda" else ""),
        sweep_threads=args.sweep_threads, set_var_threads=args.set_var_threads,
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
