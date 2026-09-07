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

"""Benchmark: what the cuTENSOR plan cache buys (design doc, Phase P).

This is a **benchmark, not a test** - it takes minutes, needs an A100, and has
no pass/fail assertion, so the filename deliberately does not begin with
``test_`` and pytest never collects it.  Run it directly::

    python tests/pyttn/linalg/bench_plan_cache.py --micro --sweep

The numbers it produces are recorded in ``docs/design/tensor_contraction_redesign.md``
under "Performance"; re-run it after any change to the cuda contraction lowering
or to the plan cache itself.

Two independent measurements
----------------------------

``--micro`` isolates the cost of *building* a plan from the cost of *running*
one, per contraction shape, using the opt-in ``pyttn._linalg_selftest`` module
(configure with ``PYTTN_BUILD_SELFTEST=1``).  Each ``tensordot_check`` call
copies its operands to the device, contracts, and copies the result back; that
host/device traffic is identical whether or not the plan was already cached, so

    miss cost  =  t(first call after clear_plan_cache)  -  t(warm call)

isolates plan construction exactly, with the transfers cancelling.  That is the
one quantity here measured without modelling; treat it as the primary number.
Execution is estimated by subtracting a measured *transfer floor* (an identity
permutation of one operand: one copy each way over the bus) from the warm call,
and ``breakeven_reuses`` is the miss cost over that estimate.  The estimate is
only meaningful where it comes out comfortably positive - at the large shapes
the floor and the contraction cost the same order and the subtraction is noise,
which is why those rows report no break-even.

``--sweep`` measures the same question where it actually matters: a
subspace-expansion adaptive DMRG run, whose growth phase presents a new shape
to the cache on almost every expansion.  The run is repeated at plan-cache
capacities 4096 (the process default), 64 and 1 (1 = only one plan is ever
resident, i.e. effectively uncached), and then at the default capacity under
three non-zero ``set_plan_workspace_limit`` values - the knob D2 would turn on -
to see whether cuTENSOR picks faster kernels when it is allowed workspace.
Because the workspace limit is part of the cache key, the cache is cleared
whenever it changes.  A raised limit can make cuTENSOR ask for more scratch
than the mean-field buffer reserve holds, which trips an assertion inside the
sweep; that is recorded as a ``failed`` row rather than aborting the study.

Note that the FIRST setting measured in a process pays the one-off device and
BLAS initialisation, so its total is not comparable with the later ones; use
``--warm 1`` (the default) and compare settings, not the first row.

Both modes restore the process defaults (capacity 4096, workspace limit 0)
before returning.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

#: The process defaults the cuda_environment starts with, restored on exit.
DEFAULT_PLAN_CAPACITY = 4096
DEFAULT_WORKSPACE_LIMIT = 0

#: Mode dimensions and bond dimensions of the production rank-3 shapes: every
#: cuda mean-field / two-site contraction is a pair of (npre, d, npost) node
#: unfoldings contracted over their outer pair.
DIMS = (2, 4, 32, 64)
CHIS = (16, 64, 128)
DTYPES = ("float64", "complex128")


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
def cuda_module():
    """The ``pyttn.ttnpp.cuda`` namespace carrying D4's plan-cache knobs."""
    import pyttn

    cuda = getattr(pyttn.ttnpp, "cuda", None)
    if cuda is None or not hasattr(cuda, "plan_cache_stats"):
        raise SystemExit(
            "this pyttn build has no cuTENSOR plan-cache bindings "
            "(needs a cuda build at D4 or later)")
    return cuda


def selftest_module():
    """The opt-in ``pyttn._linalg_selftest`` module, or a clear error."""
    try:
        import pyttn._linalg_selftest as st
    except ImportError as exc:  # pragma: no cover - configuration error
        raise SystemExit(
            "pyttn._linalg_selftest is not built; reconfigure with "
            f"PYTTN_BUILD_SELFTEST=1 ({exc})")
    if not st.cuda_device_available():
        raise SystemExit("no cuda device available")
    return st


def stats_delta(before, after):
    return {k: int(after.get(k, 0)) - int(before.get(k, 0))
            for k in ("hits", "misses", "evictions")}


def sync():
    """Drain the cuda stream, so a wall-clock interval means what it says."""
    import pyttn

    env = pyttn.ttnpp.cuda.linalg.backend.environment()
    if env.is_initialised():
        env.stream_synchronise()


# ---------------------------------------------------------------------------
# (a) microbenchmark: plan creation vs plan execution, per shape
# ---------------------------------------------------------------------------
def _timed_min(fn, reps):
    """Minimum wall time of ``reps`` synchronised calls."""
    best = float("inf")
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        best = min(best, time.perf_counter() - t0)
    return best


def _cold_call(st, fn):
    """Time one call with an empty plan cache; returns (seconds, stat delta)."""
    st.clear_cutensor_plan_cache()
    before = st.cutensor_plan_cache_stats()
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    dt = time.perf_counter() - t0
    return dt, stats_delta(before, st.cutensor_plan_cache_stats())


def _random(shape, dtype, rng):
    x = rng.standard_normal(shape)
    if dtype == "complex128":
        x = x + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(x.astype(dtype))


def micro(args):
    """Per-shape miss cost, hit cost and break-even reuse count."""
    st = selftest_module()
    rng = np.random.default_rng(20260905)
    rows = []

    for dtype in args.dtypes:
        for d in args.dims:
            for chi in args.chis:
                # The production mean-field shape: two (npre, d, npost)
                # unfoldings contracted over their outer index pair.
                a = _random((chi, d, chi), dtype, rng)
                b = _random((chi, d, chi), dtype, rng)

                # The harness copies its operands to the device and the result
                # back on every call, and that traffic dominates the wall time
                # at these sizes.  It cancels out of the cold-minus-warm miss
                # cost, but it has to be subtracted before a warm call says
                # anything about execution, so measure it: an IDENTITY
                # permutation of one operand is one host-to-device and one
                # device-to-host transfer of the same buffer.
                def floor(a=a):
                    return st.transpose_check(a, [0, 1, 2], "cuda")

                floor()
                t_floor = _timed_min(floor, args.reps)

                def contract(a=a, b=b):
                    return st.tensordot_check(a, b, [0, 2], [0, 2],
                                              False, False, "cuda")

                contract()  # warm the cache and any lazy device init
                t_warm = _timed_min(contract, args.reps)
                t_cold, delta = _cold_call(st, contract)
                rows.append(_row("contract", dtype, d, chi, [chi, d, chi],
                                 t_cold, t_warm, delta, floor=t_floor))

                # The permutation path, which the adaptive growth machinery
                # drives far more often than the contraction path does.
                order = [1, 0, 2]

                def permute(a=a, order=order):
                    return st.transpose_check(a, order, "cuda")

                permute()
                p_warm = _timed_min(permute, args.reps)
                p_cold, p_delta = _cold_call(st, permute)
                rows.append(_row("transpose", dtype, d, chi, [chi, d, chi],
                                 p_cold, p_warm, p_delta, order=order,
                                 floor=t_floor))

    st.clear_cutensor_plan_cache()
    return rows


def _row(kind, dtype, d, chi, shape, t_cold, t_warm, delta, order=None, floor=None):
    """One microbenchmark row.

    ``exec_est_ms`` is the warm call with the measured transfer floor removed -
    an estimate of what the contraction (or permutation) itself costs on the
    device - and ``breakeven_reuses`` is the miss cost divided by it: how many
    times a plan has to be reused before building it has paid for itself.
    """
    miss = t_cold - t_warm
    exec_est = (t_warm - floor) if floor is not None else None
    row = dict(kind=kind, dtype=dtype, d=d, chi=chi, shape=shape,
               t_cold_ms=1e3 * t_cold, t_warm_ms=1e3 * t_warm,
               t_floor_ms=1e3 * floor if floor is not None else None,
               exec_est_ms=1e3 * exec_est if exec_est is not None else None,
               miss_cost_ms=1e3 * miss,
               plans_per_call=delta["misses"],
               hits_per_call=delta["hits"],
               breakeven_reuses=(miss / exec_est)
               if (exec_est is not None and exec_est > 0) else None,
               breakeven_reuses_lower=(miss / t_warm) if t_warm > 0 else None)
    if order is not None:
        row["order"] = order
    print("PLANJSON " + json.dumps(row), flush=True)
    return row


# ---------------------------------------------------------------------------
# (b) sweep level: an adaptive DMRG run at several cache capacities
# ---------------------------------------------------------------------------
def _adaptive_case(N=16, dim=4, chi0=4, chi=128, seed=3, spawning_threshold=1e-6):
    """A subspace-expansion adaptive DMRG on a bosonic mlmctdh tree.

    The same displaced-oscillator boson chain the golden-data cases use, on a
    balanced degree-2 tree, started well below its capacity so that the growth
    phase presents the plan cache with a stream of new shapes.  N = 16 rather
    than the golden cases' 8: at N = 8 this chain's ground state saturates at
    a bond dimension of 16 after the very first sweep, so there is no growth
    phase left to measure.
    """
    from pyttn import (
        SOP, boson_mode, dmrg, ntreeBuilder, sOP, sop_operator,
        system_modes, ttn,
    )

    dims = [dim] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, chi)

    ref = ttn(topo, dtype=np.complex128)
    ref.set_seed(seed)
    ref.random()
    ref.normalise()

    def paths(node, path):
        out = [list(path)]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out.extend(paths(node.child(c), path + [c]))
        return out

    all_paths = paths(ref.node(0), [])
    mats = {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in all_paths}
    A = ttn(topo, capacity, dtype=np.complex128, backend="cuda")
    for p in all_paths:
        A.at(p).set_matrix(mats[tuple(p)])

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(dim)
    H = SOP(N)
    for i in range(N):
        H += 1.0 * sOP("n", i)
        H += -0.7 * (sOP("adag", i) + sOP("a", i))
    for i in range(N - 1):
        H += -0.4 * (sOP("adag", i) * sOP("a", i + 1)
                     + sOP("a", i) * sOP("adag", i + 1))
    h = sop_operator(H, A, sysinf)

    sweep = dmrg(A, h, krylov_dim=8, expansion="subspace",
                 subspace_krylov_dim=6, subspace_neigs=4)
    sweep.spawning_threshold = spawning_threshold
    sweep.minimum_unoccupied = 0
    sweep.gpu_threshold = 0
    return A, h, sweep


def _one_sweep_run(cuda, nsweep, N=16):
    """One complete adaptive run; per-sweep seconds and per-sweep cache deltas."""
    A, h, sweep = _adaptive_case(N=N)
    sync()
    times, deltas, bonds = [], [], []
    before = cuda.plan_cache_stats()
    for _ in range(nsweep):
        sync()
        t0 = time.perf_counter()
        sweep(A, h)
        sync()
        times.append(time.perf_counter() - t0)
        now = cuda.plan_cache_stats()
        deltas.append(stats_delta(before, now))
        before = now
        bonds.append(int(A.maximum_bond_dimension()))
    del sweep, h, A
    return times, deltas, bonds


def sweeps(args):
    """The adaptive run at each cache capacity, and at a raised workspace limit."""
    cuda = cuda_module()
    rows = []

    MiB = 1024 * 1024
    settings = [("capacity=4096 (default)", 4096, 0),
                ("capacity=64", 64, 0),
                ("capacity=1 (uncached)", 1, 0),
                ("capacity=4096, workspace=1MiB", 4096, 1 * MiB),
                ("capacity=4096, workspace=16MiB", 4096, 16 * MiB),
                ("capacity=4096, workspace=256MiB", 4096, 256 * MiB)]

    try:
        for label, capacity, workspace in settings:
            cuda.set_plan_cache_capacity(capacity)
            cuda.set_plan_workspace_limit(workspace)
            # The workspace limit is part of the cache key, so an existing
            # entry built under the old limit would be handed straight back.
            cuda.clear_plan_cache()

            try:
                for _ in range(args.warm):
                    _one_sweep_run(cuda, args.nsweep, args.sweep_n)
                runs = [_one_sweep_run(cuda, args.nsweep, args.sweep_n)
                        for _ in range(args.reps_sweep)]
            except RuntimeError as exc:
                # A raised workspace limit lets cuTENSOR ask for scratch that
                # the mean-field buffer reserve (sized under limit 0) does not
                # have; that is a result, not a harness failure.
                row = dict(setting=label, capacity=capacity,
                           workspace=workspace, N=args.sweep_n,
                           failed=str(exc).strip()[:400])
                print("PLANSWEEP " + json.dumps(row), flush=True)
                rows.append(row)
                continue

            per_sweep = list(zip(*[r[0] for r in runs]))
            row = dict(setting=label, capacity=capacity, workspace=workspace,
                       N=args.sweep_n,
                       min_s=[min(c) for c in per_sweep],
                       max_s=[max(c) for c in per_sweep],
                       noise=[max(c) / min(c) for c in per_sweep],
                       total_min_s=min(sum(r[0]) for r in runs),
                       plan_deltas=runs[-1][1], bonds=runs[-1][2])
            print("PLANSWEEP " + json.dumps(row), flush=True)
            rows.append(row)
    finally:
        cuda.set_plan_cache_capacity(DEFAULT_PLAN_CAPACITY)
        cuda.set_plan_workspace_limit(DEFAULT_WORKSPACE_LIMIT)
        cuda.clear_plan_cache()
    return rows


# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--micro", action="store_true",
                   help="Run the per-shape plan-creation vs plan-execution benchmark.")
    p.add_argument("--sweep", action="store_true",
                   help="Run the adaptive DMRG sweep at several cache capacities.")
    p.add_argument("--dims", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(DIMS), help="Mode dimensions for --micro.")
    p.add_argument("--chis", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(CHIS), help="Bond dimensions for --micro.")
    p.add_argument("--dtypes", type=lambda s: s.split(","), default=list(DTYPES),
                   help="Scalar types for --micro.")
    p.add_argument("--reps", type=int, default=20,
                   help="Warm repetitions timed per shape in --micro.")
    p.add_argument("--nsweep", type=int, default=8,
                   help="Adaptive sweeps per run in --sweep.")
    p.add_argument("--sweep-n", dest="sweep_n", type=int, default=16,
                   help="Number of boson modes in the --sweep case.")
    p.add_argument("--reps-sweep", dest="reps_sweep", type=int, default=3,
                   help="Recorded runs per cache setting in --sweep.")
    p.add_argument("--warm", type=int, default=1,
                   help="Discarded runs per cache setting in --sweep.")
    p.add_argument("--json", dest="json_out", default=None,
                   help="Write the collected rows to this path as JSON.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not (args.micro or args.sweep):
        args.micro = args.sweep = True

    out = {}
    if args.micro:
        out["micro"] = micro(args)
    if args.sweep:
        out["sweeps"] = sweeps(args)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
