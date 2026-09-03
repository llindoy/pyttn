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

"""The sweeping algorithms' heterogeneous residency policy (cuda backend).

``sweeping_algorithm`` places every node of the state before each step: a node
with at least ``gpu_threshold`` elements is asked to live on the device, one
with fewer than ``gpu_return_threshold`` to live on the host, and anything in
between is left where it is.  Everything else - the R/U/S matrices, the Krylov
vectors, the environment blocks - follows the data through the registry's own
rule, so the nodes are the only thing the policy speaks about.

Heterogeneous placement is OPT IN: ``gpu_threshold`` defaults to 0, so an
untouched sweeping algorithm runs entirely on the device.  Every case below that
wants a placement therefore sets the threshold explicitly.

What these tests pin:

* ``gpu_threshold = 0`` is not merely equivalent to the old behaviour, it never
  touches the registry at all (``residency_host_state_count()`` is unmoved by a
  whole run), which is what makes it bit-for-bit the pre-residency path.  The
  golden-data comparison of that claim lives in ``test_hetero_golden.py``.
* Running every node on the host reproduces the pure-device run - energies,
  populations and, for the adaptive cases, the whole ``max_bond`` trajectory.
* A threshold in the middle of the node-size distribution, so that nodes sit on
  both sides at once and cross over as an adaptive run grows them, likewise
  reproduces it, and does genuinely move data (non-zero transfer counters and
  at least one host/device boundary edge along the way).
* A node's preference survives the reallocation an adaptive expansion performs
  on it.  Without that, the first expansion would silently return a host-placed
  node to the device.
* The multi-stream case, where a device to host copy issued on one stream has
  to be ordered after a kernel that ran on another.
"""

import gc
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import max_bond as _ttn_max_bond  # noqa: E402
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hetero_golden import (  # noqa: E402
    _boson_chain,
    _holstein_ring,
    _ms_deterministic_state,
    _seeded_ttn,
    _site_observables,
    _tfim,
    node_element_counts,
)

from pyttn import (  # noqa: E402
    dmrg,
    matrix_element,
    ms_sop_operator,
    ntreeBuilder,
    sop_operator,
    tdvp,
)

#: Bigger than any node this suite builds, so every node is placed on the host.
ALL_HOST = 2**62

#: Agreement demanded between two placements of the same run.  The arithmetic
#: is genuinely different (host LAPACK/BLAS against cuBLAS/cuSOLVER), so this
#: is a numerical-agreement bound, not a bit-identity one; bit identity is only
#: claimed for gpu_threshold = 0, and is checked in test_hetero_golden.py.
TOL = 1e-10

#: The population traces of the ADAPTIVE cases are held to a looser bound.
#: A real-time adaptive run integrates the host/device rounding difference over
#: its steps and feeds the result into the expansion, so the two placements
#: separate slowly even when they make identical expansion decisions: measured
#: at 2.1e-10 for ttn_tdvp_adaptive over the five steps below.  1e-8 is the same
#: bound hetero_golden's own cpu-vs-cuda sanity check uses.  The energy trace and
#: the whole max_bond trajectory are still held to TOL / to equality for every
#: case, which is what would catch a genuinely misplaced operation.
ADAPTIVE_POP_TOL = 1e-8


def _residency_module():
    import pyttn.ttnpp as tp

    return tp.cuda


# ---------------------------------------------------------------------------
# the cases: each builds its own state/Hamiltonian and runs `nstep` steps of a
# sweeping algorithm whose residency policy the caller configures
# ---------------------------------------------------------------------------


def _case_ttn_dmrg(configure=None, nstep=5):
    N, chi = 8, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, "cuda", seed=3)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = dmrg(A, h, krylov_dim=8)
    if configure is not None:
        configure(sweep)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _case_ttn_tdvp_adaptive(configure=None, nstep=5):
    N, dim = 6, 3
    chi0, chi = 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = _seeded_ttn(topo, "cuda", capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "n", [0, N // 2, N - 1])
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    if configure is not None:
        configure(sweep)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _case_ms_ttn_dmrg(configure=None, nstep=5):
    nset, nbose, chi = 3, 3, 4
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda")
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(A, op, krylov_dim=8)
    if configure is not None:
        configure(sweep)
    return _run(A, op, None, sweep, nstep, lambda a: int(a.maximum_bond_dimension()))


def _case_ms_ttn_tdvp_adaptive(configure=None, nstep=5):
    nset, nbose = 3, 3
    chi0, chi = 2, 8
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda", capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = tdvp(A, op, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    if configure is not None:
        configure(sweep)
    return _run(A, op, None, sweep, nstep, lambda a: int(a.maximum_bond_dimension()))


def _run(A, op, obs, sweep, nstep, bond_of):
    """Step the algorithm, recording the trace the comparisons are made on."""
    mel = matrix_element(A, nbuffers=1)
    out = {"energies": [], "populations": [], "max_bond": [], "boundary_edges": [], "device_nodes": []}
    for _ in range(nstep):
        sweep.step(A, op)
        out["energies"].append(complex(mel(op, A)))
        if obs is None:
            out["populations"].append([complex(w) for w in A.set_weights()])
        else:
            out["populations"].append([complex(mel(o, A)) for o in obs])
        out["max_bond"].append(int(bond_of(A)))
        out["boundary_edges"].append(int(sweep.number_boundary_edges(A)))
        out["device_nodes"].append(int(sweep.device_resident_nodes(A)))
    return out


_CASES = {
    "ttn_dmrg": _case_ttn_dmrg,
    "ttn_tdvp_adaptive": _case_ttn_tdvp_adaptive,
    "ms_ttn_dmrg": _case_ms_ttn_dmrg,
    "ms_ttn_tdvp_adaptive": _case_ms_ttn_tdvp_adaptive,
}


def _set_threshold(value, ret=None):
    def configure(sweep):
        sweep.gpu_threshold = value
        if ret is not None:
            sweep.gpu_return_threshold = ret

    return configure


def _assert_traces_agree(a, b, label, pop_tol=TOL):
    ea = np.asarray(a["energies"], dtype=np.complex128)
    eb = np.asarray(b["energies"], dtype=np.complex128)
    assert ea.shape == eb.shape, f"{label}: different numbers of recorded steps"
    dev = float(np.max(np.abs(ea - eb))) if ea.size else 0.0
    assert dev < TOL, f"{label}: max|energy difference| = {dev:.3e} exceeds {TOL:.0e}"

    pa = np.asarray(a["populations"], dtype=np.complex128)
    pb = np.asarray(b["populations"], dtype=np.complex128)
    assert pa.shape == pb.shape, f"{label}: different population shapes"
    dev = float(np.max(np.abs(pa - pb))) if pa.size else 0.0
    assert dev < pop_tol, f"{label}: max|population difference| = {dev:.3e} exceeds {pop_tol:.0e}"

    assert a["max_bond"] == b["max_bond"], f"{label}: max_bond trajectory differs\n{a['max_bond']}\n{b['max_bond']}"


# ---------------------------------------------------------------------------
# 1. the knobs themselves
# ---------------------------------------------------------------------------


@requires_cuda
def test_default_thresholds_and_setter_rules():
    topo = ntreeBuilder.mps_tree([2] * 4, 4)
    A = _seeded_ttn(topo, "cuda", seed=1)
    sysinf, H = _tfim(4)
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=4)

    # the C++ defaults.  Heterogeneous placement is opt in, so a fresh object
    # is device only; the golden data depends on that not having changed
    # silently (test_hetero_golden.py asks for 0 explicitly for that reason)
    assert sweep.gpu_threshold == 0
    assert sweep.gpu_return_threshold == 2**14
    assert sweep.gpu_only()

    # opting in with the documented device threshold gives the documented band,
    # because the return threshold is kept across the off state
    sweep.gpu_threshold = 2**15
    assert not sweep.gpu_only()
    assert sweep.gpu_return_threshold == 2**14

    sweep.gpu_threshold = 0
    assert sweep.gpu_only()
    # turning the policy off must not lose the return threshold
    assert sweep.gpu_return_threshold == 2**14
    sweep.gpu_threshold = 2**15
    assert sweep.gpu_return_threshold == 2**14

    # lowering the device threshold below the return threshold takes the
    # return threshold down with it
    sweep.gpu_threshold = 1024
    assert sweep.gpu_return_threshold == 1024

    # and the return threshold may never be raised above it
    with pytest.raises(Exception):
        sweep.gpu_return_threshold = 4096

    sweep.gpu_return_threshold = 512
    assert sweep.gpu_return_threshold == 512


@requires_cuda
def test_gpu_only_never_touches_the_registry():
    """The gpu_threshold == 0 path is not just numerically equivalent to the
    pre-residency one, it makes no registry call at all: no allocation of this
    run ends up host valid or preferred, so every backend operation keeps its
    device fast path (host_state_count() == 0 is precisely that fast path's
    guard)."""
    cuda = _residency_module()
    # any allocation an earlier test left host preferred has to be released
    # before the baseline is taken, or its later collection would move the
    # count on its own
    gc.collect()
    before = cuda.residency_host_state_count()
    res = _case_ttn_dmrg(configure=_set_threshold(0), nstep=3)
    after = cuda.residency_host_state_count()
    assert after == before, f"gpu_threshold = 0 created host residency state ({before} -> {after})"
    # and the diagnostics agree that nothing left the device
    assert res["boundary_edges"] == [0] * len(res["boundary_edges"])


# ---------------------------------------------------------------------------
# 2. every node on the host vs. every node on the device
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_all_host_matches_pure_cuda(case_name):
    case = _CASES[case_name]
    device = case(configure=_set_threshold(0))
    host = case(configure=_set_threshold(ALL_HOST, ret=ALL_HOST))

    # the placement really did take effect, on every node
    assert host["device_nodes"] == [0] * len(host["device_nodes"]), f"{case_name}: nodes stayed on the device under an all-host threshold"
    assert host["boundary_edges"] == [0] * len(host["boundary_edges"])
    assert device["boundary_edges"] == [0] * len(device["boundary_edges"])

    pop_tol = ADAPTIVE_POP_TOL if "adaptive" in case_name else TOL
    _assert_traces_agree(device, host, f"{case_name} (all host vs pure cuda)", pop_tol=pop_tol)


# ---------------------------------------------------------------------------
# 2b. the shift-invert solve, the placement-sensitive local update
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("threshold", [ALL_HOST, 512])
def test_shift_invert_matches_pure_device(threshold):
    """ShiftInvertDMRG at a solver tolerance the pure-device path meets.

    Every other case here has a local update that applies the effective operator
    a fixed number of times, so it only notices a placement that changes an
    ANSWER.  The shift-invert update instead runs a BiCGSTAB(l) solve on the
    deliberately nearly singular (H_eff + shift), and an iterative solve needs
    more than correct answers: it needs the operator to be a FUNCTION of its
    argument, i.e. the same arithmetic every time it is applied.  A placement
    that oscillates gives it two arithmetics that differ by an ulp, which is
    enough to put the achievable residual an order of magnitude up - and once
    the requested tolerance is below that, the solve runs to its iteration cap,
    returns a non-finite iterate, and the engine discards it, leaving the sweep
    making no progress at all.

    Measured, before the fix: at ``linear_solver_tol = 1e-8`` a host placement
    returned exactly 4.0 (= 1 - shift, i.e. every local inverse acting as the
    identity) instead of the interior eigenvalue, while the pure-device path
    converged; the two placements' floors sat one decade apart (host placement
    good to 1e-7, device to 1e-8).  Both mixed and all-host thresholds are
    covered here because both were affected.
    """
    from pyttn import ShiftInvertDMRG, ttn

    N, chi, shift = 8, 32, -3.0
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    sysinf, H = _tfim(N)
    w = np.linalg.eigvalsh(np.array(H.todense(sysinf)))
    exact = w[np.argmin(np.abs(w + shift))]

    def run(thr):
        # both runs are on the cuda backend, so the state is drawn there
        # directly rather than through _seeded_ttn (which exists to make a
        # cpu/gpu pair start from identical content); this is the construction
        # the shift-invert suite itself uses, and the one from which 25 sweeps
        # reach the interior eigenvalue
        A = ttn(topo, dtype=np.complex128, backend="cuda")
        A.set_seed(1)
        A.random()
        A.normalise()
        h = sop_operator(H, A, sysinf)
        sweep = ShiftInvertDMRG(A, h, krylov_dim=10)
        sweep.shift = shift
        # one decade above the floor every STABLE placement reaches; below it
        # (1e-9) the device path stalls too, on its own account - see
        # test_shift_invert_dmrg.test_shift_invert_survives_an_unachievable_solver_tolerance
        sweep.linear_solver_tol = 1e-8
        sweep.linear_solver_max_iter = 2000
        sweep.gpu_threshold = thr
        if thr:
            sweep.gpu_return_threshold = thr
        for _ in range(25):
            sweep(A, h)
        return complex(sweep.E())

    device = run(0)
    placed = run(threshold)

    assert np.isfinite(placed.real) and np.isfinite(placed.imag), f"threshold {threshold}: shift-invert returned {placed}"
    assert abs(device.real - exact) < 1e-8, f"the device reference did not converge: {device} vs {exact}"
    assert abs(placed.real - exact) < 1e-8, f"threshold {threshold}: converged to {placed}, exact is {exact}"
    assert abs(placed - device) < TOL, f"threshold {threshold}: {placed} and pure-device {device} disagree"


# ---------------------------------------------------------------------------
# 3. a threshold in the middle of the node size distribution
# ---------------------------------------------------------------------------


@requires_cuda
def test_mixed_threshold_matches_pure_cuda():
    # the node sizes of the adaptive ttn case, measured on a throwaway state
    # built exactly like the one the run will use
    N, dim, chi0, chi = 6, 3, 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    # measured on a BLAS state of the same topology: the element counts are a
    # property of the shapes, and node_element_counts() walks the tree with
    # node()/child(), which drops a state's orthogonality-centre flag - not
    # something to do to a state a run is about to use
    probe = _seeded_ttn(topo, "blas", capacity=capacity, seed=5)
    sizes = sorted(node_element_counts(probe))
    del probe

    # the smallest size strictly above the smallest node, so the smallest nodes
    # start on the host and everything else on the device; the run is adaptive,
    # so nodes grow across the threshold as it goes
    threshold = int(min(n for n in sizes if n > sizes[0]))
    assert sizes[0] < threshold <= sizes[-1], f"the case's nodes do not straddle {threshold}: {sizes}"

    cuda = _residency_module()
    device = _case_ttn_tdvp_adaptive(configure=_set_threshold(0))
    cuda.residency_reset_stats()
    mixed = _case_ttn_tdvp_adaptive(configure=_set_threshold(threshold, ret=max(1, threshold // 2)))
    stats = cuda.residency_stats()

    _assert_traces_agree(device, mixed, f"mixed threshold {threshold} vs pure cuda", pop_tol=ADAPTIVE_POP_TOL)

    assert stats["bytes_h2d"] > 0, "a mixed placement moved nothing to the device"
    assert stats["bytes_d2h"] > 0, "a mixed placement moved nothing to the host"
    # both sides were populated at once, at least once - which is what a
    # non-zero boundary edge count means - and neither side was ever empty
    assert max(mixed["boundary_edges"]) > 0, "a mixed placement produced no host/device boundary"
    assert max(mixed["device_nodes"]) > 0, "a mixed placement left no node on the device"
    assert min(mixed["device_nodes"]) < len(sizes), "a mixed placement left no node on the host"
    print(f"mixed threshold {threshold}: h2d={stats['bytes_h2d']} d2h={stats['bytes_d2h']} "
          f"syncs={stats['n_syncs']} device_nodes={mixed['device_nodes']} boundary_edges={mixed['boundary_edges']}")


# ---------------------------------------------------------------------------
# 4. a preference must survive the reallocation an expansion performs
# ---------------------------------------------------------------------------


@requires_cuda
def test_expansion_preserves_node_preference():
    """An adaptive step grows a node by reallocating its buffer, and the
    registry keys residency on the ALLOCATION - so without the preference being
    carried across the reallocation, the first expansion would silently return
    a host-placed node to the device."""
    N, dim, chi0, chi = 6, 3, 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = _seeded_ttn(topo, "cuda", capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    sweep.gpu_threshold = ALL_HOST
    sweep.gpu_return_threshold = ALL_HOST

    # counted on a throwaway blas state of the same topology (see above)
    nnodes = len(node_element_counts(_seeded_ttn(topo, "blas", capacity=capacity, seed=5)))
    bond0 = _ttn_max_bond(A)
    grown = False
    for _ in range(6):
        sweep.step(A, h)
        if _ttn_max_bond(A) > bond0:
            grown = True
        # every node is still asked for on the host, straight after the step
        # that reallocated some of them - a lost preference reads as "none"
        prefs = [sweep.node_preference(A, i) for i in range(nnodes)]
        assert set(prefs) == {"host"}, f"preference lost after an expansion: {prefs}"
        assert sweep.device_resident_nodes(A) == 0

    assert grown, "the adaptive run never expanded a bond, so nothing was reallocated"


# ---------------------------------------------------------------------------
# 5. several streams
# ---------------------------------------------------------------------------


_STREAM_SCRIPT = textwrap.dedent(
    '''
    import json, os, sys
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    nstreams = int(sys.argv[1])
    testdir = sys.argv[2]

    import pyttn.ttnpp as tp
    # before anything allocates on the device.  Importing pyttn may already have
    # brought the environment up with a single stream, so tear it down first.
    try:
        tp.cuda.linalg.backend.destroy()
    except Exception:
        pass
    tp.cuda.linalg.backend.initialise(0, nstreams)
    assert tp.cuda.linalg.backend.nstreams() == nstreams

    sys.path.insert(0, os.path.dirname(testdir))
    sys.path.insert(0, testdir)
    from hetero_golden import _seeded_ttn, _tfim, _site_observables
    from pyttn import matrix_element, ntreeBuilder, sop_operator, tdvp

    N, chi = 8, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, "cuda", seed=17)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = tdvp(A, h, krylov_dim=8)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    sweep.gpu_threshold = 2**62
    sweep.gpu_return_threshold = 2**62
    mel = matrix_element(A, nbuffers=1)

    out = {"energies": [], "populations": []}
    for _ in range(5):
        sweep.step(A, h)
        e = complex(mel(h, A))
        out["energies"].append([e.real, e.imag])
        pops = [complex(mel(o, A)) for o in obs]
        out["populations"].append([[p.real, p.imag] for p in pops])
    print("RESULT " + json.dumps(out))
    '''
)


def _run_streams(nstreams):
    testdir = str(Path(__file__).resolve().parent)
    proc = subprocess.run(
        [sys.executable, "-c", _STREAM_SCRIPT, str(nstreams), testdir],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, f"nstreams={nstreams} run failed:\n{proc.stdout}\n{proc.stderr}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, f"nstreams={nstreams} run produced no result:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(line[-1][len("RESULT ") :])


@requires_cuda
def test_multiple_streams_match_single_stream():
    """With more than one stream a device to host copy is not ordered after a
    kernel that ran on a different one; the registry inserts an event wait for
    exactly that case.  An all-host run pages every node out on every step, so
    it is the run that would see stale bytes if the ordering were missing."""
    one = _run_streams(1)
    four = _run_streams(4)

    for key in ("energies", "populations"):
        a = np.asarray(one[key], dtype=np.float64)
        b = np.asarray(four[key], dtype=np.float64)
        assert a.shape == b.shape, f"{key}: different shapes between 1 and 4 streams"
        dev = float(np.max(np.abs(a - b))) if a.size else 0.0
        assert dev < TOL, f"{key}: max|1 stream - 4 streams| = {dev:.3e} exceeds {TOL:.0e}"
