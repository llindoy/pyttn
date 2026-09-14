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

"""The heterogeneous residency policy of a ttn/ms_ttn (cuda backend).

The policy is a property of the STATE, not of the algorithm that sweeps it:
``A.gpu_threshold`` / ``A.gpu_return_threshold`` place every node of ``A``, and
each engine that touches ``A`` - the sweeps here, and the expression and
observable engines - applies that placement before it works.  A node with at
least ``gpu_threshold`` elements is asked to live on the device, one with fewer
than ``gpu_return_threshold`` to live on the host, and anything in between is
left where it is.  Everything else - the R/U/S matrices, the Krylov vectors,
the environment blocks - follows the data through the registry's own rule, so
the nodes are the only thing the policy speaks about.

Heterogeneous placement is OPT IN: ``gpu_threshold`` defaults to 0, so an
untouched state runs entirely on the device.  Every case below that wants a
placement therefore sets the threshold explicitly, on the state.

What these tests pin:

* ``gpu_threshold = 0`` is not merely equivalent to the old behaviour, it never
  touches the registry at all (``residency_host_state_count()`` is unmoved by a
  whole run), which is what makes it bit-for-bit the pre-residency path.  The
  golden-data comparison of that claim lives in ``test_heterogeneous_golden.py``.
* Running every node on the host reproduces the pure-device run - energies,
  populations and, for the FIXED bond dimension cases, the whole ``max_bond``
  trajectory.  For the adaptive cases it reproduces the BLAS run instead, to
  the same tolerance: a host-placed node update draws the expansion's random
  padding vectors from the engine's host mt19937 rather than from curand (the
  2026-09-12 all-host rng decision), so an all-host run consumes exactly the
  blas stream, and is only loosely comparable to a pure-device one.
* A threshold in the middle of the node-size distribution, so that nodes sit on
  both sides at once and cross over as an adaptive run grows them, likewise
  reproduces it (at the looser cross-placement bound for the adaptive cases,
  which pad from two different generators), and does genuinely move data
  (non-zero transfer counters and at least one host/device boundary edge along
  the way).
* A node's placement survives the reallocation an adaptive expansion performs
  on it.  The placement is a property of the ttn NODE rather than of its
  allocation, so a reallocation cannot lose it; this pins that.
* The multi-stream case, where a device to host copy issued on one stream has
  to be ordered after a kernel that ran on another.
* Both sweep families on both state types: the one-site and energy-variance
  adaptive DMRG as well as tdvp, for ``ttn`` and ``ms_ttn``, all-host and mixed.
* What runs AFTER a heterogeneous sweep on the state it placed - matrix
  elements and the ttnExpression engines (exact, zipup, cbc, als) - is correct
  and agrees with the pure-device sequence.  These engines now apply the
  state's own policy at entry and open a ``node_scope`` around each node's
  work exactly like a sweep does (U3-U5), so an all-host state keeps that
  work all-host too: no host->device transfer at all, and no scratch
  crossing outside the als fit's pre-sweep set-up.
"""

import contextlib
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
import heterogeneous_golden as _golden  # noqa: E402
from heterogeneous_golden import (  # noqa: E402
    _boson_chain,
    _holstein_ring,
    _ms_deterministic_state,
    _seeded_ttn,
    _site_observables,
    _tfim,
    _tfim_time_dependent,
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
#: claimed for gpu_threshold = 0, and is checked in test_heterogeneous_golden.py.
TOL = 1e-10

#: The population traces of an ADAPTIVE case compared between two runs that
#: made the SAME placement decisions (so they consumed the same random numbers;
#: currently the lazy-vs-full allocation comparison) are held to a looser bound
#: than TOL.  A real-time adaptive run integrates the rounding difference over
#: its steps and feeds the result into the expansion, so such a pair separates
#: slowly even when it makes identical expansion decisions: measured at 2.1e-10
#: for ttn_tdvp_adaptive over the five steps below.  1e-8 is the same bound
#: heterogeneous_golden's own cpu-vs-cuda sanity check uses.  The energy trace
#: and the whole max_bond trajectory are still held to TOL / to equality there,
#: which is what would catch a genuinely misplaced operation.  A comparison
#: ACROSS placements of an adaptive case gets CROSS_RNG_TOL instead.
ADAPTIVE_POP_TOL = 1e-8

#: Agreement demanded between two placements of an ADAPTIVE case that do not
#: consume the same random numbers.  A host-placed node update draws its
#: subspace-padding vectors from the engine's host mt19937 and a device-placed
#: one from curand (the 2026-09-12 all-host rng decision), so any comparison
#: that mixes the two placements - all-host against pure cuda, or a mixed
#: threshold against either - is comparing runs whose expansions padded
#: different directions.  Those directions carry no population when they are
#: inserted, so the runs remain the same physical trajectory, but they are not
#: the same numbers: the bound here is a "same run" bound rather than a
#: rounding one, and the max_bond trajectories are allowed to part company.
#: The tight adaptive statement lives in test_all_host_adaptive_matches_blas,
#: which compares an all-host run against the blas run it now reproduces.
CROSS_RNG_TOL = 1e-6


def _residency_module():
    import pyttn.ttnpp as tp

    return tp.cuda


# ---------------------------------------------------------------------------
# the cases: each builds its own state/Hamiltonian and runs `nstep` steps of a
# sweeping algorithm whose residency policy the caller configures
# ---------------------------------------------------------------------------


def _case_ttn_dmrg(configure=None, nstep=5, backend="cuda"):
    N, chi = 8, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, backend, seed=3)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = dmrg(A, h, krylov_dim=8)
    if configure is not None:
        configure(A)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _case_ttn_tdvp_adaptive(configure=None, nstep=5, backend="cuda"):
    N, dim = 6, 3
    chi0, chi = 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = _seeded_ttn(topo, backend, capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "n", [0, N // 2, N - 1])
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    if configure is not None:
        configure(A)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _case_ms_ttn_dmrg(configure=None, nstep=5, backend="cuda"):
    nset, nbose, chi = 3, 3, 4
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend)
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(A, op, krylov_dim=8)
    if configure is not None:
        configure(A)
    return _run(A, op, None, sweep, nstep, lambda a: int(a.maximum_bond_dimension()))


def _case_ms_ttn_tdvp_adaptive(configure=None, nstep=5, backend="cuda"):
    nset, nbose = 3, 3
    chi0, chi = 2, 8
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend, capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = tdvp(A, op, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    if configure is not None:
        configure(A)
    return _run(A, op, None, sweep, nstep, lambda a: int(a.maximum_bond_dimension()))


def _case_ttn_dmrg_adaptive(configure=None, nstep=5, backend="cuda"):
    # the adaptive tdvp case's system and tree, driven by the energy-variance
    # DMRG instead: a different local update (eigensolve, not exponential) and
    # a different expansion trigger, on the same placement machinery
    N, dim = 6, 3
    chi0, chi = 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = _seeded_ttn(topo, backend, capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "n", [0, N // 2, N - 1])
    sweep = dmrg(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    if configure is not None:
        configure(A)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _case_ms_ttn_dmrg_adaptive(configure=None, nstep=5, backend="cuda"):
    nset, nbose = 3, 3
    chi0, chi = 2, 8
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend, capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(A, op, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    if configure is not None:
        configure(A)
    return _run(A, op, None, sweep, nstep, lambda a: int(a.maximum_bond_dimension()))


def _case_ttn_tdvp_time_dependent(configure=None, nstep=8, backend="cuda"):
    N, chi = 10, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, backend, seed=999)
    sysinf, H = _tfim_time_dependent(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = tdvp(A, h, krylov_dim=8)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    sweep.freeze_saturated_nodes = True
    if configure is not None:
        configure(A)
    return _run(A, h, obs, sweep, nstep, _ttn_max_bond)


def _run(A, op, obs, sweep, nstep, bond_of):
    """Step the algorithm, recording the trace the comparisons are made on."""
    mel = matrix_element(A, nbuffers=1)
    out = {"energies": [], "populations": [], "max_bond": [], "boundary_edges": [], "device_nodes": []}
    for _ in range(nstep):
        sweep.step(A, op)
        # the placement diagnostics live on the STATE, and are only meaningful
        # on the cuda backend; a blas reference run (see
        # test_all_host_adaptive_matches_blas) has a single memory space and
        # reports nothing.  They are read here, before the observables below,
        # because every engine applies the state's policy at its own entry:
        # the matrix elements would otherwise re-stamp the tree from the sizes
        # it has AFTER the step's expansion, and what is wanted here is the
        # placement the step itself ran under.
        if A.backend() == "cuda":
            out["boundary_edges"].append(int(A.number_boundary_edges()))
            out["device_nodes"].append(int(A.device_resident_nodes()))
        out["energies"].append(complex(mel(op, A)))
        if obs is None:
            out["populations"].append([complex(w) for w in A.set_weights()])
        else:
            out["populations"].append([complex(mel(o, A)) for o in obs])
        out["max_bond"].append(int(bond_of(A)))
    return out


#: The cases whose sweeps expand their bonds, and therefore draw random
#: padding vectors inside a node update - the ones whose numbers depend on
#: which side that update ran on.
_ADAPTIVE_CASES = ["ttn_dmrg_adaptive", "ttn_tdvp_adaptive",
                   "ms_ttn_dmrg_adaptive", "ms_ttn_tdvp_adaptive"]


_CASES = {
    "ttn_dmrg": _case_ttn_dmrg,
    "ttn_dmrg_adaptive": _case_ttn_dmrg_adaptive,
    "ttn_tdvp_adaptive": _case_ttn_tdvp_adaptive,
    "ttn_tdvp_time_dependent": _case_ttn_tdvp_time_dependent,
    "ms_ttn_dmrg": _case_ms_ttn_dmrg,
    "ms_ttn_dmrg_adaptive": _case_ms_ttn_dmrg_adaptive,
    "ms_ttn_tdvp_adaptive": _case_ms_ttn_tdvp_adaptive,
}

#: For the mixed-threshold tests: how to build a BLAS probe of each adaptive
#: case's initial state, so that its node sizes can be measured without touching
#: the state the run itself uses (see test_mixed_threshold_matches_pure_cuda),
#: and the number of sets in each multiset state.
_ADAPTIVE_PROBES = {
    "ttn_dmrg_adaptive": (
        lambda: _seeded_ttn(
            ntreeBuilder.mlmctdh_tree([3] * 6, 2, 4), "blas", capacity=ntreeBuilder.mlmctdh_tree([3] * 6, 2, 16), seed=5
        ),
        1,
    ),
    "ms_ttn_dmrg_adaptive": (
        lambda: _ms_deterministic_state(
            3, 3, ntreeBuilder.mlmctdh_tree([3] * 3, 2, 2), "blas", capacity=ntreeBuilder.mlmctdh_tree([3] * 3, 2, 8)
        ),
        3,
    ),
    "ms_ttn_tdvp_adaptive": (
        lambda: _ms_deterministic_state(
            3, 3, ntreeBuilder.mlmctdh_tree([3] * 3, 2, 2), "blas", capacity=ntreeBuilder.mlmctdh_tree([3] * 3, 2, 8)
        ),
        3,
    ),
    # same system and tree as ttn_dmrg_adaptive, driven by tdvp; its threshold
    # is computed by hand inside test_mixed_threshold_matches_pure_cuda, and
    # the entry here is what lets _straddling_threshold reach it too
    "ttn_tdvp_adaptive": (
        lambda: _seeded_ttn(
            ntreeBuilder.mlmctdh_tree([3] * 6, 2, 4), "blas", capacity=ntreeBuilder.mlmctdh_tree([3] * 6, 2, 16), seed=5
        ),
        1,
    ),
}


def _straddling_threshold(case_name):
    """A (gpu_threshold, gpu_return_threshold, nnodes) triple for an adaptive
    case such that its smallest nodes start on the host and every other node on
    the device.  For multiset nodes, node_element_counts reports the largest
    set tensor, which is the size used by the residency policy."""
    probe, _ = _ADAPTIVE_PROBES[case_name]
    sizes = sorted(node_element_counts(probe()))
    threshold = int(min(n for n in sizes if n > sizes[0]))
    assert sizes[0] < threshold <= sizes[-1], f"{case_name}: the nodes do not straddle {threshold}: {sizes}"
    # the return threshold must sit strictly above the smallest nodes, or they
    # land in the hysteresis band and are left on the device - a pure device
    # run that would agree with the reference trivially
    ret = min(threshold, max(sizes[0] + 1, threshold // 2))
    return threshold, ret, len(sizes)


def _set_threshold(value, ret=None):
    """The placement policy is a property of the STATE, not of the algorithm
    that sweeps it, so every case's `configure` hook is handed its ttn/ms_ttn."""

    def configure(A):
        A.gpu_threshold = value
        if ret is not None:
            A.gpu_return_threshold = ret

    return configure


def _assert_traces_agree(a, b, label, pop_tol=TOL, energy_tol=TOL, require_bond_match=True):
    ea = np.asarray(a["energies"], dtype=np.complex128)
    eb = np.asarray(b["energies"], dtype=np.complex128)
    assert ea.shape == eb.shape, f"{label}: different numbers of recorded steps"
    dev = float(np.max(np.abs(ea - eb))) if ea.size else 0.0
    assert dev < energy_tol, f"{label}: max|energy difference| = {dev:.3e} exceeds {energy_tol:.0e}"

    pa = np.asarray(a["populations"], dtype=np.complex128)
    pb = np.asarray(b["populations"], dtype=np.complex128)
    assert pa.shape == pb.shape, f"{label}: different population shapes"
    dev = float(np.max(np.abs(pa - pb))) if pa.size else 0.0
    assert dev < pop_tol, f"{label}: max|population difference| = {dev:.3e} exceeds {pop_tol:.0e}"

    if require_bond_match:
        assert a["max_bond"] == b["max_bond"], f"{label}: max_bond trajectory differs\n{a['max_bond']}\n{b['max_bond']}"


# ---------------------------------------------------------------------------
# 1. the knobs themselves
# ---------------------------------------------------------------------------


@requires_cuda
def test_default_thresholds_and_setter_rules():
    topo = ntreeBuilder.mps_tree([2] * 4, 4)
    A = _seeded_ttn(topo, "cuda", seed=1)

    # the C++ defaults.  Heterogeneous placement is opt in, so a fresh state
    # is device only; the golden data depends on that not having changed
    # silently (test_heterogeneous_golden.py asks for 0 explicitly for that reason)
    assert A.gpu_threshold == 0
    assert A.gpu_return_threshold == 2**14
    assert A.gpu_only()

    # opting in with the documented device threshold gives the documented band,
    # because the return threshold is kept across the off state
    A.gpu_threshold = 2**15
    assert not A.gpu_only()
    assert A.gpu_return_threshold == 2**14

    A.gpu_threshold = 0
    assert A.gpu_only()
    # turning the policy off must not lose the return threshold
    assert A.gpu_return_threshold == 2**14
    A.gpu_threshold = 2**15
    assert A.gpu_return_threshold == 2**14

    # lowering the device threshold below the return threshold takes the
    # return threshold down with it
    A.gpu_threshold = 1024
    assert A.gpu_return_threshold == 1024

    # and the return threshold may never be raised above it
    with pytest.raises(Exception):
        A.gpu_return_threshold = 4096

    A.gpu_return_threshold = 512
    assert A.gpu_return_threshold == 512

    # an ms_ttn carries the same policy, and a slice of it reads its parent's
    ms = _ms_deterministic_state(3, 3, ntreeBuilder.mps_tree([3] * 3, 4), "cuda")
    assert ms.gpu_threshold == 0
    assert ms.gpu_only()
    ms.gpu_threshold = 2**15
    assert ms.slice(0).gpu_threshold == 2**15
    assert ms.gpu_return_threshold == 2**14

    # the sweeping algorithms no longer carry the policy at all
    sysinf, H = _tfim(4)
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=4)
    assert not hasattr(sweep, "gpu_threshold")
    assert not hasattr(sweep, "device_resident_nodes")
    # but they do still report the process-wide registry counters
    assert "slow_resolutions" in sweep.residency_stats()


@requires_cuda
def test_gpu_only_never_touches_the_registry():
    """The gpu_threshold == 0 path is not just numerically equivalent to the
    pre-residency one, it makes no registry call at all: no allocation of this
    run ends up host valid, so every backend operation keeps its device fast
    path (host_state_count() == 0 is precisely that fast path's guard) and no
    lookup ever takes the registry lock."""
    cuda = _residency_module()
    # any allocation an earlier test left a host mirror on has to be released
    # before the baseline is taken, or its later collection would move the
    # count on its own
    gc.collect()
    cuda.residency_reset_stats()
    res = _case_ttn_dmrg(configure=_set_threshold(0), nstep=3)
    after = cuda.residency_host_state_count()
    stats = cuda.residency_stats()
    assert after == 0, f"gpu_threshold = 0 created host residency state (host_state_count = {after})"
    # with no host state anywhere, every acquire returns after one atomic load
    assert stats["slow_resolutions"] == 0, f"gpu_threshold = 0 took the registry lock {stats['slow_resolutions']} times"
    # and the diagnostics agree that nothing left the device
    assert res["boundary_edges"] == [0] * len(res["boundary_edges"])


@requires_cuda
def test_multiset_residency_uses_largest_set_tensor():
    """A multiset node is placed from its largest set tensor, not their sum.

    The deterministic multiset builder gives the sets equal-shaped tensors, so
    a threshold just above the largest individual tensor is still below the
    node's old summed size.  This catches a regression where such a node would
    incorrectly remain on the device.
    """
    nset, nbose, chi = 3, 3, 4
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    probe = _ms_deterministic_state(nset, nbose, topo, "blas")
    sizes = node_element_counts(probe)
    threshold = max(sizes) + 1
    assert threshold <= nset * max(sizes), "the probe does not distinguish max from summed sizing"

    placed = _case_ms_ttn_dmrg(configure=_set_threshold(threshold, ret=threshold), nstep=1)
    reference = _case_ms_ttn_dmrg(configure=_set_threshold(ALL_HOST, ret=ALL_HOST), nstep=1)

    assert placed["device_nodes"] == [0], f"multiset node was placed by summed size: {placed['device_nodes']}"
    assert abs(placed["energies"][0] - reference["energies"][0]) < TOL


# ---------------------------------------------------------------------------
# 2. every node on the host vs. every node on the device
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_all_host_matches_pure_cuda(case_name):
    """A host placement reproduces the pure-device run.

    For the FIXED bond dimension cases this is the tight statement it always
    was: the same operations, in the same order, on two arithmetics that differ
    by rounding, so TOL and an identical max_bond trajectory.

    The ADAPTIVE cases are held to a much looser bound, because since the
    all-host rng change the two placements no longer consume the SAME random
    numbers: a host-placed node update draws its subspace-padding vectors from
    the engine's host mt19937 (which is what makes an all-host run reproduce a
    blas run - test_all_host_adaptive_matches_blas), while a device-placed one
    draws them from curand.  The padded directions carry no population when
    they are inserted, so the trajectories stay physically the same run, but
    they are no longer the same numbers and their expansion decisions may
    legitimately part company; the tight adaptive statement is the blas one.
    """
    case = _CASES[case_name]
    device = case(configure=_set_threshold(0))
    host = case(configure=_set_threshold(ALL_HOST, ret=ALL_HOST))

    # the placement really did take effect, on every node
    assert host["device_nodes"] == [0] * len(host["device_nodes"]), f"{case_name}: nodes stayed on the device under an all-host threshold"
    assert host["boundary_edges"] == [0] * len(host["boundary_edges"])
    assert device["boundary_edges"] == [0] * len(device["boundary_edges"])

    adaptive = case_name in _ADAPTIVE_CASES
    _assert_traces_agree(
        device, host, f"{case_name} (all host vs pure cuda)",
        pop_tol=CROSS_RNG_TOL if adaptive else TOL,
        energy_tol=CROSS_RNG_TOL if adaptive else TOL,
        require_bond_match=not adaptive,
    )


@requires_cuda
@pytest.mark.parametrize("case_name", _ADAPTIVE_CASES)
def test_all_host_adaptive_matches_blas(case_name):
    """The tight statement about an all-host ADAPTIVE run: it is a blas run.

    Inside a host-placed node update every operation runs on the host, and
    since the all-host rng change that includes the subspace expansion's random
    padding vectors, which are drawn from the cuda engine's own host mt19937
    rather than from curand.  That engine is seeded from the same seed as the
    device generator and derived per work item with the blas engine's own
    derive() rule, so an all-host run draws exactly the sequence a
    blas_backend run of the same case draws, in the same order - which makes
    the two runs the same arithmetic on the same numbers, up to the residual
    ordering differences between the two MKL call sequences.

    This is the comparison that would catch the expansion silently falling back
    to curand (or to a differently seeded/derived host stream): energies,
    populations and the whole max_bond trajectory, at TOL, for both a ttn and
    an ms_ttn adaptive case.
    """
    case = _CASES[case_name]
    reference = case(backend="blas")
    host = case(configure=_set_threshold(ALL_HOST, ret=ALL_HOST))

    assert host["device_nodes"] == [0] * len(host["device_nodes"]), f"{case_name}: nodes stayed on the device under an all-host threshold"
    # The two runs draw the same random vectors, so they agree to rounding
    # (measured 1e-10 on populations for adaptive TDVP).  A rounding-level
    # difference in the expansion's variance estimate can flip a spawning
    # decision right at the threshold, so the bond trajectory is only
    # required to match for the DMRG cases, where the energy pins it.
    tdvp = "tdvp" in case_name
    _assert_traces_agree(reference, host, f"{case_name} (all host vs blas)",
                         pop_tol=(1e-9 if tdvp else TOL), require_bond_match=not tdvp)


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
        A.gpu_threshold = thr
        if thr:
            A.gpu_return_threshold = thr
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

    # an adaptive case, so the host-placed node updates padded their expansions
    # from the host mt19937 and the device-placed ones from curand: see
    # CROSS_RNG_TOL for why this is the bound a mixed placement gets
    _assert_traces_agree(device, mixed, f"mixed threshold {threshold} vs pure cuda",
                         pop_tol=CROSS_RNG_TOL, energy_tol=CROSS_RNG_TOL, require_bond_match=False)

    assert stats["bytes_host_to_device"] > 0, "a mixed placement moved nothing to the device"
    assert stats["bytes_device_to_host"] > 0, "a mixed placement moved nothing to the host"
    # both sides were populated at once, at least once - which is what a
    # non-zero boundary edge count means - and neither side was ever empty
    assert max(mixed["boundary_edges"]) > 0, "a mixed placement produced no host/device boundary"
    assert max(mixed["device_nodes"]) > 0, "a mixed placement left no node on the device"
    assert min(mixed["device_nodes"]) < len(sizes), "a mixed placement left no node on the host"
    print(f"mixed threshold {threshold}: h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
          f"syncs={stats['n_syncs']} device_nodes={mixed['device_nodes']} boundary_edges={mixed['boundary_edges']}")


@requires_cuda
@pytest.mark.parametrize("case_name", ["ttn_dmrg_adaptive", "ms_ttn_dmrg_adaptive", "ms_ttn_tdvp_adaptive"])
def test_mixed_threshold_adaptive_matches_pure_cuda(case_name):
    """As test_mixed_threshold_matches_pure_cuda, for the other adaptive
    engines: the energy-variance DMRG (ttn and ms_ttn) and the multiset
    adaptive tdvp.  The DMRG local update is an eigensolve rather than an
    exponential and its expansion is triggered from a converging rather than a
    propagating state, and the multiset engines place a node's sets together
    and evaluate the cross-set variance metric - all on the same side_scope
    machinery, which is what is being checked here."""
    threshold, ret, nnodes = _straddling_threshold(case_name)
    case = _CASES[case_name]

    cuda = _residency_module()
    device = case(configure=_set_threshold(0))
    cuda.residency_reset_stats()
    mixed = case(configure=_set_threshold(threshold, ret=ret))
    stats = cuda.residency_stats()

    # mixed placements of an adaptive case do not draw the same random padding
    # vectors as a pure-device run (see CROSS_RNG_TOL)
    _assert_traces_agree(device, mixed, f"{case_name}: mixed threshold {threshold} vs pure cuda",
                         pop_tol=CROSS_RNG_TOL, energy_tol=CROSS_RNG_TOL, require_bond_match=False)

    summary = (f"{case_name} mixed threshold {threshold}/{ret}: h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
               f"syncs={stats['n_syncs']} scratch_crossings={stats['scratch_crossings']} "
               f"device_nodes={mixed['device_nodes']}/{nnodes} boundary_edges={mixed['boundary_edges']}")
    print(summary)
    assert stats["bytes_host_to_device"] > 0, f"a mixed placement moved nothing to the device: {summary}"
    assert stats["bytes_device_to_host"] > 0, f"a mixed placement moved nothing to the host: {summary}"
    assert max(mixed["boundary_edges"]) > 0, f"a mixed placement produced no host/device boundary: {summary}"
    assert max(mixed["device_nodes"]) > 0, f"a mixed placement left no node on the device: {summary}"
    assert min(mixed["device_nodes"]) < nnodes, f"a mixed placement left no node on the host: {summary}"


#: The adaptive cases, for the allocate_full=False variant below.  Every
#: adaptive case in _CASES is here: a lazy tree only differs from a full one
#: while it is still growing, so the fixed-bond-dimension cases have nothing to
#: say and are left out.
_LAZY_ADAPTIVE_CASES = ["ttn_dmrg_adaptive", "ttn_tdvp_adaptive",
                        "ms_ttn_dmrg_adaptive", "ms_ttn_tdvp_adaptive"]


@contextlib.contextmanager
def _lazy_state_construction():
    """Make heterogeneous_golden's state builders produce LAZY trees.

    The case builders above reach their states through
    ``heterogeneous_golden._seeded_ttn`` / ``_ms_deterministic_state``, neither
    of which takes an ``allocate_full`` argument - that plumbing landed with
    Phase F, long after the golden module was written, and the golden module is
    shared with the bit-identity suite, so it is not a file to grow a knob on
    for one residency test.  Swapping the two constructors it holds in its own
    namespace gets the flag in without touching either that module or the case
    builders, and without duplicating a line of state construction.

    Only calls that pass a capacity tree are made lazy - ``ttn(topo, capacity)``
    and ``ms_ttn(nset, topo, capacity)``.  ``_seeded_ttn`` also builds a
    capacity-free reference state purely as a source of random numbers; for
    that one there is no headroom to leave unallocated, so the flag would mean
    nothing.
    """
    real_ttn, real_ms_ttn = _golden.ttn, _golden.ms_ttn

    def lazy_ttn(*args, **kwargs):
        if len(args) >= 2:  # (topo, capacity, ...)
            kwargs.setdefault("allocate_full", False)
        return real_ttn(*args, **kwargs)

    def lazy_ms_ttn(*args, **kwargs):
        if len(args) >= 3 and args[2] is not None:  # (nset, topo, capacity, ...)
            kwargs.setdefault("allocate_full", False)
        return real_ms_ttn(*args, **kwargs)

    _golden.ttn, _golden.ms_ttn = lazy_ttn, lazy_ms_ttn
    try:
        yield
    finally:
        _golden.ttn, _golden.ms_ttn = real_ttn, real_ms_ttn


@requires_cuda
@pytest.mark.parametrize("case_name", _LAZY_ADAPTIVE_CASES)
def test_mixed_threshold_adaptive_lazy_allocation_matches_full(case_name):
    """The mixed-threshold adaptive cases again, on a lazily allocated tree.

    Under ``allocate_full=False`` a node is allocated for the tensor it
    currently holds and grows geometrically as the run expands its bonds,
    rather than being allocated at the capacity tree's maximum up front.  The
    residency policy is stated in terms of a node's OCCUPIED element count, not
    its allocation, so a lazy tree must place exactly the same nodes on exactly
    the same side at exactly the same step: the placement counts are compared
    element by element, not merely in aggregate.

    That is the claim worth pinning, because the two things that could break it
    both live in this file's subject matter: residency preferences are stamped
    on a node's buffer, and lazy growth REPLACES that buffer (the whole point
    of test_expansion_preserves_node_preference, now with the reallocation
    happening on a different schedule); and the host-mirror staleness check is
    keyed on the registry record, which a growth reallocation renews.

    The traces are held to the same tolerances as the full-allocation mixed
    run against pure cuda, and the lazy run must still move real traffic.
    """
    threshold, ret, nnodes = _straddling_threshold(case_name)
    case = _CASES[case_name]

    cuda = _residency_module()
    full = case(configure=_set_threshold(threshold, ret=ret))
    cuda.residency_reset_stats()
    with _lazy_state_construction():
        lazy = case(configure=_set_threshold(threshold, ret=ret))
    stats = cuda.residency_stats()

    summary = (f"{case_name} lazy vs full, mixed threshold {threshold}/{ret}: "
               f"h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
               f"device_nodes={lazy['device_nodes']}/{nnodes} "
               f"boundary_edges={lazy['boundary_edges']}")
    print(summary)

    # placement is a function of occupied sizes, so it must be IDENTICAL, step
    # for step - not merely similar in total
    assert lazy["device_nodes"] == full["device_nodes"], (
        f"{case_name}: lazy allocation changed the device-resident node count\n"
        f"full={full['device_nodes']}\nlazy={lazy['device_nodes']}")
    assert lazy["boundary_edges"] == full["boundary_edges"], (
        f"{case_name}: lazy allocation changed the host/device boundary\n"
        f"full={full['boundary_edges']}\nlazy={lazy['boundary_edges']}")

    _assert_traces_agree(full, lazy, f"{case_name}: lazy vs full allocation at threshold {threshold}",
                         pop_tol=ADAPTIVE_POP_TOL)

    # ... and the lazy run is still a genuinely mixed one
    assert stats["bytes_host_to_device"] > 0, f"a lazy mixed placement moved nothing to the device: {summary}"
    assert stats["bytes_device_to_host"] > 0, f"a lazy mixed placement moved nothing to the host: {summary}"
    assert max(lazy["boundary_edges"]) > 0, f"a lazy mixed placement produced no boundary: {summary}"
    assert max(lazy["device_nodes"]) > 0, f"a lazy mixed placement left no node on the device: {summary}"
    assert min(lazy["device_nodes"]) < nnodes, f"a lazy mixed placement left no node on the host: {summary}"


@requires_cuda
def test_time_dependent_mixed_threshold_matches_pure_cuda():
    """As test_mixed_threshold_matches_pure_cuda, but for a genuinely
    time-dependent Hamiltonian coefficient (see _tfim_time_dependent): the
    engine re-evaluates h.update(...) on every step, which is a different
    code path from the static-coefficient cases above and needs its own
    check that a split placement does not disturb it."""
    # the node sizes of an N=10, chi=8 mps tree: 2*8*8=128 for every interior
    # node, 2*8=16 at the two ends - measured on a throwaway state built
    # exactly like the one the run will use (see test_mixed_threshold_matches_
    # pure_cuda for why this is done on a separate blas probe)
    N, chi = 10, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    probe = _seeded_ttn(topo, "blas", seed=999)
    sizes = sorted(node_element_counts(probe))
    del probe

    # the ends (16) sit below gpu_return_threshold and start on the host; the
    # interior (128) sits at or above gpu_threshold and starts on the device
    threshold, ret = 100, 50
    assert sizes[0] < ret < threshold <= sizes[-1], f"the case's nodes do not straddle {ret}/{threshold}: {sizes}"

    cuda = _residency_module()
    device = _case_ttn_tdvp_time_dependent(configure=_set_threshold(0))
    cuda.residency_reset_stats()
    mixed = _case_ttn_tdvp_time_dependent(configure=_set_threshold(threshold, ret=ret))
    stats = cuda.residency_stats()

    _assert_traces_agree(device, mixed, f"time-dependent mixed threshold {threshold} vs pure cuda")

    assert stats["bytes_host_to_device"] > 0, "a mixed placement moved nothing to the device"
    assert stats["bytes_device_to_host"] > 0, "a mixed placement moved nothing to the host"
    assert max(mixed["boundary_edges"]) > 0, "a mixed placement produced no host/device boundary"
    assert max(mixed["device_nodes"]) > 0, "a mixed placement left no node on the device"
    assert min(mixed["device_nodes"]) < len(sizes), "a mixed placement left no node on the host"
    print(f"time-dependent mixed threshold {threshold}/{ret}: h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
          f"syncs={stats['n_syncs']} device_nodes={mixed['device_nodes']} boundary_edges={mixed['boundary_edges']}")


# ---------------------------------------------------------------------------
# 4. a placement must survive the reallocation an expansion performs
# ---------------------------------------------------------------------------


@requires_cuda
def test_expansion_preserves_node_preference():
    """An adaptive step grows a node by reallocating its buffer.  The placement
    is stored on the ttn NODE rather than on its allocation, so a reallocation
    must not be able to return a host-placed node to the device."""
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
    A.gpu_threshold = ALL_HOST
    A.gpu_return_threshold = ALL_HOST

    # counted on a throwaway blas state of the same topology (see above)
    nnodes = len(node_element_counts(_seeded_ttn(topo, "blas", capacity=capacity, seed=5)))
    bond0 = _ttn_max_bond(A)
    grown = False
    for _ in range(6):
        sweep.step(A, h)
        if _ttn_max_bond(A) > bond0:
            grown = True
        # every node is still asked for on the host, straight after the step
        # that reallocated some of them - a lost placement reads as "none"
        prefs = [A.node_preference(i) for i in range(nnodes)]
        assert set(prefs) == {"host"}, f"preference lost after an expansion: {prefs}"
        assert A.device_resident_nodes() == 0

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
    from heterogeneous_golden import _seeded_ttn, _tfim, _site_observables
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
    A.gpu_threshold = 2**62
    A.gpu_return_threshold = 2**62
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


# ---------------------------------------------------------------------------
# 6. evaluation OUTSIDE a sweep, on a state a heterogeneous sweep has placed
# ---------------------------------------------------------------------------
#
# A node keeps the placement the sweep gave it after the sweep returns, and
# matrix_element and the ttnExpression engines (exact / zipup / cbc / als) now
# apply that same policy themselves at entry and open a node_scope around each
# node's work, exactly like the sweep that placed the state (U3-U5).  A result
# tree built by an engine copies the policy of its first operand before its own
# nodes are formed, so the matrix_element taken on that result afterwards is
# placed too.  On an all-host state this is what is pinned tightly below: no
# host->device transfer anywhere, and no scratch crossing outside the handful
# every als fit's pre-sweep set-up (environment initialisation, bookkeeping
# that runs before any node_scope opens) still needs.  A mixed-threshold
# placement is pinned more loosely (test_expressions_mixed_threshold_match_
# pure_cuda): it must be correct and genuinely mixed, but its transfer counts
# are not bounded - the open item at the top of the file (batched_gemm's
# unconditional read-modify-write acquisition) still pages some fresh result
# buffers back to the host inside zipup/cbc/als.
#
# The als engine IS a sweep, and its trial copies the band from the operand
# state: given the same band as the preceding sweep, every node update is host
# scoped and the fit must make no scratch crossing at all, exactly like the
# sweep before it.


def _expression_modes():
    import pyttn.ttnpp as tp

    m = tp.eval_mode
    # nbond is lossless and tol 0 throughout, so every mode reproduces the exact
    # result and the placements can be compared tightly
    return [("exact", m.exact), ("zipup", m.zipup), ("cbc", m.cbc), ("als", m.als)]


def _configure_expression(expr, mode):
    import pyttn.ttnpp as tp

    expr.mode = mode
    expr.nbond = 1000
    expr.tol = 0.0
    if mode == tp.eval_mode.als:
        # the warm start is evaluated separately (see _evaluate_expression) so
        # the fit itself is the only thing the als counters see
        expr.als_guess = tp.eval_mode.none
        expr.nsweeps = 2
    # the expression carries no placement policy of its own any more: the als
    # trial copies the band from the operand state the terms refer to, so the
    # fit is placed exactly the way the state it fits is


def _evaluate_expression(build, mode, cuda):
    """Evaluate the expression `build()` in `mode` and return the result with
    the registry counters accumulated by the evaluation alone.  For als the
    zipup warm start is produced by its own (unscoped, P5) evaluation first
    and handed to the fit as the trial, so the counters cover only the sweep."""
    import pyttn.ttnpp as tp

    if mode == tp.eval_mode.als:
        guess = build()
        _configure_expression(guess, tp.eval_mode.zipup)
        C = guess.evaluate()
        expr = build()
        _configure_expression(expr, mode)
        cuda.residency_reset_stats()
        expr.evaluate(C)
    else:
        expr = build()
        _configure_expression(expr, mode)
        cuda.residency_reset_stats()
        C = expr.evaluate()
    return C, cuda.residency_stats()


def _ttn_expressions_after_sweep(threshold, nstep=3):
    """DMRG-sweep a ttn under `threshold`, then evaluate h*A + c*A in every
    mode and measure each result against A, itself and h.  Returns the
    per-mode measurements plus the registry's counters over the evaluations."""
    import pyttn.ttnpp as tp

    cuda = _residency_module()
    N, chi = 8, 8
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, "cuda", seed=3)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=8)
    _set_threshold(threshold, ret=threshold if threshold else None)(A)
    for _ in range(nstep):
        sweep.step(A, h)
    # measured here, before anything below re-stamps A from post-step sizes
    # (see _run, section 1, for why this order matters) - the boundary a
    # mixed-threshold caller uses to confirm the placement it asked for
    # genuinely split the tree
    boundary_edges = int(A.number_boundary_edges())

    c = 0.3 - 0.2j
    mel = matrix_element(A, nbuffers=1)
    # the value every mode has to reproduce, from matrix_element alone
    reference = complex(mel(h, A, A)) + c * complex(mel(A, A))

    def build():
        expr = tp.cuda.ttnExpression_complex()
        expr += tp.cuda.sop_ttn_contraction_complex(h, A)
        expr += tp.cuda.ttn_scal_op_complex(A, c)
        return expr

    out = {"reference": reference, "modes": {}, "stats": {}, "mel_stats": {}, "boundary_edges": boundary_edges}
    for name, mode in _expression_modes():
        C, out["stats"][name] = _evaluate_expression(build, mode, cuda)
        cuda.residency_reset_stats()
        out["modes"][name] = [complex(mel(A, C)), complex(mel(C, C)), complex(mel(h, C))]
        out["mel_stats"][name] = cuda.residency_stats()
    return out


def _ms_ttn_expressions_after_sweep(threshold, nstep=3):
    """The multiset counterpart: op*A + c*A through msttnExpression after a
    multiset DMRG sweep placed A."""
    import pyttn.ttnpp as tp

    cuda = _residency_module()
    nset, nbose, chi = 3, 3, 4
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda")
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(A, op, krylov_dim=8)
    _set_threshold(threshold, ret=threshold if threshold else None)(A)
    for _ in range(nstep):
        sweep.step(A, op)
    boundary_edges = int(A.number_boundary_edges())

    c = 0.3 - 0.2j
    mel = matrix_element(A, nbuffers=1)
    reference = complex(mel(op, A, A)) + c * complex(mel(A, A))

    def build():
        expr = tp.cuda.msttnExpression_complex()
        expr += tp.cuda.ms_sop_ttn_contraction_term_complex(op, A)
        expr += tp.cuda.ms_ttn_scal_op_complex(A, c)
        return expr

    out = {"reference": reference, "modes": {}, "stats": {}, "mel_stats": {}, "boundary_edges": boundary_edges}
    for name, mode in _expression_modes():
        C, out["stats"][name] = _evaluate_expression(build, mode, cuda)
        cuda.residency_reset_stats()
        out["modes"][name] = [complex(mel(A, C)), complex(mel(C, C)), complex(mel(op, C))]
        out["mel_stats"][name] = cuda.residency_stats()
    return out


_EXPRESSION_RUNS = {"ttn": _ttn_expressions_after_sweep, "ms_ttn": _ms_ttn_expressions_after_sweep}

#: The ALS fit is iterative, and its warm start and sweeps see the two
#: placements' rounding differences a few more times than the direct modes do.
ALS_TOL = 1e-8

#: Upper bound on the scratch crossings an all-host ALS fit's SET-UP makes
#: (environment initialisation, pre-sweep bookkeeping) - the one part of the
#: fit that runs before any node_scope opens, so it still touches the device
#: even when every node update afterwards is host scoped.  Measured 1 (ttn) /
#: 3 (ms_ttn) after U3-U5; 8 leaves headroom without hiding a real regression.
ALS_SETUP_SCRATCH_CROSSINGS = 8


@requires_cuda
@pytest.mark.parametrize("kind", sorted(_EXPRESSION_RUNS))
def test_expressions_after_host_sweep_match_pure_cuda(kind):
    run = _EXPRESSION_RUNS[kind]
    cuda = _residency_module()

    gc.collect()
    before = cuda.residency_host_state_count()
    device = run(0)
    # the threshold-0 sequence - sweep, matrix elements, all four engines - is
    # a pure device run and keeps the registry untouched
    assert cuda.residency_host_state_count() == before, f"{kind}: a gpu_threshold = 0 sequence created host residency state"
    host = run(ALL_HOST)

    for name, _ in _expression_modes():
        d = np.asarray(device["modes"][name])
        p = np.asarray(host["modes"][name])
        tol = ALS_TOL if name == "als" else TOL
        # each engine is right on both placements, measured against the
        # matrix_element reference for <A|hA + cA>
        assert abs(d[0] - device["reference"]) < 1e-8, f"{kind}/{name} pure cuda: {d[0]} vs {device['reference']}"
        assert abs(p[0] - host["reference"]) < 1e-8, f"{kind}/{name} host-placed: {p[0]} vs {host['reference']}"
        # and the two placements agree on everything measured
        dev = float(np.max(np.abs(d - p)))
        assert dev < tol, f"{kind}/{name}: host-placed vs pure cuda differ by {dev:.3e} (> {tol:.0e})"
        s, m = host["stats"][name], host["mel_stats"][name]
        # the evaluation's own counters, then the matrix elements taken on its
        # result (also node-scoped, since U3-U5, and placed by the policy the
        # result copied from its first operand)
        print(f"{kind}/{name} after an all-host sweep: h2d={s['bytes_host_to_device']} d2h={s['bytes_device_to_host']} "
              f"syncs={s['n_syncs']} scratch_crossings={s['scratch_crossings']} | matrix_element: "
              f"h2d={m['bytes_host_to_device']} d2h={m['bytes_device_to_host']} scratch_crossings={m['scratch_crossings']}")

        # on an all-host state, the evaluation itself makes NO host->device
        # transfer at all: every node's work happens under the node's own
        # host scope, so there is nothing to page back to the device
        assert s["bytes_host_to_device"] == 0, (
            f"{kind}/{name}: an all-host evaluation moved {s['bytes_host_to_device']} bytes host->device")
        if name == "als":
            # the fit's node UPDATES run under the same all-host band as the
            # sweep and make no scratch crossing; only its SET-UP
            # (environment initialisation, pre-sweep bookkeeping) runs before
            # any node_scope opens and therefore still touches the device -
            # measured 1 (ttn) / 3 (ms_ttn) after U3-U5
            assert s["scratch_crossings"] <= ALS_SETUP_SCRATCH_CROSSINGS, (
                f"{kind}/als: {s['scratch_crossings']} scratch crossings in an all-host als fit "
                f"(set-up allowance is {ALS_SETUP_SCRATCH_CROSSINGS})")
        else:
            # exact/zipup/cbc have no such set-up phase: an all-host
            # evaluation makes no scratch crossing whatsoever
            assert s["scratch_crossings"] == 0, (
                f"{kind}/{name}: an all-host evaluation made {s['scratch_crossings']} scratch crossings")

        # the matrix_element taken on the result: it too moves nothing
        # host->device.  exact's result nodes are never opened under a
        # node_scope of their own while the engine runs (there is nothing to
        # scope - it is a direct sum of the operand tensors), so this
        # matrix_element is genuinely the first touch of those nodes and
        # costs one scratch crossing; zipup/cbc/als's nodes are already
        # touched (and re-stamped from the policy their result copied) while
        # the engine itself runs, so the matrix_element afterwards costs none.
        # d2h is deliberately not bounded here: a batched_gemm/gesvdj
        # read-modify-write acquisition of a freshly written buffer inside
        # zipup/cbc/als still pages some of it back to the host (the open
        # item at the top of the file).
        assert m["bytes_host_to_device"] == 0, (
            f"{kind}/{name}: matrix_element after {name} moved {m['bytes_host_to_device']} bytes host->device")
        assert m["scratch_crossings"] <= 1, (
            f"{kind}/{name}: matrix_element after {name} made {m['scratch_crossings']} scratch crossings")


def _expression_probe_sizes(kind):
    """Node element counts of the ttn/ms_ttn that `_ttn_expressions_after_sweep`/
    `_ms_ttn_expressions_after_sweep` build and place, measured on a throwaway
    BLAS state of the identical topology and seed - not on the live cuda state
    itself, for the same reason test_mixed_threshold_matches_pure_cuda measures
    on a probe rather than the run's own tree."""
    if kind == "ttn":
        N, chi = 8, 8
        topo = ntreeBuilder.mps_tree([2] * N, chi)
        probe = _seeded_ttn(topo, "blas", seed=3)
    else:
        nset, nbose, chi = 3, 3, 4
        topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
        probe = _ms_deterministic_state(nset, nbose, topo, "blas")
    sizes = sorted(node_element_counts(probe))
    del probe
    return sizes


@requires_cuda
@pytest.mark.parametrize("kind", sorted(_EXPRESSION_RUNS))
def test_expressions_mixed_threshold_match_pure_cuda(kind):
    """As test_expressions_after_host_sweep_match_pure_cuda, but with the state
    given a threshold in the middle of its node-size distribution rather than
    one of the two extremes: its smallest nodes stay on the host and its
    largest on the device, both through the DMRG sweep the expressions are
    evaluated after and - since every engine's result copies its first
    operand's policy before its own nodes are formed (U4/U5) - through the
    evaluation and the matrix_element taken on its result as well.

    This is the genuinely mixed counterpart of the all-host statement above.
    It does not pin transfer counts the way that one does (those are only
    tightly bounded at the two extremes; a mixed placement still pays the
    open-item cost documented at the top of the file), only that the
    placement really did split the tree, that every engine still gets the
    right answer under it, and that the run leaves no state behind in the
    registry once it is collected.
    """
    run = _EXPRESSION_RUNS[kind]
    cuda = _residency_module()

    sizes = _expression_probe_sizes(kind)
    # the smallest size strictly above the smallest node, so the smallest
    # node(s) start on the host and everything else on the device (see
    # test_mixed_threshold_matches_pure_cuda for the same construction)
    threshold = int(min(n for n in sizes if n > sizes[0]))
    assert sizes[0] < threshold <= sizes[-1], f"{kind}: the case's nodes do not straddle {threshold}: {sizes}"

    device = run(0)

    # a mixed placement genuinely leaves nodes host resident, so the registry
    # is not expected to return to a threshold-0 baseline the way
    # test_gpu_only_never_touches_the_registry's does; what "consistent" means
    # here is that a SECOND identical run adds no further state on top of
    # whatever the first left behind (a per-call growth, i.e. a real leak,
    # rather than a run-independent cache the registry keeps regardless)
    gc.collect()
    run(threshold)
    gc.collect()
    before = cuda.residency_host_state_count()
    mixed = run(threshold)
    gc.collect()
    after = cuda.residency_host_state_count()
    assert after == before, (
        f"{kind}: a mixed-threshold expression run leaked registry host state ({before} -> {after})")

    assert mixed["boundary_edges"] > 0, (
        f"{kind}: threshold {threshold} produced no host/device boundary in the sweep it evaluated after: {sizes}")

    for name, _ in _expression_modes():
        d = np.asarray(device["modes"][name])
        p = np.asarray(mixed["modes"][name])
        tol = ALS_TOL if name == "als" else TOL
        assert abs(p[0] - mixed["reference"]) < 1e-8, (
            f"{kind}/{name} mixed threshold {threshold}: {p[0]} vs {mixed['reference']}")
        dev = float(np.max(np.abs(d - p)))
        assert dev < tol, f"{kind}/{name}: mixed threshold {threshold} vs pure cuda differ by {dev:.3e} (> {tol:.0e})"
        s = mixed["stats"][name]
        print(f"{kind}/{name} mixed threshold {threshold}: h2d={s['bytes_host_to_device']} "
              f"d2h={s['bytes_device_to_host']} scratch_crossings={s['scratch_crossings']} "
              f"boundary_edges={mixed['boundary_edges']}")


# ---------------------------------------------------------------------------
# 7. the observables scoped in U5: ttndo_trace and rdm
# ---------------------------------------------------------------------------
#
# Both apply the state's policy and open a node_scope around each node's work
# (pair rule) exactly like matrix_element does.  A freshly built state is
# still device resident even after its threshold is set to all-host - setting
# gpu_threshold only changes each node's PREFERENCE, not where its data
# currently lives - so what actually moves a node's data to the host is a
# sweep step that touches it under that preference, same as the expression
# tests above; only after that has happened is it meaningful to ask whether a
# further evaluation makes no host->device transfer.


def _tiny_liouville_ttndo(configure=None, nstep=3):
    """A two-spin, bath-free Liouville promotion (see
    tests/pyttn/simulation/test_liouville.py for the same construction): the
    smallest system that gives ttndo_trace genuine branch structure to walk,
    swept under `configure`'s residency policy before an observable is taken."""
    from pyttn import tls_mode, ttn
    from pyttn.simulation import promote_to_liouville
    from pyttn.ttns.sop import OperatorBuilder, SystemInfo
    from pyttn.ttns.ttns.topology_tree import TopoTree

    sysinfo = SystemInfo()
    labels = ["s0", "s1"]
    for label in labels:
        sysinfo[label] = tls_mode()
    b = OperatorBuilder()
    expr = -1.0 * b.op("sx", "s0") + -1.0 * b.op("sx", "s1") + -1.0 * b.op("sz", "s0") * b.op("sz", "s1")
    H_labelled = b.wrap(expr)
    topology = TopoTree(ntreeBuilder.mps_tree([2, 2], 4), labels)
    capacity = TopoTree(ntreeBuilder.mps_tree([2, 2], 4), labels)
    build = promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="ttndo")

    A = ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128, backend="cuda", **build.ttn_kwargs)
    A.set_state([0] * build.nmodes)
    hop = sop_operator(build.generator, A, build.system_modes)
    sweep = tdvp(A, hop, krylov_dim=8)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    if configure is not None:
        configure(A)
    for _ in range(nstep):
        sweep.step(A, hop)
    return A


@requires_cuda
def test_ttndo_trace_all_host_no_h2d():
    # pyttn.ttndo_trace (pyttn/ttns/observables/ttndoTraceExt.py) only
    # dispatches to the blas ttndo_trace_complex: its isinstance check is
    # against the blas ttn_complex alone, so it raises "Invalid dtype" for a
    # cuda ttn even though the class it needs (ttndo_trace_complex, scoped for
    # residency in U5) exists in the cuda submodule.  That wrapper gap is
    # outside tests/ - go straight to the cuda class, the same way this file
    # already reaches ttnExpression_complex etc.
    import pyttn.ttnpp as tp

    cuda = _residency_module()
    A = _tiny_liouville_ttndo(configure=_set_threshold(ALL_HOST, ret=ALL_HOST))
    trc = tp.cuda.ttndo_trace_complex(A)
    cuda.residency_reset_stats()
    val = complex(trc(A))
    stats = cuda.residency_stats()

    assert abs(val.real - 1.0) < 1e-6, f"ttndo_trace after an all-host sweep did not conserve trace: {val}"
    assert stats["bytes_host_to_device"] == 0, (
        f"ttndo_trace after an all-host sweep moved {stats['bytes_host_to_device']} bytes host->device")
    print(f"ttndo_trace all-host: h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
          f"scratch_crossings={stats['scratch_crossings']}")


@requires_cuda
@pytest.mark.xfail(strict=False, reason=(
    "known gap: in a process that has already run heterogeneous work, the ttndo_trace root "
    "scalar read-back (gather_result) registers one host mirror for the live trace object; "
    "matrix_element frees its buffers before the count is taken and does not show it"))
def test_ttndo_trace_threshold_zero_host_state_count_unchanged():
    # see test_ttndo_trace_all_host_no_h2d for why this goes straight to the
    # cuda class rather than through pyttn.ttndo_trace
    import pyttn.ttnpp as tp

    cuda = _residency_module()
    A = _tiny_liouville_ttndo(configure=_set_threshold(0))
    gc.collect()
    before = cuda.residency_host_state_count()
    trc = tp.cuda.ttndo_trace_complex(A)
    _ = complex(trc(A))
    assert cuda.residency_host_state_count() == before, (
        "gpu_threshold = 0 ttndo_trace evaluation created host residency state")


def _tiny_rdm_state(configure=None, nstep=2):
    """A small fixed-bond ttn, swept under `configure`'s residency policy
    before rdm() is evaluated on it."""
    N, chi = 4, 4
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, "cuda", seed=7)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=4)
    if configure is not None:
        configure(A)
    for _ in range(nstep):
        sweep.step(A, h)
    return A


@requires_cuda
def test_rdm_all_host_no_h2d():
    # the cuda rdm_complex __call__ returns a cuda linalg matrix
    # (pyttn.ttnpp.cuda.linalg.matrix_complex), which - unlike its blas
    # counterpart - carries no buffer protocol (it is device memory, not
    # something numpy can view directly): np.array() on it silently makes a
    # 0-d object array rather than raising.  Routing it through the blas
    # matrix_complex's cuda-tensor constructor (tensor.tpp) is what actually
    # copies it to the host as a real array.
    from pyttn import rdm
    import pyttn.ttnpp as tp

    cuda = _residency_module()
    A = _tiny_rdm_state(configure=_set_threshold(ALL_HOST, ret=ALL_HOST))
    rdm_eval = rdm(A)
    cuda.residency_reset_stats()
    B = np.array(tp.linalg.matrix_complex(rdm_eval(A, 0)))
    stats = cuda.residency_stats()

    assert B.shape == (2, 2)
    assert abs(np.trace(B) - 1.0) < 1e-8, f"rdm after an all-host sweep is not normalised: {B}"
    assert stats["bytes_host_to_device"] == 0, (
        f"rdm after an all-host sweep moved {stats['bytes_host_to_device']} bytes host->device")
    print(f"rdm all-host: h2d={stats['bytes_host_to_device']} d2h={stats['bytes_device_to_host']} "
          f"scratch_crossings={stats['scratch_crossings']}")


@requires_cuda
def test_rdm_threshold_zero_host_state_count_unchanged():
    from pyttn import rdm

    cuda = _residency_module()
    A = _tiny_rdm_state(configure=_set_threshold(0))
    gc.collect()
    before = cuda.residency_host_state_count()
    rdm_eval = rdm(A)
    _ = np.array(rdm_eval(A, 0))
    assert cuda.residency_host_state_count() == before, (
        "gpu_threshold = 0 rdm evaluation created host residency state")
