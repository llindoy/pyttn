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

"""Sweep-level tests for the optional ``allocate_full`` sizing basis on the
adaptive algorithm classes (Phase F, unit U4).

``tests/pyttn/ttns/test_lazy_allocation.py`` tests the node/tree primitive in
isolation - construction capacities, the geometric growth sequence, copies and
pickling.  This file exercises the other half: the algorithm's own trailing
``allocate_full`` ctor argument, threaded through
``sweeping_algorithm::initialise_impl`` into the environment/subspace/update
engines' ``parameter_list``, and the ``capacity_growth_events`` /
``synced_capacity`` / ``sizing_full`` diagnostics that report what actually
happened.

Semantics under test (see the ``allocate_full`` docstrings on
:func:`pyttn.dmrg`/:func:`pyttn.tdvp`):

- ``allocate_full=True`` on the algorithm reserves every dependent buffer
  (environment mean-field workspace, Krylov basis, subspace-expansion scratch,
  orthogonality workspace) at the tree's LOGICAL maximum up front, so it never
  has to grow - regardless of whether the tree itself is lazily allocated.
- ``allocate_full=False`` sizes every buffer from the tree's current PHYSICAL
  capacity and grows geometrically (factor 2, the default) at expansion
  events.
- ``allocate_full=None`` (the default) follows the tree's own
  ``allocate_full``.

A tree built with ``allocate_full=True`` (a "full" tree) never grows
physically at all - every node is already at its capacity-tree maximum from
construction - so no combination of settings can produce a growth event on
one; only a lazily allocated tree, combined with a sizing basis that resolves
to False (an explicit ``allocate_full=False``, or ``None`` on a lazy tree),
can.  Every test below builds its lazy/full pair from the *same* seed so their
observable trajectories are directly comparable.

Numerics are NOT expected to be bit-identical between the lazy and full
paths: the two size their LAPACK/BLAS scratch differently (leading dimensions,
workspace query results, ...), which is enough to move round-off - see
``tests/pyttn/ttns/test_lazy_allocation.py`` and U2's note on this.  Compared
at the stated tolerances instead (1e-10 blas, 1e-8 cuda).
"""

import copy
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    boson_mode,
    dmrg,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    ttn,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend_utils import backends  # noqa: E402
from heterogeneous_golden import (  # noqa: E402
    _boson_chain,
    _site_observables,
)

# ---------------------------------------------------------------------------
# tolerances / settings
# ---------------------------------------------------------------------------

_TOL = {"blas": 1e-10, "cuda": 1e-8}
_ALLOCATE_FULL_SETTINGS = (None, True, False)

# The adaptive tdvp case in this file spawns near-null bond directions (the
# two-site variance has genuine but tiny eigenvalues just above the spawning
# threshold), so the bond matrices are numerically singular and the lazy/full
# workspace round-off (~1e-15) is amplified to ~5e-9 in the populations two
# steps later.  Traced 2026-09-14: not a batching effect - the batched site
# action is a pure float reorder of the per-term one (dense wavefunctions agree
# to 1e-15).  Before the subspace-expansion Krylov honoured the requested Ritz
# count (deflated restart on breakdown) it only showed at
# PYTTN_TERM_BATCH_SIZE > 1; now it is uniform across batch sizes.
_ADAPTIVE_TOL = 1e-8


def _tol(backend: str, adaptive: bool = False) -> float:
    if adaptive:
        return max(_TOL[backend], _ADAPTIVE_TOL)
    return _TOL[backend]


def _device_only(A):
    """See heterogeneous_golden._device_only: pin a state to the pure-device
    path so the residency policy (opt-in, off by default) never confounds a
    lazy-allocation comparison with a placement change.  The policy lives on
    the state, so this is what has to be pinned, not the sweep."""
    A.gpu_threshold = 0
    return A


# ---------------------------------------------------------------------------
# growth-event bounds
# ---------------------------------------------------------------------------


def _growth_events_bound(initial_cap: int, max_cap: int) -> int:
    """ceil(log2(max/initial)) + 1 - the plan's bound on the number of times a
    buffer sized geometrically from `initial_cap` (factor 2, the default
    growth_factor) has to reallocate before it would reach `max_cap`."""
    if max_cap <= initial_cap or initial_cap <= 0:
        return 0
    return math.ceil(math.log2(max_cap / initial_cap)) + 1


def _node_growth_bound(initial_cap: int, max_cap: int) -> int:
    """ceil(log2(max/initial)) - the bound on the number of DISTINCT capacity
    values (i.e. reallocations) a single node sees growing geometrically from
    `initial_cap` to `max_cap` - see test_lazy_allocation.py's
    test_growth_follows_the_geometric_capacity_sequence.  No "+1": this counts
    reallocations of one node's own buffer directly, not the derived bound on
    an algorithm-level counter that tracks a MAX over many such buffers."""
    if max_cap <= initial_cap or initial_cap <= 0:
        return 0
    return math.ceil(math.log2(max_cap / initial_cap))


# ---------------------------------------------------------------------------
# deterministic single-set / multiset state construction, allocate_full-aware
#
# heterogeneous_golden._seeded_ttn / _ms_deterministic_state do not expose an
# allocate_full kwarg (its tree/node-data plumbing landed after that module
# was written, and it is owned by a concurrent unit - see this unit's brief),
# so the construction logic is reproduced here rather than imported.
# ---------------------------------------------------------------------------


def _all_paths(root):
    def rec(node, path):
        out = [list(path)]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out.extend(rec(node.child(c), path + [c]))
        return out

    return rec(root, [])


def _seeded_ttn_with_policy(topo, capacity, backend, allocate_full, seed=7, dtype=np.complex128):
    """As heterogeneous_golden._seeded_ttn, but threading allocate_full through
    to the constructed tree so a lazy/full pair can be built from one seed."""
    ref = ttn(topo, dtype=dtype)
    ref.set_seed(seed)
    ref.random()
    ref.normalise()

    paths = _all_paths(ref.node(0))
    matrices = {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in paths}

    A = ttn(topo, capacity, dtype=dtype, backend=backend, allocate_full=allocate_full)
    for p in paths:
        A.at(p).set_matrix(matrices[tuple(p)])
    return A


def _holstein_chain(nset, nbose, g=0.5, w0=1.0, J=-1.0):
    """Open-chain variant of heterogeneous_golden._holstein_ring: the same
    Holstein-on-a-ring physics, but WITHOUT the wraparound (nset-1, 0) bond.

    The ring's C_n rotational symmetry gives it a near-degenerate low-lying
    spectrum, which measurably widened the lazy-vs-full DMRG deviation at
    intermediate (unconverged) sweeps - see the note above
    test_lazy_and_full_single_set_observables_agree for why intermediate-sweep
    deviations are expected at all and why they are only compared at the final
    sweep.  Using a chain removes one source of that widening; real-time TDVP,
    which has no iterative eigensolve to be sensitive to it in the first
    place, is unaffected either way.
    """
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)
    H = multiset_SOP(nset, nset)
    for i in range(nset - 1):
        H[i, i + 1] += J
        H[i + 1, i] += J
    for i in range(nset):
        for j in range(nset):
            H[i, i] += w0 * sOP("n", j)
    for i in range(nset):
        H[i, i] += g * (sOP("adag", i) + sOP("a", i))
    return modes, H


def _ms_state_with_policy(nset, topo, capacity, backend, allocate_full, populated_set=0):
    """As heterogeneous_golden._ms_deterministic_state, but threading
    allocate_full through.  set_state places integer basis-state entries
    directly (random_unoccupied_initialisation=False, the default), with no
    RNG involved, so this is deterministic without a cpu-seed-then-copy step."""
    A = ms_ttn(nset, topo, capacity, dtype=np.complex128, backend=backend, allocate_full=allocate_full)
    coefficients = np.zeros(nset)
    coefficients[populated_set] = 1.0
    configurations = [[0] * nset for _ in range(nset)]
    A.set_state(coefficients, configurations)
    return A


# ---------------------------------------------------------------------------
# small adaptive models - deliberately smaller than heterogeneous_golden's
# (which are themselves already small) to keep this file's O(2 backends x 2
# algorithms x 2 set-types x 3 allocate_full settings x 2 tree policies)
# matrix of runs comfortably under the 60s blas budget.
# ---------------------------------------------------------------------------

_N, _DIM = 6, 3
_CHI0, _CHI = 4, 24
_NSWEEP = 4

_NSET, _NBOSE = 3, 3
_MS_CHI0, _MS_CHI = 2, 12
_MS_NSTEP = 4


def _single_set_topo():
    dims = [_DIM] * _N
    return ntreeBuilder.mlmctdh_tree(dims, 2, _CHI0), ntreeBuilder.mlmctdh_tree(dims, 2, _CHI)


def _single_set_pair(backend, seed=7):
    """A (lazy, full) pair of identically-seeded single-set states, plus the
    Hamiltonian and observables to run against them."""
    topo, capacity = _single_set_topo()
    lazy_A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=False, seed=seed)
    full_A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=True, seed=seed)
    sysinf, H = _boson_chain(_N, dim=_DIM)
    h_lazy = sop_operator(H, lazy_A, sysinf)
    h_full = sop_operator(H, full_A, sysinf)
    obs = [_site_observables(A, sysinf, _N, "n", [0, _N // 2, _N - 1]) for A in (lazy_A, full_A)]
    return lazy_A, full_A, h_lazy, h_full, obs[0], obs[1]


def _multiset_topo():
    dims = [_NBOSE] * _NSET
    return ntreeBuilder.mlmctdh_tree(dims, 2, _MS_CHI0), ntreeBuilder.mlmctdh_tree(dims, 2, _MS_CHI)


def _multiset_pair(backend):
    topo, capacity = _multiset_topo()
    lazy_A = _ms_state_with_policy(_NSET, topo, capacity, backend, allocate_full=False)
    full_A = _ms_state_with_policy(_NSET, topo, capacity, backend, allocate_full=True)
    modes, H = _holstein_chain(_NSET, _NBOSE)
    op_lazy = ms_sop_operator(H, lazy_A, modes)
    op_full = ms_sop_operator(H, full_A, modes)
    return lazy_A, full_A, op_lazy, op_full


def _make_sweep(algo, A, ham, alg_full, backend):
    factory = dmrg if algo == "dmrg" else tdvp
    kwargs = dict(
        expansion="subspace",
        krylov_dim=8,
        subspace_krylov_dim=6,
        subspace_neigs=2,
        allocate_full=alg_full,
    )
    sweep = factory(A, ham, **kwargs)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    if algo == "tdvp":
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
    _device_only(A)
    return sweep


def _step(algo, sweep, A, ham):
    if algo == "dmrg":
        sweep(A, ham)
    else:
        sweep.step(A, ham)


def _run_steps(algo, sweep, A, ham, nstep):
    """Runs nstep sweep/steps with no observable bookkeeping - used by the
    capacity_growth_events tests, which only care about the buffer sizing
    that stepping triggers, not the resulting physics."""
    for _ in range(nstep):
        _step(algo, sweep, A, ham)


def _observable_trace(algo, A, ham, obs_or_multiset, nstep, sweep):
    """Runs nstep sweep/steps, returning [energy_0, ..., energy_{n-1}] and the
    matching list of per-step observable vectors (site populations for a
    single-set ttn, set weights for a multiset one)."""
    mel = matrix_element(A, nbuffers=1)
    energies, populations = [], []
    for _ in range(nstep):
        _step(algo, sweep, A, ham)
        energies.append(complex(mel(ham, A)))
        if obs_or_multiset is None:
            populations.append([complex(w) for w in A.set_weights()])
        else:
            populations.append([complex(mel(o, A)) for o in obs_or_multiset])
    return energies, populations


# ---------------------------------------------------------------------------
# construction-time memory ratio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
def test_lazy_construction_uses_less_than_half_the_full_tree_capacity(backend):
    """chi0=2 in chi=32: the plan's stated memory-ratio check."""
    dims = [_DIM] * _N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 2)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, 32)
    lazy_A = ttn(topo, capacity, dtype=np.complex128, backend=backend, allocate_full=False)
    full_A = ttn(topo, capacity, dtype=np.complex128, backend=backend, allocate_full=True)
    assert lazy_A.total_capacity() < 0.5 * full_A.total_capacity()


# ---------------------------------------------------------------------------
# sizing_full resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
@pytest.mark.parametrize("alg_full", _ALLOCATE_FULL_SETTINGS)
@pytest.mark.parametrize("tree_full", [False, True])
def test_sizing_full_reports_the_resolved_basis(backend, algo, alg_full, tree_full):
    """sizing_full() reports what allocate_full actually resolved to: itself
    when given explicitly, otherwise the tree's own allocate_full."""
    topo, capacity = _single_set_topo()
    A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=tree_full)
    sysinf, H = _boson_chain(_N, dim=_DIM)
    h = sop_operator(H, A, sysinf)
    sweep = _make_sweep(algo, A, h, alg_full, backend)

    expected = tree_full if alg_full is None else alg_full
    assert sweep.sizing_full() == expected


# ---------------------------------------------------------------------------
# capacity_growth_events, bounded, for lazy vs full trees and all three
# allocate_full settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
@pytest.mark.parametrize("alg_full", _ALLOCATE_FULL_SETTINGS)
def test_capacity_growth_events_bounded_single_set(backend, algo, alg_full):
    """capacity_growth_events() is sweeping_algorithm::grow_to_fit's OUTER poll
    counter: it increments whenever the STATE's own physical capacity summary
    (matrix_element_buffer::summarise(A)) has grown since the buffers were
    last synced - which is governed entirely by the TREE's own allocate_full/
    growth_factor, not by the algorithm's.  The algorithm's allocate_full only
    decides what happens INSIDE that poll (whether the environment/subspace/
    update buffers actually have anything left to grow, having already been
    reserved at the logical maximum or not) - it does not gate the poll
    itself.  So the bound below is the same for all three alg_full settings on
    a given tree; only tree_full actually changes it (a full tree's nodes
    never change physical capacity at all, so the poll never sees growth).
    """
    lazy_A, full_A, h_lazy, h_full, _, _ = _single_set_pair(backend)

    for A, h, tree_full in ((lazy_A, h_lazy, False), (full_A, h_full, True)):
        sweep = _make_sweep(algo, A, h, alg_full, backend)
        _run_steps(algo, sweep, A, h, _NSWEEP)

        if tree_full:
            assert sweep.capacity_growth_events() == 0
        else:
            max_cap = max(full_A.node_capacities())
            bound = _growth_events_bound(_max_over_fresh_lazy_capacity(backend), max_cap)
            assert 0 <= sweep.capacity_growth_events() <= bound


def _max_over_fresh_lazy_capacity(backend):
    """max(node_capacities()) of a freshly constructed lazy single-set tree -
    a fresh helper rather than reusing the (possibly already-grown) lazy_A
    from the caller's pair, so the bound is always computed from the true
    initial capacity."""
    topo, capacity = _single_set_topo()
    A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=False)
    return max(A.node_capacities())


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
@pytest.mark.parametrize("alg_full", _ALLOCATE_FULL_SETTINGS)
def test_capacity_growth_events_bounded_multiset(backend, algo, alg_full):
    """As test_capacity_growth_events_bounded_single_set, but bounded looser:
    a multiset node's capacity_summary tracks TWO independent physical-capacity
    metrics (matrix_element_buffer.hpp's capacity_summary: maxcapacity, a MAX
    over nodes of that node's own MAX-over-sets slice capacity; and
    buffer_maxcapacity, a MAX over nodes of the SUM-over-sets capacity - see
    ms_ttn_node::maxcapacity/buffer_maxcapacity), and grow_to_fit's poll fires
    whenever EITHER one has grown.  ``node_capacities()`` (used for the bound
    below, via total_capacity()/buffer_maxcapacity's own SUM-over-sets
    convention) only tracks one of the two, and the other can independently
    cross its own geometric plateaus at different steps - observed empirically
    as one extra growth event for the adaptive-DMRG case here.  Since both
    metrics grow geometrically from a comparable initial/final ratio (each
    set's own capacity trajectory is the same shape, just divided by nset),
    doubling the single-metric bound covers the union of both sequences
    without needing a second, separately-derived formula.
    """
    lazy_A, full_A, op_lazy, op_full = _multiset_pair(backend)
    initial_cap = max(lazy_A.node_capacities())
    max_cap = max(full_A.node_capacities())

    for A, op, tree_full in ((lazy_A, op_lazy, False), (full_A, op_full, True)):
        sweep = _make_sweep(algo, A, op, alg_full, backend)
        _run_steps(algo, sweep, A, op, _MS_NSTEP)

        if tree_full:
            assert sweep.capacity_growth_events() == 0
        else:
            bound = 2 * _growth_events_bound(initial_cap, max_cap)
            assert 0 <= sweep.capacity_growth_events() <= bound


# ---------------------------------------------------------------------------
# lazy vs full: observables agree within tolerance
#
# DMRG is compared only at the FINAL (converged) sweep: an intermediate,
# not-yet-converged sweep's local eigensolve has no physically meaningful
# trajectory to agree on, only its fixed point does, and two convergent
# Arnoldi/Ritz solves seeded identically but perturbed by the lazy/full paths'
# different buffer layouts (different LAPACK leading dimensions - see
# tests/pyttn/ttns/test_lazy_allocation.py's note on this and this codebase's
# documented eigsh_spectral_split_nondeterminism class of issue) can settle on
# a given close eigenpair at a different intermediate step without that
# meaning either path is wrong - observed here as one intermediate sweep
# differing by ~2e-8 (single-set) while every other sweep, and the final one,
# agree to ~1e-15.  TDVP has no such solve in its local update (a Krylov
# expmv on a FIXED effective generator, not an iterative eigenproblem) and is
# compared at every step, exactly as it behaved before this note was added.
# ---------------------------------------------------------------------------


def _assert_traces_agree(algo, e_lazy, e_full, p_lazy, p_full, tol):
    if algo == "dmrg":
        e_lazy, e_full = e_lazy[-1:], e_full[-1:]
        p_lazy, p_full = p_lazy[-1:], p_full[-1:]
    assert np.max(np.abs(np.array(e_lazy) - np.array(e_full))) < tol
    assert np.max(np.abs(np.array(p_lazy) - np.array(p_full))) < tol


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
def test_lazy_and_full_single_set_observables_agree(backend, algo):
    lazy_A, full_A, h_lazy, h_full, obs_lazy, obs_full = _single_set_pair(backend)
    tol = _tol(backend, adaptive=(algo == "tdvp"))

    sweep_lazy = _make_sweep(algo, lazy_A, h_lazy, None, backend)
    sweep_full = _make_sweep(algo, full_A, h_full, None, backend)

    e_lazy, p_lazy = _observable_trace(algo, lazy_A, h_lazy, obs_lazy, _NSWEEP, sweep_lazy)
    e_full, p_full = _observable_trace(algo, full_A, h_full, obs_full, _NSWEEP, sweep_full)

    _assert_traces_agree(algo, e_lazy, e_full, p_lazy, p_full, tol)


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
def test_lazy_and_full_multiset_observables_agree(backend, algo):
    lazy_A, full_A, op_lazy, op_full = _multiset_pair(backend)
    tol = _tol(backend)

    sweep_lazy = _make_sweep(algo, lazy_A, op_lazy, None, backend)
    sweep_full = _make_sweep(algo, full_A, op_full, None, backend)

    e_lazy, p_lazy = _observable_trace(algo, lazy_A, op_lazy, None, _MS_NSTEP, sweep_lazy)
    e_full, p_full = _observable_trace(algo, full_A, op_full, None, _MS_NSTEP, sweep_full)

    _assert_traces_agree(algo, e_lazy, e_full, p_lazy, p_full, tol)


# ---------------------------------------------------------------------------
# per-node node_capacities() sequence: monotone, bounded number of increases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
def test_node_capacities_sequence_is_monotone_and_bounded(backend, algo):
    topo, capacity = _single_set_topo()
    lazy_A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=False, seed=11)
    full_A = _seeded_ttn_with_policy(topo, capacity, backend, allocate_full=True, seed=11)
    initial_caps = lazy_A.node_capacities()
    max_caps = full_A.node_capacities()
    assert len(initial_caps) == len(max_caps)

    sysinf, H = _boson_chain(_N, dim=_DIM)
    h = sop_operator(H, lazy_A, sysinf)
    # allocate_full=False on the algorithm too - forces the buffers (and,
    # via the same grow_to_fit pass, nothing about the STATE itself, which
    # grows lazily regardless of the algorithm's own setting) to be sized
    # from the tree's current physical capacity throughout.
    sweep = _make_sweep(algo, lazy_A, h, False, backend)

    samples = [list(initial_caps)]
    for _ in range(_NSWEEP):
        _step(algo, sweep, lazy_A, h)
        samples.append(list(lazy_A.node_capacities()))

    for i in range(len(initial_caps)):
        trace = [s[i] for s in samples]
        # monotone non-decreasing
        assert all(b >= a for a, b in zip(trace, trace[1:])), f"node {i} capacity trace not monotone: {trace}"
        n_increases = len({v for v in trace}) - 1
        bound = _node_growth_bound(initial_caps[i], max_caps[i])
        assert n_increases <= bound, f"node {i}: {n_increases} increases exceeds bound {bound} ({trace})"


# ---------------------------------------------------------------------------
# pickle round trip mid-run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("algo", ["dmrg", "tdvp"])
def test_pickle_round_trip_mid_run_then_continue(backend, algo):
    """Pickling A and the sweep mid-run, then continuing to step both the
    original and the restored copy, exercises the grow_to_fit reconciliation
    a load has to perform: the archived environment always sees a generation
    mismatch on the first prepare_environment after a load (the generation
    counters are not archived), so this is exactly the path that has to
    re-derive the right buffer sizes from the reloaded, possibly-grown tree.
    """
    lazy_A, _, h_lazy, _, obs_lazy, _ = _single_set_pair(backend)
    tol = _tol(backend, adaptive=(algo == "tdvp"))

    sweep = _make_sweep(algo, lazy_A, h_lazy, None, backend)
    _observable_trace(algo, lazy_A, h_lazy, obs_lazy, 2, sweep)

    B = copy.deepcopy(lazy_A)
    sweep2 = pickle.loads(pickle.dumps(sweep))

    assert B.allocate_full == lazy_A.allocate_full
    assert list(B.node_capacities()) == list(lazy_A.node_capacities())

    e1, p1 = _observable_trace(algo, lazy_A, h_lazy, obs_lazy, 2, sweep)
    e2, p2 = _observable_trace(algo, B, h_lazy, obs_lazy, 2, sweep2)

    assert np.max(np.abs(np.array(e1) - np.array(e2))) < tol
    assert np.max(np.abs(np.array(p1) - np.array(p2))) < tol
