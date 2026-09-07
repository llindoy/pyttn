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

"""A loose wall-time guard on lazy allocation (``allocate_full=False``).

Lazy allocation trades a growth phase - a bounded number of geometric
reallocations of the node tensors and of every buffer sized from them - for a
much smaller footprint.  This file pins that the trade stays a trade: a small
adaptive DMRG run on a lazy tree must not cost dramatically more wall time than
the same run on a fully allocated one.

**This is a sanity guard, not a measurement.**  The bound is 1.3x, deliberately
far looser than anything the real numbers approach, because a timing assertion
in a portable test suite has to survive shared CI machines, thermal throttling
and whatever else is running.  The actual per-case figures - CPU at 1 and 8
threads, A100, DPND2, footprints, and the growth-event counts behind them -
live in ``docs/design/tensor_contraction_redesign.md`` SS10.10, measured on a
dedicated node with the harness ``~/ms_scaling/perf/perf_adaptive.py``.  If this
test fails, that section is where to look for what the number should be.

The test is marked ``slow``: ``pytest.ini``'s ``addopts`` carries
``-m "not slow"``, so it is deselected by default and runs with
``pytest -o addopts= -m slow tests/pyttn/algorithms/test_lazy_allocation_perf.py``.

Three things are asserted, only one of which is a time:

* ``total_capacity()`` at construction is strictly smaller on the lazy tree -
  the point of the feature, and a precondition for the timing to mean anything
  (if the two trees allocated the same bytes, the ratio would be trivially 1).
* the lazy run's ``capacity_growth_events()`` stays inside the plan's
  ``ceil(log2(max/initial)) + 1`` bound - a linear-growth regression would show
  up here as an unbounded count long before it showed up as 1.3x wall time.
* the wall-time ratio itself.

blas only.  A cuda run's wall time is dominated by launch latency and by the
device allocator's own caching, neither of which this bound would say anything
useful about; the device-footprint side of the same feature is covered by
``test_lazy_allocation_sweeps.py`` and the doc section above.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import dmrg, ntreeBuilder, sop_operator, ttn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_golden import _boson_chain  # noqa: E402

# The lazy/full state pair and the growth bound are exactly the ones the
# functional sweep tests use; importing them keeps the two files' notion of
# "the same run on a lazy and on a full tree" from drifting apart.
from test_lazy_allocation_sweeps import (  # noqa: E402
    _growth_events_bound,
    _seeded_ttn_with_policy,
)

# ---------------------------------------------------------------------------
# the case: small enough that the whole test (2 warm-up runs + 2 x 2 timed
# runs, ~1 s each on a 2026 Xeon core) stays well inside 20 s, big enough that
# a sweep is milliseconds of BLAS rather than microseconds of Python.
# ---------------------------------------------------------------------------

_N, _DIM = 8, 4
_CHI0, _CHI = 4, 32
_NSWEEP = 3
_NREP = 2
_SEED = 7

#: Loose, machine-independent.  Measured on a dedicated node the settled sweeps
#: come out at ratios near 1 and the first sweep carries the growth cost; see
#: the design doc section named above.
_MAX_RATIO = 1.3


def _topologies():
    dims = [_DIM] * _N
    return (ntreeBuilder.mlmctdh_tree(dims, 2, _CHI0),
            ntreeBuilder.mlmctdh_tree(dims, 2, _CHI))


def _make(allocate_full):
    """A fresh (state, operator, dmrg) triple.  Fresh every time: a growth phase
    cannot be repeated on a state that has already grown, so a repeat has to be
    a whole new run rather than another sweep of the same one."""
    topo, capacity = _topologies()
    A = _seeded_ttn_with_policy(topo, capacity, "blas",
                                allocate_full=allocate_full, seed=_SEED)
    sysinf, H = _boson_chain(_N, dim=_DIM)
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, expansion="subspace", krylov_dim=8,
                 subspace_krylov_dim=6, subspace_neigs=2)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    return A, h, sweep


def _timed_run(allocate_full):
    """Seconds for ``_NSWEEP`` adaptive DMRG sweeps, plus the run's diagnostics.

    Construction is deliberately outside the timed region: what is being
    compared is the cost of *sweeping* a lazily allocated state, and lazy
    construction is trivially the cheaper of the two.
    """
    A, h, sweep = _make(allocate_full)
    t0 = time.perf_counter()
    for _ in range(_NSWEEP):
        sweep(A, h)
    elapsed = time.perf_counter() - t0
    return elapsed, sweep.capacity_growth_events(), max(A.node_capacities())


@pytest.mark.slow
def test_lazy_adaptive_dmrg_is_not_dramatically_slower_than_full():
    topo, capacity = _topologies()
    lazy_A = ttn(topo, capacity, dtype=np.complex128, allocate_full=False)
    full_A = ttn(topo, capacity, dtype=np.complex128, allocate_full=True)

    # (1) the feature actually did something at construction.
    assert lazy_A.total_capacity() < full_A.total_capacity()
    assert full_A.total_capacity() == full_A.total_max_capacity()
    initial_cap = max(lazy_A.node_capacities())
    max_cap = max(full_A.node_capacities())
    assert initial_cap < max_cap

    # One discarded run of each, in the order the timed runs use, so that both
    # sides see a warmed allocator, warmed BLAS threads and warmed pyttn
    # dispatch caches.
    _timed_run(False)
    _timed_run(True)

    lazy_t, full_t, growth = [], [], []
    for _ in range(_NREP):
        # interleaved: any drift over the test's lifetime hits both sides.
        t, ev, _ = _timed_run(False)
        lazy_t.append(t)
        growth.append(ev)
        t, _, _ = _timed_run(True)
        full_t.append(t)

    lazy_s, full_s = min(lazy_t), min(full_t)
    ratio = lazy_s / full_s

    # (2) growth is geometric, not linear: the counter is bounded by the number
    # of doublings from the lazy tree's initial node capacity to the full
    # tree's, plus one.
    bound = _growth_events_bound(initial_cap, max_cap)
    assert all(0 <= ev <= bound for ev in growth), (
        f"capacity_growth_events {growth} outside [0, {bound}] "
        f"(initial node capacity {initial_cap}, max {max_cap})")

    # (3) the time itself.
    assert ratio <= _MAX_RATIO, (
        f"lazy adaptive DMRG {lazy_s:.3f}s vs full {full_s:.3f}s = "
        f"{ratio:.3f}x, over the {_MAX_RATIO}x guard.  lazy={lazy_t}, "
        f"full={full_t}, growth events={growth}.  See "
        "docs/design/tensor_contraction_redesign.md SS10.10 for the measured "
        "per-case numbers this guard is a loose proxy for.")
