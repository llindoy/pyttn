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

"""Tests for the cuTENSOR plan cache counters bound on ``pyttn.ttnpp.cuda`` (unit D4).

The cache itself (``linalg::cuda_environment``'s ``acquire_plan``/``plan_cache_statistics``,
see ``ttnpp/linalg/backends/cuda/cuda_environment.hpp``) is process global;
``python/cuda/linalg/residency.cu`` exposes its counters and controls next to the
residency registry's own ``residency_stats()`` binding: ``plan_cache_stats()``,
``reset_plan_cache_stats()``, ``set_plan_cache_capacity()``, ``set_plan_workspace_limit()``
and ``clear_plan_cache()``.

WHAT ACTUALLY DRIVES THE CACHE (measured empirically while writing this test, with a
diagnostic script run on an A100 - see the unit's report for the transcript):

* An ordinary, fixed-bond-dimension sweep step - one-site TDVP or DMRG, no subspace
  expansion, on either an MPS chain or a branching (``mlmctdh_tree``) topology - touches
  the plan cache NOT AT ALL: ``plan_cache_stats()`` reads all zero after any number of
  such steps.  The local Krylov update and the matrix-element/orthogonalisation machinery
  evidently go through specialised bond-reshape + cuBLAS gemm paths rather than
  ``linalg::tensordot``'s generic n-dimensional ``cutensorContract``, so they never call
  ``acquire_plan``.
* An ADAPTIVE (subspace-expansion) sweep, while a node's tensor is still actually
  CHANGING SHAPE (growing towards its capacity), does exercise the cache - both hits
  (shapes shared across nodes/sweeps) and misses (genuinely new shapes) are seen while
  the trajectory's bond dimension is still moving.  A sweep configured for subspace
  expansion but with topology == capacity (no room to grow at all) is, empirically,
  indistinguishable from the fixed-bond-dimension case above: all zero.
* Once every node's shape has stabilised (the trajectory's bond dimension stops
  changing sweep to sweep - which can happen well before the nominal capacity, if that
  is what the occupation numbers support), the cache reaches a STEADY STATE: every
  further sweep registers exactly the same additional hit(s) and zero additional misses.
  This is the regime ``test_repeated_sweep_reuses_plans`` below measures, after an
  explicit warm-up run long enough to reach it.

So the two tests below that need cache activity ("reused" and "workspace-limit
observable") use an adaptive subspace-expansion DMRG sweep, warmed up until its bond
dimension trajectory has visibly settled; the eviction test instead wants MANY distinct
shapes, so it uses the same sweep while its bond dimension is still actively growing.

Like ``test_tensordot.py``/``test_dyntensor.py``, this whole module is skipped (module
level) on a build without the cuda backend; unlike those, ``plan_cache_stats`` and its
siblings live directly on ``pyttn.ttnpp.cuda`` (built whenever the ordinary cuda backend
is), not on the opt-in ``pyttn._linalg_selftest`` module, so the guard here is
``pyttn.testing.has_cuda()`` plus a ``hasattr`` check for the bindings themselves, mirrored
from ``tests/pyttn/linalg/test_heterogeneous_dispatch.py``.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn.testing import has_cuda, requires_cuda

if not has_cuda():
    pytest.skip("cuda backend not available in this build", allow_module_level=True)

import pyttn.ttnpp as tp

cuda = tp.cuda

if not hasattr(cuda, "plan_cache_stats"):
    pytest.skip("plan cache python bindings not built", allow_module_level=True)

from pyttn import (  # noqa: E402
    SOP,
    boson_mode,
    dmrg,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    ttn,
)

#: The process defaults (see cuda_environment.hpp), restored after every test.
DEFAULT_CAPACITY = 4096
DEFAULT_WORKSPACE_LIMIT = 0

#: Sweeps run before measuring, to reach the steady state described in the module
#: docstring.  The diagnostic run this test is based on had the bond-dimension
#: trajectory (and with it, misses) settle by the 3rd sweep call; doubling that leaves
#: comfortable margin without materially lengthening the test.
WARMUP_SWEEPS = 6


@pytest.fixture(autouse=True)
def _restore_defaults():
    yield
    cuda.set_plan_cache_capacity(DEFAULT_CAPACITY)
    cuda.set_plan_workspace_limit(DEFAULT_WORKSPACE_LIMIT)
    cuda.clear_plan_cache()
    cuda.reset_plan_cache_stats()


def _adaptive_boson_chain_dmrg():
    """A subspace-expansion adaptive DMRG problem on a branching (``mlmctdh_tree``)
    boson chain.  Modelled on heterogeneous_golden.py::_case_ttn_dmrg_adaptive, shrunk
    for speed - the whole warm-up-plus-measurement sequence used below runs in a couple
    of seconds on an A100.
    """
    N, dim, chi0, chi = 6, 3, 4, 16
    dims = [dim] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, chi)
    A = ttn(topo, capacity, dtype=np.complex128, backend="cuda")
    A.set_seed(7)
    A.random()
    A.normalise()

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(dim)
    H = SOP(N)
    for i in range(N):
        H += sOP("n", i)
        H += -0.7 * (sOP("adag", i) + sOP("a", i))
    for i in range(N - 1):
        H += -0.4 * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    h = sop_operator(H, A, sysinf)

    sweep = dmrg(A, h, krylov_dim=6, expansion="subspace", subspace_krylov_dim=6, subspace_neigs=2)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    return A, h, sweep


@requires_cuda
def test_stats_dict_has_the_expected_keys():
    cuda.reset_plan_cache_stats()
    stats = cuda.plan_cache_stats()
    assert set(stats) == {"hits", "misses", "evictions", "size", "bytes_workspace_limit"}
    assert stats["hits"] == 0
    assert stats["misses"] == 0
    assert stats["evictions"] == 0


@requires_cuda
def test_repeated_sweep_reuses_plans():
    """Once the adaptive sweep's bond dimension has settled, a further sweep should
    be all hits, no new misses (see the module docstring for the measurement this is
    based on)."""
    A, h, sweep = _adaptive_boson_chain_dmrg()

    cuda.clear_plan_cache()
    cuda.set_plan_cache_capacity(DEFAULT_CAPACITY)
    cuda.reset_plan_cache_stats()

    for _ in range(WARMUP_SWEEPS):
        sweep(A, h)

    stats0 = cuda.plan_cache_stats()
    assert stats0["misses"] > 0, "the warm-up should have populated the cache with at least one plan"

    sweep(A, h)
    stats1 = cuda.plan_cache_stats()
    assert stats1["misses"] == stats0["misses"], (
        f"a sweep after warm-up introduced {stats1['misses'] - stats0['misses']} new plan(s); "
        "expected 0 once the bond-dimension trajectory has settled (see module docstring)"
    )
    assert stats1["hits"] > stats0["hits"]
    assert stats1["size"] == stats0["size"]
    assert stats1["size"] <= DEFAULT_CAPACITY

    # And again, to make sure the steady state - not a one-off - is what's being measured.
    sweep(A, h)
    stats2 = cuda.plan_cache_stats()
    assert stats2["misses"] == stats1["misses"]
    assert stats2["hits"] > stats1["hits"]
    assert stats2["size"] == stats1["size"]


@requires_cuda
def test_small_capacity_forces_evictions():
    """More distinct shapes than the cache can hold must evict - checked while the
    sweep's bond dimension is still actively growing (see module docstring)."""
    A, h, sweep = _adaptive_boson_chain_dmrg()

    cuda.clear_plan_cache()
    cuda.reset_plan_cache_stats()
    cuda.set_plan_cache_capacity(2)

    for _ in range(4):
        sweep(A, h)

    stats = cuda.plan_cache_stats()
    assert stats["size"] <= 2
    assert stats["evictions"] > 0


@requires_cuda
def test_set_plan_workspace_limit_and_clear_are_observable():
    A, h, sweep = _adaptive_boson_chain_dmrg()

    cuda.clear_plan_cache()
    cuda.set_plan_cache_capacity(DEFAULT_CAPACITY)
    cuda.reset_plan_cache_stats()

    # Warm-up under the default workspace limit, exactly as in
    # test_repeated_sweep_reuses_plans, then switch limits and clear so the next
    # sweep is guaranteed to (re)populate the cache under the new limit.
    for _ in range(WARMUP_SWEEPS):
        sweep(A, h)

    cuda.set_plan_workspace_limit(1 << 20)
    cuda.clear_plan_cache()
    cuda.reset_plan_cache_stats()

    sweep(A, h)
    stats = cuda.plan_cache_stats()
    assert stats["bytes_workspace_limit"] == 1 << 20
    assert stats["size"] > 0

    cuda.clear_plan_cache()
    cleared = cuda.plan_cache_stats()
    assert cleared["size"] == 0
    # clearing the cached plans must not touch the hit/miss/eviction counters
    assert cleared["misses"] == stats["misses"]
    assert cleared["hits"] == stats["hits"]
