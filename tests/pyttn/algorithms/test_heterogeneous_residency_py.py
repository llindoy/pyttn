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

"""The heterogeneous residency policy's Python surface, which lives on the STATE.

``ttn``/``ms_ttn`` carry the policy as properties - ``gpu_threshold`` and
``gpu_return_threshold`` (read/write), plus ``gpu_only()``,
``apply_residency_policy()``, ``device_resident_nodes()``,
``number_boundary_edges()`` and ``node_preference(id)`` - and every engine that
touches the state applies whatever placement it finds there.  The sweeping
algorithms (``tdvp``/``dmrg``/``ShiftInvertDMRG``) therefore neither accept the
old ``gpu_threshold``/``gpu_return_threshold``/``gpu_only`` factory kwargs nor
expose the properties themselves; passing one now raises ``TypeError`` from the
C++ constructor, exactly as any other unknown kwarg does.

This module tests that Python-level surface (defaults, the setter rules, the
blas behaviour, serialisation, and the rejection of the removed kwargs) rather
than the residency policy's numerical effect, which is already covered by
``test_heterogeneous_residency_cpp.py``.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_models import (  # noqa: E402
    _ms_deterministic_state,
    _seeded_ttn,
    _tfim,
    node_element_counts,
)

from pyttn import (  # noqa: E402
    ShiftInvertDMRG,
    dmrg,
    ntreeBuilder,
    sop_operator,
    tdvp,
)

#: The heterogeneous placement band the drivers use.  Nothing resolves it for
#: the caller any more - the state is set explicitly.
BAND = (1 << 15, 1 << 14)

#: The C++ default of gpu_return_threshold, which survives gpu_threshold = 0.
DEFAULT_RETURN_THRESHOLD = 1 << 14


def _case(backend):
    """A small deterministic TFIM ttn + sop_operator, on ``backend``.

    Small enough that constructing (not running) every one of the five
    factory variants below on it is cheap; the tests here are about the
    python surface, not about actually sweeping.
    """
    N, chi = 4, 4
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, backend, seed=1)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    return A, h


# ---------------------------------------------------------------------------
# the five factory variants: tdvp x{onesite,subspace}, dmrg x{onesite,subspace},
# shift-invert dmrg
# ---------------------------------------------------------------------------


def _make_tdvp_onesite(A, h, **kwargs):
    return tdvp(A, h, krylov_dim=4, **kwargs)


def _make_tdvp_subspace(A, h, **kwargs):
    return tdvp(A, h, expansion="subspace", krylov_dim=4, subspace_krylov_dim=2, subspace_neigs=1, **kwargs)


def _make_dmrg_onesite(A, h, **kwargs):
    return dmrg(A, h, krylov_dim=4, **kwargs)


def _make_dmrg_subspace(A, h, **kwargs):
    return dmrg(A, h, expansion="subspace", krylov_dim=4, subspace_krylov_dim=2, subspace_neigs=1, **kwargs)


def _make_shift_invert_dmrg(A, h, **kwargs):
    return ShiftInvertDMRG(A, h, krylov_dim=4, **kwargs)


FACTORIES = {
    "tdvp_onesite": _make_tdvp_onesite,
    "tdvp_subspace": _make_tdvp_subspace,
    "dmrg_onesite": _make_dmrg_onesite,
    "dmrg_subspace": _make_dmrg_subspace,
    "shift_invert_dmrg": _make_shift_invert_dmrg,
}

#: The kwargs the factories used to accept and must now reject outright.
REMOVED_KWARGS = [
    {"gpu_threshold": 0},
    {"gpu_threshold": 1 << 15},
    {"gpu_return_threshold": 1 << 14},
    {"gpu_only": True},
    {"gpu_only": False},
]


# ---------------------------------------------------------------------------
# 1. the removed factory kwargs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FACTORIES))
@pytest.mark.parametrize("kwargs", REMOVED_KWARGS, ids=lambda k: "_".join(f"{a}={b}" for a, b in k.items()))
def test_factories_reject_the_removed_residency_kwargs_blas(name, kwargs):
    """The factories no longer pop these out of **kwargs, so they reach the
    C++ constructor and are rejected there like any other unknown kwarg.  No
    shim is kept: a script that still passes them must move them to the state,
    and a silent no-op would hide a placement that never happened."""
    A, h = _case("blas")
    with pytest.raises(TypeError):
        FACTORIES[name](A, h, **kwargs)


@requires_cuda
@pytest.mark.parametrize("name", sorted(FACTORIES))
@pytest.mark.parametrize("kwargs", REMOVED_KWARGS, ids=lambda k: "_".join(f"{a}={b}" for a, b in k.items()))
def test_factories_reject_the_removed_residency_kwargs_cuda(name, kwargs):
    A, h = _case("cuda")
    with pytest.raises(TypeError):
        FACTORIES[name](A, h, **kwargs)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_engines_do_not_carry_the_policy(name):
    """The sweeps lost the whole placement surface; only the process-wide
    registry counters stayed on them."""
    A, h = _case("blas")
    sweep = FACTORIES[name](A, h)
    for attr in ("gpu_threshold", "gpu_return_threshold", "gpu_only",
                 "device_resident_nodes", "number_boundary_edges", "node_preference"):
        assert not hasattr(sweep, attr), f"{name} still exposes {attr}"


# ---------------------------------------------------------------------------
# 2. blas: the state answers the single-memory-space values, and refuses to
#    pretend it can split.
# ---------------------------------------------------------------------------


def test_blas_state_reports_no_policy():
    A, _ = _case("blas")
    assert A.gpu_threshold == 0
    assert A.gpu_only()
    # a single memory space: there is no device to place anything on, and no
    # bond can straddle a boundary that does not exist
    assert A.device_resident_nodes() == 0
    assert A.number_boundary_edges() == 0
    assert A.node_preference(0) == "none"
    # applying the (off) policy is a no-op rather than an error
    A.apply_residency_policy()
    assert A.node_preference(0) == "none"


def test_blas_state_accepts_zero_threshold():
    """Setting the policy off explicitly is accepted, so a script can flip
    backend= without editing the lines that set the band to 0."""
    A, _ = _case("blas")
    A.gpu_threshold = 0
    assert A.gpu_threshold == 0


def test_blas_state_rejects_a_nonzero_threshold():
    A, _ = _case("blas")
    with pytest.raises(ValueError):
        A.gpu_threshold = 1 << 15


# ---------------------------------------------------------------------------
# 3. cuda: defaults, the setter rules, and the placement the state stamps
# ---------------------------------------------------------------------------


@requires_cuda
def test_cuda_state_defaults_are_gpu_only():
    A, _ = _case("cuda")
    assert A.gpu_only()
    assert A.gpu_threshold == 0
    assert A.gpu_return_threshold == DEFAULT_RETURN_THRESHOLD


@requires_cuda
def test_cuda_state_band_round_trip():
    A, _ = _case("cuda")
    A.gpu_threshold = BAND[0]
    assert not A.gpu_only()
    assert A.gpu_threshold == BAND[0]
    assert A.gpu_return_threshold == BAND[1]

    A.gpu_return_threshold = 100
    assert A.gpu_return_threshold == 100

    # lowering the device threshold takes the return threshold with it
    A.gpu_threshold = 64
    A.gpu_return_threshold = 32
    assert (A.gpu_threshold, A.gpu_return_threshold) == (64, 32)

    # and the return threshold may never be raised above it
    with pytest.raises(Exception):
        A.gpu_return_threshold = 128


@requires_cuda
def test_cuda_state_stamps_and_reports_placement():
    """apply_residency_policy() is what turns the band into per-node
    placements, and the diagnostics read those stamps back."""
    A, _ = _case("cuda")
    n = len(node_element_counts(_seeded_ttn(ntreeBuilder.mps_tree([2] * 4, 4), "blas", seed=1)))

    # off: no stamp anywhere, so every node runs on the device
    A.apply_residency_policy()
    assert A.device_resident_nodes() == n
    assert A.number_boundary_edges() == 0
    assert {A.node_preference(i) for i in range(n)} == {"none"}

    # all host
    A.gpu_threshold = 2**62
    A.gpu_return_threshold = 2**62
    A.apply_residency_policy()
    assert A.device_resident_nodes() == 0
    assert A.number_boundary_edges() == 0
    assert {A.node_preference(i) for i in range(n)} == {"host"}

    # all device
    A.gpu_threshold = 1
    A.gpu_return_threshold = 1
    A.apply_residency_policy()
    assert A.device_resident_nodes() == n
    assert {A.node_preference(i) for i in range(n)} == {"device"}

    # and back off again: the stamps are cleared, which is what restores the
    # registry-free pure-device path
    A.gpu_threshold = 0
    A.apply_residency_policy()
    assert {A.node_preference(i) for i in range(n)} == {"none"}
    assert A.device_resident_nodes() == n


@requires_cuda
def test_cuda_ms_ttn_carries_the_same_policy():
    nset, nbose, chi = 3, 3, 4
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda")

    assert A.gpu_threshold == 0
    assert A.gpu_only()
    A.gpu_threshold = BAND[0]
    assert A.gpu_return_threshold == BAND[1]
    # a slice reads its parent's policy, which is where it is owned
    assert A.slice(0).gpu_threshold == BAND[0]
    assert A.slice(0).gpu_only() == A.gpu_only()

    A.gpu_threshold = 2**62
    A.gpu_return_threshold = 2**62
    A.apply_residency_policy()
    assert A.device_resident_nodes() == 0


@requires_cuda
def test_cuda_policy_is_not_serialised():
    """The thresholds are deliberately NOT in the cereal archive: a state
    reloaded on another machine (or with no GPU at all) comes back as the
    pure-device default rather than carrying a placement that may not suit
    where it landed."""
    A, _ = _case("cuda")
    A.gpu_threshold = 64
    A.gpu_return_threshold = 32
    B = pickle.loads(pickle.dumps(A))
    assert B.gpu_threshold == 0
    assert B.gpu_return_threshold == DEFAULT_RETURN_THRESHOLD


# ---------------------------------------------------------------------------
# 4. end to end: opting a band in does not change the physics
# ---------------------------------------------------------------------------


@requires_cuda
def test_cuda_placed_state_matches_the_default_dynamics():
    """A TDVP run on a state carrying the heterogeneous band reproduces the
    energies of one on an untouched (pure device) state - the policy opts a
    placement in, not a different physical result (see
    test_heterogeneous_residency_cpp.py::test_all_host_matches_pure_cuda for
    the analogous, more thorough C++-level check)."""
    from pyttn import matrix_element

    N, chi = 6, 6
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    sysinf, H = _tfim(N)

    A1 = _seeded_ttn(topo, "cuda", seed=3)
    h1 = sop_operator(H, A1, sysinf)
    sweep1 = tdvp(A1, h1, krylov_dim=8)
    sweep1.dt = 0.02
    sweep1.coefficient = -1.0j

    A2 = _seeded_ttn(topo, "cuda", seed=3)
    A2.gpu_threshold = BAND[0]
    A2.gpu_return_threshold = BAND[1]
    h2 = sop_operator(H, A2, sysinf)
    sweep2 = tdvp(A2, h2, krylov_dim=8)
    sweep2.dt = 0.02
    sweep2.coefficient = -1.0j
    assert not A2.gpu_only()

    mel1 = matrix_element(A1, nbuffers=1)
    mel2 = matrix_element(A2, nbuffers=1)
    for _ in range(3):
        sweep1.step(A1, h1)
        sweep2.step(A2, h2)
        e1 = complex(mel1(h1, A1))
        e2 = complex(mel2(h2, A2))
        assert abs(e1 - e2) < 1e-8, f"the placed state diverged from the default: {e1} vs {e2}"


@requires_cuda
def test_cuda_freed_host_state_restores_the_device_fast_path():
    """Host residency state does not outlive the objects that created it: a block freed inside a host scope is parked in
    the allocator's recycling cache together with its host mirror, and a parked mirror must not count as host state, or
    one host placed step would cost every later device only run of the process its registry free path."""
    import gc

    import pyttn
    import pyttn.ttnpp as tp

    cuda = tp.cuda

    def run(band):
        topo = ntreeBuilder.mps_tree([2] * 6, 6)
        sysinf, H = _tfim(6)
        A = _seeded_ttn(topo, "cuda", seed=3)
        if band:
            A.gpu_threshold = BAND[0]
            A.gpu_return_threshold = BAND[1]
        h = sop_operator(H, A, sysinf)
        sweep = tdvp(A, h, krylov_dim=8)
        sweep.dt = 0.02
        sweep.coefficient = -1.0j
        for _ in range(3):
            sweep.step(A, h)
        return cuda.residency_host_state_count()

    gc.collect()
    assert cuda.residency_host_state_count() == 0, "an earlier test left host residency state behind"

    assert run(band=True) > 0, "the placed run created no host state: the case no longer tests anything"
    gc.collect()
    after = cuda.residency_host_state_count()
    assert after == 0, f"host residency state outlived its owners (host_state_count = {after})"

    # and a device only run that follows takes the registry lock not once
    node_host_elements = pyttn.get_host_svd_costs()["node_host_elements"]
    pyttn.set_host_svd_costs(node_host_elements=0)
    cuda.residency_reset_stats()
    try:
        run(band=False)
    finally:
        pyttn.set_host_svd_costs(node_host_elements=node_host_elements)
    slow = cuda.residency_stats()["slow_resolutions"]
    assert slow == 0, f"a device only run after a host placed one took the registry lock {slow} times"


@requires_cuda
@pytest.mark.parametrize("placement", ["device", "mixed", "host"])
def test_cuda_tree_contractions_match_blas_for_every_placement(placement):
    """The rank three contractions of a tree (mean fields, two site terms) take a transpose free batched route when the scope
    of the node is the host and a single cutensor contraction otherwise.  In the mixed placement the tree has host nodes,
    device nodes and boundary edges between them, so contractions read operands whose valid copy is on the other side; the
    scope alone picks the route and the operands follow it.  Every placement must reproduce the blas backend."""
    from pyttn import matrix_element

    N, chi = 8, 6
    topo = ntreeBuilder.mlmctdh_tree([2] * N, 2, chi)
    sysinf, H = _tfim(N)

    def run(backend, configure=None):
        A = _seeded_ttn(topo, backend, seed=5)
        if configure is not None:
            configure(A)
        h = sop_operator(H, A, sysinf)
        sweep = tdvp(A, h, krylov_dim=8)
        sweep.dt = 0.02
        sweep.coefficient = -1.0j
        mel = matrix_element(A, nbuffers=1)
        energies = []
        for _ in range(3):
            sweep.step(A, h)
            energies.append(complex(mel(h, A)))
        return A, energies

    counts = sorted(set(node_element_counts(_seeded_ttn(topo, "blas", seed=5))))
    assert len(counts) > 1, "the tree needs nodes of different sizes for a mixed placement"

    def configure(A):
        if placement == "host":
            A.gpu_threshold = 2**62
            A.gpu_return_threshold = 2**62
        elif placement == "mixed":
            # nodes of at least the median size on the device, the smaller ones on the host
            A.gpu_threshold = counts[len(counts) // 2]
            A.gpu_return_threshold = counts[len(counts) // 2]
        A.apply_residency_policy()

    _, reference = run("blas")
    A, energies = run("cuda", configure)
    n = len(node_element_counts(_seeded_ttn(topo, "blas", seed=5)))
    if placement == "mixed":
        assert 0 < A.device_resident_nodes() < n
        assert A.number_boundary_edges() > 0
    elif placement == "host":
        assert A.device_resident_nodes() == 0
    else:
        assert A.device_resident_nodes() == n
    for e, r in zip(energies, reference):
        assert abs(e - r) < 1e-9, f"{placement} placement diverged from blas: {e} vs {r}"
