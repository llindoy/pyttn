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

"""Measured placement of a registered workload (pyttn.profile_placement): opt in, used once registered, below an explicit threshold."""

import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import pyttn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import reference_models as rm  # noqa: E402

pytestmark = pytest.mark.skipif("cuda" not in pyttn.available_backends(), reason="cuda backend not available in this build")

NSET, NBOSE, CHI = 4, 4, 8
NEVER = 2**62


@pytest.fixture(autouse=True)
def _keep_grouped_gemm_limits():
    # profile_placement sets the process's grouped gemm limits; the tests that follow keep the defaults
    previous = pyttn.ttnpp.cuda.get_grouped_gemm_limits()
    yield
    pyttn.ttnpp.cuda.set_grouped_gemm_limits(previous["max_dim"], previous["max_work"])


def _workload(chi0=CHI, backend="cuda"):
    from pyttn import multiset_sop_operator, ntreeBuilder

    modes, H = rm._holstein_ring(NSET, NBOSE)
    topo = ntreeBuilder.mps_tree([NBOSE] * NSET, chi0)
    cap = ntreeBuilder.mps_tree([NBOSE] * NSET, CHI)
    A = rm._ms_deterministic_state(NSET, NBOSE, topo, backend, capacity=cap if chi0 < CHI else None)
    return A, multiset_sop_operator(H, A, modes)


def _elements(A, i, reduce=max):
    return reduce(A[i][s].nelems(False) for s in range(NSET))


def _norms(A):
    return np.array([pyttn.ttn(A.slice(i)).norm() for i in range(NSET)])


def _sides(A):
    A.apply_residency_policy()
    return [A.node_side(i) for i in range(A.ntensors())]


def _weights(A, h, steps=3):
    from pyttn import tdvp

    sweep = tdvp(A, h, krylov_dim=8)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    out = []
    for _ in range(steps):
        sweep.step(A, h)
        out.append(np.real(np.asarray(A.set_weights())))
    return np.array(out)


def test_default_is_unchanged_without_registration():
    A, _ = _workload()
    assert A.placement_profile is None
    t = pyttn.get_host_svd_costs()["default_gpu_threshold"]
    assert A.gpu_threshold == int(t)
    # an unregistered state at capacity places each node by all of its sets together against the default threshold
    sides = _sides(A)
    for i, side in enumerate(sides):
        assert side == ("device" if _elements(A, i, sum) >= int(t) else "host")


def test_registered_profile_places_nodes():
    A, h = _workload()
    n = A.ntensors()
    A.orthogonalise()
    before = _norms(A)
    r = pyttn.profile_placement(A, h, 0.05, krylov_dim=8)
    # the measurement left the state alone (checked first: indexing the nodes below drops the orthogonality centre)
    np.testing.assert_allclose(_norms(A), before, atol=1e-14)
    assert r["chis"] == [0]
    assert len(r["device_from"]) == n and len(r["host_decomposition_upto"]) == n
    assert A.placement_profile == {"device_from": r["device_from"], "host_decomposition_upto": r["host_decomposition_upto"]}
    sides = _sides(A)
    for i in range(n):
        assert sides[i] == ("device" if _elements(A, i) >= r["device_from"][i] else "host")
    # a copy keeps it
    assert copy.copy(A).placement_profile == A.placement_profile


@pytest.mark.parametrize("where", [NEVER, 0, "mixed"])
def test_profiled_dynamics_match_blas(where):
    A, h = _workload()
    n = A.ntensors()
    if where == "mixed":
        A.placement_profile = {"device_from": [0 if i % 2 else NEVER for i in range(n)], "host_decomposition_upto": [NEVER if i % 3 else 0 for i in range(n)]}
    else:
        A.placement_profile = {"device_from": [where] * n, "host_decomposition_upto": [0] * n}
    expected = {NEVER: ["host"] * n, 0: ["device"] * n}.get(where)
    if expected is not None:
        assert _sides(A) == expected
    C, hc = _workload(backend="blas")
    np.testing.assert_allclose(_weights(A, h), _weights(C, hc), rtol=0, atol=1e-9)


def test_explicit_threshold_wins():
    A, _ = _workload()
    n = A.ntensors()
    A.placement_profile = {"device_from": [NEVER] * n, "host_decomposition_upto": [0] * n}
    assert not A.gpu_only()
    assert _sides(A) == ["host"] * n
    A.gpu_threshold = 0
    assert A.gpu_only()
    assert _sides(A) == ["none"] * n
    A.gpu_threshold = None
    assert _sides(A) == ["host"] * n
    A.placement_profile = None
    assert A.placement_profile is None
    with pytest.raises(Exception):
        A.placement_profile = {"device_from": [0], "host_decomposition_upto": [0]}


def test_adaptive_scan_reaches_capacity():
    A, h = _workload(chi0=2)
    before, chi = _norms(A), A.maximum_bond_dimension()
    r = pyttn.profile_placement(A, h, 0.05, krylov_dim=8, expansion="subspace", subspace_krylov_dim=4, subspace_neigs=2)
    assert r["chis"][0] == 0 and r["chis"][-1] == CHI and len(r["chis"]) >= 2
    np.testing.assert_allclose(_norms(A), before, atol=1e-14)
    assert A.maximum_bond_dimension() == chi


def test_pad_to_bond_dimension_keeps_the_state():
    A, _ = _workload(chi0=2)
    B = copy.copy(A)
    B.pad_to_bond_dimension(6)
    assert B.maximum_bond_dimension() == 6
    for i in range(NSET):
        a, b = pyttn.ttn(A.slice(i)), pyttn.ttn(B.slice(i))
        ov = complex(pyttn.matrix_element(a, b)(a, b))
        assert abs(ov - a.norm() ** 2) < 1e-10


def test_grouped_gemm_scan_sets_and_records_limits():
    cuda = pyttn.ttnpp.cuda
    previous = cuda.get_grouped_gemm_limits()
    C, hc = _workload()
    expected = _weights(C, hc)
    A, h = _workload()
    assert "grouped_gemm_limits" not in pyttn.profile_placement(A, h, 0.05, scan_grouped_gemm=False, krylov_dim=8)
    assert cuda.get_grouped_gemm_limits() == previous
    r = pyttn.profile_placement(A, h, 0.05, krylov_dim=8)
    assert len(r["grouped_gemm_times"]) == 4 and cuda.get_grouped_gemm_limits() == r["grouped_gemm_limits"]
    np.testing.assert_allclose(_weights(A, h), expected, rtol=0, atol=1e-10)
