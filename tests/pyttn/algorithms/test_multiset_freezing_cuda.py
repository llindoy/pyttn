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

"""Multiset TDVP on the cuda backend against blas.

The cuda backend batches the sparse terms of the multiset branch site action,
every term of the bond and leaf actions (the leaf ones through dense copies of
their dense, diagonal and sparse site operators), and the sparse terms of the
single particle and mean field updates.  Freezing restricts them to some
sets (zero-size blocks for the frozen ones, a source term for the read-only
ones), and a tree whose nodes have three children gives chains of three steps
with the free leg of a mean field update in the middle; in every case the set
weights must follow the blas run, both under the default placement and with
every node on the device.
"""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_models import _holstein_ring, _ms_deterministic_state  # noqa: E402

from pyttn import boson_mode, ms_sop_operator, multiset_SOP, ntreeBuilder, sOP, system_modes, tdvp  # noqa: E402

NSET = 6
NBOSE = 4
CHI_MAX = 6
NSTEPS = 6


def _mixed_operator_model(nset, nbose):
    """Dense (displacement), diagonal (n) and sparse (q, a, adag) site operators, within and across sets, with energy shifts."""
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)
    H = multiset_SOP(nset, nset)
    for i in range(nset):
        H[i, i] += 0.1 * i
        for j in range(nset):
            H[i, i] += (1.0 + 0.1 * j) * sOP("n", j)
        H[i, i] += 0.4 * (sOP("disp(0.3)", i) + sOP("disp(-0.3)", i))
        H[i, i] += 0.5 * (sOP("adag", i) + sOP("a", i))
        j = (i + 1) % nset
        k = (i + 2) % nset
        H[i, j] += -1.0 + 0.3 * sOP("q", k) + 0.2 * (sOP("disp(0.2)", i) + sOP("disp(-0.2)", i))
        H[j, i] += -1.0 + 0.3 * sOP("q", k) + 0.2 * (sOP("disp(0.2)", i) + sOP("disp(-0.2)", i))
        H[i, j] += 0.1 * sOP("n", j) * sOP("q", k)
        H[j, i] += 0.1 * sOP("n", j) * sOP("q", k)
    return modes, H


def _weights(backend, topo=None, adaptive=True, model=_holstein_ring, nbose=NBOSE, device=False, krylov_dim=8):
    modes, H = model(NSET, nbose)
    topo = ntreeBuilder.mps_tree([nbose] * NSET, CHI_MAX) if topo is None else topo
    A = _ms_deterministic_state(NSET, nbose, topo, backend, populated_set=NSET // 2)
    if device:
        A.gpu_threshold = 0
    h = ms_sop_operator(H, A, modes)
    if adaptive:
        sweep = tdvp(
            A, h, expansion="subspace", krylov_dim=krylov_dim, subspace_krylov_dim=4, freeze_sets=True,
            freeze_weight_absolute_tolerance=1e-6, freeze_predicted_absolute_tolerance=1e-6, freeze_estimator_actions=1,
        )
        sweep.spawning_threshold = 1e-4
        sweep.unoccupied_threshold = 1e-5
        sweep.minimum_unoccupied = 1
    else:
        sweep = tdvp(A, h, krylov_dim=krylov_dim)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    out = []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        out.append(np.asarray(A.set_weights(), dtype=float))
    return np.asarray(out)


@requires_cuda
def test_set_freezing_cuda_matches_blas():
    cpu = _weights("blas")
    gpu = _weights("cuda")
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-10)


@requires_cuda
def test_three_child_tree_cuda_matches_blas():
    topo = ntreeBuilder.mlmctdh_tree([NBOSE] * NSET, 3, CHI_MAX)
    cpu = _weights("blas", topo, adaptive=False)
    gpu = _weights("cuda", topo, adaptive=False)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-10)


@requires_cuda
def test_fixed_bond_dimension_cuda_matches_blas():
    cpu = _weights("blas", adaptive=False)
    gpu = _weights("cuda", adaptive=False)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-10)


# leaves of more states than their bond keeps, so that they are not saturated and their site action runs
LEAF_NBOSE = 8
LEAF_CHI = 4


@requires_cuda
def test_mixed_leaf_operators_cuda_matches_blas():
    topo = ntreeBuilder.mps_tree([LEAF_NBOSE] * NSET, LEAF_CHI)
    cpu = _weights("blas", topo, adaptive=False, model=_mixed_operator_model, nbose=LEAF_NBOSE)
    gpu = _weights("cuda", topo, adaptive=False, model=_mixed_operator_model, nbose=LEAF_NBOSE)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-10)


@requires_cuda
def test_adaptive_unsaturated_leaves_cuda_matches_blas():
    # sets without storage at a leaf must not be viewed when the batched leaf action sizes its operators
    topo = ntreeBuilder.mps_tree([LEAF_NBOSE] * NSET, LEAF_CHI)
    cpu = _weights("blas", topo, model=_mixed_operator_model, nbose=LEAF_NBOSE)
    gpu = _weights("cuda", topo, model=_mixed_operator_model, nbose=LEAF_NBOSE)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-9)


@requires_cuda
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("children", [2, 3])
def test_all_device_matches_blas(adaptive, children):
    # every node on the device, with adapting and freezing sets changing the batched plans between steps
    topo = ntreeBuilder.mps_tree([NBOSE] * NSET, CHI_MAX) if children == 2 else ntreeBuilder.mlmctdh_tree([NBOSE] * NSET, 3, CHI_MAX)
    cpu = _weights("blas", topo, adaptive=adaptive, krylov_dim=16)
    gpu = _weights("cuda", topo, adaptive=adaptive, krylov_dim=16, device=True)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-9)


@requires_cuda
def test_all_device_mixed_leaf_operators_matches_blas():
    topo = ntreeBuilder.mps_tree([LEAF_NBOSE] * NSET, LEAF_CHI)
    cpu = _weights("blas", topo, model=_mixed_operator_model, nbose=LEAF_NBOSE, krylov_dim=16)
    gpu = _weights("cuda", topo, model=_mixed_operator_model, nbose=LEAF_NBOSE, krylov_dim=16, device=True)
    np.testing.assert_allclose(np.sum(gpu, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-9)
