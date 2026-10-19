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

"""The batched subspace expansion contractions of the cuda backend against blas.

On cuda the projections of the two site variance terms and the action of the variance operator in the expansion eigensolver
run as grouped gemms: the small contractions of a stage in one kernel launch, the large ones term by term through tensordot.
An adaptive multiset run whose sets grow to different bond dimensions (so that the cross-set terms carry the bond dimension of
their source set, not of their row set) must follow the blas run under every routing: the default limits, every contraction on
the grouped kernel, and none of them (the term by term path).  Spawning is threshold based and the routes round differently, so
a borderline direction may flip: the bond dimensions may differ by one function.  Each route is compared tightly with the term
by term cuda run, and more loosely with blas, from which the term by term cuda run itself drifts by about 1e-6 on the tree.
"""

import functools
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_utils import requires_cuda  # noqa: E402

from pyttn import boson_mode, matrix_element, ms_sop_operator, ms_ttn, multiset_SOP, ntreeBuilder, sOP, system_modes, tdvp, ttnpp  # noqa: E402

NSET = 4
NMODE = 6
NBOSE = 4
CHI0 = 2
CHI = 10
NSTEPS = 8

# the default limits, every contraction on the grouped kernel, and every contraction term by term
LIMITS = {
    "default": (64, 1 << 18),
    "kernel": (1 << 30, 1 << 62),
    "termwise": (0, 0),
}


@pytest.fixture
def limits():
    """Set the cuda grouped gemm limits by name, restoring them afterwards."""
    saved = ttnpp.cuda.get_grouped_gemm_limits()

    def set_limits(name):
        max_dim, max_work = LIMITS[name]
        ttnpp.cuda.set_grouped_gemm_limits(max_dim=max_dim, max_work=max_work)

    yield set_limits
    ttnpp.cuda.set_grouped_gemm_limits(max_dim=saved["max_dim"], max_work=saved["max_work"])


def _model():
    """Diagonal blocks with local, hopping and displacement terms; nearest-neighbour set couplings with an operator part."""
    modes = system_modes(NMODE)
    for j in range(NMODE):
        modes[j] = boson_mode(NBOSE)
    H = multiset_SOP(NSET, NMODE)
    for i in range(NSET):
        a = i % NMODE
        b = (i + 3) % NMODE
        H[i, i] += 0.2 * (i + 1)
        for j in range(NMODE):
            H[i, i] += (1.0 + 0.1 * j) * sOP("n", j)
        H[i, i] += 0.5 * (sOP("adag", a) + sOP("a", a))
        H[i, i] += 0.2 * (sOP("adag", a) * sOP("a", b) + sOP("adag", b) * sOP("a", a))
        k = (i + 1) % NSET
        c = (2 * i + 1) % NMODE
        for row, col in ((i, k), (k, i)):
            H[row, col] += -0.6 + 0.3 * (sOP("adag", c) + sOP("a", c))
            H[row, col] += 0.1 * sOP("n", a) * (sOP("adag", NMODE - 1) + sOP("a", NMODE - 1))
    return modes, H


def _topology(tree, chi):
    dims = [NBOSE] * NMODE
    return ntreeBuilder.mlmctdh_tree(dims, 2, chi) if tree else ntreeBuilder.mps_tree(dims, chi)


def _run(backend, tree):
    modes, H = _model()
    A = ms_ttn(NSET, _topology(tree, CHI0), _topology(tree, CHI), dtype=np.complex128, backend=backend)
    coefficients = np.zeros(NSET)
    coefficients[0] = 0.8
    coefficients[2] = 0.6
    A.set_state(coefficients, [[0] * NMODE for _ in range(NSET)])
    h = ms_sop_operator(H, A, modes)
    mel = matrix_element(A, nbuffers=1)

    sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=2)
    sweep.spawning_threshold = 1e-5
    sweep.unoccupied_threshold = -1.0
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.05
    sweep.coefficient = -1.0j

    weights, energies, bonds = [], [], []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        weights.append(np.asarray(A.set_weights(), dtype=float))
        energies.append(complex(mel(h, A)))
        bonds.append([int(x) for x in A.maximum_bond_dimension_per_set()])
    return np.array(weights), np.array(energies), np.array(bonds)


@functools.lru_cache(maxsize=None)
def _blas_run(tree):
    """The blas reference, shared by the routes."""
    return _run("blas", tree)


@functools.lru_cache(maxsize=None)
def _termwise_run(tree):
    """The cuda run with every contraction term by term (the unbatched numerics), shared by the routes."""
    saved = ttnpp.cuda.get_grouped_gemm_limits()
    ttnpp.cuda.set_grouped_gemm_limits(max_dim=LIMITS["termwise"][0], max_work=LIMITS["termwise"][1])
    try:
        return _run("cuda", tree)
    finally:
        ttnpp.cuda.set_grouped_gemm_limits(max_dim=saved["max_dim"], max_work=saved["max_work"])


@requires_cuda
@pytest.mark.parametrize("route", list(LIMITS))
@pytest.mark.parametrize("tree", [False, True], ids=["mps", "tree"])
def test_batched_expansion_cuda_matches_blas(tree, route, limits):
    w_cpu, e_cpu, b_cpu = _blas_run(tree)
    w_ref, e_ref, b_ref = _termwise_run(tree)
    limits(route)
    w_gpu, e_gpu, b_gpu = _run("cuda", tree)

    # the scenario: the sets spawn, and to different bond dimensions
    assert b_cpu[-1].max() > CHI0, b_cpu
    assert any(len(set(row)) > 1 for row in b_cpu), b_cpu

    np.testing.assert_allclose(np.sum(w_gpu, axis=1), 1.0, atol=1e-8)

    # against the term by term cuda run the batching only reorders sums
    assert np.max(np.abs(b_gpu - b_ref)) <= 1, (b_gpu, b_ref)
    np.testing.assert_allclose(w_gpu, w_ref, rtol=0, atol=1e-10)
    np.testing.assert_allclose(e_gpu, e_ref, rtol=0, atol=1e-10)

    # against blas: on the tree the term by term cuda weights already drift from blas by about 1e-6 over the run
    assert np.max(np.abs(b_gpu - b_cpu)) <= 1, (b_gpu, b_cpu)
    np.testing.assert_allclose(w_gpu, w_cpu, rtol=0, atol=1e-5)
    np.testing.assert_allclose(e_gpu, e_cpu, rtol=0, atol=1e-6)
