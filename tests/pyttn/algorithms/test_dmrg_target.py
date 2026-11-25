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

import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy
import pickle

import numpy as np
import pytest

from pyttn import DMRG, SOP, eigenvalue_target, ntreeBuilder, sOP, sop_operator, system_modes, tls_mode, ttn

# The target selects which eigenvalue of the local effective operator each DMRG update keeps.  These tests check it
# against exact diagonalisation of a small transverse field Ising chain, with and without a non-Hermitian damping term.

N = 6


def _model(gamma=0.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -1.0 * sOP("sx", i)
        if gamma != 0.0:
            H += -1.0j * gamma * (i + 1) * sOP("sz", i)
    for i in range(N - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _run(target, expansion="onesite", gamma=0.0, nsweep=30, seed=3):
    sysinf, H = _model(gamma)
    A = ttn(ntreeBuilder.mps_tree([2] * N, 8), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)
    sweep = DMRG(A, h, expansion=expansion, krylov_dim=12, target=target)
    for _ in range(nsweep):
        sweep(A, h)
    return complex(sweep.E()), sweep, np.linalg.eigvals(np.array(H.todense(sysinf)))


def test_default_target_is_smallest_real():
    sysinf, H = _model()
    A = ttn(ntreeBuilder.mps_tree([2] * N, 8), dtype=np.complex128)
    A.random()
    sweep = DMRG(A, sop_operator(H, A, sysinf))
    assert sweep.target == eigenvalue_target.smallest_real


@pytest.mark.parametrize("expansion", ["onesite", "subspace"])
def test_largest_real_targets_top_of_hermitian_spectrum(expansion):
    E, sweep, w = _run("largest_real", expansion)
    assert sweep.target == eigenvalue_target.largest_real
    np.testing.assert_allclose(E.real, np.max(w.real), rtol=1e-10, atol=1e-10)


def test_smallest_real_targets_ground_state():
    E, _, w = _run(eigenvalue_target.smallest_real)
    np.testing.assert_allclose(E.real, np.min(w.real), rtol=1e-10, atol=1e-10)


def test_largest_real_on_non_hermitian_operator():
    E, _, w = _run("largest_real", gamma=0.05)
    expected = w[np.argmax(w.real)]
    np.testing.assert_allclose(E, expected, rtol=1e-8, atol=1e-8)


def test_target_survives_clear_copy_and_pickle():
    _, sweep, _ = _run("largest_real", nsweep=1)
    assert copy.deepcopy(sweep).target == eigenvalue_target.largest_real
    assert pickle.loads(pickle.dumps(sweep)).target == eigenvalue_target.largest_real
    sweep.clear()
    assert sweep.target == eigenvalue_target.largest_real
