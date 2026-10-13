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

"""A failing operator action is an error of the Krylov solvers, a breakdown of the iteration is not.

The exponential integrator falls back to the subspace built so far when the iteration fails numerically.  It used to
take an exception of the action for such a failure: the step then completed on a partial Krylov subspace, with a
wrong result and no error.
"""

import numpy as np
import pytest

from pyttn import ttnpp

N = 12
KRYLOV_DIM = 8
SOLVERS = ["expmv", "expmv_fixed_step", "arnoldi", "bicgstabl"]


def _hermitian(seed=3):
    # positive definite with a well separated spectrum, so that every solver converges on it
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    evals = np.linspace(0.5, 3.0, N)
    return (q * evals) @ q.conj().T, q, evals


def _vector(seed=5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    return x / np.linalg.norm(x)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("fail_at", [1, 2, 3, 5])
def test_failing_action_raises(solver, fail_at):
    H, _, _ = _hermitian()
    with pytest.raises(RuntimeError):
        ttnpp._krylov_action_probe(solver, H, _vector(), KRYLOV_DIM, fail_at)


@pytest.mark.parametrize("solver", ["expmv", "expmv_fixed_step"])
def test_expmv_without_failure(solver):
    H, q, evals = _hermitian()
    x0 = _vector()
    x, napplied = ttnpp._krylov_action_probe(solver, H, x0, N, 0)
    assert napplied > 0
    np.testing.assert_allclose(x, q @ (np.exp(-1j * evals) * (q.conj().T @ x0)), rtol=0, atol=1e-9)


def test_bicgstabl_without_failure():
    H, _, _ = _hermitian()
    b = _vector()
    x, napplied = ttnpp._krylov_action_probe("bicgstabl", H, b, KRYLOV_DIM, 0)
    assert napplied > 0
    np.testing.assert_allclose(H @ x, b, rtol=0, atol=1e-8)


def test_arnoldi_without_failure():
    H, q, evals = _hermitian()
    x, napplied = ttnpp._krylov_action_probe("arnoldi", H, _vector(), N, 0)
    assert napplied > 0
    assert abs(np.vdot(x, H @ x).real / np.vdot(x, x).real - evals[0]) < 1e-8


def test_expmv_true_breakdown_completes():
    # the start vector spans an invariant subspace of dimension 2: the iteration breaks down there and the result is exact
    H, q, evals = _hermitian()
    x0 = (q[:, 1] + 2.0 * q[:, 7]) / np.sqrt(5.0)
    x, napplied = ttnpp._krylov_action_probe("expmv", H, x0, KRYLOV_DIM, 0)
    assert 0 < napplied < KRYLOV_DIM
    np.testing.assert_allclose(x, q @ (np.exp(-1j * evals) * (q.conj().T @ x0)), rtol=0, atol=1e-10)
