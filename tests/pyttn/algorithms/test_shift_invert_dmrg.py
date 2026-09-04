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

import numpy as np
import pytest

from pyttn import (
    SOP,
    ShiftInvertDMRG,
    SubspaceExpansionShiftInvertDMRG,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tls_mode,
    ttn,
)

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import assert_scalars_agree, max_bond, requires_cuda  # noqa: E402

# Shift-invert DMRG targets the eigenvalue nearest -shift by applying
# (H_eff + shift)^-1 through a BiCGSTAB(l) solve at every local update, so unlike
# the extremal solvers it can reach eigenvalues buried in the middle of the
# spectrum.  These tests pin that behaviour against exact diagonalisation of a
# small transverse field Ising chain, and check the cuda backend reproduces it.

N = 8


def _tfim(J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _exact_spectrum():
    sysinf, H = _tfim()
    return np.linalg.eigvalsh(np.array(H.todense(sysinf)))


def _run_shift_invert(shift, backend, chi=32, nsweep=25, seed=1, tol=1e-8):
    sysinf, H = _tfim()
    A = ttn(ntreeBuilder.mps_tree([2] * N, chi), dtype=np.complex128, backend=backend)
    A.set_seed(seed)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)

    sweep = ShiftInvertDMRG(A, h, krylov_dim=10)
    sweep.shift = shift
    # The solver tolerance has to sit above the shifted system's achievable floor, which
    # is backend dependent (cuda's is about a decade looser than blas's).  Below it the
    # solve stalls in floating point noise - see
    # test_shift_invert_survives_an_unachievable_solver_tolerance.
    sweep.linear_solver_tol = tol
    sweep.linear_solver_max_iter = 2000
    # This test pins the DEVICE path against the cpu one, so it asks for the
    # pure-device placement explicitly rather than inheriting it from a default
    # (which is 0, but is the user's to change).  The heterogeneous placement of
    # the same solve is covered by test_heterogeneous_residency_cpp.py
    # ::test_shift_invert_all_host_matches_pure_device, at this same tolerance.
    if hasattr(sweep, "gpu_threshold"):
        sweep.gpu_threshold = 0

    for _ in range(nsweep):
        sweep(A, h)
    return float(np.real(complex(sweep.E())))


def _run_adaptive_shift_invert(shift, backend, chi0=4, chi=32, nsweep=25, seed=1):
    sysinf, H = _tfim()
    A = ttn(
        ntreeBuilder.mps_tree([2] * N, chi0),
        ntreeBuilder.mps_tree([2] * N, chi),
        dtype=np.complex128,
        backend=backend,
    )
    A.set_seed(seed)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)

    sweep = SubspaceExpansionShiftInvertDMRG(A, h, krylov_dim=10, subspace_krylov_dim=10, subspace_neigs=4)
    sweep.shift = shift
    sweep.linear_solver_tol = 1e-8
    sweep.linear_solver_max_iter = 2000
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    # This test pins the DEVICE path against the cpu one, so it asks for the
    # pure-device placement explicitly rather than inheriting it from a default
    # (which is 0, but is the user's to change).  The heterogeneous placement of
    # the same solve is covered by test_heterogeneous_residency_cpp.py
    # ::test_shift_invert_all_host_matches_pure_device, at this same tolerance.
    if hasattr(sweep, "gpu_threshold"):
        sweep.gpu_threshold = 0

    for _ in range(nsweep):
        sweep(A, h)
    return float(np.real(complex(sweep.E()))), max_bond(A)


@pytest.mark.parametrize("shift", [2.0, -3.0])
def test_shift_invert_targets_interior_eigenvalue(shift):
    """The converged eigenvalue is the one nearest -shift, not the extremal one."""
    w = _exact_spectrum()
    expected = w[np.argmin(np.abs(w + shift))]

    E = _run_shift_invert(shift, "blas")

    assert abs(E - expected) < 1e-8, f"shift={shift}: got {E}, nearest exact eigenvalue is {expected}"
    # and it is genuinely interior - otherwise this would not be testing anything
    # the standard extremal solver could not already do
    assert abs(expected - w[0]) > 1.0


def test_shift_invert_adaptive_matches_fixed_chi():
    """Growing the bond dimension by subspace expansion reaches the same eigenvalue."""
    w = _exact_spectrum()
    expected = w[np.argmin(np.abs(w + 2.0))]

    E, bond = _run_adaptive_shift_invert(2.0, "blas")

    assert bond > 4, "subspace expansion did not grow the bond dimension"
    assert abs(E - expected) < 1e-8


@requires_cuda
@pytest.mark.parametrize("shift", [2.0, -3.0])
def test_shift_invert_cuda_matches_cpu(shift):
    cpu = _run_shift_invert(shift, "blas")
    gpu = _run_shift_invert(shift, "cuda")
    assert_scalars_agree(cpu, gpu, 1e-8, f"shift-invert eigenvalue (shift={shift})")


@requires_cuda
def test_shift_invert_adaptive_cuda_matches_cpu():
    cpu_E, cpu_bond = _run_adaptive_shift_invert(2.0, "blas")
    gpu_E, gpu_bond = _run_adaptive_shift_invert(2.0, "cuda")
    assert_scalars_agree(cpu_E, gpu_E, 1e-8, "adaptive shift-invert eigenvalue")
    # loose on purpose - the backends spawn expansion vectors from different generators,
    # see test_backend_parity_cuda.test_subspace_expansion_cuda_matches_cpu
    assert abs(cpu_bond - gpu_bond) <= 2, f"bond dimensions differ by more than rounding: cpu {cpu_bond} vs gpu {gpu_bond}"


def test_shift_invert_survives_an_unachievable_solver_tolerance():
    """Asking for a tolerance the shifted system cannot reach must not poison the state.

    With require_converged_solves left False the engine keeps the best iterate, and a
    solve that stalled at the floating point noise floor can return a non-finite one.
    That used to propagate into the tensor and turn every later sweep's eigenvalue into
    nan; the engine now discards a non-finite iterate instead.
    """
    E = _run_shift_invert(2.0, "blas", nsweep=12, tol=1e-14)
    assert np.isfinite(E), "an unachievable solver tolerance produced a non-finite eigenvalue"


def test_shift_invert_reports_unconverged_solves_when_asked():
    """The same situation raises a clear, actionable error when the caller opts in."""
    sysinf, H = _tfim()
    A = ttn(ntreeBuilder.mps_tree([2] * N, 32), dtype=np.complex128)
    A.set_seed(1)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)

    sweep = ShiftInvertDMRG(A, h, krylov_dim=10)
    sweep.shift = 2.0
    sweep.linear_solver_tol = 1e-14
    sweep.linear_solver_max_iter = 200
    sweep.require_converged_solves = True

    with pytest.raises(RuntimeError):
        for _ in range(12):
            sweep(A, h)
