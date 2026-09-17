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

import sys

import copy
import numpy as np
import pytest

from pyttn import (
    SOP,
    dmrg,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import assert_scalars_agree, identical_states, max_bond, requires_cuda  # noqa: E402

# cpu/gpu parity for the algorithms that were already cuda-instantiated but had no gpu
# test at all: tdvp, subspace-expansion bond adaptation, and krylov_initialise.
# "Already instantiated" only means it compiles - these check it computes.
#
# Every comparison starts from byte-identical states (see backend_utils.identical_states):
# the backends draw random numbers from different generators, so A.random() with a shared
# seed would compare two different states rather than the two backends.

N = 8
DIMS = [2] * N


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


def _dmrg_energy(A, nsweep=10):
    sysinf, H = _tfim()
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=10)
    for _ in range(nsweep):
        sweep(A, h)
    return float(np.real(complex(sweep.E())))


def _tdvp_trajectory(A, nstep=8, dt=0.02):
    sysinf, H = _tfim()
    h = sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)
    sweep = tdvp(A, h, krylov_dim=10)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    out = []
    for _ in range(nstep):
        sweep.step(A, h)
        out.append(complex(mel(h, A)))
    return out


def _adaptive_dmrg(A, nsweep=15):
    sysinf, H = _tfim()
    h = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h, krylov_dim=10, expansion="subspace", subspace_krylov_dim=10, subspace_neigs=4)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    for _ in range(nsweep):
        sweep(A, h)
    return float(np.real(complex(sweep.E()))), max_bond(A)


@requires_cuda
def test_dmrg_cuda_matches_cpu_from_identical_states():
    states = identical_states(ntreeBuilder.mps_tree(DIMS, 16))
    cpu = _dmrg_energy(states["blas"])
    gpu = _dmrg_energy(states["cuda"])
    assert_scalars_agree(cpu, gpu, 1e-8, "dmrg ground state energy")


@requires_cuda
def test_tdvp_cuda_matches_cpu():
    """A real-time trajectory, compared step by step on the shared time grid."""
    states = identical_states(ntreeBuilder.mps_tree(DIMS, 16))
    cpu = _tdvp_trajectory(states["blas"])
    gpu = _tdvp_trajectory(states["cuda"])
    assert_scalars_agree(cpu, gpu, 1e-8, "tdvp <H> trajectory")


@requires_cuda
def test_subspace_expansion_cuda_matches_cpu():
    """Bond-dimension adaptation: both the converged energy and the bond dimensions the
    expansion grows to must agree."""
    states = identical_states(
        ntreeBuilder.mps_tree(DIMS, 4),
    )
    # rebuild with a capacity tree so expansion has somewhere to grow into
    cpu_E, cpu_bond = _adaptive_dmrg(_with_capacity(states, "blas"))
    gpu_E, gpu_bond = _adaptive_dmrg(_with_capacity(states, "cuda"))
    assert cpu_bond > 4, "subspace expansion did not grow the bond dimension"
    assert_scalars_agree(cpu_E, gpu_E, 1e-6, "adaptive dmrg energy")

    # The bond dimensions are compared loosely on purpose.  Expansion spawns random
    # orthogonal vectors, and the two backends draw them from different generators
    # (mt19937 vs curand), so which marginal directions clear the spawning threshold can
    # differ by one or two even though both runs converge to the same energy.  Identical
    # bond profiles are not achievable across backends and asserting them would make this
    # test flaky rather than strict.
    assert abs(cpu_bond - gpu_bond) <= 2, f"bond dimensions differ by more than rounding: cpu {cpu_bond} vs gpu {gpu_bond}"


def _with_capacity(states, backend, chi0=4, chi=32):
    """Copy the cpu state's tensors into a fresh state, on the requested backend, that has
    room to expand.  The source is always the cpu state: as_matrix() on a cuda node does not
    hand back a numpy array of the right scalar type, and reading it back is not the point -
    the cpu tensors are the common reference both backends start from."""
    src = states["blas"]
    A = ttn(
        ntreeBuilder.mps_tree(DIMS, chi0),
        ntreeBuilder.mps_tree(DIMS, chi),
        dtype=np.complex128,
        backend=backend,
    )

    def rec(node, path):
        A.at(path).set_matrix(np.array(src.at(path).as_matrix(), copy=True))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(src.node(0), [])
    return A


@requires_cuda
def test_krylov_initialise_cuda_matches_cpu():
    """Bond dimensions are integers (exact comparison); the state itself must be preserved on both backends."""
    from pyttn import matrix_element
    from pyttn.ttnpp import krylov_initialise
    from pyttn.ttnpp.cuda import krylov_initialise as krylov_initialise_cuda

    sysinf, H = _tfim()
    states = identical_states(ntreeBuilder.mps_tree(DIMS, 2), capacity=ntreeBuilder.mps_tree(DIMS, 16))
    out = {}
    for backend, init in (("blas", krylov_initialise), ("cuda", krylov_initialise_cuda)):
        A = states[backend]
        psi0 = copy.deepcopy(A)
        h = sop_operator(H, A, sysinf)
        init(A, h, 0.05, order=2)
        mel = matrix_element(A)
        out[backend] = (str(A.bond_dimensions()), abs(mel(A, psi0)), A.norm())

    assert out["blas"][0] == out["cuda"][0], f"bond dimensions differ:\ncpu {out['blas'][0]}\ngpu {out['cuda'][0]}"
    for backend in ("blas", "cuda"):
        assert abs(out[backend][1] - 1.0) < 1e-10
        assert abs(out[backend][2] - 1.0) < 1e-10
