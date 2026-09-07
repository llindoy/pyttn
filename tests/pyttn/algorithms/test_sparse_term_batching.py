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

"""Unit G3.2: the branch Krylov action of a SPARSE sop_operator evaluated over
term chunks (``site_action_branch_helper::apply_chunk``) agrees with exact
diagonalisation and with the per-term path at every ``PYTTN_TERM_BATCH_SIZE``,
for one and several opsum workers.  Same harness as test_dense_term_batching.py,
with a term list that gives the branch nodes several sub-terms per contraction
pattern so that a chunk of >= 4 members actually reaches the batched primitive.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import backends  # noqa: E402

from pyttn import (  # noqa: E402
    SOP,
    dmrg,
    matrix_element,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)

N_SITES = 6
_TOPO_EXACT = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"
_TOPO3_EXACT = "(1(4(2)(2))(4(2)(2))(4(2)(2)))"
_TOPO3_SMALL = "(1(2(2)(2))(2(2)(2))(2(2)(2)))"
_TOPO3_CAP = "(1(6(2)(2))(6(2)(2))(6(2)(2)))"

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_MATS = {"sx": SX, "sy": SY, "sz": SZ}

#: Enough cross-cut terms that the root of either topology sees >= 8 sub-terms
#: sharing one contraction pattern (both children non-identity).
_TERMS = [
    (-0.83, {0: "sx"}),
    (-0.41, {1: "sx"}),
    (0.62, {2: "sx"}),
    (-1.17, {3: "sx"}),
    (0.29, {4: "sx"}),
    (-0.55, {5: "sx"}),
    (-1.00, {0: "sz", 1: "sz"}),
    (0.74, {1: "sz", 2: "sz"}),
    (-0.38, {2: "sz", 3: "sz"}),
    (0.91, {3: "sz", 4: "sz"}),
    (-0.66, {4: "sz", 5: "sz"}),
    (0.47, {0: "sz", 4: "sz"}),
    (-0.23, {1: "sx", 5: "sx"}),
    (0.31, {0: "sx", 2: "sz", 5: "sz"}),
    (0.19, {2: "sz", 4: "sx"}),
    (-0.27, {3: "sx", 5: "sz"}),
    (0.35, {1: "sz", 4: "sz"}),
    (-0.12, {0: "sx", 5: "sx"}),
    (0.22, {3: "sz", 4: "sx"}),
    (0.16, {2: "sx", 5: "sx"}),
    (-0.14, {1: "sy", 4: "sy"}),
    (0.21, {0: "sy", 5: "sy"}),
    (-0.18, {2: "sy", 3: "sy"}),
    (0.11, {0: "sz", 1: "sx", 4: "sz"}),
    (-0.09, {1: "sz", 3: "sz", 5: "sx"}),
]

_BATCH_SIZES = [None, 1, 8, 32]


def _kron(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _exact_ground_energy():
    dim = 2**N_SITES
    H = np.zeros((dim, dim), dtype=complex)
    for coeff, sites in _TERMS:
        H += coeff * _kron([_MATS[sites[k]] if k in sites else I2 for k in range(N_SITES)])
    return float(np.min(np.linalg.eigvalsh(H)))


def _sop_and_modes():
    sysinf = system_modes(N_SITES)
    for i in range(N_SITES):
        sysinf[i] = tls_mode()
    H = SOP(N_SITES)
    for coeff, sites in _TERMS:
        term = None
        for site in sorted(sites):
            op = sOP(sites[site], site)
            term = op if term is None else term * op
        H += coeff * term
    return H, sysinf


def _sparse_operator(A, sysinf):
    H, _ = _sop_and_modes()
    return sop_operator(H, A, sysinf)


def _set_batch(monkeypatch, batch_size):
    if batch_size is None:
        monkeypatch.delenv("PYTTN_TERM_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("PYTTN_TERM_BATCH_SIZE", str(batch_size))


def _fresh_state(topo, backend):
    A = ttn(topo, dtype=np.complex128, backend=backend)
    A.set_seed(20260907)
    A.random()
    A.normalise()
    return A


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("topo", [_TOPO_EXACT, _TOPO3_EXACT])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_sparse_dmrg_energy_matches_exact_and_is_batch_size_invariant(backend, topo, num_threads, monkeypatch):
    """One site DMRG on a sparse operator reaches the exact ground state at every term_batch_size and worker count."""
    _, sysinf = _sop_and_modes()
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = _fresh_state(topo, backend)
        H = _sparse_operator(A, sysinf)
        mel = matrix_element(A, nbuffers=1)
        sweep = dmrg(A, H, krylov_dim=16, num_threads=num_threads)
        for _ in range(40):
            sweep(A, H)
        energies[batch_size] = float(np.real(complex(mel(H, A))))
        assert abs(energies[batch_size] - E_exact) < 1e-9, (
            f"{backend}, term_batch_size={batch_size!r}, num_threads={num_threads}: dmrg energy {energies[batch_size]!r} != exact {E_exact!r}"
        )

    baseline = energies[_BATCH_SIZES[0]]
    for batch_size, E in energies.items():
        assert abs(E - baseline) < 1e-10, f"{backend}: term_batch_size={batch_size!r} energy {E!r} != term_batch_size=None energy {baseline!r}"


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("num_threads", [1, 4])
def test_sparse_tdvp_trace_is_batch_size_invariant(backend, num_threads, monkeypatch):
    """A short one site TDVP trace on a sparse operator gives the same energy trajectory at every term_batch_size."""
    _, sysinf = _sop_and_modes()

    trajectories = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = _fresh_state(_TOPO_EXACT, backend)
        H = _sparse_operator(A, sysinf)
        mel = matrix_element(A, nbuffers=1)
        sweep = tdvp(A, H, krylov_dim=12, num_threads=num_threads)
        dt = 0.02
        trace = []
        for _ in range(8):
            sweep(A, H, dt)
            trace.append(complex(mel(H, A)))
        trajectories[batch_size] = np.array(trace)

    baseline = trajectories[_BATCH_SIZES[0]]
    for batch_size, trace in trajectories.items():
        diff = float(np.max(np.abs(trace - baseline)))
        assert diff < 1e-10, f"{backend}: term_batch_size={batch_size!r} tdvp trace != term_batch_size=None trace (max diff {diff:.3e})"


@pytest.mark.parametrize("backend", backends())
def test_sparse_adaptive_dmrg_energy_is_batch_size_invariant(backend, monkeypatch):
    """Subspace-expansion DMRG on a sparse operator reaches the exact ground state at every term_batch_size."""
    _, sysinf = _sop_and_modes()
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = ttn(_TOPO3_SMALL, _TOPO3_CAP, dtype=np.complex128, backend=backend)
        A.set_seed(20260907)
        A.random()
        A.normalise()
        H = _sparse_operator(A, sysinf)
        mel = matrix_element(A, nbuffers=1)
        sweep = dmrg(A, H, krylov_dim=16, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=6)
        sweep.spawning_threshold = 1e-8
        sweep.minimum_unoccupied = 0
        for _ in range(40):
            sweep(A, H)
        energies[batch_size] = float(np.real(complex(mel(H, A))))
        assert abs(energies[batch_size] - E_exact) < 1e-8, (
            f"{backend}, term_batch_size={batch_size!r}: adaptive dmrg energy {energies[batch_size]!r} != exact {E_exact!r}"
        )
