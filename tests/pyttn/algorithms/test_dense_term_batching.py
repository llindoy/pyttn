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

"""Oracle coverage for the dense-section batched Kronecker product (unit G3.1).

``PYTTN_TERM_BATCH_SIZE`` (read fresh by ``default_term_batch_size()`` at every
``parameter_list`` construction - see ``matrix_element_buffer.hpp``) is the only
lever that reaches the new batched code path today; the Python kwarg is G4.
Every algorithm object below is therefore built AFTER ``monkeypatch.setenv``,
so it picks up the value under test.  The dense operator itself comes from
``to_dense_ttno()`` (not ``ttn_to_sop()``, which is blas-only) so the whole file
runs on both backends: it turns an ordinary sparse ``sop_operator`` - built from
a symbolic ``SOP`` with a known exact spectrum - into an operator that carries a
dense section at every branch node, the ONLY way sop_environment's dense-section
engine (spf/mf/Krylov) or the two site variance's dense routines are reached.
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
    to_dense_ttno,
    ttn,
)

N_SITES = 6

#: Bond dimensions here are exactly the Schmidt ranks of the full 2**6 space, so
#: the TTN manifold IS the whole Hilbert space - see test_mean_field_tensordot.py,
#: which this topology and term list are copied from.
_TOPO_EXACT = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"
_TOPO_SMALL = "(1(2(2(2)(2))(2(2)(2)))(2(2)(2)))"
_TOPO_CAP = "(1(4(4(2)(2))(4(2)(2)))(4(2)(2)))"

#: A second, WIDER topology: the root has 3 children (each a 2 leaf branch)
#: instead of _TOPO_EXACT's 2, so the root's own dense_width() (the product of
#: its 3 children's ranks) and, for the first two children, npost (the product
#: of the remaining siblings' ranks) are both >= 8 - wide enough to exercise
#: kron_prod_batched's true batched branch (>= default_min_batch == 4 members)
#: at term_batch_size == 8, for spf, mf AND two_site_upper (the root is the
#: PARENT side of a two site bond for any of its children).  Still exactly the
#: Schmidt rank of the full 2**6 space for a (2, 4) site bipartition (4), so
#: the exact diagonalisation oracle still applies unchanged.
_TOPO3_EXACT = "(1(4(2)(2))(4(2)(2))(4(2)(2)))"
_TOPO3_SMALL = "(1(2(2)(2))(2(2)(2))(2(2)(2)))"
_TOPO3_CAP = "(1(6(2)(2))(6(2)(2))(6(2)(2)))"

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_MATS = {"sx": SX, "sz": SZ}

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
]

#: term_batch_size values under test; None means "leave PYTTN_TERM_BATCH_SIZE
#: unset", which default_term_batch_size() also reads as 1.  1 and 8 sit either
#: side of kron_prod_batched::default_min_batch (4); 32 is G4's calibrated GPU
#: default (see the plan's G4 entry).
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


def _dense_operator(A, sysinf):
    """The chain Hamiltonian as a dense-section sop_operator on A's backend."""
    H, _ = _sop_and_modes()
    H_sparse = sop_operator(H, A, sysinf)
    return to_dense_ttno(H_sparse)


def _set_batch(monkeypatch, batch_size):
    if batch_size is None:
        monkeypatch.delenv("PYTTN_TERM_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("PYTTN_TERM_BATCH_SIZE", str(batch_size))


@pytest.mark.parametrize("backend", backends())
def test_dense_dmrg_energy_matches_exact_and_is_batch_size_invariant(backend, monkeypatch):
    """One site DMRG on a dense operator reaches the exact ground state at every term_batch_size."""
    _, sysinf = _sop_and_modes()
    A = ttn(_TOPO_EXACT, dtype=np.complex128, backend=backend)
    A.set_seed(20260907)
    A.random()
    A.normalise()
    H = _dense_operator(A, sysinf)
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A_run = ttn(_TOPO_EXACT, dtype=np.complex128, backend=backend)
        A_run.set_seed(20260907)
        A_run.random()
        A_run.normalise()
        H_run = _dense_operator(A_run, sysinf)
        mel = matrix_element(A_run, nbuffers=1)
        sweep = dmrg(A_run, H_run, krylov_dim=16)
        for _ in range(40):
            sweep(A_run, H_run)
        energies[batch_size] = float(np.real(complex(mel(H_run, A_run))))
        assert abs(energies[batch_size] - E_exact) < 1e-9, (
            f"{backend}, term_batch_size={batch_size!r}: dmrg energy {energies[batch_size]!r} != exact {E_exact!r}"
        )

    baseline = energies[_BATCH_SIZES[0]]
    for batch_size, E in energies.items():
        assert abs(E - baseline) < 1e-10, f"{backend}: term_batch_size={batch_size!r} energy {E!r} != term_batch_size=None energy {baseline!r}"


@pytest.mark.parametrize("backend", backends())
def test_dense_dmrg_energy_wide_topology_is_batch_size_invariant(backend, monkeypatch):
    """As above, on the 3 child _TOPO3_EXACT topology, wide enough for mf/two_site_upper to batch at B=8."""
    _, sysinf = _sop_and_modes()
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = ttn(_TOPO3_EXACT, dtype=np.complex128, backend=backend)
        A.set_seed(20260907)
        A.random()
        A.normalise()
        H = _dense_operator(A, sysinf)
        mel = matrix_element(A, nbuffers=1)
        sweep = dmrg(A, H, krylov_dim=16)
        for _ in range(40):
            sweep(A, H)
        energies[batch_size] = float(np.real(complex(mel(H, A))))
        assert abs(energies[batch_size] - E_exact) < 1e-9, (
            f"{backend}, term_batch_size={batch_size!r}: dmrg energy {energies[batch_size]!r} != exact {E_exact!r}"
        )

    baseline = energies[_BATCH_SIZES[0]]
    for batch_size, E in energies.items():
        assert abs(E - baseline) < 1e-10, f"{backend}: term_batch_size={batch_size!r} energy {E!r} != term_batch_size=None energy {baseline!r}"


@pytest.mark.parametrize("backend", backends())
def test_dense_adaptive_dmrg_energy_wide_topology_is_batch_size_invariant(backend, monkeypatch):
    """Subspace-expansion DMRG on the 3 child _TOPO3 topology is batch size invariant too."""
    _, sysinf = _sop_and_modes()
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = ttn(_TOPO3_SMALL, _TOPO3_CAP, dtype=np.complex128, backend=backend)
        A.set_seed(20260907)
        A.random()
        A.normalise()
        H = _dense_operator(A, sysinf)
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

    baseline = energies[_BATCH_SIZES[0]]
    for batch_size, E in energies.items():
        assert abs(E - baseline) < 1e-10, f"{backend}: term_batch_size={batch_size!r} energy {E!r} != term_batch_size=None energy {baseline!r}"


@pytest.mark.parametrize("backend", backends())
def test_dense_tdvp_trace_is_batch_size_invariant(backend, monkeypatch):
    """A short one site TDVP trace on a dense operator gives the same energy trajectory at every term_batch_size."""
    _, sysinf = _sop_and_modes()

    trajectories = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = ttn(_TOPO_EXACT, dtype=np.complex128, backend=backend)
        A.set_seed(20260907)
        A.random()
        A.normalise()
        H = _dense_operator(A, sysinf)
        mel = matrix_element(A, nbuffers=1)
        sweep = tdvp(A, H, krylov_dim=12)
        dt = 0.02
        trace = []
        for _ in range(8):
            sweep(A, H, dt)
            trace.append(complex(mel(H, A)))
        trajectories[batch_size] = np.array(trace)

    baseline_key = _BATCH_SIZES[0]
    baseline = trajectories[baseline_key]
    for batch_size, trace in trajectories.items():
        diff = float(np.max(np.abs(trace - baseline)))
        assert diff < 1e-10, f"{backend}: term_batch_size={batch_size!r} tdvp trace != term_batch_size={baseline_key!r} trace (max diff {diff:.3e})"


@pytest.mark.parametrize("backend", backends())
def test_dense_adaptive_dmrg_energy_is_batch_size_invariant(backend, monkeypatch):
    """Subspace-expansion DMRG on a dense operator, exercising two_site_lower/upper, is batch size invariant."""
    _, sysinf = _sop_and_modes()
    E_exact = _exact_ground_energy()

    energies = {}
    for batch_size in _BATCH_SIZES:
        _set_batch(monkeypatch, batch_size)
        A = ttn(_TOPO_SMALL, _TOPO_CAP, dtype=np.complex128, backend=backend)
        A.set_seed(20260907)
        A.random()
        A.normalise()
        H = _dense_operator(A, sysinf)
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

    baseline = energies[_BATCH_SIZES[0]]
    for batch_size, E in energies.items():
        assert abs(E - baseline) < 1e-10, f"{backend}: term_batch_size={batch_size!r} energy {E!r} != term_batch_size=None energy {baseline!r}"
