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

"""Golden-data capture for the upcoming CUDA heterogeneous-residency backend change.

``run_cases(backend)`` runs a fixed suite of small, deterministic ttn/ms_ttn
algorithm runs (dmrg/tdvp, fixed and adaptive bond dimension, single-set and
multiset, with and without freezing, static and time-dependent) and returns a
JSON-serialisable dict of their outputs, encoded losslessly.

Encoding convention
--------------------
Every numeric trace this module records ultimately comes out of
``matrix_element`` or ``msttn.set_weights()``, both of which are
complex-valued in this codebase (even when the physical quantity is real to
floating-point noise).  To make the golden data a genuine bit-for-bit
regression fixture - one that would also catch a change to the residual
imaginary noise, not just the real part - every scalar is stored uniformly as
a **complex pair** ``[real.hex(), imag.hex()]`` rather than switching
representation per field.  So:

- ``"energies"``: one ``[re_hex, im_hex]`` pair per sweep (dmrg) or step (tdvp).
- ``"populations"``: one entry per sweep/step, each entry itself a list of
  ``[re_hex, im_hex]`` pairs, one per recorded observable (or, for multiset
  cases, one per set - see ``set_weights()``).
- ``"max_bond"``: plain ints (already exact; no hex encoding needed).

The file also carries a ``"_meta"`` entry recording the GPU model the data
was captured on: cuBLAS/cuSOLVER pick different kernels (and so different
rounding) per GPU model, so a golden file is only meaningful on the model that
produced it, and the comparison refuses to run against one from another.

Run with ``python heterogeneous_golden.py --backend cuda --out <path>.json`` to
write a golden file.  Comparison lives in ``test_heterogeneous_golden.py``.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pyttn import (
    SOP,
    boson_mode,
    coeff,
    dmrg,
    is_ms_ttn,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)

# tests/pyttn, so backend_utils (max_bond for plain ttn) is importable the same
# way every other test module under tests/pyttn/algorithms/ imports it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import max_bond as _ttn_max_bond  # noqa: E402

#: This module's own backend vocabulary ("cpu"/"cuda") vs. the constructor
#: kwarg pyttn actually expects ("blas"/"cuda").  "cpu" is accepted because
#: that is what the task asked the __main__ entry point and the tests to pass;
#: "blas" is accepted too so callers who already know pyttn's own vocabulary
#: don't have to translate.
_BACKEND_ALIASES = {"cpu": "blas", "blas": "blas", "cuda": "cuda"}


def _pyttn_backend(backend: str) -> str:
    try:
        return _BACKEND_ALIASES[backend]
    except KeyError:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {sorted(_BACKEND_ALIASES)}") from None


# ---------------------------------------------------------------------------
# hex encoding
# ---------------------------------------------------------------------------


def _hex_c(z) -> list:
    """A scalar, encoded as an exact ``[real.hex(), imag.hex()]`` pair."""
    z = complex(z)
    return [float(z.real).hex(), float(z.imag).hex()]


def _hex_c_list(seq) -> list:
    return [_hex_c(v) for v in seq]


def _record(energies, populations, max_bonds) -> dict:
    return {
        "energies": _hex_c_list(energies),
        "populations": [_hex_c_list(p) for p in populations],
        "max_bond": [int(b) for b in max_bonds],
    }


# ---------------------------------------------------------------------------
# node-size introspection (used to check the element-count spread of a case;
# also handy for the future residency policy work, since it places nodes by
# element count).
# ---------------------------------------------------------------------------


def node_element_counts(A) -> list:
    """Depth-first list of tensor element counts for every node in ``A``.

    Works for both a plain ``ttn`` (one tensor per node) and an ``ms_ttn``
    (``nset`` tensors per node, one per set - each contributes its own entry,
    in set order, since that is what a per-tensor residency policy would place
    independently).
    """
    is_multiset = is_ms_ttn(A)
    sizes = []

    def rec(node):
        if is_multiset:
            data = node.data()
            nmodes = data[0].nmodes()
            for d in data:
                sizes.append(int(np.asarray(d.as_matrix()).size))
        else:
            data = node.data()
            nmodes = data.nmodes()
            sizes.append(int(np.asarray(data.as_matrix()).size))
        if not node.is_leaf():
            for c in range(nmodes):
                rec(node.child(c))

    rec(A.node(0))
    return sizes


def _ms_max_bond(A) -> int:
    return int(A.maximum_bond_dimension())


# ---------------------------------------------------------------------------
# deterministic, backend-independent state construction
# ---------------------------------------------------------------------------


def _seeded_ttn(topo, backend, capacity=None, dtype=np.complex128, seed=3, normalise=True):
    """Build a ttn with deterministic, backend-independent tensor content.

    Random content is always drawn on the blas backend (mt19937), then copied
    node-by-node into a ttn built on the requested backend - the two backends
    draw from different generators, so ``A.random()`` called directly on a
    cuda ttn would not reproduce the cpu content.  Mirrors
    ``backend_utils.identical_states``, generalised to accept a separate
    capacity tree so the adaptive cases can seed a small occupied topology
    inside a larger padded one (see ``test_backend_parity_cuda._with_capacity``).
    """
    ref = ttn(topo, dtype=dtype)
    ref.set_seed(seed)
    ref.random()
    if normalise:
        ref.normalise()

    def paths(node, path):
        out = [list(path)]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out.extend(paths(node.child(c), path + [c]))
        return out

    all_paths = paths(ref.node(0), [])
    matrices = {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in all_paths}

    if capacity is not None:
        A = ttn(topo, capacity, dtype=dtype, backend=backend)
    else:
        A = ttn(topo, dtype=dtype, backend=backend)
    for p in all_paths:
        A.at(p).set_matrix(matrices[tuple(p)])
    return A


def _device_only(sweep):
    """Pin a sweeping object to the pure-device path.

    The C++ residency policy is opt in (``gpu_threshold`` defaults to 0), so
    this is currently what a fresh object already does.  It is pinned anyway:
    the golden data is the pre-residency cuda result, and ``gpu_threshold = 0``
    is the ONE setting whose contract is bit-for-bit identity with it, so the
    cases say so rather than inheriting it from a default that could move.  Any
    non-zero threshold places nodes smaller than the return threshold on the
    host - for cases as small as these, the whole state - which is a deliberate
    change of WHERE the arithmetic happens, and so of its rounding.  A no-op on
    the blas backend, whose sweeping objects have no such property.

    :param sweep: The sweeping object to pin.
    :type sweep: a pyttn sweeping algorithm object
    :returns: ``sweep``, so this can wrap a construction in place.
    """
    if hasattr(sweep, "gpu_threshold"):
        sweep.gpu_threshold = 0
    return sweep


# ---------------------------------------------------------------------------
# model Hamiltonians
# ---------------------------------------------------------------------------


def _tfim(N, J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _tfim_time_dependent(N, J=1.0, h0=1.0, omega=1.0):
    """As _tfim, but with a sinusoidally varying transverse field - see
    tests/pyttn/algorithms/test_freeze_saturated_nodes.py::_tfim_sop_time_dependent,
    the only place in the suite exercising a time-dependent ``coeff(...)`` on
    an operator term."""
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += coeff(lambda t, h0=h0, omega=omega: -h0 * np.cos(omega * t)) * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _boson_chain(N, dim=4, w0=1.0, g=0.7, J=0.4):
    """A displaced-oscillator boson chain: on-site number + linear
    displacement (so the ground state is non-trivial, unlike a bare hopping
    model) plus nearest-neighbour hopping."""
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(dim)
    H = SOP(N)
    for i in range(N):
        H += w0 * sOP("n", i)
        H += -g * (sOP("adag", i) + sOP("a", i))
    for i in range(N - 1):
        H += -J * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    return sysinf, H


def _site_observables(A, sysinf, N, opname, indices):
    """sop_operator objects for a single-site operator at each of ``indices``."""
    ops = []
    for i in indices:
        S = SOP(N)
        S += sOP(opname, i)
        ops.append(sop_operator(S, A, sysinf))
    return ops


def _holstein_ring(nset, nbose, g=0.5, w0=1.0, J=-1.0):
    """Multiset Holstein-on-a-ring model, matching
    tests/pyttn/algorithms/test_multiset_holstein_freezing.py::_holstein_problem:
    nearest-neighbour hopping between electronic sets, an electronic-energy
    term coupling every set's boson mode to every set (diagonal, cannot itself
    move population), and each set's own local Holstein coupling."""
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)
    H = multiset_SOP(nset, nset)
    for i in range(nset):
        j = (i + 1) % nset
        H[i, j] += J
        H[j, i] += J
    for i in range(nset):
        for j in range(nset):
            H[i, i] += w0 * sOP("n", j)
    for i in range(nset):
        H[i, i] += g * (sOP("adag", i) + sOP("a", i))
    return modes, H


# ---------------------------------------------------------------------------
# cases: plain ttn
# ---------------------------------------------------------------------------


def _case_ttn_dmrg_onesite(backend):
    """Fixed-bond-dimension one-site DMRG on an MPS chain (TFIM)."""
    N = 10
    chi = 20
    nsweep = 10
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), seed=3)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = dmrg(A, h, krylov_dim=10)
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nsweep):
        sweep(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ttn_dmrg_adaptive(backend):
    """Subspace-expansion adaptive DMRG on a balanced (degree-2) tree of
    boson modes - a topology with node sizes spanning a wide range (a couple
    of nodes exceed 2**12 elements, most are far smaller; see
    node_element_counts())."""
    N = 8
    dim = 4
    chi0, chi = 8, 48
    nsweep = 10
    dims = [dim] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), capacity=capacity, seed=3)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "n", [0, N // 2, N - 1])
    sweep = dmrg(A, h, krylov_dim=10, expansion="subspace", subspace_krylov_dim=10, subspace_neigs=4)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nsweep):
        sweep(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ttn_tdvp_onesite(backend):
    """Fixed-bond-dimension one-site real-time TDVP on an MPS chain (TFIM)."""
    N = 10
    chi = 20
    nstep = 10
    dt = 0.02
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), seed=5)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = tdvp(A, h, krylov_dim=10)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nstep):
        sweep.step(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ttn_tdvp_adaptive(backend):
    """Subspace-expansion adaptive real-time TDVP on the same balanced boson
    tree as _case_ttn_dmrg_adaptive."""
    N = 8
    dim = 4
    chi0, chi = 8, 48
    nstep = 10
    dt = 0.02
    dims = [dim] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 2, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "n", [0, N // 2, N - 1])
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=10, subspace_krylov_dim=10, subspace_neigs=4)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    sweep.dt = dt
    sweep.coefficient = -1.0j
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nstep):
        sweep.step(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ttn_tdvp_time_dependent(backend):
    """Real-time TDVP with a genuinely time-dependent Hamiltonian coefficient
    (sinusoidal transverse field), on a chain short enough that
    freeze_saturated_nodes cascades multiple levels in from the root - see
    test_freeze_saturated_nodes.py::test_tdvp_freeze_matches_unfrozen_time_dependent_hamiltonian
    for why this specifically exercises refresh_frozen_environment()."""
    N = 12
    chi = 8
    nstep = 15
    dt = 0.05
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), seed=999)
    sysinf, H = _tfim_time_dependent(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = tdvp(A, h, krylov_dim=12)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    sweep.freeze_saturated_nodes = True
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nstep):
        sweep.step(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ttn_dmrg_freeze_saturated(backend):
    """Fixed, small bond dimension so many nodes (including the root, via the
    top-down/complement-saturation criterion) are structurally saturated from
    construction - exercises freeze_saturated_nodes.  Mirrors
    test_freeze_saturated_nodes.py::test_dmrg_freeze_matches_unfrozen_static."""
    N = 12
    chi = 8
    nsweep = 15
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi)
    A = _seeded_ttn(topo, _pyttn_backend(backend), seed=12345)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    obs = _site_observables(A, sysinf, N, "sz", [0, N // 2, N - 1])
    sweep = dmrg(A, h, krylov_dim=12)
    sweep.freeze_saturated_nodes = True
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nsweep):
        sweep.step(A, h)
        energies.append(complex(mel(h, A)))
        populations.append([complex(mel(o, A)) for o in obs])
        bonds.append(_ttn_max_bond(A))
    return _record(energies, populations, bonds)


# ---------------------------------------------------------------------------
# cases: ms_ttn
# ---------------------------------------------------------------------------


def _ms_deterministic_state(nset, nbose, topo, backend, capacity=None, populated_set=0):
    """A deterministic, backend-independent multiset initial state: a single
    populated set in its vacuum configuration, everything else exactly zero.

    Unlike the plain-ttn cases, this needs no cpu-seed-then-copy trick:
    ``set_state`` with ``random_unoccupied_initialisation=False`` (the
    default) places integer basis-state entries directly, with no RNG
    involved at all, so it is bit-identical across backends by construction.
    """
    A = ms_ttn(nset, topo, capacity, dtype=np.complex128, backend=_pyttn_backend(backend)) if capacity is not None else ms_ttn(nset, topo, dtype=np.complex128, backend=_pyttn_backend(backend))
    coefficients = np.zeros(nset)
    coefficients[populated_set] = 1.0
    configurations = [[0] * nset for _ in range(nset)]
    A.set_state(coefficients, configurations)
    return A


def _case_ms_ttn_dmrg(backend):
    """Fixed-bond-dimension multiset DMRG on a 3-set Holstein ring."""
    nset, nbose, chi = 3, 4, 8
    nsweep = 10
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend)
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(A, op, krylov_dim=10)
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nsweep):
        sweep(A, op)
        energies.append(complex(mel(op, A)))
        populations.append([complex(w) for w in A.set_weights()])
        bonds.append(_ms_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ms_ttn_tdvp_adaptive(backend):
    """Subspace-expansion adaptive multiset TDVP, on a balanced (degree-2)
    tree rather than an MPS chain, for topology diversity within the
    multiset cases too."""
    nset, nbose = 3, 4
    chi0, chi = 2, 16
    nstep = 12
    dt = 0.1
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend, capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = tdvp(A, op, expansion="subspace", krylov_dim=10, subspace_krylov_dim=6, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.dt = dt
    sweep.coefficient = -1.0j
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nstep):
        sweep.step(A, op)
        energies.append(complex(mel(op, A)))
        populations.append([complex(w) for w in A.set_weights()])
        bonds.append(_ms_max_bond(A))
    return _record(energies, populations, bonds)


def _case_ms_ttn_set_freezing(backend):
    """Multiset TDVP with freeze_sets=True (the approximate, lookahead-guarded
    near-zero-weight-set skip), on a 4-set Holstein ring.  Mirrors
    test_multiset_holstein_freezing.py::_run(freeze_sets=True, ...)."""
    nset, nbose, chi = 4, 3, 4
    nstep = 8
    dt = 0.05
    modes, H = _holstein_ring(nset, nbose, g=0.5, w0=1.0, J=-1.0)
    topo = ntreeBuilder.mps_tree([nbose] * nset, chi)
    A = _ms_deterministic_state(nset, nbose, topo, backend, populated_set=nset // 2)
    op = ms_sop_operator(H, A, modes)
    sweep = tdvp(
        A,
        op,
        expansion="subspace",
        krylov_dim=8,
        subspace_krylov_dim=4,
        freeze_sets=True,
        freeze_weight_absolute_tolerance=1e-6,
        freeze_predicted_absolute_tolerance=1e-6,
        freeze_estimator_actions=1,
    )
    sweep.spawning_threshold = 1e-4
    sweep.unoccupied_threshold = 1e-5
    sweep.minimum_unoccupied = 1
    sweep.freeze_saturated_nodes = True
    sweep.dt = dt
    sweep.coefficient = -1.0j
    _device_only(sweep)
    mel = matrix_element(A, nbuffers=1)

    energies, populations, bonds = [], [], []
    for _ in range(nstep):
        sweep.step(A, op)
        energies.append(complex(mel(op, A)))
        populations.append([complex(w) for w in A.set_weights()])
        bonds.append(_ms_max_bond(A))
    return _record(energies, populations, bonds)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

_CASES = {
    "ttn_dmrg_onesite": _case_ttn_dmrg_onesite,
    "ttn_dmrg_adaptive": _case_ttn_dmrg_adaptive,
    "ttn_tdvp_onesite": _case_ttn_tdvp_onesite,
    "ttn_tdvp_adaptive": _case_ttn_tdvp_adaptive,
    "ttn_tdvp_time_dependent": _case_ttn_tdvp_time_dependent,
    "ttn_dmrg_freeze_saturated": _case_ttn_dmrg_freeze_saturated,
    "ms_ttn_dmrg": _case_ms_ttn_dmrg,
    "ms_ttn_tdvp_adaptive": _case_ms_ttn_tdvp_adaptive,
    "ms_ttn_set_freezing": _case_ms_ttn_set_freezing,
}


def run_cases(backend: str) -> dict:
    """Run every golden-data case on ``backend`` ("cpu"/"blas" or "cuda").

    :param backend: The computational backend to run every case on.
    :type backend: str
    :returns: ``{case_name: {"energies": ..., "populations": ..., "max_bond": ...}}``,
        JSON-serialisable (see the module docstring for the encoding).
    :rtype: dict
    """
    return {name: fn(backend) for name, fn in _CASES.items()}


def gpu_name() -> str:
    """The model name of the GPU this process would run on, or ``"unknown"``.

    :returns: The first device name reported by ``nvidia-smi``, or ``"unknown"`` if it cannot be queried.
    :rtype: str
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    names = [line.strip() for line in out.splitlines() if line.strip()]
    return names[0] if names else "unknown"


def metadata() -> dict:
    """The provenance record stored under the ``"_meta"`` key of a golden file.

    :returns: ``{"gpu": ..., "hostname": ...}``
    :rtype: dict
    """
    return {"gpu": gpu_name(), "hostname": socket.gethostname()}


def _main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=sorted(_BACKEND_ALIASES), help="Backend to run the cases on.")
    parser.add_argument("--out", required=True, type=Path, help="Path to write the golden-data JSON file to.")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    results = {"_meta": metadata()}
    for name, fn in _CASES.items():
        t0 = time.time()
        results[name] = fn(args.backend)
        print(f"{name}: {time.time() - t0:.2f}s", file=sys.stderr)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    _main()
