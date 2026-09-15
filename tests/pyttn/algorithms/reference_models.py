"""Deterministic reference models and seeded states shared by the pyttn test-suite.

Small TFIM, boson-chain and Holstein-ring Hamiltonians, plus seeded single-set and
deterministic multiset initial states that are bit-identical across backends (the
seed is always drawn on the cpu backend and copied to the device).  Test modules
import from here so that they never depend on the development-only golden-data
machinery, which lives in ``tests/pyttn/local/heterogeneous_golden.py``.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import platform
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


def node_element_counts(A) -> list:
    """Depth-first list of tensor element counts for every node in ``A``.

    Works for both a plain ``ttn`` (one tensor per node) and an ``ms_ttn``
    (``nset`` tensors per node, one per set).  For a multiset node the largest
    set tensor determines its placement, matching the sweeping policy.
    """
    is_multiset = is_ms_ttn(A)
    sizes = []

    def rec(node):
        if is_multiset:
            data = node.data()
            nmodes = data[0].nmodes()
            sizes.append(max(int(np.asarray(d.as_matrix()).size) for d in data))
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


def _device_only(A):
    """Pin a state to the pure-device path.

    The residency policy is a property of the STATE and is opt in
    (``gpu_threshold`` defaults to 0), so this is currently what a fresh state
    already does.  It is pinned anyway: the golden data is the pre-residency
    cuda result, and ``gpu_threshold = 0`` is the ONE setting whose contract is
    bit-for-bit identity with it, so the cases say so rather than inheriting it
    from a default that could move.  Any non-zero threshold places nodes
    smaller than the return threshold on the host - for cases as small as these,
    the whole state - which is a deliberate change of WHERE the arithmetic
    happens, and so of its rounding.  A no-op on the blas backend, which has a
    single memory space.

    :param A: The ttn/ms_ttn to pin.
    :type A: Union[ttn, ms_ttn]
    :returns: ``A``, so this can wrap a construction in place.
    """
    A.gpu_threshold = 0
    return A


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


