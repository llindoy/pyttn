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

"""Shared helpers for cpu/gpu parity tests, for pyTTN and its add-on packages.

This lives in the runtime package (rather than under ``tests/``) so that the
add-on repositories (``pyttn-oqs``, ``pyttn-circuit``, ``pyttn-molecule``) can
reuse the same cuda-availability logic instead of forking it.  It is only ever
imported by test code; ``pytest`` is not a runtime dependency of pyttn.

Every gpu test here compares a cuda run against the blas run of the identical
construction, and asserts on **scalars** - energies, matrix elements, bond
dimensions.  It cannot compare raw tensors: the numpy extraction the cpu tests use
(``node.data().as_matrix()``) has no cuda counterpart.

Prefer :data:`requires_cuda` over wrapping a test body in
``if "cuda" in available_backends():`` - the latter reports a pass on a cpu-only
build even though nothing ran.
"""

import numpy as np
import pytest

from pyttn import available_backends

#: Skip marker for tests that need a cuda-enabled build.
requires_cuda = pytest.mark.skipif(
    "cuda" not in available_backends(),
    reason="cuda backend not available in this build",
)


def has_cuda() -> bool:
    """Whether this build exposes the cuda backend."""
    return "cuda" in available_backends()


def backends() -> list:
    """The backends available for parity comparison, always cpu first."""
    return ["blas", "cuda"] if has_cuda() else ["blas"]


def max_bond(A) -> int:
    """The largest bond dimension anywhere in ``A``.

    Reads the tree's node shapes rather than tensor contents, so it works on both
    backends (unlike anything that pulls the tensor itself into numpy).
    """
    m = [0]

    def rec(node, path):
        m[0] = max(m[0], int(A.at(path).hrank(False)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return m[0]


def identical_states(topo, dtype=np.complex128, seed=3, normalise=True):
    """Build the same state on every available backend.

    ``A.random()`` cannot be used for a cpu/gpu comparison: the two backends draw from
    different generators (mt19937 vs curand), so the same seed gives different tensors and
    any ``<A|H|A>`` comparison then measures the states, not the operator.  This seeds a
    cpu state, then copies its node tensors into a state on each backend so every returned
    state holds identical data.

    :param topo: The tree topology to build.
    :param dtype: The state's dtype.  (Default: np.complex128)
    :param seed: Seed for the reference cpu state.  (Default: 3)
    :type seed: int
    :param normalise: Whether to normalise before copying.  (Default: True)
    :type normalise: bool
    :returns: One state per entry of :func:`backends`, keyed by backend name.
    :rtype: dict
    """
    from pyttn import ttn

    ref = ttn(topo, dtype=dtype)
    ref.set_seed(seed)
    ref.random()
    if normalise:
        ref.normalise()

    # .at(path) rather than .node(id).data() - the latter returns a temporary wrapper, so
    # the write never reaches the real tree.
    def paths(node, path):
        out = [list(path)]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out.extend(paths(node.child(c), path + [c]))
        return out

    all_paths = paths(ref.node(0), [])
    matrices = {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in all_paths}

    out = {}
    for backend in backends():
        A = ttn(topo, dtype=dtype, backend=backend)
        for p in all_paths:
            A.at(p).set_matrix(matrices[tuple(p)])
        out[backend] = A
    return out


def assert_scalars_agree(cpu, gpu, tol, label):
    """Assert two scalar sequences agree, reporting the measured deviation.

    :param cpu: The blas-backend values.
    :param gpu: The cuda-backend values.
    :param tol: Absolute tolerance.
    :type tol: float
    :param label: Name used in the failure message.
    :type label: str
    :returns: The maximum absolute deviation, so callers can report it.
    :rtype: float
    """
    a = np.atleast_1d(np.asarray(cpu, dtype=np.complex128))
    b = np.atleast_1d(np.asarray(gpu, dtype=np.complex128))
    assert a.shape == b.shape, f"{label}: cpu/gpu produced different shapes {a.shape} vs {b.shape}"
    dev = float(np.max(np.abs(a - b))) if a.size else 0.0
    assert dev < tol, f"{label}: max|cpu-gpu| = {dev:.3e} exceeds {tol:.3e}"
    return dev


__all__ = [
    "requires_cuda",
    "has_cuda",
    "backends",
    "max_bond",
    "identical_states",
    "assert_scalars_agree",
]
