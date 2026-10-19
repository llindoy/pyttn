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

"""Concurrent applications of one site operator instance from the parallel loops, checked against a single-threaded run.

Each leaf here is a composite of two bosonic modes, so its operators are site product operators, and the products of two
operators acting on it need scratch storage between the two applications.  Copies of a site operator share the operator, so
one instance is applied concurrently: across the sets of a multiset operator whose common diagonal is shared by every set,
across the terms of a pairwise-reduced expression that holds one operator in several terms, and across the columns of a leaf
of an uncompressed operator.  Each case runs in a fresh interpreter, which turns a crash into a failed test, and checks that
repeated multi-threaded runs match the single-threaded one.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_utils import backends  # noqa: E402

NC = 4
LDIM = 3
CHI = 6
NSET = 4
NSTREAMS = 4
NTHREADS = 4
NSTEPS = 3
NREPEATS = 3
NTERMS = 5


def _modes():
    from pyttn import boson_mode, system_modes

    sysinf = system_modes(NC)
    for i in range(NC):
        sysinf[i] = [boson_mode(LDIM), boson_mode(LDIM)]
    return sysinf


def _local(H, i, scale=1.0):
    """Terms acting within composite leaf i, including products of two operators on it."""
    from pyttn import sOP

    p, q = 2 * i, 2 * i + 1
    H += scale * sOP("n", p)
    H += 0.9 * scale * sOP("n", q)
    H += 0.3 * scale * (sOP("adag", p) * sOP("a", q) + sOP("adag", q) * sOP("a", p))
    H += 0.2 * scale * sOP("n", p) * sOP("n", q)
    return H


def _couplings(H):
    """Couplings between every pair of leaves, so that an operator on one leaf multiplies several others."""
    from pyttn import sOP

    for i in range(NC):
        for j in range(NC):
            if i == j:
                continue
            c = 0.1 / (1.0 + abs(i - j))
            H += c * sOP("adag", 2 * i) * sOP("a", 2 * i + 1) * sOP("q", 2 * j)
            H += c * sOP("adag", 2 * i + 1) * sOP("a", 2 * i) * sOP("q", 2 * j)
    return H


def _hamiltonian():
    from pyttn import SOP

    H = SOP(2 * NC)
    for i in range(NC):
        H = _local(H, i)
    return _couplings(H)


def _topology():
    from pyttn import ntreeBuilder

    return ntreeBuilder.mlmctdh_tree([LDIM * LDIM] * NC, 2, CHI)


def _seeded(backend, seed):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reference_models import _seeded_ttn

    return _seeded_ttn(_topology(), backend, seed=seed)


def _ms_problem(backend):
    """Every set populated, and the composite-leaf terms in the common diagonal."""
    from pyttn import SOP, ms_sop_operator, ms_ttn, multiset_SOP, sOP

    common = SOP(2 * NC)
    for i in range(NC):
        common = _local(common, i)
    common = _couplings(common)
    H = multiset_SOP(NSET, 2 * NC)
    for a in range(NSET):
        H[a, a] += 0.05 * (a + 1) * sOP("n", 2 * (a % NC))
    for a in range(NSET - 1):
        H[a, a + 1] += 0.2 * sOP("q", 2 * (a % NC) + 1)
        H[a + 1, a] += 0.2 * sOP("q", 2 * (a % NC) + 1)
    # random full rank content in every set, so that the sets differ and no bond is rank deficient
    A = ms_ttn(NSET, _topology(), dtype=np.complex128, backend=backend)
    A.set_seed(5)
    A.random()
    A.normalise()
    h = ms_sop_operator(H, A, _modes(), common_diagonal=common)
    return A, h


def _run(method, backend, nthreads):
    """The values compared across runs."""
    import pyttn
    from pyttn import matrix_element, sop_operator, tdvp

    if method == "ms_tdvp":
        A, h = _ms_problem(backend)
        sweep = tdvp(A, h, krylov_dim=6, num_threads=nthreads)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
        values = []
        for _ in range(NSTEPS):
            sweep.step(A, h)
            values.extend(float(w) for w in A.set_weights())
        return np.asarray(values)

    if method == "expression":
        A = _seeded(backend, 11)
        h = sop_operator(_hamiltonian(), A, _modes())
        states = [_seeded(backend, 20 + k) for k in range(NTERMS)]
        with pyttn.lazy():
            e = h @ states[0]
            for k in range(1, NTERMS):
                e = e + h @ states[k]
            e.mode = pyttn.ttnpp.eval_mode.zipup
            e.full_contraction = False
            e.nthreads = nthreads
            r = e.evaluate()
        values = []
        for s in states:
            v = complex(matrix_element(r, nbuffers=1)(s, r))
            values.extend([v.real, v.imag])
        return np.asarray(values)

    # an uncompressed operator references one leaf operator from several columns
    A = _seeded(backend, 7)
    h = sop_operator(_hamiltonian(), A, _modes(), compress=False)
    sweep = tdvp(A, h, krylov_dim=6, num_threads=nthreads)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    for _ in range(NSTEPS):
        sweep.step(A, h)
    e = complex(matrix_element(A, nbuffers=1)(h, A))
    return np.asarray([e.real, e.imag])


def _worker(method, backend, nthreads):
    """Print the values of one run.  Each run has a process of its own, as a run draws from random generators that persist
    across runs in one process."""
    import pyttn

    if backend == "cuda":
        pyttn.ttnpp.cuda.linalg.backend.initialise(0, NSTREAMS)
    print("RESULT " + json.dumps([float(x) for x in _run(method, backend, nthreads)]), flush=True)


def _values(method, backend, nthreads):
    proc = subprocess.run([sys.executable, __file__, method, backend, str(nthreads)], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"worker ({nthreads} threads) exited with {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return np.asarray(json.loads(line[len("RESULT "):]))


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("method", ["ms_tdvp", "expression", "tdvp"])
def test_shared_site_operator_threads_match_single_thread(method, backend, request):
    if method == "expression" and backend == "cuda":
        # the concurrent sub-expressions also read node tensors that are not valid on the side they run on, which DEBUG builds
        # reject; only the site operators are brought to both sides before the reduction starts
        request.applymarker(pytest.mark.xfail(reason="pairwise reduction reads unprepared node tensors in parallel bodies", strict=False))
    ref = _values(method, backend, 1)
    scale = max(1.0, float(np.max(np.abs(ref))))
    for _ in range(NREPEATS):
        v = _values(method, backend, NTHREADS)
        # the runs differ only by the order of the floating point sums
        assert np.max(np.abs(v - ref)) < 1e-9 * scale, (v, ref)


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
