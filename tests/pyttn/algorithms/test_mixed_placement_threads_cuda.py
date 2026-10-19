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

"""Sweeps of a cuda state with some nodes on the host and some on the device, run with several threads and streams.

The parallel loop bodies of an environment update or action all read the same node tensor and environment matrices.  Those
reads must not allocate or mirror the shared buffers (each body would do it at once), so the dispatching code brings them to
the side the loop runs on first.  Each case runs in a fresh interpreter, which initialises the backend with several streams
and turns a crash into a failed test, and checks that repeated multi-threaded runs match the single-threaded one.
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
from backend_utils import requires_cuda  # noqa: E402

N = 8
DIM = 4
CHI0 = 6
CHI = 12
NSTREAMS = 4
NTHREADS = 4
NSTEPS = 3
NREPEATS = 3
NSET = 6
# the leaves (DIM * DIM elements) and the smaller branch nodes stay on the host, the larger branch nodes go to the device
GPU_THRESHOLD = 100


def _state(adaptive):
    from pyttn import ntreeBuilder

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reference_models import _boson_chain, _seeded_ttn

    topo = ntreeBuilder.mlmctdh_tree([DIM] * N, 2, CHI0)
    capacity = ntreeBuilder.mlmctdh_tree([DIM] * N, 2, CHI) if adaptive else None
    A = _seeded_ttn(topo, "cuda", capacity=capacity, seed=7)
    A.gpu_threshold = GPU_THRESHOLD
    sysinf, H = _boson_chain(N, dim=DIM)
    return A, H, sysinf


def _ms_state():
    from pyttn import ntreeBuilder

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reference_models import _holstein_ring, _ms_deterministic_state

    modes, H = _holstein_ring(NSET, DIM)
    A = _ms_deterministic_state(NSET, DIM, ntreeBuilder.mlmctdh_tree([DIM] * NSET, 2, CHI0), "cuda", populated_set=NSET // 2)
    A.gpu_threshold = GPU_THRESHOLD
    return A, H, modes


def _run(method, nthreads):
    """Run NSTEPS of method, returning the state, the values compared across runs and the side of every node."""
    from pyttn import dmrg, matrix_element, ms_sop_operator, sop_operator, tdvp

    if method == "ms_tdvp":
        A, H, modes = _ms_state()
        h = ms_sop_operator(H, A, modes)
        sweep = tdvp(A, h, krylov_dim=8, set_var_num_threads=nthreads)
    elif method == "ms_adaptive_tdvp":
        # set freezing leaves the views of the frozen sets unbound.  Threads over the terms: with threads over the sets the cuda
        # multiset expansion fails whatever the placement, a separate defect.
        A, H, modes = _ms_state()
        h = ms_sop_operator(H, A, modes)
        sweep = tdvp(A, h, krylov_dim=8, expansion="subspace", subspace_krylov_dim=4, freeze_sets=True, freeze_weight_absolute_tolerance=1e-6,
                     freeze_predicted_absolute_tolerance=1e-6, freeze_estimator_actions=1, num_threads=nthreads)
        sweep.spawning_threshold = 1e-4
        sweep.unoccupied_threshold = 1e-5
        sweep.minimum_unoccupied = 1
    else:
        A, H, sysinf = _state(method == "adaptive_tdvp")
        h = sop_operator(H, A, sysinf)
        if method == "tdvp":
            sweep = tdvp(A, h, krylov_dim=8, num_threads=nthreads)
        elif method == "adaptive_tdvp":
            sweep = tdvp(A, h, krylov_dim=8, expansion="subspace", subspace_krylov_dim=4, num_threads=nthreads)
            sweep.spawning_threshold = 1e-5
            sweep.unoccupied_threshold = 1e-4
            sweep.minimum_unoccupied = 1
        else:
            sweep = dmrg(A, h, krylov_dim=8, num_threads=nthreads)
    if method != "dmrg":
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
    values = []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        if method.startswith("ms_"):
            values.extend(float(w) for w in A.set_weights())
    sides = [A.node_side(i) for i in range(A.ntensors())]
    if not method.startswith("ms_"):
        e = complex(matrix_element(A, nbuffers=1)(h, A))
        values.extend([e.real, e.imag])
    return A, np.asarray(values), sides


def _worker(method):
    """Run one method single-threaded and then NREPEATS times multi-threaded, and print how far each run is from the first."""
    import pyttn
    from pyttn import matrix_element

    pyttn.ttnpp.cuda.linalg.backend.initialise(0, NSTREAMS)
    ref, v_ref, sides = _run(method, 1)
    out = {"sides": sides, "deviation": [], "infidelity": []}
    for _ in range(NREPEATS):
        A, v, _ = _run(method, NTHREADS)
        out["deviation"].append(float(np.max(np.abs(v - v_ref))))
        if not method.startswith("ms_"):
            out["infidelity"].append(abs(1.0 - abs(complex(matrix_element(A, nbuffers=1)(ref, A)))))
    print("RESULT " + json.dumps(out), flush=True)


# fixed bond dimension sweeps differ only by the order of the floating point sums; the adaptive ones can also spawn and freeze
# slightly differently, so they are held to the run-to-run tolerance of the multi-threaded adaptive sweeps
TOLERANCES = {"tdvp": 1e-9, "adaptive_tdvp": 1e-5, "dmrg": 1e-9, "ms_tdvp": 1e-9, "ms_adaptive_tdvp": 1e-5}


@requires_cuda
@pytest.mark.parametrize("method", ["tdvp", "adaptive_tdvp", "dmrg", "ms_tdvp", "ms_adaptive_tdvp"])
def test_mixed_placement_threads_match_single_thread(method):
    proc = subprocess.run([sys.executable, __file__, method], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"worker exited with {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    out = json.loads(line[len("RESULT "):])
    assert "host" in out["sides"] and "device" in out["sides"], f"the state must be split over both sides: {out['sides']}"
    tol = TOLERANCES[method]
    assert max(out["deviation"]) < tol, out
    assert max(out["infidelity"], default=0.0) < tol, out


if __name__ == "__main__":
    _worker(sys.argv[1])
