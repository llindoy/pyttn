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

"""Adaptive multiset sweeps of a cuda state with set freezing, run with threads over the sets.

Each case runs in a fresh interpreter, which initialises the backend with several streams and turns a crash or a hang into a
failed test, and checks that the run with threads over the sets matches the single-threaded one, with every node on the device
and with the nodes split between the host and the device.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend_utils import requires_cuda  # noqa: E402

NSET = 6
DIM = 4
CHI0 = 4
CHI = 8
NSTREAMS = 4
NTHREADS = 4
NSTEPS = 4
# 0 runs every node on the device; 40 keeps the leaves (at most DIM * CHI elements) on the host and the other nodes on the device
THRESHOLDS = {"device": 0, "mixed": 40}


def _run(threshold, nthreads):
    """The set weights after each of NSTEPS adaptive steps with freezing, and the side of every node."""
    from pyttn import ms_sop_operator, ntreeBuilder, tdvp

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reference_models import _holstein_ring, _ms_deterministic_state

    modes, H = _holstein_ring(NSET, DIM)
    topo = ntreeBuilder.mlmctdh_tree([DIM] * NSET, 2, CHI0)
    capacity = ntreeBuilder.mlmctdh_tree([DIM] * NSET, 2, CHI)
    A = _ms_deterministic_state(NSET, DIM, topo, "cuda", capacity=capacity, populated_set=NSET // 2)
    A.gpu_threshold = threshold
    h = ms_sop_operator(H, A, modes)
    sweep = tdvp(A, h, krylov_dim=8, expansion="subspace", subspace_krylov_dim=4, freeze_sets=True, freeze_weight_absolute_tolerance=1e-6,
                 freeze_predicted_absolute_tolerance=1e-6, freeze_estimator_actions=1, set_var_num_threads=nthreads)
    sweep.spawning_threshold = 1e-4
    sweep.unoccupied_threshold = 1e-5
    sweep.minimum_unoccupied = 1
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    weights = []
    for _ in range(NSTEPS):
        sweep.step(A, h)
        weights.extend(float(w) for w in A.set_weights())
    return np.asarray(weights), [A.node_side(i) for i in range(A.ntensors())]


def _worker(placement):
    import pyttn

    pyttn.ttnpp.cuda.linalg.backend.initialise(0, NSTREAMS)
    ref, sides = _run(THRESHOLDS[placement], 1)
    w, _ = _run(THRESHOLDS[placement], NTHREADS)
    print("RESULT " + json.dumps({"sides": sides, "deviation": float(np.max(np.abs(w - ref)))}), flush=True)


@requires_cuda
@pytest.mark.parametrize("placement", ["device", "mixed"])
def test_multiset_set_threads_match_single_thread(placement):
    proc = subprocess.run([sys.executable, __file__, placement], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, f"worker exited with {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    out = json.loads([x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1][len("RESULT "):])
    if placement == "mixed":
        assert "host" in out["sides"] and "device" in out["sides"], f"the state must be split over both sides: {out['sides']}"
    else:
        assert "host" not in out["sides"], out["sides"]
    # the threads change only the order of floating point sums, which can move a spawn or freeze decision slightly
    assert out["deviation"] < 1e-5, out


if __name__ == "__main__":
    _worker(sys.argv[1])
