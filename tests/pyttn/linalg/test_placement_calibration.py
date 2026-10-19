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

"""The calibrated placement crossovers of cuda states (default_gpu_threshold, node_host_elements, node_host_qr_elements, host_svd_size)."""

import subprocess
import sys

import numpy as np
import pytest

import pyttn

pytestmark = pytest.mark.skipif("cuda" not in pyttn.available_backends(), reason="cuda backend not available in this build")

KEYS = ("default_gpu_threshold", "node_host_elements", "node_host_qr_elements", "host_svd_size")


def _state():
    from pyttn import ntreeBuilder, ttn

    return ttn(ntreeBuilder.mps_tree([2] * 4, 4), backend="cuda")


@pytest.fixture
def original_costs():
    original = dict(pyttn.get_host_svd_costs())
    yield original
    pyttn.set_host_svd_costs(original)


def test_calibration_is_sane(original_costs):
    r = pyttn.calibrate_placement()
    assert r["calibration_ok"], r["calibration_message"]
    assert r["calibration_seconds"] < 1.0, r["calibration_message"]
    for key in ("default_gpu_threshold", "node_host_elements", "node_host_qr_elements"):
        assert 64 <= r[key] <= 2 * 48**3, r["calibration_message"]
    assert 8 <= r["host_svd_size"] <= 8192, r["calibration_message"]
    costs = pyttn.get_host_svd_costs()
    for key in KEYS:
        assert costs[key] == r[key]


def test_explicit_threshold_wins(original_costs):
    pyttn.set_host_svd_costs(default_gpu_threshold=123.0)
    A = _state()
    assert A.gpu_threshold == 123
    A.gpu_threshold = 0
    assert A.gpu_only()
    A.apply_residency_policy()
    assert A.device_resident_nodes() == A.ntensors()
    A.gpu_threshold = 50
    pyttn.set_host_svd_costs(default_gpu_threshold=77.0)
    assert A.gpu_threshold == 50
    A.gpu_threshold = None
    assert A.gpu_threshold == 77
    # a copy keeps an explicit threshold and an unset one
    A.gpu_threshold = 0
    assert type(A)(A).gpu_threshold == 0
    assert type(A)(_state()).gpu_threshold == 77
    # a host state moves to the device unset, and an explicit argument wins there too
    from pyttn import ntreeBuilder, ttn

    H = ttn(ntreeBuilder.mps_tree([2] * 4, 4))
    assert H.to_device().gpu_threshold == 77
    assert H.to_device(gpu_threshold=0).gpu_threshold == 0


def test_override_wins_over_a_new_calibration(original_costs):
    """A value set after the calibration is the one in force; recalibrating replaces it."""
    pyttn.calibrate_placement()
    pyttn.set_host_svd_costs(host_svd_size=0.0, node_host_elements=0.0, node_host_qr_elements=0.0)
    costs = pyttn.get_host_svd_costs()
    assert costs["host_svd_size"] == 0.0 and costs["node_host_elements"] == 0.0
    r = pyttn.calibrate_placement()
    assert r["host_svd_size"] > 0.0


def test_routes_give_the_same_truncation(original_costs):
    """A truncation of a device only state with every decomposition on the device matches one with the small ones on the host."""
    from pyttn import ntreeBuilder, ttn, matrix_element

    topo = ntreeBuilder.mps_tree([4] * 8, 32)
    ref = ttn(topo, dtype=np.complex128)
    ref.set_seed(5)
    ref.random()
    ref.normalise()
    states = {}
    for where in ("device", "small_on_host"):
        if where == "device":
            pyttn.set_host_svd_costs(host_svd_size=0.0, node_host_elements=0.0, node_host_qr_elements=0.0)
        else:
            pyttn.set_host_svd_costs(host_svd_size=4096.0, node_host_elements=0.0, node_host_qr_elements=0.0)
        A = ref.to_device(gpu_threshold=0)
        A.truncate(1e-8, 0)
        states[where] = A
    a, b = states["device"], states["small_on_host"]
    ov = abs(complex(matrix_element(a, b, nbuffers=1)(a, b)))
    na = np.sqrt(abs(complex(matrix_element(a, nbuffers=1)(a, a))))
    nb = np.sqrt(abs(complex(matrix_element(b, nbuffers=1)(b, b))))
    assert abs(na - nb) < 1e-12 * na
    assert abs(ov / (na * nb) - 1.0) < 1e-12


def _run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()


def test_disabled_calibration_keeps_shipped_defaults():
    code = (
        "import pyttn\n"
        "pyttn.set_placement_calibration(False)\n"
        "from pyttn import ntreeBuilder, ttn\n"
        "A = ttn(ntreeBuilder.mps_tree([2] * 4, 4), backend='cuda')\n"
        "c = pyttn.get_host_svd_costs()\n"
        "print('RESULT', A.gpu_threshold, c['default_gpu_threshold'], c['node_host_elements'], c['host_svd_size'])\n"
    )
    out = _run(code)
    assert out[out.index("RESULT") + 1:] == ["4096", "4096.0", "8000.0", "256.0"]


def test_first_cuda_state_calibrates():
    """With nothing set, the first cuda state takes calibrated crossovers, and a later value set by the user replaces them."""
    code = (
        "import pyttn\n"
        "from pyttn import ntreeBuilder, ttn\n"
        "A = ttn(ntreeBuilder.mps_tree([2] * 4, 4), backend='cuda')\n"
        "t = A.gpu_threshold\n"
        "r = pyttn.get_host_svd_costs()\n"
        "pyttn.set_host_svd_costs(default_gpu_threshold=5.0)\n"
        "print('RESULT', t == r['default_gpu_threshold'], A.gpu_threshold)\n"
    )
    out = _run(code)
    assert out[out.index("RESULT") + 1:] == ["True", "5"]
