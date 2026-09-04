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

"""Regression tests for the upcoming CUDA heterogeneous-residency backend change.

Two independent checks:

- ``test_matches_golden_bit_identical``: the cuda backend, run *today*
  (before the residency change), must reproduce ``data/heterogeneous_golden_cuda.json``
  exactly (string-for-string on every hex-encoded scalar).  This file is not
  shipped/generated automatically - it is captured once, ahead of the
  residency change, via::

      OMP_NUM_THREADS=1 python tests/pyttn/algorithms/heterogeneous_golden.py \\
          --backend cuda --out tests/pyttn/algorithms/data/heterogeneous_golden_cuda.json

  and re-captured only if a change is deliberately meant to alter cuda
  results (e.g. a real bugfix).  If it is absent, these tests skip with a
  clear message rather than failing, since a fresh checkout has no reason to
  have generated it yet.

- ``test_cpu_matches_cuda_sanity``: independent of the golden file, a loose
  (1e-8) cpu-vs-cuda energy check for every case, so the case suite itself is
  validated on both backends - a case that is accidentally backend-dependent
  by construction (e.g. leaking an ``A.random()`` call not routed through the
  identical-state helpers) would fail here even before any golden file exists.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_golden import _CASES, gpu_name  # noqa: E402

_GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "heterogeneous_golden_cuda.json"

_CASE_NAMES = sorted(_CASES)

# Cases whose pure-cuda output already varies run to run on the unmodified backend: the
# atomicAdd-based kernels (trace_grid_atomic, scatter_accumulate_block) have no fixed reduction
# order, and in the adaptive multiset case the resulting ~1e-15 noise feeds the expansion
# decisions (observed up to ~2e-12 in populations across repeated captures on the same build).
# Bit-identity cannot be demanded of them; they are compared at the listed tolerance instead.
_RUN_TO_RUN_NOISY = {"ms_ttn_tdvp_adaptive": 1e-10}


def _load_golden():
    if not _GOLDEN_PATH.exists():
        pytest.skip(
            f"{_GOLDEN_PATH} not found - generate it first with "
            f"`OMP_NUM_THREADS=1 python tests/pyttn/algorithms/heterogeneous_golden.py "
            f"--backend cuda --out {_GOLDEN_PATH}` on a cuda-enabled build."
        )
    with open(_GOLDEN_PATH) as f:
        golden = json.load(f)
    # a golden file is only meaningful on the GPU model that captured it (cuBLAS picks
    # different kernels, and so different rounding, per model), so a file that came from
    # another machine - e.g. copied in by a sync - must be reported as such, not as a
    # mysterious bit mismatch in whichever case happens to run first
    captured = golden.get("_meta", {}).get("gpu", "unknown")
    live = gpu_name()
    if "unknown" not in (captured, live) and captured != live:
        pytest.fail(
            f"{_GOLDEN_PATH} was captured on {captured!r} but this run is on {live!r}; golden data is "
            "GPU-model specific, so restore the file captured on this model or regenerate it from "
            "the pre-change build."
        )
    return golden


def _decode_c(pair) -> complex:
    return complex(float.fromhex(pair[0]), float.fromhex(pair[1]))


def _energies_as_complex(case: dict) -> list:
    return [_decode_c(p) for p in case["energies"]]


@requires_cuda
@pytest.mark.parametrize("case_name", _CASE_NAMES)
def test_matches_golden_bit_identical(case_name):
    """The cuda backend must reproduce the captured golden data exactly -
    every hex-encoded float/complex string byte-for-byte, and every max_bond
    int exactly."""
    golden = _load_golden()
    if case_name not in golden:
        pytest.fail(f"{_GOLDEN_PATH} has no entry for case {case_name!r}; it was captured from an older case set and needs regenerating.")

    live = _CASES[case_name]("cuda")
    expected = golden[case_name]

    assert live["max_bond"] == expected["max_bond"], f"{case_name}: max_bond differs\nlive:     {live['max_bond']}\nexpected: {expected['max_bond']}"
    if case_name in _RUN_TO_RUN_NOISY:
        for key in ("energies", "populations"):
            a = np.array([_decode_c(p) for p in np.reshape(live[key], (-1, 2))])
            b = np.array([_decode_c(p) for p in np.reshape(expected[key], (-1, 2))])
            assert a.shape == b.shape, f"{case_name}: {key} length differs"
            dev = float(np.max(np.abs(a - b))) if a.size else 0.0
            assert dev < _RUN_TO_RUN_NOISY[case_name], f"{case_name}: max|live-golden| {key} deviation = {dev:.3e}"
        return
    assert live["energies"] == expected["energies"], f"{case_name}: energies differ (not bit-identical)"
    assert live["populations"] == expected["populations"], f"{case_name}: populations differ (not bit-identical)"


@requires_cuda
@pytest.mark.parametrize("case_name", _CASE_NAMES)
def test_cpu_matches_cuda_sanity(case_name):
    """Loose cpu-vs-cuda agreement on the energy trace, independent of any
    golden file - validates the case set itself runs equivalently on both
    backends."""
    cpu = _energies_as_complex(_CASES[case_name]("cpu"))
    cuda = _energies_as_complex(_CASES[case_name]("cuda"))
    cpu = np.asarray(cpu, dtype=np.complex128)
    cuda = np.asarray(cuda, dtype=np.complex128)
    assert cpu.shape == cuda.shape, f"{case_name}: cpu/cuda produced different numbers of recorded steps"
    dev = float(np.max(np.abs(cpu - cuda))) if cpu.size else 0.0
    assert dev < 1e-8, f"{case_name}: max|cpu-cuda| energy deviation = {dev:.3e} exceeds 1e-8"


def test_case_set_is_nonempty():
    """A vacuous case set (e.g. everything accidentally filtered out above)
    would make every other test in this file trivially pass by skipping."""
    assert _CASE_NAMES, "heterogeneous_golden._CASES is empty"
