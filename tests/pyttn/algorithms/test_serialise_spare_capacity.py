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

"""Serialising a state whose node buffers carry spare capacity.

An adaptive run keeps every node buffer at the capacity tree's size while the
occupied shape is smaller, so ``capacity > size`` at every node.  The cuda
serialisation staged ``size`` elements but copied ``capacity`` of them into
that staging vector - a heap overrun that segfaulted every checkpoint of a
cuda state taken part way through an adaptive run.  These tests pickle such a
state on both backends and require the round trip to reproduce an exact
matrix element.  The small-gemm JIT path is switched off for the comparison:
the copy is stored without the spare capacity, so its buffers have other
leading dimensions, the JIT picks other kernels and the energy moves by one ulp.
"""

import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

import pyttn
from pyttn import matrix_element, ntreeBuilder, sop_operator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_models import _boson_chain, _seeded_ttn  # noqa: E402


@pytest.fixture(autouse=True)
def small_gemm_off():
    """Disable the small-gemm fast path for the test and restore it afterwards."""
    enabled = pyttn.get_small_gemm()
    pyttn.set_small_gemm(False)
    yield
    pyttn.set_small_gemm(enabled)


def _spare_capacity_state(backend):
    """A seeded chi0 = 4 state inside a chi = 16 capacity tree, plus its Hamiltonian."""
    N, dim = 6, 3
    chi0, chi = 4, 16
    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = _seeded_ttn(topo, backend, capacity=capacity, seed=5)
    sysinf, H = _boson_chain(N, dim=dim)
    return A, H, sysinf


def _energy(A, H, sysinf):
    h = sop_operator(H, A, sysinf)
    mel = matrix_element(A, nbuffers=1)
    return complex(mel(h, A))


def _root_shape(A):
    """(hrank, dimen, max_hrank, max_dimen) of the root node.

    The root alone shows the spare capacity: its dimen is the product of the
    occupied child bonds while max_dimen is the product of the capacity ones.
    Each pybind step is assigned separately rather than chained.
    """
    root = A.node(0)
    d = root.data()
    return (d.hrank(False), d.dimen(False), d.max_hrank(), d.max_dimen())


def _check_round_trip(backend):
    A, H, sysinf = _spare_capacity_state(backend)
    e_before = _energy(A, H, sysinf)

    A2 = pickle.loads(pickle.dumps(A))
    e_after = _energy(A2, H, sysinf)

    assert e_after == e_before
    shape, shape2 = _root_shape(A), _root_shape(A2)
    assert shape2 == shape
    hrank, dimen, max_hrank, max_dimen = shape
    assert dimen < max_dimen, "test state must carry spare capacity"


def test_blas_round_trip_with_spare_capacity():
    _check_round_trip("blas")


@requires_cuda
def test_cuda_round_trip_with_spare_capacity():
    _check_round_trip("cuda")
