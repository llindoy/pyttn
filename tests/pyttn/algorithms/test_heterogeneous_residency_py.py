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

"""The heterogeneous residency policy's Python factory kwargs.

``tdvp``/``dmrg``/``ShiftInvertDMRG`` accept three kwargs - ``gpu_threshold``,
``gpu_return_threshold`` and ``gpu_only`` - that are popped out of ``**kwargs``
before the C++ constructor sees them (it does not accept any of them) and
applied afterwards as properties on the constructed cuda engine only; see
``pyttn/ttns/algorithms/_residency_kwargs.py`` for the shared logic and
``test_heterogeneous_residency_cpp.py`` for the underlying C++-bound properties these
kwargs sit on top of.

This module tests the Python-level kwarg plumbing itself (defaults, the
``gpu_only`` convenience alias, conflicting values, blas validation, pickling)
rather than the residency policy's numerical effect, which is already covered
by ``test_heterogeneous_residency_cpp.py``.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_golden import _seeded_ttn, _tfim  # noqa: E402

from pyttn import (  # noqa: E402
    ShiftInvertDMRG,
    dmrg,
    ntreeBuilder,
    sop_operator,
    tdvp,
)

#: The planned heterogeneous placement band (see _residency_kwargs.py).
BAND = (1 << 15, 1 << 14)


def _case(backend):
    """A small deterministic TFIM ttn + sop_operator, on ``backend``.

    Small enough that constructing (not running) every one of the five
    factory variants below on it is cheap; the tests here are about the
    kwarg plumbing, not about actually sweeping.
    """
    N, chi = 4, 4
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    A = _seeded_ttn(topo, backend, seed=1)
    sysinf, H = _tfim(N)
    h = sop_operator(H, A, sysinf)
    return A, h


# ---------------------------------------------------------------------------
# the five factory variants: tdvp x{onesite,subspace}, dmrg x{onesite,subspace},
# shift-invert dmrg
# ---------------------------------------------------------------------------


def _make_tdvp_onesite(A, h, **kwargs):
    return tdvp(A, h, krylov_dim=4, **kwargs)


def _make_tdvp_subspace(A, h, **kwargs):
    return tdvp(A, h, expansion="subspace", krylov_dim=4, subspace_krylov_dim=2, subspace_neigs=1, **kwargs)


def _make_dmrg_onesite(A, h, **kwargs):
    return dmrg(A, h, krylov_dim=4, **kwargs)


def _make_dmrg_subspace(A, h, **kwargs):
    return dmrg(A, h, expansion="subspace", krylov_dim=4, subspace_krylov_dim=2, subspace_neigs=1, **kwargs)


def _make_shift_invert_dmrg(A, h, **kwargs):
    return ShiftInvertDMRG(A, h, krylov_dim=4, **kwargs)


FACTORIES = {
    "tdvp_onesite": _make_tdvp_onesite,
    "tdvp_subspace": _make_tdvp_subspace,
    "dmrg_onesite": _make_dmrg_onesite,
    "dmrg_subspace": _make_dmrg_subspace,
    "shift_invert_dmrg": _make_shift_invert_dmrg,
}


# ---------------------------------------------------------------------------
# 1. blas: the kwargs are accepted-and-ignored in their "no policy requested"
#    form, and rejected when they ask for an actual host placement that blas
#    (a single memory space) cannot give.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_blas_accepts_no_op_residency_kwargs(name):
    A, h = _case("blas")
    make = FACTORIES[name]
    # the defaults
    make(A, h)
    # explicitly spelled out, still a no-op on blas
    make(A, h, gpu_only=True)
    make(A, h, gpu_threshold=0)
    make(A, h, gpu_only=True, gpu_threshold=0, gpu_return_threshold=999)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_blas_rejects_gpu_only_false(name):
    A, h = _case("blas")
    with pytest.raises(ValueError):
        FACTORIES[name](A, h, gpu_only=False)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_blas_rejects_nonzero_gpu_threshold(name):
    A, h = _case("blas")
    with pytest.raises(ValueError):
        FACTORIES[name](A, h, gpu_threshold=8)


# ---------------------------------------------------------------------------
# 2. cuda: the actual resolution semantics (defaults, gpu_only alias, explicit
#    round trip, conflicts, pickling)
# ---------------------------------------------------------------------------


@requires_cuda
def test_cuda_defaults_are_gpu_only():
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4)
    assert sweep.gpu_only()
    assert sweep.gpu_threshold == 0


@requires_cuda
def test_cuda_gpu_only_false_gives_planned_band():
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4, gpu_only=False)
    assert not sweep.gpu_only()
    assert sweep.gpu_threshold == BAND[0]
    assert sweep.gpu_return_threshold == BAND[1]


@requires_cuda
def test_cuda_gpu_only_false_respects_explicit_return_threshold():
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4, gpu_only=False, gpu_return_threshold=100)
    assert sweep.gpu_threshold == BAND[0]
    assert sweep.gpu_return_threshold == 100


@requires_cuda
def test_cuda_explicit_thresholds_round_trip():
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4, gpu_threshold=64, gpu_return_threshold=32)
    assert sweep.gpu_threshold == 64
    assert sweep.gpu_return_threshold == 32


@requires_cuda
def test_cuda_gpu_only_true_is_a_noop_default():
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4, gpu_only=True)
    assert sweep.gpu_only()
    assert sweep.gpu_threshold == 0


@requires_cuda
def test_cuda_conflicting_gpu_only_and_threshold_raise():
    A, h = _case("cuda")
    with pytest.raises(ValueError):
        dmrg(A, h, krylov_dim=4, gpu_only=True, gpu_threshold=64)


@requires_cuda
def test_cuda_kwargs_pickle_roundtrip():
    """The thresholds are in the cereal archive, so pickling an engine
    constructed through the kwargs carries them - see test_dmrg_serialise.py
    for the pattern this follows."""
    A, h = _case("cuda")
    sweep = dmrg(A, h, krylov_dim=4, gpu_threshold=64, gpu_return_threshold=32)
    sweep2 = pickle.loads(pickle.dumps(sweep))
    assert sweep2.gpu_threshold == 64
    assert sweep2.gpu_return_threshold == 32


# ---------------------------------------------------------------------------
# 3. end to end: gpu_only=False actually still gives the same physics
# ---------------------------------------------------------------------------


@requires_cuda
def test_cuda_gpu_only_false_matches_default_dynamics():
    """TDVP(A, H, gpu_only=False) reproduces TDVP(A, H) energies over a few
    steps - the kwarg opts a placement policy in, not a different physical
    result (see test_heterogeneous_residency_cpp.py::test_all_host_matches_pure_cuda
    for the analogous, more thorough C++-level check)."""
    from pyttn import matrix_element

    N, chi = 6, 6
    topo = ntreeBuilder.mps_tree([2] * N, chi)
    sysinf, H = _tfim(N)

    A1 = _seeded_ttn(topo, "cuda", seed=3)
    h1 = sop_operator(H, A1, sysinf)
    sweep1 = tdvp(A1, h1, krylov_dim=8)
    sweep1.dt = 0.02
    sweep1.coefficient = -1.0j

    A2 = _seeded_ttn(topo, "cuda", seed=3)
    h2 = sop_operator(H, A2, sysinf)
    sweep2 = tdvp(A2, h2, krylov_dim=8, gpu_only=False)
    sweep2.dt = 0.02
    sweep2.coefficient = -1.0j
    assert not sweep2.gpu_only()

    mel1 = matrix_element(A1, nbuffers=1)
    mel2 = matrix_element(A2, nbuffers=1)
    for _ in range(3):
        sweep1.step(A1, h1)
        sweep2.step(A2, h2)
        e1 = complex(mel1(h1, A1))
        e2 = complex(mel2(h2, A2))
        assert abs(e1 - e2) < 1e-8, f"gpu_only=False diverged from the default: {e1} vs {e2}"
