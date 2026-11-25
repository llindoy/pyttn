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

import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest
import pyttn

from pyttn import (
    SOP,
    boson_mode,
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
from pyttn.testing import has_cuda, requires_cuda

# to_host / to_device and the cross-backend constructors of ttn and ms_ttn: a state moved
# between the blas and cuda backends keeps its tensors, bond dimensions, capacities,
# orthogonality centre and frozen flags, and evolves as a state built on that backend does.

N = 6
NSET = 2


def _ttn_model():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _ms_model():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(4)
    H = multiset_SOP(NSET, N)
    for s in range(NSET):
        for i in range(N):
            H[s, s] += (1.0 + 0.3 * s) * sOP("n", i)
        for i in range(N - 1):
            H[s, s] += 0.2 * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    H[0, 1] += 0.3 * (sOP("a", 0) + sOP("adag", 0))
    H[1, 0] += 0.3 * (sOP("a", 0) + sOP("adag", 0))
    return sysinf, H


def _ttn_state(seed=11):
    """A blas ttn with spare capacity (bond 4 in a capacity 8 tree) centred away from the root."""
    A = ttn(ntreeBuilder.mps_tree([2] * N, 4), ntreeBuilder.mps_tree([2] * N, 8), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    A.set_orthogonality_centre(3)
    return A


def _ms_state(seed=11):
    A = ms_ttn(NSET, ntreeBuilder.mps_tree([4] * N, 3), ntreeBuilder.mps_tree([4] * N, 8), dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    A.set_orthogonality_centre(3)
    return A


def _operator(A):
    if "ms_ttn" in type(A).__name__:
        sysinf, H = _ms_model()
        return ms_sop_operator(H, A, sysinf)
    sysinf, H = _ttn_model()
    return sop_operator(H, A, sysinf)


def _describe(A):
    """Everything a transfer must preserve, read from a blas state."""
    assert A.backend() == "blas"
    # read from a copy: mutable access to the nodes drops the orthogonality centre of the state it is made on
    A = type(A)(A)
    out = dict(
        dims={tuple(k): list(np.atleast_1d(v)) for k, v in A.bond_dimensions().items()},
        caps={tuple(k): list(np.atleast_1d(v)) for k, v in A.bond_capacities().items()},
        has_centre=A.has_orthogonality_centre(),
        centre=A.orthogonality_centre(),
        frozen=[bool(n.is_frozen()) for n in A],
        nodes=[],
    )
    for i in range(A.ntensors()):
        d = A[i]
        sets = d if isinstance(d, (list, tuple)) else [d]
        out["nodes"].append(
            [(np.array(s.as_matrix(), copy=True), s.hrank(False), list(s.dims()), s.max_hrank(), list(s.max_dims()), s.capacity()) for s in sets]
        )
    return out


def _assert_same(a, b, exact=True, tol=0.0):
    for key in ("dims", "caps", "has_centre", "centre", "frozen"):
        assert a[key] == b[key], key
    assert len(a["nodes"]) == len(b["nodes"])
    for na, nb in zip(a["nodes"], b["nodes"]):
        assert len(na) == len(nb)
        for sa, sb in zip(na, nb):
            assert sa[1:] == sb[1:]
            assert sa[0].shape == sb[0].shape
            if exact:
                assert np.array_equal(sa[0], sb[0])
            else:
                assert np.abs(sa[0] - sb[0]).max() <= tol


def _energy(A):
    h = _operator(A)
    mel = matrix_element(A, nbuffers=1)
    return complex(mel(h, A))


def _step(A, nstep=2):
    h = _operator(A)
    sweep = tdvp(A, h, krylov_dim=10)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    for _ in range(nstep):
        sweep.step(A, h)
    mel = matrix_element(A, nbuffers=1)
    return complex(mel(h, A))


def _transplant(A, cls):
    """The serialisation route to the other backend, which predates to_device."""
    B = cls.__new__(cls)
    B.__setstate__(A.__getstate__())
    return B


STATES = [_ttn_state, _ms_state]


@pytest.mark.parametrize("make", STATES)
def test_to_host_of_a_host_state_is_a_copy(make):
    A = make()
    ref = _describe(A)
    B = A.to_host()
    assert type(B) is type(A)
    _assert_same(ref, _describe(B))
    B.random()
    _assert_same(ref, _describe(A))


@pytest.mark.skipif(has_cuda(), reason="this build has the cuda backend")
@pytest.mark.parametrize("make", STATES)
def test_to_device_without_cuda_raises(make):
    with pytest.raises(RuntimeError, match="CUDA"):
        make().to_device()


@requires_cuda
@pytest.mark.parametrize("make", STATES)
def test_round_trip_is_exact(make):
    A = make()
    ref = _describe(A)
    D = A.to_device()
    assert D.backend() == "cuda"
    assert D.gpu_threshold == pyttn.get_host_svd_costs()["default_gpu_threshold"]
    B = D.to_host()
    assert type(B) is type(A)
    _assert_same(ref, _describe(B))
    _assert_same(ref, _describe(A))
    # the constructors the two methods are sugar for
    _assert_same(ref, _describe(type(A)(type(D)(A))))
    # a device state copied on the device
    _assert_same(ref, _describe(D.to_device().to_host()))
    assert abs(D.norm() - A.norm()) < 1e-13
    assert abs(_energy(D) - _energy(A)) < 1e-12


@requires_cuda
@pytest.mark.parametrize("make", STATES)
def test_round_trip_keeps_the_host_random_engine(make):
    A = make()
    B = A.to_device().to_host()
    A.random()
    B.random()
    _assert_same(_describe(A), _describe(B))


@requires_cuda
@pytest.mark.parametrize("make", STATES)
def test_step_after_to_device_matches_a_device_state(make):
    A = make()
    e_host = _step(A.to_host())
    # both on the device only: a placement that sends work to LAPACK gives results that depend on the alignment of host buffers
    D = A.to_device(gpu_threshold=0)
    native = _transplant(A, type(D))
    native.gpu_threshold = 0
    e_dev = _step(D)
    e_native = _step(native)
    assert abs(e_dev - e_native) < 1e-12
    assert abs(e_dev - e_host) < 1e-9
    _assert_same(_describe(native.to_host()), _describe(D.to_host()), exact=False, tol=1e-12)


@requires_cuda
@pytest.mark.parametrize("make", STATES)
def test_to_device_gpu_threshold(make):
    A = make()
    e_host = _step(A.to_host())
    D = A.to_device(gpu_threshold=20)
    assert D.gpu_threshold == 20
    assert D.gpu_return_threshold == 20
    D.apply_residency_policy()
    assert 0 < D.device_resident_nodes() < D.ntensors()
    # the policy stays with device states and is not carried onto the host
    assert D.to_device().gpu_threshold == 20
    assert D.to_device(gpu_threshold=0).gpu_threshold == 0
    assert D.to_host().gpu_threshold == 0
    assert abs(_step(D) - e_host) < 1e-9


@requires_cuda
@pytest.mark.parametrize("make, factory", [(_ttn_state, ttn), (_ms_state, ms_ttn)])
def test_factory_copy_keeps_the_backend_of_the_copied_state(make, factory):
    A = make()
    D = A.to_device()
    C = factory(D)
    assert C.backend() == "cuda"
    assert type(C) is type(D)
    _assert_same(_describe(A), _describe(C.to_host()))
