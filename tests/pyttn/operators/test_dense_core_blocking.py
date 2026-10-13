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
    Op,
    OpLayer,
    boson_mode,
    dmrg,
    matrix_element,
    site_operator,
    sOP,
    sop_operator,
    sop_ttn_contraction,
    system_modes,
    tdvp,
    ttn,
    ttnExpression,
)
from pyttn.ttnpp import to_dense_ttno

# The dense core engine cuts one core leg into blocks once its running tensor would outgrow dense_core_block_bytes.  A
# budget of one byte makes every dense contraction run one core index at a time, which must change nothing but rounding.

N, D = 6, 3
# root (degree 2) -> a degree 3 node and a degree 2 node holding another degree 2 node
FULL = "(1(6(3(3))(3(3))(3(3)))(6(6(3(3))(3(3)))(3(3))))"
SMALL = "(1(2(2(3))(2(3))(2(3)))(2(2(2(3))(2(3)))(2(3))))"


@pytest.fixture
def one_index_blocks():
    old = pyttn.get_dense_core_block_bytes()
    pyttn.set_dense_core_block_bytes(1)
    yield
    pyttn.set_dense_core_block_bytes(old)


def _state(topo, cap=None, seed=97):
    A = ttn(topo, dtype=complex) if cap is None else ttn(topo, cap, dtype=complex)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _hamiltonian():
    s = system_modes(N)
    for i in range(N):
        s[i] = boson_mode(D)
    sop = SOP(N)
    for i in range(N):
        sop += (1.0 + 0.1 * i) * sOP("n", i)
        for j in range(i + 1, N):
            sop += 0.2 / (1 + abs(i - j)) * (sOP("a", i) + sOP("adag", i)) * (sOP("a", j) + sOP("adag", j))
    return sop_operator(sop, _state(FULL), s), site_operator(sOP("n", 0), s)


def _sweeps(H, nop, adaptive):
    kw = dict(expansion="subspace", subspace_krylov_dim=8, subspace_neigs=4) if adaptive else {}
    res = []
    for algorithm in (dmrg, tdvp):
        A = _state(SMALL, FULL) if adaptive else _state(FULL)
        mel = matrix_element(A, nbuffers=1)
        sw = algorithm(A, H, krylov_dim=10, **kw)
        if adaptive:
            sw.spawning_threshold = 1e-6
            sw.minimum_unoccupied = 0
        if algorithm is tdvp:
            sw.dt = 0.05
            sw.coefficient = -1.0j
        for _ in range(4):
            sw.step(A, H) if algorithm is tdvp else sw(A, H)
            res += [mel(H, A), mel(nop, A), mel(A)]
    return np.array(res, dtype=complex)


def test_blocked_dense_sweeps_match_sparse(one_index_blocks):
    H, nop = _hamiltonian()
    assert np.max(np.abs(_sweeps(to_dense_ttno(H), nop, False) - _sweeps(H, nop, False))) < 1e-10


def test_blocked_dense_adaptive_sweeps_match_unblocked():
    # dense and sparse adaptive runs expand along different vectors, so the blocked run is held to the unblocked one
    H, nop = _hamiltonian()
    H = to_dense_ttno(H)
    whole = _sweeps(H, nop, True)
    old = pyttn.get_dense_core_block_bytes()
    pyttn.set_dense_core_block_bytes(1)
    try:
        blocked = _sweeps(H, nop, True)
    finally:
        pyttn.set_dense_core_block_bytes(old)
    assert np.max(np.abs(blocked - whole)) < 1e-9


@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
def test_blocked_dense_application_matches_sparse(one_index_blocks, mode):
    A = _state(FULL, seed=3)

    def layer(dense):
        rng = np.random.default_rng(11)
        ops = OpLayer()
        for g in ([0, 1], [2, 3, 4]):
            dim = D ** len(g)
            M = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            ops.append(Op(M, g, [D] * len(g), dtype=np.complex128))
        return ops.build(A, dense=dense)

    def apply(W):
        e = ttnExpression()
        e += sop_ttn_contraction(W, A, coeff=0.37 - 1.21j)
        e.mode = getattr(pyttn.eval_mode, mode)
        return np.asarray(e.evaluate().todense()).ravel()

    sparse, dense = apply(layer(False)), apply(layer(True))
    assert np.linalg.norm(dense - sparse) < 1e-10 * np.linalg.norm(sparse)
