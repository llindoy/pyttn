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

import functools
import sys

import numpy as np
import pytest

import pyttn.ttnpp as tp
from pyttn import (
    SOP,
    Op,
    OpLayer,
    ntree,
    ntreeBuilder,
    sOP,
    sop_operator,
    sop_ttn_contraction,
    system_modes,
    tls_mode,
    ttn,
    ttnExpression,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import identical_states, requires_cuda  # noqa: E402

# The fused branch contraction of ttnExpression (zipup / cbc) contracts each child's carried
# factor into a branch node's operator blocks one block at a time, instead of first scattering
# every block into the node's full merged tensor (every axis widened by its operator bond).  A
# node whose operator carries a dense section used to be excluded from that route; these tests
# pin down the block enumeration of the dense section against a dense oracle.
#
# The oracle throughout is numpy: the gates embedded over every mode with the identity
# elsewhere, multiplied together in application order, applied to the state's own dense
# amplitude vector.  Nothing here compares one tensor-network path against another as its only
# check, and every case is also run with the fused route switched off, so a wrong answer cannot
# hide behind both paths sharing a bug.

N = 6
DIMS = [2] * N


def _topologies():
    return {
        # a chain, so every branch node has one leaf child and one subtree child
        "mps": ntreeBuilder.mps_tree(DIMS, 16),
        # a balanced binary tree, so branch nodes at two different depths carry gates
        "balanced": ntreeBuilder.mlmctdh_tree(DIMS, 2, 16),
        # deliberately lopsided: a leaf pair under one arm, a nested chain under the other,
        # so the depth at which a gate's support meets a branch node differs per arm
        "unbalanced": ntree("(1(16(2)(2))(16(2)(16(2)(16(2)(2)))))"),
    }


def _state(topo, seed=3):
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _gate(modes, rng, backend="blas"):
    """A non-unitary random gate with a random complex overall scale."""
    D = 2 ** len(modes)
    M = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    M = M * (rng.normal() + 1j * rng.normal())
    return Op(M, list(modes), [2] * len(modes), dtype=np.complex128, backend=backend), M


def _embed(M, modes, n=N):
    """M acting on `modes` (in that order), the identity elsewhere, as a dense 2**n matrix."""
    nm = len(modes)
    D = 2**n
    out = np.zeros((D, D), dtype=np.complex128)
    for i in range(D):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        ia = 0
        for m in modes:
            ia = ia * 2 + bits[m]
        for oa in range(2**nm):
            c = M[oa, ia]
            if c == 0:
                continue
            ob = list(bits)
            rem = oa
            for k in range(nm - 1, -1, -1):
                ob[modes[k]] = rem & 1
                rem >>= 1
            j = 0
            for b in ob:
                j = j * 2 + b
            out[j, i] += c
    return out


def _layer_matrix(gates, mats):
    """The dense matrix of the whole layer: gates[0] acts first."""
    D = 2**N
    U = np.eye(D, dtype=np.complex128)
    for modes, M in zip(gates, mats):
        U = _embed(M, modes) @ U
    return U


def _ttno(A, gates, rng, dense, backend="blas"):
    layer = OpLayer(backend=backend)
    mats = []
    for g in gates:
        op, M = _gate(g, rng, backend=backend)
        layer.append(op)
        mats.append(M)
    return layer.build(A, dense=dense), mats


def _evaluate_state(terms, mode, fused, force, backend="blas"):
    expr = ttnExpression(backend=backend)
    for t in terms:
        expr += t
    expr.mode = mode
    expr.fused_branch_contraction = fused
    expr.fused_branch_force = force
    expr.reset_fused_branch_statistics()
    B = expr.evaluate()
    return B, expr.fused_branch_statistics()


def _dense(B):
    """The state's dense amplitude vector as numpy, from either backend."""
    v = B.todense()
    if "cuda" in type(v).__module__:
        # a device vector: the host tensor types have a converting constructor from them
        v = tp.linalg.vector_complex(v)
    return np.array(v)


def _evaluate(terms, mode, fused, force, backend="blas"):
    B, stats = _evaluate_state(terms, mode, fused, force, backend)
    return _dense(B), stats


def _nbranch(A):
    """The number of non-leaf nodes of A."""
    count = [0]

    def rec(node):
        if not node.is_leaf():
            count[0] += 1
            for c in range(node.data().nmodes()):
                rec(node.child(c))

    rec(A.node(0))
    return count[0]


GATE_LAYERS = [
    ([[3]], "one body"),
    ([[0, 1]], "two body, adjacent"),
    ([[1, 4]], "two body, far apart"),
    ([[0, 2, 5]], "three body, spread over the whole tree"),
    ([[1, 2, 3]], "three body, contiguous"),
    ([[0, 1], [2, 3], [4, 5]], "a brick layer of disjoint two body gates"),
    ([[1, 2], [3, 4]], "a staggered brick layer"),
    ([[0, 1], [1, 2]], "overlapping supports, so the order matters"),
    ([[1, 3, 5], [0, 2]], "a three body gate alongside a disjoint two body one"),
]


@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("gates,label", GATE_LAYERS)
@pytest.mark.parametrize("mode", ["zipup", "cbc"])
def test_dense_cores_fused_matches_dense_oracle(topology, gates, label, mode):
    """With dense ttno cores, the fused route (forced) and the raw scatter must both reproduce
    the numpy oracle exactly - no truncation is possible at tol=0/nbond=0 either way."""
    rng = np.random.default_rng(101)
    A = _state(_topologies()[topology])
    W, mats = _ttno(A, gates, rng, dense=True)

    psi = np.array(A.todense())
    # a random complex overall coefficient on the term, which for the dense section is applied
    # only at the root - the one place the block coefficient is not just the dense entry
    c = 0.37 - 1.21j
    want = c * (_layer_matrix(gates, mats) @ psi)

    emode = getattr(tp.eval_mode, mode)
    term = sop_ttn_contraction(W, A, coeff=c)

    got_fused, stats_fused = _evaluate([term], emode, True, True)
    got_raw, stats_raw = _evaluate([term], emode, False, False)

    # every branch node's merge must have gone the fused way, or the dense section was not
    # enumerated and this case silently tested nothing.  cbc merges each node more than once
    # (its pass B leave-one-out and its pass C), so only zipup pins the count exactly.
    assert stats_fused["fused"] >= _nbranch(A), f"{label}: too few fused merges: {stats_fused}"
    if mode == "zipup":
        assert stats_fused["fused"] == _nbranch(A), f"{label}: not every branch node was fused: {stats_fused}"
        assert stats_fused["raw"] == 0, f"{label}: a branch node fell back to the raw scatter: {stats_fused}"
    assert stats_raw["fused"] == 0, f"{label}: the fused route ran with it switched off: {stats_raw}"

    err_fused = float(np.max(np.abs(got_fused - want)))
    err_raw = float(np.max(np.abs(got_raw - want)))
    assert err_raw < 1e-12, f"{label}: the raw scatter itself differs from the oracle by {err_raw}"
    assert err_fused < 1e-12, f"{label}: the fused dense blocks differ from the oracle by {err_fused}"


@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("gates,label", GATE_LAYERS)
def test_dense_and_sparse_cores_agree_under_the_fused_route(topology, gates, label):
    """The dense and sparse emissions of the same ttno are exact reorderings of one another, so
    the fused route must give the same state for both - this is what pins the dense block's
    child/parent operator indices to the sparse enumeration's own."""
    A = _state(_topologies()[topology])

    W_dense, mats_d = _ttno(A, gates, np.random.default_rng(211), dense=True)
    W_sparse, mats_s = _ttno(A, gates, np.random.default_rng(211), dense=False)
    assert all(np.allclose(a, b) for a, b in zip(mats_d, mats_s))

    dense, _ = _evaluate([sop_ttn_contraction(W_dense, A)], tp.eval_mode.zipup, True, True)
    sparse, _ = _evaluate([sop_ttn_contraction(W_sparse, A)], tp.eval_mode.zipup, True, True)

    err = float(np.max(np.abs(dense - sparse)))
    assert err < 1e-12, f"{label}: dense and sparse cores differ by {err} under the fused route"


def _tfim(n=N):
    """A short-ranged Hamiltonian and its dense matrix, so a sparse autoSOP term can be summed
    with a dense gate layer in the same expression."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def kron(ops):
        return functools.reduce(np.kron, ops)

    H = SOP(n)
    Hm = np.zeros((2**n, 2**n), dtype=np.complex128)
    for i in range(n):
        H += -0.7 * sOP("sx", i)
        Hm += -0.7 * kron([sx if k == i else np.eye(2) for k in range(n)])
    for i in range(n - 1):
        H += 1.3 * sOP("sz", i) * sOP("sz", i + 1)
        Hm += 1.3 * kron([sz if k in (i, i + 1) else np.eye(2) for k in range(n)])
    return H, Hm


@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
def test_dense_gate_layer_summed_with_a_sparse_hamiltonian(topology):
    """A dense-core gate layer and a sparse autoSOP Hamiltonian, with different random complex
    coefficients, merged at the same branch nodes in one expression: the fused route has to
    enumerate the blocks of a dense term and a sparse term side by side and place each at its
    own offset along every axis."""
    A = _state(_topologies()[topology])
    gates = [[0, 1], [2, 3, 4]]
    W, mats = _ttno(A, gates, np.random.default_rng(307), dense=True)

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H, Hm = _tfim()
    Hop = sop_operator(H, A, sysinf)

    c1 = 0.81 + 0.44j
    c2 = -1.17 + 0.29j
    psi = np.array(A.todense())
    want = c1 * (_layer_matrix(gates, mats) @ psi) + c2 * (Hm @ psi)

    terms = [
        sop_ttn_contraction(W, A, coeff=c1),
        sop_ttn_contraction(Hop, A, coeff=c2),
    ]

    got_fused, stats = _evaluate(terms, tp.eval_mode.zipup, True, True)
    got_raw, _ = _evaluate(terms, tp.eval_mode.zipup, False, False)

    assert stats["fused"] == _nbranch(A) and stats["raw"] == 0, stats
    assert float(np.max(np.abs(got_raw - want))) < 1e-12
    assert float(np.max(np.abs(got_fused - want))) < 1e-12
    assert float(np.max(np.abs(got_fused - got_raw))) < 1e-12


def test_cost_model_prefers_the_fused_route_where_the_operator_bond_widens():
    """A layer whose gates straddle subtrees, so the raw merged tensor really is wider than the
    result on every axis, must pick the fused route of its own accord.  No oracle here, the state
    being too large to make dense; correctness is the tests above."""
    n = 16
    dims = [2] * n
    A = _state(ntreeBuilder.mlmctdh_tree(dims, 2, 64), seed=5)
    straddling = [[i, i + 1] for i in range(1, n - 2, 2)]
    W, _ = _ttno(A, straddling, np.random.default_rng(401), dense=True)
    _, stats = _evaluate([sop_ttn_contraction(W, A)], tp.eval_mode.zipup, True, False)
    assert stats["fused"] > 0, f"the cost estimate never chose the fused route: {stats}"


@requires_cuda
@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("gates,label", [GATE_LAYERS[1], GATE_LAYERS[3], GATE_LAYERS[5]])
def test_dense_cores_fused_on_cuda(topology, gates, label):
    """The same enumeration on the gpu.  The dense coefficients live on the device there, so the
    block list has to be built from a host copy of them - a mistake that costs nothing on the
    cpu.  Checked against the same numpy oracle, not merely against the cpu result."""
    topo = _topologies()[topology]
    states = identical_states(topo, seed=3)
    A_cpu, A_gpu = states["blas"], states["cuda"]
    psi = np.array(A_cpu.todense())

    W_cpu, mats = _ttno(A_cpu, gates, np.random.default_rng(101), dense=True)
    W_gpu, mats_gpu = _ttno(A_gpu, gates, np.random.default_rng(101), dense=True, backend="cuda")
    assert all(np.allclose(a, b) for a, b in zip(mats, mats_gpu)), "the two layers are not the same gates"

    c = 0.37 - 1.21j
    want = c * (_layer_matrix(gates, mats) @ psi)

    got_gpu, stats_gpu = _evaluate(
        [sop_ttn_contraction(W_gpu, A_gpu, coeff=c, backend="cuda")], tp.eval_mode.zipup, True, True, backend="cuda"
    )
    got_cpu, _ = _evaluate([sop_ttn_contraction(W_cpu, A_cpu, coeff=c)], tp.eval_mode.zipup, True, True)

    assert stats_gpu["fused"] == _nbranch(A_cpu) and stats_gpu["raw"] == 0, f"{label}: {stats_gpu}"
    assert float(np.max(np.abs(got_gpu - want))) < 1e-11, f"{label}: cuda fused vs oracle"
    assert float(np.max(np.abs(got_gpu - got_cpu))) < 1e-11, f"{label}: cuda and cpu fused results differ"
