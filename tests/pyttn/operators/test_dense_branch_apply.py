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
    combine,
    sop_operator,
    sop_ttn_contraction,
    system_modes,
    tls_mode,
    ttn,
    ttnExpression,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import identical_states, requires_cuda  # noqa: E402

# A branch node of a ttno may carry a dense section: a numeric core over its children's operator indices.  ttnExpression applies
# it by contracting the core directly with the node tensor and with the factors the zipup / cbc carry into the node, where the
# sparse (sum of product) part of the node is scattered into the raw merged tensor.  These tests pin the dense contraction, on
# its own, alongside sparse terms, and within one mixed operator.
#
# The oracle throughout is numpy: the gates embedded over every mode with the identity elsewhere, multiplied together in
# application order, applied to the state's own dense amplitude vector.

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


def _dense(B):
    """The state's dense amplitude vector as numpy, from either backend."""
    v = B.todense()
    if "cuda" in type(v).__module__:
        # a device vector: the host tensor types have a converting constructor from them
        v = tp.linalg.vector_complex(v)
    return np.array(v)


def _evaluate(terms, mode, backend="blas"):
    expr = ttnExpression(backend=backend)
    for t in terms:
        expr += t
    expr.mode = getattr(tp.eval_mode, mode)
    return _dense(expr.evaluate())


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
@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
@pytest.mark.parametrize("dense_cores", [True, False])
def test_gate_layer_matches_dense_oracle(topology, gates, label, mode, dense_cores):
    """A gate layer must reproduce the numpy oracle exactly, for dense and sparse ttno emissions alike, across chains (raw axes
    towards the next node) and trees (parent factors) - no truncation is possible at tol=0/nbond=0."""
    rng = np.random.default_rng(503)
    A = _state(_topologies()[topology])
    W, mats = _ttno(A, gates, rng, dense=dense_cores)
    psi = np.array(A.todense())
    # a random complex overall coefficient on the term, which for the dense section is applied only at the root
    c = -0.64 + 0.93j
    want = c * (_layer_matrix(gates, mats) @ psi)

    got = _evaluate([sop_ttn_contraction(W, A, coeff=c)], mode)
    err = float(np.max(np.abs(got - want)))
    assert err < 1e-12, f"{label}: the result differs from the oracle by {err}"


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


def _tfim_operator(A):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H, Hm = _tfim()
    return sop_operator(H, A, sysinf), Hm


@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
def test_dense_gate_layer_summed_with_a_sparse_hamiltonian(topology, mode):
    """A dense-core gate layer and a sparse autoSOP Hamiltonian, with different random complex coefficients, merged at the same
    branch nodes in one expression: the dense contraction has to land on the gate layer's own block of every axis, beside the
    raw scatter of the Hamiltonian."""
    A = _state(_topologies()[topology])
    gates = [[0, 1], [2, 3, 4]]
    W, mats = _ttno(A, gates, np.random.default_rng(307), dense=True)
    Hop, Hm = _tfim_operator(A)

    c1 = 0.81 + 0.44j
    c2 = -1.17 + 0.29j
    psi = np.array(A.todense())
    want = c1 * (_layer_matrix(gates, mats) @ psi) + c2 * (Hm @ psi)

    got = _evaluate([sop_ttn_contraction(W, A, coeff=c1), sop_ttn_contraction(Hop, A, coeff=c2)], mode)
    assert float(np.max(np.abs(got - want))) < 1e-12


@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
def test_mixed_operator_matches_dense_oracle(topology, mode):
    """One operator whose branch nodes hold a dense section and sparse terms side by side (combine of a dense-core gate layer
    and a sparse Hamiltonian), the root included, whose terms all sum on its single parent index."""
    A = _state(_topologies()[topology])
    gates = [[0, 1], [2, 3, 4]]
    W, mats = _ttno(A, gates, np.random.default_rng(307), dense=True)
    Hop, Hm = _tfim_operator(A)
    mixed = combine(W, Hop)

    c = 0.81 + 0.44j
    psi = np.array(A.todense())
    want = c * ((_layer_matrix(gates, mats) + Hm) @ psi)

    got = _evaluate([sop_ttn_contraction(mixed, A, coeff=c)], mode)
    assert float(np.max(np.abs(got - want))) < 1e-12


@requires_cuda
@pytest.mark.parametrize("topology", ["mps", "balanced", "unbalanced"])
@pytest.mark.parametrize("gates,label", [GATE_LAYERS[1], GATE_LAYERS[3], GATE_LAYERS[5]])
def test_dense_cores_on_cuda(topology, gates, label):
    """The same contraction on the gpu, checked against the same numpy oracle, not merely against the cpu result."""
    topo = _topologies()[topology]
    states = identical_states(topo, seed=3)
    A_cpu, A_gpu = states["blas"], states["cuda"]
    psi = np.array(A_cpu.todense())

    W_cpu, mats = _ttno(A_cpu, gates, np.random.default_rng(101), dense=True)
    W_gpu, mats_gpu = _ttno(A_gpu, gates, np.random.default_rng(101), dense=True, backend="cuda")
    assert all(np.allclose(a, b) for a, b in zip(mats, mats_gpu)), "the two layers are not the same gates"

    c = 0.37 - 1.21j
    want = c * (_layer_matrix(gates, mats) @ psi)

    got_gpu = _evaluate([sop_ttn_contraction(W_gpu, A_gpu, coeff=c, backend="cuda")], "zipup", backend="cuda")
    got_cpu = _evaluate([sop_ttn_contraction(W_cpu, A_cpu, coeff=c)], "zipup")

    assert float(np.max(np.abs(got_gpu - want))) < 1e-11, f"{label}: cuda vs oracle"
    assert float(np.max(np.abs(got_gpu - got_cpu))) < 1e-11, f"{label}: cuda and cpu results differ"


def _evaluate_als(terms, guess, nsweeps=3):
    """The expression fitted by alternating least squares from the given initial guess, without truncation."""
    expr = ttnExpression()
    for t in terms:
        expr += t
    expr.mode = tp.eval_mode.als
    expr.als_guess = getattr(tp.eval_mode, guess)
    expr.nsweeps = nsweeps
    trial = tp.ttn_complex()
    expr.evaluate(trial)
    return _dense(trial)


@pytest.mark.parametrize("arity", [2, 3])
@pytest.mark.parametrize("gates,label", [([[0, 1]], "one gate, four leaves untouched"), ([[1, 4], [0, 5]], "far gates, two leaves untouched")])
@pytest.mark.parametrize("guess", ["zipup", "cbc"])
@pytest.mark.parametrize("dense_cores", [True, False])
def test_als_with_untouched_leaves(arity, gates, label, guess, dense_cores):
    """A layer that leaves a leaf untouched still has to act on it, as the identity.  The least squares sweep contracts the
    operator between two different states (the fit and the operand), so the environments of the untouched nodes are overlap
    matrices and their mean fields carry the gates: flagged as implicit identities with identity mean fields they gave a zero
    result (or, their term carrying no coefficient, a crash on a ternary tree)."""
    rng = np.random.default_rng(709)
    A = _state(ntreeBuilder.mlmctdh_tree(DIMS, arity, 8))
    W, mats = _ttno(A, gates, rng, dense=dense_cores)
    want = _layer_matrix(gates, mats) @ np.array(A.todense())

    got = _evaluate_als([sop_ttn_contraction(W, A)], guess)
    err = float(np.max(np.abs(got - want)))
    assert np.linalg.norm(want) > 1e-3
    assert err < 1e-10, f"{label}: the fitted result differs from the oracle by {err}"
