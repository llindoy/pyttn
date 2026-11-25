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

import copy
import sys

import numpy as np
import pytest

import pyttn
from pyttn import Op, OpLayer, eval_mode, matrix_element, ntreeBuilder, ttn, ttn_to_sop
from pyttn.ttnpp import ttn_to_sop_options_complex as ttn_to_sop_options

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import identical_states, requires_cuda  # noqa: E402

# Building the ttno of a product of few-body operators without multiplying overlapping ones into a
# dense matrix: the product is held as a ttn on the state's tree with one d*d (ket x bra) leaf per
# mode, started from the identity, and each operator is contracted onto the ket legs in turn.  The
# oracle throughout is the dense product of the operators embedded over every mode.

N = 6
DIMS = [2] * N
BRANCHING = "(1(4(2(2))(2(2)))(4(2(2))(4(2(2))(2(2))))(2(2)))"

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def _topology(name):
    if name == "mps":
        return ntreeBuilder.mps_tree(DIMS, 16)
    if name == "balanced":
        return ntreeBuilder.mlmctdh_tree(DIMS, 2, 16)
    return BRANCHING


def _state(topo, seed=3, backend="blas"):
    A = ttn(topo, dtype=np.complex128, backend=backend)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _random(k, rng, unitary):
    D = 2**k
    M = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    if unitary:
        Q, R = np.linalg.qr(M)
        M = Q * (np.diag(R) / np.abs(np.diag(R)))
    return M


def _kron(*ms):
    out = np.ones((1, 1), dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def _scenario(name, rng):
    """(modes, matrix) pairs in application order."""
    if name == "two_body_chain":
        return [([i, i + 1], _random(2, rng, True)) for i in range(N - 1)] + [([0, 1], _random(2, rng, True))]
    if name == "three_body_chain":
        return [([i, i + 1, i + 2], _random(3, rng, True)) for i in range(N - 2)]
    if name == "jw_staircase":
        # exp(-i t (X_0 Z_1..Z_4 X_5)) as a CNOT staircase around a single-qubit rotation
        t = 0.37
        rz = np.diag([np.exp(-1j * t), np.exp(1j * t)])
        h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        gates = [([0], h), ([5], h)]
        gates += [([i, i + 1], CNOT) for i in range(N - 1)]
        gates += [([N - 1], rz)]
        gates += [([i, i + 1], CNOT) for i in reversed(range(N - 1))]
        gates += [([0], h), ([5], h)]
        return gates
    if name == "jw_pauli_strings":
        # Jordan-Wigner hopping strings between non-adjacent qubits as single many-body operators
        return [
            ([0, 1, 2, 3], _kron(X, Z, Z, X)),
            ([2, 3, 4, 5], _kron(X, Z, Z, X) + 0.5j * _kron(Z, Z, Z, Z)),
            ([1, 4], _kron(X, X)),
            ([0, 5], _random(2, rng, True)),
        ]
    if name == "non_unitary":
        return [([0, 2], _random(2, rng, False)), ([2, 3, 5], _random(3, rng, False)), ([1, 2], _random(2, rng, False)), ([4], _random(1, rng, False))]
    if name == "disjoint_and_overlapping":
        return [([0, 1], _random(2, rng, True)), ([3, 5], _random(2, rng, False)), ([1, 2], _random(2, rng, True)), ([4], _random(1, rng, True))]
    raise ValueError(name)


SCENARIOS = ["two_body_chain", "three_body_chain", "jw_staircase", "jw_pauli_strings", "non_unitary", "disjoint_and_overlapping"]


def _embed(modes, M, n=N):
    """The operator M on `modes` as a dense 2**n matrix, first mode slowest."""
    k = len(modes)
    T = M.reshape([2] * (2 * k))
    full = np.eye(2**n, dtype=complex).reshape([2] * (2 * n))
    # contract M's input legs with the output legs of the identity at `modes`
    out = np.tensordot(T, full, axes=(list(range(k, 2 * k)), list(modes)))
    out = np.moveaxis(out, list(range(k)), list(modes))
    return out.reshape(2**n, 2**n)


def _product(gates, n=N):
    U = np.eye(2**n, dtype=complex)
    for modes, M in gates:
        U = _embed(modes, M, n) @ U
    return U


def _layer(gates, backend="blas"):
    layer = OpLayer(backend=backend)
    for modes, M in gates:
        layer.append(Op(M, list(modes), [2] * len(modes), dtype=np.complex128, backend=backend))
    return layer


def _operator_ttn_dense(X, n=N):
    """Unfold an operator ttn with d*d leaves (leaf index s*d+s') into a dense matrix."""
    T = np.asarray(X.todense()).reshape([2, 2] * n)
    order = [2 * i for i in range(n)] + [2 * i + 1 for i in range(n)]
    return T.transpose(order).reshape(2**n, 2**n)


def _bonds_and_cuts(X):
    """(bond dimension, modes beneath) for every non-root node of X, leaves numbered in tree order."""
    out = []
    counter = [0]

    def rec(node, path):
        if node.is_leaf():
            modes = [counter[0]]
            counter[0] += 1
        else:
            modes = []
            for c in range(node.data().nmodes()):
                modes += rec(node.child(c), path + [c])
        if path:
            out.append((int(X.at(path).hrank(False)), modes))
        return modes

    rec(X.node(0), [])
    return out


def _schmidt_rank(U, cut, n=N, rel=1e-10):
    rest = [m for m in range(n) if m not in cut]
    T = U.reshape([2] * (2 * n))
    order = cut + [n + m for m in cut] + rest + [n + m for m in rest]
    s = np.linalg.svd(T.transpose(order).reshape(4 ** len(cut), 4 ** len(rest)), compute_uv=False)
    return int(np.count_nonzero(s > rel * s[0]))


def _host_dense(B):
    """The state's dense amplitude vector as numpy, from either backend."""
    v = B.todense()
    if "cuda" in type(v).__module__:
        v = pyttn.ttnpp.linalg.vector_complex(v)
    return np.asarray(v).flatten()


def _apply_dense(A, W, active=None):
    B = copy.deepcopy(A)
    B.apply_ttno(W, active=active, mode=eval_mode.exact)
    return np.asarray(B.todense()).flatten()


@pytest.mark.parametrize("topology", ["mps", "balanced", "branching"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_operator_ttn_equals_the_dense_product(topology, scenario):
    """The operator ttn itself, unfolded, is the ordered product of the operators."""
    gates = _scenario(scenario, np.random.default_rng(17))
    A = _state(_topology(topology))
    U = _product(gates)
    for canonical in (True, False):
        Xt = _layer(gates).operator_ttn(A, canonical=canonical)
        err = np.linalg.norm(_operator_ttn_dense(Xt) - U) / np.linalg.norm(U)
        assert err < 1e-12, f"{scenario} on {topology}, canonical={canonical}: relative error {err}"


@pytest.mark.parametrize("topology", ["mps", "balanced", "branching"])
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("dense", [True, False])
def test_ttno_equals_the_dense_product(topology, scenario, dense):
    """The converted ttno, applied exactly to random states, is the dense product."""
    gates = _scenario(scenario, np.random.default_rng(19))
    topo = _topology(topology)
    U = _product(gates)
    layer = _layer(gates)
    for seed in (3, 4):
        A = _state(topo, seed=seed)
        W = layer.build_contracted(A, dense=dense)
        psi = np.asarray(A.todense()).flatten()
        want = U @ psi
        for active in (None, layer.active_nodes(A)):
            got = _apply_dense(A, W, active)
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            assert err < 1e-12, f"{scenario} on {topology}: relative error {err}"


@pytest.mark.parametrize("topology", ["mps", "balanced", "branching"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_bonds_do_not_exceed_the_operator_schmidt_ranks(topology, scenario):
    """No bond of the operator ttn exceeds the true operator Schmidt rank across it."""
    gates = _scenario(scenario, np.random.default_rng(23))
    A = _state(_topology(topology))
    U = _product(gates)
    Xt = _layer(gates).operator_ttn(A)
    for bond, cut in _bonds_and_cuts(Xt):
        rank = _schmidt_rank(U, cut)
        assert bond <= rank, f"{scenario} on {topology}: bond {bond} above modes {cut} exceeds the Schmidt rank {rank}"


def test_default_build_contracts_overlapping_layers_and_matches_dense_reference():
    """op_layer.build contracts overlapping operators by default, matching an exact dense reference."""
    gates = _scenario("two_body_chain", np.random.default_rng(29))
    A = _state(_topology("balanced"))
    layer = _layer(gates)
    psi = np.asarray(A.todense()).flatten()
    want = _product(gates) @ psi
    got = _apply_dense(A, layer.build(A))
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-12


def test_wide_overlapping_group_builds_through_the_operator_ttn():
    """A connected chain far wider than any dense-fusion limit still builds, through the operator ttn."""
    n = 14
    dims = [2] * n
    rng = np.random.default_rng(31)
    gates = [([i, i + 1], _random(2, rng, True)) for i in range(n - 1)]
    A = _state(ntreeBuilder.mlmctdh_tree(dims, 2, 8))
    layer = _layer(gates)
    W = layer.build(A)
    assert W is not None

    B = copy.deepcopy(A)
    B.apply_ttno(W, active=layer.active_nodes(A), mode=eval_mode.exact)
    psi = np.asarray(A.todense()).reshape([2] * n)
    for modes, M in gates:
        psi = np.moveaxis(np.tensordot(M.reshape(2, 2, 2, 2), psi, axes=([2, 3], modes)), [0, 1], modes)
    psi = psi.flatten()
    got = np.asarray(B.todense()).flatten()
    assert np.linalg.norm(got - psi) < 1e-11


def test_tiny_tree_overlapping_layer_matches_the_dense_product():
    """A minimal 3-node tree (root plus its two leaves - the smallest a ttn can have) with overlapping
    two-site operators still routes through the operator ttn and matches the dense product; there is
    no tree small enough to fall back to a dense-fusion path (a valid ttn always has at least 3 nodes,
    per ttnbase.hpp's own "must contain at least 3 elements" construction check)."""
    n = 2
    rng = np.random.default_rng(53)
    gates = [([0, 1], _random(2, rng, True)), ([0, 1], _random(2, rng, True)), ([1], _random(1, rng, True))]
    A = _state("(1(2)(2))")
    layer = _layer(gates)
    psi = np.asarray(A.todense()).flatten()
    want = _product(gates, n) @ psi

    W = layer.build(A)
    B = copy.deepcopy(A)
    B.apply_ttno(W, active=layer.active_nodes(A), mode=eval_mode.exact)
    got = np.asarray(B.todense()).flatten()
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-12


def test_tol_op_and_nbond_op_truncate_against_the_global_norm():
    """A loose tol_op or a bond cap shrinks the operator bonds, and the loss is bounded by the tolerance."""
    gates = _scenario("non_unitary", np.random.default_rng(37))
    A = _state(_topology("mps"))
    U = _product(gates)
    layer = _layer(gates)
    full = max(b for b, _ in _bonds_and_cuts(layer.operator_ttn(A)))
    capped = layer.operator_ttn(A, nbond_op=2)
    assert max(b for b, _ in _bonds_and_cuts(capped)) <= 2 < full
    loose = layer.operator_ttn(A, tol_op=1e-2)
    err = np.linalg.norm(_operator_ttn_dense(loose) - U) / np.linalg.norm(U)
    assert err < 0.1


def test_leaf_operators_option_of_ttn_to_sop():
    """A random ttn with d*d leaves converts with leaf_operators to the full (non-symmetric) matrix it unfolds to."""
    n = 4
    topo = ntreeBuilder.mlmctdh_tree([4] * n, 2, 3)
    V = ttn(topo, dtype=np.complex128)
    V.set_seed(5)
    V.random()
    want = _operator_ttn_dense(V, n)
    assert np.linalg.norm(want - want.T) > 1e-3 * np.linalg.norm(want)

    for dense in (False, True):
        opt = ttn_to_sop_options()
        opt.leaf_operators = True
        opt.dense = dense
        W = ttn_to_sop(V, opt)
        basis = []
        for flat in range(2**n):
            b = ttn(ntreeBuilder.mlmctdh_tree([2] * n, 2, 1), dtype=np.complex128)
            b.set_state([(flat >> (n - 1 - k)) & 1 for k in range(n)])
            basis.append(b)
        mel = matrix_element(basis[0], nbuffers=1)
        got = np.array([[mel(W, basis[i], basis[j]) for j in range(2**n)] for i in range(2**n)])
        assert np.max(np.abs(got - want)) < 1e-12 * np.max(np.abs(want))


def test_apply_ttno_matches_apply_operators():
    """A prebuilt ttno applied with apply_ttno reproduces apply_operators for every truncating mode."""
    gates = _scenario("two_body_chain", np.random.default_rng(41))
    topo = _topology("balanced")
    layer = _layer(gates)
    ops = [Op(M, modes, [2] * len(modes), dtype=np.complex128) for modes, M in gates]
    for mode in (eval_mode.zipup, eval_mode.cbc):
        A = _state(topo)
        A.orthogonalise()
        W = layer.build(A)
        B = copy.deepcopy(A)
        B.apply_ttno(W, active=layer.active_nodes(A), mode=mode, tol=1e-12)
        C = copy.deepcopy(A)
        C.apply_operators(ops, mode=mode, tol=1e-12)
        err = np.max(np.abs(np.asarray(B.todense()) - np.asarray(C.todense())))
        assert err < 1e-10, f"{mode}: {err}"


def test_assign_copies_a_ttn():
    A = _state(_topology("mps"))
    B = ttn(_topology("mps"), dtype=np.complex128)
    B.assign(A)
    assert np.max(np.abs(np.asarray(A.todense()) - np.asarray(B.todense()))) == 0.0


@requires_cuda
@pytest.mark.parametrize("scenario", ["two_body_chain", "jw_pauli_strings", "non_unitary"])
def test_cuda_build_and_apply_match_the_dense_product(scenario):
    """The builder runs on the host for a cuda layer and hands back a device ttno that applies correctly."""
    gates = _scenario(scenario, np.random.default_rng(43))
    states = identical_states(_topology("balanced"), seed=3)
    A_cpu, A_gpu = states["blas"], states["cuda"]
    psi = np.asarray(A_cpu.todense()).flatten()
    want = _product(gates) @ psi

    layer = _layer(gates, backend="cuda")
    for dense in (True, False):
        W = layer.build(A_gpu, dense=dense)
        B = copy.deepcopy(A_gpu)
        B.apply_ttno(W, active=layer.active_nodes(A_gpu), mode=eval_mode.exact)
        got = _host_dense(B)
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-12
