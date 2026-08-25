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
import pyttn.ttnpp as tp
from pyttn import Op, SystemInfo, lOp, ntreeBuilder, tls_mode, ttn

# Applying an operator acting on any number of modes.  Operators with more than two modes are
# decomposed into a ttno over the subtree spanning the leaves they act on; one- and two-body
# operators keep the older in-place paths unless force_ttno asks otherwise.
#
# The oracle throughout is the operator embedded densely over every mode, applied to the state's
# own dense amplitude vector - independent of any of the tensor network machinery.

N = 6
DIMS = [2] * N


def _topologies():
    return {
        "mps": ntreeBuilder.mps_tree(DIMS, 32),
        "balanced": ntreeBuilder.mlmctdh_tree(DIMS, 2, 32),
    }


def _state(topo, seed=3):
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _gate(modes, rng, unitary=False):
    D = 2 ** len(modes)
    M = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    if unitary:
        Q, R = np.linalg.qr(M)
        M = Q * (np.diag(R) / np.abs(np.diag(R)))
    return Op(M, list(modes), [2] * len(modes), dtype=np.complex128), M


def _embed_apply(psi, M, modes, n=N):
    """(M on `modes`, identity elsewhere) @ psi, done densely."""
    nm = len(modes)
    out = np.zeros_like(psi)
    for i in range(2**n):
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
            out[j] += c * psi[i]
    return out


def _max_bond(A):
    m = [0]

    def rec(node, path):
        m[0] = max(m[0], int(A.at(path).hrank(False)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return m[0]


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("modes", [[3], [0, 1], [1, 4], [0, 2, 5], [1, 2, 3], [0, 1, 3, 5], [0, 1, 2, 3, 4]])
def test_apply_operator_matches_dense(topology, modes):
    """Operators on one through five modes, on two different tree shapes."""
    rng = np.random.default_rng(7)
    topo = _topologies()[topology]
    op, M = _gate(modes, rng)

    A = _state(topo)
    psi = np.array(A.todense())
    A.apply_operator(op)

    want = _embed_apply(psi, M, modes)
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


@pytest.mark.parametrize("modes", [[0, 1], [1, 4], [0, 5]])
def test_ttno_path_matches_the_in_place_two_body_path(modes):
    """For the cases both handle, the new decomposition must reproduce the pre-existing
    two-body path exactly.  That path predates this code and was validated independently."""
    rng = np.random.default_rng(11)
    topo = _topologies()["mps"]
    op, _ = _gate(modes, rng)

    legacy = _state(topo)
    legacy.apply_operator(op)

    ttno = _state(topo)
    ttno.apply_operator(op, force_ttno=True)

    assert float(np.max(np.abs(np.array(legacy.todense()) - np.array(ttno.todense())))) < 1e-10


@pytest.mark.parametrize("modes", [[0, 3], [1, 2, 5], [0, 2, 3, 4]])
def test_unitary_gate_preserves_the_norm(modes):
    """A generic random matrix hides leg-permutation and row/column transposition errors; a
    unitary does not, because either one stops the norm being preserved."""
    rng = np.random.default_rng(13)
    topo = _topologies()["balanced"]
    op, _ = _gate(modes, rng, unitary=True)

    A = _state(topo)
    before = float(np.linalg.norm(np.array(A.todense())))
    A.apply_operator(op)
    after = float(np.linalg.norm(np.array(A.todense())))

    assert abs(after - before) < 1e-10


@pytest.mark.parametrize("mode", ["exact", "zipup", "cbc"])
def test_eval_modes_agree_when_lossless(mode):
    rng = np.random.default_rng(17)
    topo = _topologies()["mps"]
    op, M = _gate([0, 2, 5], rng)

    A = _state(topo)
    psi = np.array(A.todense())
    A.apply_operator(op, mode=getattr(tp.eval_mode, mode))

    want = _embed_apply(psi, M, [0, 2, 5])
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


def test_nbond_caps_the_resulting_bond_dimension():
    rng = np.random.default_rng(19)
    topo = _topologies()["mps"]
    op, _ = _gate([0, 2, 5], rng)

    A = _state(topo)
    A.apply_operator(op, mode=tp.eval_mode.zipup, nbond=3)
    assert _max_bond(A) <= 3


def test_matmul_operators_handle_more_than_two_modes():
    """@= and @ used to raise for operators acting on more than two modes."""
    rng = np.random.default_rng(23)
    topo = _topologies()["mps"]
    op, M = _gate([0, 2, 5], rng)

    A = _state(topo)
    psi = np.array(A.todense())
    want = _embed_apply(psi, M, [0, 2, 5])

    inplace = _state(topo)
    inplace @= op
    assert float(np.max(np.abs(np.array(inplace.todense()) - want))) < 1e-10

    copied = op @ _state(topo)
    assert float(np.max(np.abs(np.array(copied.todense()) - want))) < 1e-10


# --------------------------------------------------------------------- layers of operators


@pytest.mark.parametrize(
    "gates,label",
    [
        ([[0, 1], [3, 4]], "disjoint supports and disjoint paths"),
        ([[0, 5], [2, 3]], "disjoint supports but shared paths"),
        ([[0, 1], [1, 2]], "overlapping supports, so order matters"),
        ([[0, 1], [1, 2], [0, 2]], "a cycle of overlapping supports"),
        ([[2, 3], [2, 3]], "the same pair twice"),
        ([[1, 3, 5], [0, 2]], "a three body gate alongside a disjoint two body one"),
    ],
)
def test_layer_matches_sequential_application(gates, label):
    """A layer applied in one sweep must equal the same operators applied one after another."""
    rng = np.random.default_rng(29)
    topo = _topologies()["mps"]
    ops = [_gate(g, rng)[0] for g in gates]

    sequential = _state(topo)
    for op in ops:
        sequential.apply_operator(op, force_ttno=True)

    layer = _state(topo)
    layer.apply_operators(ops)

    err = float(np.max(np.abs(np.array(sequential.todense()) - np.array(layer.todense()))))
    assert err < 1e-10, f"{label}: layer and sequential application differ by {err}"


def test_layer_reports_which_nodes_it_touches():
    """A node with no acted-on leaf beneath it has only the identity acting on it, so its
    tensor cannot change and the application never has to descend into it."""
    rng = np.random.default_rng(31)
    topo = _topologies()["mps"]
    A = _state(topo)

    local = tp.op_layer_complex()
    local.append(_gate([0], rng)[0])
    active_local = local.active_nodes(A)

    everywhere = tp.op_layer_complex()
    for m in range(N):
        everywhere.append(_gate([m], rng)[0])
    active_all = everywhere.active_nodes(A)

    assert sum(active_local) < sum(active_all)
    assert sum(active_all) == len(active_all)
    assert sum(active_local) >= 2


# ------------------------------------------------------------------- deferred / lazy layers


def test_lazy_defers_and_accumulates_operators():
    rng = np.random.default_rng(37)
    topo = _topologies()["mps"]
    g1, g2, g3 = (_gate(m, rng)[0] for m in ([0, 1], [3, 4], [1, 2]))

    sequential = _state(topo)
    for g in (g1, g2, g3):
        sequential.apply_operator(g, force_ttno=True)

    with pyttn.lazy():
        deferred = g3 @ (g2 @ (g1 @ _state(topo)))
        assert deferred.size() == 3
        got = deferred.evaluate()

    assert float(np.max(np.abs(np.array(got.todense()) - np.array(sequential.todense())))) < 1e-10


def test_lazy_decorator_applies_its_options():
    rng = np.random.default_rng(41)
    topo = _topologies()["mps"]
    g1, g2 = (_gate(m, rng)[0] for m in ([0, 1], [1, 2]))

    @pyttn.lazy(mode=tp.eval_mode.zipup, nbond=2)
    def tight(A):
        return g2 @ (g1 @ A)

    result = tight(_state(topo))
    assert isinstance(result, type(_state(topo)))
    assert _max_bond(result) <= 2


def test_matmul_stays_eager_outside_a_lazy_scope():
    rng = np.random.default_rng(43)
    topo = _topologies()["mps"]
    op, _ = _gate([0, 1], rng)

    eager = op @ _state(topo)
    assert isinstance(eager, type(_state(topo)))

    # and @= stays eager even inside one, matching every other operator
    with pyttn.lazy():
        inplace = _state(topo)
        inplace @= op
        assert isinstance(inplace, type(_state(topo)))


# ------------------------------------------------------------------------------ labelled Op


def test_labelled_op_permutes_its_matrix_to_match_the_ordering():
    """A gate written control-first must still act as a control gate when the control sits at a
    higher leaf index.  Op takes ascending indices, so lOp has to permute the matrix - skipping
    that would silently swap the gate's legs."""
    sysinf = SystemInfo({"a": tls_mode(), "b": tls_mode(), "c": tls_mode()})
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    # control on c (leaf 2), target on a (leaf 0)
    op = lOp(cnot, ["c", "a"]).resolve(sysinf, ["a", "b", "c"])
    assert list(op.indices) == [0, 2]

    topo = ntreeBuilder.mps_tree([2, 2, 2], 8)
    for bits in ([0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]):
        A = ttn(topo, dtype=np.complex128)
        A.set_state(bits)
        A @= op
        v = np.array(A.todense())
        out = int(np.argmax(np.abs(v)))
        got = [(out >> 2) & 1, (out >> 1) & 1, out & 1]

        expected = list(bits)
        if bits[2] == 1:
            expected[0] ^= 1
        assert got == expected, f"|{bits}> -> |{got}>, expected |{expected}>"


def test_labelled_op_rejects_unknown_labels():
    sysinf = SystemInfo({"a": tls_mode(), "b": tls_mode()})
    g = lOp(np.eye(4, dtype=complex), ["a", "z"])
    with pytest.raises(ValueError):
        g.resolve(sysinf, ["a", "b"])
