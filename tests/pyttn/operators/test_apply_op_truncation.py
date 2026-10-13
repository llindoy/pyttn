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

import pyttn.ttnpp as tp
from pyttn import Op, ntreeBuilder, ttn

# The one- and two-body application paths used whenever an Op acts on at most two modes and
# force_ttno is off take a tolerance and a bond cap, a two-body operator being zipped up or
# compressed on the subtree between its modes (eval_mode.exact ignores both).  An earlier zipup
# variant truncated every bond of the path it walked except the last one it enlarged, so a gate
# applied repeatedly multiplied that bond by the gate's own operator bond every step.
#
# The oracle is the gate embedded densely over every mode and applied to the state's own dense
# amplitude vector, independent of the tensor network machinery.

N = 4
D = 3
DIMS = [D] * N


def _topologies():
    return {
        "mps": ntreeBuilder.mps_tree(DIMS, 64),
        "balanced": ntreeBuilder.mlmctdh_tree(DIMS, 2, 64),
    }


def _state(topo, seed=5):
    A = ttn(topo, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    A.normalise()
    return A


def _gate(modes, rng, unitary=False):
    d = D ** len(modes)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    if unitary:
        Q, R = np.linalg.qr(M)
        M = Q * (np.diag(R) / np.abs(np.diag(R)))
    return Op(M, list(modes), [D] * len(modes), dtype=np.complex128), M


def _embed_apply(psi, M, modes, n=N, d=D):
    """(M on `modes`, identity elsewhere) @ psi, done densely."""
    nm = len(modes)
    out = np.zeros_like(psi)
    for i in range(d**n):
        digits = [(i // d ** (n - 1 - k)) % d for k in range(n)]
        ia = 0
        for m in modes:
            ia = ia * d + digits[m]
        for oa in range(d**nm):
            c = M[oa, ia]
            if c == 0:
                continue
            ob = list(digits)
            rem = oa
            for k in range(nm - 1, -1, -1):
                ob[modes[k]] = rem % d
                rem //= d
            j = 0
            for b in ob:
                j = j * d + b
            out[j] += c * psi[i]
    return out


def _bonds(A):
    out = []

    def rec(node, path):
        if path:
            out.append(int(A.at(path).hrank(False)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return out


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["cbc", "zipup"])
@pytest.mark.parametrize("modes", [[0, 1], [0, 3], [1, 2]])
@pytest.mark.parametrize("truncation", [{"tol": 1e-10}, {"nbond": 4}, {"tol": 1e-10, "nbond": 4}])
def test_repeated_in_place_two_body_application_does_not_grow_the_bonds(topology, eval_mode_name, modes, truncation):
    """A unitary two-body gate cannot make the state need a larger bond than it already has, so
    applying one with a tolerance or a bond cap must not enlarge any bond of the tree.  Without
    truncation the same gate multiplies the bonds it walks by its own operator bond every step."""
    rng = np.random.default_rng(5)
    A = _state(_topologies()[topology])
    start = max(_bonds(A))
    for _ in range(4):
        op, _ = _gate(modes, rng, unitary=True)
        A.apply_operator(op, mode=getattr(tp.eval_mode, eval_mode_name), **truncation)
        assert max(_bonds(A)) <= start


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["cbc", "zipup"])
@pytest.mark.parametrize("modes", [[0, 3], [1, 2]])
def test_in_place_two_body_honours_the_bond_cap(topology, eval_mode_name, modes):
    """The cap applies to every bond the application walks, which for a pair of modes with a node
    between them is every bond of a four site tree."""
    rng = np.random.default_rng(7)
    A = _state(_topologies()[topology])
    op, _ = _gate(modes, rng, unitary=True)
    A.apply_operator(op, nbond=D, mode=getattr(tp.eval_mode, eval_mode_name))
    assert max(_bonds(A)) <= D


@pytest.mark.parametrize("topology", ["mps", "balanced"])
@pytest.mark.parametrize("eval_mode_name", ["exact", "zipup"])
@pytest.mark.parametrize("modes", [[2], [0, 1], [0, 3]])
def test_in_place_application_is_exact_when_nothing_is_truncated(topology, eval_mode_name, modes):
    """A tolerance loose enough to discard nothing must leave the dense result untouched, for a
    one-body gate (which can never change a bond) as much as for a two-body one."""
    rng = np.random.default_rng(11)
    A = _state(_topologies()[topology])
    psi = np.array(A.todense())
    op, M = _gate(modes, rng)
    A.apply_operator(op, tol=1e-14, mode=getattr(tp.eval_mode, eval_mode_name))

    want = _embed_apply(psi, M, modes)
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-10


@pytest.mark.parametrize("eval_mode_name", ["exact", "zipup"])
@pytest.mark.parametrize("modes", [[0, 1], [0, 3]])
def test_truncated_application_stays_close_to_the_dense_result(eval_mode_name, modes):
    """Truncating at a tolerance the state's own singular values do not reach must reproduce the
    dense result: the bonds a gate enlarges carry no weight the state did not already have."""
    rng = np.random.default_rng(13)
    A = _state(_topologies()["mps"])
    psi = np.array(A.todense())
    op, M = _gate(modes, rng, unitary=True)
    A.apply_operator(op, tol=1e-12, mode=getattr(tp.eval_mode, eval_mode_name))

    want = _embed_apply(psi, M, modes)
    assert float(np.max(np.abs(np.array(A.todense()) - want))) < 1e-9
