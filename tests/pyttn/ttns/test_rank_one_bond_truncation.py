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
from pyttn import Op, ntree, ntreeBuilder, ttn

# A truncating decomposition keeps a minimum bond dimension - ttn.minimum_truncated_bond, two by
# default so that a subspace expansion has room to grow a bond back - and used to pad the columns it
# added beyond the decomposition's own with zeros.  A zero column is not an isometry, which broke the
# parent-isometry postcondition the zipup/cbc application paths rely on; they are now completed to an
# orthonormal set instead.  An algorithm whose bonds are genuinely one, such as a tempo memory chain
# whose nodes have a bond capacity of one, sets the minimum to one.


def _chain_topology(nlegs, dim):
    """A chain of legs in time order, the last backbone node carrying the final two legs so that
    no node has a single child - the memory chain shape the tempo engines use."""
    n = nlegs - 1
    return "".join("(1(%d)" % dim for _ in range(n)) + "(%d)" % dim + ")" * n


def _chain_nodes(A, nlegs):
    backbone = [A.node_id([1] * m) for m in range(nlegs - 1)]
    legs = [A.node_id([1] * m + [0]) for m in range(nlegs - 1)]
    legs.append(A.node_id([1] * (nlegs - 2) + [1]))
    moves = [(legs[m], legs[m + 1]) for m in range(nlegs - 1)]
    moves.append((legs[nlegs - 1], legs[0]))
    moves += [(backbone[m], backbone[m + 1]) for m in range(nlegs - 2)]
    moves.append((backbone[nlegs - 2], backbone[0]))
    return backbone, legs, moves


def _bonds(A):
    out = {}

    def rec(node, path):
        if path:
            out[tuple(path)] = int(A.at(path).hrank(False))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return out


def _parent_isometry_error(A):
    """The largest deviation of U^dagger U from the identity over every non-root node."""
    worst = 0.0
    for i in range(1, A.ntensors()):
        M = np.array(A[i].as_matrix())
        gram = M.conj().T @ M
        worst = max(worst, float(np.max(np.abs(gram - np.eye(gram.shape[0])))))
    return worst


def _topology(label, nlegs=4, dim=4):
    """A fresh topology tree: a ttn built from one may adjust it, so no two tests share one."""
    if label == "mps":
        return ntreeBuilder.mps_tree([dim] * nlegs, 16)
    if label == "balanced":
        return ntreeBuilder.mlmctdh_tree([dim] * nlegs, 2, 16)
    return ntree(_chain_topology(nlegs, dim))


def _product_state(topo, dim, nmodes, seed=3, minimum_bond=1):
    A = ttn(topo, collapse_bond_matrices=False, dtype=np.complex128)
    A.minimum_truncated_bond = minimum_bond
    rng = np.random.default_rng(seed)
    vectors = []
    for _ in range(nmodes):
        v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        vectors.append(np.ascontiguousarray(v / np.linalg.norm(v)))
    A.set_product(vectors)
    A.set_orthogonality_centre(0)
    return A


@pytest.mark.parametrize("label", ["mps", "balanced", "chain"])
def test_truncating_centre_move_never_enlarges_a_bond(label, dim=4, nmodes=4):
    """A product state needs one singular value per bond, so a truncating centre move can only
    shrink its bonds - a bond of one used to come back as two, padded with a zero column."""
    A = _product_state(_topology(label), dim, nmodes)
    psi = np.array(A.todense())
    before = _bonds(A)

    A.set_orthogonality_centre(A.ntensors() - 1, tol=1e-10)
    after = _bonds(A)
    assert all(after[k] <= before[k] for k in before)
    assert float(np.max(np.abs(np.array(A.todense()) - psi))) < 1e-12


@pytest.mark.parametrize("eval_mode_name", ["zipup", "cbc"])
@pytest.mark.parametrize("modes", [[0], [0, 1], [1, 2]])
def test_truncating_gate_layer_on_a_product_state(eval_mode_name, modes):
    """The zipup and cbc paths skip the post-application orthogonalisation because their own
    decompositions leave every non-root node parent-isometric, which a bond padded out to the floor
    of two with a zero column is not."""
    dim = 4
    A = _product_state(_topology("chain", dim=dim), dim, 4, minimum_bond=2)
    psi = np.array(A.todense())

    d = dim ** len(modes)
    rng = np.random.default_rng(17)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(M)
    M = Q * (np.diag(R) / np.abs(np.diag(R)))

    A.apply_operators([Op(M, list(modes), [dim] * len(modes), dtype=np.complex128)],
                      force_ttno=True, tol=1e-10, mode=getattr(tp.eval_mode, eval_mode_name))

    # the zipup records the centre where it leaves it, and moving it back to the root only refactorises the path between them
    if eval_mode_name == "zipup":
        assert A.has_orthogonality_centre()
        A.set_orthogonality_centre(0)
    assert A.is_orthogonalised_at_root()
    # the paths skip the post-application orthogonalisation on the strength of that isometry
    assert _parent_isometry_error(A) < 1e-10
    # a unitary gate on a product state of these modes leaves a product state, so the norm is kept
    assert abs(float(np.linalg.norm(np.array(A.todense()))) - float(np.linalg.norm(psi))) < 1e-10


def _advance_chain(A, backbone, legs, moves, dim):
    """The memory chain advance the tempo engines perform: sum the oldest leg out, fold it into the
    second oldest, hand the freed tail node the identity, and roll every tensor one place along."""
    nlegs = len(legs)
    lt = np.array(A[legs[nlegs - 1]].as_matrix(), copy=True)
    ls = np.array(A[legs[nlegs - 2]].as_matrix(), copy=True)
    bt = np.array(A[backbone[nlegs - 2]].as_matrix(), copy=True)
    h_second, h_oldest, h_tail = ls.shape[1], lt.shape[1], bt.shape[1]
    folded = np.einsum("abh,b->ah", bt.reshape(h_second, h_oldest, h_tail), lt.sum(axis=0))
    A[legs[nlegs - 2]].set_tensor(np.ascontiguousarray(ls @ folded))

    head = np.zeros((dim, 1), dtype=complex)
    head[0, 0] = 1.0
    A[legs[nlegs - 1]].set_tensor(head)
    chi = np.array(A[backbone[0]].as_matrix()).shape[1]
    A[backbone[nlegs - 2]].set_tensor(np.ascontiguousarray(np.eye(chi, dtype=complex).reshape(1, chi, chi)))
    A.roll_nodes(moves, True, legs[nlegs - 1])


@pytest.mark.parametrize("nlegs", [3, 4])
def test_truncating_centre_move_straight_after_a_chain_advance(nlegs):
    """roll_nodes hands a tensor to a node whose own bond capacity may be smaller than the one the
    tensor came with, which is what a memory chain's advance does every step; a truncating centre
    move over those bonds must work, and must agree with the untruncated one."""
    dim = 4
    A = ttn(ntree(_chain_topology(nlegs, dim)), collapse_bond_matrices=False, dtype=np.complex128)
    A.minimum_truncated_bond = 1
    A.set_seed(5)
    A.random()
    A.normalise()
    backbone, legs, moves = _chain_nodes(A, nlegs)

    A.set_orthogonality_centre(backbone[nlegs - 2])
    _advance_chain(A, backbone, legs, moves, dim)

    exact = ttn(A)
    exact.minimum_truncated_bond = 1
    exact.set_orthogonality_centre(backbone[nlegs - 2])
    A.set_orthogonality_centre(backbone[nlegs - 2], tol=1e-10)

    assert float(np.max(np.abs(np.array(A.todense()) - np.array(exact.todense())))) < 1e-9


def test_the_default_minimum_truncated_bond_is_two():
    """The library default leaves room for a subspace expansion to grow a bond back; an algorithm
    that wants the bond the state actually needs asks for one."""
    A = ttn(_topology("mps"), dtype=np.complex128)
    assert A.minimum_truncated_bond == 2
    A.minimum_truncated_bond = 1
    assert A.minimum_truncated_bond == 1
    expr = tp.ttnExpression_complex()
    assert expr.minimum_truncated_bond == 2


def test_the_default_floor_pads_with_an_orthonormal_column():
    """Where the state needs a bond of one and the node was built with the capacity for more, the
    default floor keeps two: the column it adds beyond the decomposition's own rank is orthonormal
    rather than zero, so every node comes out of the sweep an isometry and the state is unchanged."""
    dims = [4] * 4
    A = ttn(ntreeBuilder.mps_tree(dims, 1), ntreeBuilder.mps_tree(dims, 4), dtype=np.complex128)
    A.minimum_truncated_bond = 2
    rng = np.random.default_rng(3)
    vectors = []
    for _ in range(len(dims)):
        v = rng.normal(size=4) + 1j * rng.normal(size=4)
        vectors.append(np.ascontiguousarray(v / np.linalg.norm(v)))
    A.set_product(vectors)
    A.set_orthogonality_centre(0)
    psi = np.array(A.todense())
    before = _bonds(A)

    A.truncate(1e-10)
    after = _bonds(A)
    # a bond the state needs one of, kept at two because the node has the capacity for it
    assert any(before[k] == 1 and after[k] == 2 for k in before), (before, after)
    assert _parent_isometry_error(A) < 1e-12
    assert float(np.max(np.abs(np.array(A.todense()) - psi))) < 1e-12


def test_a_capacity_one_bond_cannot_honour_the_default_floor():
    """A chain whose bonds were built with a capacity of one cannot carry the default minimum of
    two - the node it would be written to has no room for it - which is what the setting is for."""
    A = _product_state(_topology("chain"), 4, 4, minimum_bond=2)
    with pytest.raises(RuntimeError):
        A.truncate(1e-10)

    B = _product_state(_topology("chain"), 4, 4, minimum_bond=1)
    before = _bonds(B)
    B.truncate(1e-10)
    assert _bonds(B) == before
