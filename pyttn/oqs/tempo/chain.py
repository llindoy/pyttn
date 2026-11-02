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

"""The memory chain shared by the single-site and tree TEMPO engines, one leg per remembered time step, leg 0 being the current one."""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from pyttn import ttnpp as tp

__all__ = ["chain_topology", "chain_paths", "chain_nodes", "advance_chain", "host_matrix"]


def chain_topology(nlegs: int, dim: int, bonds: Optional[Sequence[int]] = None) -> str:
    """A topology string for a chain of legs in time order, backbone node m carrying leg m and bonds[m] its bond to its parent, except the last node, which carries the final two legs so that no node has a single child.

    :param nlegs: The number of legs the chain holds.
    :type nlegs: int
    :param dim: The dimension of every leg.
    :type dim: int
    :param bonds: The bond each backbone node carries to its parent. (Default: one everywhere)
    :type bonds: Sequence[int], optional
    :return: The topology string.
    :rtype: str
    """
    n = nlegs - 1
    if bonds is None:
        bonds = [1] * n
    parts = "".join("(%d(%d)" % (bonds[m], dim) for m in range(n))
    return parts + "(%d)" % dim + ")" * n


def chain_paths(nlegs: int, base: Sequence[int] = ()) -> Tuple[List[List[int]], List[List[int]]]:
    """The node paths of a chain whose root sits at ``base``, as backbone and leg paths.

    :param nlegs: The number of legs the chain holds.
    :type nlegs: int
    :param base: The path to the chain's root. (Default: the tree root)
    :type base: Sequence[int], optional
    :return: The backbone paths and the leg paths, both in time order.
    :rtype: tuple[list[list[int]], list[list[int]]]
    """
    base = list(base)
    backbone = [base + [1] * m for m in range(nlegs - 1)]
    legs = [base + [1] * m + [0] for m in range(nlegs - 1)]
    legs.append(base + [1] * (nlegs - 2) + [1])
    return backbone, legs


def chain_nodes(A, nlegs: int, base: Sequence[int] = ()) -> Tuple[List[int], List[int], List[tuple]]:
    """The node ids of a chain in a state, together with the roll that moves every leg one place into the past.

    :param A: The state the chain lives in.
    :type A: ttn
    :param nlegs: The number of legs the chain holds.
    :type nlegs: int
    :param base: The path to the chain's root. (Default: the tree root)
    :type base: Sequence[int], optional
    :return: The backbone ids, the leg ids, and the roll as (from, to) pairs.
    :rtype: tuple[list[int], list[int], list[tuple]]
    """
    backbone_paths, leg_paths = chain_paths(nlegs, base)
    backbone = [A.node_id(path) for path in backbone_paths]
    legs = [A.node_id(path) for path in leg_paths]

    # every leg moves one place further into the past, and the freed tail nodes become the head
    moves = [(legs[m], legs[m + 1]) for m in range(nlegs - 1)]
    moves.append((legs[nlegs - 1], legs[0]))
    moves += [(backbone[m], backbone[m + 1]) for m in range(nlegs - 2)]
    moves.append((backbone[nlegs - 2], backbone[0]))
    return backbone, legs, moves


def host_matrix(M, backend: str = "blas") -> np.ndarray:
    """A node's matrix as a numpy array: a view on the blas backend, a copy from the device on cuda."""
    if backend == "blas":
        return np.asarray(M)
    return np.array(tp.linalg.matrix_complex(M))


def advance_chain(A, backbone: List[int], legs: List[int], roll: List[tuple], dim: int, backend: str = "blas"):
    """Sum the oldest leg of a chain out and fold it into the second oldest, then roll every tensor one place into the past; the orthogonality centre must already be at the chain's last backbone node.

    :param A: The state the chain lives in.
    :type A: ttn
    :param backbone: The chain's backbone node ids, in time order.
    :type backbone: list[int]
    :param legs: The chain's leg node ids, in time order.
    :type legs: list[int]
    :param roll: The roll as (from, to) pairs, as :func:`chain_nodes` returns it.
    :type roll: list[tuple]
    :param dim: The dimension of a leg.
    :type dim: int
    :param backend: The backend the state lives on. (Default: "blas")
    :type backend: str, optional
    """
    nlegs = len(legs)
    if A.orthogonality_centre() != backbone[nlegs - 2]:
        raise RuntimeError("The chain can only be advanced with the orthogonality centre at its last backbone node.")
    oldest = A[legs[nlegs - 1]]
    second = A[legs[nlegs - 2]]
    tail = A[backbone[nlegs - 2]]

    lt = host_matrix(oldest.as_matrix(), backend)                  # (dim, h_oldest)
    ls = host_matrix(second.as_matrix(), backend)                  # (dim, h_second)
    bt = host_matrix(tail.as_matrix(), backend)                    # (h_second * h_oldest, h_tail)
    h_second, h_oldest, h_tail = ls.shape[1], lt.shape[1], bt.shape[1]
    summed = lt.sum(axis=0)                                        # the oldest leg, summed out
    folded = np.einsum("abh,b->ah", bt.reshape(h_second, h_oldest, h_tail), summed)
    second.set_tensor(np.ascontiguousarray(ls @ folded))           # (dim, h_tail)

    head_leg = np.zeros((dim, 1), dtype=complex)
    head_leg[0, 0] = 1.0
    oldest.set_tensor(head_leg)
    # the head's parent bond has to be passed through untouched, since the roll gives this tensor the head's position
    chi = host_matrix(A[backbone[0]].as_matrix(), backend).shape[1]
    tail.set_tensor(np.ascontiguousarray(np.eye(chi, dtype=complex).reshape(1, chi, chi)))

    # the tree was canonical about the tail, so after the fold and the roll every isometry still points at the tensor that now holds the whole tail, the oldest leg
    A.roll_nodes(roll, centre=legs[nlegs - 1])


def raw_product(A, leaf_paths, vectors, backend: str = "blas"):
    """Write a bond-one product state node by node: each leaf holds its vector as given and every other node a one.

    The readout sums every past leg against the all ones vector.  Built with set_product, whose leaves are normalised, that
    probe carries 2^n on its root for n legs of dimension four and overflows past 1023 legs; written directly it carries
    no scale at all, and the overlap stays of the order of the density matrix it reads.

    :param A: A bond-one state on the tree to write, which is overwritten.
    :type A: ttn
    :param leaf_paths: The path of every leaf, in leaf order.
    :type leaf_paths: Sequence[Sequence[int]]
    :param vectors: The vector on every leaf, in leaf order.
    :type vectors: Sequence[np.ndarray]
    :param backend: The backend the state lives on. (Default: "blas")
    :type backend: str, optional
    :return: The state.
    :rtype: ttn
    """
    # set_product brings every bond down to one; with unit vectors it leaves no scale on the root, and the tensors are then overwritten
    A.set_product([np.ascontiguousarray(np.asarray(v, dtype=complex) / max(np.linalg.norm(v), 1e-300)) for v in vectors], random_internal=False)
    leaves = {A.node_id(list(p)): np.asarray(v, dtype=complex) for p, v in zip(leaf_paths, vectors)}
    for i in range(A.ntensors()):
        if i in leaves:
            A[i].set_tensor(np.ascontiguousarray(leaves[i].reshape(-1, 1)))
        else:
            # one axis per child bond, all of dimension one, and the rank axis
            A[i].set_tensor(np.ones((1,) * (A.node(i).nmodes() + 1), dtype=complex))
    return A
