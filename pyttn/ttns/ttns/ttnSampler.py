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

import numpy as np

__all__ = ["TTNSampler", "ttn_values"]


class TTNSampler:
    """Evaluate the entries of a tree tensor network at many multi-indices at once.

    A single entry :math:`A[\\sigma_1, \\ldots, \\sigma_N]` of the tensor a ``ttn``
    represents can be read off by contracting it with the product basis state
    :math:`|\\sigma_1 \\ldots \\sigma_N\\rangle`, which is what
    :class:`~pyttn.ttns.matrix_element` does.  Doing that once per entry is wasteful when
    many entries are wanted - as when plotting an interpolant produced by
    :class:`~pyttn.ttns.algorithms.TCI`, or comparing one against a reference - because
    each call rebuilds a basis state and runs a fresh contraction.

    This class caches the node tensors once and then contracts a whole batch of
    multi-indices in a single vectorised sweep over the tree, which is several times
    faster and improves with batch size.

    The cached tensors are a *snapshot*: if the underlying ``ttn`` is modified after the
    sampler is built, construct a new sampler.

    :param A: The tree tensor network to sample.  Any tree topology is supported; the
        multi-index is ordered by the tree's leaves, the same order
        :meth:`~pyttn.ttns.ttn.set_state` expects.
    :type A: ttn

    Example:
        >>> sampler = TTNSampler(A)
        >>> values = sampler([[0, 1, 1, 0], [1, 1, 0, 0]])
    """

    def __init__(self, A):
        self._children = []
        self._matrix = []
        self._leaf_pos = {}
        self._postorder = []
        self._nmodes = 0

        def walk(node):
            kids = [walk(node.child(k)) for k in range(node.nmodes())]
            data = node.data()
            me = len(self._matrix)
            self._matrix.append(np.array(data.as_matrix()))
            self._children.append(kids)
            if not kids:
                self._leaf_pos[me] = self._nmodes
                self._nmodes += 1
            self._postorder.append(me)
            return me

        root = A.node(0)
        self._root = walk(root)

    @property
    def nmodes(self) -> int:
        """The number of leaves, and so the length of a multi-index.

        :rtype: int
        """
        return self._nmodes

    def __call__(self, indices) -> np.ndarray:
        """Evaluate the tensor at each of ``indices``.

        :param indices: One multi-index, or a sequence of them, each of length
            :attr:`nmodes` and ordered by the tree's leaves
        :type indices: array_like
        :return: The corresponding tensor entries.  A single multi-index still returns a
            length-1 array, so the result shape is predictable.
        :rtype: np.ndarray
        """
        idx = np.asarray(indices, dtype=np.intp)
        if idx.ndim == 1:
            idx = idx[None, :]
        if idx.ndim != 2 or idx.shape[1] != self._nmodes:
            raise ValueError(f"indices must have trailing dimension {self._nmodes}, got shape {idx.shape}.")

        nbatch = idx.shape[0]
        vecs = [None] * len(self._matrix)
        for node in self._postorder:
            mat = self._matrix[node]
            kids = self._children[node]
            if not kids:
                # a leaf contributes the row of its matrix selected by this mode's index
                vecs[node] = mat[idx[:, self._leaf_pos[node]], :]
            else:
                # the children's vectors combine as an outer product, flattened in the
                # same (row major, last child fastest) order the node's matrix uses
                block = vecs[kids[0]]
                for child in kids[1:]:
                    block = (block[:, :, None] * vecs[child][:, None, :]).reshape(nbatch, -1)
                vecs[node] = block @ mat
        return vecs[self._root][:, 0]


def ttn_values(A, indices) -> np.ndarray:
    """Evaluate the entries of a tree tensor network at one or more multi-indices.

    A convenience wrapper around :class:`TTNSampler` for a single batch.  Build a
    :class:`TTNSampler` directly instead when evaluating repeatedly against the same
    state, so that the node tensors are cached once.

    :param A: The tree tensor network to evaluate
    :type A: ttn
    :param indices: One multi-index, or a sequence of them, ordered by the tree's leaves
    :type indices: array_like
    :return: The corresponding tensor entries
    :rtype: np.ndarray
    """
    return TTNSampler(A)(indices)
