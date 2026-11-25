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
    """Evaluate the entries of a tree tensor network at many indices at once.
    :param A: The tree tensor network to sample. 
    :type A: ttn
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
        """Evaluate the tensor at the indicecs

        :param indices: an index or list of indices
        :type indices: array_like
        :return: The tensor entries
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
                vecs[node] = mat[idx[:, self._leaf_pos[node]], :]
            else:
                block = vecs[kids[0]]
                for child in kids[1:]:
                    block = (block[:, :, None] * vecs[child][:, None, :]).reshape(nbatch, -1)
                vecs[node] = block @ mat
        return vecs[self._root][:, 0]


def ttn_values(A, indices) -> np.ndarray:
    """Evaluate the entries of a tree tensor network at one or more indices.

    :param A: The tree tensor network to evaluate
    :type A: ttn
    :param indices: One multi-index, or a sequence of them, ordered by the tree's leaves
    :type indices: array_like
    :return: The corresponding tensor entries
    :rtype: np.ndarray
    """
    return TTNSampler(A)(indices)
