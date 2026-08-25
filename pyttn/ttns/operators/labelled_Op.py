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

from typing import Optional

import numpy as np

from pyttn.ttns.sop.system_information import SystemInfo

from .opExt import Op

__all__ = ["lOp"]


class lOp:
    """A dense operator addressed by composite mode label rather than by leaf index.

    :class:`~pyttn.Op` requires its indices in ascending order, which means the caller has to
    know where each mode sits in the tree and permute the matrix to match.  This class lets the
    operator be written in the order that is natural for it - a controlled gate with its control
    first, say - and does that permutation when it is resolved against a mode ordering.

    :param matrix: The dense matrix, indexed by a compressed multi-index over ``labels``, with
        the **last** label varying fastest (numpy's ``kron`` convention).
    :type matrix: numpy.ndarray
    :param labels: The composite mode labels the operator acts on, in the order the matrix's
        multi-index uses.
    :type labels: list[str]
    :param dims: The local dimension of each label.  If omitted these are taken from the
        :class:`~pyttn.SystemInfo` at resolve time.
    :type dims: list[int], optional
    """

    def __init__(self, matrix, labels: list, dims: Optional[list] = None):
        M = np.asarray(matrix)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"lOp requires a square matrix, got shape {M.shape}.")
        if len(labels) == 0:
            raise ValueError("lOp requires at least one label.")
        if len(set(labels)) != len(labels):
            raise ValueError(f"lOp labels must be distinct, got {labels}.")
        if dims is not None:
            if len(dims) != len(labels):
                raise ValueError("lOp was given a different number of dims than labels.")
            if int(np.prod(dims)) != M.shape[0]:
                raise ValueError(
                    f"lOp matrix of size {M.shape[0]} does not match the product of dims {dims}."
                )

        self._matrix = M
        self._labels = list(labels)
        self._dims = None if dims is None else [int(d) for d in dims]

    @property
    def matrix(self):
        """The dense matrix, in the operator's own label order."""
        return self._matrix

    @property
    def labels(self) -> list:
        """The composite mode labels, in the operator's own order."""
        return list(self._labels)

    def sites(self) -> set:
        """The set of composite labels this operator acts on."""
        return set(self._labels)

    def resolve(self, sysinf: SystemInfo, ordering: list, dtype=np.complex128, backend: str = "blas") -> Op:
        """Resolve the labels against a mode ordering and return a concrete :class:`~pyttn.Op`.

        A composite label's leaf index is its position in ``ordering``.

        :param sysinf: The system information, used for the local dimensions.
        :type sysinf: SystemInfo
        :param ordering: The ordered composite labels defining the tree's leaves.
        :type ordering: list[str]
        :param dtype: The dtype of the resulting operator.  (Default: numpy.complex128)
        :param backend: The backend of the resulting operator.  (Default: "blas")
        :type backend: str, optional
        :returns: The operator with ascending indices and its matrix permuted to match.
        :rtype: Op
        """
        position = {label: i for i, label in enumerate(ordering)}
        missing = [label for label in self._labels if label not in position]
        if missing:
            raise ValueError(f"lOp refers to labels that are not in the ordering: {missing}.")

        dims = self._dims
        if dims is None:
            dims = [int(d) for d in sysinf.local_dims(list(ordering))]
            dims = [dims[position[label]] for label in self._labels]
            if int(np.prod(dims)) != self._matrix.shape[0]:
                raise ValueError(
                    f"lOp matrix of size {self._matrix.shape[0]} does not match the local dimensions "
                    f"{dims} of labels {self._labels}."
                )

        indices = [position[label] for label in self._labels]

        # Permute the matrix's Kronecker factors into ascending index order.  Op enforces
        # ascending indices but has no way to know the matrix was written in a different order,
        # so skipping this would silently apply the gate with its legs swapped - a controlled
        # gate would come out with control and target exchanged.
        order = sorted(range(len(indices)), key=lambda i: indices[i])
        n = len(indices)
        if order != list(range(n)):
            M = self._matrix.reshape(list(dims) * 2)
            M = M.transpose(list(order) + [p + n for p in order])
            D = int(np.prod(dims))
            M = M.reshape(D, D)
        else:
            M = self._matrix

        return Op(
            np.ascontiguousarray(M, dtype=dtype),
            [indices[i] for i in order],
            [dims[i] for i in order],
            dtype=dtype,
            backend=backend,
        )

    def __repr__(self) -> str:
        return f"lOp(labels={self._labels}, dim={self._matrix.shape[0]})"
