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

from pyttn import Op, ntreeBuilder, ttn

# A gate application moves the state's recorded orthogonality centre to where its zipup starts and records it where the zipup
# leaves it.  It used to lose the recorded centre on the way in, through a mutable node access, so every gate fell back to
# orthogonalising the whole tree, refactorising every node of it.


def _topology(label, dims, chi):
    if label == "mps":
        return ntreeBuilder.mps_tree(dims, chi)
    return ntreeBuilder.mlmctdh_tree(dims, 3, chi)


def _gate(i, rng):
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, _ = np.linalg.qr(M)
    return Op(np.ascontiguousarray(Q), [i, i + 1], [2, 2], dtype=np.complex128)


def _nodes(A):
    # read through a copy: accessing the nodes of A itself would drop its recorded centre
    B = ttn(A)
    return [np.array(B[j].as_matrix()).copy() for j in range(B.ntensors())]


@pytest.mark.parametrize("label", ["mps", "tree"])
def test_a_gate_leaves_the_nodes_away_from_it_untouched(label):
    """Only the nodes between the old centre and the gate, and those the gate acts on, change."""
    N = 12
    dims = [2] * N
    rng = np.random.default_rng(3)
    A = ttn(_topology(label, dims, 1), _topology(label, dims, 16), dtype=np.complex128)
    A.set_state([0] * N)
    for i in range(4):
        A.apply_operator(_gate(i, rng))
    assert A.has_orthogonality_centre()

    before = _nodes(A)
    A.apply_operator(_gate(4, rng))
    after = _nodes(A)

    assert A.has_orthogonality_centre()
    changed = [j for j in range(len(before)) if before[j].shape != after[j].shape or not np.array_equal(before[j], after[j])]
    # orthogonalising the whole tree would refactorise (and so sign-flip) the untouched product-state nodes as well
    assert len(changed) <= 6, changed
    assert abs(A.norm() - 1.0) < 1e-12
