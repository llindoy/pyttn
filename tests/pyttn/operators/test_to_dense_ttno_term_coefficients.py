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

from pyttn import SOP, boson_mode, matrix_element, ntreeBuilder, sOP, sop_operator, system_modes, ttn
from pyttn.ttnpp import to_dense_ttno, to_sparse_ttno

# Regression tests for the term-coefficient convention in to_dense_ttno().
#
# A term's coefficient belongs to the term as a whole: the sparse contraction
# applies op[ind].coeff() only at the root and never reads a non-root node's
# coeff().  to_dense_ttno() used to fold it into *every* node's dense block, so
# the coefficient came out raised to the number of tree levels - squared on a
# two-level tree, cubed on three.
#
# The pre-existing tests all missed this for two reasons, both reproduced here as
# explicit cases: they used operators acting on every mode (where autoSOP leaves
# the per-node coefficient trivial), and shallow trees (a two-mode tree has a
# single branch node, which IS the root, so one application is correct).
#
# The oracle is exact diagonalisation, not the sparse operator, so a common-mode
# error in both representations cannot hide.


def _dense_subtree(node):
    d = node.data()
    H = d.hrank(False)
    if node.is_leaf():
        F = d.dim(0, False)
        return np.array(d.as_matrix(), copy=True).reshape(F, H), F, H
    nch = len(node)
    bond = [d.dim(c, False) for c in range(nch)]
    total = 1
    for b in bond:
        total *= b
    R = np.array(d.as_matrix(), copy=True).reshape(total, H)
    F = 1
    for c in range(nch):
        child, cF, _ = _dense_subtree(node[c])
        rest = 1
        for cc in range(c + 1, nch):
            rest *= bond[cc]
        R = np.einsum("fbrh,pb->fprh", R.reshape(F, bond[c], rest, H), child).reshape(F * cF * rest, H)
        F *= cF
    return R, F, H


def _dense_state(A):
    R, F, H = _dense_subtree(A.node(0))
    return R.reshape(F, H).sum(axis=1)


def _evaluate(dims, terms, topo):
    """Exact, sparse and dense expectation values of the same operator."""
    n = len(dims)
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = boson_mode(dims[i])
    sop = SOP(n)
    for t in terms:
        sop += t

    A = ttn(topo, dtype=np.complex128)
    A.set_seed(31)
    A.random()
    A.normalise()

    psi = _dense_state(A)
    exact = float(np.real(np.vdot(psi, np.array(sop.todense(sysinf)) @ psi) / np.vdot(psi, psi)))

    H_sparse = sop_operator(sop, A, sysinf)
    H_dense = to_dense_ttno(H_sparse)
    H_round = to_sparse_ttno(H_dense)

    return (
        exact,
        float(np.real(complex(matrix_element(A, nbuffers=1)(H_sparse, A)))),
        float(np.real(complex(matrix_element(A, nbuffers=1)(H_dense, A)))),
        float(np.real(complex(matrix_element(A, nbuffers=1)(H_round, A)))),
    )


def _local(i, c=0.7):
    return c * sOP("n", i)


def _hop(i, c=0.35):
    return c * (sOP("a", i) * sOP("adag", i + 1) + sOP("adag", i) * sOP("a", i + 1))


CASES = {
    # the minimal failing case: one local term on a tree deeper than one level
    "single_local_term": ([3] * 4, [_local(0)], None),
    "two_local_terms": ([3] * 4, [_local(0), _local(2)], None),
    "single_product_term": ([3] * 4, [0.35 * sOP("a", 0) * sOP("adag", 1)], None),
    "nn_hopping": ([3] * 4, [_hop(i) for i in range(3)], None),
    # three levels deep - the coefficient was cubed here
    "deep_tree_local": ([3] * 8, [_local(0)], None),
    "deep_tree_hopping": ([3] * 8, [_hop(i) for i in range(7)], None),
    # an mps is the deepest tree of all
    "mps_local": ([3] * 6, [_local(0)], "mps"),
    # cases the old code got right, kept as regressions
    "two_modes": ([3, 3], [_local(0)], None),
    "every_mode": ([3] * 4, [_local(i) for i in range(4)], None),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_to_dense_ttno_matches_exact(case):
    dims, terms, kind = CASES[case]
    topo = ntreeBuilder.mps_tree(dims, 8) if kind == "mps" else ntreeBuilder.mlmctdh_tree(dims, 2, 4)

    exact, sparse, dense, roundtrip = _evaluate(dims, terms, topo)

    # the sparse operator is the trusted path - if this fails the oracle is wrong
    assert abs(sparse - exact) < 1e-10, f"{case}: sparse {sparse} != exact {exact}"
    assert abs(dense - exact) < 1e-10, f"{case}: to_dense_ttno {dense} != exact {exact}"
    assert abs(roundtrip - exact) < 1e-10, f"{case}: dense->sparse round trip {roundtrip} != exact {exact}"


def test_coefficient_is_not_raised_to_the_tree_depth():
    """The specific failure mode, pinned directly: scaling a term by c must scale
    the expectation value by exactly c, not by c**(number of levels)."""
    dims = [3] * 4
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 4)

    base = _evaluate(dims, [1.0 * sOP("n", 0)], topo)[2]
    scaled = _evaluate(dims, [0.7 * sOP("n", 0)], topo)[2]

    assert abs(base) > 1e-6
    assert abs(scaled - 0.7 * base) < 1e-12, f"expected linear scaling, got ratio {scaled / base}"
    # 0.7**2 = 0.49 was the old, wrong answer
    assert abs(scaled - 0.49 * base) > 1e-6
