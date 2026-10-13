"""Single set subspace expansion at spawning thresholds below the resolution of the two-site variance.

The spawned directions are the eigenvectors of M^dagger M, whose null space is resolved to eps * lambda_max only.
A spawning threshold below sqrt(eps) relative to the largest singular value therefore counts null directions as
survivors, more of them than the tensor on the other side of the bond supports.  Such a bond is rank deficient:
the next decomposition of the supporting tensor narrows it again and returns a rectangular bond matrix, which the
bond update is not written for (an exception out of the step, or a step that completes on the partial Krylov
subspace of a failed operator application).
"""
import copy
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    ttn,
)

NSTEPS = 8


def _unsupported_bonds(A):
    # the bonds of a copy of A that are larger than one of their two tensors supports
    B = copy.copy(A)
    found = []

    def visit(node, path):
        data = node.data()
        dims = [int(x) for x in data.dims()]
        hrank = int(data.hrank(False))
        if hrank > int(np.prod(dims)):
            found.append(("lower", path, hrank, dims))
        if not node.is_leaf():
            for c in range(node.nmodes()):
                if dims[c] > hrank * int(np.prod(dims)) // dims[c]:
                    found.append(("upper", path + [c], hrank, dims))
                child = node.child(c)
                visit(child, path + [c])

    root = B.node(0)
    visit(root, [])
    return found


def _run(N, nb, g, tree, cap, spawning_threshold, nsteps=NSTEPS):
    # an anharmonic boson chain with nearest neighbour hopping
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(nb)
    H = SOP(N)
    for i in range(N):
        H += (1.0 + 0.1 * i) * sOP("n", i)
        H += 0.3 * sOP("n", i) * sOP("n", i)
        H += g * (sOP("adag", i) + sOP("a", i))
    for i in range(N - 1):
        H += 0.8 * sOP("adag", i) * sOP("a", i + 1)
        H += 0.8 * sOP("adag", i + 1) * sOP("a", i)

    def build(chi):
        return ntreeBuilder.mlmctdh_tree([nb] * N, 2, chi) if tree else ntreeBuilder.mps_tree([nb] * N, chi)

    A = ttn(build(2), build(cap), dtype=np.complex128)
    A.set_state([(i * 2 + 1) % nb for i in range(N)])
    h = sop_operator(H, A, sysinf)
    occupations = []
    for i in range(N):
        n_i = SOP(N)
        n_i += sOP("n", i)
        occupations.append(sop_operator(n_i, A, sysinf))
    sweep = tdvp(A, h, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=2)
    sweep.spawning_threshold = spawning_threshold
    sweep.unoccupied_threshold = -1.0
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.1
    sweep.coefficient = -1.0j
    mel = matrix_element(A, nbuffers=1)
    obs, unsupported = [], []
    for _ in range(nsteps):
        sweep.step(A, h)
        unsupported += _unsupported_bonds(A)
        obs.append([float(np.real(mel(o, A))) for o in occupations] + [float(np.real(mel(A, A)))])
    return np.array(obs), unsupported, int(A.maximum_bond_dimension())


CASES = {
    # the bond update met a rectangular bond matrix and the step raised
    "tree_raised": dict(N=6, nb=6, g=2.0, tree=True, cap=48, spawning_threshold=1e-20),
    # the step completed on a partial Krylov subspace and left a bond larger than its upper tensor supports
    "tree_unsupported_bond": dict(N=6, nb=6, g=0.5, tree=True, cap=48, spawning_threshold=1e-16),
    "mps_unsupported_bond": dict(N=8, nb=3, g=0.5, tree=False, cap=48, spawning_threshold=1e-20),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_expansion_below_the_variance_resolution(case):
    obs, unsupported, bond = _run(**CASES[case])
    assert bond > 2, "the model should have spawned"
    assert unsupported == []
    np.testing.assert_allclose(obs[:, -1], 1.0, rtol=0, atol=1e-10)


def test_unresolvable_threshold_matches_resolvable_threshold():
    # the step that completed on the partial Krylov subspace left the occupations 1e-1 off; the two thresholds differ by 2e-7
    case = dict(N=8, nb=3, g=0.5, tree=False, cap=48)
    obs, unsupported, _ = _run(spawning_threshold=1e-20, **case)
    reference, _, _ = _run(spawning_threshold=1e-11, **case)
    assert unsupported == []
    np.testing.assert_allclose(obs, reference, rtol=0, atol=1e-5)
