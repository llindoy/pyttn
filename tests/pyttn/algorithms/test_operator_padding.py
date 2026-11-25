"""Operator padding of the single set subspace expansion: adaptive sweeps from a bond dimension one product state.

A node can hold at most the product of its other bond dimensions on a bond.  The inner nodes of a tree carry no physical
index, so in a product state with every bond one no bond can grow from either side and the two site variance spawns
nothing.  The operator padding adds one state from the operator acting on the receiving node, zero padding the other node,
and the two site variance grows the bonds from there.

Checked for spin, spin-boson and fermion Hamiltonians on a chain, a binary and a ternary tree:

1. Without the padding the bonds stay one; with it they grow and adaptive DMRG reaches the ground state of a DMRG at
   full bond dimension started from the same product state.
2. Every sweep the energy of the environment equals <psi|H|psi>, the state stays normalised, and at the end every node
   but the orthogonality centre is an isometry towards it.  Adaptive TDVP through bonds that a decomposition narrows
   again conserves the norm and the energy.
3. Adaptive TDVP from the product state follows TDVP at full bond dimension, which is exact: the first steps, before
   the bonds have grown, cost an infidelity of O(dt^2), and none is added after them.
4. The CUDA backend matches the host.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
    dmrg,
    fermion_mode,
    matrix_element,
    ntreeBuilder,
    sOP,
    sop_operator,
    spin_mode,
    system_modes,
    tdvp,
    ttn,
)
from pyttn.testing import max_bond, requires_cuda

FULL = 64


def _xxz(n):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = spin_mode(2)
    H = SOP(n)
    for i in range(n):
        H += (0.15 * i - 0.3) * sOP("sz", i)
        H += 0.2 * sOP("sx", i)
        for d in (1, 2):
            if i + d < n:
                J = 1.0 if d == 1 else 0.3
                H += 0.5 * J * sOP("sp", i) * sOP("sm", i + d)
                H += 0.5 * J * sOP("sm", i) * sOP("sp", i + d)
                H += 0.8 * J * sOP("sz", i) * sOP("sz", i + d)
    return sysinf, H, [2] * n, [i % 2 for i in range(n)]


def _spin_boson(n):
    # a spin (mode 0) coupled to a chain of n - 1 bosons
    sysinf = system_modes(n)
    sysinf[0] = spin_mode(2)
    for i in range(1, n):
        sysinf[i] = boson_mode(3)
    H = SOP(n)
    H += 0.7 * sOP("sx", 0)
    for i in range(1, n):
        H += (0.5 + 0.2 * i) * sOP("n", i)
        H += (0.4 / i) * sOP("sz", 0) * (sOP("adag", i) + sOP("a", i))
        if i + 1 < n:
            H += 0.3 * (sOP("adag", i) * sOP("a", i + 1) + sOP("adag", i + 1) * sOP("a", i))
    return sysinf, H, [2] + [3] * (n - 1), [0] * n


def _fermions(n):
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = fermion_mode()
    H = SOP(n)
    for i in range(n):
        H += (0.1 + 0.2 * i) * sOP("n", i)
        for d in (1, 2):
            if i + d < n:
                t = -1.0 if d == 1 else -0.35
                H += t * sOP("cdag", i) * sOP("c", i + d)
                H += t * sOP("cdag", i + d) * sOP("c", i)
                H += (0.5 / d) * sOP("n", i) * sOP("n", i + d)
    return sysinf, H, [2] * n, [i % 2 for i in range(n)]


MODELS = {"xxz": _xxz, "spin_boson": _spin_boson, "fermions": _fermions}


def _topology(kind, dims, chi):
    if kind == "chain":
        return ntreeBuilder.mps_tree(dims, chi)
    return ntreeBuilder.mlmctdh_tree(dims, 2 if kind == "binary" else 3, chi)


def _system(model, kind, backend="blas"):
    n = 9 if kind == "ternary" else 8
    if model == "spin_boson":
        n -= 2
    sysinf, H, dims, occ = MODELS[model](n)
    A = ttn(_topology(kind, dims, 1), _topology(kind, dims, FULL), dtype=np.complex128, backend=backend)
    A.set_state(occ)
    h = sop_operator(H, A, sysinf)
    ref = ttn(_topology(kind, dims, FULL), dtype=np.complex128, backend=backend)
    ref.set_state(occ)
    return A, h, ref


def _adaptive(engine, A, h, padding, **kw):
    sweep = engine(A, h, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4, **kw)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.operator_padding = padding
    return sweep


def _ground_energy(h, ref, nsweeps=12):
    sweep = dmrg(ref, h, krylov_dim=12)
    for _ in range(nsweeps):
        sweep(ref, h)
    mel = matrix_element(ref)
    return float(np.real(mel(h, ref)))


def _assert_isometries(A):
    # every node but the orthogonality centre is an isometry towards it: from its children to its parent, or for an
    # ancestor of the centre from its other bonds to the child leading to the centre
    children, parent = {}, {}
    for p, c in A.bonds():
        children.setdefault(p, []).append(c)
        parent[c] = p
    # last: reading the node tensors drops the state's record of its orthogonality centre
    centre = A.orthogonality_centre()
    towards = {}
    node = centre
    while node in parent:
        towards[parent[node]] = children[parent[node]].index(node)
        node = parent[node]
    for node in range(A.ntensors()):
        if node == centre:
            continue
        d = A[node]
        f = np.array(d.as_matrix(), copy=True)
        if node in towards:
            dims = [int(x) for x in d.dims()]
            mode = towards[node]
            f = np.moveaxis(f.reshape(dims + [f.shape[1]]), mode, -1).reshape(-1, dims[mode])
        err = np.linalg.norm(f.conj().T @ f - np.eye(f.shape[1]))
        assert err <= 1e-10, f"the functions of node {node} are not orthonormal towards the centre: {err:.2e}"


@pytest.mark.parametrize("kind", ["chain", "binary", "ternary"])
@pytest.mark.parametrize("model", sorted(MODELS))
def test_dmrg_grows_from_a_product_state(model, kind):
    A, h, ref = _system(model, kind)
    E0 = _ground_energy(h, ref)
    mel = matrix_element(A)

    B, hB, _ = _system(model, kind)
    bonds = dict(B.bond_dimensions())
    off = _adaptive(dmrg, B, hB, False)
    for _ in range(3):
        off(B, hB)
    assert dict(B.bond_dimensions()) == bonds, "without the padding the bonds of a product state should not grow"
    assert off.npadding == 0

    sweep = _adaptive(dmrg, A, h, True)
    for _ in range(12):
        sweep(A, h)
        E = float(np.real(mel(h, A)))
        assert abs(float(np.real(A.norm())) - 1.0) < 1e-10
        assert abs(float(np.real(sweep.E())) - E) < 1e-9 * max(1.0, abs(E)), "the environment energy differs from <psi|H|psi>"
    print(model, kind, "E", E, "E0", E0, "bond", max_bond(A), "npadding", sweep.npadding)
    assert sweep.npadding > 0
    assert max_bond(A) > 1
    assert abs(E - E0) < 1e-7 * max(1.0, abs(E0)), f"adaptive DMRG reached {E}, full bond dimension DMRG {E0}"
    _assert_isometries(A)


@pytest.mark.parametrize("kind", ["chain", "binary"])
def test_tdvp_follows_exact_evolution(kind):
    n = 6
    sysinf, H, dims, occ = _xxz(n)
    A = ttn(_topology(kind, dims, 1), _topology(kind, dims, FULL), dtype=np.complex128)
    A.set_state(occ)
    ref = ttn(_topology(kind, dims, FULL), dtype=np.complex128)
    ref.set_state(occ)
    h = sop_operator(H, A, sysinf)

    exact = tdvp(ref, h, krylov_dim=12)
    sweep = _adaptive(tdvp, A, h, True)
    for s in (exact, sweep):
        s.dt = 0.02
        s.coefficient = -1.0j
        s.expmv_tol = 1e-12
    mel = matrix_element(A)
    infidelity = []
    for _ in range(20):
        exact.step(ref, h)
        sweep.step(A, h)
        assert abs(float(np.real(A.norm())) - 1.0) < 1e-10
        assert abs(float(np.real(mel(h, A) - mel(h, ref)))) < 1e-10
        infidelity.append(1.0 - abs(mel(ref, A)))
    print(kind, "infidelity", infidelity[0], infidelity[4], infidelity[-1], "bond", max_bond(A), "npadding", sweep.npadding)
    assert sweep.npadding > 0
    # the first steps, while the bonds are smaller than the state needs, cost O(dt^2); after that the evolution is exact
    assert max(infidelity) < 0.5 * 0.02**2, f"adaptive TDVP left the exact evolution: infidelity {max(infidelity):.2e}"
    assert infidelity[-1] - infidelity[4] < 1e-9


def test_tdvp_through_narrowed_bonds():
    # a padded bond whose other node has not grown when it is next decomposed is narrowed again, while the node on the
    # other side of the bond still holds it: the mean field matrices must follow the narrowed side
    sysinf, H, dims, occ = _spin_boson(16)
    A = ttn(_topology("binary", dims, 1), _topology("binary", dims, 32), dtype=np.complex128)
    A.set_state(occ)
    h = sop_operator(H, A, sysinf)
    sweep = _adaptive(tdvp, A, h, True)
    sweep.spawning_threshold = 1e-6
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    mel = matrix_element(A)
    E0 = float(np.real(mel(h, A)))
    for _ in range(4):
        sweep.step(A, h)
        assert abs(float(np.real(A.norm())) - 1.0) < 1e-10
        assert abs(float(np.real(mel(h, A))) - E0) < 1e-10
    assert sweep.npadding > 0 and max_bond(A) > 2


@requires_cuda
@pytest.mark.parametrize("kind", ["chain", "binary"])
def test_cuda_matches_host(kind):
    results = []
    for backend in ("blas", "cuda"):
        A, h, _ = _system("xxz", kind, backend=backend)
        mel = matrix_element(A)
        sweep = _adaptive(dmrg, A, h, True)
        for _ in range(6):
            sweep(A, h)
        results.append((float(np.real(mel(h, A))), max_bond(A), sweep.npadding))
    (Eh, bh, nh), (Ed, bd, nd) = results
    assert nh > 0 and nd == nh
    assert bd == bh
    assert abs(Ed - Eh) < 1e-8 * max(1.0, abs(Eh))
