import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
    dmrg,
    matrix_element,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntreeBuilder,
    sOP,
    site_operator,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)
from pyttn import ttnpp as tp

# Tests for pyttn.ttnpp.krylov_initialise (ttnpp/ttns_lib/ttn/ttnAlgebra/krylov_initialise.hpp):
# the state represented by A must be unchanged, A must come back orthogonalised, and its bond
# dimensions must grow to (and never beyond) min(max_chi, capacity).

N = 4
DIMS = [2] * N
DT = 0.05


def _tfim(J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _bosons(nhilb=6, w=1.0, g=0.3):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(nhilb)
    H = SOP(N)
    for i in range(N):
        H += w * sOP("n", i)
    for i in range(N - 1):
        H += g * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    return sysinf, H


def _product_state(sysinf, H, chi0, cap, seed=3):
    A = ttn(ntreeBuilder.mps_tree(DIMS, chi0), ntreeBuilder.mps_tree(DIMS, cap), dtype=np.complex128)
    A.set_seed(seed)
    A.set_product([np.array([1.0, 0.0]) for _ in range(N)], False)
    return A


def _bond_dims(A):
    return {k: v for k, v in A.bond_dimensions().items()}


def _check_state_preserved(A, psi0):
    mel = matrix_element(A)
    assert abs(A.norm() - 1.0) < 1e-10
    assert abs(abs(mel(A, psi0)) - 1.0) < 1e-10


@pytest.mark.parametrize("order", [1, 2, 3])
def test_state_preserved_and_bonds_hold_the_krylov_space(order):
    sysinf, H = _tfim()
    A = _product_state(sysinf, H, chi0=2, cap=8)
    psi0 = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)

    tp.krylov_initialise(A, h, DT, order=order)

    _check_state_preserved(A, psi0)
    # every bond holds exactly the span of the states of psi0, H psi0, ..., H^order psi0 on it
    Hd = np.array(H.todense(sysinf))
    vs = [np.asarray(psi0.todense()).ravel()]
    for _ in range(order):
        vs.append(Hd @ vs[-1])
    spaces = []
    _subtree_spaces(A.node(0), 0, spaces)
    for a, b, R in spaces[:-1]:
        M = np.hstack([v.reshape(2**a, 2 ** (b - a), 2 ** (N - b)).transpose(1, 0, 2).reshape(2 ** (b - a), -1) for v in vs])
        s = np.linalg.svd(M, compute_uv=False)
        assert R.shape[1] == np.sum(s > 1e-10 * s[0])


def test_max_chi_caps_below_capacity():
    sysinf, H = _tfim()
    A = _product_state(sysinf, H, chi0=2, cap=8)
    psi0 = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)

    tp.krylov_initialise(A, h, DT, order=2, max_chi=3)

    _check_state_preserved(A, psi0)
    assert A.maximum_bond_dimension() == 3


def test_order_zero_only_compresses():
    sysinf, H = _tfim()
    A = _product_state(sysinf, H, chi0=4, cap=8)
    psi0 = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)

    tp.krylov_initialise(A, h, DT, order=0)

    _check_state_preserved(A, psi0)
    assert A.maximum_bond_dimension() <= 4


def _dense_boson_chain(nhilb, w, g):
    a = np.diag(np.sqrt(np.arange(1, nhilb)), k=1)
    n = np.diag(np.arange(nhilb, dtype=np.float64))
    eye = np.eye(nhilb)

    def site(op, i):
        mats = [eye] * N
        mats[i] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    H = sum(w * site(n, i) for i in range(N))
    for i in range(N - 1):
        H = H + g * (site(a.T, i) @ site(a, i + 1) + site(a, i) @ site(a.T, i + 1))
    return H, [site(n, i) for i in range(N)]


def _occupations(A, sysinf):
    mel = matrix_element(A)
    return np.array([np.real(mel(site_operator(sOP("n", i), sysinf), A)) for i in range(N)])


def test_one_site_tdvp_from_initialised_tree_reproduces_exact_single_excitation_dynamics():
    """A single excitation hopping on a chain stays in the bond-dimension-2 manifold.  A one-site
    TDVP started from a bond-2 tree whose unoccupied functions span H|psi0> has only the O(dt^2)
    splitting error left; the identity-filled start additionally has to rotate its unoccupied
    functions into place and is markedly less accurate over the same steps."""
    nhilb, w, g, dt, nsteps = 6, 1.0, 0.3, 0.1, 5
    sysinf, H = _bosons(nhilb=nhilb, w=w, g=g)
    dims = [nhilb] * N
    vac = np.zeros(nhilb)
    vac[0] = 1.0
    one = np.zeros(nhilb)
    one[1] = 1.0
    product = [one, vac, vac, vac]

    Hd, nops = _dense_boson_chain(nhilb, w, g)
    evals, evecs = np.linalg.eigh(Hd)
    psi = np.zeros(nhilb**N, dtype=np.complex128)
    psi[np.ravel_multi_index((1, 0, 0, 0), dims)] = 1.0
    psi_t = evecs @ (np.exp(-1j * evals * dt * nsteps) * (evecs.conj().T @ psi))
    exact = np.array([np.real(psi_t.conj() @ (op @ psi_t)) for op in nops])

    errors = {}
    for label in ("krylov", "identity"):
        A = ttn(ntreeBuilder.mps_tree(dims, 2), dtype=np.complex128)
        A.set_product(product, False)
        h = sop_operator(H, A, sysinf)
        if label == "krylov":
            tp.krylov_initialise(A, h, dt, order=1)
        sweep = tdvp(A, h, krylov_dim=8)
        sweep.dt = dt
        sweep.coefficient = -1.0j
        for _ in range(nsteps):
            sweep.step(A, h)
        errors[label] = np.max(np.abs(_occupations(A, sysinf) - exact))

    assert errors["krylov"] < 1e-4, errors
    assert errors["krylov"] < 0.5 * errors["identity"], errors


def test_capacity_one_bonds_do_not_raise_and_floor_at_min_two_capacity():
    """truncate floors bonds at 2, which cannot be honoured on a capacity-1 bond; the initialiser must
    then skip the compression rather than fail, and every bond ends at >= min(2, capacity)."""
    sysinf, H = _tfim()
    A = ttn(ntreeBuilder.mps_tree(DIMS, 1), dtype=np.complex128)
    A.set_product([np.array([1.0, 0.0]) for _ in range(N)], False)
    psi0 = copy.deepcopy(A)
    before = dict(A.bond_dimensions())
    h = sop_operator(H, A, sysinf)
    tp.krylov_initialise(A, h, DT, order=2)
    _check_state_preserved(A, psi0)
    # the sanitised chi-1 chain already carries 2 next to the leaves; nothing may grow or shrink
    assert dict(A.bond_dimensions()) == before
    assert min(before.values()) == 1


def test_boson_leaves_identity_start_is_replaced():
    """A chi0=4 identity-filled start on 16-dimensional leaves is not saturated, so the compression
    finds the true rank and the unoccupied functions are genuinely replaced while the state is kept."""
    nhilb, nb = 16, 4
    sysinf = system_modes(nb + 1)
    sysinf[0] = tls_mode()
    for i in range(nb):
        sysinf[i + 1] = boson_mode(nhilb)
    H = SOP(nb + 1)
    H += 0.5 * sOP("sz", 0)
    for i in range(nb):
        H += 0.2 * sOP("sx", 0) * sOP("q", i + 1) + (0.5 + 0.3 * i) * sOP("n", i + 1)
    dims = [2] + [nhilb] * nb
    local = [np.array([1.0, 1.0]) / np.sqrt(2.0)] + [np.eye(1, nhilb).ravel() for _ in range(nb)]
    A = ttn(ntreeBuilder.mlmctdh_tree(dims, 2, 4), ntreeBuilder.mlmctdh_tree(dims, 2, 8), dtype=np.complex128)
    A.set_product(local, False)
    ref = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)
    tp.krylov_initialise(A, h, DT, order=2, max_chi=4)
    _check_state_preserved(A, ref)
    assert A.maximum_bond_dimension() == 4
    changed = False
    # compare every node tensor with the identity start: at least one must differ
    def paths(node, path=()):
        out = [path]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out += paths(node.child(c), path + (c,))
        return out
    for p in paths(A.node(0)):
        a = np.asarray(A.at(list(p)).as_matrix())
        b = np.asarray(ref.at(list(p)).as_matrix())
        if a.shape != b.shape or np.abs(a - b).max() > 1e-8:
            changed = True
    assert changed


def test_ms_ttn_state_preserved_and_bounded():
    NSET = 2
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    sop = SOP(N)
    for i in range(N):
        sop += -1.0 * sOP("sx", i)
    for i in range(N - 1):
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    Hms = multiset_SOP(NSET, N)
    Hms[0, 0] += sop
    Hms[1, 1] += sop
    Hms[0, 1] += -0.3
    Hms[1, 0] += -0.3

    A = ms_ttn(NSET, ntreeBuilder.mps_tree(DIMS, 2), ntreeBuilder.mps_tree(DIMS, 8), dtype=np.complex128)
    A.set_seed(11)
    A.random()
    A.normalise()
    psi0 = copy.deepcopy(A)
    Hop = multiset_sop_operator(Hms, A, sysinf)

    tp.krylov_initialise(A, Hop, DT, order=2)

    mel = matrix_element(A)
    assert abs(A.norm() - 1.0) < 1e-10
    assert abs(abs(mel(A, psi0)) - 1.0) < 1e-10
    assert A.maximum_bond_dimension() <= 8

    B = copy.deepcopy(psi0)
    tp.krylov_initialise(B, Hop, DT, order=2, max_chi=3)
    assert B.maximum_bond_dimension() <= 3
    assert abs(abs(mel(B, psi0)) - 1.0) < 1e-10


def test_saturated_six_spin_tree_stays_normalised_and_propagates():
    """A tree whose top-down frozen region holds the root must come back normalised and still propagate."""
    NS = 6
    sysinf = system_modes(NS)
    for i in range(NS):
        sysinf[i] = tls_mode()
    H = SOP(NS)
    for i in range(NS):
        H += -1.0 * sOP("sx", i)
    for i in range(NS - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    Sz = SOP(NS)
    Sz += 1.0 * sOP("sz", 0)

    trajectories = {}
    for label in ("krylov", "plain"):
        A = ttn(ntreeBuilder.mps_tree([2] * NS, 4), dtype=np.complex128)
        A.set_state([0] * NS)
        h = sop_operator(H, A, sysinf)
        if label == "krylov":
            tp.krylov_initialise(A, h, DT, order=2, max_chi=A.maximum_bond_dimension())
            assert abs(A.norm() - 1.0) < 1e-10
        sz = sop_operator(Sz, A, sysinf)
        sweep = tdvp(A, h, krylov_dim=8)
        sweep.dt = DT
        sweep.coefficient = -1.0j
        mel = matrix_element(A)
        traj = [np.real(mel(sz, A))]
        for _ in range(20):
            sweep.step(A, h)
            traj.append(np.real(mel(sz, A)))
        trajectories[label] = np.array(traj)

    assert np.ptp(trajectories["plain"]) > 1e-3
    assert np.max(np.abs(trajectories["krylov"] - trajectories["plain"])) < 1e-8


def _check_state_exact(A, psi0):
    mel = matrix_element(A)
    assert abs(A.norm() - 1.0) < 1e-13
    assert abs(abs(mel(A, psi0)) - 1.0) < 1e-13


@pytest.mark.parametrize("step_tol", [1e-14, 1e-10, 1e-6])
def test_step_tol_keeps_the_state_exact(step_tol):
    """step_tol only truncates the Krylov vectors, which enter at zero weight, so the state is exact for any value."""
    sysinf, H = _tfim()
    A = _product_state(sysinf, H, chi0=2, cap=8)
    psi0 = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)

    tp.krylov_initialise(A, h, DT, order=3, step_tol=step_tol)

    _check_state_exact(A, psi0)
    assert A.maximum_bond_dimension() <= 8


def _holstein(nsite, nhilb, cap, allocate_full=True, g=1.0):
    sysinf = system_modes(nsite)
    for i in range(nsite):
        sysinf[i] = boson_mode(nhilb)
    H = multiset_SOP(nsite, nsite)
    for i in range(nsite):
        j = (i + 1) % nsite
        H[i, j] += 1.0
        H[j, i] += 1.0
        for k in range(nsite):
            H[i, i] += 1.0 * sOP("n", k)
        H[i, i] += g * (sOP("adag", i) + sOP("a", i))
    dims = [nhilb] * nsite
    coeff = np.zeros(nsite)
    coeff[nsite // 2] = 1.0
    state = [[0] * nsite for _ in range(nsite)]

    def make(topo, *capacity, **kwargs):
        B = ms_ttn(nsite, topo, *capacity, dtype=np.complex128, **kwargs)
        B.set_state(coeff, state)
        return B

    A = make(ntreeBuilder.mps_tree(dims, 2, lhd=2), ntreeBuilder.mps_tree(dims, cap, lhd=nhilb), allocate_full=allocate_full)
    psi0 = make(ntreeBuilder.mps_tree(dims, 2, lhd=2))
    return sysinf, H, A, psi0


@pytest.mark.parametrize("allocate_full", [True, False])
def test_ms_ttn_bonds_follow_the_expansion_not_the_capacity(allocate_full):
    """The truncated Krylov vectors of a local Hamiltonian have small bonds, so an uncapped initialisation in a much
    larger capacity tree returns the same small bonds whatever the capacity and however A is allocated."""
    bonds = {}
    for cap in (16, 32):
        sysinf, H, A, psi0 = _holstein(6, 8, cap, allocate_full=allocate_full)
        Hop = multiset_sop_operator(H, A, sysinf)

        tp.krylov_initialise(A, Hop, DT, order=4)

        _check_state_exact(A, psi0)
        bonds[cap] = list(A.maximum_bond_dimension_per_set())
        assert A.allocate_full == allocate_full
    assert bonds[16] == bonds[32]
    assert 2 < max(bonds[16]) < 16


def test_ms_ttn_step_tol_keyword_bounds_the_bonds():
    sysinf, H, A, psi0 = _holstein(6, 8, 16)
    Hop = multiset_sop_operator(H, A, sysinf)
    B = copy.deepcopy(A)

    tp.krylov_initialise(A, Hop, DT, order=4, step_tol=1e-10)
    tp.krylov_initialise(B, Hop, DT, order=4, step_tol=1e-3)

    _check_state_exact(A, psi0)
    _check_state_exact(B, psi0)
    # a looser step tolerance keeps fewer Krylov directions
    assert B.maximum_bond_dimension() <= A.maximum_bond_dimension() < 16
    assert sum(B.maximum_bond_dimension_per_set()) < sum(A.maximum_bond_dimension_per_set())


def _subtree_spaces(node, start, out):
    """The dense states of the subtree below every node with the leaves (in mode order) it spans, appended to out."""
    d = node.data()
    hr = d.hrank(False)
    if node.is_leaf():
        R = np.array(d.as_matrix(), copy=True).reshape(d.dim(0, False), hr)
        out.append((start, start + 1, R))
        return R, start + 1
    bond = [d.dim(c, False) for c in range(len(node))]
    R = np.array(d.as_matrix(), copy=True).reshape(int(np.prod(bond)), hr)
    F, pos = 1, start
    for c in range(len(node)):
        C, pos = _subtree_spaces(node[c], pos, out)
        rest = int(np.prod(bond[c + 1:]))
        R = np.einsum("fbrh,pb->fprh", R.reshape(F, bond[c], rest, hr), C).reshape(F * C.shape[0] * rest, hr)
        F *= C.shape[0]
    out.append((start, pos, R))
    return R, pos


def _outside_bond_spaces(v, A, n):
    """The largest fraction of v lying outside the span of A's subtree states over the bonds of A."""
    spaces = []
    _subtree_spaces(A.node(0), 0, spaces)
    worst = 0.0
    for a, b, R in spaces[:-1]:
        M = v.reshape(2**a, 2 ** (b - a), 2 ** (n - b)).transpose(1, 0, 2).reshape(2 ** (b - a), -1)
        U, s, _ = np.linalg.svd(R, full_matrices=False)
        U = U[:, s > 1e-12 * s[0]]
        worst = max(worst, np.linalg.norm(M - U @ (U.conj().T @ M)) / np.linalg.norm(M))
    return worst


@pytest.mark.parametrize("tree", ["chain", "binary", "ternary"])
@pytest.mark.parametrize("cap", [3, 6])
def test_bonds_span_the_state_and_the_taylor_vectors(tree, cap):
    """The bonds hold psi0 and the leading Taylor directions H psi0 and H^2 psi0, which here need psi0's state and two more on every
    bond, rather than arbitrary columns of the direct sum."""
    n = 6
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    H = SOP(n)
    for i in range(n):
        H += -(1.0 + 0.1 * i) * sOP("sx", i)
        H += 0.3 * sOP("sz", i)
    for i in range(n - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
    for i in range(n - 2):
        H += 0.4 * sOP("sz", i) * sOP("sz", i + 2)
    build = {"chain": lambda c: ntreeBuilder.mps_tree([2] * n, c), "binary": lambda c: ntreeBuilder.mlmctdh_tree([2] * n, 2, c),
             "ternary": lambda c: ntreeBuilder.mlmctdh_tree([2] * n, 3, c)}[tree]
    A = ttn(build(2), build(cap), dtype=np.complex128)
    A.set_product([np.array([1.0, 0.0]) for _ in range(n)], False)
    h = sop_operator(H, A, sysinf)
    Hd = np.array(H.todense(sysinf))
    v = np.zeros(2**n, dtype=np.complex128)
    v[0] = 1.0

    tp.krylov_initialise(A, h, DT, order=2, max_chi=cap)

    np.testing.assert_allclose(np.asarray(A.todense()).ravel(), v, atol=1e-12)
    for _ in range(2):
        v = Hd @ v
        assert _outside_bond_spaces(v / np.linalg.norm(v), A, n) < 1e-8


def _anderson_star(nb=5, eps_imp=0.7, U=0.0, chi=32):
    """A single impurity Anderson model with a semicircular bath in its star geometry, both spins, with one branch per spin."""
    from pyttn import fermion_mode, fOP, ntree
    from pyttn.oqs import OrthopolDiscretisation

    W = 10.0
    g, w = OrthopolDiscretisation(nb, -W, W)(lambda x: np.where(np.abs(x) < W, np.sqrt(np.abs(W**2 - x**2)) / W, 0.0))
    # the impurity, then the filled and then the empty bath levels, each from the Fermi level outwards
    order = sorted(range(nb), key=lambda k: (w[k] > 0, abs(w[k])))
    h = np.zeros((nb + 1, nb + 1))
    h[0, 0] = eps_imp
    h[1:, 1:] = np.diag(np.asarray(w)[order])
    h[1:, 0] = h[0, 1:] = np.asarray(g)[order]
    nfilled, M = int(np.sum(np.asarray(w) < 0)), nb + 1

    # spin down is Jordan-Wigner ordered from the outermost bath level in, spin up from the impurity out
    jw = [(0, p) for p in reversed(range(M))] + [(1, p) for p in range(M)]
    index = {o: i for i, o in enumerate(jw)}
    sysinf = system_modes(2 * M)
    for i in range(2 * M):
        sysinf[i] = fermion_mode()
    sysinf.mode_indices = [s * M + p for s, p in jw]
    H = SOP(2 * M)
    for s in (0, 1):
        for p, q in zip(*np.nonzero(h)):
            H += h[p, q] * (fOP("n", index[s, p]) if p == q else fOP("cdag", index[s, p]) * fOP("c", index[s, q]))
    if U != 0.0:
        H += U * fOP("n", index[0, 0]) * fOP("n", index[1, 0])
    H.jordan_wigner(sysinf)

    def tree(c):
        topo = ntree("(1)")
        for s in (0, 1):
            topo().insert(c)
            topo()[s].insert(2)
            topo()[s][0].insert(2)
            topo()[s].insert(c)
            ntreeBuilder.mps_subtree(topo()[s][1], [2] * nfilled, c, min(c, 2))
            ntreeBuilder.mps_subtree(topo()[s][1], [2] * (M - 1 - nfilled), c, min(c, 2))
        ntreeBuilder.sanitise(topo)
        return topo

    # the filled bath levels, plus the impurity when the single particle ground state holds one more electron per spin
    nelec = int(np.sum(np.linalg.eigvalsh(h) < 0))
    occ = [0] + [1] * nfilled + [0] * (M - 1 - nfilled)
    if nelec > nfilled:
        occ[0] = 1
    A = ttn(tree(1), tree(chi), dtype=np.complex128)
    A.set_state(occ + occ)
    hop = sop_operator(H, A, sysinf)
    return h, H, sysinf, index, A, hop


def _ground_state(A, hop, nsweeps=8):
    sweep = dmrg(A, hop, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    for _ in range(nsweeps):
        sweep(A, hop)
    return np.real(matrix_element(A)(hop, A))


def _impurity_particle(A, sysinf, index):
    """A copy of A with an electron added to the spin down impurity level."""
    from pyttn import fOP
    from pyttn.ttns.operators.build import build_operator

    op = SOP(len(index))
    op += fOP("cdag", index[0, 0])
    op.jordan_wigner(sysinf)
    B = copy.deepcopy(A)
    B.apply_operator(build_operator(op, sysinf))
    return B


def test_bonds_span_each_taylor_vector_of_an_impurity_particle():
    """Adding an electron to the impurity leaves a state whose single Taylor vector psi0 + c1 H psi0 + c2 H^2 psi0 has fewer states on
    the bath bond than H psi0 and H^2 psi0 together, so the bonds must hold the Krylov vectors separately."""
    h, H, sysinf, index, A, hop = _anderson_star()
    _ground_state(A, hop)
    B = _impurity_particle(A, sysinf, index)
    tp.krylov_initialise(B, hop, DT, order=2)
    Hd = np.array(H.todense(sysinf))
    v = np.asarray(B.todense()).ravel()
    for _ in range(2):
        v = Hd @ v
        assert _outside_bond_spaces(v / np.linalg.norm(v), B, 2 * h.shape[0]) < 1e-8


def test_adaptive_tdvp_from_an_unfilled_seed_follows_the_exact_greens_function():
    """The greater Green's function of the noninteracting impurity, from a seed whose bonds are not filled to capacity."""
    h, H, sysinf, index, A, hop = _anderson_star()
    E = _ground_state(A, hop)
    e, C = np.linalg.eigh(h)
    assert abs(E - 2 * np.sum(e[e < 0])) < 1e-9
    B0 = _impurity_particle(A, sysinf, index)
    B = copy.deepcopy(B0)
    tp.krylov_initialise(B, hop, DT, order=2)
    sweep = tdvp(B, hop, krylov_dim=12, expansion="subspace", subspace_krylov_dim=12, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    sweep.dt, sweep.coefficient = DT, -1.0j
    mel = matrix_element(B)
    nstep = 10
    t = DT * np.arange(1, nstep + 1)
    G = []
    for _ in range(nstep):
        sweep.step(B, hop)
        G.append(mel(B0, B) * np.exp(1j * E * t[len(G)]))
    exact = (np.abs(C[0, e > 0]) ** 2 * np.exp(-1j * np.outer(t, e[e > 0]))).sum(axis=1)
    assert np.max(np.abs(np.array(G) - exact)) < 1e-5


def test_unfilled_seed_leaves_room_below_the_caps():
    """Without max_chi a bond whose cap the node below it could exceed stays short of the cap, so that the expansion can still grow it."""
    h, H, sysinf, index, A, hop = _anderson_star(eps_imp=-2.0, U=4.0, chi=4)
    tp.krylov_initialise(A, hop, 0.1, order=2)
    bonds, caps = A.bond_dimensions(), A.bond_capacities()
    limited = [k for k in caps if 2 < caps[k] < int(np.prod(A[k[0]].dims()))]
    assert limited
    for k in limited:
        assert bonds[k] < caps[k], (k, bonds[k], caps[k])


def test_seeded_adaptive_dmrg_reaches_the_exact_ground_state():
    h, H, sysinf, index, A, hop = _anderson_star(eps_imp=-2.0, U=4.0, chi=16)
    Hd = np.array(H.todense(sysinf))
    v = np.asarray(A.todense()).ravel()
    # the exact ground state in the sector of the product state, which fixes the number of electrons of each spin
    occ = np.abs(v) > 0.5
    n = np.array([[(x >> b) & 1 for b in range(Hd.shape[0].bit_length() - 1)] for x in range(Hd.shape[0])])
    sector = np.all(n[:, : n.shape[1] // 2].sum(1, keepdims=True) == n[occ][:, : n.shape[1] // 2].sum(1), axis=1) & np.all(
        n[:, n.shape[1] // 2 :].sum(1, keepdims=True) == n[occ][:, n.shape[1] // 2 :].sum(1), axis=1)
    E0 = np.linalg.eigvalsh(Hd[np.ix_(sector, sector)])[0]
    tp.krylov_initialise(A, hop, 0.1, order=2)
    assert abs(_ground_state(A, hop, nsweeps=6) - E0) < 1e-10


def _captured_product_weight(A, s, v):
    """The weight of the product state v x v x ... that the bases of set s of A can represent (1 if they span it)."""
    B = copy.deepcopy(A)

    def rec(n):
        if n.is_leaf():
            x = v
        else:
            x = np.ones(1, dtype=complex)
            for i in range(len(n)):
                x = np.kron(x, rec(n[i]))
        return x if n.is_root() else np.asarray(n.data()[s].as_matrix()).conj().T @ x

    return np.linalg.norm(rec(B.node(0))) ** 2


@pytest.mark.parametrize("order", [0, 1, 2])
def test_ms_ttn_empty_sets_keep_their_bases(order):
    """Sets of zero weight keep the product state they were seeded with in their bases, which one-site TDVP cannot rotate back
    into them, and a block of zero coefficient (no terms) is skipped rather than raising."""
    NSET, nsite = 4, 8
    dims = [3] * nsite
    sysinf = system_modes(nsite)
    for i in range(nsite):
        sysinf[i] = boson_mode(3)
    sop = SOP(nsite)
    for i in range(nsite):
        sop += sOP("n", i)
    Hms = multiset_SOP(NSET, nsite)
    for s in range(NSET):
        Hms[s, s] += sop
    Hms[0, 1] += -0.3
    Hms[1, 0] += -0.3
    for s in range(NSET - 1):
        Hms[NSET - 1, s] += 0.0
        Hms[s, NSET - 1] += 0.0

    v = np.array([0.6, 0.0, 0.8])
    A = ms_ttn(NSET, ntreeBuilder.mlmctdh_tree(dims, 2, 2, lhd=2), ntreeBuilder.mlmctdh_tree(dims, 2, 8, lhd=3), dtype=np.complex128)
    A.set_product([1.0, 0.0, 0.0, 0.0], [[v for _ in range(nsite)] for _ in range(NSET)], random_internal=False)
    psi0 = copy.deepcopy(A)
    Hop = multiset_sop_operator(Hms, A, sysinf)

    tp.krylov_initialise(A, Hop, DT, order=order)

    _check_state_exact(A, psi0)
    for s in range(NSET):
        assert abs(_captured_product_weight(A, s, v) - 1.0) < 1e-10

