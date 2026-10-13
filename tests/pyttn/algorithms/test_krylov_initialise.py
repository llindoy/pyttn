import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest

from pyttn import (
    SOP,
    boson_mode,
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
def test_state_preserved_and_bonds_grow_to_capacity(order):
    sysinf, H = _tfim()
    A = _product_state(sysinf, H, chi0=2, cap=8)
    psi0 = copy.deepcopy(A)
    h = sop_operator(H, A, sysinf)

    tp.krylov_initialise(A, h, DT, order=order)

    _check_state_preserved(A, psi0)
    # H|psi0> on a product state populates every bond, so the tree fills its (sanitised) capacity
    cap = _bond_dims(ttn(ntreeBuilder.mps_tree(DIMS, 8), dtype=np.complex128))
    assert _bond_dims(A) == cap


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
    assert 2 < max(bonds[16]) <= 8


def test_ms_ttn_step_tol_keyword_bounds_the_bonds():
    sysinf, H, A, psi0 = _holstein(6, 8, 16)
    Hop = multiset_sop_operator(H, A, sysinf)
    B = copy.deepcopy(A)

    tp.krylov_initialise(A, Hop, DT, order=4, step_tol=1e-10)
    tp.krylov_initialise(B, Hop, DT, order=4, step_tol=1e-3)

    _check_state_exact(A, psi0)
    _check_state_exact(B, psi0)
    # a looser step tolerance keeps fewer Krylov directions
    assert B.maximum_bond_dimension() <= A.maximum_bond_dimension() <= 8
    assert sum(B.maximum_bond_dimension_per_set()) < sum(A.maximum_bond_dimension_per_set())
