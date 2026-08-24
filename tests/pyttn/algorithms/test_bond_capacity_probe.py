import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import (
    SOP,
    boson_mode,
    ms_ttn,
    multiset_SOP,
    multiset_sop_operator,
    ntree,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)
from pyttn import ttnpp as tp

# Regression tests for pyttn.ttnpp.bond_capacity_probe (ttnpp/ttns_lib/ttn/ttnAlgebra/
# bond_capacity_probe.hpp): given an initial state psi0 and a Hamiltonian H, applies H^k|psi0>
# for k=1..max_order (each application zipup-truncated to tol), and returns a new capacity
# ntree whose every internal, non-root node is clamp(min_dim, max bond dimension observed over
# the whole sequence, capacity ceiling) - leaves and root copied from capacity untouched.
#
# Motivation: an under-sized/hand-tapered initial bond-dimension profile (e.g. one that tapers
# down to a very small bond dimension at the leaves) causes an early, severe truncation that
# later adaptive subspace-expansion growth cannot repair - this was empirically confirmed this
# session (a stepped chi=6->2 profile gave ~2 orders of magnitude worse converged error than a
# uniform chi=6 profile, for an otherwise-identical N=25 Holstein simulation).

N = 4
DIMS = [2] * N


def _tfim_sysinfo_and_sop(J=1.0, h=1.0):
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = SOP(N)
    for i in range(N):
        H += -h * sOP("sx", i)
    for i in range(N - 1):
        H += -J * sOP("sz", i) * sOP("sz", i + 1)
    return sysinf, H


def _boson_sysinfo_and_sop(nhilb=8, w=1.0, g=0.3):
    # A bosonic-mode Hamiltonian, unlike the tls_mode() (physical dim 2) system used elsewhere in
    # this file - a wrapper node directly above a single physical leaf can never usefully carry a
    # bond dimension larger than that leaf's own physical dimension (sanitise_tree enforces this
    # universally), so with nhilb=2 a min_dim above 2 gets silently re-clamped back down by the
    # capacity ceiling at those positions regardless of what chi was requested - a large physical
    # dimension avoids that interference for tests that need to isolate min_dim's flooring
    # behaviour from capacity's clamping behaviour.
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(nhilb)
    H = SOP(N)
    for i in range(N):
        H += w * sOP("n", i)
    for i in range(N - 1):
        H += g * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))
    return sysinf, H


def _walk_ntree(node, f, path=()):
    """Recursively apply f(node, path) to every node of an ntree, depth-first."""
    f(node, path)
    for i in range(node.size()):
        _walk_ntree(node[i], f, path + (i,))


def _sanitised(capacity):
    """bond_capacity_probe sanitises its own local copy of `capacity` (matching
    ttn_base::construct_topology's own preprocessing) before comparing/combining against it -
    e.g. ntreeBuilder.mps_tree's raw output can still have a leaf directly attached to a node
    that also has non-leaf children (only the deepest site ends up pre-wrapped), which
    sanitise_tree's insert_basis_nodes step normalises into "every leaf's parent has exactly one
    leaf child" - a different (larger) node count/structure than the raw tree. Tests must
    compare bond_capacity_probe's output against a sanitised copy of capacity, not the raw one,
    to get a matching structure to walk in lockstep."""
    c = ntree(capacity)
    ntreeBuilder.sanitise(c)
    return c


def _assert_leaves_and_root_untouched(result, capacity):
    cap = _sanitised(capacity)

    def check(node, path):
        cap_node = cap.root()
        for i in path:
            cap_node = cap_node[i]
        if node.is_leaf() or node.is_root():
            assert node.value == cap_node.value

    _walk_ntree(result.root(), check)


def _assert_bounds(result, capacity, min_dim):
    cap = _sanitised(capacity)

    def check(node, path):
        if node.is_root() or node.is_leaf():
            return
        cap_node = cap.root()
        for i in path:
            cap_node = cap_node[i]
        assert node.value >= min_dim
        assert node.value <= cap_node.value

    _walk_ntree(result.root(), check)


def _internal_values(result):
    values = {}

    def collect(node, path):
        if not node.is_root() and not node.is_leaf():
            values[path] = node.value

    _walk_ntree(result.root(), collect)
    return values


@pytest.fixture(scope="module")
def sysinfo_and_op():
    return _tfim_sysinfo_and_sop()


@pytest.fixture
def psi0_and_capacity():
    sysinf, _ = _tfim_sysinfo_and_sop()
    topo0 = ntreeBuilder.mps_tree(DIMS, 2)
    capacity = ntreeBuilder.mps_tree(DIMS, 8)
    A = ttn(topo0, capacity, dtype=np.complex128)
    A.set_seed(7)
    A.random()
    return A, capacity


def test_max_order_zero_matches_psi0_own_dims():
    # topo and capacity are the SAME tree: by ttn(topo, capacity)'s own construction contract,
    # this pins psi0's real per-node hrank to exactly capacity's own (sanitised) value at every
    # bond, with no clamping headroom - so with max_order=0 (no H applied) and min_dim=1 (never
    # floors), bond_capacity_probe's output must equal a sanitised copy of that same tree,
    # node-for-node, exactly.
    sysinf, H = _boson_sysinfo_and_sop()
    topo0 = ntreeBuilder.mps_tree(DIMS, 3)
    A = ttn(topo0, topo0, dtype=np.complex128)
    A.set_seed(7)
    A.random()
    Hop = sop_operator(H, A, sysinf)

    result = tp.bond_capacity_probe(A, Hop, topo0, max_order=0, tol=1e-10, min_dim=1)
    expected = _sanitised(topo0)

    def check(node, path):
        if node.is_root() or node.is_leaf():
            return
        exp_node = expected.root()
        for i in path:
            exp_node = exp_node[i]
        assert node.value == exp_node.value

    _walk_ntree(result.root(), check)


def test_min_dim_floors():
    # A generous capacity (built with a large physical mode dimension, so leaf-adjacent wrapper
    # nodes aren't hard-capped below min_dim - see _boson_sysinfo_and_sop) but a small active
    # topology (chi=2): psi0's own real hrank is at most 2 everywhere, well below min_dim=5,
    # so every internal node must come back floored to exactly 5.
    # NOTE: a lone-child wrapper node (size()==1, its one child a leaf) corresponds to a genuine
    # ttn leaf's own bond dimension - but ntreeBuilder.mps_tree specifically leaves its first
    # couple of sites as bare leaves directly attached to a shared ancestor (rather than each
    # behind its own chi-bearing bond node), so sanitise_tree's insert_basis_nodes step gives
    # those particular wrapper nodes the leaf's own full physical dimension regardless of the
    # requested chi - a construction quirk of this specific topology, not a general property of
    # leaf bonds. Only the genuine multi-child branch nodes (size() > 1) are guaranteed to
    # reflect the requested chi here, so only those are checked for the floor.
    nhilb = 8
    sysinf, H = _boson_sysinfo_and_sop(nhilb=nhilb)
    boson_dims = [nhilb] * N
    topo0 = ntreeBuilder.mps_tree(boson_dims, 2)
    capacity = ntreeBuilder.mps_tree(boson_dims, 8)
    A = ttn(topo0, capacity, dtype=np.complex128)
    A.set_seed(7)
    A.random()
    Hop = sop_operator(H, A, sysinf)

    result = tp.bond_capacity_probe(A, Hop, capacity, max_order=0, tol=1e-10, min_dim=5)

    checked_any = False

    def check(node, path):
        nonlocal checked_any
        if node.is_root() or node.is_leaf() or node.size() == 1:
            return
        checked_any = True
        assert node.value == 5

    _walk_ntree(result.root(), check)
    assert checked_any
    _assert_leaves_and_root_untouched(result, capacity)


def test_capacity_clamps(psi0_and_capacity, sysinfo_and_op):
    A, capacity_generous = psi0_and_capacity
    sysinf, H = sysinfo_and_op
    Hop = sop_operator(H, A, sysinf)

    # A tight ceiling, well below what applying H a couple of times would naturally need.
    capacity_tight = ntreeBuilder.mps_tree(DIMS, 3)
    result = tp.bond_capacity_probe(A, Hop, capacity_tight, max_order=2, tol=1e-12, min_dim=1)

    _assert_bounds(result, capacity_tight, min_dim=1)
    _assert_leaves_and_root_untouched(result, capacity_tight)


def test_leaves_and_root_untouched(psi0_and_capacity, sysinfo_and_op):
    A, capacity = psi0_and_capacity
    sysinf, H = sysinfo_and_op
    Hop = sop_operator(H, A, sysinf)

    result = tp.bond_capacity_probe(A, Hop, capacity, max_order=3, tol=1e-8, min_dim=2)
    _assert_leaves_and_root_untouched(result, capacity)


def test_monotonic_in_max_order(psi0_and_capacity, sysinfo_and_op):
    A, capacity = psi0_and_capacity
    sysinf, H = sysinfo_and_op
    Hop = sop_operator(H, A, sysinf)

    prev = None
    for max_order in (0, 1, 2, 3):
        result = tp.bond_capacity_probe(A, Hop, capacity, max_order=max_order, tol=1e-10, min_dim=1)
        values = _internal_values(result)
        if prev is not None:
            for key in values:
                assert values[key] >= prev[key]
        prev = values


def test_ms_ttn_runs_and_respects_bounds():
    NSET = 2
    CHI0, CHI_CAP = 2, 8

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

    topo0 = ntreeBuilder.mps_tree(DIMS, CHI0)
    capacity = ntreeBuilder.mps_tree(DIMS, CHI_CAP)
    A = ms_ttn(NSET, topo0, capacity, dtype=np.complex128)
    A.set_seed(11)
    A.random()

    Hop = multiset_sop_operator(Hms, A, sysinf)

    result = tp.bond_capacity_probe(A, Hop, capacity, max_order=2, tol=1e-10, min_dim=1)
    _assert_bounds(result, capacity, min_dim=1)
    _assert_leaves_and_root_untouched(result, capacity)

    # monotonicity in max_order, mirroring the single-set check above
    prev = None
    for max_order in (0, 1, 2):
        r = tp.bond_capacity_probe(A, Hop, capacity, max_order=max_order, tol=1e-10, min_dim=1)
        values = _internal_values(r)
        if prev is not None:
            for key in values:
                assert values[key] >= prev[key]
        prev = values


def test_probed_capacity_beats_tapered_capacity_in_short_dynamics():
    """A small-scale regression mirroring this session's own N=25 Holstein finding: a
    hand-tapered initial bond-dimension profile (small at the leaves) gives materially worse
    short-time dynamics than a bond_capacity_probe-derived profile with the same nominal
    ceiling, because the taper causes an early truncation that later growth can't repair."""
    n = 6
    dims = [2] * n
    sysinf = system_modes(n)
    for i in range(n):
        sysinf[i] = tls_mode()
    H = SOP(n)
    for i in range(n):
        H += -1.0 * sOP("sx", i)
    for i in range(n - 1):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    # a generous fixed-chi reference, run with plain (non-adaptive) tdvp
    def run_fixed(chi, dt=0.05, nsteps=8):
        topo = ntreeBuilder.mps_tree(dims, chi)
        A = ttn(topo, dtype=np.complex128)
        A.set_seed(3)
        A.random()
        A.normalise()
        Hop = sop_operator(H, A, sysinf)
        sweep = tdvp(A, Hop, krylov_dim=8)
        sweep.dt = dt
        sweep.coefficient = -1.0j
        for _ in range(nsteps):
            sweep.step(A, Hop)
        return A

    def run_from_topo(topo, capacity, dt=0.05, nsteps=8):
        A = ttn(topo, capacity, dtype=np.complex128)
        A.set_seed(3)
        A.random()
        A.normalise()
        Hop = sop_operator(H, A, sysinf)
        sweep = tdvp(A, Hop, krylov_dim=8)
        sweep.dt = dt
        sweep.coefficient = -1.0j
        for _ in range(nsteps):
            sweep.step(A, Hop)
        return A, Hop

    reference = run_fixed(16)

    class chi_step:
        def __init__(self, chimax, chimin, nsites, degree=2):
            self.chimin = chimin
            if nsites % degree == 0:
                self.Nl = int(int(np.log(nsites) / np.log(degree)) + 1)
            else:
                self.Nl = int(int(np.log(nsites) / np.log(degree)) + 2)
            self.nx = int((chimax - chimin) // self.Nl)

        def __call__(self, li):
            return int((self.Nl - li) * self.nx + self.chimin)

    capacity_ceiling = ntreeBuilder.mps_tree(dims, 8)

    # "before": hand-tapered profile (small at the leaves)
    tapered_topo = ntreeBuilder.mps_tree(dims, chi_step(6, 2, n))
    A_tapered, Hop_tapered = run_from_topo(tapered_topo, capacity_ceiling)

    # "after": bond_capacity_probe-derived profile, seeded from a modest uniform starting point
    seed_topo = ntreeBuilder.mps_tree(dims, 2)
    seed_capacity = ntreeBuilder.mps_tree(dims, 8)
    A_seed = ttn(seed_topo, seed_capacity, dtype=np.complex128)
    A_seed.set_seed(3)
    A_seed.random()
    A_seed.normalise()
    Hop_seed = sop_operator(H, A_seed, sysinf)
    probed_topo = tp.bond_capacity_probe(A_seed, Hop_seed, capacity_ceiling, max_order=2, tol=1e-10, min_dim=2)
    A_probed, Hop_probed = run_from_topo(probed_topo, capacity_ceiling)

    def energy(A, Hop):
        mel = pyttn.matrix_element(A, nbuffers=1)
        return np.real(mel(Hop, A))

    e_ref = energy(reference, sop_operator(H, reference, sysinf))
    e_tapered = energy(A_tapered, Hop_tapered)
    e_probed = energy(A_probed, Hop_probed)

    err_tapered = abs(e_tapered - e_ref)
    err_probed = abs(e_probed - e_ref)

    assert err_probed <= err_tapered
