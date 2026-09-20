import os
os.environ["OMP_NUM_THREADS"] = "1"

import random

import numpy as np
import pytest

from pyttn import (
    SOP,
    coeff,
    dmrg,
    matrix_element,
    ntree,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    tls_mode,
    ttn,
)

# Regression tests for the freeze_saturated_nodes functionality: nodes whose bond dimension
# fully saturates the true Hilbert-space
# dimension they can carry (either the subtree they root - bottom-up - or everything
# outside that subtree - top-down/complement-saturation) are treated as fixed, gauge-only
# basis transforms and skipped during sweeps.  This is an exact optimisation, not an
# approximation: every test below checks that enabling it (the default) gives the same
# result as disabling it, on the same initial state, rather than checking against a
# hardcoded physical answer - that is the property that must never regress.


def _tfim_sop(N, J=1.0, h=1.0):
    """A static transverse-field Ising model Hamiltonian."""
    H = SOP(N)
    for i in range(N):
        H += -1.0 * h * sOP("sx", i)
    for i in range(N - 1):
        H += -1.0 * J * sOP("sz", i) * sOP("sz", i + 1)
    return H


def _tfim_sop_time_dependent(N, J=1.0, h0=1.0, omega=1.0):
    """A transverse-field Ising model Hamiltonian with a sinusoidally varying transverse
    field, h(t) = -h0 * cos(omega * t)."""
    H = SOP(N)
    for i in range(N):
        H += coeff(lambda t, h0=h0, omega=omega: -h0 * np.cos(omega * t)) * sOP(
            "sx", i
        )
    for i in range(N - 1):
        H += -1.0 * J * sOP("sz", i) * sOP("sz", i + 1)
    return H


def _random_mps(N, chi0, chi, seed):
    dims = [2] * N
    topo = ntreeBuilder.mps_tree(dims, chi0)
    capacity = ntreeBuilder.mps_tree(dims, chi)
    A = ttn(topo, capacity, dtype=np.complex128)
    A.set_seed(seed)
    A.random()
    return A


@pytest.mark.parametrize("N", [12, 16])
def test_dmrg_freeze_matches_unfrozen_static(N):
    """With a fixed bond dimension (no subspace expansion, so some nodes - including the
    root itself, via the top-down/complement-saturation criterion - are structurally
    saturated from construction), DMRG must converge to the same energy whether frozen
    nodes are skipped or not."""
    seed = 12345
    chi = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        A = _random_mps(N, chi, chi, seed)
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(A, h_op, krylov_dim=12)
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(15):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def test_dmrg_freeze_matches_unfrozen_adaptive():
    """As above, but with subspace expansion enabled so bond dimensions actively grow -
    exercises the top-down freeze criterion cascading mid-sweep (a node newly saturating
    partway through a run) and the mean-field refresh that must accompany each such
    transition."""
    N = 16
    seed = 999
    chi0 = 4
    chi = 16
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        A = _random_mps(N, chi0, chi, seed)
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(
            A,
            h_op,
            krylov_dim=12,
            expansion="subspace",
            subspace_krylov_dim=12,
            subspace_neigs=6,
        )
        sweep.spawning_threshold = 1e-6
        sweep.minimum_unoccupied = 0
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(10):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def _mps_with_binary_clusters(n_backbone, chi_backbone, chi_cluster):
    """Build a topology that looks like an MPS backbone, but with a small balanced
    binary-tree cluster of 4 physical modes (rather than a single mode) attached at
    each backbone position, via ntreeBuilder.mlmctdh_subtree.  Since each cluster's own
    true Hilbert-space dimension (4 leaves of local dimension 2, i.e. 16, split across
    two 2-leaf sub-branches of true_dim 4 each) is reached by chi_cluster=8 already at
    the 2-leaf sub-branch level, every cluster branch at every backbone position
    bottom-up freezes unconditionally, regardless of where that backbone position sits
    in the (separate) top-down/bottom-up cascade running along the backbone itself."""
    topo = ntree()
    topo.insert(1)
    node = topo.root()
    for i in range(n_backbone):
        ntreeBuilder.mlmctdh_subtree(node, [2, 2, 2, 2], 2, chi_cluster)
        if i < n_backbone - 1:
            node.insert(chi_backbone)
            node = node.back()
    return topo


def test_dmrg_freeze_matches_unfrozen_binary_clusters_on_mps_backbone():
    """A more structurally complex topology than a plain MPS or a single balanced tree:
    an MPS-like backbone with a small binary-tree cluster of 4 modes attached at each
    site (rather than a single mode).  Every cluster branch bottom-up freezes
    unconditionally (confirmed via node.is_frozen()), while the backbone itself
    separately cascades top-down from the root and (for a long enough backbone)
    bottom-up from the tail, leaving a genuinely active middle region - exercising both
    freeze criteria simultaneously on a topology with more than one child hanging off
    each frozen/active node, not just the single-child-per-level shape of a plain MPS."""
    N_BACKBONE = 5
    N = N_BACKBONE * 4
    seed = 11
    chi_backbone = 16
    chi_cluster = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        topo = _mps_with_binary_clusters(N_BACKBONE, chi_backbone, chi_cluster)
        capacity = _mps_with_binary_clusters(N_BACKBONE, chi_backbone, chi_cluster)
        A = ttn(topo, capacity, dtype=np.complex128)
        A.set_seed(seed)
        A.random()
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(A, h_op, krylov_dim=12)
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(15):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def test_tdvp_freeze_matches_unfrozen_binary_clusters_on_mps_backbone():
    """TDVP counterpart of test_dmrg_freeze_matches_unfrozen_binary_clusters_on_mps_backbone -
    confirms the observable trajectory is unaffected by freeze_saturated_nodes on the
    same binary-tree-clusters-on-a-backbone topology."""
    N_BACKBONE = 5
    N = N_BACKBONE * 4
    seed = 11
    chi_backbone = 16
    chi_cluster = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    Sz0 = SOP(N)
    Sz0 += sOP("sz", 0)

    def run(freeze):
        topo = _mps_with_binary_clusters(N_BACKBONE, chi_backbone, chi_cluster)
        capacity = _mps_with_binary_clusters(N_BACKBONE, chi_backbone, chi_cluster)
        A = ttn(topo, capacity, dtype=np.complex128)
        A.set_seed(seed)
        A.random()
        h_op = sop_operator(H, A, sysinf)
        sz0_op = sop_operator(Sz0, A, sysinf)
        sweep = tdvp(A, h_op, krylov_dim=12)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        traj = []
        for _ in range(10):
            sweep.step(A, h_op)
            traj.append(np.real(mel(sz0_op, A)))
        return traj

    traj_frozen = run(True)
    traj_unfrozen = run(False)
    assert traj_frozen == pytest.approx(traj_unfrozen, abs=1e-8)


def test_dmrg_freeze_matches_unfrozen_both_ends_of_mps():
    """A large-chi, uniform-dim-2 MPS where BOTH ends of the chain freeze: the end near
    the root via the top-down/complement-saturation criterion (root has two small leaf
    children plus the backbone continuation, so the bond into the backbone is capped by
    the small complement dimension on the leaf side long before the backbone's own huge
    subtree could saturate it), and the far end of the chain via the original bottom-up
    criterion (the remaining subtree shrinks below chi as the tail is approached) -
    leaving only a genuinely active middle region.  Confirms freeze_saturated_nodes does
    not corrupt DMRG when both freeze mechanisms are active simultaneously, cascading in
    from both directions of the same chain."""
    N = 20
    seed = 7
    chi = 32
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        dims = [2] * N
        topo = ntreeBuilder.mps_tree(dims, chi)
        A = ttn(topo, dtype=np.complex128)
        A.set_seed(seed)
        A.random()
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(A, h_op, krylov_dim=12)
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(15):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def test_dmrg_freeze_matches_unfrozen_balanced_tree():
    """Same exactness check on a balanced (non-MPS) tree topology, confirming the
    top-down criterion is not specific to the MPS/chain shape."""
    N = 16
    seed = 42
    chi0 = 4
    chi = 16
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        dims = [2] * N
        topo = ntreeBuilder.mlmctdh_tree(dims, 2, chi0)
        capacity = ntreeBuilder.mlmctdh_tree(dims, 2, chi)
        A = ttn(topo, capacity, dtype=np.complex128)
        A.set_seed(seed)
        A.random()
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(
            A,
            h_op,
            krylov_dim=12,
            expansion="subspace",
            subspace_krylov_dim=12,
            subspace_neigs=6,
        )
        sweep.spawning_threshold = 1e-6
        sweep.minimum_unoccupied = 0
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(10):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def _balanced_degree3_rerooted(N, chi0, chi, reroot_seed):
    """Build a balanced degree-3 ntree (both a chi0-capacity "topo" and a chi-capacity
    "capacity" tree sharing the same structure), then re-root it at a random internal
    (non-leaf) node - reversing the parent/child orientation along the path from the
    tree's original root down to that node, via the new ntreeNode.reroot() method.

    Restricting the candidate to internal nodes (as opposed to the true, childless
    physical-mode leaves) guarantees the set of physical leaves - and hence the number
    of modes N - is preserved by the reroot: an internal node always keeps whatever
    children it already had in addition to gaining the reversed edge, so nothing that
    used to be a leaf stops being one, and nothing that used to hold a physical mode
    loses it."""
    dims = [2] * N
    topo = ntreeBuilder.mlmctdh_tree(dims, 3, chi0)
    capacity = ntreeBuilder.mlmctdh_tree(dims, 3, chi)

    paths = []

    def walk(node, path):
        if len(path) > 0 and node.size() > 0:
            paths.append(list(path))
        for i in range(node.size()):
            walk(node[i], path + [i])

    walk(topo.root(), [])

    rng = random.Random(reroot_seed)
    chosen = rng.choice(paths)

    topo.at(chosen).reroot()
    capacity.at(chosen).reroot()
    return topo, capacity


def test_dmrg_freeze_matches_unfrozen_random_reroot():
    """The freeze criteria (and everything that depends on where the orthogonality
    centre/root actually sits, e.g. matrix_element's accumulation point) must not
    silently assume the ntree's structural root is the one originally produced by the
    tree builder - re-rooting the tree at an arbitrary internal node beforehand must
    give the same exactness guarantee as any other topology."""
    N = 27
    seed = 55
    chi0 = 4
    chi = 16
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def run(freeze):
        topo, capacity = _balanced_degree3_rerooted(N, chi0, chi, reroot_seed=4242)
        A = ttn(topo, capacity, dtype=np.complex128)
        A.set_seed(seed)
        A.random()
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(
            A,
            h_op,
            krylov_dim=12,
            expansion="subspace",
            subspace_krylov_dim=12,
            subspace_neigs=6,
        )
        sweep.spawning_threshold = 1e-6
        sweep.minimum_unoccupied = 0
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(10):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def test_dmrg_freeze_matches_unfrozen_single_active_node():
    """The design guarantees at least one node stays genuinely active (see the
    complement-saturation freezing plan): the top-down cascade from the root and the
    bottom-up cascade from the tail of the chain must never both consume the single
    remaining boundary node.  This pushes that invariant to its tightest possible case -
    an MPS short enough, relative to chi, that both cascades meet and leave *exactly*
    one node active - and confirms DMRG still gives the same result whether freezing is
    enabled or not.  N=7, chi=8 is confirmed (via node.is_frozen()) to leave precisely
    one node unfrozen: everything else, including the root, is frozen from
    construction."""
    N = 7
    seed = 999
    chi = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    def num_active(A):
        count = 0

        def walk(node):
            nonlocal count
            if not node.is_frozen():
                count += 1
            for i in range(len(node)):
                walk(node[i])

        walk(A.node(0))
        return count

    def run(freeze):
        A = _random_mps(N, chi, chi, seed)
        assert num_active(A) == 1
        h_op = sop_operator(H, A, sysinf)
        sweep = dmrg(A, h_op, krylov_dim=12)
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        for _ in range(15):
            sweep.step(A, h_op)
        return np.real(mel(h_op, A)) / N

    e_frozen = run(True)
    e_unfrozen = run(False)
    assert e_frozen == pytest.approx(e_unfrozen, abs=1e-8)


def test_tdvp_freeze_matches_unfrozen_static():
    """freeze_saturated_nodes must not affect TDVP real-time dynamics: with a fixed bond
    dimension, the observable trajectory should be identical whether frozen nodes are
    skipped or not."""
    N = 12
    seed = 999
    chi = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)

    Sz0 = SOP(N)
    Sz0 += sOP("sz", 0)

    def run(freeze):
        A = _random_mps(N, chi, chi, seed)
        h_op = sop_operator(H, A, sysinf)
        sz0_op = sop_operator(Sz0, A, sysinf)
        sweep = tdvp(A, h_op, krylov_dim=12)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        traj = []
        for _ in range(10):
            sweep.step(A, h_op)
            traj.append(np.real(mel(sz0_op, A)))
        return traj

    traj_frozen = run(True)
    traj_unfrozen = run(False)
    assert traj_frozen == pytest.approx(traj_unfrozen, abs=1e-8)


def test_tdvp_freeze_matches_unfrozen_time_dependent_hamiltonian():
    """As above, but with a genuinely time-dependent Hamiltonian (a sinusoidally varying
    transverse field) - exercises the MF/SPF refresh path for frozen and parent-bond-frozen
    nodes (refresh_frozen_environment), which runs unconditionally inside prepare_environment()
    now (not just for a time-dependent Hamiltonian - see the fresh-engine-construction bugfix),
    but is specifically necessary here regardless, since a time-dependent term can change a
    frozen node's contribution mid-run even though prepare_environment() isn't re-triggered
    every single step.

    Uses chi=8 (rather than the smaller chi used elsewhere in this file) specifically
    because it produces a multi-level freeze cascade (root, then its child, then its
    grandchild all saturate), exercising refresh_frozen_environment's need to refresh MF
    along the *entire* frozen chain each time the Hamiltonian changes - not just the
    final hop into the active boundary node."""
    N = 12
    seed = 999
    chi = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop_time_dependent(N)

    Sz0 = SOP(N)
    Sz0 += sOP("sz", 0)

    def run(freeze):
        A = _random_mps(N, chi, chi, seed)
        h_op = sop_operator(H, A, sysinf)
        sz0_op = sop_operator(Sz0, A, sysinf)
        sweep = tdvp(A, h_op, krylov_dim=12)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j
        sweep.freeze_saturated_nodes = freeze
        mel = matrix_element(A, nbuffers=1)
        traj = []
        for _ in range(20):
            sweep.step(A, h_op)
            traj.append(np.real(mel(sz0_op, A)))
        return traj

    traj_frozen = run(True)
    traj_unfrozen = run(False)
    assert traj_frozen == pytest.approx(traj_unfrozen, abs=1e-8)


def test_freeze_saturated_nodes_defaults():
    """freeze_saturated_nodes must default to its documented value (enabled). The previous
    always_refresh_frozen_environment debug override was removed - refresh_frozen_environment()
    is now called unconditionally inside prepare_environment() (see the frozen-node
    fresh-engine-construction bugfix), since it's the only thing that can correctly repopulate an
    already-frozen spine's MF/SPF from a ttn's real current tensor content - not just something
    needed for a time-dependent Hamiltonian - so there is no longer a toggle for it."""
    N = 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = tls_mode()
    H = _tfim_sop(N)
    A = _random_mps(N, 4, 4, seed=1)
    h_op = sop_operator(H, A, sysinf)
    sweep = dmrg(A, h_op, krylov_dim=8)
    assert sweep.freeze_saturated_nodes is True


def test_orthogonalise_leaves_the_gauge_centre_where_it_records_it():
    """A tree whose top-down frozen region holds the root must still come out of orthogonalise(True) normalised."""
    A = ttn(ntreeBuilder.mps_tree([2] * 6, 4), dtype=np.complex128)
    A.set_state([0] * 6)
    assert A.node(0).is_frozen()
    A.orthogonalise(True)
    assert abs(A.norm() - 1.0) < 1e-12
