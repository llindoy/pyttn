"""The host route of the cuda dense singular value decomposition, through the public API.

A cuda truncation sweep must give the same state, and the same residency traffic, with
``pyttn.set_host_svd`` on as with it off.  The tests that drive the opt-in
``pyttn._svd_selftest`` module, assert cost model placement or measure time live in
``tests/pyttn/local/test_host_svd_selftest_route.py``.
"""

import numpy as np
import pytest


def _max_bond(A):
    """The largest bond dimension anywhere in A."""
    best = [0]

    def rec(node, path):
        best[0] = max(best[0], int(A.at(path).hrank(False)))
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                rec(node.child(c), path + [c])

    rec(A.node(0), [])
    return best[0]


def _reference_mps(ttn, ntreeBuilder, dtype, dims=(4,) * 8, chi=32, seed=11):
    """One cpu reference state's topology, node paths and tensors.

    A.random() with the same seed on the cuda backend does not give the same state twice in
    a process, so the tensors of a cpu state are copied into every cuda state instead.
    """
    topo = ntreeBuilder.mps_tree(list(dims), chi)
    ref = ttn(topo, dtype=dtype)
    ref.set_seed(seed)
    ref.random()
    ref.normalise()

    def paths(node, path):
        out = [list(path)]
        if not node.is_leaf():
            for c in range(node.data().nmodes()):
                out.extend(paths(node.child(c), path + [c]))
        return out

    all_paths = paths(ref.node(0), [])
    return topo, all_paths, {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in all_paths}


def _cuda_copy(ttn, topo, all_paths, tensors, dtype):
    """A cuda state holding the reference tensors."""
    A = ttn(topo, dtype=dtype, backend="cuda")
    for p in all_paths:
        A.at(p).set_matrix(tensors[tuple(p)])
    return A


def _require_cuda_host_svd():
    pyttn = pytest.importorskip("pyttn")
    if "cuda" not in pyttn.available_backends():
        pytest.skip("cuda backend not available in this build")
    if not hasattr(pyttn, "set_host_svd"):
        pytest.skip("this build has no host svd route")
    return pyttn


def _force(pyttn, where):
    """Force the route on (every shape placed on the host) or off, and zero the counters."""
    if where == "on":
        pyttn.set_host_svd(True)
        pyttn.set_host_svd_costs(a_host=0.0, b_host=0.0, pcie_bandwidth=1.0e12, copy_latency=0.0)
    else:
        pyttn.set_host_svd(False)
    pyttn.reset_host_svd_statistics()


def test_host_route_does_not_move_node_residency():
    """The route borrows the host for the decomposition alone and moves no node tensor: the
    residency registry's own counters must read exactly the same after a truncating sweep
    with the route on as with it off."""
    pyttn = _require_cuda_host_svd()
    cuda = pytest.importorskip("pyttn.ttnpp.cuda")
    if not hasattr(cuda, "residency_stats"):
        pytest.skip("this build does not expose the residency registry counters")

    from pyttn import ntreeBuilder, ttn

    keys = ("bytes_host_to_device", "bytes_device_to_host", "n_syncs", "scratch_crossings")
    topo, all_paths, tensors = _reference_mps(ttn, ntreeBuilder, np.complex128)
    original = dict(pyttn.get_host_svd_costs())
    try:
        seen = {}
        for where in ("off", "on"):
            _force(pyttn, where)
            A = _cuda_copy(ttn, topo, all_paths, tensors, np.complex128)
            cuda.residency_reset_stats()
            A.truncate(1e-8, 0)
            seen[where] = {k: int(cuda.residency_stats()[k]) for k in keys}
            stats = pyttn.host_svd_statistics()
            assert (stats["host"] > 0) is (where == "on"), f"route {where} served {stats}"
        assert seen["on"] == seen["off"], f"the host route changed the residency traffic: {seen}"
    finally:
        pyttn.set_host_svd(original["enabled"])
        pyttn.set_host_svd_costs(**{k: v for k, v in original.items() if k != "enabled"})
        pyttn.reset_host_svd_statistics()
        cuda.residency_reset_stats()


@pytest.mark.parametrize("dtype", [np.complex128])
def test_ttn_truncation_sweep_agrees_with_the_route_off(dtype):
    """Truncate the same state twice, once with the route on and once with it off: the kept
    bond dimensions must be identical and the states must agree.  The comparison is on the
    overlap rather than on the tensors, the two routes fixing each gauge independently."""
    pyttn = _require_cuda_host_svd()

    from pyttn import matrix_element, ntreeBuilder, ttn

    topo, all_paths, tensors = _reference_mps(ttn, ntreeBuilder, dtype)

    original = dict(pyttn.get_host_svd_costs())
    try:
        states = {}
        for where in ("off", "on"):
            _force(pyttn, where)
            A = _cuda_copy(ttn, topo, all_paths, tensors, dtype)
            A.truncate(1e-8, 0)
            states[where] = A
            stats = pyttn.host_svd_statistics()
            assert (stats["host"] > 0) is (where == "on"), f"route {where} served {stats}"

        # ttn.norm() is only defined on an orthogonalised tree and the bond dimension walk
        # below leaves the tree looking non-orthogonalised, so the overlaps come first
        me = matrix_element(states["off"], states["on"], nbuffers=1)
        ov = abs(complex(me(states["off"], states["on"])))
        n_off = np.sqrt(abs(complex(matrix_element(states["off"], nbuffers=1)(states["off"], states["off"]))))
        n_on = np.sqrt(abs(complex(matrix_element(states["on"], nbuffers=1)(states["on"], states["on"]))))
        assert abs(n_on - n_off) < 1e-12 * n_off, f"norms differ: {n_on} vs {n_off}"
        assert abs(ov / (n_on * n_off) - 1.0) < 1e-12, f"states differ: |<off|on>| / |off||on| = {ov / (n_on * n_off):.15f}"

        chis = {where: _max_bond(A) for where, A in states.items()}
        assert chis["on"] == chis["off"], f"different bond dimensions kept: {chis}"
    finally:
        pyttn.set_host_svd(original["enabled"])
        pyttn.set_host_svd_costs(**{k: v for k, v in original.items() if k != "enabled"})
        pyttn.reset_host_svd_statistics()
