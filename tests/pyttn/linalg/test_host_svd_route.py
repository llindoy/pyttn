"""The host decomposition cost model of the cuda backend, through the public API.

The cost model (``pyttn.set_host_svd`` / ``pyttn.set_host_svd_costs``) only chooses the side a
node's decomposition step runs on.  A cuda truncation sweep must give the same state whichever
side it picks.  The tests that drive the opt-in ``pyttn._svd_selftest`` module, assert cost model
placement of individual decompositions or measure time live in
``tests/pyttn/local/test_host_svd_selftest_route.py``.
"""

import numpy as np
import pytest

pyttn = pytest.importorskip("pyttn")

pytestmark = [
    pytest.mark.skipif("cuda" not in pyttn.available_backends(), reason="cuda backend not available in this build"),
    pytest.mark.skipif(not hasattr(pyttn, "set_host_svd"), reason="this build has no host decomposition cost model"),
]


def _paths(node, path):
    """Every node path below node."""
    out = [list(path)]
    if not node.is_leaf():
        for c in range(node.data().nmodes()):
            out.extend(_paths(node.child(c), path + [c]))
    return out


def _max_bond(A, all_paths):
    """The largest bond dimension anywhere in A."""
    return max(int(A.at(p).hrank(False)) for p in all_paths)


def _reference_mps(dtype, dims=(4,) * 8, chi=32, seed=11):
    """One cpu reference state's topology, node paths and tensors.

    A.random() with the same seed on the cuda backend does not give the same state twice in
    a process, so the tensors of a cpu state are copied into every cuda state instead.
    """
    from pyttn import ntreeBuilder, ttn

    topo = ntreeBuilder.mps_tree(list(dims), chi)
    ref = ttn(topo, dtype=dtype)
    ref.set_seed(seed)
    ref.random()
    ref.normalise()

    all_paths = _paths(ref.node(0), [])
    return topo, all_paths, {tuple(p): np.array(ref.at(p).as_matrix(), copy=True) for p in all_paths}


def _cuda_copy(topo, all_paths, tensors, dtype):
    """A cuda state holding the reference tensors, with every node placed on the device."""
    from pyttn import ttn

    A = ttn(topo, dtype=dtype, backend="cuda")
    A.gpu_threshold = 0
    for p in all_paths:
        A.at(p).set_matrix(tensors[tuple(p)])
    return A


def _configure(where, original):
    """Make every decomposition run on the device, on the host, or wherever the shipped cost model puts it."""
    pyttn.set_host_svd_costs(original)
    if where == "device":
        pyttn.set_host_svd(False)
        pyttn.set_host_svd_costs(node_host_elements=0.0, node_host_qr_elements=0.0, host_svd_size=0.0)
    elif where == "host":
        pyttn.set_host_svd(True)
        pyttn.set_host_svd_costs(
            a_host=0.0, b_host=0.0, a_heevd_host=0.0, b_heevd_host=0.0,
            pcie_bandwidth=1.0e12, copy_latency=0.0, node_host_elements=0.0, node_host_qr_elements=0.0,
        )
    elif where == "model":
        pyttn.set_host_svd(True)
    else:
        raise ValueError(where)


@pytest.fixture
def original_costs():
    original = dict(pyttn.get_host_svd_costs())
    yield original
    pyttn.set_host_svd_costs(original)


def _overlap_and_norms(a, b):
    """|<a|b>|, |a| and |b|, from matrix elements (ttn.norm() needs an orthogonalised tree)."""
    from pyttn import matrix_element

    ov = abs(complex(matrix_element(a, b, nbuffers=1)(a, b)))
    na = np.sqrt(abs(complex(matrix_element(a, nbuffers=1)(a, a))))
    nb = np.sqrt(abs(complex(matrix_element(b, nbuffers=1)(b, b))))
    return ov, na, nb


@pytest.mark.parametrize("where", ["host", "model"])
@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
def test_truncation_sweep_matches_forced_device(where, dtype, original_costs):
    """Truncating with the decompositions on the host, or wherever the cost model puts them, must
    give the state a forced-device truncation gives: the same kept bond dimensions, norm and state.
    The comparison is on the overlap rather than on the tensors, each side fixing gauges independently."""
    topo, all_paths, tensors = _reference_mps(dtype)

    states = {}
    for w in ("device", where):
        _configure(w, original_costs)
        A = _cuda_copy(topo, all_paths, tensors, dtype)
        A.truncate(1e-8, 0)
        states[w] = A

    ov, n_dev, n_other = _overlap_and_norms(states["device"], states[where])
    assert abs(n_other - n_dev) < 1e-12 * n_dev, f"norms differ: {n_other} vs {n_dev}"
    assert abs(ov / (n_other * n_dev) - 1.0) < 1e-12, f"states differ: |<device|{where}>| / norms = {ov / (n_other * n_dev):.15f}"

    chis = {w: _max_bond(A, all_paths) for w, A in states.items()}
    assert chis[where] == chis["device"], f"different bond dimensions kept: {chis}"


def test_cost_model_selects_the_decomposition_side(original_costs):
    """A forced-device truncation leaves no node tensor valid on the host, while a forced-host one
    runs node decompositions on the host and so leaves node tensors there."""
    dtype = np.complex128
    topo, all_paths, tensors = _reference_mps(dtype)

    on_host = {}
    for where in ("device", "host"):
        _configure(where, original_costs)
        A = _cuda_copy(topo, all_paths, tensors, dtype)
        assert not any(A.at(p).is_valid_on("host") for p in all_paths), "set_matrix outside a scope should write on the device"
        A.truncate(1e-8, 0)
        on_host[where] = sum(bool(A.at(p).is_valid_on("host")) for p in all_paths)

    assert on_host["device"] == 0, f"{on_host['device']} node tensors moved to the host with every decomposition on the device"
    assert on_host["host"] > 0, "no node tensor reached the host with every decomposition placed on the host"
