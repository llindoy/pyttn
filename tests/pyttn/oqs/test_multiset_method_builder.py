import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition, OrthopolDiscretisation
from pyttn.oqs.method_builder import Method, MethodBuilder
from pyttn.oqs.method_builder.multiset import (
    MultisetHamiltonianBathMethodBuilder,
    MultisetHEOMMethodBuilder,
    MultisetPseudomodeMethodBuilder,
    MultisetLiouvilleUnitaryMethodBuilder,
)
from pyttn.oqs.model import OQSModel
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.ttns.topology import apply_fixed_bond_dimension
from pyttn.ttns.ttns.topology_tree import TopoTree

ALPHA, WC, S = 1.0, 5.0, 1
DELTA, EPS = 0.5, 0.3


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * np.power(w / WC, S) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _spin_boson_model(unitary_decomp=8, heom_decomp=None):
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(DELTA * b.op("sx", "spin") + EPS * b.op("sz", "spin")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "spin")).to_lCSOP()

    decomp = OrthopolDiscretisation(unitary_decomp, bath.find_wmin(8 * WC), 8 * WC)
    params = {
        "unitary": {"decomposition": decomp, "degree": 2, "chi0": 4, "chi": 8, "geom": "star"},
        "tedopa": {"decomposition": decomp, "degree": 1, "chi0": 4, "chi": 8},
    }
    if heom_decomp is not None:
        params["heom"] = {"decomposition": heom_decomp, "degree": 2, "chi0": 4, "chi": 8}
        params["pseudomode"] = {"decomposition": heom_decomp, "degree": 2, "chi0": 4, "chi": 8}
    model.add_bath(bath, A, tag="phonon", params=params)
    return model


# =============================================================================
# Dispatch registration
# =============================================================================


@pytest.mark.parametrize("method,expected", [
    ("unitary", MultisetHamiltonianBathMethodBuilder),
    ("tedopa", MultisetHamiltonianBathMethodBuilder),
    ("heom", MultisetHEOMMethodBuilder),
    ("pseudomode", MultisetPseudomodeMethodBuilder),
    ("liouville_unitary", MultisetLiouvilleUnitaryMethodBuilder),
])
def test_multiset_dispatch_registers_expected_class(method, expected):
    model = _spin_boson_model(heom_decomp=ESPRITDecomposition(K=2, tmax=1.6, Nt=17))
    builder = MethodBuilder(model, method, multiset=True)
    assert isinstance(builder, expected)
    assert builder.is_multiset is True


def test_plain_dispatch_unaffected_by_multiset_flag():
    model = _spin_boson_model()
    plain = MethodBuilder(model, "unitary")
    assert plain.is_multiset is False
    assert not isinstance(plain, MultisetHamiltonianBathMethodBuilder)


# =============================================================================
# apply_fixed_bond_dimension
# =============================================================================


def test_apply_fixed_bond_dimension_sets_internal_nodes_and_leaves():
    sysinfo = SystemInfo()
    sysinfo["a"] = tls_mode()
    sysinfo["b"] = tls_mode()
    sysinfo["c"] = tls_mode()

    tree = pyttn.ntreeBuilder.mlmctdh_tree([2, 2, 2], 2, 1)
    topo = TopoTree(tree, ["a", "b", "c"])
    apply_fixed_bond_dimension(topo, sysinfo, chi=6)

    for node in topo.tree.dfs():
        if not node.is_leaf():
            assert node.value <= 6
    leaf_paths = topo.leaf_paths()
    path_to_label = {tuple(p): lx for lx, p in leaf_paths.items()}
    for node in topo.tree.dfs():
        if node.is_leaf():
            label = path_to_label[tuple(node.index())]
            assert node.value == sysinfo.local_dim(label)


# =============================================================================
# Structural checks across all 4 families
# =============================================================================


@pytest.mark.parametrize("method", ["unitary", "tedopa", "heom", "pseudomode", "liouville_unitary"])
def test_multiset_build_excludes_system_by_default(method):
    model = _spin_boson_model(heom_decomp=ESPRITDecomposition(K=2, tmax=1.6, Nt=17))
    result = MethodBuilder(model, method, multiset=True).build(chi=8)

    assert result.nset is not None and result.nset >= 2
    assert result.set_mode_info is not None
    assert "spin" not in result.topology.leaf_order()
    assert "spin" not in result.system_info.composite_labels()
    assert result.generator.nmodes() == len(result.site_map)
    # multiset builds have no adaptive expansion - topology/capacity are the same tree
    assert result.topology.leaf_order() == result.capacity.leaf_order()


@pytest.mark.parametrize("method", ["unitary", "tedopa"])
def test_multiset_hilbert_methods_have_no_trace_state(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method, multiset=True).build(chi=8)
    assert result.trace_state is None


@pytest.mark.parametrize("method", ["heom", "pseudomode"])
def test_multiset_liouville_methods_build_trace_state(method):
    model = _spin_boson_model(heom_decomp=ESPRITDecomposition(K=2, tmax=1.6, Nt=17))
    result = MethodBuilder(model, method, multiset=True).build(chi=8)
    assert result.trace_state is not None


def test_multiset_liouville_unitary_builds_trace_state():
    model = _spin_boson_model()
    result = MethodBuilder(model, "liouville_unitary", multiset=True).build(chi=8)
    assert result.trace_state is not None


# =============================================================================
# Full matrix_element dynamics equivalence (Hilbert-space case - no trace-state pairing needed)
# =============================================================================


def _prime_and_evaluate(mel, A, h, nset):
    for i in range(nset):
        mel(A.slice(i))
    return mel(h, A)


def test_unitary_multiset_matches_plain_energy():
    model = _spin_boson_model()

    plain = MethodBuilder(model, "unitary").build()
    A_full = pyttn.ttn(plain.topology.tree, plain.capacity.tree, dtype=np.complex128)
    occ = [0] * plain.system_modes.nmodes()
    occ[plain.site_map["spin"]] = 1
    A_full.set_state(occ)
    h_full = pyttn.sop_operator(plain.generator, A_full, plain.system_modes)
    e_full = pyttn.matrix_element(A_full)(h_full, A_full)

    ms = MethodBuilder(model, "unitary", multiset=True).build(chi=8)
    A_ms = pyttn.ms_ttn(ms.nset, ms.topology.tree, dtype=np.complex128)
    occ_rem = [0] * ms.system_modes.nmodes()
    A_ms.set_state(1, occ_rem)
    h_ms = pyttn.multiset_sop_operator(ms.generator, A_ms, ms.system_modes)
    mel_ms = pyttn.matrix_element(A_ms)
    e_ms = _prime_and_evaluate(mel_ms, A_ms, h_ms, ms.nset)

    assert np.real(e_ms) == pytest.approx(np.real(e_full), abs=1e-8)
    assert np.imag(e_ms) == pytest.approx(np.imag(e_full), abs=1e-8)


# =============================================================================
# set_mode override
# =============================================================================


def _two_spin_model():
    sysinfo = SystemInfo()
    sysinfo["spinA"] = tls_mode()
    sysinfo["spinB"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(0.5 * b.op("sx", "spinA") + 0.3 * b.op("sx", "spinB") + 0.2 * b.op("sz", "spinA") * b.op("sz", "spinB")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "spinA")).to_lCSOP()
    decomp = OrthopolDiscretisation(6, bath.find_wmin(8 * WC), 8 * WC)
    model.add_bath(bath, A, tag="phonon", params={"unitary": {"decomposition": decomp, "degree": 2, "chi0": 4, "chi": 8, "geom": "star"}})
    return model


def test_set_mode_default_groups_whole_system():
    model = _two_spin_model()
    result = MethodBuilder(model, "unitary", multiset=True).build(chi=8)
    assert result.nset == 4
    assert "spinA" not in result.topology.leaf_order()
    assert "spinB" not in result.topology.leaf_order()


@pytest.mark.parametrize("set_mode", ["spinA", 0])
def test_set_mode_override_promotes_single_mode(set_mode):
    model = _two_spin_model()
    result = MethodBuilder(model, "unitary", multiset=True).build(chi=8, set_mode=set_mode)
    assert result.nset == 2
    assert result.set_mode_info[0] == "spinA"
    assert "spinB" in result.topology.leaf_order()
    assert "spinA" not in result.topology.leaf_order()
