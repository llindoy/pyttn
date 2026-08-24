import copy
import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import matrix_element, ntree, ntreeBuilder, site_operator, sOP, SOP, sop_operator, system_modes, tdvp, tls_mode, ttndo_trace, ttnpp
from pyttn.ttns.ttns.topology_tree import TopoTree
from pyttn.ttns.ttns.view import TTNDOView, TTNView


def _chain_view(dims=(2, 2, 2), chi=4, labels=None):
    labels = labels or [f"s{i}" for i in range(len(dims))]
    topology = TopoTree(ntreeBuilder.mps_tree(list(dims), chi), labels)
    return TTNView.construct(topology, dtype=np.complex128)


def test_ttnview_is_a_real_ttn():
    v = _chain_view()
    assert isinstance(v, ttnpp.ttn_complex)


def test_ttnview_construct_uses_collapse_bond_matrices_false_by_default():
    """Regression test: collapse_bond_matrices=True (ttn's own default) can additionally
    collapse away now-redundant internal nodes for a low-entanglement/fresh state, desyncing
    the live tree from the stored TopoTree - collapse_bond_matrices=False (this class's
    default) avoids that extra collapsing (an unconditional single-child-chain collapse still
    happens either way, so exact node-count equality isn't guaranteed in general)."""
    topology = TopoTree(ntreeBuilder.mps_tree([2, 2, 2], 4), ["s0", "s1", "s2"])
    capacity = TopoTree(ntreeBuilder.mps_tree([2, 2, 2], 4), ["s0", "s1", "s2"])

    v_default = TTNView.construct(topology, capacity, dtype=np.complex128)
    topology2 = TopoTree(ntreeBuilder.mps_tree([2, 2, 2], 4), ["s0", "s1", "s2"])
    capacity2 = TopoTree(ntreeBuilder.mps_tree([2, 2, 2], 4), ["s0", "s1", "s2"])
    v_collapsed = TTNView.construct(topology2, capacity2, dtype=np.complex128, collapse_bond_matrices=True)

    assert v_default.ntensors() > v_collapsed.ntensors()
    assert v_default.nmodes() == len(topology.leaf_order())


def test_ttnview_reconciles_topology_for_single_child_basis_rotation_nodes():
    """Regression test: ttn construction unconditionally collapses single-child internal
    nodes (e.g. a "basis rotation" node with exactly one physical-leaf child), regardless of
    collapse_bond_matrices - a completely standard mlmctdh_tree(..., basis_nodes_dims) shape.
    Without reconciling self.topology against the live structure afterwards, leaf_path would
    return stale (pre-collapse) paths that no longer resolve on the live tree."""
    N = 4
    dims = [6, 6, 6, 6]
    basis_nodes_dims = [3, 3, 3, 3]
    labels = [f"p{i}" for i in range(N)]
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 4, basis_nodes_dims)
    topology = TopoTree(topo, labels)

    v = TTNView.construct(topology, dtype=np.complex128)
    v.random()
    for label in labels:
        path = v.leaf_path(label)
        # must resolve without raising, and land on the actual leaf for that label
        v.set_orthogonality_centre(path)
        node = v.leaf_node(label)
        assert node.is_leaf()


def test_ttnview_norm_unaffected_when_topology_not_accessed():
    """Regression test: merely *traversing* the tree structure (node(0)/child(i), even with
    no .data() access at all) has been observed to silently break ttn.norm() on a
    non-orthogonalised tree (a C++-side side effect outside our control) - topology
    reconciliation must therefore be lazy (done only once a label-based accessor is actually
    used), not eager on every construction/copy/matmul result, or this would trigger on
    every single TTNView operation."""
    N = 4
    dims = [6, 6, 6, 6]
    basis_nodes_dims = [3, 3, 3, 3]
    labels = [f"p{i}" for i in range(N)]
    topo = ntreeBuilder.mlmctdh_tree(dims, 2, 4, basis_nodes_dims)
    topology = TopoTree(topo, labels)

    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = pyttn.boson_mode(6)

    v = TTNView.construct(topology, dtype=np.complex128)
    v.random()
    op = site_operator(sOP("adag", 1), sysinf)
    v @= op

    # never touched leaf_labels/leaf_path/etc above - norm() must still work directly,
    # exactly as it would for a plain (non-TTNView) ttn.
    assert v.norm() == pytest.approx(np.sqrt(np.real(matrix_element()(v))), abs=1e-8)


def test_ttnview_leaf_accessors():
    v = _chain_view()
    v.set_state([0, 1, 0])

    assert v.leaf_labels == ["s0", "s1", "s2"]
    assert v.mode_index("s1") == 1
    assert v.leaf_dim("s1") == 2

    n = v.leaf_node("s1")
    assert n.is_leaf()

    t1 = v.leaf_tensor("s1")
    assert np.array(t1).shape == (2, 2)

    mel = matrix_element(v)
    sz1 = pyttn.site_operator(np.diag([1.0, -1.0]).astype(np.complex128), optype="matrix", mode=1)
    assert np.real(mel(sz1, v)) == pytest.approx(-1.0, abs=1e-10)


def test_ttnview_set_leaf_tensor_round_trips():
    v = _chain_view()
    v.set_state([0, 0, 0])
    new_val = np.array(v.leaf_tensor("s0"))
    new_val = np.zeros_like(new_val)
    new_val[-1, 0] = 1.0
    v.set_leaf_tensor("s0", new_val)
    assert np.allclose(np.array(v.leaf_tensor("s0")), new_val)


def test_ttnview_works_with_matrix_element_sop_operator_and_tdvp():
    v = _chain_view()
    v.set_state([0, 0, 0])

    sysinf = system_modes(3)
    for i in range(3):
        sysinf[i] = tls_mode()
    H = SOP(3)
    for i in range(3):
        H += -1.0 * sOP("sx", i)
    for i in range(2):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    hop = sop_operator(H, v, sysinf)
    mel = matrix_element(v)
    assert np.real(mel(v)) == pytest.approx(1.0, abs=1e-8)

    sweep = tdvp(v, hop, krylov_dim=8)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    sweep.step(v, hop)

    assert np.real(mel(v)) == pytest.approx(1.0, abs=1e-6)
    # the wrapper survives being passed through the whole dynamics stack unchanged
    assert isinstance(v, ttnpp.ttn_complex)
    assert v.leaf_labels == ["s0", "s1", "s2"]


def test_ttnview_copy_and_deepcopy_preserve_subclass_and_independence():
    v = _chain_view()
    v.set_state([0, 0, 0])

    shallow = copy.copy(v)
    deep = copy.deepcopy(v)
    for other in (shallow, deep):
        assert isinstance(other, TTNView)
        assert other.leaf_labels == v.leaf_labels

    new_val = np.array(v.leaf_tensor("s0"))
    new_val = np.zeros_like(new_val)
    new_val[-1, 0] = 1.0
    deep.set_leaf_tensor("s0", new_val)
    assert not np.allclose(np.array(v.leaf_tensor("s0")), new_val)
    assert np.allclose(np.array(deep.leaf_tensor("s0")), new_val)


def test_ttnview_rmatmul_preserves_subclass_and_topology():
    v = _chain_view()
    v.set_state([0, 0, 0])

    sysinf = system_modes(3)
    for i in range(3):
        sysinf[i] = tls_mode()
    adag = site_operator(sOP("s+", 0), sysinf)

    result = adag @ v
    assert isinstance(result, TTNView)
    assert result.leaf_labels == v.leaf_labels


def test_ttnview_imatmul_preserves_subclass_and_topology():
    v = _chain_view()
    v.set_state([0, 0, 0])

    sysinf = system_modes(3)
    for i in range(3):
        sysinf[i] = tls_mode()
    adag = site_operator(sOP("s+", 0), sysinf)

    v @= adag
    assert isinstance(v, TTNView)
    assert v.leaf_labels == ["s0", "s1", "s2"]


def test_ttnview_dispatches_real_dtype_when_available():
    if not hasattr(ttnpp, "ttn_real"):
        pytest.skip("pyttn built without real ttn support")
    topology = TopoTree(ntree("(1(2)(2))"), ["a", "b"])
    v = TTNView.construct(topology, dtype=np.float64)
    assert isinstance(v, ttnpp.ttn_real)


def test_ttnview_state_topology_mismatch_raises():
    topology = TopoTree(ntree("(1(2)(2))"), ["a", "b"])
    with pytest.raises(ValueError):
        TTNView(ntree("(1(2)(2)(2))"), ntree("(1(2)(2)(2))"), topology=topology, dtype=np.complex128)


def test_ttnview_set_max_bond_dimension_preserves_data_and_grows_capacity():
    v = _chain_view()
    v.set_state([0, 0, 0])
    before = v.bond_capacities()

    v.set_max_bond_dimension(16)

    after = v.bond_capacities()
    assert any(after[k] > before[k] for k in before)
    assert all(after[k] >= before[k] for k in before)

    mel = matrix_element(v)
    assert np.real(mel(v)) == pytest.approx(1.0, abs=1e-8)
    assert v.leaf_labels == ["s0", "s1", "s2"]
    sz0 = pyttn.site_operator(np.diag([1.0, -1.0]).astype(np.complex128), optype="matrix", mode=0)
    assert np.real(mel(sz0, v)) == pytest.approx(1.0, abs=1e-8)


def test_ttnview_set_max_bond_dimension_never_shrinks():
    v = _chain_view()
    v.set_state([0, 0, 0])
    before = v.bond_capacities()

    v.set_max_bond_dimension(1)

    after = v.bond_capacities()
    assert all(after[k] >= before[k] for k in before)


def test_ttnview_set_max_bond_dimension_then_continues_dynamics():
    v = _chain_view()
    v.set_state([0, 0, 0])
    v.set_max_bond_dimension(16)

    sysinf = system_modes(3)
    for i in range(3):
        sysinf[i] = tls_mode()
    H = SOP(3)
    for i in range(3):
        H += -1.0 * sOP("sx", i)
    for i in range(2):
        H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)

    hop = sop_operator(H, v, sysinf)
    sweep = tdvp(v, hop, krylov_dim=8)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j
    for _ in range(5):
        sweep.step(v, hop)

    mel = matrix_element(v)
    assert np.real(mel(v)) == pytest.approx(1.0, abs=1e-6)


def _two_leaf_ttndo_view():
    topology = TopoTree(ntree("(1(2)(2))"), ["a", "a~"])
    return TTNDOView.construct(topology, dtype=np.complex128, ttndo=True)


def test_ttndoview_is_a_real_ttn_and_is_ttndo():
    v = _two_leaf_ttndo_view()
    assert isinstance(v, ttnpp.ttn_complex)
    assert v.is_ttndo()


def test_ttndoview_requires_ttndo_flag():
    topology = TopoTree(ntree("(1(2)(2))"), ["a", "b"])
    with pytest.raises(ValueError):
        TTNDOView.construct(topology, dtype=np.complex128)


def test_ttndoview_standard_tilde_labels_and_mapping():
    v = _two_leaf_ttndo_view()
    assert v.standard_labels == ["a"]
    assert v.tilde_labels == ["a~"]
    assert v.tilde_label("a") == "a~"


def test_ttndoview_trace_via_ttndo_trace():
    v = _two_leaf_ttndo_view()
    v.set_state([0, 0])
    trc = ttndo_trace(v)
    assert np.real(trc(v)) == pytest.approx(1.0, abs=1e-10)

    v.set_state([1, 0])
    assert np.real(trc(v)) == pytest.approx(0.0, abs=1e-10)


def test_ttndoview_standard_and_tilde_tensor_match_for_diagonal_state():
    v = _two_leaf_ttndo_view()
    v.set_state([1, 1])
    assert np.allclose(np.array(v.standard_tensor("a")), np.array(v.tilde_tensor("a")))
