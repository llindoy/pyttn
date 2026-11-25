import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

from pyttn import matrix_element, ntreeBuilder, site_operator, sop_operator, tdvp, tls_mode, ttn, ttndo_trace
from pyttn.simulation import promote_to_liouville
from pyttn.simulation.liouville import LiouvilleBuild
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.ttns.ttns.topology_tree import TopoTree


def _two_spin_problem():
    sysinfo = SystemInfo()
    labels = ["s0", "s1"]
    for label in labels:
        sysinfo[label] = tls_mode()

    b = OperatorBuilder()
    expr = -1.0 * b.op("sx", "s0") + -1.0 * b.op("sx", "s1") + -1.0 * b.op("sz", "s0") * b.op("sz", "s1")
    H_labelled = b.wrap(expr)

    topology = TopoTree(ntreeBuilder.mps_tree([2, 2], 4), labels)
    capacity = TopoTree(ntreeBuilder.mps_tree([2, 2], 4), labels)
    return topology, capacity, H_labelled, sysinfo, labels


def _reference_dynamics(sysinfo, labels, steps=5, dt=0.02):
    """Plain Hilbert-space reference: |00> evolved under the same Hamiltonian."""
    b = OperatorBuilder()
    expr = -1.0 * b.op("sx", "s0") + -1.0 * b.op("sx", "s1") + -1.0 * b.op("sz", "s0") * b.op("sz", "s1")
    H_labelled = b.wrap(expr)

    raw = sysinfo.build_system_modes(labels)
    site_map = raw["primitive_label_to_index"]
    H = H_labelled.compile(site_map, len(site_map))

    psi = ttn(ntreeBuilder.mps_tree([2, 2], 4), dtype=np.complex128)
    psi.set_state([0, 0])
    hop = sop_operator(H, psi, raw["system_modes"])
    sweep = tdvp(psi, hop, krylov_dim=8)
    sweep.dt = dt
    sweep.coefficient = -1.0j
    mel = matrix_element(psi)
    sz0 = site_operator(np.diag([1.0, -1.0]).astype(np.complex128), optype="matrix", mode=0)
    for _ in range(steps):
        sweep.step(psi, hop)
    return np.real(mel(sz0, psi))


@pytest.mark.parametrize("representation", ["paired", "ttndo"])
def test_promote_to_liouville_bare_hilbert_space_trace_conserved(representation):
    """No OQSModel/BathSpec involved at all - proves the facility is bath-agnostic."""
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    build = promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation=representation)

    assert isinstance(build, LiouvilleBuild)
    assert build.representation == representation

    A = ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128, **build.ttn_kwargs)
    if representation == "paired":
        prod = []
        for label in labels:
            v = np.zeros((2, 2), dtype=np.complex128)
            v[0, 0] = 1.0
            prod.append(v.flatten())
        A.set_product(prod)
        trace = lambda: np.real(matrix_element(build.trace_state, A)(build.trace_state, A))
    else:
        A.set_state([0] * build.nmodes)
        trc = ttndo_trace(A)
        trace = lambda: np.real(trc(A))

    assert trace() == pytest.approx(1.0, abs=1e-8)

    hop = sop_operator(build.generator, A, build.system_modes)
    sweep = tdvp(A, hop, krylov_dim=8)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j
    for _ in range(5):
        sweep.step(A, hop)

    assert trace() == pytest.approx(1.0, abs=1e-6)


def test_promote_to_liouville_ttndo_matches_hilbert_space_reference():
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    build = promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="ttndo")

    A = ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128, **build.ttn_kwargs)
    A.set_state([0] * build.nmodes)
    hop = sop_operator(build.generator, A, build.system_modes)
    sweep = tdvp(A, hop, krylov_dim=8)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j

    leaf_order = build.topology.leaf_order()
    std_mode0 = leaf_order.index("s0")
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    op0 = site_operator(sz, optype="matrix", mode=std_mode0)
    trc = ttndo_trace(A)

    for _ in range(5):
        sweep.step(A, hop)

    expected = _reference_dynamics(sysinfo, labels)
    assert np.real(trc(op0, A)) == pytest.approx(expected, abs=1e-8)


def test_promote_to_liouville_paired_matches_hilbert_space_reference():
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    build = promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="paired")

    A = ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128, **build.ttn_kwargs)
    prod = []
    for label in labels:
        v = np.zeros((2, 2), dtype=np.complex128)
        v[0, 0] = 1.0
        prod.append(v.flatten())
    A.set_product(prod)

    hop = sop_operator(build.generator, A, build.system_modes)
    sweep = tdvp(A, hop, krylov_dim=8)
    sweep.dt = 0.02
    sweep.coefficient = -1.0j

    from pyttn.ttns.sop.super_operator import SuperOp

    b = OperatorBuilder()
    sz0_labelled = b.wrap(b.op("sz", "s0"))
    sz0_left, _ = SuperOp.left(sz0_labelled, sysinfo, build.system_info)
    sz0_compiled = sz0_left.compile(build.site_map, build.nmodes)
    sz0_op = sop_operator(sz0_compiled, A, build.system_modes)
    mel = matrix_element(build.trace_state, A)

    for _ in range(5):
        sweep.step(A, hop)

    expected = _reference_dynamics(sysinfo, labels)
    assert np.real(mel(sz0_op, A)) == pytest.approx(expected, abs=1e-8)


def test_promote_to_liouville_invalid_representation_raises():
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    with pytest.raises(ValueError):
        promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="bogus")


def test_promote_to_liouville_ttndo_rejects_pinned_paths():
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    with pytest.raises(ValueError):
        promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="ttndo", pinned_min={()})


def test_liouville_build_ttn_kwargs():
    topology, capacity, H_labelled, sysinfo, labels = _two_spin_problem()
    paired = promote_to_liouville(topology, capacity, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="paired")
    assert paired.ttn_kwargs == {}

    topology2, capacity2, _, _, _ = _two_spin_problem()
    ttndo_build = promote_to_liouville(topology2, capacity2, H_labelled, sysinfo, min_chi=4, max_chi=8, representation="ttndo")
    assert ttndo_build.ttn_kwargs == {"ttndo": True, "collapse_bond_matrices": False}
    assert ttndo_build.trace_state is None
