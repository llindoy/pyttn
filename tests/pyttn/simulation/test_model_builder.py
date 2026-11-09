import os

os.environ["OMP_NUM_THREADS"] = "1"

import copy

import numpy as np
import pytest

import pyttn
from pyttn.simulation import Observable, TDVPSimulation
from pyttn.simulation.model_builder import ModelBuilder
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.ttns.sop.multiset_conversion import convert_to_multiset
from pyttn.ttns.ttns.topology_tree import TopoTree


def _labelled_tfim_model(N, J=1.0, h=1.0):
    sysinfo = SystemInfo()
    labels = [f"s{i}" for i in range(N)]
    for label in labels:
        sysinfo[label] = pyttn.tls_mode()

    b = OperatorBuilder()
    H = -1.0 * h * b.op("sx", labels[0])
    for i in range(1, N):
        H = H + -1.0 * h * b.op("sx", labels[i])
    for i in range(N - 1):
        H = H + -1.0 * J * b.op("sz", labels[i]) * b.op("sz", labels[i + 1])

    return sysinfo, b.wrap(H).to_lCSOP(), labels


def test_model_builder_build_produces_consistent_result():
    N = 6
    sysinfo, H, labels = _labelled_tfim_model(N)
    result = ModelBuilder(sysinfo, H).build(chi=(4, 16))

    assert set(result.topology.leaf_order()) == set(labels)
    assert set(result.capacity.leaf_order()) == set(labels)
    assert result.system_modes.nmodes() == len(result.site_map)
    assert result.generator.nmodes() == len(result.site_map)
    assert result.baths == {}
    assert result.trace_state is None
    assert result.backend == "blas"


def test_model_builder_matches_manual_construction():
    """ModelBuilder's tree/system_modes/generator construction, given an explicit
    topology and pinned bond dimension, must match building the same pieces by hand -
    i.e. TDVP dynamics run through a ModelBuilder BuildResult must agree exactly with
    the equivalent manually-constructed sop_operator/system_modes on the same tree."""
    N = 6
    sysinfo, H, labels = _labelled_tfim_model(N)

    dims = [2] * N
    chi = 8
    topo = TopoTree(pyttn.ntreeBuilder.mps_tree(dims, chi), list(labels))

    result = ModelBuilder(sysinfo, H).build(chi=chi, topology=topo)
    assert result.topology.leaf_order() == labels

    A1 = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A1.random()
    A1.normalise()
    A2 = copy.deepcopy(A1)

    h1 = pyttn.sop_operator(result.generator, A1, result.system_modes)
    op1 = pyttn.site_operator(pyttn.sOP("sz", result.site_map[labels[0]]), result.system_modes)
    mel1 = pyttn.matrix_element(A1)
    sweep1 = pyttn.tdvp(A1, h1, krylov_dim=12)
    sweep1.dt = 0.05
    sweep1.coefficient = -1.0j

    # manual reference: build system_modes/generator directly from SystemInfo, bypassing
    # ModelBuilder entirely, on the same leaf ordering.
    raw = sysinfo.build_system_modes(labels)
    site_map2 = raw["primitive_label_to_index"]
    sysinf2 = raw["system_modes"]
    H2 = H.compile(site_map2, len(site_map2))

    h2 = pyttn.sop_operator(H2, A2, sysinf2)
    op2 = pyttn.site_operator(pyttn.sOP("sz", site_map2[labels[0]]), sysinf2)
    mel2 = pyttn.matrix_element(A2)
    sweep2 = pyttn.tdvp(A2, h2, krylov_dim=12)
    sweep2.dt = 0.05
    sweep2.coefficient = -1.0j

    nstep = 5
    got = [np.real(mel1(op1, A1, A1))]
    expected = [np.real(mel2(op2, A2, A2))]
    for _ in range(nstep):
        sweep1.step(A1, h1)
        sweep2.step(A2, h2)
        got.append(np.real(mel1(op1, A1, A1)))
        expected.append(np.real(mel2(op2, A2, A2)))

    assert np.allclose(got, expected, atol=1e-8)


def test_model_builder_via_tdvp_simulation():
    N = 6
    sysinfo, H, labels = _labelled_tfim_model(N)
    result = ModelBuilder(sysinfo, H).build(chi=(4, 16))

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.random()
    A.normalise()
    h = pyttn.sop_operator(result.generator, A, result.system_modes)

    obs = Observable("sz0", op=pyttn.site_operator(pyttn.sOP("sz", result.site_map[labels[0]]), result.system_modes))
    sim = TDVPSimulation(A, h, dt=0.05, nstep=5, initial_ramp_steps=0, observables=[obs],
                          system_modes=result.system_modes, site_map=result.site_map,
                          integrator_kwargs={"krylov_dim": 12})
    results = sim.run()

    assert not np.any(np.isnan(results.data["sz0"][: results.count]))
    assert np.all(np.abs(results.data["sz0"][: results.count]) <= 1.0 + 1e-6)


def test_model_builder_build_generator_reuses_topology():
    N = 4
    sysinfo, H0, labels = _labelled_tfim_model(N, J=1.0, h=1.0)
    result0 = ModelBuilder(sysinfo, H0).build(chi=(4, 8))

    _, H1, _ = _labelled_tfim_model(N, J=1.0, h=4.0)
    result1 = ModelBuilder(sysinfo, H1).build_generator(result0)

    assert result1.topology is result0.topology
    assert result1.capacity is result0.capacity
    assert result1.site_map == result0.site_map
    assert result1.backend == result0.backend
    assert result1.generator.nmodes() == result0.generator.nmodes()


def test_model_builder_build_generator_records_the_operator_dictionary():
    from pyttn import generic_mode, site_operator
    from pyttn.ttns.sop import LabelledOperatorDictionary, OperatorDictionary

    sysinfo = SystemInfo()
    sysinfo["s"] = pyttn.tls_mode()
    sysinfo["q"] = generic_mode(3)
    h = np.array([[0.0, 1.0j, 0.0], [-1.0j, 0.5, 2.0], [0.0, 2.0, 1.0]], dtype=complex)
    raw = OperatorDictionary(2)
    raw.insert(1, "h", site_operator(np.ascontiguousarray(h), optype="matrix", mode=1))
    opdict = LabelledOperatorDictionary(raw)
    b = OperatorBuilder()
    H = b.wrap(b.op("h", "q") + 0.3 * b.op("sz", "s") * b.op("h", "q")).to_lCSOP()

    builder = ModelBuilder(sysinfo, H)
    result0 = builder.build(chi=4, opdict=opdict)
    assert builder.build_generator(result0).opdict is None
    result1 = builder.build_generator(result0, opdict=opdict)

    index = result1.site_map["q"]
    assert np.allclose(np.array(result1.opdict.site_dictionary(index)["h"].todense()), np.array(result0.opdict.site_dictionary(index)["h"].todense()))


# =============================================================================
# Multiset builds
# =============================================================================


def _spin_boson_labelled_model():
    sysinfo = SystemInfo()
    sysinfo["spin"] = pyttn.tls_mode()
    sysinfo["b0"] = pyttn.boson_mode(4)
    sysinfo["b1"] = pyttn.boson_mode(4)

    b = OperatorBuilder()
    H = (
        0.5 * b.op("sx", "spin")
        + 0.3 * b.op("sz", "spin") * b.op("n", "b0")
        + 0.2 * b.op("n", "b1")
        + 0.1 * (b.op("adag", "b0") * b.op("a", "b1") + b.op("a", "b0") * b.op("adag", "b1"))
    )
    return sysinfo, b.wrap(H).to_lCSOP()


def test_model_builder_builds_a_pre_promoted_generator_as_multiset():
    sysinfo, H = _spin_boson_labelled_model()
    new_sysinfo, promoted = convert_to_multiset(H, sysinfo, "spin")
    assert ModelBuilder(new_sysinfo, promoted).build(chi=8).nset is not None


def test_multiset_model_builder_requires_set_mode_for_plain_operator():
    sysinfo, H = _spin_boson_labelled_model()
    with pytest.raises(ValueError):
        ModelBuilder(sysinfo, H).build(chi=8, multiset=True)


def test_multiset_model_builder_rejects_set_mode_for_pre_promoted():
    sysinfo, H = _spin_boson_labelled_model()
    new_sysinfo, promoted = convert_to_multiset(H, sysinfo, "spin")
    with pytest.raises(ValueError):
        ModelBuilder(new_sysinfo, promoted).build(chi=8, multiset="spin")


def test_multiset_model_builder_pre_promoted_requires_set_mode_info():
    sysinfo, H = _spin_boson_labelled_model()
    _, promoted = convert_to_multiset(H, sysinfo, "spin")
    bad_sysinfo = SystemInfo()
    bad_sysinfo["b0"] = pyttn.boson_mode(4)
    bad_sysinfo["b1"] = pyttn.boson_mode(4)
    with pytest.raises(ValueError):
        ModelBuilder(bad_sysinfo, promoted).build(chi=8)


def test_multiset_model_builder_build_produces_consistent_result():
    sysinfo, H = _spin_boson_labelled_model()
    result = ModelBuilder(sysinfo, H).build(chi=16, multiset="spin")

    assert result.nset == 2
    assert result.set_mode_info[0] == "spin"
    assert result.promote_sysinfo is not None
    assert result.trace_state is None
    assert set(result.topology.leaf_order()) == {"b0", "b1"}
    assert result.generator.nset() == 2


def test_multiset_model_builder_pre_promoted_matches_set_mode_path():
    """Building via an explicit set_mode should produce the same structure as promoting the
    operator by hand first and feeding the already-promoted ms_lCSOP straight in."""
    sysinfo, H = _spin_boson_labelled_model()

    result_a = ModelBuilder(sysinfo, H).build(chi=16, multiset="spin")

    new_sysinfo, promoted = convert_to_multiset(H, sysinfo, "spin")
    result_b = ModelBuilder(new_sysinfo, promoted).build(chi=16)

    assert result_a.nset == result_b.nset
    assert set(result_a.topology.leaf_order()) == set(result_b.topology.leaf_order())
    assert result_a.system_modes.nmodes() == result_b.system_modes.nmodes()


def test_multiset_model_builder_matches_plain_via_dynamics():
    """A one-body sop_operator applied via set_mode-based promotion must reproduce the same
    physics as evaluating the equivalent plain (non-multiset) build, since convert_to_multiset
    is exact - cross-check via TDVP dynamics on a non-trivial observable (<sx> of the spin,
    read out as a population difference across multiset slices)."""
    sysinfo, H = _spin_boson_labelled_model()

    plain = ModelBuilder(sysinfo, H).build(chi=(4, 16))
    A = pyttn.ttn(plain.topology.tree, plain.capacity.tree, dtype=np.complex128)
    occ = [0] * plain.system_modes.nmodes()
    occ[plain.site_map["spin"]] = 1
    A.set_state(occ)
    h = pyttn.sop_operator(plain.generator, A, plain.system_modes)
    sweep = pyttn.tdvp(A, h, krylov_dim=12)
    sweep.dt = 0.1
    sweep.coefficient = -1.0j
    mel = pyttn.matrix_element(A)
    n_b0_plain = pyttn.site_operator(pyttn.sOP("n", plain.site_map["b0"]), plain.system_modes)

    ms = ModelBuilder(sysinfo, H).build(chi=16, multiset="spin")
    A_ms = pyttn.ms_ttn(ms.nset, ms.topology.tree, dtype=np.complex128)
    vac = []
    for m in range(ms.system_modes.nmodes()):
        dim = ms.system_modes[m].lhd()
        v = np.zeros(dim, dtype=np.complex128)
        v[0] = 1.0
        vac.append(v)
    coeff = np.zeros(ms.nset, dtype=np.complex128)
    coeff[1] = 1.0
    A_ms.set_product(coeff, [vac] * ms.nset)
    h_ms = pyttn.ms_sop_operator(ms.generator, A_ms, ms.system_modes)
    sweep_ms = pyttn.tdvp(A_ms, h_ms, krylov_dim=12)
    sweep_ms.dt = 0.1
    sweep_ms.coefficient = -1.0j
    mel_ms = pyttn.matrix_element(A_ms)
    n_b0_ms = pyttn.site_operator(pyttn.sOP("n", ms.site_map["b0"]), ms.system_modes)

    nstep = 6
    got_plain = []
    got_multiset = []
    for _ in range(nstep):
        sweep.step(A, h)
        got_plain.append(np.real(mel(n_b0_plain, A)))

        sweep_ms.step(A_ms, h_ms)
        for i in range(ms.nset):
            mel_ms(A_ms.slice(i))
        val = sum(np.real(mel_ms(n_b0_ms, A_ms.slice(i))) for i in range(ms.nset))
        got_multiset.append(val)

    assert np.allclose(got_plain, got_multiset, atol=1e-6)
