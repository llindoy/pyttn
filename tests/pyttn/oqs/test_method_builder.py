import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import tls_mode, utils
from pyttn.oqs import BosonicBath, DiscreteBosonicBath, ESPRITDecomposition, FermionicBath, OrthopolDiscretisation
from pyttn.oqs.baths.bath import BathCoupling
from pyttn.oqs.method_builder import TEMPO, LiouvilleUnitary, Method, MethodBuilder, Unitary
from pyttn.oqs.model import OQSModel
from pyttn.ttns.sop import OperatorBuilder, SystemInfo

ALPHA, WC, S = 1.0, 5.0, 1
DELTA, EPS = 0.5, 0.0


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * np.power(w / WC, S) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _spin_boson_model():
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(DELTA * b.op("sx", "spin") + EPS * b.op("sz", "spin")).to_lCSOP()

    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "spin")).to_lCSOP()

    model.add_bath(
        bath,
        A,
        tag="phonon",
        params={
            "unitary": {"decomposition": OrthopolDiscretisation(16, bath.find_wmin(8 * WC), 8 * WC), "degree": 2, "chi0": 4, "chi": 16, "geom": "star"},
            "tedopa": {"decomposition": OrthopolDiscretisation(16, bath.find_wmin(8 * WC), 8 * WC), "degree": 1, "chi0": 4, "chi": 16},
            "heom": {"decomposition": ESPRITDecomposition(K=6, tmax=2.4, Nt=49), "degree": 2, "chi0": 8, "chi": 32},
            "pseudomode": {"decomposition": ESPRITDecomposition(K=4, tmax=1.6, Nt=33), "degree": 2, "chi0": 8, "chi": 32},
        },
    )
    return model


@pytest.mark.parametrize("method", ["unitary", "tedopa", "heom", "pseudomode"])
def test_build_produces_consistent_result(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method).build()

    assert result.topology.tree.nleaves() == result.capacity.tree.nleaves()
    assert set(result.topology.leaf_order()) == set(result.capacity.leaf_order())
    assert result.system_modes.nprimitive_modes() == len(result.site_map)
    assert result.generator.nmodes() == len(result.site_map)
    assert "phonon" not in result.baths or result.baths["phonon"] is not None


def test_build_accepts_method_enum():
    model = _spin_boson_model()
    result = MethodBuilder(model, Method.UNITARY).build()
    assert "spin" in result.site_map


@pytest.mark.parametrize("method", ["unitary", "tedopa"])
def test_hilbert_space_methods_have_no_trace_state(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method).build()
    assert result.trace_state is None


@pytest.mark.parametrize("method", ["heom", "pseudomode"])
def test_liouville_methods_build_trace_state(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method).build()

    assert result.trace_state is not None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(result.system_modes.nmodes())])
    assert result.trace_state.nmodes() == A.nmodes()
    mel = pyttn.matrix_element(A, result.trace_state)

    # a freshly initialised (vacuum bath, ground system state) density matrix has unit trace
    assert np.real(mel(A, result.trace_state)) == pytest.approx(1.0, abs=1e-8)

    sz = pyttn.site_operator(pyttn.sOP("sz", result.site_map["spin"]), result.system_modes)
    assert np.real(mel(sz, A, result.trace_state)) == pytest.approx(1.0, abs=1e-8)


def test_liouville_unitary_paired_builds_trace_state():
    model = _spin_boson_model()
    result = MethodBuilder(model, LiouvilleUnitary(representation="paired")).build(chi=(4, 8))
    assert result.trace_state is not None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    leaf_order = result.topology.leaf_order()
    prod = []
    for label in leaf_order:
        dsq = result.system_info.local_dim(label)
        d = int(round(np.sqrt(dsq)))
        v = np.zeros((d, d), dtype=np.complex128)
        v[0, 0] = 1.0
        prod.append(v.flatten())
    A.set_product(prod)

    mel = pyttn.matrix_element(result.trace_state, A)
    assert np.real(mel(result.trace_state, A)) == pytest.approx(1.0, abs=1e-8)


def test_liouville_unitary_ttndo_has_no_trace_state():
    model = _spin_boson_model()
    result = MethodBuilder(model, LiouvilleUnitary(representation="ttndo")).build(chi=(4, 8))
    assert result.trace_state is None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128, ttndo=True, collapse_bond_matrices=False)
    A.set_state([0] * A.nmodes())
    trc = pyttn.ttndo_trace(A)
    assert np.real(trc(A)) == pytest.approx(1.0, abs=1e-8)


def test_liouville_unitary_ttndo_matches_paired_dynamics():
    model = _spin_boson_model()
    paired = MethodBuilder(model, LiouvilleUnitary(representation="paired")).build(chi=(4, 8))
    ttndo = MethodBuilder(model, LiouvilleUnitary(representation="ttndo")).build(chi=(4, 8))

    A_paired = pyttn.ttn(paired.topology.tree, paired.capacity.tree, dtype=np.complex128)
    prod = []
    for label in paired.topology.leaf_order():
        dsq = paired.system_info.local_dim(label)
        d = int(round(np.sqrt(dsq)))
        v = np.zeros((d, d), dtype=np.complex128)
        v[0, 0] = 1.0
        prod.append(v.flatten())
    A_paired.set_product(prod)

    A_ttndo = pyttn.ttn(ttndo.topology.tree, ttndo.capacity.tree, dtype=np.complex128, ttndo=True, collapse_bond_matrices=False)
    A_ttndo.set_state([0] * A_ttndo.nmodes())

    hop_paired = pyttn.sop_operator(paired.generator, A_paired, paired.system_modes)
    hop_ttndo = pyttn.sop_operator(ttndo.generator, A_ttndo, ttndo.system_modes)

    sweep_paired = pyttn.tdvp(A_paired, hop_paired, krylov_dim=8)
    sweep_paired.dt = 0.02
    sweep_paired.coefficient = -1.0j
    sweep_ttndo = pyttn.tdvp(A_ttndo, hop_ttndo, krylov_dim=8)
    sweep_ttndo.dt = 0.02
    sweep_ttndo.coefficient = -1.0j

    for _ in range(5):
        sweep_paired.step(A_paired, hop_paired)
        sweep_ttndo.step(A_ttndo, hop_ttndo)

    mel = pyttn.matrix_element(paired.trace_state, A_paired)
    trace_paired = np.real(mel(paired.trace_state, A_paired))
    trc = pyttn.ttndo_trace(A_ttndo)
    trace_ttndo = np.real(trc(A_ttndo))
    # both representations should show comparable (not necessarily identical) trace
    # decay under identical, fairly coarse truncation settings - a large discrepancy here
    # would indicate a genuine bug in one representation, not just independent truncation error.
    assert trace_paired == pytest.approx(trace_ttndo, abs=1e-2)
    assert trace_paired == pytest.approx(1.0, abs=1e-2)
    assert trace_ttndo == pytest.approx(1.0, abs=1e-2)


def test_liouville_unitary_ttndo_rejects_joint_topology_strategy():
    model = _spin_boson_model()
    with pytest.raises(ValueError):
        MethodBuilder(model, LiouvilleUnitary(representation="ttndo", bath_placement="full")).build()


def test_liouville_unitary_rejects_unknown_representation():
    model = _spin_boson_model()
    with pytest.raises(ValueError):
        MethodBuilder(model, LiouvilleUnitary(representation="bogus")).build()


def _multi_spin_bath_model():
    sysinfo = SystemInfo()
    for i in range(3):
        sysinfo[f"s{i}"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(DELTA * b.op("sx", "s0") + b.op("sz", "s0") * b.op("sz", "s1") + b.op("sz", "s1") * b.op("sz", "s2")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "s2")).to_lCSOP()
    model.add_bath(
        bath,
        A,
        tag="phonon",
        params={"unitary": {"decomposition": OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC), "degree": 2, "chi0": 4, "chi": 16, "geom": "star"}},
    )
    return model


@pytest.mark.parametrize("bath_placement", ["attach", "joint"])
def test_build_bath_placement_options(bath_placement):
    model = _multi_spin_bath_model()
    result = MethodBuilder(model, Unitary(bath_placement=bath_placement)).build()

    assert set(result.topology.leaf_order()) == set(result.capacity.leaf_order())
    assert result.system_modes.nprimitive_modes() == len(result.site_map)
    assert {"s0", "s1", "s2"}.issubset(result.site_map.keys())


def test_build_joint_bath_placement_runs_dynamics():
    model = _multi_spin_bath_model()
    result = MethodBuilder(model, Unitary(bath_placement="joint")).build()

    A_ttn = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A_ttn.set_state([0] * result.system_modes.nmodes())
    h = pyttn.sop_operator(result.generator, A_ttn, result.system_modes)
    op = pyttn.site_operator(pyttn.sOP("sz", result.site_map["s0"]), result.system_modes)
    mel = pyttn.matrix_element(A_ttn)
    sweep = pyttn.tdvp(A_ttn, h, krylov_dim=16)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j

    Sz0 = np.real(mel(op, A_ttn, A_ttn))
    sweep.step(A_ttn, h)
    Sz1 = np.real(mel(op, A_ttn, A_ttn))
    assert Sz0 == pytest.approx(1.0)
    assert Sz1 < Sz0


def test_build_unknown_bath_placement_raises():
    model = _spin_boson_model()
    with pytest.raises(ValueError):
        MethodBuilder(model, Unitary(bath_placement="bogus")).build()


def test_build_joint_bath_placement_custom_weight():
    model = _multi_spin_bath_model()

    def custom_weight(spec, sysinfo):
        return {"s2": 5.0}

    result = MethodBuilder(model, Unitary(bath_placement="joint")).build(topology_options={"bath_weight": custom_weight})
    assert "phonon_0" in result.site_map


def test_unitary_build_matches_hand_built_dynamics():
    model = _spin_boson_model()
    result = MethodBuilder(model, "unitary").build()

    A_ttn = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A_ttn.set_state([0] * result.system_modes.nmodes())
    h = pyttn.sop_operator(result.generator, A_ttn, result.system_modes)
    op = pyttn.site_operator(pyttn.sOP("sz", result.site_map["spin"]), result.system_modes)
    mel = pyttn.matrix_element(A_ttn)
    sweep = pyttn.tdvp(A_ttn, h, krylov_dim=16)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j

    nstep = 10
    Sz_builder = np.zeros(nstep + 1)
    Sz_builder[0] = np.real(mel(op, A_ttn, A_ttn))
    for i in range(nstep):
        sweep.step(A_ttn, h)
        Sz_builder[i + 1] = np.real(mel(op, A_ttn, A_ttn))

    # hand-built reference, mirroring tutorials/open_quantum_systems/oqs_general.ipynb
    bath = BosonicBath(_spectral_density, beta=None)
    g, w = bath.discretise(OrthopolDiscretisation(16, bath.find_wmin(8 * WC), 8 * WC))
    discbath = DiscreteBosonicBath(g, w)
    discbath.truncate_modes()

    sysinf2 = pyttn.system_modes(1)
    sysinf2[0] = pyttn.tls_mode()
    sysinf2 = pyttn.combine_systems(sysinf2, discbath.system_information())

    H2 = pyttn.SOP(17)
    H2 += DELTA * pyttn.sOP("sx", 0) + EPS * pyttn.sOP("sz", 0)
    H2 = discbath.add_system_bath_hamiltonian(H2, pyttn.sOP("sz", 0), geom="star")

    topo = pyttn.ntree("(1(2(2)))")
    capacity = pyttn.ntree("(1(2(2)))")
    discbath.add_bath_tree(topo(), 2, 4, 4)
    discbath.add_bath_tree(capacity(), 2, 16, 16)

    A2 = pyttn.ttn(topo, capacity, dtype=np.complex128)
    A2.set_state([0] * sysinf2.nmodes())
    h2 = pyttn.sop_operator(H2, A2, sysinf2)
    op2 = pyttn.site_operator(pyttn.sOP("sz", 0), sysinf2)
    mel2 = pyttn.matrix_element(A2)
    sweep2 = pyttn.tdvp(A2, h2, krylov_dim=16)
    sweep2.dt = 0.05
    sweep2.coefficient = -1.0j

    Sz_manual = np.zeros(nstep + 1)
    Sz_manual[0] = np.real(mel2(op2, A2, A2))
    for i in range(nstep):
        sweep2.step(A2, h2)
        Sz_manual[i + 1] = np.real(mel2(op2, A2, A2))

    assert np.max(np.abs(Sz_builder - Sz_manual)) < 1e-3


def test_heom_and_pseudomode_agree_at_short_time():
    # HEOM and pseudomode are equivalent up to a similarity transform; at short times
    # (before bath-specific truncation differences accumulate) their magnetisation
    # traces should closely agree, and both should track the unitary/coherent trace.
    model = _spin_boson_model()

    traces = {}
    for method in ("unitary", "heom", "pseudomode"):
        result = MethodBuilder(model, method).build()
        A_ttn = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
        A_ttn.set_state([0] * result.system_modes.nmodes())
        h = pyttn.sop_operator(result.generator, A_ttn, result.system_modes)
        op = pyttn.site_operator(pyttn.sOP("sz", result.site_map["spin"]), result.system_modes)
        mel = pyttn.matrix_element(A_ttn)

        if method == "unitary":
            ref_ttn = A_ttn
        else:
            raw_bath = result.baths["phonon"]
            id_state = [np.identity(2, dtype=np.complex128).flatten()] + raw_bath.identity_product_state(method=method)
            ref_ttn = pyttn.ttn(result.topology.tree, dtype=np.complex128)
            ref_ttn.set_product(id_state)

        sweep = pyttn.tdvp(A_ttn, h, krylov_dim=12, expansion="subspace", subspace_neigs=4, subspace_krylov_dim=8)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j

        Sz = np.zeros(4)
        Sz[0] = np.real(mel(op, A_ttn, ref_ttn))
        for i in range(3):
            sweep.step(A_ttn, h)
            Sz[i + 1] = np.real(mel(op, A_ttn, ref_ttn))
        traces[method] = Sz

    assert np.max(np.abs(traces["heom"] - traces["pseudomode"])) < 1e-2
    assert np.max(np.abs(traces["heom"] - traces["unitary"])) < 1e-2


def test_unitary_requires_hilbert_representation():
    sysinfo = SystemInfo()
    sysinfo["spin"] = {"spin": tls_mode(), "spin~": tls_mode()}
    b = OperatorBuilder()
    H = b.wrap(b.op("sz", "spin") - b.op("sz", "spin~")).to_lCSOP()

    from pyttn.oqs.model import Representation

    model = OQSModel(system_info=sysinfo, system_generator=H, representation=Representation.LIOUVILLE)
    with pytest.raises(ValueError):
        MethodBuilder(model, "unitary").build()


def test_too_many_coupling_channels_rejected():
    model = _spin_boson_model()
    spec = model.baths[0]
    b = OperatorBuilder()
    # a single channel (symmetric, or asymmetric via BathCoupling) is the only
    # supported case today; a second channel should be rejected as an
    # unsupported (not yet wired) correlated multi-channel bath.
    spec.channels.append(BathCoupling(b.wrap(b.op("sx", "spin")).to_lCSOP()))

    with pytest.raises(NotImplementedError):
        MethodBuilder(model, "unitary").build()


def _disconnected_bath_model():
    # two independent, non-interacting spin pairs; the system interaction graph has
    # two connected components, and a bath couples to just one of them.
    sysinfo = SystemInfo()
    for lbl in ["a0", "a1", "b0", "b1"]:
        sysinfo[lbl] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(DELTA * b.op("sx", "a0") + b.op("sz", "a0") * b.op("sz", "a1") + DELTA * b.op("sx", "b0") + b.op("sz", "b0") * b.op("sz", "b1")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "a1")).to_lCSOP()
    model.add_bath(
        bath,
        A,
        tag="phonon",
        params={"unitary": {"decomposition": OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC), "degree": 2, "chi0": 4, "chi": 16, "geom": "star"}},
    )
    return model


@pytest.mark.parametrize(
    "bath_placement,disconnected_strategy,degree",
    [
        ("attach", "weak_link", None),
        ("attach", "join", 1),
        ("attach", "join", 4),
        ("joint", "weak_link", None),
        ("joint", "join", 1),
        ("joint", "join", 4),
    ],
)
def test_build_disconnected_system(bath_placement, disconnected_strategy, degree):
    model = _disconnected_bath_model()
    options = {"disconnected_strategy": disconnected_strategy}
    if degree is not None:
        options["degree"] = degree

    result = MethodBuilder(model, Unitary(bath_placement=bath_placement)).build(topology_options=options)
    expected_system = {"a0", "a1", "b0", "b1"}
    assert expected_system.issubset(result.site_map.keys())
    assert result.topology.tree.nleaves() == result.capacity.tree.nleaves()

    A_ttn = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A_ttn.set_state([0] * result.system_modes.nmodes())
    h = pyttn.sop_operator(result.generator, A_ttn, result.system_modes)
    op = pyttn.site_operator(pyttn.sOP("sz", result.site_map["a0"]), result.system_modes)
    mel = pyttn.matrix_element(A_ttn)
    sweep = pyttn.tdvp(A_ttn, h, krylov_dim=16)
    sweep.dt = 0.05
    sweep.coefficient = -1.0j

    Sz0 = np.real(mel(op, A_ttn, A_ttn))
    sweep.step(A_ttn, h)
    Sz1 = np.real(mel(op, A_ttn, A_ttn))
    assert Sz0 == pytest.approx(1.0)
    assert Sz1 < Sz0


def _flat_band(w, W=10.0, gamma=1.0):
    return np.pi * np.where(np.abs(w / W) < 1, gamma * np.sqrt(1 - (w / W) ** 2) / (np.pi * W), 0) * 10


def _split_fermionic_model(Nb=3, attachment="branch", ordering="filled_first", W=10.0, eps=-0.1):
    sysinfo = SystemInfo()
    sysinfo["c"] = pyttn.fermion_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(eps * b.fop("n", "c")))

    bath = FermionicBath(_flat_band, beta=None)
    coupling = OperatorBuilder()
    decomp_f = OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="+"))
    decomp_e = OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="-"))
    params = {"decomposition": (decomp_f, decomp_e), "channels": "filled_empty", "Ef": 0.0, "attachment": attachment, "ordering": ordering, "chi0": 4, "chi": 8, "geom": "star"}
    model.add_bath(bath, BathCoupling(coupling.wrap(coupling.fop("cdag", "c")), coupling.wrap(coupling.fop("c", "c"))), tag="lead", params=params)
    return model, coupling


def _run_one_step(result, coupling, dt=0.01):
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.set_state([1] + [0] * (result.system_modes.nmodes() - 1))
    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    mel = pyttn.matrix_element(A)
    n_op = result.jordan_wigner(coupling.wrap(coupling.fop("n", "c")))
    n_compiled = pyttn.sop_operator(n_op.compile(result.site_map, len(result.site_map)), A, result.system_modes)

    n0 = np.real(mel(n_compiled, A))
    sweep = pyttn.tdvp(A, h, krylov_dim=8)
    sweep.dt, sweep.coefficient = dt, -1.0j
    sweep.step(A, h)
    n1 = np.real(mel(n_compiled, A))
    return n0, n1


def test_split_bath_requires_fermionic_bath():
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(DELTA * b.op("sx", "spin")))
    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    params = {"decomposition": OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC), "channels": "filled_empty", "chi0": 4, "chi": 16}
    model.add_bath(bath, coupling.wrap(coupling.op("sz", "spin")), tag="phonon", params=params)
    with pytest.raises(ValueError):
        MethodBuilder(model, "unitary").build(jordan_wigner_ordering="tree")


def test_fermionic_model_without_jw_ordering_raises():
    model, _ = _split_fermionic_model()
    with pytest.raises(ValueError):
        MethodBuilder(model, "unitary").build()


def test_fermionic_model_auto_jw_ordering_not_implemented():
    model, _ = _split_fermionic_model()
    with pytest.raises(NotImplementedError):
        MethodBuilder(model, "unitary").build(jordan_wigner_ordering="auto")


def test_jordan_wigner_on_non_fermionic_build_raises():
    model = _spin_boson_model()
    result = MethodBuilder(model, "unitary").build()
    b = OperatorBuilder()
    with pytest.raises(ValueError):
        result.jordan_wigner(b.wrap(b.op("sz", "spin")))


def test_split_bath_branch_attachment_runs_dynamics():
    model, coupling = _split_fermionic_model(attachment="branch")
    result = MethodBuilder(model, "unitary").build(chi=(4, 8), jordan_wigner_ordering="tree")

    assert result.trace_state is None
    assert result.jordan_wigner_ordering is not None
    assert result.system_info is not None

    n0, n1 = _run_one_step(result, coupling)
    assert n0 == pytest.approx(1.0)
    assert n1 < n0
    assert n1 == pytest.approx(1.0, abs=1e-2)  # small dt, should barely have decayed


@pytest.mark.parametrize("ordering", ["filled_first", "interleaved"])
def test_split_bath_merge_attachment_matches_branch(ordering):
    model_branch, coupling_branch = _split_fermionic_model(attachment="branch")
    result_branch = MethodBuilder(model_branch, "unitary").build(chi=(4, 8), jordan_wigner_ordering="tree")
    n0_branch, n1_branch = _run_one_step(result_branch, coupling_branch)

    model_merge, coupling_merge = _split_fermionic_model(attachment="merge", ordering=ordering)
    result_merge = MethodBuilder(model_merge, "unitary").build(chi=(4, 8), jordan_wigner_ordering="tree")
    n0_merge, n1_merge = _run_one_step(result_merge, coupling_merge)

    assert n0_merge == pytest.approx(n0_branch, abs=1e-8)
    assert n1_merge == pytest.approx(n1_branch, abs=1e-8)


def test_split_bath_merge_custom_ordering():
    ordering = [("empty", 0), ("filled", 0), ("empty", 1), ("filled", 1), ("empty", 2), ("filled", 2)]
    model, coupling = _split_fermionic_model(attachment="merge", ordering=ordering)
    result = MethodBuilder(model, "unitary").build(chi=(4, 8), jordan_wigner_ordering="tree")

    # leaf order should be "c" (system) followed by lead_0..lead_5 in the custom order
    assert result.topology.leaf_order() == ["c"] + [f"lead_{i}" for i in range(6)]

    n0, n1 = _run_one_step(result, coupling)
    assert n0 == pytest.approx(1.0)
    assert n1 < n0


def test_split_bath_merge_invalid_ordering_raises():
    model, _ = _split_fermionic_model(attachment="merge", ordering="bogus")
    with pytest.raises(ValueError):
        MethodBuilder(model, "unitary").build(jordan_wigner_ordering="tree")


def test_split_bath_channels_requires_fermionic_bath_object():
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(DELTA * b.op("sx", "spin")))
    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    params = {"decomposition": OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC), "channels": "filled_empty"}
    model.add_bath(bath, coupling.wrap(coupling.op("sz", "spin")), tag="phonon", params=params)
    with pytest.raises(ValueError):
        MethodBuilder(model, "unitary").build(jordan_wigner_ordering="tree")


def test_jordan_wigner_ordering_explicit_matches_tree_ordering():
    model, coupling = _split_fermionic_model(attachment="branch")
    result_tree = MethodBuilder(model, "unitary").build(chi=(4, 8), jordan_wigner_ordering="tree")
    explicit_ordering = result_tree.topology.leaf_order()

    model2, coupling2 = _split_fermionic_model(attachment="branch")
    result_explicit = MethodBuilder(model2, "unitary").build(chi=(4, 8), jordan_wigner_ordering=explicit_ordering)

    n0_tree, n1_tree = _run_one_step(result_tree, coupling)
    n0_explicit, n1_explicit = _run_one_step(result_explicit, coupling2)
    assert n0_explicit == pytest.approx(n0_tree)
    assert n1_explicit == pytest.approx(n1_tree)


def _expfit_fermionic_model(K=1, W=10.0, eps=-0.1):
    sysinfo = SystemInfo()
    sysinfo["c"] = pyttn.fermion_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(eps * b.fop("n", "c")))

    bath = FermionicBath(_flat_band, beta=None)
    coupling = OperatorBuilder()
    nstep = 200
    decomp = ESPRITDecomposition(K=K, tmax=nstep * 0.025, Nt=nstep)
    params = {"decomposition": decomp, "Ef": 0.0, "attachment": "branch", "chi0": 4, "chi": 8}
    model.add_bath(bath, BathCoupling(coupling.wrap(coupling.fop("cdag", "c")), coupling.wrap(coupling.fop("c", "c"))), tag="lead", params=params)
    return model, coupling


# ---------------------------------------------------------------------------
# Dense component-form fermionic HEOM reference (exact for a fitted bath).
#
# Each channel-sigma pole (eta, nu) of C^sigma(t) = sum_k eta_k e^{-nu_k t}
# spawns two hierarchy indices (conjugate-pole doubling): (nu, sigma, alpha=eta,
# beta=0) for left insertions and (conj nu, sigma-bar, alpha=0, beta=conj eta)
# for right insertions.  The fermionic hierarchy is finite (occupation 0/1 per
# index), so this reference is exact given the fit; the pseudomode master
# equation for the same fit is exactly equivalent, so one reference serves both
# methods.
# ---------------------------------------------------------------------------

_c2 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
_cd2 = _c2.T.copy()
_n2 = _cd2 @ _c2


def _heom_reference_indices(dkp, zkp, dkm, zkm):
    idx = []
    for d, z in zip(dkp, zkp):
        idx.append((z, "+", d, 0.0))
        idx.append((np.conj(z), "-", 0.0, np.conj(d)))
    for d, z in zip(dkm, zkm):
        idx.append((z, "-", d, 0.0))
        idx.append((np.conj(z), "+", 0.0, np.conj(d)))
    return idx


def _heom_reference_dynamics(ed, indices, tlist, nd0=0):
    """Exact nd(t), trace(t) for the single-mode impurity + fitted bath."""
    from scipy.linalg import expm

    NJ = len(indices)
    dim = 4 * (2 ** NJ)
    L = np.zeros((dim, dim), dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    def LK(A):
        return np.kron(A, I2)

    def RK(A):
        return np.kron(I2, A.T)

    def dop(sigma):
        return _cd2 if sigma == "+" else _c2

    Lsys = -1.0j * (LK(ed * _n2) - RK(ed * _n2))
    for s in range(2 ** NJ):
        members = [j for j in range(NJ) if (s >> j) & 1]
        n = len(members)
        M = Lsys.copy()
        for j in members:
            M = M - indices[j][0] * np.eye(4)
        L[4 * s:4 * s + 4, 4 * s:4 * s + 4] += M
        for j in range(NJ):
            if (s >> j) & 1:
                continue
            _, sig, _, _ = indices[j]
            sgn = (-1) ** sum(1 for jp in members if jp > j)
            dbar = dop("-" if sig == "+" else "+")
            m = n + 1
            A = -1.0j * sgn * (LK(dbar) + ((-1) ** m) * RK(dbar))
            sp = s | (1 << j)
            L[4 * s:4 * s + 4, 4 * sp:4 * sp + 4] += A
        for j in members:
            _, sig, alpha, beta = indices[j]
            others = [jp for jp in members if jp != j]
            sgn = (-1) ** sum(1 for jp in others if jp > j)
            dj = dop(sig)
            m = n - 1
            C = -1.0j * sgn * (alpha * LK(dj) - ((-1) ** m) * beta * RK(dj))
            sm = s & ~(1 << j)
            L[4 * s:4 * s + 4, 4 * sm:4 * sm + 4] += C

    v = np.zeros(dim, dtype=np.complex128)
    rho0 = np.zeros((2, 2), dtype=np.complex128)
    rho0[nd0, nd0] = 1.0
    v[0:4] = rho0.flatten()
    P = expm(L * (tlist[1] - tlist[0]))
    nd = np.zeros(len(tlist))
    tr = np.zeros(len(tlist), dtype=np.complex128)
    for it in range(len(tlist)):
        if it > 0:
            v = P @ v
        r0 = v[0:4].reshape(2, 2)
        nd[it] = np.real(np.trace(_n2 @ r0))
        tr[it] = np.trace(r0)
    return nd, tr


def _dense_liouville_dynamics(result, tlist, nfilled):
    """Propagate a built Liouville-space generator densely; return nd(t), tr(t)."""
    from scipy.linalg import expm

    from pyttn.ttnpp import convert_to_dense

    method = result.method.value if hasattr(result, "method") else None
    G = -1.0j * np.asarray(convert_to_dense(result.generator, result.system_modes))
    site_map = result.site_map
    nmode = len(site_map)
    dim = 2 ** nmode
    idx_c = site_map["c"]
    assert site_map["c~"] == idx_c + 1

    pairI = np.array([1, 0, 0, -1.0j])
    pair0 = np.array([1, 0, 0, 0.0])
    pairF = np.array([0, 0, 0, -1.0j])
    vac4 = np.array([1, 0, 0, 0.0])

    leaf_order = result.topology.leaf_order()
    tvec = np.array([1.0], dtype=np.complex128)
    ivec = np.array([1.0], dtype=np.complex128)
    bidx = 0
    pseudomode = method == "pseudomode" if method is not None else None
    for lab in leaf_order:
        if lab == "c":
            tvec, ivec = np.kron(tvec, pairI), np.kron(ivec, pair0)
        else:
            if pseudomode:
                tvec = np.kron(tvec, pairI)
                ivec = np.kron(ivec, pairF if bidx < nfilled else pair0)
            else:
                tvec = np.kron(tvec, vac4)
                ivec = np.kron(ivec, vac4)
            bidx += 1

    ndiag = np.zeros(dim)
    for x in range(dim):
        ndiag[x] = (x >> (nmode - 1 - idx_c)) & 1

    P = expm(G * (tlist[1] - tlist[0]))
    v = ivec.astype(np.complex128)
    nd = np.zeros(len(tlist))
    tr = np.zeros(len(tlist), dtype=np.complex128)
    for it in range(len(tlist)):
        if it > 0:
            v = P @ v
        nd[it] = np.real(tvec.conj() @ (ndiag * v))
        tr[it] = tvec.conj() @ v
    return nd, tr


@pytest.mark.parametrize("method", ["heom", "pseudomode"])
def test_fermionic_liouville_generator_matches_dense_reference(method):
    # Machine-precision check of the full builder pipeline (SuperOp promotion,
    # split bath, fermionic generator, Jordan-Wigner) against the exact dense
    # component-form hierarchy dynamics for the same correlation-function fit.
    K, eps = 1, -0.5
    model, _ = _expfit_fermionic_model(K=K, eps=eps)
    result = MethodBuilder(model, method).build(jordan_wigner_ordering="tree")

    bath = FermionicBath(_flat_band, beta=None)
    nstep = 200
    dkp, zkp = bath.expfit(ESPRITDecomposition(K=K, tmax=nstep * 0.025, Nt=nstep), Ef=0.0, sigma="+")
    dkm, zkm = bath.expfit(ESPRITDecomposition(K=K, tmax=nstep * 0.025, Nt=nstep), Ef=0.0, sigma="-")

    tlist = np.arange(0.0, 2.05, 0.1)
    nd_ref, tr_ref = _heom_reference_dynamics(eps, _heom_reference_indices(dkp, zkp, dkm, zkm), tlist)

    class _R:
        pass

    shim = _R()
    shim.generator = result.generator
    shim.system_modes = result.system_modes
    shim.site_map = result.site_map
    shim.topology = result.topology
    from pyttn.oqs.method_builder.base import Method as _Method

    shim.method = _Method.HEOM if method == "heom" else _Method.PSEUDOMODE
    nd, tr = _dense_liouville_dynamics(shim, tlist, nfilled=K)

    assert np.max(np.abs(tr - 1.0)) < 1e-10
    assert np.max(np.abs(tr_ref - 1.0)) < 1e-10
    assert np.max(np.abs(nd - nd_ref)) < 1e-10


@pytest.mark.parametrize("method", ["unitary", "liouville_unitary"])
def test_split_discrete_fermionic_bath_initial_product_state(method):
    # The split discretised bath hands back its own Fermi-sea vectors, so a caller does not
    # have to know that a Liouville leaf pairs a mode with its tilde partner (dimension 4,
    # occupied index 3) while a Hilbert-space leaf does not (dimension 2, occupied index 1).
    # Check those vectors build exactly the state the explicit construction does.
    Nb, eps = 3, -0.5
    model, _ = _split_fermionic_model(Nb=Nb, eps=eps)
    result = MethodBuilder(model, method).build(chi=(4, 16), jordan_wigner_ordering="tree")
    leaves = result.topology.leaf_order()

    def occupied(label):
        return label.startswith("lead_") and int(label.split("_")[1]) < Nb

    occ_index = 3 if method == "liouville_unitary" else 1
    explicit = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    explicit.set_state([occ_index if occupied(label) else 0 for label in leaves])

    d = 4 if method == "liouville_unitary" else 2
    vacuum = np.zeros(d, dtype=np.complex128)
    vacuum[0] = 1.0
    vecs = iter(result.baths["lead"].initial_product_state(method=method))
    from_bath = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    from_bath.set_product([vacuum.copy() if label == "c" else next(vecs) for label in leaves])

    mel = pyttn.matrix_element(explicit)
    assert np.abs(mel(explicit, from_bath)) == pytest.approx(1.0, abs=1e-12)


def test_split_discrete_fermionic_bath_initial_product_state_methods():
    # tedopa shares the Hilbert-space branch with unitary (a completely filled or completely
    # empty channel is invariant under the star-to-chain rotation), and an unrecognised method
    # must not silently fall through to one of the conventions.
    model, _ = _split_fermionic_model(Nb=3)
    result = MethodBuilder(model, "unitary").build(chi=(4, 16), jordan_wigner_ordering="tree")
    bath = result.baths["lead"]

    for a, b in zip(bath.initial_product_state(method="unitary"), bath.initial_product_state(method="tedopa")):
        assert np.array_equal(a, b)

    # the discretised Liouville bath uses the plain vectorisation, not the phased superfermion
    # one the exponential-fit baths use, so its occupied vector is (0,0,0,1) rather than (0,0,0,-i)
    liouville = bath.initial_product_state(method="liouville_unitary")
    assert np.array_equal(liouville[0], np.array([0, 0, 0, 1], dtype=np.complex128))
    assert np.array_equal(liouville[-1], np.array([1, 0, 0, 0], dtype=np.complex128))

    with pytest.raises(RuntimeError, match="Unknown method argument"):
        bath.initial_product_state(method="pseudomode")


def _hopping_chain_model(nsite=3, hopping=0.3, bath=None):
    """A fermionic chain with hopping - the terms that need Jordan-Wigner strings."""
    sysinfo = SystemInfo({f"c_{i}": pyttn.fermion_mode() for i in range(nsite)})
    b = OperatorBuilder()
    expr = -0.5 * b.fop("n", "c_0")
    for i in range(1, nsite):
        expr = expr + -0.5 * b.fop("n", f"c_{i}")
    for i in range(nsite - 1):
        expr = expr + hopping * b.fop("cdag", f"c_{i}") * b.fop("c", f"c_{i+1}")
        expr = expr + hopping * b.fop("cdag", f"c_{i+1}") * b.fop("c", f"c_{i}")
    return OQSModel(system_info=sysinfo, system_generator=b.wrap(expr).to_lCSOP())


@pytest.mark.parametrize("nsite", [2, 3])
def test_closed_liouville_conserves_trace_with_fermionic_hopping(nsite):
    # A fermionic system with no bath at all still needs the Jordan-Wigner transformation.
    # Deciding that from the baths alone leaves the generator untransformed, which costs
    # nothing for parity-even terms (n_i, n_i n_j) but gets fermionic hopping wrong - the
    # trace then runs away, by ~80% within t=2 for this model.
    result = MethodBuilder(_hopping_chain_model(nsite), LiouvilleUnitary(representation="paired")).build(chi=(8, 32), jordan_wigner_ordering="tree")
    assert result.jordan_wigner_ordering is not None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    state = [0] * result.system_modes.nmodes()
    state[0] = 3                                   # one orbital occupied
    A.set_state(state)

    L = pyttn.sop_operator(result.generator, A, result.system_modes)
    ref = result.trace_state
    mel = pyttn.matrix_element(A)
    sweep = pyttn.tdvp(A, L, krylov_dim=16)
    sweep.dt, sweep.coefficient = 0.02, -1.0j

    traces = [np.real(mel(ref, A))]
    for _ in range(50):
        sweep.step(A, L)
        traces.append(np.real(mel(ref, A)))
    # closed-system Liouville dynamics conserves the trace identically
    assert np.max(np.abs(np.array(traces) - 1.0)) < 1e-10


def test_fermionic_system_with_bosonic_bath_is_jordan_wigner_transformed():
    # The Jordan-Wigner decision must consider the system, not only the baths: a fermionic
    # impurity coupled to a phonon bath has no fermionic bath but still needs the strings.
    sysinfo = SystemInfo({f"c_{i}": pyttn.fermion_mode() for i in range(2)})
    b = OperatorBuilder()
    expr = (-0.5 * b.fop("n", "c_0") - 0.5 * b.fop("n", "c_1")
            + 0.3 * b.fop("cdag", "c_0") * b.fop("c", "c_1")
            + 0.3 * b.fop("cdag", "c_1") * b.fop("c", "c_0"))
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(expr).to_lCSOP())

    coupling = OperatorBuilder()
    model.add_bath(BosonicBath(_spectral_density, beta=None),
                   coupling.wrap(coupling.fop("n", "c_0")).to_lCSOP(), tag="ph",
                   params={"decomposition": ESPRITDecomposition(K=2, tmax=2.0, Nt=33),
                           "degree": 2, "chi0": 8, "chi": 16})

    result = MethodBuilder(model, "heom").build(chi=(8, 16), jordan_wigner_ordering="tree")
    assert result.jordan_wigner_ordering is not None


def test_fermionic_liouville_unitary_matches_unitary():
    # The same discretised split fermionic bath propagated in Hilbert space and
    # in the doubled (Liouville) space must give identical occupations.  The
    # Liouville path exercises SuperOp.right on fermionic hopping terms, whose
    # transpose requires the product-reversal sign.
    Nb = 3
    eps = -0.5
    dt = 0.05

    # both runs use bond dimensions large enough to be exact, so they agree to the integrator's accuracy
    model, coupling = _split_fermionic_model(Nb=Nb, eps=eps)
    model.bath("lead").params.update(chi0=64, chi=64)
    result = MethodBuilder(model, "unitary").build(chi=64, jordan_wigner_ordering="tree")
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    state = [0] * result.system_modes.nmodes()
    for i, lab in enumerate(result.topology.leaf_order()):
        if lab.startswith("lead_") and int(lab.split("_")[1]) < Nb:
            state[i] = 1
    A.set_state(state)
    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    n_op = result.jordan_wigner(coupling.wrap(coupling.fop("n", "c")))
    n_comp = pyttn.sop_operator(n_op.compile(result.site_map, len(result.site_map)), A, result.system_modes)
    mel = pyttn.matrix_element(A)
    sweep = pyttn.tdvp(A, h, krylov_dim=12)
    sweep.dt, sweep.coefficient = dt, -1.0j
    n_hilbert = [np.real(mel(n_comp, A))]
    for _ in range(3):
        sweep.step(A, h)
        n_hilbert.append(np.real(mel(n_comp, A)))

    model2, _ = _split_fermionic_model(Nb=Nb, eps=eps)
    model2.bath("lead").params.update(chi0=64, chi=64)
    result2 = MethodBuilder(model2, LiouvilleUnitary(representation="paired")).build(chi=64, jordan_wigner_ordering="tree")
    A2 = pyttn.ttn(result2.topology.tree, result2.capacity.tree, dtype=np.complex128)
    prod = []
    for lab in result2.topology.leaf_order():
        occ = 1 if (lab.startswith("lead_") and int(lab.split("_")[1]) < Nb) else 0
        v = np.zeros((2, 2), dtype=np.complex128)
        v[occ, occ] = 1.0
        prod.append(v.flatten())
    A2.set_product(prod)
    h2 = pyttn.sop_operator(result2.generator, A2, result2.system_modes)
    op2 = pyttn.site_operator(pyttn.sOP("n", result2.site_map["c"]), result2.system_modes)
    mel2 = pyttn.matrix_element(A2)
    ref2 = result2.trace_state
    sweep2 = pyttn.tdvp(A2, h2, krylov_dim=12)
    sweep2.dt, sweep2.coefficient = dt, -1.0j
    n_liouville = [np.real(mel2(op2, A2, ref2))]
    for _ in range(3):
        sweep2.step(A2, h2)
        n_liouville.append(np.real(mel2(op2, A2, ref2)))

    # the two representations truncate differently at finite bond dimension, so
    # agreement is to projection error, not machine precision; a transpose sign
    # error would show up at O(1)
    assert np.max(np.abs(np.array(n_hilbert) - np.array(n_liouville))) < 1e-4


def test_fermionic_methods_track_unitary_at_short_time():
    # Unitary (discretised split bath, Fermi-sea initial state), HEOM and
    # pseudomode traces of the impurity occupation should agree at short times.
    eps = -0.5
    traces = {}

    for method in ("unitary", "heom", "pseudomode"):
        if method == "unitary":
            Nb = 4
            model, coupling = _split_fermionic_model(Nb=Nb, eps=eps)
            result = MethodBuilder(model, "unitary").build(chi=(4, 12), jordan_wigner_ordering="tree")
            A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
            state = [0] * result.system_modes.nmodes()
            for i, lab in enumerate(result.topology.leaf_order()):
                if lab.startswith("lead_") and int(lab.split("_")[1]) < Nb:
                    state[i] = 1
            A.set_state(state)
            h = pyttn.sop_operator(result.generator, A, result.system_modes)
            n_op = result.jordan_wigner(coupling.wrap(coupling.fop("n", "c")))
            n_comp = pyttn.sop_operator(n_op.compile(result.site_map, len(result.site_map)), A, result.system_modes)
            mel = pyttn.matrix_element(A)

            def measure():
                return np.real(mel(n_comp, A))
        else:
            model, _ = _expfit_fermionic_model(K=2, eps=eps)
            result = MethodBuilder(model, method).build(chi=(4, 12), jordan_wigner_ordering="tree")
            A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
            raw_bath = result.baths["lead"]
            product = [np.array([1, 0, 0, 0], dtype=np.complex128)] + raw_bath.initial_product_state(method=method)
            A.set_product(product)
            h = pyttn.sop_operator(result.generator, A, result.system_modes)
            op = pyttn.site_operator(pyttn.sOP("n", result.site_map["c"]), result.system_modes)
            mel = pyttn.matrix_element(A)
            ref = result.trace_state

            def measure():
                return np.real(mel(op, A, ref))

        sweep = pyttn.tdvp(A, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=8)
        sweep.dt = 0.05
        sweep.coefficient = -1.0j

        nvals = np.zeros(4)
        nvals[0] = measure()
        for i in range(3):
            sweep.step(A, h)
            nvals[i + 1] = measure()
        traces[method] = nvals

    assert traces["unitary"][0] == pytest.approx(0.0, abs=1e-10)
    assert np.max(np.abs(traces["heom"] - traces["pseudomode"])) < 1e-2
    assert np.max(np.abs(traces["heom"] - traces["unitary"])) < 1e-2


def _spin_boson_model_with_delta(delta):
    """A variant of _spin_boson_model with a different system Hamiltonian (delta in
    place of the module-level DELTA) but the same system_info/bath - used to exercise
    MethodBuilder.build_generator's 'same tree, different system Hamiltonian' workflow."""
    sysinfo = SystemInfo()
    sysinfo["spin"] = tls_mode()

    b = OperatorBuilder()
    H = b.wrap(delta * b.op("sx", "spin") + EPS * b.op("sz", "spin")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)

    bath = BosonicBath(_spectral_density, beta=None)
    coupling = OperatorBuilder()
    A = coupling.wrap(coupling.op("sz", "spin")).to_lCSOP()
    model.add_bath(
        bath, A, tag="phonon",
        params={"unitary": {"decomposition": OrthopolDiscretisation(16, bath.find_wmin(8 * WC), 8 * WC), "degree": 2, "chi0": 4, "chi": 16, "geom": "star"}},
    )
    return model


def _run_sz_trajectory(result, nstep=8, dt=0.05):
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(result.system_modes.nmodes())])
    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    op = pyttn.site_operator(pyttn.sOP("sz", result.site_map["spin"]), result.system_modes)
    mel = pyttn.matrix_element(A)
    sweep = pyttn.tdvp(A, h, krylov_dim=16)
    sweep.dt = dt
    sweep.coefficient = -1.0j

    vals = [np.real(mel(op, A, A))]
    for _ in range(nstep):
        sweep.step(A, h)
        vals.append(np.real(mel(op, A, A)))
    return np.array(vals)


def _rlm_hybridisation(w, W=4.0, Gamma=1.0):
    return np.where(np.abs(w / W) < 1, Gamma * np.sqrt(np.maximum(W**2 - w**2, 0.0)) / W, 0.0)


def _rlm_model(K, eps, beta, W=4.0, tmax=1.5, nstep=30):
    """The resonant level model: a single spinless fermionic level coupled to one
    continuous lead, declared through the labelled OQS interface."""
    sysinfo = SystemInfo()
    sysinfo["c"] = pyttn.fermion_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(eps * b.fop("n", "c")))

    bath = FermionicBath(lambda w: _rlm_hybridisation(w, W=W), beta=beta)
    coupling = OperatorBuilder()
    params = {"decomposition": ESPRITDecomposition(K=K, tmax=tmax, Nt=nstep), "Ef": 0.0, "attachment": "branch", "chi0": 8, "chi": 16}
    model.add_bath(bath, BathCoupling(coupling.wrap(coupling.fop("cdag", "c")), coupling.wrap(coupling.fop("c", "c"))), tag="lead", params=params)
    return model


def _rlm_exact_occupation(times, eps, beta, Ef=0.0, W=4.0, N=1500):
    """Exact impurity occupation of the resonant level model, from the single-particle
    Hamiltonian of a finely discretised lead.  The model is quadratic, so this is exact
    up to the discretisation.  FermionicBath defines
    C^sigma(t) = (1/pi) int dw J(w) f_F(sigma beta (w - Ef)) e^{sigma i w t},
    which the discretised lead reproduces with g_k^2 = J(w_k) dw / pi - so both
    calculations describe the same physical model."""
    edges = np.linspace(-W, W, N + 1)
    w = 0.5 * (edges[1:] + edges[:-1])
    g = np.sqrt(_rlm_hybridisation(w, W=W) * np.diff(edges) / np.pi)

    h = np.diag(np.concatenate(([eps], w)))
    h[0, 1:], h[1:, 0] = g, g
    evals, U = np.linalg.eigh(h)

    # C(t) = e^{iht} C(0) e^{-iht} with C_ij = <c_i^dag c_j>; in the eigenbasis this is
    # a sum of oscillations at the eigenvalue differences, weighted by A.
    C0 = np.concatenate(([0.0], 0.5 * (1.0 - np.tanh(0.5 * beta * (w - Ef)))))
    A = np.outer(U[0, :], U[0, :]) * ((U.T * C0) @ U)
    dE = evals[:, None] - evals[None, :]
    return np.array([np.real(np.sum(A * np.exp(1j * dE * t))) for t in times])


@pytest.mark.parametrize("method", ["heom", "pseudomode"])
def test_resonant_level_model_matches_exact_dynamics(method):
    # End-to-end physics check: the resonant level model is exactly solvable, so the
    # occupation the fermionic HEOM/pseudomode generators produce can be compared
    # against the free-fermion result rather than against each other.  The residual is
    # dominated by the K-term fit of the lead correlation function, so the tolerance is
    # loose - what this test guards is that the generator, the superfermion initial
    # state and the trace state together reproduce the right dynamics at all.
    K, eps, beta, W, dt, nstep = 3, 0.3, 2.0, 4.0, 0.05, 30
    result = MethodBuilder(_rlm_model(K, eps, beta, W=W, tmax=dt * nstep, nstep=nstep), method).build(chi=(8, 16), jordan_wigner_ordering="tree")

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    bath_vecs = iter(result.baths["lead"].initial_product_state(method=method))
    empty = np.array([1, 0, 0, 0], dtype=np.complex128)
    A.set_product([empty if label == "c" else next(bath_vecs) for label in result.topology.leaf_order()])

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    n_op = pyttn.site_operator(pyttn.sOP("n", result.site_map["c"]), result.system_modes)
    mel = pyttn.matrix_element(A)
    ref = result.trace_state

    sweep = pyttn.tdvp(A, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=8)
    sweep.dt, sweep.coefficient = dt, -1.0j
    sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = 1e-6, 1e-4, 0

    nd = np.zeros(nstep + 1)
    trace = np.zeros(nstep + 1)
    nd[0], trace[0] = np.real(mel(n_op, A, ref)), np.real(mel(ref, A))
    for i in range(nstep):
        sweep.step(A, h)
        nd[i + 1], trace[i + 1] = np.real(mel(n_op, A, ref)), np.real(mel(ref, A))

    exact = _rlm_exact_occupation(np.arange(nstep + 1) * dt, eps, beta, W=W)

    assert nd[0] == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(nd - exact)) < 2.5e-2
    # the trace is conserved identically by HEOM; pseudomode's mode mixing loses a little
    assert np.max(np.abs(trace - 1.0)) < (1e-4 if method == "heom" else 1e-2)


def test_build_generator_reuses_topology_and_site_map():
    model0 = _spin_boson_model_with_delta(DELTA)
    result0 = MethodBuilder(model0, "unitary").build()

    model1 = _spin_boson_model_with_delta(2.0 * DELTA)
    result1 = MethodBuilder(model1, "unitary").build_generator(result0)

    # tree/site-map/backend reused as-is; only the generator differs
    assert result1.topology is result0.topology
    assert result1.capacity is result0.capacity
    assert result1.site_map == result0.site_map
    assert result1.backend == result0.backend
    assert result1.generator.nmodes() == result0.generator.nmodes()


def test_build_generator_runs_different_dynamics_on_same_tree():
    model0 = _spin_boson_model_with_delta(DELTA)
    result0 = MethodBuilder(model0, "unitary").build()

    model1 = _spin_boson_model_with_delta(4.0 * DELTA)
    result1 = MethodBuilder(model1, "unitary").build_generator(result0)

    sz0 = _run_sz_trajectory(result0)
    sz1 = _run_sz_trajectory(result1)

    # both trajectories stay physical (bounded magnetisation) ...
    assert np.all(np.abs(sz0) <= 1.0 + 1e-6)
    assert np.all(np.abs(sz1) <= 1.0 + 1e-6)
    # ... but a genuinely different system Hamiltonian on the same tree gives a
    # genuinely different trajectory - confirming build_generator actually swapped H.
    assert np.max(np.abs(sz0 - sz1)) > 1e-3


def test_build_generator_heom_rebuilds_baths_and_reuses_trace_state():
    model0 = _spin_boson_model()
    result0 = MethodBuilder(model0, "heom").build()

    sysinfo = model0.system_info
    b = OperatorBuilder()
    H1 = b.wrap(2.0 * DELTA * b.op("sx", "spin")).to_lCSOP()
    model1 = OQSModel(system_info=sysinfo, system_generator=H1)
    spec0 = model0.baths[0]
    model1.add_bath(spec0.bath, spec0.channels[0].Sp, tag=spec0.tag, params=spec0.params)

    result1 = MethodBuilder(model1, "heom").build_generator(result0)

    assert result1.topology is result0.topology
    assert result1.trace_state is result0.trace_state
    # the bath is rebuilt from the current options, with the same modes as the tree it is compiled on
    assert result1.baths["phonon"].mode_dims == result0.baths["phonon"].mode_dims
    assert result1.baths["phonon"]._composite_modes == result0.baths["phonon"]._composite_modes

    A = pyttn.ttn(result1.topology.tree, result1.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(result1.system_modes.nmodes())])
    mel = pyttn.matrix_element(A, result1.trace_state)
    assert np.real(mel(A, result1.trace_state)) == pytest.approx(1.0, abs=1e-8)


def test_build_records_backend_default():
    model = _spin_boson_model()
    result = MethodBuilder(model, "unitary").build()
    assert result.backend == "blas"


def test_build_cuda_backend_reaches_trace_state_construction():
    model = _spin_boson_model()
    if "cuda" in pyttn.available_backends():
        # A CUDA build is available - backend="cuda" should thread all the way through to a
        # genuinely CUDA-backed trace state (not silently fall back to "blas").
        result = MethodBuilder(model, "heom").build(backend="cuda")
        assert result.backend == "cuda"
        assert result.trace_state.backend() == "cuda"
    else:
        # No CUDA build is available in this environment; requesting backend="cuda" should
        # still reach the trace-state ttn(...) construction (proving the flag is threaded
        # through MethodBuilder.build) and fail there with a clear backend error rather than
        # silently building on "blas".
        with pytest.raises(RuntimeError):
            MethodBuilder(model, "heom").build(backend="cuda")


def test_liouville_build_rekeys_user_operator_dictionary():
    """User operators on a generic_mode, given through a LabelledOperatorDictionary, reach the Liouville generator (with their
    transposes on the tilde mode) and observables, keyed by the build's own mode ordering."""
    from pyttn import boson_mode, generic_mode, site_operator
    from pyttn.simulation import compile_operator
    from pyttn.ttns.sop import LabelledOperatorDictionary, OperatorDictionary

    sysinfo = SystemInfo()
    sysinfo["res"] = boson_mode(3)
    sysinfo["q"] = generic_mode(3)
    h = np.array([[0.0, 1.0j, 0.0], [-1.0j, 0.5, 2.0], [0.0, 2.0, 1.0]], dtype=complex)
    raw = OperatorDictionary(2)
    raw.insert(1, "h", site_operator(np.ascontiguousarray(h), optype="matrix", mode=1))
    opdict = LabelledOperatorDictionary(raw)

    b = OperatorBuilder()
    H = b.wrap(b.op("h", "q") + 0.3 * b.op("n", "res") + 0.1 * b.op("h", "q") * b.op("q", "res")).to_lCSOP()
    model = OQSModel(system_info=sysinfo, system_generator=H)
    coupling = OperatorBuilder()
    model.add_bath(BosonicBath(_spectral_density, beta=None), coupling.wrap(coupling.op("h", "q")).to_lCSOP(), tag="phonon",
                   params={"decomposition": ESPRITDecomposition(K=2, tmax=2.4, Nt=49), "degree": 2, "chi0": 4, "chi": 8})
    result = MethodBuilder(model, "heom").build(chi=(4, 8), opdict=opdict)

    ket = result.opdict.site_dictionary(result.site_map["q"])
    bra = result.opdict.site_dictionary(result.site_map["q~"])
    assert np.allclose(np.array(ket["h"].todense()), h)
    assert np.allclose(np.array(bra["h~"].todense()), h.T)

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    rho_q = np.diag([0.2, 0.5, 0.3]).astype(complex)
    rho_q[0, 1], rho_q[1, 0] = 0.1j, -0.1j
    rho_res = np.zeros((3, 3), dtype=complex)
    rho_res[0, 0] = 1.0
    system = {"q": rho_q.flatten(), "res": rho_res.flatten()}
    A.set_product([np.ascontiguousarray(system[label] if label in system else result.method_leaf_state[label]) for label in result.topology.leaf_order()])

    pyttn.sop_operator(result.generator, A, result.system_modes, result.opdict)
    obs = compile_operator(b.wrap(b.op("h", "q")).to_lCSOP(), result, A=A, opdict=opdict)
    mel = pyttn.matrix_element(A, result.trace_state)
    assert np.isclose(mel(obs, A, result.trace_state), np.trace(h @ rho_q))


def test_build_generator_rejects_a_bath_that_no_longer_fits_the_tree():
    model = _spin_boson_model()
    builder = MethodBuilder(model, "unitary")
    previous = builder.build()
    model.bath("phonon").params["unitary"]["truncation"] = utils.DepthTruncation(2)
    with pytest.raises(ValueError, match="no longer has the modes"):
        builder.build_generator(previous)
