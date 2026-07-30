import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition, OrthopolDiscretisation
from pyttn.oqs.method_builder import Method, MethodBuilder
from pyttn.oqs.model import OQSModel
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.simulation.multiset_observable import multiset_observable, multiset_matrix_element

ALPHA, WC, S = 1.0, 5.0, 1
DELTA, EPS = 0.5, 0.3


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

    decomp = OrthopolDiscretisation(8, bath.find_wmin(8 * WC), 8 * WC)
    heom_decomp = ESPRITDecomposition(K=2, tmax=1.6, Nt=17)
    model.add_bath(bath, A, tag="phonon", params={
        "unitary": {"decomposition": decomp, "degree": 2, "chi0": 4, "chi": 8, "geom": "star"},
        "tedopa": {"decomposition": decomp, "degree": 1, "chi0": 4, "chi": 8},
        "pseudomode": {"decomposition": heom_decomp, "degree": 2, "chi0": 4, "chi": 8},
        "heom": {"decomposition": heom_decomp, "degree": 2, "chi0": 4, "chi": 8},
    })
    return model


def _prime(mel, A, nset):
    for i in range(nset):
        mel(A.slice(i))


# =============================================================================
# ms_ttn.set_product
# =============================================================================


def test_ms_ttn_set_product_single_index():
    topo = pyttn.ntreeBuilder.mlmctdh_tree([2, 2], 2, 4)
    A = pyttn.ms_ttn(3, topo, dtype=np.complex128)
    ps = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    A.set_product(1, ps)
    mel = pyttn.matrix_element(A)
    assert mel(A.slice(1)) == pytest.approx(1.0, abs=1e-10)
    assert mel(A.slice(0)) == pytest.approx(0.0, abs=1e-10)
    assert mel(A.slice(2)) == pytest.approx(0.0, abs=1e-10)


def test_ms_ttn_set_product_coeff_list():
    topo = pyttn.ntreeBuilder.mlmctdh_tree([2, 2], 2, 4)
    A = pyttn.ms_ttn(3, topo, dtype=np.complex128)
    bath_product = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
    coeff = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    A.set_product(coeff, [bath_product] * 3)
    mel = pyttn.matrix_element(A)
    assert mel(A.slice(0)) == pytest.approx(0.0, abs=1e-10)
    assert mel(A.slice(1)) == pytest.approx(1.0, abs=1e-10)
    assert mel(A.slice(2)) == pytest.approx(0.0, abs=1e-10)


# =============================================================================
# Multiset trace state is an ms_ttn, and Tr[rho] = 1 for a fresh state
# =============================================================================


@pytest.mark.parametrize("method", ["heom", "pseudomode", "liouville_unitary"])
def test_multiset_trace_state_is_ms_ttn_and_normalised(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method, multiset=True).build(chi=8)
    assert result.trace_state is not None
    assert pyttn.is_ms_ttn(result.trace_state)
    # NOTE: ms_ttn.nset() itself hits a pre-existing, unrelated pybind binding issue
    # (see [[feedback_pybind_multiset_ttn_gotchas]]) - not checked directly here.

    A = pyttn.ms_ttn(result.nset, result.topology.tree, dtype=np.complex128)
    A.set_state(0, [0] * result.system_modes.nmodes())
    mel = pyttn.matrix_element(A)
    _prime(mel, A, result.nset)
    for i in range(result.nset):
        mel(result.trace_state.slice(i))

    trace = mel(A, result.trace_state)
    assert np.real(trace) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("method", ["unitary", "tedopa"])
def test_multiset_hilbert_methods_still_have_no_trace_state(method):
    model = _spin_boson_model()
    result = MethodBuilder(model, method, multiset=True).build(chi=8)
    assert result.trace_state is None
    assert result.hilbert_sysinfo is None


# =============================================================================
# System-sector observable evaluation matches the plain build
# =============================================================================


def test_multiset_observable_matches_plain_unitary():
    model = _spin_boson_model()

    plain = MethodBuilder(model, "unitary").build()
    A_full = pyttn.ttn(plain.topology.tree, plain.capacity.tree, dtype=np.complex128)
    occ = [0] * plain.system_modes.nmodes()
    occ[plain.site_map["spin"]] = 1
    A_full.set_state(occ)
    sz_full = pyttn.site_operator(pyttn.sOP("sz", plain.site_map["spin"]), plain.system_modes)
    e_full = pyttn.matrix_element(A_full)(sz_full, A_full)

    ms = MethodBuilder(model, "unitary", multiset=True).build(chi=8)
    assert ms.hilbert_sysinfo is None
    A_ms = pyttn.ms_ttn(ms.nset, ms.topology.tree, dtype=np.complex128)
    A_ms.set_state(1, [0] * ms.system_modes.nmodes())

    szop = OperatorBuilder()
    sz_labelled = szop.wrap(szop.op("sz", "spin")).to_lCSOP()
    sz_multiset = multiset_observable(ms, sz_labelled)

    mel_ms = pyttn.matrix_element(A_ms)
    _prime(mel_ms, A_ms, ms.nset)
    e_ms = multiset_matrix_element(mel_ms, ms, sz_multiset, A_ms)

    assert np.real(e_ms) == pytest.approx(np.real(e_full), abs=1e-8)


def test_multiset_observable_matches_plain_heom_trace():
    model = _spin_boson_model()

    plain = MethodBuilder(model, "heom").build()
    A_full = pyttn.ttn(plain.topology.tree, plain.capacity.tree, dtype=np.complex128)
    A_full.set_state([0] * plain.system_modes.nmodes())
    sz_full = pyttn.site_operator(pyttn.sOP("sz", plain.site_map["spin"]), plain.system_modes)
    pop_full = np.real(pyttn.matrix_element(A_full)(sz_full, A_full, plain.trace_state))

    ms = MethodBuilder(model, "heom", multiset=True).build(chi=8)
    assert ms.hilbert_sysinfo is not None
    A_ms = pyttn.ms_ttn(ms.nset, ms.topology.tree, dtype=np.complex128)
    A_ms.set_state(0, [0] * ms.system_modes.nmodes())

    szop = OperatorBuilder()
    sz_labelled = szop.wrap(szop.op("sz", "spin")).to_lCSOP()
    sz_multiset = multiset_observable(ms, sz_labelled)

    mel_ms = pyttn.matrix_element(A_ms)
    _prime(mel_ms, A_ms, ms.nset)
    for i in range(ms.nset):
        mel_ms(ms.trace_state.slice(i))
    pop_ms = np.real(multiset_matrix_element(mel_ms, ms, sz_multiset, A_ms, ms.trace_state))

    assert pop_ms == pytest.approx(pop_full, abs=1e-8)


def test_multiset_observable_requires_multiset_build_result():
    model = _spin_boson_model()
    plain = MethodBuilder(model, "unitary").build()
    szop = OperatorBuilder()
    sz_labelled = szop.wrap(szop.op("sz", "spin")).to_lCSOP()
    with pytest.raises(ValueError):
        multiset_observable(plain, sz_labelled)
