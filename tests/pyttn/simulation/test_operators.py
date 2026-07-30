import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import ntreeBuilder, sOP, site_operator, tls_mode, ttn
from pyttn.simulation import compile_operator
from pyttn.simulation.model_builder import ModelBuilder
from pyttn.ttns.operators import build_operator
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _labelled_tfim(N, J=1.0, h=1.0):
    sysinfo = SystemInfo()
    labels = [f"s{i}" for i in range(N)]
    for label in labels:
        sysinfo[label] = tls_mode()

    b = OperatorBuilder()
    H = -1.0 * h * b.op("sx", labels[0])
    for i in range(1, N):
        H = H + -1.0 * h * b.op("sx", labels[i])
    for i in range(N - 1):
        H = H + -1.0 * J * b.op("sz", labels[i]) * b.op("sz", labels[i + 1])

    return sysinfo, b.wrap(H).to_lCSOP(), labels


def _site_map_and_modes(sysinfo, labels):
    raw = sysinfo.build_system_modes(labels)
    return raw["primitive_label_to_index"], raw["system_modes"]


def test_build_operator_single_site_dispatches_to_site_operator_and_matches_reference():
    N = 4
    sysinfo, _, labels = _labelled_tfim(N)
    site_map, sysinf = _site_map_and_modes(sysinfo, labels)

    b = OperatorBuilder()
    sz0 = b.wrap(b.op("sz", labels[0])).to_lCSOP()

    built = build_operator(sz0, sysinf, site_map=site_map)
    assert isinstance(built, pyttn.site_operator)

    ref = site_operator(sOP("sz", site_map[labels[0]]), sysinf)
    A = ttn(ntreeBuilder.mps_tree([2] * N, 4), dtype=np.complex128)
    A.random()
    A.normalise()
    mel = pyttn.matrix_element(A)
    assert np.real(mel(built, A)) == pytest.approx(np.real(mel(ref, A)), abs=1e-10)


def test_build_operator_single_term_product_dispatches_to_product_operator():
    N = 4
    sysinfo, _, labels = _labelled_tfim(N)
    site_map, sysinf = _site_map_and_modes(sysinfo, labels)

    b = OperatorBuilder()
    zz = b.wrap(b.op("sz", labels[0]) * b.op("sz", labels[1])).to_lCSOP()

    built = build_operator(zz, sysinf, site_map=site_map)
    assert isinstance(built, pyttn.product_operator)

    ref = pyttn.product_operator(sOP("sz", site_map[labels[0]]) * sOP("sz", site_map[labels[1]]), sysinf)
    A = ttn(ntreeBuilder.mps_tree([2] * N, 4), dtype=np.complex128)
    A.random()
    A.normalise()
    mel = pyttn.matrix_element(A)
    assert np.real(mel(built, A)) == pytest.approx(np.real(mel(ref, A)), abs=1e-10)


def test_build_operator_sum_requires_ttn_and_dispatches_to_sop_operator():
    N = 4
    sysinfo, H, labels = _labelled_tfim(N)
    site_map, sysinf = _site_map_and_modes(sysinfo, labels)

    with pytest.raises(ValueError):
        build_operator(H, sysinf, site_map=site_map)

    A = ttn(ntreeBuilder.mps_tree([2] * N, 4), dtype=np.complex128)
    built = build_operator(H, sysinf, site_map=site_map, A=A)
    assert isinstance(built, pyttn.sop_operator)


def test_build_operator_pure_eshift_reduces_to_norm_evaluation():
    """A compiled SOP with zero terms (only Eshift, e.g. built purely via scalar/coeff
    addition) has no mode-dependent content at all - it should degrade to a
    product_operator wrapping just that coefficient, which matrix_element correctly
    reduces to coeff * <psi|psi> (the overlap/norm branch), needing no tree ('A')."""
    N = 4
    sysinfo, _, labels = _labelled_tfim(N)
    site_map, sysinf = _site_map_and_modes(sysinfo, labels)

    H = pyttn.SOP(len(site_map))
    H += 4.0
    assert H.nterms() == 0

    built = build_operator(H, sysinf)
    assert isinstance(built, pyttn.product_operator)

    A = ttn(ntreeBuilder.mps_tree([2] * N, 4), dtype=np.complex128)
    A.random()
    A.normalise()
    mel = pyttn.matrix_element(A)
    norm = np.real(mel(A, A))
    assert np.real(mel(built, A)) == pytest.approx(4.0 * norm, abs=1e-10)


def test_build_operator_passes_through_prebuilt_operator_and_none():
    N = 4
    sysinfo, _, labels = _labelled_tfim(N)
    site_map, sysinf = _site_map_and_modes(sysinfo, labels)

    op = site_operator(sOP("sz", 0), sysinf)
    assert build_operator(op, sysinf) is op
    assert build_operator(None, sysinf) is None


def test_compile_operator_full_hamiltonian_matches_direct_sop_operator():
    N = 4
    sysinfo, H, labels = _labelled_tfim(N)
    result = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.random()
    A.normalise()

    built = compile_operator(H, result, A=A)
    ref = pyttn.sop_operator(result.generator, A, result.system_modes)

    mel = pyttn.matrix_element(A)
    assert np.real(mel(built, A)) == pytest.approx(np.real(mel(ref, A)), abs=1e-10)


def test_compile_operator_single_site_does_not_require_a_state():
    N = 4
    sysinfo, H, labels = _labelled_tfim(N)
    result = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8)

    b = OperatorBuilder()
    sz0 = b.wrap(b.op("sz", labels[0])).to_lCSOP()
    built = compile_operator(sz0, result)
    assert isinstance(built, pyttn.site_operator)


def test_compile_operator_backend_mismatch_with_state_raises():
    N = 4
    sysinfo, H, labels = _labelled_tfim(N)
    result = ModelBuilder(sysinfo, H).build(min_chi=4, max_chi=8, backend="blas")

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128, backend="blas")
    with pytest.raises(ValueError):
        compile_operator(H, result, A=A, backend="cuda")
