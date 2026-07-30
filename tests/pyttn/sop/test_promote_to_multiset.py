import numpy as np
import pytest

from pyttn.ttns.sop import (
    operator,
    op,
    fop,
    promote_to_multiset,
    SystemInfo,
)
from pyttn.ttnpp import tls_mode
from pyttn import ntreeBuilder, ttn, ms_ttn, sop_operator, multiset_sop_operator, matrix_element

N = 6
LABELS = [f"p{i}" for i in range(N)]


@operator
def H_labelled():
    h = (op("sz", "p0") + op("sz", "p1") + op("sz", "p2") + op("sz", "p3") + op("sz", "p4") + op("sz", "p5"))
    h = h + (op("sx", "p0") * op("sx", "p1") + op("sz", "p1") * op("sz", "p2") + op("sz", "p2") * op("sz", "p3")
             + op("sz", "p3") * op("sz", "p4") + op("sz", "p4") * op("sz", "p5"))
    h = h + 2.5
    return h


def _base_sysinfo():
    sys = SystemInfo()
    for label in LABELS:
        sys[label] = tls_mode()
    return sys


SCENARIOS = {
    "single_mode": (None, "p2"),
    "two_contiguous": (["p1", "p2"], "S"),
    "two_noncontiguous": (["p1", "p4"], "S"),
    "three_noncontiguous": (["p0", "p2", "p5"], "S"),
}


def _make_sysinfo(scenario):
    group, mode_label = SCENARIOS[scenario]
    base = _base_sysinfo()
    sysinfo = base if group is None else base.group_modes({"S": group})
    return sysinfo, mode_label


def _reference_dense_and_perm(sysinfo, mode_label):
    """Densify H_labelled() over the full (pre-promotion) system, and reshape/transpose it so
    the designated mode's legs are leading - the ground truth to compare a promotion against."""
    built = sysinfo.build_system_modes(sysinfo.composite_labels())
    idx = built["primitive_label_to_index"]
    ref_sop = H_labelled().to_SOP(idx, N)
    full_sys = built["system_modes"]
    full_dense = np.asarray(ref_sop.todense(full_sys))

    designated_raw = built["labels_to_prim_indices"][mode_label]
    designated_set = set(designated_raw)
    remaining_raw = [i for i in range(N) if i not in designated_set]

    dims = [2] * N
    T = full_dense.reshape(dims + dims)
    perm = designated_raw + remaining_raw
    full_perm = perm + [N + p for p in perm]
    T2 = np.transpose(T, full_perm)

    nset = 2 ** len(designated_raw)
    D = 2 ** len(remaining_raw)
    return T2.reshape(nset, D, nset, D), idx


@pytest.mark.parametrize("scenario", list(SCENARIOS.keys()))
@pytest.mark.parametrize("kind", ["SOP", "sSOP", "lSOP", "lCSOP"])
def test_promote_to_multiset_dense_reshape(scenario, kind):
    sysinfo, mode_label = _make_sysinfo(scenario)
    expected, idx = _reference_dense_and_perm(sysinfo, mode_label)

    Hl = H_labelled()
    if kind == "SOP":
        op_variant = Hl.to_SOP(idx, N)
    elif kind == "sSOP":
        op_variant = Hl.to_sSOP(idx)
    elif kind == "lSOP":
        op_variant = Hl
    elif kind == "lCSOP":
        op_variant = Hl.to_lCSOP(LABELS)

    new_sysinfo, promoted = promote_to_multiset(op_variant, sysinfo, mode_label)

    assert mode_label not in new_sysinfo
    assert new_sysinfo.set_mode_info[0] == mode_label

    if kind in ("SOP", "sSOP"):
        # multiset_SOP/multiset_sSOP.todense() takes a raw system_modes
        remaining_sys = new_sysinfo.build_system_modes(new_sysinfo.composite_labels())["system_modes"]
        got = np.asarray(promoted.todense(remaining_sys, reshape=True))
    else:
        # ms_lSOP/ms_lCSOP.todense() takes the SystemInfo wrapper itself
        got = np.asarray(promoted.todense(new_sysinfo, reshape=True))

    np.testing.assert_allclose(got, expected, atol=1e-10)


def _prime_and_evaluate(A, h, nset):
    """matrix_element requires each populated set-index slice to have been evaluated via
    matrix_element at least once before an operator-based matrix_element call against the
    same object is reliable - this primes every slice's environment first.
    (nset is passed in explicitly - A.nset() itself hits an unrelated pre-existing pybind
    binding issue on ms_ttn, not something introduced by this feature.)"""
    mel = matrix_element(A)
    for i in range(nset):
        mel(A.slice(i))
    return mel(h, A)


@pytest.mark.parametrize("scenario", list(SCENARIOS.keys()))
def test_promote_to_multiset_matrix_element(scenario):
    sysinfo, mode_label = _make_sysinfo(scenario)
    built = sysinfo.build_system_modes(sysinfo.composite_labels())
    idx = built["primitive_label_to_index"]
    # built["system_modes"] has one *composite* mode per label (a grouped composite mode - e.g.
    # "S" bundling 2-3 primitives - collapses to a single tree node), which mismatches a plain
    # ttn built with one leaf per *primitive*; build a flattened (one-leaf-per-primitive)
    # system_modes instead, matching H_full's own raw per-primitive indexing.
    ordered_primitive_labels = [None] * N
    for label, i in idx.items():
        ordered_primitive_labels[i] = label
    full_sys = sysinfo.build_flattened_modes(ordered_primitive_labels)

    H_full = H_labelled().to_SOP(idx, N)
    new_sysinfo, promoted = promote_to_multiset(H_full, sysinfo, mode_label)
    remaining_sys = new_sysinfo.build_system_modes(new_sysinfo.composite_labels())["system_modes"]

    designated_raw = built["labels_to_prim_indices"][mode_label]
    designated_set = set(designated_raw)
    remaining_raw = [i for i in range(N) if i not in designated_set]

    # a fixed occupation-number product state over all N primitive modes
    occ = [1, 0, 1, 0, 1, 0]

    full_topo = ntreeBuilder.mlmctdh_tree([2] * N, 2, 4)
    A_full = ttn(full_topo, dtype=np.complex128)
    A_full.set_state(occ)
    h_full = sop_operator(H_full, A_full, full_sys)
    e_full = _prime_full_and_evaluate(A_full, h_full)

    nset = promoted.nset()
    d0 = 0
    for local, raw in enumerate(designated_raw):
        d0 = d0 * 2 + occ[raw]
    remaining_occ = [occ[raw] for raw in remaining_raw]

    nrem = len(remaining_raw)
    ms_topo = ntreeBuilder.mlmctdh_tree([2] * nrem, 2, 4)
    A_ms = ms_ttn(nset, ms_topo, dtype=np.complex128)
    A_ms.set_state(d0, remaining_occ)
    h_ms = multiset_sop_operator(promoted, A_ms, remaining_sys)
    e_ms = _prime_and_evaluate(A_ms, h_ms, nset)

    assert e_ms == pytest.approx(e_full, abs=1e-8)


def _prime_full_and_evaluate(A, h):
    mel = matrix_element(A)
    mel(A)
    return mel(h, A)


def test_promote_to_multiset_rejects_fermionic_factors():
    sysinfo = _base_sysinfo()

    @operator
    def H_fermi():
        return fop("n", "p0") * op("sz", "p1")

    with pytest.raises(NotImplementedError):
        promote_to_multiset(H_fermi(), sysinfo, "p0")
