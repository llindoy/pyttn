import numpy as np
import pytest

from pyttn.ttns.sop import multiset_sSOP, multiset_SOP, sOP, SOP, sSOP, SystemInfo
from pyttn.ttnpp import tls_mode


@pytest.fixture
def sysinfo():
    sys = SystemInfo()
    sys["a"] = tls_mode()
    sys["b"] = tls_mode()
    return sys


def test_multiset_ssop_lazy_getitem_is_identity():
    ms = multiset_sSOP(2, 2)
    blk = ms[0, 0]
    assert isinstance(blk, sSOP)
    assert blk.nterms() == 0


def test_multiset_ssop_setitem_getitem_roundtrip():
    ms = multiset_sSOP(2, 2)
    ms[0, 0] += sOP("sz", 0)
    ms[1, 1] += -1.0 * sOP("sz", 0)
    ms[0, 1] += 0.5
    assert ms.nterms() == 3
    assert ms[0, 0].nterms() == 1
    assert ms[0, 1].nterms() == 1


def test_multiset_ssop_iteration_matches_populated_blocks():
    ms = multiset_sSOP(3, 1)
    ms[0, 0] += sOP("sz", 0)
    ms[2, 1] += sOP("sx", 0)
    seen = {key for key, _ in ms}
    assert seen == {(0, 0), (2, 1)}


def test_multiset_ssop_compile_to_multiset_sop(sysinfo):
    ms = multiset_sSOP(2, 2)
    ms[0, 0] += sOP("sz", 0)
    ms[1, 1] += -1.0 * sOP("sz", 0)
    ms[0, 1] += 2.0 * sOP("sz", 0) * sOP("sz", 1)

    compiled = ms.compile(2)
    assert isinstance(compiled, multiset_SOP)
    assert compiled.nset() == 2
    assert compiled.nmodes() == 2

    remaining_sys = sysinfo.build_flattened_modes(["a", "b"])
    dense_from_compiled = np.asarray(compiled.todense(remaining_sys))
    dense_from_symbolic = np.asarray(ms.todense(remaining_sys))
    np.testing.assert_allclose(dense_from_compiled, dense_from_symbolic)


def test_multiset_sop_todense_shape_and_leading_set_index(sysinfo):
    remaining_sys = sysinfo.build_flattened_modes(["a", "b"])
    H = multiset_SOP(2, 2)
    H[0, 0] += sOP("sz", 0)
    H[1, 1] += -1.0 * sOP("sz", 0)

    dense = np.asarray(H.todense(remaining_sys))
    assert dense.shape == (8, 8)

    # block (0,0) should occupy rows/cols [0,4), block (1,1) rows/cols [4,8) - i.e. the
    # set index is the leading (outer, more significant) index of both row and column.
    D = 4
    expected_block00 = np.asarray(sOP("sz", 0).todense(remaining_sys))
    expected_block11 = -1.0 * expected_block00
    np.testing.assert_allclose(dense[0:D, 0:D], expected_block00)
    np.testing.assert_allclose(dense[D:2 * D, D:2 * D], expected_block11)
    np.testing.assert_allclose(dense[0:D, D:2 * D], np.zeros((D, D)))


def test_multiset_sop_todense_reshape(sysinfo):
    remaining_sys = sysinfo.build_flattened_modes(["a", "b"])
    H = multiset_SOP(2, 2)
    H[0, 0] += sOP("sz", 0)
    H[1, 1] += -1.0 * sOP("sz", 0)

    flat = np.asarray(H.todense(remaining_sys))
    tensor = np.asarray(H.todense(remaining_sys, reshape=True))
    assert tensor.shape == (2, 4, 2, 4)
    np.testing.assert_allclose(tensor.reshape(8, 8), flat)


def test_multiset_ssop_todense_reshape(sysinfo):
    remaining_sys = sysinfo.build_flattened_modes(["a", "b"])
    ms = multiset_sSOP(2, 2)
    ms[0, 0] += sOP("sz", 0)
    ms[1, 1] += -1.0 * sOP("sz", 0)

    flat = np.asarray(ms.todense(remaining_sys))
    tensor = np.asarray(ms.todense(remaining_sys, reshape=True))
    assert tensor.shape == (2, 4, 2, 4)
    np.testing.assert_allclose(tensor.reshape(8, 8), flat)


def test_multiset_sop_todense_unpopulated_blocks_are_zero(sysinfo):
    remaining_sys = sysinfo.build_flattened_modes(["a", "b"])
    H = multiset_SOP(2, 2)
    H[0, 0] += sOP("sz", 0)
    # (0,1), (1,0), (1,1) left unpopulated
    dense = np.asarray(H.todense(remaining_sys))
    D = 4
    np.testing.assert_allclose(dense[0:D, D:2 * D], np.zeros((D, D)))
    np.testing.assert_allclose(dense[D:2 * D, 0:D], np.zeros((D, D)))
    np.testing.assert_allclose(dense[D:2 * D, D:2 * D], np.zeros((D, D)))
