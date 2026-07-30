import numpy as np
import pytest

from pyttn.ttns.sop import (
    operator,
    op,
    lSOP,
    lCSOP,
    ms_lSOP,
    ms_lCSOP,
    multiset_SOP,
    multiset_sSOP,
    SystemInfo,
)
from pyttn.ttnpp import tls_mode


@operator
def Ha():
    return op("sz", "a")


@operator
def Hb():
    return op("sx", "b")


@operator
def Hab():
    return op("sz", "a") * op("sz", "b")


@pytest.fixture
def sysinfo():
    sys = SystemInfo()
    sys["a"] = tls_mode()
    sys["b"] = tls_mode()
    return sys


# =============================================================================
# ms_lSOP
# =============================================================================


def test_ms_lsop_getitem_default_is_identity():
    ms = ms_lSOP(2)
    blk = ms[0, 0]
    assert isinstance(blk, lSOP)
    assert blk.expr.nterms() == 0


def test_ms_lsop_setitem_populates_block_and_grows_labels():
    ms = ms_lSOP(2)
    ms[0, 0] = Ha()
    ms[1, 1] = Hb()
    ms[0, 1] = Hab()
    assert ms.sites() == {"a", "b"}
    assert ms.nset() == 2


def test_ms_lsop_translate_on_insert_with_clashing_internal_numbering(sysinfo):
    """Two independently-built lSOP objects each start their own placeholder-index
    numbering at 0 - ms_lSOP must re-key each block through its own shared label map
    rather than trusting the blocks' raw indices to already agree."""
    ms = ms_lSOP(2)
    ms[0, 0] = Ha()   # Ha()'s internal placeholder index for "a" may collide with Hb()'s
    ms[1, 1] = Hb()   # independently-numbered placeholder index for "b"

    ordering = sorted(ms.sites())
    site_map = {s: i for i, s in enumerate(ordering)}
    compiled = ms.compile(site_map, nmodes=len(ordering))

    remaining_sys = sysinfo.build_flattened_modes(ordering)
    dense = np.asarray(compiled.todense(remaining_sys))

    a_index = ordering.index("a")
    b_index = ordering.index("b")
    expected_00 = np.asarray(Ha().compile({"a": a_index, "b": b_index}, len(ordering)).todense(remaining_sys))
    expected_11 = np.asarray(Hb().compile({"a": a_index, "b": b_index}, len(ordering)).todense(remaining_sys))
    D = 4
    np.testing.assert_allclose(dense[0:D, 0:D], expected_00)
    np.testing.assert_allclose(dense[D:2 * D, D:2 * D], expected_11)


def test_ms_lsop_getitem_does_not_return_live_reference():
    """Documented deviation from multiset_SOP: blk = ms[i,j]; blk += x does NOT mutate ms."""
    ms = ms_lSOP(2)
    ms[0, 0] = Ha()
    blk = ms[0, 0]
    blk += Hb()
    fresh = ms[0, 0]
    assert fresh.sites() == {"a"}


def test_ms_lsop_compile_backend_ssop():
    ms = ms_lSOP(2)
    ms[0, 0] = Ha()
    ms[1, 1] = Hb()
    ordering = sorted(ms.sites())
    site_map = {s: i for i, s in enumerate(ordering)}
    compiled = ms.compile(site_map, nmodes=len(ordering), backend="ssop")
    assert isinstance(compiled, multiset_sSOP)
    assert compiled.nset() == 2


def test_ms_lsop_todense(sysinfo):
    ms = ms_lSOP(2)
    ms[0, 0] = Ha()
    ms[1, 1] = Hb()
    dense = np.asarray(ms.todense(sysinfo))
    assert dense.shape == (8, 8)


def test_ms_lsop_index_out_of_bounds():
    ms = ms_lSOP(2)
    with pytest.raises(IndexError):
        ms[2, 0]
    with pytest.raises(IndexError):
        _ = ms[0, 2]


# =============================================================================
# ms_lCSOP
# =============================================================================


def test_ms_lcsop_getitem_default_is_identity():
    ms = ms_lCSOP(2, 2, {0: "a", 1: "b"})
    blk = ms[0, 0]
    assert isinstance(blk, lCSOP)
    assert blk.nterms() == 0


def test_ms_lcsop_setitem_populates_block():
    ms = ms_lCSOP(2, 2, {0: "a", 1: "b"})
    ms[0, 0] = Ha().to_lCSOP(["a", "b"])
    ms[1, 1] = Hb().to_lCSOP(["a", "b"])
    ms[0, 1] = Hab().to_lCSOP(["a", "b"])
    assert ms.sites() == {"a", "b"}


def test_ms_lcsop_setitem_rejects_new_labels():
    ms = ms_lCSOP(1, 1, {0: "a"})
    with pytest.raises(ValueError):
        ms[0, 0] = Hb().to_lCSOP(["b"])


def test_ms_lcsop_compile_and_todense(sysinfo):
    ms = ms_lCSOP(2, 2, {0: "a", 1: "b"})
    ms[0, 0] = Ha().to_lCSOP(["a", "b"])
    ms[1, 1] = Hb().to_lCSOP(["a", "b"])
    compiled = ms.compile()
    assert isinstance(compiled, multiset_SOP)
    dense = np.asarray(ms.todense(sysinfo))
    assert dense.shape == (8, 8)


def test_ms_lcsop_getitem_does_not_return_live_reference():
    # NOTE: unlike lSOP, ms_lCSOP.__getitem__ always wraps a block with the *container's*
    # full index_to_label (every block conceptually spans the whole remaining-mode space),
    # so .sites() is always the full container label set regardless of block content - use
    # nterms() (number of nonzero terms in the compiled block) to detect mutation instead.
    ms = ms_lCSOP(2, 2, {0: "a", 1: "b"})
    ms[0, 0] = Ha().to_lCSOP(["a"])
    blk = ms[0, 0]
    assert blk.nterms() == 1
    blk += Hb().to_lCSOP(["b"])
    assert blk.nterms() == 2
    fresh = ms[0, 0]
    assert fresh.nterms() == 1
