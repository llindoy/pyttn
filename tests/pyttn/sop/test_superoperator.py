# test_superop.py

import pytest

from pyttn import  spin_mode

from pyttn.ttns.sop import SystemInfo, operator, op, SuperOp


@pytest.fixture
def spin_system():
    hsys = SystemInfo()
    hsys["s0"] = spin_mode(2)
    lsys = hsys.liouville_space()
    return hsys, lsys


def test_left_preserves_physical_label(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    L, Lopdict = SuperOp.left(H(), hsys, lsys)

    labels = set(L.index_to_label.values())

    assert "s0" in labels
    assert "s0~" in labels
    assert Lopdict is None


def test_right_preserves_liouville_indexing(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    R, Lopdict = SuperOp.right(H(), hsys, lsys)

    labels = set(R.index_to_label.values())

    assert "s0" in labels
    assert "s0~" in labels
    assert Lopdict is None


def test_left_keeps_sigma_plus(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    L, _ = SuperOp.left(H(), hsys, lsys)

    txt = str(L)

    assert "s+" in txt


def test_right_transposes_sigma_plus(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    R, _ = SuperOp.right(H(), hsys, lsys)

    txt = str(R)

    assert "s-" in txt


def test_right_transposes_sigma_minus(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s-", "s0")

    R, _ = SuperOp.right(H(), hsys, lsys)

    txt = str(R)

    assert "s+" in txt


def test_left_and_right_have_same_mode_count(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    L, _ = SuperOp.left(H(), hsys, lsys)
    R, _ = SuperOp.right(H(), hsys, lsys)

    assert L.nmodes() == R.nmodes()


def test_left_and_right_preserve_dtype(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    O = H()

    L, _ = SuperOp.left(O, hsys, lsys)
    R, _ = SuperOp.right(O, hsys, lsys)

    assert L.dtype == O.dtype
    assert R.dtype == O.dtype


def test_left_invalid_system():

    hsys = SystemInfo()
    hsys["s0"] = spin_mode(2)

    lsys = SystemInfo()

    @operator(N=1)
    def H():
        return op("s+", "s0")

    with pytest.raises(ValueError):
        SuperOp.left(H(), hsys, lsys)


def test_right_invalid_system():

    hsys = SystemInfo()
    hsys["s0"] = spin_mode(2)

    lsys = SystemInfo()

    @operator(N=1)
    def H():
        return op("s+", "s0")

    with pytest.raises(ValueError):
        SuperOp.right(H(), hsys, lsys)



def test_sigma_plus_commutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    C, _ = SuperOp.commutator(H(), hsys, lsys)

    @operator(N=2)
    def C_expected():
        return op("s+", "s0") - op("s-", "s0~")

    assert str(C) == str(C_expected())


def test_sigma_plus_anticommutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    A, _ = SuperOp.anticommutator(H(), hsys, lsys)

    @operator(N=2)
    def A_expected():
        return op("s+", "s0") + op("s-", "s0~")

    assert str(A) == str(A_expected())


def test_sigma_minus_commutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s-", "s0")

    C, _ = SuperOp.commutator(H(), hsys, lsys)

    @operator(N=2)
    def C_expected():
        return op("s-", "s0") - op("s+", "s0~")

    assert str(C) == str(C_expected())


def test_sigma_minus_anticommutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s-", "s0")

    A, _ = SuperOp.anticommutator(H(), hsys, lsys)

    @operator(N=2)
    def A_expected():
        return op("s-", "s0") + op("s+", "s0~")

    assert str(A) == str(A_expected())


def test_sz_commutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("sz", "s0")

    C, _ = SuperOp.commutator(H(), hsys, lsys)

    @operator(N=2)
    def C_expected():
        return op("sz", "s0") - op("sz", "s0~")

    assert str(C) == str(C_expected())

def test_sz_anticommutator_explicit(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("sz", "s0")

    A, _ = SuperOp.anticommutator(H(), hsys, lsys)

    @operator(N=2)
    def A_expected():
        return (op("sz", "s0")+ op("sz", "s0~"))

    assert str(A) == str(A_expected())

    hsys, lsys = spin_system


def test_commutator_equals_left_plus_right(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    HL, _ = SuperOp.left(H(), hsys, lsys)
    HR, _ = SuperOp.right(H(), hsys, lsys)

    C, _ = SuperOp.commutator(H(), hsys, lsys)

    assert str(C) == str(HL - HR)


def test_anticommutator_equals_left_plus_right(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0")

    HL, _ = SuperOp.left(H(), hsys, lsys)
    HR, _ = SuperOp.right(H(), hsys, lsys)

    A, _ = SuperOp.anticommutator(H(), hsys, lsys)

    assert str(A) == str(HL + HR)

def test_commutator_multiterm_operator(spin_system):

    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0") + op("s-", "s0")

    C, _ = SuperOp.commutator(H(), hsys, lsys)

    HL, _ = SuperOp.left(H(), hsys, lsys)
    HR, _ = SuperOp.right(H(), hsys, lsys)

    assert str(C) == str(HL - HR)


def test_anticommutator_multiterm_operator(spin_system):
    hsys, lsys = spin_system

    @operator(N=1)
    def H():
        return op("s+", "s0") + op("s-", "s0")

    A, _ = SuperOp.anticommutator(H(), hsys, lsys)

    HL, _ = SuperOp.left(H(), hsys, lsys)
    HR, _ = SuperOp.right(H(), hsys, lsys)

    assert str(A) == str(HL + HR)


def _generic_opdict(M):
    import numpy as np
    from pyttn import site_operator
    from pyttn.ttns.sop import LabelledOperatorDictionary, OperatorDictionary

    raw = OperatorDictionary(2)
    raw.insert(1, "m", site_operator(np.ascontiguousarray(M), optype="matrix", mode=1))
    return LabelledOperatorDictionary(raw)


def test_labelled_opdict_indexes_wrapped_operators():
    import numpy as np

    opdict = _generic_opdict(np.eye(3, dtype=complex))
    assert opdict.labels() == ["m"]
    assert opdict.modes("m") == [1]


def test_commutator_transposes_user_operators_onto_tilde_modes():
    import numpy as np
    from pyttn import boson_mode, generic_mode

    hsys = SystemInfo()
    hsys["b"] = boson_mode(3)
    hsys["g"] = generic_mode(3)
    lsys = hsys.liouville_space(grouping="paired", suffix="~")
    M = np.array([[0, 1, 0], [2j, 0, 0], [0, 3, 0]], dtype=complex)
    opdict = _generic_opdict(M)

    # the operator acts on the second Hilbert mode only, so its own index ordering differs from the system's
    @operator
    def H():
        return op("m", "g")

    C, Copdict = SuperOp.commutator(H(), hsys, lsys, opdict)
    lmap = lsys.build_system_modes(lsys.composite_labels())["primitive_label_to_index"]
    assert np.allclose(np.array(Copdict[(lmap["g"], "m")].todense()), M)
    assert np.allclose(np.array(Copdict[(lmap["g~"], "m~")].todense()), M.T)
    assert set(C.index_to_label[i] for i in range(len(C.index_to_label))) == set(lmap)
