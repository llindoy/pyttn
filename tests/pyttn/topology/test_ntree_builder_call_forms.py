"""Every call form of the ntreeBuilder bindings builds the same tree as before the overloads were merged."""
import numpy as np
import pytest

from pyttn.ttnpp import ntree, ntreeBuilder as B

d = [2, 3, 2, 4, 2]
lv = [2, 2, 1, 3, 2]


def f(level):
    return 3 + level


def g(site):
    return 2


def sub(fn, *a, **k):
    t = ntree("(1)")
    node = t()
    fn(node, *a, **k)
    return str(t)


forms = {
    "ml_int": lambda: str(B.mlmctdh_tree(d, 2, 3)),
    "ml_int_flag": lambda: str(B.mlmctdh_tree(d, 2, 3, False)),
    "ml_int_kwflag": lambda: str(B.mlmctdh_tree(d, 2, 3, include_local_basis_transformation=False)),
    "ml_int_npflag": lambda: str(B.mlmctdh_tree(d, 2, 3, np.False_)),
    "ml_fn": lambda: str(B.mlmctdh_tree(d, 2, f)),
    "ml_fn_flag": lambda: str(B.mlmctdh_tree(d, 3, f, False)),
    "ml_fn_kwflag": lambda: str(B.mlmctdh_tree(d, 2, f, include_local_basis_transformation=False)),
    "ml_int_lhd": lambda: str(B.mlmctdh_tree(d, 2, 3, 2)),
    "ml_int_lhd0": lambda: str(B.mlmctdh_tree(d, 2, 3, 1)),
    "ml_fn_lhd": lambda: str(B.mlmctdh_tree(d, 2, f, 2)),
    "ml_int_lhdv": lambda: str(B.mlmctdh_tree(d, 2, 3, lv)),
    "ml_fn_lhdv": lambda: str(B.mlmctdh_tree(d, 2, f, lv)),
    "ml_np": lambda: str(B.mlmctdh_tree(d, np.int64(2), np.int64(3))),
    "mls_int": lambda: sub(B.mlmctdh_subtree, d, 2, 3),
    "mls_int_flag": lambda: sub(B.mlmctdh_subtree, d, 2, 3, False),
    "mls_int_kwflag": lambda: sub(B.mlmctdh_subtree, d, 2, 3, include_local_basis_transformation=False),
    "mls_fn": lambda: sub(B.mlmctdh_subtree, d, 2, f),
    "mls_fn_kwflag": lambda: sub(B.mlmctdh_subtree, d, 3, f, include_local_basis_transformation=False),
    "mls_int_lhd": lambda: sub(B.mlmctdh_subtree, d, 2, 3, 2),
    "mls_fn_lhd": lambda: sub(B.mlmctdh_subtree, d, 2, f, 2),
    "mls_int_lhdv": lambda: sub(B.mlmctdh_subtree, d, 2, 3, lv),
    "mls_fn_lhdv": lambda: sub(B.mlmctdh_subtree, d, 2, f, lv),
    "mps_int": lambda: str(B.mps_tree(d, 3)),
    "mps_int_lhd": lambda: str(B.mps_tree(d, 3, 2)),
    "mps_fn": lambda: str(B.mps_tree(d, f)),
    "mps_fn_fn": lambda: str(B.mps_tree(d, f, g)),
    "mps_int_lhdv": lambda: str(B.mps_tree(d, 3, lv)),
    "mps_fn_lhdv": lambda: str(B.mps_tree(d, f, lv)),
    "mps_np": lambda: str(B.mps_tree(d, np.int64(3), np.int64(2))),
    "mpss_int": lambda: sub(B.mps_subtree, d, 3),
    "mpss_int_lhd": lambda: sub(B.mps_subtree, d, 3, 2),
    "mpss_fn": lambda: sub(B.mps_subtree, d, f),
    "mpss_fn_fn": lambda: sub(B.mps_subtree, d, f, g),
    "mpss_int_lhdv": lambda: sub(B.mps_subtree, d, 3, lv),
    "mpss_fn_lhdv": lambda: sub(B.mps_subtree, d, f, lv),
}

expected = {
    'ml_int': '(1(3(3(3(2))(3(3)))(3(2)))(3(3(4))(3(2))));',
    'ml_int_flag': '(1(3(3(2)(3))(2))(3(4)(2)));',
    'ml_int_kwflag': '(1(3(3(2)(3))(2))(3(4)(2)));',
    'ml_int_npflag': '(1(3(3(2)(3))(2))(3(4)(2)));',
    'ml_fn': '(1(4(5(6(2))(6(3)))(5(2)))(4(5(4))(5(2))));',
    'ml_fn_flag': '(1(4(2)(3))(4(2)(4))(2));',
    'ml_fn_kwflag': '(1(4(5(2)(3))(2))(4(4)(2)));',
    'ml_int_lhd': '(1(3(3(2(2))(2(3)))(2(2)))(3(2(4))(2(2))));',
    'ml_int_lhd0': '(1(3(3(1(2))(1(3)))(1(2)))(3(1(4))(1(2))));',
    'ml_fn_lhd': '(1(4(5(2(2))(2(3)))(2(2)))(4(2(4))(2(2))));',
    'ml_int_lhdv': '(1(3(3(2(2))(2(3)))(1(2)))(3(3(4))(2(2))));',
    'ml_fn_lhdv': '(1(4(5(2(2))(2(3)))(1(2)))(4(3(4))(2(2))));',
    'ml_np': '(1(3(3(3(2))(3(3)))(3(2)))(3(3(4))(3(2))));',
    'mls_int': '(1(3(3(3(2))(3(3)))(3(2)))(3(3(4))(3(2))));',
    'mls_int_flag': '(1(3(3(2)(3))(2))(3(4)(2)));',
    'mls_int_kwflag': '(1(3(3(2)(3))(2))(3(4)(2)));',
    'mls_fn': '(1(4(5(6(2))(6(3)))(5(2)))(4(5(4))(5(2))));',
    'mls_fn_kwflag': '(1(4(2)(3))(4(2)(4))(2));',
    'mls_int_lhd': '(1(3(3(2(2))(2(3)))(2(2)))(3(2(4))(2(2))));',
    'mls_fn_lhd': '(1(4(5(2(2))(2(3)))(2(2)))(4(2(4))(2(2))));',
    'mls_int_lhdv': '(1(3(3(2(2))(2(3)))(1(2)))(3(3(4))(2(2))));',
    'mls_fn_lhdv': '(1(4(5(2(2))(2(3)))(1(2)))(4(3(4))(2(2))));',
    'mps_int': '(1(2)(3(3)(3(2)(3(4)(3(2))))));',
    'mps_int_lhd': '(1(2(2))(3(2(3))(3(2(2))(3(2(4))(3(2(2)))))));',
    'mps_fn': '(1(2)(3(3)(4(2)(5(4)(6(2))))));',
    'mps_fn_fn': '(1(2(2))(3(2(3))(4(2(2))(5(2(4))(6(2(2)))))));',
    'mps_int_lhdv': '(1(2(2))(3(2(3))(3(1(2))(3(3(4))(3(2(2)))))));',
    'mps_fn_lhdv': '(1(2(2))(3(2(3))(4(1(2))(5(3(4))(6(2(2)))))));',
    'mps_np': '(1(2(2))(3(2(3))(3(2(2))(3(2(4))(3(2(2)))))));',
    'mpss_int': '(1(3(2)(3(3)(3(2)(3(4)(3(2)))))));',
    'mpss_int_lhd': '(1(3(2(2))(3(2(3))(3(2(2))(3(2(4))(3(2(2))))))));',
    'mpss_fn': '(1(3(2)(4(3)(5(2)(6(4)(7(2)))))));',
    'mpss_fn_fn': '(1(3(2(2))(4(2(3))(5(2(2))(6(2(4))(7(2(2))))))));',
    'mpss_int_lhdv': '(1(3(2(2))(3(2(3))(3(1(2))(3(3(4))(3(2(2))))))));',
    'mpss_fn_lhdv': '(1(3(2(2))(4(2(3))(5(1(2))(6(3(4))(7(2(2))))))));',
}


@pytest.mark.parametrize("form", sorted(forms))
def test_ntree_builder_call_form(form):
    assert forms[form]().split(" : ")[1].strip() == expected[form]


def test_numpy_integer_lhd_is_an_integer():
    assert str(B.mlmctdh_tree(d, 2, 3, np.int64(2))) == str(B.mlmctdh_tree(d, 2, 3, 2))
