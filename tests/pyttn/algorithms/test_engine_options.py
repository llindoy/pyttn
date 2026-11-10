"""Every settable property of a sweeping engine is also a constructor keyword, so that one dictionary sets all of them."""

import inspect
import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn.ttnpp as tp
from pyttn import ALS, DMRG, SOP, TDVP, boson_mode, ms_sop_operator, ms_ttn, multiset_SOP, ntreeBuilder, sOP, sop_operator, system_modes, ttn


def _dense():
    modes = system_modes(3)
    for i in range(3):
        modes[i] = boson_mode(3)
    H = SOP(3)
    for i in range(3):
        H += sOP("n", i)
    H += 0.3 * sOP("adag", 0) * sOP("a", 1) + 0.3 * sOP("adag", 1) * sOP("a", 2)
    A = ttn(ntreeBuilder.mps_tree([3] * 3, 4), dtype=np.complex128)
    A.set_state([1, 0, 0])
    return A, sop_operator(H, A, modes)


def _multiset():
    modes = system_modes(2)
    for i in range(2):
        modes[i] = boson_mode(4)
    H = multiset_SOP(2, 2)
    for a in range(2):
        H[a, a] += sOP("n", 0) + 0.2 * sOP("n", 1)
    H[0, 1] += 0.3
    H[1, 0] += 0.3
    A = ms_ttn(2, ntreeBuilder.mps_tree([4] * 2, 4), dtype=np.complex128)
    A.set_state(np.array([1.0, 0.0]), [[0, 0], [0, 0]])
    return A, ms_sop_operator(H, A, modes)


def _settable(engine):
    return [n for n in dir(type(engine)) if isinstance(inspect.getattr_static(type(engine), n, None), property) and inspect.getattr_static(type(engine), n).fset is not None]


ENGINES = [
    (_dense, lambda A, H, **kw: TDVP(A, H, **kw)),
    (_dense, lambda A, H, **kw: TDVP(A, H, expansion="subspace", **kw)),
    (_dense, lambda A, H, **kw: DMRG(A, H, **kw)),
    (_dense, lambda A, H, **kw: DMRG(A, H, expansion="subspace", **kw)),
    (_multiset, lambda A, H, **kw: TDVP(A, H, expansion="subspace", **kw)),
    (_multiset, lambda A, H, **kw: DMRG(A, H, expansion="subspace", **kw)),
]


@pytest.mark.parametrize("make, build", ENGINES)
def test_every_property_is_a_keyword(make, build):
    A, H = make()
    reference = build(A, H)
    options = {name: getattr(reference, name) for name in _settable(reference)}
    assert len(options) > 3
    engine = build(A, H, **options)
    for name, value in options.items():
        assert getattr(engine, name) == value, name


def test_keywords_set_the_engine():
    A, H = _dense()
    sweep = TDVP(A, H, expansion="subspace", dt=0.1, coefficient=-1j, expmv_tol=1e-9, freeze_saturated_nodes=False, max_spawn_krylov_dim=12)
    assert sweep.dt == pytest.approx(0.1) and sweep.coefficient == -1j and sweep.expmv_tol == pytest.approx(1e-9)
    assert not sweep.freeze_saturated_nodes and sweep.max_spawn_krylov_dim == 12
    assert sweep.spawning_threshold == pytest.approx(1e-6)
    sweep = DMRG(A, H, restarts=3, eigensolver_tol=1e-8, target="largest_real")
    assert sweep.restarts == 3 and sweep.eigensolver_tol == pytest.approx(1e-8)
    assert sweep.target == tp.eigenvalue_target.largest_real


def test_set_freezing_keywords():
    A, H = _multiset()
    sweep = TDVP(A, H, expansion="subspace", freeze_sets=True, freeze_buffer_distance=2, revival_neigenvalues=3, freeze_estimator_actions="adaptive")
    assert sweep.freeze_sets and sweep.freeze_buffer_distance == 2 and sweep.revival_neigenvalues == 3
    assert sweep.freeze_estimator_actions == 1 and sweep.freeze_estimator_max_actions == 8


def test_als_keywords():
    A, H = _dense()
    target = tp.ttnExpression_complex()
    target += tp.sop_ttn_contraction_complex(H, A)
    sweep = ALS(A, target, damping=0.5, freeze_saturated_nodes=True)
    assert sweep.damping == pytest.approx(0.5) and sweep.freeze_saturated_nodes


def test_unknown_and_mistyped_keywords_raise_type_errors():
    A, H = _dense()
    with pytest.raises(TypeError, match="bogus"):
        TDVP(A, H, bogus=1)
    with pytest.raises(TypeError, match="bogus"):
        DMRG(A, H, expansion="subspace", bogus=1)
    with pytest.raises(TypeError, match="restarts"):
        TDVP(A, H, restarts=3)
    with pytest.raises(TypeError, match="dt"):
        TDVP(A, H, dt="a")
    sweep = TDVP(A, H)
    with pytest.raises(TypeError):
        sweep.dt = "a"
