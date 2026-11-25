"""The method-object interface: per-bath options, the shared build signature and the errors it raises."""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import oqs, utils
from pyttn.oqs.baths.exponential_fit_bath import ExpFitBosonicBath
from pyttn.simulation import InitialState
from pyttn.ttnpp import convert_to_dense
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def _J(w):
    return np.abs(np.pi / 2 * 0.5 * 5.0 * (w / 5.0) * np.exp(-np.abs(w / 5.0))) * np.where(w > 0, 1.0, -1.0)


def _two_spin_model(nbaths=2):
    """Two spins, each coupled to its own bath, with no numerical options on the model."""
    sysinfo = SystemInfo()
    sysinfo["A"], sysinfo["B"] = pyttn.tls_mode(), pyttn.tls_mode()
    b = OperatorBuilder()
    model = oqs.OQSModel(system_info=sysinfo, system_generator=b.wrap(0.5 * b.op("sx", "A") + 0.5 * b.op("sx", "B") + 0.2 * b.op("sz", "A") * b.op("sz", "B")))
    for label in ("A", "B")[:nbaths]:
        c = OperatorBuilder()
        model.add_bath(oqs.BosonicBath(_J, beta=None), c.wrap(0.5 * c.op("sz", label)), tag=f"bath_{label}")
    return model


def _discrete(n=6, **kwargs):
    bath = oqs.BosonicBath(_J, beta=None)
    return oqs.DiscreteOptions(oqs.OrthopolDiscretisation(n, bath.find_wmin(40.0), 40.0), utils.DepthTruncation(3), **{"geom": "star", **kwargs})


def _expfit(K=2, **kwargs):
    return oqs.ExpFitOptions(oqs.ESPRITDecomposition(K=K, tmax=2.0, Nt=41), utils.DepthTruncation(4), **kwargs)


def test_each_tagged_bath_gets_its_own_options():
    method = oqs.Unitary(_discrete(6), baths={"bath_B": _discrete(3, geom="chain", degree=1)})
    build = oqs.MethodBuilder(_two_spin_model(), method).build(chi=(4, 8))
    assert len(build.bath_leaf_labels["bath_A"]) == 6 and len(build.bath_leaf_labels["bath_B"]) == 3
    assert build.method.baths["bath_B"].geom == "chain"


def test_method_objects_and_names_give_the_same_build():
    model = _two_spin_model(nbaths=1)
    model.bath("bath_A").params["heom"] = {"decomposition": oqs.ESPRITDecomposition(K=2, tmax=2.0, Nt=41), "truncation": utils.DepthTruncation(4)}
    by_name = oqs.MethodBuilder(model, "heom").build(chi=(4, 8))
    by_object = oqs.MethodBuilder(model, oqs.HEOM(_expfit())).build(chi=(4, 8))
    assert by_name.topology.leaf_order() == by_object.topology.leaf_order()


@pytest.mark.parametrize("method", [oqs.Unitary(_discrete()), oqs.HEOM(_expfit())])
def test_full_placement_clusters_every_mode(method):
    import dataclasses
    build = oqs.MethodBuilder(_two_spin_model(), dataclasses.replace(method, bath_placement="full")).build(chi=(4, 8))
    assert {"A", "B"}.issubset(build.topology.leaf_order())


def test_multiset_is_a_build_option_and_records_the_initial_state():
    state = InitialState.product({"A": 1})
    build = oqs.MethodBuilder(_two_spin_model(), oqs.Unitary(_discrete())).build(chi=8, multiset="A", initial_state=state)
    assert build.nset == 2 and build.initial_state is not None
    with pytest.raises(ValueError, match="single chi"):
        oqs.MethodBuilder(_two_spin_model(), oqs.Unitary(_discrete())).build(chi=(4, 8), multiset=True)


def test_ado_scaling_reaches_the_generator(monkeypatch):
    seen = []
    original = ExpFitBosonicBath.add_system_bath_generator
    monkeypatch.setattr(ExpFitBosonicBath, "add_system_bath_generator", lambda self, *a, **k: seen.append(k.get("ado_scaling")) or original(self, *a, **k))
    oqs.MethodBuilder(_two_spin_model(nbaths=1), oqs.HEOM(_expfit(ado_scaling="none"))).build(chi=(4, 8))
    assert seen == ["none"]


def test_liouville_unitary_reads_its_own_nested_params():
    model = _two_spin_model(nbaths=1)
    model.bath("bath_A").params["liouville_unitary"] = {"decomposition": _discrete().decomposition, "geom": "star"}
    assert oqs.MethodBuilder(model, "liouville_unitary").build(chi=(4, 8)).trace_state is not None


def test_closed_system_builds_with_any_phase_space_method():
    model = _two_spin_model(nbaths=0)
    assert oqs.MethodBuilder(model, oqs.Unitary()).build(chi=4).baths == {}
    assert oqs.MethodBuilder(model, oqs.HEOM()).build(chi=4).trace_state is not None


def test_build_generator_jordan_wigner_transforms_a_fermionic_system_with_a_bosonic_bath():
    sysinfo = SystemInfo()
    sysinfo["c0"], sysinfo["c1"] = pyttn.fermion_mode(), pyttn.fermion_mode()
    b = OperatorBuilder()
    model = oqs.OQSModel(system_info=sysinfo, system_generator=b.wrap(b.fop("cdag", "c0") * b.fop("c", "c1") + b.fop("cdag", "c1") * b.fop("c", "c0")))
    c = OperatorBuilder()
    model.add_bath(oqs.BosonicBath(_J, beta=None), c.wrap(c.fop("n", "c0")), tag="phonon")
    builder = oqs.MethodBuilder(model, oqs.Unitary(_discrete(2)))
    first = builder.build(chi=(4, 8), jordan_wigner_ordering="tree")
    again = builder.build_generator(first)
    dense = [np.array(convert_to_dense(r.generator, r.system_modes)) for r in (first, again)]
    assert again.jordan_wigner_ordering == first.jordan_wigner_ordering
    assert np.allclose(dense[0], dense[1])


def test_a_discretisation_engine_without_bounds_is_left_unchanged():
    bath = oqs.BosonicBath(_J, beta=None, wmax=30.0)
    engine = oqs.OrthopolDiscretisation(4, None, None)
    g, w = bath.discretise(engine)
    assert (engine.wmin, engine.wmax) == (None, None) and len(w) == 4 and np.all(np.abs(w) <= 30.0)


@pytest.mark.parametrize("call, error, match", [
    (lambda m: oqs.MethodBuilder(m), TypeError, "needs a method"),
    (lambda m: oqs.MethodBuilder(m, "heomm"), ValueError, "available methods"),
    (lambda m: oqs.MethodBuilder(m, oqs.Unitary(_discrete())).build(max_chii=8), TypeError, "max_chii"),
    (lambda m: oqs.MethodBuilder(m, oqs.HEOM(oqs.ExpFitOptions(decomposiiton=None))), TypeError, "decomposiiton"),
    (lambda m: oqs.MethodBuilder(m, oqs.Unitary(_expfit())).build(), TypeError, "DiscreteOptions"),
    (lambda m: oqs.MethodBuilder(m, oqs.TEMPO(dt=0.05, nmemory=4)).build(chi=8), ValueError, "does not take"),
    (lambda m: oqs.MethodBuilder(m, oqs.TEMPO()).build(), ValueError, "time step"),
])
def test_unsupported_requests_fail_clearly(call, error, match):
    with pytest.raises(error, match=match):
        call(_two_spin_model())
