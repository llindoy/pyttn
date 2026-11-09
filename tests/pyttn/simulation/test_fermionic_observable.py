import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

import pyttn
from pyttn.simulation import InitialState, Observable, Simulation, TDVPSimulation, compile_operator
from pyttn.simulation.initial_state import state_from_build
from pyttn.simulation.model_builder import ModelBuilder
from pyttn.ttns.sop import OperatorBuilder, SystemInfo

_INITIAL = InitialState([(1.0, {"f0": 1, "f1": 1, "f2": 0}), (1.0, {"f0": 0, "f1": 1, "f2": 1})])


def _fermion_build():
    """A three site fermion chain built with a Jordan-Wigner ordering, and a hopping observable that crosses the occupied middle site."""
    si = SystemInfo()
    for label in ("f0", "f1", "f2"):
        si[label] = pyttn.fermion_mode()
    b = OperatorBuilder()
    H = b.fop("cdag", "f0") * b.fop("c", "f1") + b.fop("cdag", "f1") * b.fop("c", "f0") + b.fop("cdag", "f1") * b.fop("c", "f2") + b.fop("cdag", "f2") * b.fop("c", "f1")
    build = ModelBuilder(si, b.wrap(H)).build(chi=4, jordan_wigner_ordering="tree")
    o = OperatorBuilder()
    hop = o.wrap(o.fop("cdag", "f0") * o.fop("c", "f2") + o.fop("cdag", "f2") * o.fop("c", "f0"))
    return build, hop


def _run(sim):
    results = sim.run()
    return np.array(results.data["hop"][: results.count])


def test_hand_built_simulation_compiles_a_fermionic_labelled_observable_against_its_build():
    build, hop = _fermion_build()
    kwargs = dict(dt=0.01, nstep=2, initial_ramp_steps=0, krylov_init_order=0)
    expected = _run(Simulation.from_build(build, initial_state=_INITIAL, observables=[Observable("hop", op=hop)], **kwargs))

    A = state_from_build(build, initial_state=_INITIAL)
    H = pyttn.sop_operator(build.generator, A, build.system_modes)
    jw = Observable("hop", op=compile_operator(hop, build, A=A))
    explicit = _run(TDVPSimulation(pyttn.ttn(A), H, observables=[jw], **kwargs))
    got = _run(TDVPSimulation(A, H, observables=[Observable("hop", op=hop)], build_result=build, **kwargs))

    assert abs(expected[0]) > 0.5
    assert np.allclose(explicit, expected, atol=1e-10)
    assert np.allclose(got, expected, atol=1e-10)
