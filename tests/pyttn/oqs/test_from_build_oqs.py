import numpy as np

import pyttn
from pyttn.simulation import Observable, Simulation, TDVPSimulation, compile_operator
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def test_from_build_on_an_oqs_heom_build_matches_the_hand_written_driver():
    """The HEOM Liouville path: trace state as reference state and matrix_element(A, trace_state)."""
    from pyttn.oqs import BosonicBath, ESPRITDecomposition
    from pyttn.oqs.method_builder import MethodBuilder
    from pyttn.oqs.model import OQSModel

    def spectral_density(w):
        return np.abs(np.pi / 2 * 0.2 * 5.0 * (w / 5.0) * np.exp(-np.abs(w / 5.0))) * np.where(w > 0, 1.0, -1.0)

    sysinfo = SystemInfo()
    sysinfo["A"] = pyttn.tls_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(0.5 * 1.3 * b.op("sx", "A")).to_lCSOP())
    c = OperatorBuilder()
    model.add_bath(BosonicBath(spectral_density, beta=None), c.wrap(0.5 * c.op("sz", "A")).to_lCSOP(), tag="phonon",
                   params={"heom": {"decomposition": ESPRITDecomposition(K=2, tmax=2.0, Nt=21), "degree": 2, "chi0": 4, "chi": 8}})

    build = MethodBuilder(model, "heom").build(chi=(4, 8))
    assert build.trace_state is not None

    nstep, dt = 3, 0.05
    sz = c.wrap(c.op("sz", "A"))

    A = pyttn.ttn(build.topology.tree, build.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(build.system_modes.nmodes())], random_internal=False)
    h = pyttn.sop_operator(build.generator, A, build.system_modes)
    # from_build fills the unoccupied single-particle functions this way by default
    pyttn.ttnpp.krylov_initialise(A, h, dt, 2, 1e-14, A.maximum_bond_dimension())
    mel = pyttn.matrix_element(A, build.trace_state)
    op = compile_operator(sz, build, A=A)
    expected = TDVPSimulation(A, h, dt=dt, nstep=nstep, mel=mel, observables=[Observable("sz", op=op)],
                              reference_states=(build.trace_state,), initial_ramp_steps=0,
                              integrator_kwargs={"krylov_dim": 12}).run()

    sim = Simulation.from_build(build, dt=dt, nstep=nstep, observables=[Observable("sz", op=sz)],
                                initial_ramp_steps=0, integrator_kwargs={"krylov_dim": 12})
    results = sim.run()

    assert sim.reference_states == (build.trace_state,)
    assert np.allclose(results.data["sz"][: results.count], expected.data["sz"][: expected.count], atol=1e-6)
