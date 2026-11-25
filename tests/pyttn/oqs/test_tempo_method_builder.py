import os

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest

import pyttn
from pyttn import fermion_mode, ntree, tls_mode
from pyttn.oqs import BosonicBath, ESPRITDecomposition
from pyttn.oqs.baths.bath import BathCoupling
from pyttn.oqs.method_builder import TEMPO, LiouvilleUnitary, Method, MethodBuilder, Unitary
from pyttn.oqs.model import OQSModel
from pyttn.oqs.tempo import Tempo
from pyttn.oqs.tempo.influence import influence_coefficients_exponential
from pyttn.oqs.tempo.tree_engine import TreeTempo
from pyttn.ttns.sop import OperatorBuilder, SystemInfo
from pyttn.ttns.ttns.topology_tree import TopoTree

# pyTTN's "sx"/"sz" are the Pauli matrices, so a spin operator carries an explicit half
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
SX, SZ = 0.5 * PAULI_X, 0.5 * PAULI_Z
IDENTITY = np.eye(2, dtype=complex)

ALPHA, WC, S = 0.2, 5.0, 1
DT = 0.05
DK_A, ZK_A = np.array([0.4 + 0.1j, 0.15 - 0.05j]), np.array([0.6 + 2.0j, 1.7 + 0.3j])
DK_B, ZK_B = np.array([0.25 - 0.08j, 0.1 + 0.03j]), np.array([0.9 + 1.1j, 2.3 - 0.4j])


def _spectral_density(w):
    return np.abs(np.pi / 2 * ALPHA * WC * np.power(w / WC, S) * np.exp(-np.abs(w / WC))) * np.where(w > 0, 1.0, -1.0)


def _kron(*ops):
    out = np.array([[1.0]], dtype=complex)
    for op in ops:
        out = np.kron(out, op)
    return out


# ------------------------------------------------------------------ dense reference

def _liouville_propagator(U):
    """U rho U^dagger in the |a><b| basis with index a*d + b."""
    return np.kron(U, U.conj())


class DenseTempo:
    """A dense augmented density tensor with nmemory legs of the full system Liouville index.

    The direct multi-mode transcription of :class:`Tempo`: leg m holds the system's Liouville index
    m steps ago, the propagator is fused into the step operator, and every influence factor is
    applied leg by leg.  It is the oracle the tree engine is checked against, and its tensor has
    (d_sys^2)^nmemory entries, so it is only usable for two spins with a short memory.
    """

    def __init__(self, H, couplings, dt, nmemory, rho0):
        from scipy.linalg import expm

        self.d = H.shape[0]
        self.d2 = self.d * self.d
        self.K = nmemory
        self.dt = dt
        self.etas = [eta for _, eta in couplings]
        pairs = [(a, b) for a in range(self.d) for b in range(self.d)]
        self.sp = np.array([[np.real(A[a, a]) for A, _ in couplings] for a, _ in pairs])
        self.sm = np.array([[np.real(A[b, b]) for A, _ in couplings] for _, b in pairs])
        self.x = self.sp - self.sm

        self.P = _liouville_propagator(expm(-1j * H * dt))
        self.P_edge = _liouville_propagator(expm(-0.5j * H * dt))

        e0 = np.array([eta[0] for eta in self.etas])
        self.self_f = np.exp(-np.sum(self.x * (e0 * self.sp - np.conj(e0) * self.sm), axis=1))

        if 16 * self.d2 ** self.K > 200 << 20:
            raise MemoryError("The dense reference tensor would be larger than 200 MB.")
        self.T = np.zeros([self.d2] * self.K, dtype=complex)
        self.T[tuple([slice(None)] + [0] * (self.K - 1))] = self.self_f * (self.P_edge @ rho0.reshape(-1))
        self.nstep = 0

    def _factor(self, m):
        em = np.array([eta[m] for eta in self.etas])
        y = em * self.sp - np.conj(em) * self.sm
        return np.exp(-(self.x @ y.T))

    def step(self):
        nactive = min(self.nstep + 2, self.K)
        S = self.T.sum(axis=self.K - 1)
        T = np.einsum("ij,j...->ij...", self.P, S)
        T *= self.self_f.reshape([-1] + [1] * (self.K - 1))
        for m in range(1, nactive):
            shape = [self.d2] + [1] * (self.K - 1)
            shape[m] = self.d2
            T *= self._factor(m).reshape(shape)
        self.T = T
        self.nstep += 1

    def rho(self):
        v = self.T
        for _ in range(self.K - 1):
            v = v.sum(axis=-1)
        return (self.P_edge @ v).reshape(self.d, self.d)


# --------------------------------------------------------------------- fixtures

def _two_spin_pieces(omega_a=1.3, omega_b=0.7, coupling=0.9):
    """The labelled and the dense form of the same two-spin Hamiltonian, with A before B."""
    sysinfo = SystemInfo()
    sysinfo["A"], sysinfo["B"] = tls_mode(), tls_mode()
    b = OperatorBuilder()
    labelled = b.wrap(
        0.5 * omega_a * b.op("sx", "A") + 0.5 * omega_b * b.op("sx", "B") + 0.25 * coupling * b.op("sz", "A") * b.op("sz", "B")
    ).to_lCSOP()
    dense = omega_a * _kron(SX, IDENTITY) + omega_b * _kron(IDENTITY, SX) + coupling * _kron(SZ, SZ)
    topology = TopoTree(ntree("(1(2)(2))"), ["A", "B"])
    return sysinfo, labelled, dense, topology


def _two_spin_state():
    rho = np.zeros((2, 2), dtype=complex)
    rho[0, 0] = 1.0
    return {"A": rho.copy(), "B": rho.copy()}


def _trajectory(engine, nsteps, observables):
    values = [[np.real(np.trace(O @ engine.rho())) for O in observables]]
    for _ in range(nsteps):
        engine.step()
        values.append([np.real(np.trace(O @ engine.rho())) for O in observables])
    return np.array(values)


def _tree_vs_dense(couplings, nmemory, nsteps=20, tol=1e-14, propagator="auto"):
    """The largest deviation of the tree engine from the dense reference, on both spins."""
    sysinfo, labelled, dense, topology = _two_spin_pieces()
    memories = {}
    for label, svals, eta in couplings:
        memories.setdefault(label, []).append((svals, eta))
    engine = TreeTempo(topology, sysinfo, labelled, memories, DT, nmemory, _two_spin_state(), tol=tol, nbond=0, propagator=propagator)

    dense_couplings = [(_kron(SZ, IDENTITY) if label == "A" else _kron(IDENTITY, SZ), eta) for label, _, eta in couplings]
    rho0 = np.zeros((4, 4), dtype=complex)
    rho0[0, 0] = 1.0
    reference = DenseTempo(dense, dense_couplings, DT, nmemory, rho0)

    observables = [_kron(SZ, IDENTITY), _kron(IDENTITY, SZ)]
    tree = _trajectory(engine, nsteps, observables)
    exact = _trajectory(reference, nsteps, observables)
    return np.max(np.abs(tree - exact), axis=0), engine


def _spin_boson_model(tag="phonon", coupling_label="A", nmodes=2, decomposition_K=4):
    """A two-spin model with one bath coupled to one of the spins, ready for the tempo builder."""
    sysinfo = SystemInfo()
    labels = ["A", "B"][:nmodes]
    for label in labels:
        sysinfo[label] = tls_mode()
    b = OperatorBuilder()
    expression = 0.5 * 1.3 * b.op("sx", "A")
    if nmodes > 1:
        expression = expression + 0.5 * 0.7 * b.op("sx", "B") + 0.25 * 0.9 * b.op("sz", "A") * b.op("sz", "B")
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(expression).to_lCSOP())

    bath = BosonicBath(_spectral_density, beta=None)
    c = OperatorBuilder()
    model.add_bath(bath, c.wrap(0.5 * c.op("sz", coupling_label)).to_lCSOP(), tag=tag,
                   params={"tempo": {"decomposition": ESPRITDecomposition(K=decomposition_K, tmax=2.0, Nt=41)},
                           "heom": {"decomposition": ESPRITDecomposition(K=decomposition_K, tmax=2.0, Nt=41), "degree": 2, "chi0": 8, "chi": 32}})
    return model, bath


# ------------------------------------------------------------------------ tests

def test_one_mode_matches_the_single_site_engine():
    """One mode through the builder reproduces Tempo's bond dimension and trajectory."""
    nmemory, nsteps, tol = 5, 20, 1e-10
    model, bath = _spin_boson_model(nmodes=1)
    build = MethodBuilder(model, TEMPO(dt=DT, nmemory=nmemory, tol=tol)).build()
    engine = build.propagator

    dk, zk = bath.expfit(ESPRITDecomposition(K=4, tmax=2.0, Nt=41))[:2]
    eta = influence_coefficients_exponential(dk, zk, DT, nmemory)
    rho0 = np.zeros((2, 2), dtype=complex)
    rho0[0, 0] = 1.0

    tree = _trajectory(engine, nsteps, [SZ])
    with Tempo(1.3 * SX, np.real(np.diag(0.5 * PAULI_Z)), eta, DT, nmemory, rho0, tol=tol, nbond=0) as reference:
        single = _trajectory(reference, nsteps, [SZ])
        assert engine.maximum_bond_dimension == reference.maximum_bond_dimension
    assert np.max(np.abs(tree - single)) < 1e-8


@pytest.mark.parametrize("case", ["one_bath", "two_baths", "shared_mode"])
def test_two_spins_match_the_dense_reference(case):
    """Two spins with one, two, or two shared baths reproduce the dense augmented density tensor."""
    nmemory = 5 if case == "one_bath" else 4
    eta_a = influence_coefficients_exponential(DK_A, ZK_A, DT, nmemory)
    eta_b = influence_coefficients_exponential(DK_B, ZK_B, DT, nmemory)
    svals = np.real(np.diag(SZ))
    couplings = {
        "one_bath": [("A", svals, eta_a)],
        "two_baths": [("A", svals, eta_a), ("B", svals, eta_b)],
        "shared_mode": [("A", svals, eta_a), ("A", svals, eta_b)],
    }[case]
    deviation, engine = _tree_vs_dense(couplings, nmemory)
    assert np.max(deviation) < 1e-9


def test_strongly_complex_influence_coefficients_match_the_dense_reference():
    """A kernel whose imaginary part is as large as its real part: the case a difference-only past record gets wrong."""
    nmemory = 5
    eta = 0.35 * np.exp(1j * 0.9 * np.arange(nmemory + 1)) * np.exp(-0.3 * np.arange(nmemory + 1))
    deviation, _ = _tree_vs_dense([("A", np.real(np.diag(SZ)), eta)], nmemory)
    assert np.max(deviation) < 1e-9


def test_trotterised_propagator_matches_the_dense_one():
    """The Trotterised propagation agrees with the dense one, and its error falls as the square of the time step."""
    pytest.importorskip("pyttn", reason="pyttn is required")
    if not hasattr(pyttn, "TrotterSequence"):
        pytest.skip("this pyTTN build has no TrotterSequence")

    nmemory = 3
    errors = []
    for steps, scale in ((4, 1.0), (8, 0.5)):
        eta = influence_coefficients_exponential(DK_A, ZK_A, scale * DT, nmemory)
        sysinfo, labelled, _, topology = _two_spin_pieces()
        memories = {"A": [(np.real(np.diag(SZ)), eta)]}
        trajectories = []
        for propagator in ("dense", "trotter"):
            engine = TreeTempo(topology, sysinfo, labelled, memories, scale * DT, nmemory, _two_spin_state(), tol=1e-12, nbond=0, propagator=propagator)
            trajectories.append(_trajectory(engine, steps, [_kron(SZ, IDENTITY)]))
        errors.append(np.max(np.abs(trajectories[0] - trajectories[1])))

    assert errors[0] > errors[1]
    assert 2.5 < errors[0] / errors[1] < 6.0


def test_multi_site_coupling_is_rejected():
    """A coupling operator spread over two modes has no per-mode memory chain."""
    model, _ = _spin_boson_model()
    b = OperatorBuilder()
    model.baths[0].channels[0] = BathCoupling(b.wrap(b.op("sz", "A") * b.op("sz", "B")).to_lCSOP())
    with pytest.raises(ValueError, match="single-site"):
        MethodBuilder(model, TEMPO(dt=DT, nmemory=4)).build()


def test_non_diagonal_coupling_is_rejected():
    """A coupling operator that is not diagonal in its mode's basis is rejected rather than rotated."""
    model, _ = _spin_boson_model()
    b = OperatorBuilder()
    model.baths[0].channels[0] = BathCoupling(b.wrap(b.op("sx", "A")).to_lCSOP())
    with pytest.raises(ValueError, match="not diagonal"):
        MethodBuilder(model, TEMPO(dt=DT, nmemory=4)).build()


def test_non_commuting_couplings_are_rejected():
    """Two baths on one mode whose coupling operators do not commute are rejected, naming both."""
    model, bath = _spin_boson_model()
    b = OperatorBuilder()
    model.add_bath(bath, b.wrap(b.op("sx", "A")).to_lCSOP(), tag="other",
                   params={"tempo": {"decomposition": ESPRITDecomposition(K=4, tmax=2.0, Nt=41)}})
    with pytest.raises(ValueError):
        MethodBuilder(model, TEMPO(dt=DT, nmemory=4)).build()


def test_fermionic_system_is_rejected():
    """A fermionic mode's Jordan-Wigner string is not a single-site operator."""
    sysinfo = SystemInfo()
    sysinfo["f"] = fermion_mode()
    b = OperatorBuilder()
    model = OQSModel(system_info=sysinfo, system_generator=b.wrap(b.op("n", "f")).to_lCSOP())
    bath = BosonicBath(_spectral_density, beta=None)
    c = OperatorBuilder()
    model.add_bath(bath, c.wrap(c.op("n", "f")).to_lCSOP(), tag="phonon",
                   params={"tempo": {"decomposition": ESPRITDecomposition(K=4, tmax=2.0, Nt=41)}})
    with pytest.raises(NotImplementedError):
        MethodBuilder(model, TEMPO(dt=DT, nmemory=4)).build()


def test_multi_channel_bath_is_rejected():
    """Only single-channel baths have one influence functional per mode."""
    model, _ = _spin_boson_model()
    b = OperatorBuilder()
    model.baths[0].channels.append(BathCoupling(b.wrap(b.op("sz", "B")).to_lCSOP()))
    with pytest.raises(NotImplementedError):
        MethodBuilder(model, TEMPO(dt=DT, nmemory=4)).build()


def test_method_enum_and_registry():
    """The builder is reachable through the registry, by string and by enum."""
    model, _ = _spin_boson_model()
    build = MethodBuilder(model, TEMPO(dt=DT, nmemory=3, tol=1e-8)).build()
    assert build.generator is None
    assert build.propagator is not None
    assert build.trace_state is not None
    assert set(build.site_map) == set(build.topology.leaf_order())
    # the trace is kept to within the truncation tolerance of the build
    assert np.abs(np.trace(build.propagator.rho()) - 1.0) < 1e-7


def test_two_spins_against_heom():
    """A bath on one spin of a two-spin system agrees with the HEOM builder, on a memory time and a shared time grid."""
    tmax, dt_tempo, dt_heom = 0.6, DT, DT / 4
    model, _ = _spin_boson_model(decomposition_K=6)

    build = MethodBuilder(model, TEMPO(dt=dt_tempo, nmemory=int(round(tmax / dt_tempo)), tol=1e-10)).build()
    tempo = build.propagator
    # by label, not by position: the proposed topology need not order the modes as written here
    times, tempo_values = [tempo.time], [[np.real(tempo.expect({label: SZ})) for label in ("A", "B")]]
    while times[-1] < tmax - 1e-9:
        tempo.step()
        times.append(tempo.time)
        tempo_values.append([np.real(tempo.expect({label: SZ})) for label in ("A", "B")])
    tempo_values = np.array(tempo_values)

    heom = MethodBuilder(model, "heom").build(chi=(8, 32))
    A = pyttn.ttn(heom.topology.tree, heom.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(heom.system_modes.nmodes())])
    H = pyttn.sop_operator(heom.generator, A, heom.system_modes)
    mel = pyttn.matrix_element(A, heom.trace_state)
    observables = [pyttn.site_operator(pyttn.sOP("sz", heom.site_map[label]), heom.system_modes) for label in ("A", "B")]

    integrator = pyttn.tdvp(A, H, expansion="subspace", krylov_dim=12, subspace_neigs=2)
    integrator.coefficient = -1.0j
    integrator.dt = dt_heom
    heom_values = [[0.5 * np.real(mel(op, A, heom.trace_state)) for op in observables]]
    for _ in range(int(round(tmax / dt_heom))):
        integrator.step(A, H)
        heom_values.append([0.5 * np.real(mel(op, A, heom.trace_state)) for op in observables])
    heom_values = np.array(heom_values)

    # the two runs take different steps, so they are differenced only at the times they share
    reference = np.array([heom_values[int(round(t / dt_heom))] for t in times])
    assert np.max(np.abs(tempo_values - reference)) < 1e-4


@pytest.mark.parametrize("engine_kind", ["tree", "single"])
def test_a_memory_longer_than_1024_steps_reads_out_finitely(engine_kind):
    """The readout sums every past leg with the all ones vector.  Built as a normalised product state, that probe carried
    2^n on its root and overflowed past 1023 legs, so every density matrix read NaN; at early times a long memory must also
    reproduce a short one exactly, since the legs beyond the elapsed time are still empty."""
    nsteps, tol = 3, 1e-10
    model, bath = _spin_boson_model(nmodes=1)
    dk, zk = bath.expfit(ESPRITDecomposition(K=4, tmax=2.0, Nt=41))[:2]
    rho0 = np.zeros((2, 2), dtype=complex)
    rho0[0, 0] = 1.0

    def run(nmemory):
        if engine_kind == "tree":
            return _trajectory(MethodBuilder(model, TEMPO(dt=DT, nmemory=nmemory, tol=tol)).build().propagator, nsteps, [SZ])
        eta = influence_coefficients_exponential(dk, zk, DT, nmemory)
        with Tempo(1.3 * SX, np.real(np.diag(0.5 * PAULI_Z)), eta, DT, nmemory, rho0, tol=tol, nbond=0) as engine:
            return _trajectory(engine, nsteps, [SZ])

    long = run(1100)
    assert np.all(np.isfinite(long))
    assert np.max(np.abs(long - run(16))) < 1e-12
