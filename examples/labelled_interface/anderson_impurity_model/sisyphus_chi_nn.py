# This files is part of the pyTTN package.
# (C) Copyright 2026 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import resource
import time

import numpy as np

import pyttn
from pyttn import oqs
from pyttn.ttns.sop import SystemInfo


def smooth_flat_hybridisation(J0, W, ws):
    """The uniform hybridisation function with smooth step edges,
    :math:`\\Gamma(\\omega) = \\Gamma_0/[(1+e^{(\\omega-W)/w_s})(1+e^{-(\\omega+W)/w_s})]`.

    :param J0: The hybridisation strength :math:`\\Gamma_0`
    :type J0: float
    :param W: The half-bandwidth
    :type W: float
    :param ws: The edge smoothing width
    :type ws: float
    :return: A function evaluating the hybridisation function
    :rtype: Callable[[np.ndarray], np.ndarray]
    """
    def Jw(w):
        from scipy.special import expit

        return J0 * expit((W - w) / ws) * expit((W + w) / ws)

    return Jw


class CachedESPRIT(oqs.ESPRITDecomposition.__mro__[1]):
    """An ESPRIT decomposition with a file cache keyed on the correlation function.

    The bath fit is by far the most expensive part of building the generator (the
    reference C(t) is evaluated by adaptive quadrature at thousands of points), and
    every task of a campaign row shares the identical bath.  This wrapper probes the
    channel's C(t) at a handful of times (seconds), keys the cache on the probe
    values together with the fit parameters - so the two lead channels and any
    change of (T, J0, W, ws, K, tmax, Nt) are distinguished automatically - and
    only performs the full sampling and fit on a miss.

    :param K: The number of exponentials
    :type K: int
    :param tmax: The fit window
    :type tmax: float
    :param Nt: The number of sample points
    :type Nt: int
    :param cache_dir: The directory holding cached fits
    :type cache_dir: str
    """

    _probe_times = np.array([0.0, 0.317, 1.73, 5.29, 17.71, 53.9])

    def __init__(self, K, tmax, Nt, cache_dir):
        self.inner = oqs.ESPRITDecomposition(K=K, tmax=tmax, Nt=Nt)
        self.K, self.tmax, self.Nt = K, tmax, Nt
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def __call__(self, Ctfn):
        import hashlib

        pv = np.asarray(Ctfn(self._probe_times[self._probe_times <= self.tmax]), dtype=np.complex128)
        key = hashlib.sha256(
            np.round(pv, 10).tobytes() + f"K{self.K}_tmax{self.tmax}_Nt{self.Nt}".encode()
        ).hexdigest()[:20]
        path = os.path.join(self.cache_dir, f"bathfit_{key}.npz")
        if os.path.exists(path):
            data = np.load(path)
            dk, zk = data["dk"], data["zk"]
            return dk, zk, (lambda t, dk=dk, zk=zk: sum(d * np.exp(-z * np.asarray(t)) for d, z in zip(np.ravel(dk), np.ravel(zk))))
        dk, zk, fitfn = self.inner(Ctfn)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            np.savez(f, dk=np.asarray(dk, dtype=np.complex128), zk=np.asarray(zk, dtype=np.complex128))
        os.replace(tmp, path)
        return dk, zk, fitfn


def chi_nn_dynamics(Nimp, ng0, T, J0, K, chi, dt, W=20.0, ws=1.0, chi0=16, tmax=100.0, t_relax=100.0, relax_dt=None, relax_stride=20, relax_tol=1e-8, max_children=2, bath_cache=None, fit_only=False, init="filled", spawning_threshold=1e-6, unoccupied_threshold=1e-4, ofname="chi_nn.h5", probe=False, verbose=True):
    """The thermal island charge susceptibility of the Sisyphus (Coulomb-blockade) model,

    .. math::
        \\chi_{nn}(t) = \\frac{i}{\\hbar}\\theta(t)\\langle[\\hat N(t), \\hat N(0)]\\rangle,

    for an island of Nimp orbitals with charging energy :math:`E_c = 1` at gate charge
    ng0, each orbital tunnel-coupled to its own wide flat lead, computed nonperturbatively
    with the fermionic HEOM in three stages: relaxation to the thermal stationary state,
    application of the total charge :math:`\\hat N` from the left and from the right of
    the density operator (the right application acts on the tilde modes: :math:`\\hat N`
    is parity-even and diagonal, so :math:`\\rho\\hat N` vectorises to the tilde-copy
    number operators with no fermionic sign factors), and evolution of both under the
    HEOM generator reading :math:`C_\\pm(t)` off against the trace state.  At
    equilibrium :math:`C_- = C_+^*`, which is recorded as a consistency check; the
    frequency-dependent susceptibility follows by exponential-pole fitting of
    :math:`\\chi_{nn}(t)` in post-processing.

    The stationary state is reached by evolving the physical initial state under the
    (dissipative) HEOM generator until the island charge settles, rather than by solving
    for the stationary eigenvector.

    In units :math:`E_c = \\hbar = k_B = 1`.  The measured resonator quantities follow
    as :math:`\\delta\\omega = \\tfrac{1}{2}(2 E_c \\delta n_g)^2\\,\\mathrm{Re}\\,
    \\chi_{nn}(\\omega_0)` and :math:`\\delta\\kappa = -(2 E_c \\delta n_g)^2\\,
    \\mathrm{Im}\\,\\chi_{nn}(\\omega_0)`.

    :param Nimp: The number of island orbitals
    :type Nimp: int
    :param ng0: The static gate charge
    :type ng0: float
    :param T: The temperature in units of the charging energy
    :type T: float
    :param J0: The hybridisation strength in units of the charging energy
    :type J0: float
    :param K: The number of exponentials per channel of each orbital's lead
    :type K: int
    :param chi: The maximum bond dimension
    :type chi: int
    :param dt: The correlation-function timestep
    :type dt: float
    :param W: The lead half-bandwidth, defaults to 20
    :type W: float, optional
    :param ws: The band-edge smoothing width, defaults to 1
    :type ws: float, optional
    :param chi0: The initial bond dimension, defaults to 16
    :type chi0: int, optional
    :param tmax: The correlation evolution window, defaults to 100
    :type tmax: float, optional
    :param t_relax: The maximum time to relax for before giving up on the stationary state, defaults to 100
    :type t_relax: float, optional
    :param relax_dt: The relaxation timestep; ``None`` uses ``5 * dt``, defaults to None
    :type relax_dt: float, optional
    :param relax_stride: The number of relaxation steps between convergence checks, defaults to 20
    :type relax_stride: int, optional
    :param relax_tol: The convergence tolerance on the island charge between checks, defaults to 1e-8
    :type relax_tol: float, optional
    :param max_children: The cap on the number of children of any node of the system topology; the island's interaction graph is complete, so without it the topology is a star and converges poorly, defaults to 2
    :type max_children: int, optional
    :param spawning_threshold: The subspace expansion spawning threshold, defaults to 1e-6
    :type spawning_threshold: float, optional
    :param unoccupied_threshold: The subspace expansion unoccupied threshold, defaults to 1e-4
    :type unoccupied_threshold: float, optional
    :param ofname: The name of the output file, defaults to "chi_nn.h5"
    :type ofname: str, optional
    :param probe: Whether to emit stage timings and memory usage alongside the results, defaults to False
    :type probe: bool, optional
    :param verbose: Whether to print progress, defaults to True
    :type verbose: bool, optional
    :return: The times, C+(t) and C-(t)
    :rtype: tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    timings = {}
    t_start = time.perf_counter()

    # --- model: island orbitals with the charging interaction, no resonator ---
    # E_c (sum_i n_i - ng0)^2 expanded without same-site products (n_i^2 = n_i):
    # sum_i (1 - 2 ng0) n_i + 2 sum_{i<j} n_i n_j (constant dropped)
    @pyttn.operator
    def H():
        h = (1.0 - 2.0 * ng0) * pyttn.fop("n", "c_0")
        for i in range(1, Nimp):
            h += (1.0 - 2.0 * ng0) * pyttn.fop("n", f"c_{i}")
        for i in range(Nimp):
            for j in range(i + 1, Nimp):
                h += 2.0 * pyttn.fop("n", f"c_{i}") * pyttn.fop("n", f"c_{j}")
        return h

    @pyttn.operator
    def cdag():
        cd = pyttn.fop("cdag", "c_0")
        for i in range(1, Nimp):
            cd += pyttn.fop("cdag", f"c_{i}")
        return cd

    @pyttn.operator
    def c():
        cv = pyttn.fop("c", "c_0")
        for i in range(1, Nimp):
            cv += pyttn.fop("c", f"c_{i}")
        return cv

    sysinfo = SystemInfo({f"c_{i}": pyttn.fermion_mode() for i in range(Nimp)})
    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())

    bath = oqs.FermionicBath(smooth_flat_hybridisation(J0, W, ws), beta=1.0 / T)
    nstep = int(round(tmax / dt))
    if bath_cache is not None:
        decomp = CachedESPRIT(K, tmax, max(nstep, 500), bath_cache)
    else:
        decomp = oqs.ESPRITDecomposition(K=K, tmax=tmax, Nt=max(nstep, 500))

    # One independent lead per island orbital, coupling only to that orbital.  The
    # hybridisation is unchanged per orbital; what changes is that the orbitals are no
    # longer coupled to one another through a shared bath.  K counts exponentials per
    # channel per bath, so the auxiliary-mode count scales with Nimp.
    for i in range(Nimp):
        @pyttn.operator
        def cdag_i(i=i):
            return pyttn.fop("cdag", f"c_{i}")

        @pyttn.operator
        def c_i(i=i):
            return pyttn.fop("c", f"c_{i}")

        model.add_bath(bath, oqs.BathCoupling(cdag_i(), c_i()), tag=f"env_{i}")

    # The charging term couples every pair of orbitals, so the interaction graph is complete
    # and the proposed topology would be a star: every orbital, and the bath hanging off it,
    # a direct child of the root, with all inter-orbital correlation forced through the one
    # root tensor.  Capping the node degree makes the generator insert logical nodes instead,
    # grouping the orbitals hierarchically by interaction weight.
    heom = oqs.HEOM(oqs.ExpFitOptions(decomp, Ef=0.0, attachment="branch", degree=2, chi=(chi0, chi)))
    result = oqs.MethodBuilder(model, heom).build(chi=(chi0, chi), jordan_wigner_ordering="tree", topology_options={"max_children": max_children})
    timings["build"] = time.perf_counter() - t_start
    if fit_only:
        if verbose:
            print(f"fit_only: bath fit cached ({timings['build']:.1f}s)", flush=True)
        return None, None, None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    # one vector iterator per bath: leaf "env_3_17" belongs to bath "env_3"
    bath_vecs = {tag: iter(b.initial_product_state(method="heom")) for tag, b in result.baths.items()}
    if init == "filled":
        # occupy round(ng0) orbitals: a pure product state (the same proven-stable
        # class as the empty init) whose relaxation distance is at most half an
        # electron everywhere - and small deep in the charge plateaus, exactly where
        # tunnelling rates are thermally suppressed.  Preferred over the thermal
        # mixture: mixed-state relaxation needs appreciably more bond dimension and
        # leaks trace when chi saturates (measured 2026-08-24).
        n0 = int(round(ng0))
        occupied = np.array([0, 0, 0, -1.0j], dtype=np.complex128)
        empty_v = np.array([1, 0, 0, 0], dtype=np.complex128)
        island_vecs = {}
        filled_count = 0
        for lab in result.topology.leaf_order():
            if lab.startswith("c_"):
                island_vecs[lab] = occupied if filled_count < n0 else empty_v
                filled_count += 1
        A.set_product([island_vecs[lab] if lab.startswith("c_") else next(bath_vecs[lab.rsplit("_", 1)[0]]) for lab in result.topology.leaf_order()])
    elif init == "thermal":
        # classical Gibbs state of the isolated island: P(N) ~ C(Nimp,N) exp(-(N-ng0)^2/T)
        # over the charge sectors, spread uniformly over the degenerate orbitals.  The
        # per-orbital mixed state vec(diag(1-p, p)) = (1-p, 0, 0, -i p) in the
        # superfermion convention is Hermitian and parity-even, and leaves the
        # relaxation only the O(J0) hybridisation dressing to build - in particular
        # the relaxation distance is small deep in the charge plateaus, exactly where
        # tunnelling rates are thermally suppressed.
        from math import comb

        Ns = np.arange(Nimp + 1)
        PN = np.array([comb(Nimp, int(n)) for n in Ns]) * np.exp(-((Ns - ng0) ** 2) / T)
        PN /= PN.sum()
        pocc = float((Ns * PN).sum()) / Nimp
        impurity = np.array([1.0 - pocc, 0, 0, -1.0j * pocc], dtype=np.complex128)
    else:
        impurity = np.array([1, 0, 0, 0], dtype=np.complex128)
    if init != "filled":
        A.set_product([impurity if lab.startswith("c_") else next(bath_vecs[lab.rsplit("_", 1)[0]]) for lab in result.topology.leaf_order()])

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    ref = result.trace_state

    # total charge, left (ket) and right (tilde) applications
    def charge_op(tilde):
        from pyttn.ttnpp import SOP_complex

        S = SOP_complex(len(result.site_map))
        S += sum_charge(result, tilde=tilde)
        return pyttn.sop_operator(S, A, result.system_modes)

    n_left = charge_op(False)
    n_right = charge_op(True)
    mel = pyttn.matrix_element(A)

    def expval(op, state, m):
        # conjugate-consistent <<I|op|state>>/<<I|state>>
        return np.conj(complex(m(op, state, ref))) / complex(m(ref, state))

    # --- stage 1: thermal stationary state by relaxation ---
    # The HEOM generator is dissipative, so simply evolving a physical initial state
    # relaxes it to the stationary state; no eigensolver is involved.  Relax in blocks of
    # `relax_stride` steps and stop once the island charge has settled.
    t0 = time.perf_counter()
    relax_dt = relax_dt if relax_dt is not None else 5 * dt
    sweep = pyttn.tdvp(A, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=10)
    sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, 0
    sweep.dt, sweep.coefficient = relax_dt, -1.0j

    nblocks = max(1, int(round(t_relax / (relax_dt * relax_stride))))
    prev = None
    blocks = 0
    block_times = []
    for blocks in range(1, nblocks + 1):
        ts = time.perf_counter()
        for _ in range(relax_stride):
            sweep.step(A, h)
        block_times.append(time.perf_counter() - ts)
        cur = expval(n_left, A, mel)
        if verbose:
            print(f"  relax t={blocks * relax_stride * relax_dt:8.2f}  N={cur.real:+.8f}  Tr={complex(mel(ref, A)).real:.8f}  maxchi={A.maximum_bond_dimension()}  [{block_times[-1]:.1f}s]", flush=True)
        if prev is not None and abs(cur - prev) < relax_tol:
            break
        prev = cur
    timings["steady_state"] = time.perf_counter() - t0
    timings["relax_blocks"] = blocks
    timings["relax_t"] = blocks * relax_stride * relax_dt
    timings["relax_block_time"] = float(np.median(block_times))
    timings["relax_converged"] = bool(prev is not None and blocks < nblocks)

    Z = complex(mel(ref, A))
    N_ss = expval(n_left, A, mel)

    # --- stages 2+3: apply N from left and right, evolve, record C±(t) ---
    def correlate(op_apply):
        B = op_apply @ A
        melB = pyttn.matrix_element(B)
        sweep = pyttn.tdvp(B, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=10)
        sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, 0
        sweep.dt, sweep.coefficient = dt, -1.0j
        C = np.zeros(nstep + 1, dtype=np.complex128)
        C[0] = np.conj(complex(melB(n_left, B, ref))) / Z
        step_times = []
        for i in range(nstep):
            ts = time.perf_counter()
            sweep.step(B, h)
            step_times.append(time.perf_counter() - ts)
            C[i + 1] = np.conj(complex(melB(n_left, B, ref))) / Z
        return C, float(np.median(step_times)), int(B.maximum_bond_dimension())

    t0 = time.perf_counter()
    Cp, tstep_p, chi_p = correlate(n_left)
    timings["correlate_plus"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Cm, tstep_m, chi_m = correlate(n_right)
    timings["correlate_minus"] = time.perf_counter() - t0
    timings["corr_step_time"] = 0.5 * (tstep_p + tstep_m)
    timings["corr_maxchi"] = max(chi_p, chi_m)

    ts_grid = np.arange(nstep + 1) * dt
    hermiticity_dev = float(np.max(np.abs(Cm - np.conj(Cp))))
    timings["total"] = time.perf_counter() - t_start
    timings["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    if ofname is not None:
        import h5py

        with h5py.File(ofname, "w") as f:
            f["t"] = ts_grid
            f["Cp"] = Cp
            f["Cm"] = Cm
            f["N_ss"] = np.complex128(N_ss)
            f["trace_ss"] = np.complex128(Z)
            f["hermiticity_dev"] = hermiticity_dev
            f["runtime"] = np.full(nstep + 1, timings["total"])
            for k, v in timings.items():
                f.attrs[k] = v
            for k, v in dict(Nimp=Nimp, ng0=ng0, T=T, J0=J0, K=K, chi=chi, dt=dt, W=W, ws=ws, tmax=tmax).items():
                f.attrs[f"param_{k}"] = v
    if probe or verbose:
        print("PROBE " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in timings.items()}), flush=True)
        print(f"N_ss={N_ss.real:+.8f}  hermiticity |C- - C+*| = {hermiticity_dev:.3e}", flush=True)
    return ts_grid, Cp, Cm


def sum_charge(result, tilde=False):
    """The total island charge operator as a labelled sum, on the ket modes or (for
    right multiplication of the density operator) on the tilde modes."""
    from pyttn import sOP, sSOP

    S = sSOP()
    for lab, idx in result.site_map.items():
        if lab.startswith("c_") and lab.endswith("~") == tilde:
            S += sOP("n", idx)
    return S


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Thermal island charge susceptibility of the Sisyphus model with the fermionic HEOM (units E_c = hbar = k_B = 1)")
    parser.add_argument("--Nimp", type=int, default=6)
    parser.add_argument("--ng0", type=float, default=0.5)
    parser.add_argument("--T", type=float, default=0.05)
    parser.add_argument("--J0", type=float, default=0.1, help="hybridisation strength Gamma_0 / E_c")
    parser.add_argument("--K", type=int, default=4, help="exponentials per channel of each orbital's lead")
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--chi0", type=int, default=16)
    parser.add_argument("--W", type=float, default=20.0)
    parser.add_argument("--ws", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--tmax", type=float, default=100.0)
    parser.add_argument("--t_relax", type=float, default=100.0, help="maximum stationary-state relaxation time")
    parser.add_argument("--relax_dt", type=float, default=None, help="relaxation timestep (default 5*dt)")
    parser.add_argument("--relax_stride", type=int, default=20, help="relaxation steps between convergence checks")
    parser.add_argument("--relax_tol", type=float, default=1e-8, help="convergence tolerance on the island charge")
    parser.add_argument("--max_children", type=int, default=2, help="cap on the number of children of any node of the system topology")
    parser.add_argument("--init", type=str, default="filled", choices=["filled", "thermal", "empty"], help="island initialisation: classical Gibbs occupations (thermal) or all-empty (empty)")
    parser.add_argument("--bath_cache", type=str, default=None, help="directory of cached bath fits; the fit is computed and stored on a miss")
    parser.add_argument("--fit_only", action="store_true", help="compute/cache the bath fit and build, then exit (head-node cache priming)")
    parser.add_argument("--fname", type=str, default="chi_nn.h5")
    parser.add_argument("--probe", action="store_true")

    args = parser.parse_args()
    chi_nn_dynamics(args.Nimp, args.ng0, args.T, args.J0, args.K, args.chi, args.dt, W=args.W, ws=args.ws, chi0=args.chi0, tmax=args.tmax, t_relax=args.t_relax, relax_dt=args.relax_dt, relax_stride=args.relax_stride, relax_tol=args.relax_tol, max_children=args.max_children, init=args.init, bath_cache=args.bath_cache, fit_only=args.fit_only, ofname=args.fname, probe=args.probe)
