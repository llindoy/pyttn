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


def chi_nn_dynamics(Nimp, ng0, T, J0, K, chi, dt, W=20.0, ws=1.0, chi0=16, tmax=100.0, ss_shift=1e-3, ss_max_sweeps=200, ss_tol=1e-8, ss_warm_t=10.0, ls_tol=1e-10, ls_max_iter=500, bath_cache=None, fit_only=False, init="filled", spawning_threshold=1e-6, unoccupied_threshold=1e-4, ofname="chi_nn.h5", probe=False, verbose=True):
    """The thermal island charge susceptibility of the Sisyphus (Coulomb-blockade) model,

    .. math::
        \\chi_{nn}(t) = \\frac{i}{\\hbar}\\theta(t)\\langle[\\hat N(t), \\hat N(0)]\\rangle,

    for an island of Nimp orbitals with charging energy :math:`E_c = 1` at gate charge
    ng0, tunnel-coupled to a wide flat lead, computed nonperturbatively with the
    fermionic HEOM in three stages: the thermal stationary state by shift-invert DMRG,
    application of the total charge :math:`\\hat N` from the left and from the right of
    the density operator (the right application acts on the tilde modes: :math:`\\hat N`
    is parity-even and diagonal, so :math:`\\rho\\hat N` vectorises to the tilde-copy
    number operators with no fermionic sign factors), and evolution of both under the
    HEOM generator reading :math:`C_\\pm(t)` off against the trace state.  At
    equilibrium :math:`C_- = C_+^*`, which is recorded as a consistency check; the
    frequency-dependent susceptibility follows by exponential-pole fitting of
    :math:`\\chi_{nn}(t)` in post-processing.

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
    :param K: The number of exponentials per lead channel in the bath fit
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
    :param ss_shift: The shift-invert spectral shift, defaults to 1e-3
    :type ss_shift: float, optional
    :param ss_max_sweeps: The maximum number of steady-state DMRG sweeps, defaults to 200
    :type ss_max_sweeps: int, optional
    :param ss_tol: The steady-state convergence tolerance on the monitored observables, defaults to 1e-8
    :type ss_tol: float, optional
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
    model.add_bath(bath, oqs.BathCoupling(cdag(), c()), tag="env", params={"decomposition": decomp, "Ef": 0.0, "attachment": "branch", "degree": 1, "chi0": chi0, "chi": chi})

    result = oqs.MethodBuilder(model, "heom").build(min_chi=chi0, max_chi=chi, jordan_wigner_ordering="tree")
    timings["build"] = time.perf_counter() - t_start
    if fit_only:
        if verbose:
            print(f"fit_only: bath fit cached ({timings['build']:.1f}s)", flush=True)
        return None, None, None

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    if init == "filled":
        n0 = int(round(ng0))
        occupied = np.array([0, 0, 0, -1.0j], dtype=np.complex128)
        empty_v = np.array([1, 0, 0, 0], dtype=np.complex128)
        island_vecs = {}
        filled_count = 0
        for lab in result.topology.leaf_order():
            if lab.startswith("c_"):
                island_vecs[lab] = occupied if filled_count < n0 else empty_v
                filled_count += 1
        bath_vecs = iter(result.baths["env"].initial_product_state(method="heom"))
        A.set_product([island_vecs[lab] if lab.startswith("c_") else next(bath_vecs) for lab in result.topology.leaf_order()])
    elif init == "thermal":
        from math import comb

        Ns = np.arange(Nimp + 1)
        PN = np.array([comb(Nimp, int(n)) for n in Ns]) * np.exp(-((Ns - ng0) ** 2) / T)
        PN /= PN.sum()
        pocc = float((Ns * PN).sum()) / Nimp
        impurity = np.array([1.0 - pocc, 0, 0, -1.0j * pocc], dtype=np.complex128)
    else:
        impurity = np.array([1, 0, 0, 0], dtype=np.complex128)
    if init != "filled":
        bath_vecs = iter(result.baths["env"].initial_product_state(method="heom"))
        A.set_product([impurity if lab.startswith("c_") else next(bath_vecs) for lab in result.topology.leaf_order()])

    Gs = type(result.generator)(result.generator)
    Gs *= 1.0j
    h_ss = pyttn.sop_operator(Gs, A, result.system_modes)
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
        # conjugate-consistent <<I|op|state>>/<<I|state>> (phase-safe for
        # eigensolver states carrying an arbitrary global phase)
        return np.conj(complex(m(op, state, ref))) / complex(m(ref, state))

    # --- stage 1: thermal stationary state ---
    t0 = time.perf_counter()
    from pyttn.ttnpp import adaptive_one_site_shift_invert_dmrg_complex

    if ss_warm_t > 0:
        # relaxation warm start: real-time evolution from the (Hermitian) physical
        # initial state biases the subsequent eigensolver into the physical sector
        # of the near-degenerate slow subspace at charge degeneracy
        wsweep = pyttn.tdvp(A, h, krylov_dim=12, expansion="subspace", subspace_neigs=2, subspace_krylov_dim=10)
        wsweep.spawning_threshold, wsweep.unoccupied_threshold, wsweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, 0
        wsweep.dt, wsweep.coefficient = 5 * dt, -1.0j
        for _ in range(int(round(ss_warm_t / (5 * dt)))):
            wsweep.step(A, h)
        if verbose:
            print(f"  warm relax to t={ss_warm_t}: N={expval(n_left, A, mel).real:+.8f}", flush=True)
    timings["warm_start"] = time.perf_counter() - t0

    d = adaptive_one_site_shift_invert_dmrg_complex(A, h_ss, 16, 10, 2, 1, 1)
    d.shift = ss_shift
    d.linear_solver_max_iter = ls_max_iter
    d.linear_solver_tol = ls_tol
    d.spawning_threshold, d.unoccupied_threshold, d.minimum_unoccupied = spawning_threshold, unoccupied_threshold, 0

    prev = None
    sweeps = 0
    sweep_times = []
    for sweeps in range(1, ss_max_sweeps + 1):
        ts = time.perf_counter()
        d.step(A, h_ss)
        sweep_times.append(time.perf_counter() - ts)
        cur = expval(n_left, A, mel)
        if verbose:
            print(f"  ss sweep {sweeps:3d}  E={complex(d.E()):.2e}  N={cur.real:+.8f}  maxchi={A.maximum_bond_dimension()}  [{sweep_times[-1]:.1f}s]", flush=True)
        if prev is not None and abs(cur - prev) < ss_tol:
            break
        prev = cur
    timings["steady_state"] = time.perf_counter() - t0
    timings["ss_sweeps"] = sweeps
    timings["ss_sweep_time"] = float(np.median(sweep_times))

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
            for k, v in {"Nimp": Nimp, "ng0": ng0, "T": T, "J0": J0, "K": K, "chi": chi, "dt": dt, "W": W, "ws": ws, "tmax": tmax}.items():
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
    parser.add_argument("--K", type=int, default=4, help="exponentials per lead channel")
    parser.add_argument("--chi", type=int, default=64)
    parser.add_argument("--chi0", type=int, default=16)
    parser.add_argument("--W", type=float, default=20.0)
    parser.add_argument("--ws", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--tmax", type=float, default=100.0)
    parser.add_argument("--ss_shift", type=float, default=1e-3)
    parser.add_argument("--ss_tol", type=float, default=1e-8)
    parser.add_argument("--ss_max_sweeps", type=int, default=200)
    parser.add_argument("--ss_warm_t", type=float, default=10.0)
    parser.add_argument("--init", type=str, default="filled", choices=["filled", "thermal", "empty"], help="island initialisation: classical Gibbs occupations (thermal) or all-empty (empty)")
    parser.add_argument("--bath_cache", type=str, default=None, help="directory of cached bath fits; the fit is computed and stored on a miss")
    parser.add_argument("--fit_only", action="store_true", help="compute/cache the bath fit and build, then exit (head-node cache priming)")
    parser.add_argument("--ls_tol", type=float, default=1e-10)
    parser.add_argument("--ls_max_iter", type=int, default=500)
    parser.add_argument("--fname", type=str, default="chi_nn.h5")
    parser.add_argument("--probe", action="store_true")

    args = parser.parse_args()
    chi_nn_dynamics(args.Nimp, args.ng0, args.T, args.J0, args.K, args.chi, args.dt, W=args.W, ws=args.ws, chi0=args.chi0, tmax=args.tmax, ss_shift=args.ss_shift, ss_max_sweeps=args.ss_max_sweeps, ss_tol=args.ss_tol, ss_warm_t=args.ss_warm_t, init=args.init, bath_cache=args.bath_cache, fit_only=args.fit_only, ls_tol=args.ls_tol, ls_max_iter=args.ls_max_iter, ofname=args.fname, probe=args.probe)
