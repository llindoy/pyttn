"""Effective charge-island model of a Sisyphus defect (arXiv:2607.15252): a metallic grain with charging energy, tunnel coupled
to an electronic reservoir, whose total charge couples to a microwave resonator.

Reduction from the multi-orbital model.  ``anderson_holstein.py`` keeps every island orbital, H_T = sum_kl V_kl c_k^dag d_l + h.c.
For a metallic grain (a dense orbital spectrum, many weakly transmitting channels) the island fermions are written as
d_l = exp(-i phi) psi_l, with n the excess charge and exp(+-i phi) raising/lowering it by one electron.  The tunnelling becomes
H_T = exp(-i phi) B + exp(i phi) B^dag, B = sum_kl V_kl c_k^dag psi_l the lead-island particle-hole operator.  With many channels
B is Gaussian, and for flat densities of states its spectral function is exactly Ohmic, since
int f(e) (1 - f(e + w)) de = w (n_B(w) + 1): the Ambegaokar-Eckern-Schon (AES) description [1, 2].  The charging energy stays
exact on the charge ladder, so the model is

    H = E_c (n - n_g0 - dng p)^2 + w0 a^dag a + T_+ B + T_- B^dag + H_bath,     T_+ = sum_n |n+1><n|,  p = i (a^dag - a) / sqrt(2),

with the island charge truncated to a window of charge states around n_g0.  B is written as (X_1 + i X_2)/sqrt(2) with X_1, X_2
two independent real Ohmic baths at the same temperature, so that <B B^dag> is the Ohmic correlation function and <B B> = 0 (the
particle-hole continuum conserves charge); the coupling becomes T_x X_1 + T_y X_2 with the Hermitian
T_x = (T_+ + T_-)/sqrt(2), T_y = i (T_+ - T_-)/sqrt(2).  With

    J(w) = (R_K / R_t) w exp(-w / w_c) / (4 pi)

the golden-rule rate of a charge transition that lowers the island energy by dE is
Gamma(dE) = 2 J(dE) (n_B(dE) + 1) = (dE / h) (R_K / R_t) / (1 - exp(-dE / k_B T)) for dE << w_c, the Orthodox rate of the paper
(SI Eq. S14).
The Gaussian (second cumulant) treatment of B is exact for many channels at any R_K / R_t, so the model reaches the strong
tunnelling regime (R_t <~ R_K) where Orthodox theory fails: charge-fluctuation renormalisation of E_c and lifetime broadening of
the degeneracy peaks [3-8].  It does not describe few-channel physics (single-orbital / Kondo-like islands) - use the
multi-orbital model for that.

Units: E_c = hbar = k_B = 1.  The resonator response is read from the ring-down of a small coherent state: <a>(t) is fitted to
A exp(-(kappa/2 + i w) t) after the island has relaxed, and the shifts from the bare resonator are compared with the paper's linear
response (SI Eqs. S32-S37, two charge states, Orthodox rate).

References for the charge-island model and strong tunnelling in the single-electron box:
  [1] V. Ambegaokar, U. Eckern, G. Schon, PRL 48, 1745 (1982) - effective action of tunnel junctions.
  [2] G. Schon, A. D. Zaikin, Phys. Rep. 198, 237 (1990) - quantum coherent effects and dissipative dynamics of small junctions.
  [3] K. A. Matveev, Sov. Phys. JETP 72, 892 (1991) - quantum fluctuations of the charge of a metal particle (strong tunnelling).
  [4] H. Grabert, PRB 50, 17364 (1994) - charge fluctuations in the single-electron box, expansion in the tunnelling conductance.
  [5] G. Falci, G. Schon, G. T. Zimanyi, PRL 74, 3257 (1995) - unified scaling theory of the single-electron box.
  [6] J. Konig, H. Schoeller, G. Schon, PRL 76, 1715 (1996); PRB 58, 7882 (1998) - resonant tunnelling and cotunnelling (RTD).
  [7] W. Hofstetter, W. Zwerger, PRL 78, 3737 (1997); G. Goppert, H. Grabert, N. V. Prokof'ev, B. V. Svistunov, PRL 81, 2324
      (1998) - Monte Carlo for the electron box at strong tunnelling, effective (renormalised) charging energy.
  [8] S. L. Lukyanov, P. Werner, J. Stat. Mech. P06002 (2007) - exact results for the single-electron box at strong coupling.
  Experiment and the dissipative response: P. Joyez et al., PRL 79, 1349 (1997) (strong tunnelling in the SET);
  F. Persson et al., Nano Lett. 10, 953 (2010) (Sisyphus resistance, ref. 33 of the paper); C. Mora, K. Le Hur, Nat. Phys. 6,
  697 (2010) and M. Filippone, K. Le Hur, C. Mora, PRL 107, 176601 (2011) (quantum RC circuit / charge relaxation resistance).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json

import numpy as np
from numba import jit

import pyttn
from pyttn import boson_mode, generic_mode, oqs, site_operator, utils
from pyttn.simulation import Observable, TDVPSimulation, compile_operator
from pyttn.ttns.sop import LabelledOperatorDictionary, OperatorDictionary, SystemInfo


def charge_window(ng0, ncharge):
    """The ncharge charge states around the gate charge ng0: an even count is centred on the pair straddling ng0 (floor, floor + 1),
    so both states of the nearest degeneracy keep their outer neighbour, an odd count on the nearest integer."""
    if ncharge % 2 == 0:
        nmin = int(np.floor(ng0)) - (ncharge // 2 - 1)
    else:
        nmin = int(np.floor(ng0 + 0.5)) - (ncharge - 1) // 2
    return np.arange(nmin, nmin + ncharge)


def island_operators(charges, ng0):
    """The island's matrix operators on the charge ladder: n - ng0, and the Hermitian tunnelling operators T_x, T_y."""
    d = len(charges)
    Tp = np.diag(np.ones(d - 1), -1).astype(complex)        # T_+ |n> = |n+1>
    Tm = Tp.conj().T
    return {"dn": np.diag(charges - ng0).astype(complex),
            "tx": (Tp + Tm) / np.sqrt(2.0),
            "ty": 1j * (Tp - Tm) / np.sqrt(2.0)}


def charge_island_build(ng0, g, T, w0, dng, ncharge, nres, wc, method, dt, nstep, chi, chi0, K, L, max_children=2, charges=None,
                        resonator=True):
    """Declare the charge-island model and build it with the requested open-system method.

    Passing the same charges to builds at different ng0 gives them identical trees, so a state can move between their generators;
    without the resonator the system is the island alone (its gate-charge susceptibility sets the linear resonator response).

    :returns: the build, the labelled operator dictionary holding the island operators, and the observable operator factories.
    """
    charges = charge_window(ng0, ncharge) if charges is None else np.asarray(charges)
    ncharge = len(charges)
    beta = 1.0 / T if T > 0 else None

    sysinfo = SystemInfo()
    sysinfo["island"] = generic_mode(ncharge)
    if resonator:
        sysinfo["res"] = boson_mode(nres)

    # the island's operators are matrices on the charge ladder; the island is mode 0 of the Hilbert system
    raw = OperatorDictionary(2 if resonator else 1)
    for label, M in island_operators(charges, ng0).items():
        raw.insert(0, label, site_operator(np.ascontiguousarray(M), optype="matrix", mode=0))
    raw.insert(0, "dn2", site_operator(np.ascontiguousarray(island_operators(charges, ng0)["dn"] @ island_operators(charges, ng0)["dn"]), optype="matrix", mode=0))
    opdict = LabelledOperatorDictionary(raw)

    @pyttn.operator
    def H():
        # E_c (n - ng0 - dng p)^2 expanded, E_c = 1; the dng^2 p^2 term renormalises the resonator (SI Eq. S9)
        if not resonator:
            return pyttn.op("dn2", "island")
        p = pyttn.op("p", "res")
        return (pyttn.op("dn2", "island") - 2.0 * dng * pyttn.op("dn", "island") * p + dng * dng * p * p
                + w0 * pyttn.op("n", "res"))

    @pyttn.operator
    def Tx():
        return pyttn.op("tx", "island")

    @pyttn.operator
    def Ty():
        return pyttn.op("ty", "island")

    @jit(nopython=True)
    def J(w):
        # Ohmic particle-hole continuum, odd in w (the bath class supplies detailed balance at beta)
        return (g / (4.0 * np.pi)) * np.abs(w) * np.exp(-np.abs(w) / wc) * np.where(w > 0, 1.0, -1.0)

    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())
    # C(t) has decayed after a few thermal times, so fit over at most 2 / T; the sampling must resolve the fast (1 / wc) part of
    # C(t): the rates are set by C~(dE) ~ g dE, orders of magnitude below C(0) ~ g wc^2, and an undersampled fit gets them wrong
    # (even in sign) while still matching C(t) closely on the grid
    tfit = min(nstep * dt, 2.0 / T) if T > 0 else nstep * dt
    nfit = min(int(np.ceil(2.5 * wc * tfit)) + 1, 8000)
    for tag, coupling in (("tunnel_x", Tx()), ("tunnel_y", Ty())):
        bath = oqs.BosonicBath(J, beta=beta)
        params = {"decomposition": oqs.ESPRITDecomposition(K=K, tmax=tfit, Nt=nfit),
                  "truncation": utils.EnergyTruncation(10 * wc, Lmax=L, Lmin=4)}
        model.add_bath(bath, coupling, tag=tag, params=params)

    result = oqs.MethodBuilder(model, method).build(min_chi=chi0, max_chi=chi, max_children=max_children, opdict=opdict)

    @pyttn.operator
    def dn():
        return pyttn.op("dn", "island")

    @pyttn.operator
    def a():
        return pyttn.op("a", "res")

    @pyttn.operator
    def nres():
        return pyttn.op("n", "res")

    return result, opdict, charges, ({"dn": dn, "a": a, "nres": nres} if resonator else {"dn": dn})


def coherent_state(alpha, nres):
    """A normalised coherent state truncated to nres Fock levels."""
    from math import factorial
    v = np.array([np.exp(-abs(alpha) ** 2 / 2) * alpha ** k / np.sqrt(float(factorial(k))) for k in range(nres)], dtype=complex)
    return v / np.linalg.norm(v)


def orthodox_linear_response(ng0, g, T, w0, dng):
    """The paper's two-state linear response (SI Eqs. S32-S35) in these units, for the degeneracy nearest ng0.

    :returns: (delta_omega, delta_kappa) of the resonator.
    """
    n = int(np.floor(ng0))
    dE0 = 1.0 * (1.0 + 2.0 * (n - ng0))                      # E_{n+1} - E_n at dng = 0, E_c = 1
    x = dE0 / (2.0 * T)
    Gam = abs(dE0) / (2.0 * np.pi) * g / np.tanh(abs(x)) if abs(dE0) > 1e-12 else g * T / np.pi
    dPdE = -1.0 / (4.0 * T) / np.cosh(x) ** 2
    pref = (2.0 * dng) ** 2
    dw = pref * Gam ** 2 / (Gam ** 2 + w0 ** 2) * dPdE / 2.0
    dk = -pref * w0 * Gam / (Gam ** 2 + w0 ** 2) * dPdE
    return dw, dk


def fit_ringdown(t, a_t, w0, t_skip):
    """Fit <a>(t) = A exp(-(kappa/2 + i w) t) for t >= t_skip; returns (w, kappa)."""
    m = t >= t_skip
    z = np.asarray(a_t)[m]
    tt = np.asarray(t)[m]
    ln_amp = np.log(np.abs(z))
    phase = np.unwrap(np.angle(z))
    kappa = -2.0 * np.polyfit(tt, ln_amp, 1)[0]
    w = -np.polyfit(tt, phase, 1)[0]
    return w, kappa


def liouville_initial_state(result, A, rho_island, rho_res):
    """Set the tree to rho_island (x) rho_res on the system leaves and each bath's own initial vector on its leaves.

    The system leaves carry the plain flattening vec(rho) (index i * d + j for |i><j|); every bath leaf takes the vector the build
    determined for it in the representation of its method (result.method_leaf_state: the auxiliary vacuum for HEOM and pseudomode).
    """
    system = {"island": rho_island.flatten()}
    if rho_res is not None:
        system["res"] = rho_res.flatten()
    product = [np.ascontiguousarray(system[label] if label in system else result.method_leaf_state[label], dtype=np.complex128)
               for label in result.topology.leaf_order()]
    # deterministic unoccupied single-particle functions: random ones can stall the first TDVP steps of this stiff generator
    A.set_product(product, random_internal=False)


def run(args):
    nstep = int(round(args.tmax / args.dt))
    result, opdict, charges, ops = charge_island_build(args.ng0, args.g, args.T, args.w0, args.dng, args.ncharge, args.nres, args.wc,
                                                       args.method, args.dt, nstep, args.chi, args.chi0, args.K, args.L)
    # the island starts in the charge state of lowest charging energy (or --n_start), the resonator in a small coherent state
    n_start = int(charges[np.argmin((charges - args.ng0) ** 2)]) if args.n_start is None else args.n_start
    psi_island = np.zeros(len(charges), dtype=complex)
    psi_island[int(np.where(charges == n_start)[0][0])] = 1.0
    psi_res = coherent_state(args.alpha0, args.nres)

    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    liouville_initial_state(result, A, np.outer(psi_island, psi_island.conj()), np.outer(psi_res, psi_res.conj()))

    # result.opdict holds the island operators of the Liouville-space generator (and their transposes on the tilde modes) keyed by
    # the build's mode ordering; observables act on the ket space and are evaluated against the trace state, Tr[O rho]
    h = pyttn.sop_operator(result.generator, A, result.system_modes, result.opdict)
    observables = [Observable(label, op=compile_operator(op(), result, A=A, opdict=opdict)) for label, op in ops.items()]
    observables += [Observable("norm")]
    sim = TDVPSimulation(A, h, dt=args.dt, nstep=nstep, coefficient=-1.0j, observables=observables, reference_states=result.trace_state,
                         system_modes=result.system_modes, site_map=result.site_map, expansion="subspace",
                         integrator_kwargs={"krylov_dim": 12, "subspace_krylov_dim": 10, "subspace_neigs": 2},
                         stride=args.stride, output_file=args.out, output_stride=10)
    sim.integrator.spawning_threshold = args.spawning_threshold
    sim.integrator.unoccupied_threshold = 10 * args.spawning_threshold
    sim.integrator.minimum_unoccupied = 1
    sim.run()
    sim.results.to_hdf5(args.out)
    return n_start


def analyse(args):
    import h5py
    with h5py.File(args.out, "r") as f:
        t = np.array(f["t"]).ravel()
        a_t = np.array(f["a"]).ravel()
        dn_t = np.real(np.array(f["dn"])).ravel()
        norm = np.array(f["norm"]).ravel() if "norm" in f else None
    ok = np.isfinite(a_t)
    t, a_t, dn_t = t[ok], a_t[ok], dn_t[ok]
    w, kappa = fit_ringdown(t, a_t, args.w0, args.t_skip)
    # the bare resonator with the static dng^2 p^2 renormalisation (SI Eq. S9): w0_bare = sqrt(w0 (w0 + 2 dng^2))
    w_bare = np.sqrt(args.w0 * (args.w0 + 2.0 * args.dng ** 2))
    dw_lr, dk_lr = orthodox_linear_response(args.ng0, args.g, args.T, args.w0, args.dng)
    summary = {"ng0": args.ng0, "g_RK_over_Rt": args.g, "T": args.T, "w0": args.w0, "dng": args.dng,
               "omega_fit": w, "kappa_fit": kappa, "delta_omega_fit": w - w_bare, "delta_kappa_fit": kappa,
               "delta_omega_orthodox_LR": dw_lr, "delta_kappa_orthodox_LR": dk_lr,
               "island_charge_final": float(dn_t[-1] + args.ng0),
               "trace_final": float(np.real(norm[-1])) if norm is not None else None}
    print(json.dumps(summary, indent=1))
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ng0", type=float, default=0.45, help="gate (offset) charge n_g0 = n_g^0 + C_tip V_tip / e")
    p.add_argument("--g", type=float, default=0.1, help="dimensionless tunnel conductance R_K / R_t")
    p.add_argument("--T", type=float, default=0.1, help="temperature k_B T / E_c")
    p.add_argument("--w0", type=float, default=0.1, help="resonator frequency hbar w0 / E_c")
    p.add_argument("--dng", type=float, default=0.02, help="island-resonator coupling dng = C_r V_rf / e (per zero-point p)")
    p.add_argument("--n_start", type=int, default=None, help="initial island charge (default: the charge state of lowest energy)")
    p.add_argument("--alpha0", type=float, default=1.0, help="initial resonator coherent amplitude (linear response: small)")
    p.add_argument("--ncharge", type=int, default=5, help="charge states kept around n_g0; keep the outer neighbour of both states nearest degeneracy (e.g. >= 4 near n_g0 = 0.5), since a missing one biases the equilibrium through the virtual-tunnelling level shifts")
    p.add_argument("--nres", type=int, default=8, help="resonator Fock levels")
    p.add_argument("--wc", type=float, default=20.0, help="bath cutoff (wide band: >> E_c, T, w0)")
    p.add_argument("--method", type=str, default="heom", choices=["heom", "pseudomode"])
    p.add_argument("--K", type=int, default=8, help="ESPRIT exponentials per tunnelling bath")
    p.add_argument("--L", type=int, default=12, help="hierarchy depth per bath mode")
    p.add_argument("--chi", type=int, default=32)
    p.add_argument("--chi0", type=int, default=8)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--tmax", type=float, default=400.0)
    p.add_argument("--stride", type=int, default=10, help="steps between recorded observables")
    p.add_argument("--spawning_threshold", type=float, default=1e-7)
    p.add_argument("--t_skip", type=float, default=20.0, help="time after which the ring-down is fitted (island relaxed)")
    p.add_argument("--out", type=str, default="charge_island.h5")
    p.add_argument("--analyse_only", action="store_true", help="fit an existing output file instead of running")
    args = p.parse_args()
    if not args.analyse_only:
        run(args)
    analyse(args)


if __name__ == "__main__":
    main()
