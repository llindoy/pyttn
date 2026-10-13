"""Gate-charge susceptibility of the Sisyphus charge island (arXiv:2607.15252), HEOM against Orthodox theory.

To second order in the island-resonator coupling the resonator only sees the island through its dynamic charge susceptibility
chi(w) = d<n>/dn_g at frequency w: with E_c (n - n_g - dng p)^2 the resonator coordinate shifts the gate charge by dng p, so
(E_c = hbar = k_B = 1)

    delta omega / dng^2 = -Re chi(w0),        delta kappa / dng^2 = 2 Im chi(w0),

the frequency shift and the energy decay rate.  chi(w) = int_0^inf R'(t) exp(i w t) dt follows from the step response R(t) of
<n> to a small gate step n_g -> n_g + delta applied to the equilibrated island.  The physical dng (~1e-5) never enters the
simulation; delta kappa and delta omega are then linear in dng^2 exactly as in the paper's linear response.

The HEOM run equilibrates the island with its tunnelling baths at n_g, then continues twice from that state, once at n_g and once
at n_g + delta; R(t) is their difference, so the residual relaxation of the equilibration cancels.  The Orthodox reference is
the master equation over the same charge states (SI Eq. S14 rates), through the same step-response route and analytically.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time

import numpy as np
from scipy.linalg import expm

import pyttn
from pyttn.simulation import Observable, TDVPSimulation, compile_operator

from sisyphus_charge_island import charge_island_build, charge_window, liouville_initial_state


def orthodox_rates(charges, ng, g, T):
    """Orthodox rate matrix W[n, n'] (n' -> n) over the charge states, E_c = hbar = k_B = 1, R_K / R_t = g."""
    E = (charges - ng) ** 2
    d = len(charges)
    W = np.zeros((d, d))
    for i in range(d):
        for j in (i - 1, i + 1):
            if 0 <= j < d:
                dE = E[i] - E[j]
                x = dE / T
                W[j, i] = g / (2 * np.pi) * (T if abs(x) < 1e-8 else dE / (1 - np.exp(-x)))
    return W - np.diag(W.sum(axis=0))


def orthodox_equilibrium(charges, ng, T):
    """Boltzmann populations of the charge states."""
    E = (charges - ng) ** 2
    P = np.exp(-(E - E.min()) / T)
    return P / P.sum()


def orthodox_chi(charges, ng, g, T, w):
    """Analytic Orthodox susceptibility chi(w) = charges . (-i w - W0)^-1 (dW/dng) P0."""
    W0 = orthodox_rates(charges, ng, g, T)
    P0 = orthodox_equilibrium(charges, ng, T)
    eps = 1e-6
    dW = (orthodox_rates(charges, ng + eps, g, T) - orthodox_rates(charges, ng - eps, g, T)) / (2 * eps)
    return charges @ np.linalg.solve(-1j * w * np.eye(len(charges)) - W0, dW @ P0)


def orthodox_step_response(charges, ng, g, T, delta, t):
    """R(t) = (<n>(t) - <n>_0) / delta after the gate step, from the Orthodox master equation."""
    P0 = orthodox_equilibrium(charges, ng, T)
    W1 = orthodox_rates(charges, ng + delta, g, T)
    return np.array([(charges @ (expm(W1 * tt) @ P0) - charges @ P0) / delta for tt in t])


def chi_from_step(t, R, w, tail=True):
    """chi(w) = int_0^inf R'(t) exp(i w t) dt from a sampled step response; with tail, the part beyond the last sample follows from
    fitting R = R_inf + A exp(-lambda t) to the last third of the samples (the slowest relaxation of the charge)."""
    dR = np.gradient(R, t)
    f = dR * np.exp(1j * w * t)
    chi = np.sum((f[1:] + f[:-1]) * np.diff(t)) / 2
    if not tail:
        return chi
    m = t >= t[-1] - (t[-1] - t[0]) / 3
    # R' = -lambda A exp(-lambda t): fit the log of |R'| over the window, then integrate the exponential analytically
    d = dR[m]
    if np.all(d != 0) and np.all(np.sign(d) == np.sign(d[-1])):
        slope, icpt = np.polyfit(t[m], np.log(np.abs(d)), 1)
        lam = -slope
        if lam > 0:
            amp = np.sign(d[-1]) * np.exp(icpt)
            chi += amp * np.exp((1j * w - lam) * t[-1]) / (lam - 1j * w)
    return chi


def heom_step_response(a):
    """Equilibrate at ng, then continue at ng and at ng + delta; returns (t, R(t), <n>_eq, final trace)."""
    charges = charge_window(a.ng, a.ncharge)
    nstep_eq, nstep = int(round(a.t_eq / a.dt)), int(round(a.t_resp / a.dt))
    common = dict(g=a.g, T=a.T, w0=0.0, dng=0.0, ncharge=a.ncharge, nres=1, wc=a.wc, method=a.method, dt=a.dt,
                  nstep=nstep_eq + nstep, chi=a.chi, chi0=a.chi0, K=a.K, L=a.L, charges=charges, resonator=False)
    builds = {tag: charge_island_build(ng, **common) for tag, ng in (("ref", a.ng), ("step", a.ng + a.delta))}

    base = os.path.splitext(a.out)[0]

    def simulation(tag, A, nstep, ramp, stage):
        result, opdict, _, ops = builds[tag]
        h = pyttn.sop_operator(result.generator, A, result.system_modes, result.opdict)
        obs = [Observable("dn", op=compile_operator(ops["dn"](), result, A=A, opdict=opdict)), Observable("norm")]
        sim = TDVPSimulation(A, h, dt=a.dt, nstep=nstep, coefficient=-1.0j, observables=obs, reference_states=result.trace_state,
                             system_modes=result.system_modes, site_map=result.site_map, expansion="subspace",
                             integrator_kwargs={"krylov_dim": 12, "subspace_krylov_dim": 10, "subspace_neigs": 2},
                             stride=a.stride, initial_ramp_steps=5 if ramp else 0,
                             output_file=f"{base}_{stage}.h5", output_stride=a.output_stride)
        sim.integrator.spawning_threshold = a.spawning_threshold
        sim.integrator.unoccupied_threshold = 10 * a.spawning_threshold
        sim.integrator.minimum_unoccupied = 1
        return sim

    # the island starts in its bare Boltzmann mixture, the baths in their equilibrium (auxiliary vacuum)
    result = builds["ref"][0]
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    liouville_initial_state(result, A, np.diag(orthodox_equilibrium(charges, a.ng, a.T)).astype(complex), None)
    t0 = time.time()
    sim = simulation("ref", A, nstep_eq, True, "eq")
    sim.run()
    teq = sim.results.as_dict()
    n_eq = np.real(np.array(teq["dn"]) / np.array(teq["norm"])) + a.ng
    print(f"equilibration to t={a.t_eq}: {time.time() - t0:.0f} s, <n> drift over the last quarter "
          f"{np.ptp(n_eq[3 * len(n_eq) // 4:]):.2e}, max bond {A.maximum_bond_dimension()}", flush=True)

    runs = {}
    for tag, offset in (("ref", a.ng), ("step", a.ng + a.delta)):
        B = pyttn.ttn(A)
        t0 = time.time()
        s = simulation(tag, B, nstep, False, tag)
        s.run()
        r = s.results.as_dict()
        runs[tag] = (np.array(r["t"]).ravel(), np.real(np.array(r["dn"]).ravel() / np.array(r["norm"]).ravel()) + offset,
                     np.real(np.array(r["norm"]).ravel()))
        print(f"{tag} continuation: {time.time() - t0:.0f} s, max bond {B.maximum_bond_dimension()}", flush=True)
    t = runs["ref"][0] - runs["ref"][0][0]
    R = (runs["step"][1] - runs["ref"][1]) / a.delta
    return t, R, float(n_eq[-1]), float(runs["step"][2][-1])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ng", type=float, default=0.5, help="gate charge")
    p.add_argument("--delta", type=float, default=0.01, help="gate step")
    p.add_argument("--g", type=float, default=0.3, help="R_K / R_t")
    p.add_argument("--T", type=float, default=0.2, help="k_B T / E_c")
    p.add_argument("--w0", type=float, default=0.121, help="hbar w0 / E_c (6.7 GHz at E_c = 2.66 K)")
    p.add_argument("--ncharge", type=int, default=4)
    p.add_argument("--wc", type=float, default=20.0)
    p.add_argument("--method", default="heom", choices=["heom", "pseudomode"])
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--L", type=int, default=12)
    p.add_argument("--chi", type=int, default=32)
    p.add_argument("--chi0", type=int, default=8)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--t_eq", type=float, default=40.0)
    p.add_argument("--t_resp", type=float, default=200.0)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--output_stride", type=int, default=5, help="recorded points between flushes of the per-stage .h5 files")
    p.add_argument("--spawning_threshold", type=float, default=1e-7)
    p.add_argument("--out", default="susceptibility.json")
    a = p.parse_args()

    charges = charge_window(a.ng, a.ncharge)
    t0 = time.time()
    t, R, n_eq, trace = heom_step_response(a)
    # keep the raw step responses whatever happens in the analysis below
    np.savez(os.path.splitext(a.out)[0] + "_raw.npz", t=t, R=R, n_eq=n_eq, trace=trace)
    R_orth = orthodox_step_response(charges, a.ng, a.g, a.T, a.delta, t)
    chi_heom = chi_from_step(t, R, a.w0)
    chi_orth_step = chi_from_step(t, R_orth, a.w0)
    chi_heom_notail = chi_from_step(t, R, a.w0, tail=False)
    chi_orth = orthodox_chi(charges, a.ng, a.g, a.T, a.w0)
    out = {"args": vars(a), "wall_s": time.time() - t0, "n_eq_heom": n_eq,
           "n_eq_orthodox": float(charges @ orthodox_equilibrium(charges, a.ng, a.T)), "trace_final": trace,
           "R_settled_heom": float(np.mean(R[-20:])), "R_settled_orthodox": float(np.mean(R_orth[-20:])),
           "R_tail_drift_heom": float(np.ptp(R[-len(R) // 10:])),
           "dw_over_dng2": {"heom": -chi_heom.real, "heom_notail": -chi_heom_notail.real, "orthodox_step": -chi_orth_step.real, "orthodox": -chi_orth.real},
           "dk_over_dng2": {"heom": 2 * chi_heom.imag, "heom_notail": 2 * chi_heom_notail.imag, "orthodox_step": 2 * chi_orth_step.imag, "orthodox": 2 * chi_orth.imag},
           "t": t.tolist(), "R_heom": R.tolist(), "R_orthodox": R_orth.tolist()}
    print(json.dumps({k: v for k, v in out.items() if k not in ("t", "R_heom", "R_orthodox", "args")}, indent=1))
    with open(a.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
