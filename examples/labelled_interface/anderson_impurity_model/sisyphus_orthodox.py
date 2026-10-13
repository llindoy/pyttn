"""Orthodox-theory reference for Sisyphus defects (arXiv:2607.15252): the resonator frequency shift and excess loss rate caused by a
metallic island that is tunnel coupled to a reservoir and capacitively coupled to the resonator.

Two routes, both from the paper's Supplementary Information:
  * linear response (SI Eqs. S34-S37): the two charge states nearest the degeneracy, analytic;
  * Ehrenfest mean field (SI Eqs. S11-S15): the classical resonator driven by the mean island charge, whose charge-state
    populations follow the Orthodox master equation with rates Gamma_{n'->n} = (1/h) dE/(1 - exp(-dE/k_B T)) R_K/R_t,
    integrated in time and read out through the in-phase / quadrature response of the resonator.

Physical SI units throughout.  The parameters of the paper's fits are the defaults of `paper_defects()`.
"""
import argparse
import json

import numpy as np

e = 1.602176634e-19
h = 6.62607015e-34
hbar = h / (2 * np.pi)
kB = 1.380649e-23
RK = h / e ** 2


def paper_defects():
    """The fitted defects of Fig. 2d (resonator A, NbN) and Fig. 2f (resonator C, Nb), SI units."""
    fF = 1e-15
    return {
        "fig2d": dict(f_res=5.3e9, Rt=600e3, Cj=0.1 * fF, Cr=5e-6 * fF, Ctip=3.25e-5 * fF, T=0.100, Z=50.0),
        "fig2f": dict(f_res=6.7e9, Rt=15e3, Cj=0.35 * fF, Cr=5e-6 * fF, Ctip=5.75e-5 * fF, T=0.200, Z=50.0),
    }


def derived(p):
    """Charging energy, resonator frequency, zero-point voltage and coupling dng for a parameter set."""
    Csum = p["Cj"] + p["Ctip"] + p["Cr"]
    Ec = e ** 2 / (2 * Csum)
    w0 = 2 * np.pi * p["f_res"]
    Vrf = w0 * np.sqrt(hbar * p["Z"] / 2)          # SI Eq. S5
    dng = p["Cr"] * Vrf / e                          # SI Eq. S6
    return dict(Csum=Csum, Ec=Ec, w0=w0, Vrf=Vrf, dng=dng)


def gamma_orthodox(dE, Rt, T):
    """Total two-state relaxation rate Gamma(dE) = (dE/h)(R_K/R_t) coth(dE/2k_BT) (SI Eq. S34), smooth through dE = 0."""
    dE = np.asarray(dE, dtype=float)
    x = dE / (2 * kB * T)
    small = np.abs(x) < 1e-8
    safe = np.where(small, 1.0, x)
    g = np.where(small, 2 * kB * T / h, (dE / h) / np.tanh(safe))
    return g * RK / Rt


def linear_response(ng, p):
    """Frequency shift delta f (Hz) and excess loss rate delta kappa (Hz, as kappa = f_res / Q) at gate charge ng, from the two
    charge states nearest ng (SI Eqs. S36-S37)."""
    d = derived(p)
    ng = np.asarray(ng, dtype=float)
    n = np.floor(ng)
    dE0 = d["Ec"] * (1 + 2 * (n - ng))              # E_{n+1} - E_n (SI Eq. S24 at zero resonator amplitude)
    G = gamma_orthodox(np.abs(dE0), p["Rt"], p["T"])
    sech2 = 1.0 / np.cosh(dE0 / (2 * kB * p["T"])) ** 2
    pref = (d["Ec"] * p["Cr"] / e) ** 2 * d["w0"] ** 2 * p["Z"]
    domega = -pref / (2 * kB * p["T"]) * G ** 2 / (G ** 2 + d["w0"] ** 2) * sech2
    dkappa = pref / (kB * p["T"]) * d["w0"] * G / (G ** 2 + d["w0"] ** 2) * sech2
    # angular shift and energy decay rate -> the paper's delta f and delta kappa in Hz
    return domega / (2 * np.pi), dkappa / (2 * np.pi)


def rate_matrix(ng, p, charges, pv=0.0):
    """Orthodox rate matrix W[n, n'] (n' -> n) and the charge-state energies at resonator coordinate pv (SI Eqs. S14-S15)."""
    d = derived(p)
    E = d["Ec"] * (charges - ng - d["dng"] * pv) ** 2
    ncharge = len(charges)
    W = np.zeros((ncharge, ncharge))
    for i in range(ncharge):
        for j in (i - 1, i + 1):
            if 0 <= j < ncharge:
                dE = E[i] - E[j]
                x = dE / (kB * p["T"])
                W[j, i] = (RK / p["Rt"] / h) * (kB * p["T"] if abs(x) < 1e-8 else dE / (1 - np.exp(-x)))
    W -= np.diag(W.sum(axis=0))
    return W, E


def linear_response_multistate(ng, p, ncharge=3, vrf_scale=1.0):
    """Linear response of the full Orthodox master equation over ncharge charge states around ng (generalises SI Eqs. S16-S31
    beyond two states): delta P(w) = (-i w - W0)^-1 (dW/dp) P0 p(w), K(w) = delta N / p, and from the resonator equation
    p'' + w0^2 p = (2 w0 E_c dng / hbar) delta N the shifts delta omega = -(E_c dng/hbar) Re K(w0) and the energy decay
    kappa = 2 (E_c dng/hbar) Im K(w0).  Returns (delta f, delta kappa) in Hz; vrf_scale multiplies V_rf (and so dng)."""
    q = dict(p)
    d = derived(q)
    dng = d["dng"] * vrf_scale
    q_scaled = dict(q)
    ng = np.atleast_1d(np.asarray(ng, dtype=float))
    out_f, out_k = [], []
    for g0 in ng:
        # the window around g0: an even count takes the pair straddling g0 (floor, floor + 1) and grows symmetrically about it,
        # an odd count is centred on the nearest integer
        lo = int(np.floor(g0)) - (ncharge // 2 - 1) if ncharge % 2 == 0 else int(np.floor(g0 + 0.5)) - (ncharge - 1) // 2
        charges = np.arange(lo, lo + ncharge)
        # derivatives in p at dng scaled by vrf_scale: E depends on dng p, so use the scaled coupling directly
        def W_of(pv):
            Ec = d["Ec"]
            E = Ec * (charges - g0 - dng * pv) ** 2
            W = np.zeros((ncharge, ncharge))
            for i in range(ncharge):
                for j in (i - 1, i + 1):
                    if 0 <= j < ncharge:
                        dE = E[i] - E[j]
                        x = dE / (kB * q["T"])
                        W[j, i] = (RK / q["Rt"] / h) * (kB * q["T"] if abs(x) < 1e-8 else dE / (1 - np.exp(-x)))
            return W - np.diag(W.sum(axis=0))
        W0 = W_of(0.0)
        # steady state: null vector of W0
        w, v = np.linalg.eig(W0)
        P0 = np.real(v[:, np.argmin(np.abs(w))]); P0 = P0 / P0.sum()
        # step in p sized so that dng * eps (the charge shift it causes) is small but far above rounding of the energies
        eps = 1e-6 / max(dng, 1e-300)
        dW = (W_of(eps) - W_of(-eps)) / (2 * eps)
        w0 = d["w0"]
        dP = np.linalg.solve(-1j * w0 * np.eye(ncharge) - W0 + 1e-30j, dW @ P0)
        K = charges @ dP
        dw = -(d["Ec"] * dng / hbar) * np.real(K)
        kap = 2 * (d["Ec"] * dng / hbar) * np.imag(K)
        out_f.append(dw / (2 * np.pi)); out_k.append(kap / (2 * np.pi))
    return np.array(out_f), np.array(out_k)


def ehrenfest(ng0, p, ncharge=5, amp_photons=10.0, nperiods=400, steps_per_period=200):
    """The Ehrenfest route (SI Eqs. S11-S15): drive-free ring-down of a coherent resonator amplitude coupled to the Orthodox charge
    populations, integrated with RK4; returns (delta f, delta kappa) in Hz from fitting the complex amplitude."""
    d = derived(p)
    w0, Ec, dng = d["w0"], d["Ec"], d["dng"]
    charges = np.arange(int(np.floor(ng0 + 0.5)) - (ncharge - 1) // 2, int(np.floor(ng0 + 0.5)) - (ncharge - 1) // 2 + ncharge)
    Gsc = RK / p["Rt"] / h

    def energies(pv):
        return Ec * (charges - ng0 - dng * pv) ** 2          # SI Eq. S15 with the resonator term in units of the zero-point p

    def rates(pv):
        E = energies(pv)
        R = np.zeros((ncharge, ncharge))
        for i in range(ncharge):
            for j in (i - 1, i + 1):
                if 0 <= j < ncharge:
                    dE = E[i] - E[j]                            # n'=i -> n=j releases dE
                    x = dE / (kB * p["T"])
                    R[j, i] = Gsc * (kB * p["T"] if abs(x) < 1e-8 else dE / (1 - np.exp(-x)))
        return R

    E0 = energies(0.0)
    P = np.exp(-(E0 - E0.min()) / (kB * p["T"]))
    P /= P.sum()
    wt = w0 - 2 * Ec * dng ** 2 / hbar                         # SI Eq. S9 renormalisation
    x = np.array([0.0, np.sqrt(2 * amp_photons)])             # (p, q)
    N0 = P @ charges

    def rhs(state):
        pv, qv = state[0], state[1]
        Pp = state[2:]
        R = rates(pv)
        dP = R @ Pp - R.sum(axis=0) * Pp
        N = Pp @ charges
        return np.concatenate([[-w0 * qv, wt * pv - (2 * Ec * dng / hbar) * (N - N0)], dP])

    dt = 2 * np.pi / w0 / steps_per_period
    y = np.concatenate([x, P])
    ts, zs = [], []
    for k in range(nperiods * steps_per_period):
        k1 = rhs(y); k2 = rhs(y + dt / 2 * k1); k3 = rhs(y + dt / 2 * k2); k4 = rhs(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if k % 10 == 0:
            ts.append((k + 1) * dt)
            zs.append(y[1] + 1j * y[0])
    ts, zs = np.array(ts), np.array(zs)
    m = ts > ts[-1] / 4
    kappa = -2 * np.polyfit(ts[m], np.log(np.abs(zs[m])), 1)[0]
    omega = -np.polyfit(ts[m], np.unwrap(np.angle(zs[m])), 1)[0]
    w_bare = np.sqrt(w0 * wt)
    return (abs(omega) - w_bare) / (2 * np.pi), kappa / (2 * np.pi)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--defect", default="fig2d", choices=list(paper_defects()))
    ap.add_argument("--vtip", default="-10,10,801", help="tip-voltage sweep min,max,npoints (V)")
    ap.add_argument("--ng_offset", type=float, default=0.0, help="static offset charge n_g^0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = paper_defects()[a.defect]
    d = derived(p)
    vmin, vmax, nv = (float(x) for x in a.vtip.split(","))
    V = np.linspace(vmin, vmax, int(nv))
    ng = a.ng_offset + p["Ctip"] * V / e
    df, dk = linear_response(ng, p)
    info = {"defect": a.defect, "Ec_over_kB_K": d["Ec"] / kB, "hbar_w0_over_Ec": hbar * d["w0"] / d["Ec"],
            "Rk_over_Rt": RK / p["Rt"], "dng": d["dng"], "Vrf_V": d["Vrf"], "tip_period_V": e / p["Ctip"],
            "peak_dkappa_kHz": float(dk.max() / 1e3), "min_df_kHz": float(df.min() / 1e3)}
    print(json.dumps(info, indent=1))
    if a.out:
        np.savez(a.out, V=V, ng=ng, df=df, dk=dk, **{k: v for k, v in info.items() if not isinstance(v, str)})


if __name__ == "__main__":
    main()
