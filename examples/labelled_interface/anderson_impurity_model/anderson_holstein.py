# This files is part of the pyTTN package.
#(C) Copyright 2026 NPL Management Limited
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

import numpy as np
from numba import jit

import pyttn
from pyttn import oqs
from pyttn.simulation import Observable, TDVPSimulation
from pyttn.ttns.sop import SystemInfo


def sisyphus_dynamics(Nimp, Nb, Gamma, W, Crf, Vrf, Ct, Vt, Cj, Vj, chi, resonator_dim, dt, chi0=8, beta=None, nstep=1, geom="star", ofname="sisyphus.h5", degree=1, adaptive=True, spawning_threshold=1e-5, unoccupied_threshold=1e-4, nunoccupied=0, init_state="up"):
    """Dynamics of the single impurity Anderson model, built with the labelled OQS interface. Each spin channel's lead is declared once as a single fermionic bath, split internally into occupied/empty orbitals (`channels="filled_empty"`) and attached to the tree as two branches under one node - :class:`~pyttn.oqs.MethodBuilder` proposes the system topology automatically and Jordan-Wigner transforms the assembled Hamiltonian (and, via `result.jordan_wigner(...)`, the observables) using an explicit user-specified label ordering."""
    Ctot = Cj+Ct+Crf
    Ec = 1.0/(2*Ctot)
    @jit(nopython=True)
    def V(w):
        return np.where(np.abs(w / W) < 1, 2*Gamma / (Nimp*W), 0)


    #define the system operators
    @pyttn.operator
    def H():
        nimp = pyttn.fop("n", f"c_{0}")
        for i in range(1, Nimp):
            nimp += pyttn.fop("n", f"c_{i}")
        pres = pyttn.op("p", "resonator")
        return Ec*(nimp*nimp - 2*Crf*Vrf*nimp*pres - 2*(Ct*Vt + Cj*Vj)*nimp + Crf*Vrf*Crf*Vrf*pres*pres +2*Crf*Vrf*(Ct*Vt + Cj*Vj)*pres) + pyttn.op("n", "resonator")
    
    @pyttn.operator
    def cdag():
        cd = pyttn.fop("cdag", f"c_{0}")
        for i in range(1, Nimp):
            cd += pyttn.fop("cdag", f"c_{i}")
        return cd

    @pyttn.operator
    def c():
        cv = pyttn.fop("c", f"c_{0}")
        for i in range(1, Nimp):
            cv += pyttn.fop("c", f"c_{i}")
        return cv    
    
    @pyttn.operator
    def n():
        nimp = pyttn.fop("n", f"c_{0}")
        for i in range(1, Nimp):
            nimp += pyttn.fop("n", f"c_{i}")
        return nimp
    
    @pyttn.operator
    def q():
        return pyttn.op("q", "resonator")
    @pyttn.operator
    def p():
        return pyttn.op("p", "resonator")
    @pyttn.operator
    def nres():
        return pyttn.op("n", "resonator")
    
    sysdict = {}
    for i in range(Nimp):
        sysdict[f"c_{i}"] = pyttn.fermion_mode()
    sysdict["resonator"] = pyttn.boson_mode(resonator_dim)
    sysinfo = SystemInfo(sysdict)
    print(sysinfo)
    print(H())
    model = oqs.OQSModel(system_info=sysinfo, system_generator=H())
    # set up fermionic bath object
    bath = oqs.FermionicBath(V, beta=beta, wtol=1e-6)

    #import matplotlib.pyplot as plt
    #w = np.linspace(-10, 10)
    #plt.plot(w, bath.Sw(w, sigma="+"))
    #plt.plot(w, bath.Sw(w, sigma="-"))
    #print(*bath.estimate_bounds(wmax=W, sigma="+"))
    #print(*bath.estimate_bounds(wmax=W, sigma="-"))
    #plt.show()

    #and decomposition objects for the filled and empty contributions to the bath respectively
    decomp_filled = oqs.OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="+"))
    decomp_empty = oqs.OrthopolDiscretisation(Nb, *bath.estimate_bounds(wmax=W, sigma="-"))
    lead_params = {"decomposition": (decomp_filled, decomp_empty), "channels": "filled_empty", "Ef": 0.0, "attachment": "branch", "degree": degree, "chi0": chi0, "chi": chi, "geom": geom}

    #set up the coupling operators and add them to the bath
    model.add_bath(bath, oqs.BathCoupling(cdag(), c()), tag="env", params=lead_params)

    # Jordan-Wigner ordering: reversed within the down-spin channel, normal within the up-spin channel 
    jw_ordering = [f"c_{i}" for i in range(Nimp)] + [f"env_{i}" for i in range(2 * Nb)] + ["resonator"]

    result = oqs.MethodBuilder(model, "unitary").build(min_chi=chi0, max_chi=chi, jordan_wigner_ordering=jw_ordering)
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)

    # initial state: Fermi sea in both leads (occupied/"filled" orbitals populated, empty orbitals not)
    state = [0 for _ in range(len(result.site_map))]
    for i in range(Nb):
        state[result.site_map[f"env_{i}"]] = 1
    state[result.site_map["resonator"]] = 1
    A.set_state(state)

    h = pyttn.sop_operator(result.generator, A, result.system_modes)
    nop = result.jordan_wigner(n())
    expansion, integrator_kwargs = ("subspace", {"krylov_dim": 12, "subspace_krylov_dim": 10, "subspace_neigs": 2}) if adaptive else ("onesite", {"krylov_dim": 12})
    observables = [Observable("N", op=nop), Observable("p", op=p()), Observable("q", op=q()), Observable("n_res", op=nres())]
    sim = TDVPSimulation(A, h, dt=dt, nstep=nstep, coefficient=-1.0j, observables=observables, system_modes=result.system_modes, site_map=result.site_map, expansion=expansion, integrator_kwargs=integrator_kwargs, output_file=ofname, output_stride=10)
    if adaptive:
        sim.integrator.spawning_threshold, sim.integrator.unoccupied_threshold, sim.integrator.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    sim.run()


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool
    parser = argparse.ArgumentParser(description="Dynamics of the single impurity Anderson model.")

    parser.add_argument("--Gamma", type=float, default=1)
    parser.add_argument("--W", type=float, default=5)
    parser.add_argument("--Crf", type=float, default=0.1)
    parser.add_argument("--Vrf", type=float, default=1)
    parser.add_argument("--Cj", type=float, default=1)
    parser.add_argument("--Vj", type=float, default=0.5)
    parser.add_argument("--Ct", type=float, default=0.1)
    #parser.add_argument("--Vt", type=float, default=0)   
     
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--Nimp",type=int, default=4)
    parser.add_argument("--Nhilb",type=int, default=32)
    parser.add_argument("--geom", type=str, default="chain")
    parser.add_argument("--beta", type=float, default=100.0)
    parser.add_argument("--chi", type=int, default=128)
    parser.add_argument("--chi0", type=int, default=16)
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--tmax", type=float, default=50)
    parser.add_argument("--subspace", type=bool, default=True)
    parser.add_argument("--nunoccupied", type=int, default=0)
    parser.add_argument("--spawning_threshold", type=float, default=1e-6)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-4)
    parser.add_argument("--initial_state", type=str, default="up")

    args = parser.parse_args()
    nstep = int(args.tmax / args.dt) + 1

    def run(Vt):
        fname = f"sisyphus_{args.Gamma}_{Vt}.h5"
        sisyphus_dynamics(args.Nimp, args.N, args.Gamma, args.W, args.Crf, args.Vrf, args.Ct, Vt, args.Cj, args.Vj, args.chi, args.Nhilb, args.dt, chi0=args.chi0, beta=args.beta, nstep=nstep, geom=args.geom, ofname=fname, nunoccupied=args.nunoccupied, spawning_threshold=args.spawning_threshold, unoccupied_threshold=args.unoccupied_threshold, adaptive=args.subspace, degree=args.degree, init_state=args.initial_state)
    
    Vtmin = -12
    Vtmax = 12
    NVt = 32
    DVt = (Vtmax-Vtmin)/(NVt-1)

    Vt = [Vtmin + DVt*x for x in range(NVt)]
    p = Pool(32)
    p.map(run, Vt)