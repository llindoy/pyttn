# This files is part of the pyTTN package.
#(C) Copyright 2025 NPL Management Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License


import argparse
import os
import time
os.environ["OMP_NUM_THREADS"] = "1"

import h5py
import numpy as np

from pyttn import (
    boson_mode,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    system_modes,
    tdvp,
)
from pyttn.utils import ModeCombination

from pyttn.ttnpp import krylov_initialise


def run_initial_step(A, h, sweep, dt, nstep=10):
    tp = 0
    ts = np.logspace(np.log10(dt * 1e-5), np.log10(dt), nstep)
    for i in range(nstep):
        dti = ts[i] - tp
        sweep.dt = dti
        sweep.step(A, h)
        tp = ts[i]
    return A, h, sweep

def output_results(ofname, timepoints, res, runtime):
    h5 = h5py.File(ofname, "w")
    h5.create_dataset("t", data=timepoints)
    for j in range(res.shape[1]):
        h5.create_dataset("|%d><%d|" % (j, j), data=res[:, j])
    h5.create_dataset("runtime", data=runtime * np.ones(1))
    h5.close()


def holstein_dynamics(ansatz, g, w0, J, N, chi1, beta=None, chi2=None, tmax=200, dt=0.25, nbose=10, 
                      ofname="holstein_1d.h5", output_skip=1, nbmax=2, nhilbmax=1024,
                      adaptive=True, spawning_threshold=1e-6, unoccupied_threshold=1e-4,
                      nunoccupied=0, num_threads=1, set_var_num_threads=1,
                      initial_chi=1, freeze_sets=False,
                      freeze_weight_relative_tolerance=0.0,
                      freeze_weight_absolute_tolerance=0.0,
                      freeze_predicted_relative_tolerance=0.0,
                      freeze_predicted_absolute_tolerance=0.0,
                      freeze_safety_factor=1.0, freeze_estimator_actions=1,
                      krylov_initialise_state=True):
    # set up the time evolution parameters
    nsteps = int(tmax / (dt)) + 1
    if beta is None:
        Nmodes = N
    else:
        Nmodes = 2 * N

    # set up the system information
    sysinf = system_modes(Nmodes)
    for i in range(Nmodes):
        sysinf[i] = boson_mode(nbose)

    # use mode combination on the bosonic modes
    if nbmax>1:
        mode_comb = ModeCombination(nbmax, nhilbmax)
        sysinf = mode_comb(sysinf)

    # set up the Hamiltonian
    H = multiset_SOP(N, Nmodes)

    # add on the electronic coupling terms
    for i in range(N):
        j = (i + 1) % N
        H[i, j] += J
        H[j, i] += J

    # add on the purely bosonic terms
    for i in range(N):
        for j in range(N):
            if beta is None:
                H[i, i] += w0 * sOP("n", j)
            else:
                H[i, i] += w0 * sOP("n", 2 * j)
                H[i, i] += -w0 * sOP("n", 2 * j + 1)

    # now add on the system bath coupling terms
    for i in range(N):
        if beta is None:
            H[i, i] += g * (sOP("adag", i) + sOP("a", i))
        else:
            gp = g * (0.5 * (1 + 1.0 / np.tanh(beta * w0 / 2)))
            gm = g * (0.5 * (1 + 1.0 / np.tanh(-beta * w0 / 2)))
            H[i, i] += gp * (sOP("adag", 2 * i) + sOP("a", 2 * i))
            H[i, i] += gm * (sOP("adag", 2 * i + 1) + sOP("a", 2 * i + 1))

    if ansatz == "mps":
        topo = ntreeBuilder.mps_tree(
            sysinf.mode_dimensions(), initial_chi, lhd=min(initial_chi, nbose)
        )
        capacity = ntreeBuilder.mps_tree(sysinf.mode_dimensions(), chi1, lhd=min(chi1, nbose))

    elif ansatz == "ttn":
        if chi2 is None:
            topo = ntreeBuilder.mlmctdh_tree(sysinf.mode_dimensions(), 4, 4)
            capacity = ntreeBuilder.mlmctdh_tree(sysinf.mode_dimensions(), 2, chi1)
        else:
            # vary the bond dimension throughout the tree
            class chi_step:
                def __init__(self, chimax, chimin, N, degree=2):
                    self.chimin = chimin
                    if N % degree == 0:
                        self.Nl = int(int(np.log(N) / np.log(degree)) + 1)
                    else:
                        self.Nl = int(int(np.log(N) / np.log(degree)) + 2)

                    self.nx = int((chimax - chimin) // self.Nl)

                def __call__(self, li):
                    ret = int((self.Nl - li) * self.nx + self.chimin)
                    return ret
            topo = ntreeBuilder.mlmctdh_tree(sysinf.mode_dimensions(), 2, 2)
            capacity = ntreeBuilder.mlmctdh_tree(
                sysinf.mode_dimensions(), 2, chi_step(chi1, chi2, N)
            )
    else:
        raise RuntimeError('Ansatz argument not recognized.  Valid options are "mps" or"ttn"')

    # set up the wavefunction for simulating the dynamics
    A = ms_ttn(N, topo, dtype=np.complex128)
    state = [[0 for i in range(N)] for j in range(N)]
    coeff = np.zeros(N, dtype=np.float64)
    coeff[int(N // 2)] = 1
    A.set_state(coeff, state)

    if krylov_initialise_state:
        krylov_initialise(A, h, dt, order=2)

    # set up the sum of product operator object for evolution
    h = ms_sop_operator(H, A, sysinf, nthreads=16)
    # fill the unoccupied single-particle functions with the short-time Krylov directions
    # setup the matrix element calculation object
    mel = matrix_element(A)

    # setup the evolution object
    sweep = None
    if adaptive:
        sweep = tdvp(
            A,
            h,
            krylov_dim=12,
            expansion="subspace",
            subspace_krylov_dim=6,
            subspace_neigs=2,
            num_threads=num_threads,
            set_var_num_threads=set_var_num_threads,
            freeze_sets=freeze_sets,
            freeze_weight_relative_tolerance=freeze_weight_relative_tolerance,
            freeze_weight_absolute_tolerance=freeze_weight_absolute_tolerance,
            freeze_predicted_relative_tolerance=freeze_predicted_relative_tolerance,
            freeze_predicted_absolute_tolerance=freeze_predicted_absolute_tolerance,
            freeze_safety_factor=freeze_safety_factor,
            freeze_estimator_actions=freeze_estimator_actions,
        )
        sweep.spawning_threshold = spawning_threshold
        sweep.unoccupied_threshold = unoccupied_threshold
        sweep.minimum_unoccupied = nunoccupied
    else:
        sweep = tdvp(
            A,
            h,
            krylov_dim=12,
            num_threads=num_threads,
            set_var_num_threads=set_var_num_threads,
        )
    sweep.expmv_tol = 1e-10
    sweep.dt = dt
    sweep.coefficient = -1.0j
    # setup buffers for storing the results
    res = np.zeros((nsteps + 1, N), dtype=np.complex128)

    for j in range(N):
        res[0, j] = mel(A.slice(j))

    t1 = time.time()

    # perform a set of steps with a logarithmic timestep discretisation
    A, h, sweep = run_initial_step(A, h, sweep, dt)

    for j in range(N):
        res[1, j] = mel(A.slice(j))

    for j in range(N):
        res[1, j] = mel(A.slice(j))
    sweep.dt = dt

    timepoints = np.arange(nsteps + 1) * dt

    # perform the remaining dynamics steps
    for i in range(1, nsteps):
        print(i, nsteps, A.maximum_bond_dimension(), flush=True)# A.bond_dimensions(), flush=True)
        sweep.step(A, h)

        t2 = time.time()

        for j in range(N):
            res[i + 1, j] = mel(A.slice(j))

        if i % output_skip == 0:
            output_results(ofname, timepoints, res, (t2 - t1))
        print(t2-t1, flush=True)
    t2 = time.time()
    output_results(ofname, timepoints, res, (t2 - t1))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pyttn test")

    parser.add_argument("ansatz", type=str, default="mps")

    parser.add_argument("g", type=float)
    parser.add_argument("w0", type=float)
    parser.add_argument("J", type=float)
    parser.add_argument("N", type=int)

    parser.add_argument("chi", type=int)
    parser.add_argument("--chi2", type=int, default=None)
    parser.add_argument("--nbose", type=int, default=16)
    parser.add_argument("--beta", type=float, default=None)

    parser.add_argument("--nunoccupied", type=int, default=1)
    parser.add_argument("--spawning_threshold", type=float, default=1e-3)
    parser.add_argument("--unoccupied_threshold", type=float, default=1e-5)
    parser.add_argument("--num_threads", type=int, default=1)
    parser.add_argument("--set_var_num_threads", type=int, default=1)
    parser.add_argument("--initial_chi", type=int, default=1)
    parser.add_argument("--freeze_sets", action="store_true")
    parser.add_argument("--freeze_weight_relative_tolerance", type=float, default=0.0)
    parser.add_argument("--freeze_weight_absolute_tolerance", type=float, default=0.0)
    parser.add_argument("--freeze_predicted_relative_tolerance", type=float, default=0.0)
    parser.add_argument("--freeze_predicted_absolute_tolerance", type=float, default=0.0)
    parser.add_argument("--freeze_safety_factor", type=float, default=1.0)
    parser.add_argument("--freeze_estimator_actions", type=int, default=1)
    parser.add_argument("--krylov_init", action="store_true")

    # integration time parameters
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--tmax", type=float, default=50)
    parser.add_argument("--output_skip", type=int, default=10)
    args = parser.parse_args()

    fname = f"holstein_1d_new_{args.ansatz}_g{args.g}_w0{args.w0}_J{args.J}_N{args.N}_chi{args.chi}_spawning{args.spawning_threshold}_unoccupied{args.unoccupied_threshold}.h5"
    holstein_dynamics(
        args.ansatz,
        args.g,
        args.w0,
        args.J,
        args.N,
        args.chi,
        nbose=args.nbose,
        beta=args.beta,
        chi2=args.chi2,
        tmax=args.tmax,
        dt=args.dt,
        output_skip=args.output_skip,
        ofname=fname,        
        adaptive=True,
        nunoccupied=args.nunoccupied,
        spawning_threshold=args.spawning_threshold,
        unoccupied_threshold=args.unoccupied_threshold,
        num_threads=args.num_threads,
        set_var_num_threads=args.set_var_num_threads,
        initial_chi=args.initial_chi,
        freeze_sets=args.freeze_sets,
        freeze_weight_relative_tolerance=args.freeze_weight_relative_tolerance,
        freeze_weight_absolute_tolerance=args.freeze_weight_absolute_tolerance,
        freeze_predicted_relative_tolerance=args.freeze_predicted_relative_tolerance,
        freeze_predicted_absolute_tolerance=args.freeze_predicted_absolute_tolerance,
        freeze_safety_factor=args.freeze_safety_factor,
        freeze_estimator_actions=args.freeze_estimator_actions,
        krylov_initialise_state=args.krylov_init
    )
