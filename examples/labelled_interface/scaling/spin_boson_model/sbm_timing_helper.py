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

import time

import numpy as np
from numba import jit

import pyttn
from pyttn.ttnpp import krylov_initialise
from pyttn import oqs, utils
from pyttn.ttns.sop import OperatorBuilder, SystemInfo


def run_initial_step(A, h, sweep, dt, nstep=10):
    """Logarithmic timestep ramp for the first step of an adaptive run (matches TDVPSimulation's initial_ramp)."""
    tp = 0
    ts = np.logspace(np.log10(dt * 1e-5), np.log10(dt), nstep)
    for i in range(nstep):
        sweep.dt = ts[i] - tp
        sweep.step(A, h)
        tp = ts[i]
    sweep.dt = dt


def sbm_dynamics_timing(Nb, alpha, wc, s, eps, delta, chi, nbose, dt, beta=None, nstep=1, Nw=10.0, degree=2, compress=True, adaptive=False, spawning_threshold=2e-4, unoccupied_threshold=1e-4, nunoccupied=0):
    """Set up the spin boson model (star geometry bath) with the labelled OQS interface and time ``nstep`` TDVP steps, returning the mean and standard deviation of the per-step wall-clock time. Mode combination (``nbmax``/``nhilbmax``) is not yet supported by :class:`~pyttn.oqs.MethodBuilder` and has been dropped relative to the original script."""

    @jit(nopython=True)
    def J(w):
        return np.abs(np.pi / 2 * alpha * wc * np.power(w / wc, s) * np.exp(-np.abs(w / wc))) * np.where(w > 0, 1.0, -1.0)

    sysinfo = SystemInfo()
    sysinfo["spin"] = pyttn.tls_mode()
    b = OperatorBuilder()
    model = oqs.OQSModel(system_info=sysinfo, system_generator=b.wrap(eps * b.op("sz", "spin") + delta * b.op("sx", "spin")))

    bath = oqs.BosonicBath(J, beta=beta)
    coupling = OperatorBuilder()
    chi0 = min(4, chi) if adaptive else chi
    model.add_bath(bath, coupling.wrap(coupling.op("sz", "spin")), tag="phonon")

    options = oqs.DiscreteOptions(oqs.OrthopolDiscretisation(Nb, bath.find_wmin(Nw * wc), Nw * wc), utils.DepthTruncation(nbose), geom="star", degree=degree, chi=(chi0, chi))
    result = oqs.MethodBuilder(model, oqs.Unitary(options)).build(chi=(chi0, chi))
    A = pyttn.ttn(result.topology.tree, result.capacity.tree, dtype=np.complex128)
    A.set_state([0 for _ in range(result.system_modes.nmodes())])
    h = pyttn.sop_operator(result.generator, A, result.system_modes, compress=compress)

    if not adaptive:
        sweep = pyttn.tdvp(A, h, krylov_dim=12)
    else:
        # fill the unoccupied single-particle functions with the short-time Krylov directions
        krylov_initialise(A, h, dt, order=2)
        sweep = pyttn.tdvp(A, h, krylov_dim=12, subspace_neigs=6, expansion="subspace")
        sweep.spawning_threshold, sweep.unoccupied_threshold, sweep.minimum_unoccupied = spawning_threshold, unoccupied_threshold, nunoccupied
    sweep.dt = dt
    sweep.coefficient = -1.0j

    timings = np.zeros(nstep)
    for i in range(nstep):
        t1 = time.time()
        if adaptive and i == 0:
            run_initial_step(A, h, sweep, dt)
        else:
            sweep.step(A, h)
        t2 = time.time()
        timings[i] = t2 - t1

    stdev = 0
    if nstep > 1:
        stdev = np.std(timings)
    return np.mean(timings), stdev
