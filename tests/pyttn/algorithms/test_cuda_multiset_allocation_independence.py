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

"""A cuda multiset run must not depend on what was allocated before it.

Device buffers are served from a stream-ordered memory pool, so a buffer handed
to one run may be the block a previous, unrelated tensor was living in.  That is
only visible if some part of the algorithm READS a buffer it never wrote: then
the answer is a function of the process's allocation history rather than of the
state and the Hamiltonian, and the same script gives different numbers depending
on what ran before it in the same process.

The multiset adaptive path did exactly that.  Building and discarding a random
``ms_ttn`` before an adaptive multiset run - anything that leaves recognisable
values in the pool - moved the step-0 set populations in the last bit and, one
step later, flipped a discrete subspace-expansion spawn decision, so the whole
``max_bond`` trajectory diverged.  The size of the move tracked the SEED of the
discarded tensor at fixed addresses, which is the signature of a read of unwritten
memory rather than of ordinary floating point noise.

This test pins the invariant directly, in one process: a reference run, then the
same run again after each of six different dirtying allocations.  Every trace has
to come back BIT identical - not merely close - because nothing in the dirtying
is an input to the run.

``PYTTN_CUDA_POISON_ALLOC=1`` (see linalg/utils/memory_helper.cuh) is the matching
diagnostic: it fills every fresh device allocation with a NaN pattern, so a read of
unwritten memory becomes a NaN rather than a plausible wrong number.
"""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_golden import (  # noqa: E402
    _holstein_ring,
    _ms_deterministic_state,
    _ms_max_bond,
)

from pyttn import (  # noqa: E402
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    ntreeBuilder,
    tdvp,
    dmrg,
)

#: The seeds of the discarded tensors.  The historical failure's magnitude varied
#: with the seed at fixed addresses, so a single one is not enough to pin it.
DIRTY_SEEDS = (1, 2, 3, 4, 5, 6)

#: The bond dimension of the discarded tensor.  chi = 2 left the pool blocks the
#: run reuses untouched and did not reproduce the failure; chi >= 4 did.
DIRTY_CHI = 16


def _dirty(seed, nset=3, nbose=4, chi=DIRTY_CHI):
    """Allocate, fill and discard a multiset state, leaving its contents in the
    pool blocks a following run will be served from."""
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = ms_ttn(nset, topo, dtype=np.complex128, backend="cuda")
    A.set_seed(seed)
    A.random()
    del A


def _hexpair(z):
    """Bit-exact rendering of a complex number, so a one-ulp move is visible in
    the assertion message rather than hidden by repr rounding."""
    return (float(z.real).hex(), float(z.imag).hex())


def _tdvp_adaptive_trace(nstep=4):
    """Subspace-expansion adaptive multiset TDVP.  Returns the per-step
    (max_bond, energy, set populations) trace, all in bit-exact form."""
    nset, nbose = 3, 4
    chi0, chi = 2, 16
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda", capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = tdvp(
        A, op, expansion="subspace", krylov_dim=10, subspace_krylov_dim=6, subspace_neigs=4
    )
    sweep.spawning_threshold = 1e-9
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.1
    sweep.coefficient = -1.0j
    mel = matrix_element(A, nbuffers=1)

    trace = []
    for _ in range(nstep):
        sweep.step(A, op)
        trace.append(
            (
                _ms_max_bond(A),
                _hexpair(complex(mel(op, A))),
                tuple(_hexpair(complex(w)) for w in A.set_weights()),
            )
        )
    return trace


def _dmrg_adaptive_trace(nsweep=4):
    """Energy-variance adaptive multiset DMRG - the other sweep family, and the
    one whose energies the historical failure moved by 3-5e-9."""
    # the shape of test_heterogeneous_residency_cpp.py::_case_ms_ttn_dmrg_adaptive,
    # which is the case the historical failure moved by 3-5e-9
    nset, nbose = 3, 3
    chi0, chi = 2, 8
    modes, H = _holstein_ring(nset, nbose)
    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = _ms_deterministic_state(nset, nbose, topo, "cuda", capacity=capacity)
    op = ms_sop_operator(H, A, modes)
    sweep = dmrg(
        A, op, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=3
    )
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    mel = matrix_element(A, nbuffers=1)

    trace = []
    for _ in range(nsweep):
        sweep(A, op)
        trace.append((_ms_max_bond(A), _hexpair(complex(mel(op, A)))))
    return trace


def _report(reference, got, seed, label):
    """A readable first point of difference, in bit-exact form."""
    for step, (r, g) in enumerate(zip(reference, got)):
        if r != g:
            return (
                f"{label}: dirtying the device memory pool with seed {seed} changed the "
                f"run at step {step}.\n  clean = {r}\n  dirty = {g}\n"
                "The run reads a device buffer it never wrote; rerun with "
                "PYTTN_CUDA_POISON_ALLOC=1 to turn that read into a NaN."
            )
    return f"{label}: trace lengths differ ({len(reference)} vs {len(got)}) for seed {seed}."


@requires_cuda
@pytest.mark.parametrize(
    "label, runner",
    [
        ("ms_ttn_tdvp_adaptive", _tdvp_adaptive_trace),
        ("ms_ttn_dmrg_adaptive", _dmrg_adaptive_trace),
    ],
)
def test_multiset_adaptive_is_independent_of_allocation_history(label, runner):
    reference = runner()
    for seed in DIRTY_SEEDS:
        _dirty(seed)
        got = runner()
        assert got == reference, _report(reference, got, seed, label)
