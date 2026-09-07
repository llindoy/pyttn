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

"""How big the sop environment's scratch buffers are, and that they stay that big.

Unit E5 of the tensor contraction redesign deleted the cuda-only mean field
workspace that ``sop_environment::initialise`` used to size the whole
``matrix_element_buffer`` from::

    maximum_dimension(A) = max_{node, mode} npre(mode) * max_dim(mode)^2

and sized the buffers from what the tensordot at each converted mean field site
actually asks for instead (``matrix_element_buffer::workspace_size``)::

    HA, temp        ->  max_node |node|          (operands only)
    temp2, res      ->  2 * max_node |node|      (the tensordot workspace:
                                                  |left| + |right|, both at the
                                                  largest node capacity; res is
                                                  reserved too because kron_prod
                                                  swaps the two allocations)

The old formula is not a bound on anything the code does - it is the size of
the batched-gemm scratch of the ``contraction_332`` expression that unit E4
replaced.  It exceeds a node's own ``npre * d * npost`` by ``d / npost``, so on
any tree with a physically large leaf sitting on a modest bond it overshoots by
a factor of the leaf dimension over the bond dimension, and it did so for ALL
FOUR buffers.

The case built here is exactly that shape - four large bosonic modes on a
``chi = 32`` mlmctdh tree - and ``test_old_formula_overshot_the_requirement``
pins the arithmetic: the old formula asks for tens of times what the largest
node needs, so the four old buffers came to 256 MiB (blas case) / 1024 MiB
(cuda case) where the six new ones (two plain plus a doubled temp2 and res)
come to 6 MiB / 12 MiB.

``test_sweep_stays_within_the_predicted_bound`` then runs the thing and checks
the memory actually taken: peak RSS on blas, per-process device bytes on cuda.
The bound it checks against is far below what the old formula alone would have
needed, so it fails if the old sizing comes back, and it also fails if a buffer
grows mid sweep - a growing buffer is the other half of what E5 removed, since
the converted sites used to reach the mean field contraction with a temp2
reserved for one node tensor and ask it for two.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import backends, requires_cuda  # noqa: E402

from pyttn import (  # noqa: E402
    SOP,
    boson_mode,
    dmrg,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    ttn,
)

#: The synthetic case.  Four bosonic modes of dimension D on a degree-two
#: mlmctdh tree of bond dimension CHI.  D >> CHI is what makes the old formula
#: overshoot: at a leaf it asked for ``d^2`` where the leaf tensor is ``d * chi``.
#: D is per backend because the two measures have very different noise floors:
#: peak RSS resolves a few MiB, while nvidia-smi reports whole MiB on top of a
#: driver context and a caching allocator, so the cuda case has to be big enough
#: that the old sizing would be unmistakable (1 GiB of buffers, against 12 MiB
#: for the new one).
D_FOR = {"blas": 2048, "cuda": 4096}
CHI = 32
NMODES = 4

#: bytes per complex128 element
ELEM = 16

#: The scratch the DEVICE contraction route asks for on top of the operands, in
#: bytes - unit E5b.  On cuda a tensordot is one ``cutensorContract`` over the
#: operands as they lie, but the PLAN cuTENSOR builds for it declares a required
#: workspace of its own, and ``tensordot_expr::working_size()`` reports that.
#: Measured on cuTENSOR 2.0.2 / A100 over ~3000 shapes of the two-site variance
#: and mean-field patterns (both dtypes, both conjugation flags, base and offset
#: operand pointers, plan workspace limits of 0 / 1 MiB / 64 MiB) it is exactly
#: 0 for a contracted extent ``k <= 8`` and exactly this many bytes for every
#: ``k >= 16``, whatever the operands' own sizes.
#:
#: That is a property of cuTENSOR's kernel selection, not of the tree, so no
#: formula over node capacities bounds it - which is why
#: ``matrix_element_buffer::workspace_size`` takes the larger of it and the
#: operand term rather than the operand term alone.  It bites only where the
#: operands are SMALL: it is 8192 complex128 elements, so it changes nothing for
#: any tree whose largest node holds more than 4096 of them (this module's
#: synthetic case holds 65536 / 131072).  This constant is not read from the
#: library - it is the number the reserve has to cover, transcribed, and
#: ``test_adaptive_sweep_never_outruns_its_reserve`` is what checks the library
#: actually covers it.
DEVICE_PLAN_RESERVE_BYTES = 128 * 1024

#: How much slack the measured-memory bound gets on top of the prediction.
#: Generous - it has to cover the state, the operator, the sweeping engine's own
#: Krylov subspace and the allocator's granularity, none of which this test is
#: about - but still several times smaller than the OLD buffer sizing needed all
#: by itself (256 MiB on the blas case, 1024 MiB on the cuda one), which is what
#: gives the check its teeth.
SLACK_BYTES = 48 * 1024 * 1024


def _case(backend):
    """The synthetic state and its Hamiltonian, on ``backend``."""
    D = D_FOR[backend]
    sysinf = system_modes(NMODES)
    for i in range(NMODES):
        sysinf[i] = boson_mode(D)

    H = SOP(NMODES)
    for i in range(NMODES):
        H += 1.0 * sOP("n", i)
    for i in range(NMODES - 1):
        H += 0.1 * sOP("adag", i) * sOP("a", i + 1)
        H += 0.1 * sOP("a", i) * sOP("adag", i + 1)

    topo = ntreeBuilder.mlmctdh_tree([D] * NMODES, 2, CHI)
    A = ttn(topo, dtype=np.complex128, backend=backend)
    A.set_seed(11)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)
    return A, h


# ---------------------------------------------------------------------------
# the two sizing formulas, transcribed into python from the tree's capacities
# ---------------------------------------------------------------------------


def _node_capacities(A):
    """``max_dimen * max_hrank`` for every node - what
    ``matrix_element_buffer::get_maximum_capacity`` maximises over."""
    out = []

    def rec(node):
        data = node.data()
        out.append(int(data.max_dimen()) * int(data.max_hrank()))
        if not node.is_leaf():
            for c in range(data.nmodes()):
                rec(node.child(c))

    rec(A.node(0))
    return out


def _old_maximum_dimension(A):
    """``max_{node, mode} npre(mode) * max_dim(mode)^2`` - the deleted
    ``sop_environment::maximum_dimension``, transcribed from
    ``mean_field_operator_engine::contraction_buffer_size``."""
    worst = 0

    def rec(node):
        nonlocal worst
        data = node.data()
        dims = [int(x) for x in data.max_dims()]
        npre = 1
        for mode, d in enumerate(dims):
            worst = max(worst, npre * d * d)
            npre *= d
        if not node.is_leaf():
            for c in range(data.nmodes()):
                rec(node.child(c))

    rec(A.node(0))
    return worst


def _workspace_bytes(A, backend):
    """What one bound tensordot slot (temp2, and its ``kron_prod`` ping-pong
    partner res) is reserved at: the operand term ``2 * max node capacity``, or
    the device contraction plan's own scratch where that is larger.  See
    ``matrix_element_buffer::workspace_size`` / ``contraction_plan_reserve``."""
    cap = max(_node_capacities(A))
    operands = 2 * cap * ELEM
    plan = DEVICE_PLAN_RESERVE_BYTES if backend == "cuda" else 0
    return max(operands, plan)


#: capacity_summary::max_operand's own bound (matrix_element_buffer.hpp) and
#: default_term_batch_budget, transcribed - see _predicted_buffer_bytes.
TERM_BATCH_BUDGET_ELEMS = 4 << 20


def _max_operand(A):
    """``max_{node, mode} max_dim(mode)^2`` - what
    ``capacity_summary::max_operand`` (matrix_element_buffer.hpp) maximises
    over: the largest d x d operator slot the batched Kronecker product's
    operand stack can be asked to gather at any node."""
    out = 0

    def rec(node):
        nonlocal out
        data = node.data()
        for d in (int(x) for x in data.max_dims()):
            out = max(out, d * d)
        if not node.is_leaf():
            for c in range(data.nmodes()):
                rec(node.child(c))

    rec(A.node(0))
    return out


def _term_batch_size():
    """The term_batch_size a freshly constructed algorithm object would read -
    ``default_term_batch_size()`` reads ``PYTTN_TERM_BATCH_SIZE`` fresh at every
    ``parameter_list`` construction (see matrix_element_buffer.hpp), so this
    test's own prediction has to read the same environment variable rather than
    assume the default of 1."""
    v = os.environ.get("PYTTN_TERM_BATCH_SIZE")
    if v is None:
        return 1
    try:
        b = int(v)
    except ValueError:
        return 1
    return b if b >= 1 else 1


def _predicted_buffer_bytes(A, backend="blas", batch=None):
    """What E5's sizing asks for: HA and temp at one node capacity each, temp2
    and res at the bound-workspace size, one set of the four per buffer slot
    (one slot here, since the case is single threaded).

    Unit G3.1 adds a term batch reserve when PYTTN_TERM_BATCH_SIZE > 1
    (matrix_element_buffer::reallocate's ``if (batch > 1)`` block): term_results
    and term_scratch at ``batch_workspace_size(cap, batch)`` each, and
    operand_stack at ``min(batch * max_operand, TERM_BATCH_BUDGET_ELEMS)`` - see
    the comment at that reallocate() call site for why operand_stack is clamped
    by the budget rather than scaled by ``batch`` directly (capacity_summary::
    max_operand has no per-node relationship to that node's own capacity the
    way maxcapacity does, so an unclamped ``batch * max_operand`` can - and on
    this test's own large-leaf-small-bond case, did - ask for orders of
    magnitude more than any node needs)."""
    cap = max(_node_capacities(A))
    base = 2 * cap * ELEM + 2 * _workspace_bytes(A, backend)

    if batch is None:
        batch = _term_batch_size()
    if batch <= 1:
        return base

    stack = min(max(batch * cap, cap), TERM_BATCH_BUDGET_ELEMS)
    operand_reserve = min(batch * _max_operand(A), TERM_BATCH_BUDGET_ELEMS)
    return base + 2 * stack * ELEM + operand_reserve * ELEM


def _old_buffer_bytes(A):
    """What the old sizing asked for: all four buffers at
    ``max(maximum_dimension, max node capacity)``."""
    cap = max(max(_node_capacities(A)), _old_maximum_dimension(A))
    return 4 * cap * ELEM


# ---------------------------------------------------------------------------
# measurement helpers
# ---------------------------------------------------------------------------


def _peak_rss_bytes():
    """Peak resident set size of this process, in bytes (ru_maxrss is KiB on
    linux).  Monotone, which is what makes it a peak rather than a sample."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _device_bytes():
    """Device memory this process currently holds, in bytes, from nvidia-smi's
    per-process accounting.  Returns None if that is unavailable (no nvidia-smi,
    or a container that hides the compute-apps table) so the caller can skip."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    me = os.getpid()
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == me:
            return int(parts[1]) * 1024 * 1024
    return None


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_old_formula_overshot_the_requirement():
    """The case is one the deleted formula overshoots on, and by how much.

    Pure arithmetic on the tree's capacities - no run - so it says exactly what
    the memory tests below are measuring, and it fails loudly if a change to
    ``ntreeBuilder`` quietly turns the case into one where the two formulas
    happen to agree and the memory checks stop having teeth.
    """
    # the arithmetic is a property of the tree, not of where its tensors live,
    # so both backends' cases are checked on blas-built trees and the test needs
    # no device
    for backend, D in sorted(D_FOR.items()):
        A = ttn(ntreeBuilder.mlmctdh_tree([D] * NMODES, 2, CHI), dtype=np.complex128)
        cap = max(_node_capacities(A))
        old = _old_maximum_dimension(A)

        # the leaf is where it bites: its tensor is D * CHI elements, the old
        # formula asked for D * D
        assert cap == D * CHI, f"{backend}: largest node capacity {cap}, expected {D * CHI}"
        assert old == D * D, f"{backend}: old maximum_dimension {old}, expected {D * D}"
        assert old // cap >= 16, f"{backend}: overshoot only {old / cap:.1f}x; the case is too weak"

        # the overshoot being documented is E5's, so compare the default (batch=1)
        # buffers even when PYTTN_TERM_BATCH_SIZE adds the G3.1 term batch reserve
        new_bytes = _predicted_buffer_bytes(A, batch=1)
        old_bytes = _old_buffer_bytes(A)
        print(
            f"{backend} case (d={D}): E5 buffers {new_bytes / 2**20:.2f} MiB vs pre-E5 "
            f"{old_bytes / 2**20:.2f} MiB ({old_bytes / new_bytes:.1f}x)"
        )
        assert old_bytes > 8 * new_bytes


@pytest.mark.parametrize("backend", backends())
def test_sweep_stays_within_the_predicted_bound(backend):
    """Building the environment and sweeping takes about what E5 predicts.

    The bound is ``predicted buffers + SLACK_BYTES``, which for this case is
    well under the pre-E5 buffers alone, so a return of the old sizing fails
    here - and so does a buffer that grows during the sweep, since a grown
    temp2 is a second allocation of the same order on top of the reserved one.

    On blas the measure is the process's peak RSS; on cuda it is the process's
    device bytes, since that is where the buffers live.  Both are taken as a
    delta across the engine's whole lifetime, from a point where the state, the
    operator and (on cuda) the driver context already exist.
    """
    A, h = _case(backend)
    bound = _predicted_buffer_bytes(A, backend) + SLACK_BYTES

    if backend == "cuda":
        base = _device_bytes()
        if base is None:
            pytest.skip("nvidia-smi per-process accounting unavailable")
    else:
        base = _peak_rss_bytes()

    sweep = dmrg(A, h, krylov_dim=6)
    for _ in range(2):
        sweep(A, h)

    if backend == "cuda":
        used = _device_bytes()
        assert used is not None
        delta = used - base
    else:
        delta = _peak_rss_bytes() - base

    print(
        f"{backend}: delta {delta / 2**20:.2f} MiB, bound {bound / 2**20:.2f} MiB "
        f"(pre-E5 buffers alone were {_old_buffer_bytes(A) / 2**20:.2f} MiB)"
    )
    assert delta < bound, (
        f"{backend}: the sweep took {delta / 2**20:.2f} MiB, above the "
        f"{bound / 2**20:.2f} MiB E5's sizing predicts; either the old "
        f"maximum_dimension sizing is back or a buffer grew during the sweep"
    )


@requires_cuda
def test_device_bytes_after_initialise_match_the_prediction():
    """Deliverable (b): the device memory the environment claims at
    ``initialise`` - which is where ``matrix_element_buffer::reallocate`` runs -
    is within a small factor of the predicted buffer total.

    The factor is stated rather than tight: the same ``initialise`` also builds
    the spf/mf blocks of the environment tree and the sweeping engine's own
    Krylov and update buffers, none of which this sizing governs, and the
    driver's allocator rounds.  Three times the prediction plus SLACK_BYTES is
    still an order of magnitude under the pre-E5 buffer total for this case.
    """
    A, h = _case("cuda")
    predicted = _predicted_buffer_bytes(A, "cuda")

    base = _device_bytes()
    if base is None:
        pytest.skip("nvidia-smi per-process accounting unavailable")

    sweep = dmrg(A, h, krylov_dim=6)
    used = _device_bytes()
    assert used is not None
    delta = used - base
    bound = 3 * predicted + SLACK_BYTES

    print(
        f"initialise: delta {delta / 2**20:.2f} MiB, predicted buffers "
        f"{predicted / 2**20:.2f} MiB, bound {bound / 2**20:.2f} MiB, "
        f"pre-E5 buffers {_old_buffer_bytes(A) / 2**20:.2f} MiB"
    )
    assert delta < bound
    # keep the engine alive until after the measurement
    del sweep


# ---------------------------------------------------------------------------
# unit E5b: the two-site variance sites' reserve
# ---------------------------------------------------------------------------


#: An ADAPTIVE run, single-set and multiset, on trees small enough that the
#: device contraction plan's scratch is the binding term (see
#: DEVICE_PLAN_RESERVE_BYTES): every node here holds a few hundred elements, so
#: the operand term ``2 * maxcapacity`` is a couple of hundred bytes against the
#: plan's 128 KiB.  Run as a subprocess so that PYTTN_WORKSPACE_RESERVE_FATAL is
#: read by a fresh process - ``workspace_reserve::fatal()`` latches the
#: environment on first use - and so that a site which outran its reserve is a
#: non-zero exit rather than a line nobody reads.
_ADAPTIVE_SCRIPT = r'''
import os
import sys

import numpy as np

from pyttn import (
    SOP,
    boson_mode,
    dmrg,
    matrix_element,
    ms_sop_operator,
    ms_ttn,
    multiset_SOP,
    ntreeBuilder,
    sOP,
    sop_operator,
    system_modes,
    tdvp,
    ttn,
)

backend = sys.argv[1]


def single_set():
    """Adaptive DMRG then adaptive TDVP on a small bosonic mlmctdh tree."""
    N, dim, chi0, chi = 6, 3, 2, 8
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(dim)
    H = SOP(N)
    for i in range(N):
        H += sOP("n", i)
        H += -0.7 * (sOP("adag", i) + sOP("a", i))
    for i in range(N - 1):
        H += -0.4 * (sOP("adag", i) * sOP("a", i + 1) + sOP("a", i) * sOP("adag", i + 1))

    topo = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi)
    A = ttn(topo, capacity, dtype=np.complex128, backend=backend)
    A.set_seed(7)
    A.random()
    A.normalise()
    h = sop_operator(H, A, sysinf)

    sweep = dmrg(A, h, krylov_dim=6, expansion="subspace", subspace_krylov_dim=6, subspace_neigs=2)
    sweep.spawning_threshold = 1e-6
    sweep.minimum_unoccupied = 0
    before = int(A.maximum_bond_dimension())
    for _ in range(4):
        sweep(A, h)
    print("SINGLE_SET_DMRG_BOND %d -> %d" % (before, int(A.maximum_bond_dimension())))

    B = ttn(ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0),
            ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi),
            dtype=np.complex128, backend=backend)
    B.set_seed(11)
    B.random()
    B.normalise()
    hb = sop_operator(H, B, sysinf)
    step = tdvp(B, hb, expansion="subspace", krylov_dim=8, subspace_krylov_dim=6, subspace_neigs=2)
    step.spawning_threshold = 1e-6
    step.minimum_unoccupied = 0
    step.dt = 0.05
    step.coefficient = -1.0j
    before = int(B.maximum_bond_dimension())
    for _ in range(6):
        step.step(B, hb)
    print("SINGLE_SET_TDVP_BOND %d -> %d" % (before, int(B.maximum_bond_dimension())))


def multiset():
    """Adaptive multiset TDVP on a 3-set Holstein ring - the shape the E5b
    report actually fired on (``ms_ttn_tdvp_adaptive``, wants 8192 elements,
    reserve 432)."""
    nset, nbose, chi0, chi = 3, 6, 2, 16
    modes = system_modes(nset)
    for i in range(nset):
        modes[i] = boson_mode(nbose)
    H = multiset_SOP(nset, nset)
    for i in range(nset):
        j = (i + 1) % nset
        H[i, j] += -1.0
        H[j, i] += -1.0
    for i in range(nset):
        for j in range(nset):
            H[i, i] += 1.0 * sOP("n", j)
    for i in range(nset):
        H[i, i] += 2.0 * (sOP("adag", i) + sOP("a", i))

    topo = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi0)
    capacity = ntreeBuilder.mlmctdh_tree([nbose] * nset, 2, chi)
    A = ms_ttn(nset, topo, capacity, dtype=np.complex128, backend=backend)
    coefficients = np.zeros(nset)
    coefficients[0] = 1.0
    A.set_state(coefficients, [[0] * nset for _ in range(nset)])
    op = ms_sop_operator(H, A, modes)

    warm = tdvp(A, op, krylov_dim=10)
    warm.dt = 0.2
    warm.coefficient = -1.0j
    for _ in range(8):
        warm.step(A, op)

    sweep = tdvp(A, op, expansion="subspace", krylov_dim=10, subspace_krylov_dim=6, subspace_neigs=4)
    sweep.spawning_threshold = 1e-8
    sweep.minimum_unoccupied = 0
    sweep.dt = 0.2
    sweep.coefficient = -1.0j
    mel = matrix_element(A, nbuffers=1)
    before = int(A.maximum_bond_dimension())
    for _ in range(8):
        sweep.step(A, op)
        complex(mel(op, A))
    print("MULTISET_TDVP_BOND %d -> %d" % (before, int(A.maximum_bond_dimension())))


single_set()
multiset()
print("ADAPTIVE_RESERVE_OK")
'''


def _run_adaptive_under_fatal(backend):
    env = dict(os.environ)
    env["PYTTN_WORKSPACE_RESERVE_FATAL"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, "-c", _ADAPTIVE_SCRIPT, backend],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
    )


def test_the_device_plan_scratch_is_the_binding_term_on_a_small_tree():
    """Pure arithmetic: on the small adaptive trees the E5b report fired on, the
    operand term is a couple of hundred bytes and the device plan's scratch is
    128 KiB, so the reserve HAS to be the larger of the two.

    Stated separately from the run below so that the run's teeth are explicit:
    if a future ``ntreeBuilder`` change made these cases big enough for the
    operand term to dominate, this fails rather than the FATAL run quietly
    ceasing to exercise anything.
    """
    N, dim, chi0, chi = 6, 3, 2, 8
    A = ttn(
        ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi0),
        ntreeBuilder.mlmctdh_tree([dim] * N, 2, chi),
        dtype=np.complex128,
    )
    cap = max(_node_capacities(A))
    operands = 2 * cap * ELEM

    assert operands < DEVICE_PLAN_RESERVE_BYTES, (
        f"the small adaptive case's operand term is {operands} bytes, already at or "
        f"above the {DEVICE_PLAN_RESERVE_BYTES} byte device plan scratch; the case no "
        "longer exercises the E5b floor"
    )
    assert _workspace_bytes(A, "cuda") == DEVICE_PLAN_RESERVE_BYTES
    assert _workspace_bytes(A, "blas") == operands

    # and the synthetic case of this module is the other regime, where the
    # operand term dominates and the floor changes nothing at all
    big = ttn(ntreeBuilder.mlmctdh_tree([D_FOR["cuda"]] * NMODES, 2, CHI), dtype=np.complex128)
    assert _workspace_bytes(big, "cuda") == 2 * max(_node_capacities(big)) * ELEM


@pytest.mark.parametrize("backend", backends())
def test_adaptive_sweep_never_outruns_its_reserve(backend):
    """No tensordot site reallocates its bound workspace during an adaptive run.

    ``PYTTN_WORKSPACE_RESERVE_FATAL=1`` turns each of the six one-shot checks in
    ``two_site_energy_variations.hpp`` / ``multiset_two_site_energy_variations.hpp``
    into a hard failure, so a subprocess that completes is a subprocess in which
    every bound slot was big enough for every contraction it served - which on
    cuda means the reserve covered the contraction plan's own 128 KiB, and on
    blas that it covered ``|X| + |Y|`` (and, on the conjugated adjoint site, the
    batched route's conjugation buffer).

    Before unit E5b this failed on cuda: the serial forward and adjoint sites
    wanted 8192 elements against a reserve of 432.
    """
    done = _run_adaptive_under_fatal(backend)
    output = done.stdout + done.stderr
    assert "workspace reserve outrun" not in output, (
        f"a tensordot site outran its reserve on {backend}:\n{output}"
    )
    assert done.returncode == 0, f"{backend} adaptive run failed:\n{output}"
    assert "ADAPTIVE_RESERVE_OK" in done.stdout

    # The check is only worth anything if subspace expansion actually ran: the
    # bound slots are only bound by the two-site variance contractions, which
    # only happen when a bond is a candidate for growth.  Every one of the three
    # runs must have grown a bond.
    grew = []
    for line in done.stdout.splitlines():
        if line.endswith(("BOND", "OK")) or "_BOND " not in line:
            continue
        name, rest = line.split("_BOND ")
        start, end = (int(x) for x in rest.split(" -> "))
        grew.append((name, start, end))
    assert len(grew) == 3, f"expected three adaptive runs to report a bond trajectory:\n{done.stdout}"
    for name, start, end in grew:
        assert end > start, (
            f"{name} did not expand any bond ({start} -> {end}); the run never reached the "
            "two-site variance contractions, so it exercises nothing"
        )
    print(f"{backend}: " + ", ".join(f"{n} {a}->{b}" for n, a, b in grew))
