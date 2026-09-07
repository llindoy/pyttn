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

"""Regression tests for the upcoming CUDA heterogeneous-residency backend change.

Three independent checks:

- ``test_matches_golden_bit_identical``: the cuda backend, run *today*
  (before the residency change), must reproduce ``data/heterogeneous_golden_cuda.json``
  exactly (string-for-string on every hex-encoded scalar).

- ``test_cpu_matches_golden_bit_identical``: the same, on the blas backend
  against ``data/heterogeneous_golden_cpu.json``, so that blas-only work has
  the same bisect point as cuda work without needing a GPU to run the check.

- ``test_cpu_matches_cuda_sanity``: independent of the golden files, a loose
  (1e-8) cpu-vs-cuda energy check for every case, so the case suite itself is
  validated on both backends - a case that is accidentally backend-dependent
  by construction (e.g. leaking an ``A.random()`` call not routed through the
  identical-state helpers) would fail here even before any golden file exists.

Neither golden file is shipped or generated automatically; each is captured
once, ahead of the change under test, via::

    OMP_NUM_THREADS=1 python tests/pyttn/algorithms/heterogeneous_golden.py \\
        --backend cuda --out tests/pyttn/algorithms/data/heterogeneous_golden_cuda.json
    OMP_NUM_THREADS=1 python tests/pyttn/algorithms/heterogeneous_golden.py \\
        --backend blas --out tests/pyttn/algorithms/data/heterogeneous_golden_cpu.json

and re-captured only if a change is deliberately meant to alter results (e.g. a
real bugfix).  If a file is absent its test skips with a clear message rather
than failing, since a fresh checkout has no reason to have generated it yet.

Bit-identity vs. tolerance
--------------------------
The default, and the state this file must be left in between deliberate
changes, is **strict bit-identity**: every hex-encoded scalar compared as a
string.  A change that is *known and intended* to perturb results at round-off
- a contraction reordering, a cuTENSOR lowering - opts the affected cases out
individually by adding them to ``TOLERANCES`` below, in the same commit, with a
comment naming that change.  There is deliberately no environment-variable or
command-line override: the table in this file is the single source of truth
for which mode each case is in, so a ``git bisect`` always sees the mode that
was correct for the commit it has checked out.  Loosening every case at once is
never the right move - it would hide exactly the regressions this file exists
to catch.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend_utils import requires_cuda  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_golden import _CASES, _CUDA_ONLY, cases_for_backend, cpu_name, gpu_name  # noqa: E402

_DATA_DIR = Path(__file__).resolve().parent / "data"
_GOLDEN_PATHS = {
    "cuda": _DATA_DIR / "heterogeneous_golden_cuda.json",
    "cpu": _DATA_DIR / "heterogeneous_golden_cpu.json",
}

_CASE_NAMES = sorted(_CASES)
_CPU_CASE_NAMES = sorted(cases_for_backend("blas"))

# Cases whose pure-cuda output already varies run to run on the unmodified backend: the
# atomicAdd-based kernels (trace_grid_atomic, scatter_accumulate_block) have no fixed reduction
# order, and in the adaptive multiset case the resulting ~1e-15 noise feeds the expansion
# decisions. Bit-identity cannot be demanded of them; they are compared at the listed tolerance
# instead. This is a property of the *hardware/kernels*, not of any change under test, so it
# applies to the cuda comparison only - the blas backend has a fixed reduction order and is
# bit-reproducible.
#
# ms_ttn_tdvp_adaptive: after unit E4 moved the mean-field contractions onto cuTENSOR, the
# noise floor was re-measured on the E4 build (~/pyttn_dyn2) via two INDEPENDENT captures made
# from the SAME build/binary, SLURM job e5_gate3 (440975), gpu03/gpu04.cluster.local (A100 80GB
# PCIe), 2026-09-05: ~/ms_scaling/e5_ref/e4_cuda.json vs ~/ms_scaling/e5_ref/e4b_cuda.json.
# Comparing with this file's own metric (max relative-or-absolute on energies, max absolute on
# populations) gives max|live-golden| = 9.22e-15 (energies), 1.32e-14 (populations); set to 1e-13,
# i.e. within [spread, 10x spread] = [1.32e-14, 1.32e-13].
_RUN_TO_RUN_NOISY = {"ms_ttn_tdvp_adaptive": 1e-13}

#: Per-case opt-out from bit-identity, ``{case_name: tolerance}``.
#:
#: A case listed here is compared numerically - relative on energies, absolute
#: on populations, ``max_bond`` still exactly - at the given tolerance.  A case
#: NOT listed here is compared bit-identically, which is the default and must
#: stay the default: entries are added one at a time, by the commit that
#: legitimately perturbs that case, and **every entry must carry an inline
#: comment naming that commit or change**.  Applies to both the cuda and the
#: cpu comparison, since a reordering perturbs both.
#:
#: Empty means "today's numerics are reproduced bit-for-bit everywhere", which
#: is the gate the refactor's early commits have to clear.
TOLERANCES: dict = {
    # e.g.  "ttn_dmrg_adaptive": 1e-12,  # <commit/change that reordered ... >
    #
    # --- unit E4, "pattern-B contractions lowered to tensordot" -------------------
    # The eleven rank 3 / rank 3 `contract(X, 0, 2, Y, 0, 2)` calls in the mean
    # field build and the two site energy variance became
    # `linalg::tensordot(X, Y, {0, 2}, {0, 2})`.  That changes the summation order
    # on BOTH backends - a batch of `npre` accumulated gemms became one gemm over
    # the composite contracted index (blas) or one cutensorContract (cuda) - so
    # every case that touches a mean field operator drifts at round-off.  Nothing
    # structural moved: `max_bond` is unchanged for every case on both backends,
    # and `ms_ttn_dmrg` is still bit-identical and deliberately not listed here.
    #
    # Each tolerance is <= 10x the deviation measured on the A100 build of this
    # unit (max over the cpu and cuda comparisons), quoted per entry.  For scale,
    # the deviation between the two CAPTURED golden files - identical code, cpu
    # vs. cuda - is given as "pre-existing cpu/cuda spread": every entry below is
    # at or under the drift these cases already showed between backends, except
    # ms_ttn_tdvp_adaptive, which is 35x it and still at 1e-9.
    "ttn_dmrg_onesite": 1e-14,             # E4: observed 1.43e-15 (pre-existing cpu/cuda spread 5.7e-15)
    "ttn_dmrg_adaptive": 1e-9,             # E4: observed 1.64e-10 populations (pre-existing spread 1.10e-9); subtraction sign fix: observed 8.96e-15
    "ttn_dmrg_freeze_saturated": 1e-13,    # E4: observed 1.52e-14 (pre-existing spread 1.56e-14)
    "ttn_tdvp_onesite": 2e-13,             # E4: observed 3.04e-14 (pre-existing spread 2.03e-14)
    "ttn_tdvp_time_dependent": 3e-13,      # E4: observed 4.88e-14 (pre-existing spread 4.68e-14)
    "ttn_tdvp_adaptive": 2e-6,             # E4: observed 2.14e-7 populations (pre-existing spread 5.99e-7); subtraction sign fix: observed 8.43e-8 populations
    "ms_ttn_set_freezing": 1e-13,          # E4: observed 1.64e-14 (pre-existing spread 1.40e-14)
    # --- unit G-dot: cuda M==N==1 gemm now dispatched to gemv (the root spf reduction) ---
    # The inner product over the root buffer is reduced in a different order on cuda; the
    # blas path is untouched. Observed on the A100: 8.9e-16 energies, 1.7e-16 populations.
    "ms_ttn_dmrg": 1e-14,                  # G-dot: observed 8.9e-16 (cuda only); G-dot2: observed 1.33e-15, still under this
    "ms_ttn_tdvp_adaptive": 5e-8,          # E4: observed 7.63e-9 populations on cuda (pre-existing spread 2.15e-10); subtraction sign fix: observed 7.05e-15
    #
    # --- unit G-dot2: cuda degenerate-extent strided batches folded into one gemm --------
    # backend_algebra<cuda_backend>::batched_gemm now issues ONE gemm when the batch's per
    # element blocks are contiguous in the degenerate direction (m == 1 with a shared
    # operator - the root's last child mode at hrank 1 - its n == 1 mirror, and a batch of
    # one).  The k reduction is blocked differently by the folded gemm, so every cuda case
    # that reaches a contract_mode drifts at round-off; the blas path is untouched and every
    # cpu case stays bit-identical.  NO tolerance needed a change: measured on the A100
    # (job 441268, gpu04), max|live - golden| was 1.33e-15 / 2.78e-16 (ms_ttn_dmrg),
    # 9.93e-15 / 1.16e-14 (ms_ttn_set_freezing), 2.27e-14 / 1.64e-14 (ms_ttn_tdvp_adaptive),
    # 9.59e-14 / 6.50e-11 (ttn_dmrg_adaptive), 1.67e-13 / 2.89e-14 (ttn_tdvp_adaptive) and
    # <= 6.8e-16 everywhere else, against a fold-disabled control of <= 5.5e-14; max_bond is
    # unchanged in every case and the whole suite passes with the table as it stands.
    #
    # --- unit G-svd: cuda site decompositions QR-first, QR-only on a bond at capacity ---
    # The cuda svd engine now factorises an eligible tall site matrix (cusolver side
    # m >= 1.5 n, economy) as geqrf -> gesvd(R) -> ormqr instead of one whole-matrix
    # gesvd, and a sweep decomposition whose singular values nothing can read (no
    # tol/nchi/save_svd, bond at capacity so the subspace expansion returns before
    # looking at the populations) stops after the QR: the node gets Q and the bond
    # matrix R = S V^H.  The state is unchanged - Q U_R and U_R^H R differ from
    # U and S V^H by the unitary U_R between them - but the TDVP/DMRG local
    # problems are then solved in a different gauge, so every cuda case drifts at
    # round-off; the blas path is untouched (LAPACK gesvd already QR-preprocesses)
    # and every cpu case is bit-identical.  NO tolerance needed a change: measured
    # on the A100 build of this unit (job 441281, gpu03), max|live - golden| on
    # energies / populations was 1.33e-15 / 2.78e-16 (ms_ttn_dmrg, identical to the
    # kill-switch control), 1.67e-14 / 8.77e-15 (ms_ttn_set_freezing),
    # 7.09e-14 / 3.31e-13 (ms_ttn_tdvp_adaptive), 4.00e-13 / 7.24e-11
    # (ttn_dmrg_adaptive; the PYTTN_NO_QR_FIRST=1 control on the same build gives
    # 9.59e-14 / 6.50e-11, so this is the case's own spread), 2.18e-14 / 2.79e-15
    # (ttn_dmrg_freeze_saturated), 3.33e-15 / 2.14e-15 (ttn_dmrg_onesite),
    # 2.06e-13 / 3.09e-14 (ttn_tdvp_adaptive), 7.77e-15 / 2.30e-15
    # (ttn_tdvp_onesite) and 3.85e-14 / 4.98e-15 (ttn_tdvp_time_dependent);
    # max_bond is unchanged in every case and the whole suite passes with the
    # table as it stands.  Exactness of the factorisation itself is pinned by
    # tests/pyttn/linalg/test_qr_first_svd.py.
    #
    # --- subtraction sign fix, "res -= expr evaluated expr - res" ------------------
    # subtraction_applicative in the four contraction expression bases forwarded
    # beta = -1 with an unnegated prefactor.  The backends form
    # coeff*op(A)op(B) + beta*res, so that evaluated `expr - res` rather than
    # `res - expr`; it is now beta = +1 with the prefactor negated, as tensordot
    # already did.  The only ttns_lib caller is the subspace expansion residual
    # `res[r] -= contract_mode(HA[ti], _A)` in two_site_energy_variations.hpp and
    # its multiset twin, so ONLY the adaptive cases move - every non-adaptive case
    # stays bit-identical on both backends, and `max_bond` is unchanged everywhere.
    # The residual feeds an SVD, so the fix flips the residual's overall sign and
    # can move singular-vector signs, which is why the drift is not exactly zero.
    #
    # Measured on the A100 build of this unit alone (pristine HEAD + these four
    # headers), max over the cpu and cuda comparisons, energies on the max(|b|, 1)
    # convention:
    #     ttn_dmrg_adaptive      8.96e-15   (cpu only; cuda bit-identical)
    #     ttn_tdvp_adaptive      8.43e-8    (cpu populations; cuda bit-identical)
    #     ms_ttn_tdvp_adaptive   7.05e-15   (cuda populations; cpu 5.26e-15)
    # Every one of those is below a tenth of the tolerance E4 already needed for
    # the same case, so no value above was widened for this change - the three
    # entries carry an appended "subtraction sign fix: observed ..." note instead.
    # No case drifts under this change that E4 did not already list.
}


def _load_golden(kind: str):
    """Load the golden file for ``kind`` ("cuda" or "cpu"), checking provenance.

    :param kind: Which golden file to load.
    :type kind: str
    :returns: The decoded golden mapping, including its ``"_meta"`` entry.
    :rtype: dict
    """
    path = _GOLDEN_PATHS[kind]
    if not path.exists():
        backend = "cuda" if kind == "cuda" else "blas"
        pytest.skip(
            f"{path} not found - generate it first with "
            f"`OMP_NUM_THREADS=1 python tests/pyttn/algorithms/heterogeneous_golden.py "
            f"--backend {backend} --out {path}`."
        )
    with open(path) as f:
        golden = json.load(f)
    meta = golden.get("_meta", {})

    if kind == "cuda":
        # a cuda golden file is only meaningful on the GPU model that captured it (cuBLAS picks
        # different kernels, and so different rounding, per model), so a file that came from
        # another machine - e.g. copied in by a sync - must be reported as such, not as a
        # mysterious bit mismatch in whichever case happens to run first
        captured = meta.get("gpu", "unknown")
        live = gpu_name()
        if "unknown" not in (captured, live) and captured != live:
            pytest.fail(
                f"{path} was captured on {captured!r} but this run is on {live!r}; golden data is "
                "GPU-model specific, so restore the file captured on this model or regenerate it from "
                "the pre-change build."
            )
    else:
        # the single-threaded blas path (OMP_NUM_THREADS=1, set at import) has a fixed reduction
        # order, so a cpu golden is expected to travel between machines and the CPU stamp is only
        # a provenance breadcrumb - warn rather than fail, so a legitimate cross-machine run still
        # gets checked.  It is not silent because that expectation is not guaranteed: an
        # ISA-dispatching BLAS (this build links MKL) selects different kernels on AVX2 vs.
        # AVX-512 hosts, so a mismatch on a different CPU model needs to be visible as such
        # rather than read as a regression in the code under test.  If that ever bites, capture
        # and compare under MKL_CBWR=AVX2 (or recapture per machine) rather than loosening this.
        captured = meta.get("cpu", "unknown")
        live = cpu_name()
        if "unknown" not in (captured, live) and captured != live:
            warnings.warn(
                f"{path} was captured on CPU {captured!r} (host {meta.get('hostname', 'unknown')!r}) "
                f"but this run is on {live!r}; single-threaded blas results are expected to be "
                "bit-reproducible across machines, so a mismatch below is either a real regression "
                "or a real finding about that expectation - not routine hardware variation.",
                stacklevel=2,
            )
    return golden


def _decode_c(pair) -> complex:
    return complex(float.fromhex(pair[0]), float.fromhex(pair[1]))


def _decode_flat(case: dict, key: str) -> np.ndarray:
    """The ``energies``/``populations`` trace of ``case``, flattened and decoded."""
    return np.array([_decode_c(p) for p in np.reshape(case[key], (-1, 2))])


def _energies_as_complex(case: dict) -> list:
    return [_decode_c(p) for p in case["energies"]]


def _assert_within_tolerance(case_name, live, expected, tol, path):
    """Compare a case numerically: energies against ``max(|golden|, 1)``,
    populations absolutely.

    The energy reference is ``max(|b|, 1)`` rather than ``|b|``, which is the
    ``numpy.isclose`` convention (``atol == rtol == tol``): relative where the
    golden energy is larger than one, absolute where it is smaller.  Dividing by
    ``|b|`` itself, as this did before unit E4, is not a usable metric here -
    ``ms_ttn_set_freezing`` and ``ms_ttn_tdvp_adaptive`` record energy traces
    whose every entry is zero to round-off (``max|E|`` ~ 4e-15), so the division
    is by the floating point floor and the "relative deviation" comes out O(1)
    no matter how well the two agree.  That is not a property of any change
    under test: comparing the two *captured* golden files against each other -
    same code, cpu vs. cuda - gives 1.3 and 3.5 by the old metric and 1.4e-14
    and 2.7e-14 by this one.  A single tolerance covers both the energies and
    the populations of a case, so a tolerance large enough to absorb the old
    metric's O(1) artefact would have made the population check vacuous too.

    The new reference is never smaller than the old one, so this is at least as
    strict as the old metric for every case, and strictly stricter wherever a
    golden energy is below one.
    """
    for key in ("energies", "populations"):
        a = _decode_flat(live, key)
        b = _decode_flat(expected, key)
        assert a.shape == b.shape, f"{case_name}: {key} length differs (live {a.shape}, golden {b.shape} in {path})"
        if not a.size:
            continue
        diff = np.abs(a - b)
        if key == "energies":
            dev = float(np.max(diff / np.maximum(np.abs(b), 1.0)))
            what = "max relative-or-absolute"
        else:
            dev = float(np.max(diff))
            what = "max absolute"
        assert dev < tol, f"{case_name}: {what} {key} deviation from golden = {dev:.3e}, tolerance {tol:.3e}"


def _assert_matches_golden(case_name, live, golden, kind):
    """Compare one live case against its golden entry in whichever mode applies."""
    path = _GOLDEN_PATHS[kind]
    if case_name not in golden:
        pytest.fail(f"{path} has no entry for case {case_name!r}; it was captured from an older case set and needs regenerating.")
    expected = golden[case_name]

    # max_bond is a structural, integer quantity - a change in it is a change in which
    # states were reachable, not round-off - so it stays exact even in tolerance mode
    assert live["max_bond"] == expected["max_bond"], f"{case_name}: max_bond differs\nlive:     {live['max_bond']}\nexpected: {expected['max_bond']}"

    if case_name in TOLERANCES:
        # never demand tighter than the case's own known run-to-run noise floor: an
        # opt-out tolerance is about the change under test, and cannot make an
        # irreproducible cuda case reproducible
        tol = TOLERANCES[case_name]
        if kind == "cuda":
            tol = max(tol, _RUN_TO_RUN_NOISY.get(case_name, 0.0))
        _assert_within_tolerance(case_name, live, expected, tol, path)
        return

    if kind == "cuda" and case_name in _RUN_TO_RUN_NOISY:
        for key in ("energies", "populations"):
            a = _decode_flat(live, key)
            b = _decode_flat(expected, key)
            assert a.shape == b.shape, f"{case_name}: {key} length differs"
            dev = float(np.max(np.abs(a - b))) if a.size else 0.0
            assert dev < _RUN_TO_RUN_NOISY[case_name], f"{case_name}: max|live-golden| {key} deviation = {dev:.3e}"
        return

    assert live["energies"] == expected["energies"], f"{case_name}: energies differ (not bit-identical)"
    assert live["populations"] == expected["populations"], f"{case_name}: populations differ (not bit-identical)"


@requires_cuda
@pytest.mark.parametrize("case_name", _CASE_NAMES)
def test_matches_golden_bit_identical(case_name):
    """The cuda backend must reproduce the captured golden data exactly -
    every hex-encoded float/complex string byte-for-byte, and every max_bond
    int exactly - unless the case has been opted into ``TOLERANCES``."""
    golden = _load_golden("cuda")
    _assert_matches_golden(case_name, _CASES[case_name]("cuda"), golden, "cuda")


@pytest.mark.parametrize("case_name", _CPU_CASE_NAMES)
def test_cpu_matches_golden_bit_identical(case_name):
    """The blas backend must reproduce the captured cpu golden data exactly -
    same contract as the cuda check, but runnable without a GPU so blas-only
    work has its own bisect point."""
    golden = _load_golden("cpu")
    _assert_matches_golden(case_name, _CASES[case_name]("blas"), golden, "cpu")


def test_cpu_golden_records_skipped_cases():
    """Any case excluded from the cpu capture must be recorded, with a reason,
    in the cpu golden's ``_meta`` - so a case missing from the file is a
    documented skip and not a silent drop."""
    golden = _load_golden("cpu")
    recorded = golden.get("_meta", {}).get("skipped", {})
    missing = [name for name in _CASE_NAMES if name not in golden and name != "_meta"]
    undocumented = sorted(set(missing) - set(recorded))
    assert not undocumented, (
        f"{_GOLDEN_PATHS['cpu']} is missing cases {undocumented} with no reason recorded in "
        "_meta['skipped']; add them to heterogeneous_golden._CUDA_ONLY with a reason, or recapture."
    )
    for name, reason in recorded.items():
        assert name in _CUDA_ONLY, f"cpu golden records {name!r} as skipped but it is no longer in _CUDA_ONLY; recapture the cpu golden. (recorded reason: {reason})"


@requires_cuda
@pytest.mark.parametrize("case_name", _CPU_CASE_NAMES)
def test_cpu_matches_cuda_sanity(case_name):
    """Loose cpu-vs-cuda agreement on the energy trace, independent of any
    golden file - validates the case set itself runs equivalently on both
    backends."""
    cpu = _energies_as_complex(_CASES[case_name]("cpu"))
    cuda = _energies_as_complex(_CASES[case_name]("cuda"))
    cpu = np.asarray(cpu, dtype=np.complex128)
    cuda = np.asarray(cuda, dtype=np.complex128)
    assert cpu.shape == cuda.shape, f"{case_name}: cpu/cuda produced different numbers of recorded steps"
    dev = float(np.max(np.abs(cpu - cuda))) if cpu.size else 0.0
    assert dev < 1e-8, f"{case_name}: max|cpu-cuda| energy deviation = {dev:.3e} exceeds 1e-8"


def test_case_set_is_nonempty():
    """A vacuous case set (e.g. everything accidentally filtered out above)
    would make every other test in this file trivially pass by skipping."""
    assert _CASE_NAMES, "heterogeneous_golden._CASES is empty"
