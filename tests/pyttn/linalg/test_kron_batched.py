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

"""Tests for the Phase G2 batching primitives, through ``pyttn._kron_selftest``.

Two things are checked, both against the code they are meant to replace rather than
against an independent formula:

* ``linalg::gemm_ptr_batch`` (ttnpp/linalg/backends/gemm_ptr_batch.hpp / .cuh), the
  pointer array batched gemm, against a loop of plain ``gemm`` calls over the same
  operands;
* ``kronecker_product_operator_mel::kron_prod_batched``
  (ttnpp/ttns_lib/core/kronecker_product_operator_helper.hpp), the batched Kronecker
  product over a chunk of one pattern group's terms, against the per term
  ``kron_prod`` chain, member by member.

On the blas backend both must be BIT IDENTICAL.  A batch element is an independent
gemm and the serial blas path issues literally the same calls, so a difference in
the last bit is a wrong pointer, a wrong leading dimension or a wrong ping pong
step - not floating point noise.  On cuda the batched kernels may legitimately
differ from the single gemm ones, so there the same checks are made to 1e-14
relative.

Like test_dyntensor.py, this whole module is skipped unless pyttn was built with
PYTTN_BUILD_SELFTEST=1.
"""

import pytest

_kron_selftest = pytest.importorskip(
    "pyttn._kron_selftest",
    reason="pyttn was built without PYTTN_BUILD_SELFTEST=1 (opt-in selftest module not built)",
)

_CUDA_BUILT = bool(getattr(_kron_selftest, "cuda_built", False))


def _cuda_device_available() -> bool:
    if not _CUDA_BUILT:
        return False
    try:
        return bool(_kron_selftest.cuda_device_available())
    except Exception:
        return False


_CUDA_RUNNABLE = _cuda_device_available()

BACKENDS = ["blas"] + (["cuda"] if _CUDA_RUNNABLE else [])
DTYPES = ["float64", "complex128"]

# the per node batch size the calibration settled on for the GPU (plan section G4);
# the chunk sizes below are 1, B and a non-multiple of B relative to it
B = 32


def _assert_matches(result, backend, what):
    """Bit identity on blas, 1e-14 relative on cuda."""
    assert result["nelements"] > 0, f"{what}: nothing was compared"
    if backend == "blas":
        assert result["bit_identical"], (
            f"{what}: the batched result is not bit-identical to the reference "
            f"(max_diff {result['max_diff']:.3e})"
        )
    else:
        tol = 1e-14 * max(result["scale"], 1.0)
        assert result["max_diff"] <= tol, (
            f"{what}: max_diff {result['max_diff']:.3e} exceeds {tol:.3e}"
        )


###############################################################################
#  gemm_ptr_batch against a loop of gemm calls
###############################################################################


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "m,n,k",
    [
        (4, 4, 4),
        (7, 3, 5),
        (1, 6, 6),  # degenerate m: the row shapes the cuda gemm dispatch folds
        (6, 1, 6),  # degenerate n
        (6, 6, 1),  # degenerate contracted extent
        (1, 1, 16),  # the inner product shape a hrank-1 root produces
    ],
)
@pytest.mark.parametrize("count", [1, 2, B, 3 * B + 5])
def test_gemm_ptr_batch_matches_gemm_loop(backend, dtype, m, n, k, count):
    r = _kron_selftest.gemm_ptr_batch_check(
        m=m, n=n, k=k, count=count, dtype=dtype, backend=backend
    )
    _assert_matches(r, backend, f"gemm_ptr_batch({m},{n},{k}) x {count}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("opa", ["N", "T", "C"])
@pytest.mark.parametrize("opb", ["N", "T", "C"])
def test_gemm_ptr_batch_transforms(backend, opa, opb):
    """Every transform pair, not just the (N, N) the Kronecker product uses."""
    r = _kron_selftest.gemm_ptr_batch_check(
        m=5, n=4, k=3, count=B, dtype="complex128", backend=backend, opa=opa, opb=opb
    )
    _assert_matches(r, backend, f"gemm_ptr_batch op({opa},{opb})")


@pytest.mark.parametrize("backend", BACKENDS)
def test_gemm_ptr_batch_empty_is_a_noop(backend):
    r = _kron_selftest.gemm_ptr_batch_check(
        m=4, n=4, k=4, count=0, dtype="float64", backend=backend
    )
    # a batch of none must leave the (identical) result stacks untouched
    assert r["bit_identical"]


###############################################################################
#  kron_prod_batched against the per term kron_prod chain
###############################################################################

# [d0, ..., d_{n-1}, hrank] of the node the Kronecker product is applied to.
SHAPES = {
    # a plain branch node: every mode position is interior in at least one sense
    "branch": [3, 4, 2, 5],
    # hrank 1: contracting the LAST mode gives npost == 1, the root shape the
    # G-dot work found cuBLAS handles worst
    "root": [3, 4, 2, 1],
    # two modes only, so mode 0 is first and mode 1 is last
    "small": [4, 3, 2],
}


def _members(nmembers, npattern, ncri=3):
    """`nmembers` members, each naming a different operator at every pattern mode."""
    return [[(m + k) % ncri for k in range(npattern)] for m in range(nmembers)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape,pattern",
    [
        (SHAPES["branch"], [0]),  # depth 1, first mode  (npre == 1)
        (SHAPES["branch"], [1]),  # depth 1, middle mode
        (SHAPES["branch"], [2]),  # depth 1, last mode
        (SHAPES["branch"], [0, 2]),  # depth 2, non adjacent
        (SHAPES["branch"], [1, 2]),  # depth 2, adjacent
        (SHAPES["branch"], [0, 1, 2]),  # depth 3, every mode
        (SHAPES["root"], [2]),  # npost == 1 (hrank 1, last mode)
        (SHAPES["root"], [0, 2]),
        (SHAPES["small"], [0]),  # npre == 1
        (SHAPES["small"], [1]),
        (SHAPES["small"], [0, 1]),
    ],
)
@pytest.mark.parametrize("nmembers", [1, 2, B, 2 * B + 7])
def test_kron_prod_batched_matches_per_term(backend, dtype, shape, pattern, nmembers):
    # min_batch=1 forces the BATCHED route at every chunk size, which is the one
    # being checked here; the library's own default (4) is covered below.
    r = _kron_selftest.kron_prod_batched_check(
        pattern=pattern,
        members=_members(nmembers, len(pattern)),
        shape=shape,
        dtype=dtype,
        backend=backend,
        min_batch=1,
    )
    _assert_matches(r, backend, f"kron_prod_batched {shape} {pattern} x {nmembers}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nmembers", [1, 2, 3, 4, 5])
def test_kron_prod_batched_small_chunk_route(backend, nmembers):
    """At the library default a small chunk takes the per term route; it must
    still land its results in the same stack, in the same slots, unchanged."""
    pattern = [0, 1, 2]
    r = _kron_selftest.kron_prod_batched_check(
        pattern=pattern,
        members=_members(nmembers, len(pattern)),
        shape=SHAPES["branch"],
        backend=backend,
        min_batch=4,
    )
    _assert_matches(r, backend, f"kron_prod_batched min_batch=4 x {nmembers}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("begin,end", [(0, 5), (5, 12), (11, 40), (39, 40)])
def test_kron_prod_batched_member_subranges(backend, begin, end):
    """A chunk is a RANGE of a group's members, not always the whole group."""
    pattern = [0, 2]
    members = _members(40, len(pattern))
    r = _kron_selftest.kron_prod_batched_check(
        pattern=pattern,
        members=members,
        shape=SHAPES["branch"],
        backend=backend,
        begin=begin,
        end=end,
    )
    assert r["nelements"] == (end - begin) * 3 * 4 * 2 * 5
    _assert_matches(r, backend, f"kron_prod_batched members [{begin},{end})")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nmembers", [1, 2, B, B + 3])
def test_kron_prod_batched_shared_operator_fast_path(backend, nmembers):
    """Every member naming the SAME operator at every mode takes the strided route."""
    pattern = [0, 1, 2]
    members = [[1, 0, 2] for _ in range(nmembers)]
    r = _kron_selftest.kron_prod_batched_check(
        pattern=pattern,
        members=members,
        shape=SHAPES["branch"],
        backend=backend,
    )
    _assert_matches(r, backend, f"kron_prod_batched shared cri x {nmembers}")


@pytest.mark.parametrize("backend", BACKENDS)
def test_kron_prod_batched_partially_shared_operator(backend):
    """Shared at one mode, not at another: the two routes inside one call."""
    pattern = [0, 1, 2]
    members = [[0, m % 3, 1] for m in range(B + 5)]
    r = _kron_selftest.kron_prod_batched_check(
        pattern=pattern, members=members, shape=SHAPES["branch"], backend=backend
    )
    _assert_matches(r, backend, "kron_prod_batched partially shared cri")


@pytest.mark.parametrize("backend", BACKENDS)
def test_kron_prod_batched_refuses_the_empty_pattern(backend):
    """The identity sub-terms are not grouped, so an empty pattern is a caller bug."""
    with pytest.raises(Exception):
        _kron_selftest.kron_prod_batched_check(
            pattern=[], members=[[], []], shape=SHAPES["branch"], backend=backend
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nmembers", [1, 2, 3, 4])
def test_kron_prod_batched_does_not_slow_down_small_chunks(backend, nmembers, capsys):
    """A node whose sum over terms has one to three members must not be made
    slower by the batching machinery.

    Reported, not gated tightly: wall clock on a shared machine is noisy, so the
    assertion is a loose ceiling and the ratio itself is printed for unit G4 to
    set ``min_batch`` from.
    """
    pattern = [0, 1, 2]
    r = _kron_selftest.kron_prod_batched_timing(
        pattern=pattern,
        members=_members(nmembers, len(pattern)),
        shape=SHAPES["branch"],
        backend=backend,
        min_batch=4,
        repeats=500,
    )
    with capsys.disabled():
        print(
            f"\n  timing {backend} |chunk|={nmembers}: per_term "
            f"{r['per_term_seconds'] * 1e6:.2f} us, batched "
            f"{r['batched_seconds'] * 1e6:.2f} us, ratio {r['ratio']:.3f}"
        )
    assert r["ratio"] <= 1.5, (
        f"the batched path is {r['ratio']:.2f}x the per term path at |chunk|={nmembers}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_kron_prod_batched_empty_chunk_is_a_noop(backend):
    r = _kron_selftest.kron_prod_batched_check(
        pattern=[0, 1],
        members=_members(4, 2),
        shape=SHAPES["branch"],
        backend=backend,
        begin=2,
        end=2,
    )
    assert r["nelements"] == 0
