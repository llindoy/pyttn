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

"""Heterogeneous CPU/GPU dispatch for the cuda backend.

Every entry point of ``backend_algebra<cuda_backend>`` asks the residency
registry which side its operands live on and, when the answer is the host, runs
the same operation through ``backend_algebra<blas_backend>`` on the
allocations' host mirrors.  These tests drive that from both ends:

  * with no preference set anywhere the registry is quiet, every operation takes
    its device fast path, and the results are the reference;
  * with one operand marked host preferred the same operation runs on the host,
    which is checked BOTH by the numbers agreeing with the device reference and
    by the output allocation ending up host valid and device invalid - the
    latter is what distinguishes "ran on the host" from "the preference was
    ignored";
  * a preference on an unrelated allocation takes every operation off its fast
    path (host_state_count() is no longer zero, so choose() and the acquires do
    real work) without changing any answer.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from pyttn.linalg import available_backends

if "cuda" not in available_backends():
    pytest.skip("cuda backend not available", allow_module_level=True)

import pyttn.ttnpp as tp

cuda = tp.cuda
gpu = tp.cuda.linalg
cpu = tp.linalg
backend = tp.cuda.linalg.backend

if not hasattr(cuda, "residency_set_preference"):
    pytest.skip("residency python bindings not built", allow_module_level=True)

TOL = 1e-12


@pytest.fixture(autouse=True)
def _backend():
    backend.initialise()
    cuda.residency_reset_stats()
    yield
    backend.destroy()


def _mat(a):
    """A cuda matrix holding a copy of the numpy array a."""
    a = np.ascontiguousarray(a)
    if np.iscomplexobj(a):
        return gpu.matrix_complex(a)
    return gpu.matrix_real(a)


def _np(t):
    """The contents of a cuda matrix, as a numpy array."""
    if t.complex_dtype():
        return np.array(cpu.matrix_complex(t), copy=True)
    return np.array(cpu.matrix_real(t), copy=True)


class preference:
    """Scoped residency preference, so a test cannot leak one into the next."""

    def __init__(self, tensor, pref):
        self._t = tensor
        self._p = pref

    def __enter__(self):
        cuda.residency_set_preference(self._t, self._p)
        return self._t

    def __exit__(self, *exc):
        cuda.residency_set_preference(self._t, "none")
        return False


def _rng(seed=20260902):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# the registry itself
# ---------------------------------------------------------------------------


def test_registry_is_quiet_with_no_preferences():
    base = cuda.residency_host_state_count()
    a = _mat(_rng().random((8, 8)))
    assert cuda.residency_size() >= 1
    # a freshly filled tensor is device only: no preference, no host copy, so it
    # adds nothing to the count that every backend call short circuits on
    assert cuda.residency_host_state_count() == base
    assert cuda.residency_get_preference(a) == "none"
    assert cuda.residency_is_device_valid(a)
    assert not cuda.residency_is_host_valid(a)


def test_preference_roundtrip_and_counting():
    a = _mat(_rng().random((8, 8)))
    base = cuda.residency_host_state_count()
    assert cuda.residency_get_preference(a) == "none"
    cuda.residency_set_preference(a, "host")
    assert cuda.residency_get_preference(a) == "host"
    assert cuda.residency_host_state_count() == base + 1
    cuda.residency_set_preference(a, "device")
    assert cuda.residency_get_preference(a) == "device"
    assert cuda.residency_host_state_count() == base + 1
    cuda.residency_set_preference(a, "none")
    assert cuda.residency_get_preference(a) == "none"
    assert cuda.residency_host_state_count() == base


def test_invalid_preference_rejected():
    a = _mat(_rng().random((4, 4)))
    with pytest.raises(Exception):
        cuda.residency_set_preference(a, "somewhere_else")


def test_poison_toggle():
    was = cuda.residency_poison_enabled()
    cuda.residency_poison(not was)
    assert cuda.residency_poison_enabled() == (not was)
    cuda.residency_poison(was)
    assert cuda.residency_poison_enabled() == was


# ---------------------------------------------------------------------------
# per operation: device reference vs host dispatch
# ---------------------------------------------------------------------------


def _matmul(an, bn):
    A, B = _mat(an), _mat(bn)
    return _np(A @ B)


def _matmul_host(an, bn):
    A, B = _mat(an), _mat(bn)
    with preference(A, "host"):
        C = A @ B
        # the host path leaves the RESULT host valid and the device copy stale;
        # that is what says the operation really moved rather than the
        # preference being ignored
        assert cuda.residency_is_host_valid(C)
        assert not cuda.residency_is_device_valid(C)
        return _np(C)


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_gemm_host_matches_device(dtype):
    r = _rng()
    an = r.random((16, 24))
    bn = r.random((24, 12))
    if dtype == "complex":
        an = an + 1.0j * r.random((16, 24))
        bn = bn + 1.0j * r.random((24, 12))
    ref = _matmul(an, bn)
    got = _matmul_host(an, bn)
    assert np.max(np.abs(ref - got)) < TOL
    # and both agree with numpy, so neither side is quietly wrong
    assert np.max(np.abs(ref - an @ bn)) < 1e-10


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_transpose_host_matches_device(dtype):
    r = _rng(7)
    an = r.random((13, 9))
    if dtype == "complex":
        an = an + 1.0j * r.random((13, 9))

    ref = _np(_mat(an).transpose())

    A = _mat(an)
    with preference(A, "host"):
        # numbers only: which backend entry point a transpose expression lands
        # on depends on the expression machinery, so the "did it really run on
        # the host" assertion is made where it is unambiguous, on gemm and on
        # copy_matrix_subblock below
        got = _np(A.transpose())

    assert np.array_equal(ref, got)
    assert np.array_equal(ref, an.T)


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_copy_host_matches_device(dtype):
    r = _rng(11)
    an = r.random((10, 10))
    if dtype == "complex":
        an = an + 1.0j * r.random((10, 10))

    A = _mat(an)
    ref = _np(gpu.matrix_complex(A) if A.complex_dtype() else gpu.matrix_real(A))

    B = _mat(an)
    with preference(B, "host"):
        C = gpu.matrix_complex(B) if B.complex_dtype() else gpu.matrix_real(B)
        got = _np(C)

    assert np.array_equal(ref, got)
    assert np.array_equal(ref, an)


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_copy_matrix_subblock_host_matches_device(dtype):
    r = _rng(13)
    full = r.random((12, 12))
    block = r.random((5, 4))
    if dtype == "complex":
        full = full + 1.0j * r.random((12, 12))
        block = block + 1.0j * r.random((5, 4))

    A = _mat(full)
    A.set_subblock(block)
    ref = _np(A)

    B = _mat(full)
    with preference(B, "host"):
        B.set_subblock(block)
        # tensor_details::set_subblock calls copy_matrix_subblock directly, so
        # the destination must have come back host valid and device stale
        assert cuda.residency_is_host_valid(B)
        assert not cuda.residency_is_device_valid(B)
        got = _np(B)

    assert np.array_equal(ref, got)
    # the strided write must leave everything outside the block alone
    expect = full.copy()
    expect[:5, :4] = block
    assert np.array_equal(ref, expect)


# ---------------------------------------------------------------------------
# the slow path must not change any answer
# ---------------------------------------------------------------------------


def test_unrelated_preference_leaves_device_results_identical():
    """A preference somewhere else takes the whole run off its fast path.

    host_state_count() stops being zero, so every choose() and every acquire in
    the library does real work instead of returning after one atomic load.  None
    of that may change a bit of an operation whose own operands are device
    resident.
    """
    r = _rng(17)
    an = r.random((20, 20))
    bn = r.random((20, 20))

    ref = _matmul(an, bn)

    spectator = _mat(r.random((4, 4)))
    base = cuda.residency_host_state_count()
    with preference(spectator, "host"):
        assert cuda.residency_host_state_count() == base + 1
        got = _matmul(an, bn)

    assert np.array_equal(ref, got)


def test_device_preference_pins_to_the_device():
    """An explicit device preference must keep the operation on the device."""
    r = _rng(19)
    an = r.random((9, 9))
    bn = r.random((9, 9))

    A, B = _mat(an), _mat(bn)
    with preference(A, "device"):
        C = A @ B
        assert cuda.residency_is_device_valid(C)
        assert not cuda.residency_is_host_valid(C)
        got = _np(C)

    assert np.max(np.abs(got - _matmul(an, bn))) < TOL


def test_host_dispatch_is_reversible():
    """A host dispatched result is usable as a device operand again."""
    r = _rng(23)
    an = r.random((8, 8))
    bn = r.random((8, 8))

    A, B = _mat(an), _mat(bn)
    with preference(A, "host"):
        C = A @ B
    # C came back from the host; with no preference left, the next product runs
    # on the device and has to page C back in
    D = C @ B
    got = _np(D)
    assert np.max(np.abs(got - (an @ bn) @ bn)) < 1e-10


def test_transfers_are_accounted():
    r = _rng(29)
    an = r.random((32, 32))
    bn = r.random((32, 32))
    A, B = _mat(an), _mat(bn)
    cuda.residency_reset_stats()
    before = cuda.residency_stats()
    with preference(A, "host"):
        _np(A @ B)
    after = cuda.residency_stats()
    # running on the host has to have paged the operands across at least once
    assert after["bytes_d2h"] > before["bytes_d2h"]
    assert after["n_syncs"] > before["n_syncs"]


# ---------------------------------------------------------------------------
# whole algorithm, off the fast path
# ---------------------------------------------------------------------------


def test_dmrg_unchanged_off_the_fast_path():
    """A full DMRG sweep must be bit-identical with the registry active.

    This is the wide check: it drives the residency resolution of every backend
    entry point the algorithm touches (gemm, gemv, the expression trees, the
    decompositions, the strided copies) with host_state_count() nonzero, so none
    of them can take a short circuit, and compares against the same run made
    with the registry quiet.
    """
    from pyttn import (
        SOP,
        dmrg,
        matrix_element,
        ntreeBuilder,
        sOP,
        sop_operator,
        system_modes,
        tls_mode,
        ttn,
    )

    n = 8
    dims = [2] * n

    def energy():
        sysinf = system_modes(n)
        for i in range(n):
            sysinf[i] = tls_mode()
        H = SOP(n)
        for i in range(n):
            H += -1.0 * sOP("sx", i)
        for i in range(n - 1):
            H += -1.0 * sOP("sz", i) * sOP("sz", i + 1)
        topo = ntreeBuilder.mps_tree(dims, 8)
        A = ttn(topo, dtype=np.complex128, backend="cuda")
        # seeded, so the two runs start from the same state rather than from two
        # different draws of the device generator
        A.set_seed(3)
        A.random()
        mel = matrix_element(A, nbuffers=1)
        h = sop_operator(H, A, sysinf)
        sweep = dmrg(A, h, krylov_dim=8)
        for _ in range(8):
            sweep(A, h)
        return complex(mel(h, A))

    ref = energy()

    spectator = _mat(_rng(31).random((4, 4)))
    base = cuda.residency_host_state_count()
    with preference(spectator, "host"):
        assert cuda.residency_host_state_count() == base + 1
        got = energy()

    assert ref == got


# ---------------------------------------------------------------------------
# regimes that were broken on the device before P1's review pass
#
# Each of these entry points had a defect that survived because nothing in the
# library reaches it: no expression produces a transpose with beta != 0, the
# rank 3 permutation path that would call batched_transpose does not compile,
# nothing calls trace at all, and the csr COO constructor's transfer was never
# read back.  They are driven here through the linalg_* hooks on the cuda
# submodule, against a numpy oracle AND across the two sides of the dispatch,
# so the fixed behaviour is pinned.
# ---------------------------------------------------------------------------


def _vec(a):
    a = np.ascontiguousarray(a)
    if np.iscomplexobj(a):
        return gpu.vector_complex(a)
    return gpu.vector_real(a)


def _npv(t):
    if t.complex_dtype():
        return np.array(cpu.vector_complex(t), copy=True)
    return np.array(cpu.vector_real(t), copy=True)


def _ten3(a):
    a = np.ascontiguousarray(a)
    if np.iscomplexobj(a):
        return gpu.tensor_3_complex(a)
    return gpu.tensor_3_real(a)


def _np3(t):
    if t.complex_dtype():
        return np.array(cpu.tensor_3_complex(t), copy=True)
    return np.array(cpu.tensor_3_real(t), copy=True)


def _suffix(dtype):
    return "_complex" if dtype == "complex" else "_real"


def _cplx(r, shape, dtype):
    a = r.random(shape)
    if dtype == "complex":
        a = a + 1.0j * r.random(shape)
    return a


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("beta", [0.0, 1.0, -0.5])
def test_transpose_beta_matches_blas_semantics(dtype, beta):
    """out = alpha*in^T + beta*OUT, not beta*IN.

    The geam call used to pass `in` as its beta operand, so a nonzero beta added
    a scaled copy of the INPUT rather than accumulating into the output.
    """
    hook = getattr(cuda, "linalg_transpose" + _suffix(dtype))
    r = _rng(101)
    a = _cplx(r, (6, 9), dtype)
    c0 = _cplx(r, (9, 6), dtype)
    alpha = 1.5 if dtype == "real" else (1.5 - 0.25j)
    b = beta if dtype == "real" else complex(beta)

    expect = alpha * a.T + b * c0

    A, C = _mat(a), _mat(c0)
    hook(A, C, False, alpha, b)
    dev = _np(C)
    assert np.max(np.abs(dev - expect)) < 1e-12

    A2, C2 = _mat(a), _mat(c0)
    with preference(C2, "host"):
        hook(A2, C2, False, alpha, b)
        assert cuda.residency_is_host_valid(C2)
        assert not cuda.residency_is_device_valid(C2)
        host = _np(C2)
    assert np.max(np.abs(host - dev)) < TOL


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_transpose_conjugate(dtype):
    hook = getattr(cuda, "linalg_transpose" + _suffix(dtype))
    r = _rng(103)
    a = _cplx(r, (5, 7), dtype)
    one = 1.0 if dtype == "real" else complex(1.0)
    zero = 0.0 if dtype == "real" else complex(0.0)

    A, C = _mat(a), _mat(np.zeros((7, 5), dtype=a.dtype))
    hook(A, C, True, one, zero)
    dev = _np(C)
    assert np.max(np.abs(dev - a.conj().T)) < 1e-12

    A2, C2 = _mat(a), _mat(np.zeros((7, 5), dtype=a.dtype))
    with preference(C2, "host"):
        hook(A2, C2, True, one, zero)
        host = _np(C2)
    assert np.max(np.abs(host - dev)) < TOL


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("beta", [0.0, 0.75])
def test_batched_transpose_uses_each_batch(dtype, beta):
    """Every batch must transpose ITS OWN block.

    The geam loop used to pass `in` rather than `in + bskip` as the transposed
    operand, so every batch transposed block 0.  The blocks here are all
    different, so that failure mode cannot pass.
    """
    hook = getattr(cuda, "linalg_batched_transpose" + _suffix(dtype))
    r = _rng(107)
    nb, m, n = 4, 3, 5
    a = _cplx(r, (nb, m, n), dtype)
    c0 = _cplx(r, (nb, n, m), dtype)
    alpha = 2.0 if dtype == "real" else (2.0 + 0.5j)
    b = beta if dtype == "real" else complex(beta)

    expect = np.stack([alpha * a[i].T + b * c0[i] for i in range(nb)])

    A, C = _ten3(a), _ten3(c0)
    hook(A, C, False, alpha, b)
    dev = _np3(C)
    assert np.max(np.abs(dev - expect)) < 1e-12
    # and the blocks really are distinct, so "every batch transposed block 0"
    # would have been caught
    assert np.max(np.abs(dev[1] - dev[0])) > 1e-3

    A2, C2 = _ten3(a), _ten3(c0)
    with preference(C2, "host"):
        hook(A2, C2, False, alpha, b)
        assert cuda.residency_is_host_valid(C2)
        host = _np3(C2)
    assert np.max(np.abs(host - dev)) < TOL


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("incx", [1, 3])
def test_trace_matches_blas_stride_convention(dtype, incx):
    """trace sums x[i*incx], as eblas_kernels::trace does.

    The kernel used to index x[i*incx + i], and used a bare atomicAdd, so it did
    not even compile for a complex value type.
    """
    hook = getattr(cuda, "linalg_trace" + _suffix(dtype))
    r = _rng(109)
    x = _cplx(r, (24,), dtype)
    n = len(x) // incx
    expect = x[: n * incx : incx].sum()

    X = _vec(x)
    dev = hook(X, incx)
    assert abs(dev - expect) < 1e-12

    X2 = _vec(x)
    with preference(X2, "host"):
        host = hook(X2, incx)
    assert abs(host - dev) < TOL


def test_subtraction_assign_real_to_complex_subtracts():
    """It used to launch the ADDITION kernel, so it computed dest += src."""
    add = cuda.linalg_addition_assign_real_to_complex_complex
    sub = cuda.linalg_subtraction_assign_real_to_complex_complex
    r = _rng(113)
    src = r.random(17)
    dest0 = r.random(17) + 1.0j * r.random(17)

    D = _vec(dest0)
    S = gpu.vector_real(np.ascontiguousarray(src))
    sub(S, D)
    dev = _npv(D)
    assert np.max(np.abs(dev - (dest0 - src))) < 1e-12
    # and it is genuinely different from the addition it used to perform
    assert np.max(np.abs(dev - (dest0 + src))) > 1e-3

    D2 = _vec(dest0)
    S2 = gpu.vector_real(np.ascontiguousarray(src))
    with preference(D2, "host"):
        sub(S2, D2)
        assert cuda.residency_is_host_valid(D2)
        assert not cuda.residency_is_device_valid(D2)
        host = _npv(D2)
    assert np.max(np.abs(host - dev)) < TOL

    # the addition path is unchanged
    D3 = _vec(dest0)
    S3 = gpu.vector_real(np.ascontiguousarray(src))
    add(S3, D3)
    assert np.max(np.abs(_npv(D3) - (dest0 + src))) < 1e-12


def _dense_from_coo(coo, nrows, ncols, dtype):
    a = np.zeros((nrows, ncols), dtype=dtype)
    for (i, j, v) in coo:
        a[i, j] += v
    return a


def _coo(r, nrows, ncols, nnz, dtype):
    """A row sorted coo list, which is what the csr constructor expects."""
    cells = sorted({(int(r.integers(nrows)), int(r.integers(ncols))) for _ in range(nnz)})
    out = []
    for (i, j) in cells:
        v = float(r.random())
        if dtype == "complex":
            v = complex(v, float(r.random()))
        out.append((i, j, v))
    return out


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_transfer_coo_tuple_to_csr_fills_the_device_buffers(dtype):
    """The COO constructor's two H2D copies had (dst, src) the wrong way round.

    Under cudaMemcpyHostToDevice that copied the freshly allocated (garbage)
    device buffers over the host staging arrays and left the matrix holding
    whatever the pool had handed out, so a cuda csr built from COO never had the
    caller's values in it at all.
    """
    suffix = _suffix(dtype)
    gpu_csr = getattr(gpu, "csr_matrix" + suffix)
    cpu_csr = getattr(cpu, "csr_matrix" + suffix)
    r = _rng(127)
    nrows, ncols = 7, 9
    coo = _coo(r, nrows, ncols, 20, dtype)

    ref = cpu_csr(coo, nrows, ncols)
    dev = gpu_csr(coo, nrows, ncols)
    # round trip the device matrix back to the host and compare against the
    # matrix the blas backend builds from the same tuples
    assert str(cpu_csr(dev)) == str(ref)


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("op", ["n", "t"])
def test_csrmv_all_operators(dtype, op):
    """csrmv for a transposed csr matrix.

    backend_algebra<blas_backend>::csrmv used to assert on op_t / op_h, so the
    transposed product had no host implementation and could not be dispatched;
    it now scatters over the stored elements instead of gathering over the rows.
    """
    suffix = _suffix(dtype)
    hook = getattr(cuda, "linalg_csrmv" + suffix)
    gpu_csr = getattr(gpu, "csr_matrix" + suffix)
    r = _rng(131)
    nrows, ncols = 6, 8
    npdtype = np.complex128 if dtype == "complex" else np.float64
    coo = _coo(r, nrows, ncols, 22, dtype)
    dense = _dense_from_coo(coo, nrows, ncols, npdtype)

    xlen = nrows if op == "t" else ncols
    ylen = ncols if op == "t" else nrows
    x = _cplx(r, (xlen,), dtype).astype(npdtype)
    y0 = _cplx(r, (ylen,), dtype).astype(npdtype)
    alpha = 1.25 if dtype == "real" else (1.25 - 0.5j)
    beta = -0.75 if dtype == "real" else complex(-0.75)

    opmat = dense.T if op == "t" else dense
    expect = alpha * (opmat @ x) + beta * y0

    A = gpu_csr(coo, nrows, ncols)
    X, Y = _vec(x), _vec(y0)
    hook(A, X, Y, op, alpha, beta)
    dev = _npv(Y)
    assert np.max(np.abs(dev - expect)) < 1e-11

    A2 = gpu_csr(coo, nrows, ncols)
    X2, Y2 = _vec(x), _vec(y0)
    with preference(Y2, "host"):
        hook(A2, X2, Y2, op, alpha, beta)
        assert cuda.residency_is_host_valid(Y2)
        host = _npv(Y2)
    assert np.max(np.abs(host - dev)) < 1e-12


@pytest.mark.parametrize("dtype", ["real", "complex"])
def test_same_backend_copy_follows_the_placement(dtype):
    """A device-to-device copy must not drag its operands back to the device.

    It carries no arithmetic, so where it runs looks like it cannot matter.  It
    does: a copy issued on the device leaves BOTH allocations device-only, and
    choose()'s "wherever the most operand bytes already are" rule then sends
    every later operation on them to the device too.  A placement therefore
    stops propagating at the first copy - which is how a run that asked for a
    host placement ended up alternating between the two backends for the same
    buffers, and with it the same recurrence (see
    tests/pyttn/algorithms/test_heterogeneous_residency_cpp.py
    ::test_shift_invert_all_host_matches_pure_device).

    So: a copy between two host-placed allocations stays on the host, copies the
    right bytes, and leaves the destination host valid and device invalid.
    """
    hook = getattr(cuda, "linalg_assign_tensor" + _suffix(dtype))
    r = _rng(211)
    a = _cplx(r, (48, 48), dtype)
    z = np.zeros_like(a)

    # device placement: unchanged, the copy runs on the device
    A, B = _mat(a), _mat(z)
    hook(A, B)
    assert np.max(np.abs(_np(B) - a)) == 0.0
    assert cuda.residency_is_device_valid(B)

    # host placement: the copy follows it
    A2, B2 = _mat(a), _mat(z)
    with preference(A2, "host"), preference(B2, "host"):
        # A2's contents start on the device, so the copy has to page them in
        hook(A2, B2)
        assert cuda.residency_is_host_valid(B2), "a host placed copy left the destination host invalid"
        assert not cuda.residency_is_device_valid(B2), "a host placed copy ran on the device anyway"
        assert cuda.residency_is_host_valid(A2), "a host placed copy left the source host invalid"
        host = _np(B2)
    assert np.max(np.abs(host - a)) == 0.0, "a host placed copy did not copy the right bytes"


@pytest.mark.parametrize("dtype", ["real", "complex"])
@pytest.mark.parametrize("econ", [0, 1])
def test_gesvdj_host_returns_v_not_vh(dtype, econ):
    """gesvdj returns V; LAPACK's gesvd returns V^H.

    The host path has to conjugate transpose the factor LAPACK gives it.  U and
    V are only defined up to a per-vector phase, so the two sides are compared
    through the singular values (which are unique) and through the magnitudes of
    the factors (which are phase invariant) - a missing transpose in a
    non-symmetric problem changes those.
    """
    suffix = _suffix(dtype)
    hook = getattr(cuda, "linalg_gesvdj" + suffix)
    svec = gpu.vector_real
    r = _rng(137)
    k = 6
    a = _cplx(r, (k, k), dtype)
    ref_s = np.linalg.svd(a, compute_uv=False)

    def run(pref):
        A = _mat(a)
        S = svec(np.zeros(k))
        U = _mat(np.zeros((k, k), dtype=a.dtype))
        V = _mat(np.zeros((k, k), dtype=a.dtype))
        if pref is None:
            hook(A, S, U, V, econ, True)
        else:
            with preference(V, pref):
                hook(A, S, U, V, econ, True)
        return np.array(cpu.vector_real(S), copy=True), _np(U), _np(V)

    sd, ud, vd = run(None)
    # singular values are invariant under the transpose that the row major /
    # column major difference amounts to, so numpy is a direct oracle
    assert np.max(np.abs(np.sort(sd)[::-1] - ref_s)) < 1e-10

    sh, uh, vh = run("host")
    assert np.max(np.abs(sh - sd)) < 1e-10
    assert np.max(np.abs(np.abs(uh) - np.abs(ud))) < 1e-9
    assert np.max(np.abs(np.abs(vh) - np.abs(vd))) < 1e-9


def test_gesvdj_values_only():
    hook = cuda.linalg_gesvdj_real
    r = _rng(139)
    k = 5
    a = r.random((k, k))
    ref_s = np.linalg.svd(a, compute_uv=False)

    def run(pref):
        A = _mat(a)
        S = gpu.vector_real(np.zeros(k))
        U = _mat(np.zeros((k, k)))
        V = _mat(np.zeros((k, k)))
        if pref is None:
            hook(A, S, U, V, 1, False)
        else:
            with preference(S, pref):
                hook(A, S, U, V, 1, False)
        return np.array(cpu.vector_real(S), copy=True)

    sd = run(None)
    assert np.max(np.abs(np.sort(sd)[::-1] - ref_s)) < 1e-10
    sh = run("host")
    assert np.max(np.abs(sh - sd)) < 1e-10
