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

from pyttn.ttnpp import (
    combine as _combine_blas,
    compress_ttno as _compress_ttno_blas,
    ttno_compress_report,
    to_dense_ttno as _to_dense_ttno_blas,
    to_sparse_ttno as _to_sparse_ttno_blas,
    ms_combine as _ms_combine_blas,
    to_dense_msttno as _to_dense_msttno_blas,
    to_sparse_msttno as _to_sparse_msttno_blas,
    ms_ttn_to_sop,
    ms_ttn_to_sop_report,
    ttn_to_sop,
    ttn_to_sop_options_complex,
    ttn_to_sop_report,
)

# and attempt to import the cuda backend
try:
    from pyttn.ttnpp.cuda import combine as _combine_cuda
    from pyttn.ttnpp.cuda import to_dense_ttno as _to_dense_ttno_cuda
    from pyttn.ttnpp.cuda import to_sparse_ttno as _to_sparse_ttno_cuda
    from pyttn.ttnpp.cuda import ms_combine as _ms_combine_cuda
    from pyttn.ttnpp.cuda import to_dense_msttno as _to_dense_msttno_cuda
    from pyttn.ttnpp.cuda import to_sparse_msttno as _to_sparse_msttno_cuda

    _cuda_import = True
except ImportError:
    _cuda_import = False

try:
    from pyttn.ttnpp import ttn_to_sop_options_real

    _real_import = True
except ImportError:
    _real_import = False

__all__ = [
    "ttn_to_sop",
    "ttn_to_sop_options",
    "ttn_to_sop_report",
    "combine",
    "to_dense_ttno",
    "to_sparse_ttno",
    "ms_combine",
    "to_dense_msttno",
    "to_sparse_msttno",
    "ms_ttn_to_sop",
    "ms_ttn_to_sop_report",
    "compress_ttno",
    "ttno_compress_report",
]

# ttn_to_sop/ms_ttn_to_sop are already dtype-overloaded at the pybind11 level
# (multiple m.def(...) calls with the same name merge into one Python overload
# set - the raw C++ types of the arguments select the right one), so no
# dtype-dispatch wrapper is needed for them. ttn_to_sop_options is the one piece
# that genuinely differs per dtype (a plain options struct has no argument to
# dispatch on), so it gets the usual dtype-dispatch factory.
#
# The backend, however, does need dispatching: the blas and cuda instantiations
# are registered in separate submodules, so the blas overload set cannot accept a
# cuda operator. The materialisation surface below therefore switches on the
# operand's own backend() the same way dmrgExt/tdvpExt do.
#
# ttn_to_sop()/ms_ttn_to_sop() are deliberately blas-only and are re-exported
# as-is: the former reads a ttn's node coefficients element by element on the
# host, and the latter takes an ms_ttn_matrix, which only the (blas-only) tci
# bindings register.


def _dispatch(name, blas_fn, cuda_fn, *ops):
    """Call the blas or cuda instantiation of a materialisation function.

    :param name: The function name, used in error messages.
    :type name: str
    :param blas_fn: The blas-backend binding.
    :param cuda_fn: The cuda-backend binding, or None if unavailable.
    :param ops: The operator arguments, which must share a backend.
    :returns: Whatever the selected binding returns.
    """
    backends = {op.backend() for op in ops}
    if len(backends) != 1:
        raise RuntimeError(f"Invalid inputs for {name}.  All operands must share the same backend, got {sorted(backends)}.")
    backend = backends.pop()
    if backend == "blas":
        return blas_fn(*ops)
    elif backend == "cuda":
        if not _cuda_import:
            raise RuntimeError(f"Cannot call {name} on a cuda operator - this build has no cuda backend.")
        return cuda_fn(*ops)
    else:
        raise RuntimeError(f"Backend not recognised for {name}: {backend}.")


def to_sparse_ttno(A):
    """Expands every dense section of A back into a sparse sum-of-products.

    :param A: The operator to materialise (fine to call on an already fully sparse operator).
    :type A: sop_operator
    :returns: An equivalent, fully sparse operator.
    :rtype: sop_operator
    """
    return _dispatch("to_sparse_ttno", _to_sparse_ttno_blas, _to_sparse_ttno_cuda if _cuda_import else None, A)


def to_dense_ttno(A):
    """Converts a purely sparse sop_operator into an equivalent purely dense one.

    :param A: The purely sparse operator to convert.
    :type A: sop_operator
    :returns: An equivalent, fully dense operator.
    :rtype: sop_operator
    """
    return _dispatch("to_dense_ttno", _to_dense_ttno_blas, _to_dense_ttno_cuda if _cuda_import else None, A)


def to_sparse_msttno(A):
    """Expands every dense section of every block of A back into sparse sum-of-products form.

    :param A: The multiset operator to materialise.
    :type A: multiset_sop_operator
    :returns: An equivalent, fully sparse multiset operator.
    :rtype: multiset_sop_operator
    """
    return _dispatch("to_sparse_msttno", _to_sparse_msttno_blas, _to_sparse_msttno_cuda if _cuda_import else None, A)


def to_dense_msttno(A):
    """Converts every block of a purely sparse multiset operator into dense form.

    :param A: The purely sparse multiset operator to convert.
    :type A: multiset_sop_operator
    :returns: An equivalent, fully dense multiset operator.
    :rtype: multiset_sop_operator
    """
    return _dispatch("to_dense_msttno", _to_dense_msttno_blas, _to_dense_msttno_cuda if _cuda_import else None, A)


def _require_blas(name, *ops):
    """Raises unless every operand is a blas-backend operator.

    :param name: The function name, used in error messages.
    :type name: str
    :param ops: The operator arguments.
    """
    for op in ops:
        if op.backend() != "blas":
            raise RuntimeError(f"Cannot call {name} on a {op.backend()} operator - it is only implemented for the blas backend.")


def compress_ttno(A, tol=0.0, nbond=0, dense=True, zip_tol=0.0, report=None):
    """SVD rounding of a sum-of-products operator.

    combine() concatenates term lists, so summing N operators adds their bond dimensions with no
    recompression at all.  This rounds the resulting TTNO back down with the standard two-half
    tree sweep - leaf-to-root orthogonalisation, then a root-to-leaf SVD truncation in which
    every bond is truncated with the rest of the tree isometric, so the discarded singular
    values are the exact Hilbert-Schmidt error.  Sparse, dense and mixed operators are all
    accepted, and the result is an ordinary sop_operator that dmrg/tdvp/matrix_element and a
    further combine() consume directly.

    Rounding cannot preserve time-dependent coefficients, so a time-dependent operator is
    rejected rather than silently frozen at t = 0.  Eshift is carried through unchanged.

    :param A: The operator to round.
    :type A: sop_operator
    :param tol: Singular value cut on every bond, relative to that bond's largest singular
        value.  0 (default) applies no tolerance based cut, leaving an exact rank reduction.
    :type tol: float, optional
    :param nbond: Hard cap on every operator bond dimension.  0 (default) = uncapped.  It caps
        the leaf-to-root half's intermediates too, which is what makes it a memory bound and not
        only a bound on the result - so unlike tol it does take a one-directional decision when
        it bites.
    :type nbond: int, optional
    :param dense: When True (default) the result stores every branch core in a dense section.
        False expands those back into sparse terms, which is what combine() needs to add the
        result to another operator that already carries a dense section.
    :type dense: bool, optional
    :param zip_tol: Tolerance for the leaf-to-root half of the sweep, which orthogonalises every
        node towards the root.  That half sees only each subtree's own singular values, so any
        cut it makes is one-directional in a way the root-to-leaf half's is not; it therefore
        defaults to 0, an exact reduction to each subtree's numerical rank, leaving the
        root-to-leaf half as the only place a truncation decision is taken.  Raising it shrinks
        the intermediates on very large sums at the cost of exactly that bias.
    :type zip_tol: float, optional
    :param report: Optional ttno_compress_report, filled with the before/after bond dimensions
        and the discarded weights.
    :type report: ttno_compress_report, optional
    :returns: The rounded operator.
    :rtype: sop_operator
    """
    _require_blas("compress_ttno", A)
    return _compress_ttno_blas(A, tol=tol, nbond=nbond, dense=dense, zip_tol=zip_tol, report=report)


def combine(A, B, tol=None, nbond=0, dense=True, zip_tol=0.0, report=None):
    """Returns a new sop_operator representing A + B.  A and B must share the same tree topology.

    :param A: The first operand.
    :type A: sop_operator
    :param B: The second operand.
    :type B: sop_operator
    :param tol: When given, the result is rounded by compress_ttno(tol=tol, ...) - which is how a
        long sum is accumulated without the bond dimension growing additively at every step.
        Either operand may carry a dense section in that case.  None (default) is the plain,
        uncompressed sum.
    :type tol: float, optional
    :param nbond: Hard cap on every operator bond dimension of the rounded result.  Ignored
        unless tol is given.
    :type nbond: int, optional
    :param dense: Representation of the rounded result.  Ignored unless tol is given.
    :type dense: bool, optional
    :param zip_tol: Tolerance for the leaf-to-root half of the rounding sweep.  Ignored unless
        tol is given.
    :type zip_tol: float, optional
    :param report: Optional ttno_compress_report.  Ignored unless tol is given.
    :type report: ttno_compress_report, optional
    :returns: A new operator representing A + B.
    :rtype: sop_operator
    """
    if tol is None:
        return _dispatch("combine", _combine_blas, _combine_cuda if _cuda_import else None, A, B)
    _require_blas("combine with tol", A, B)
    return _combine_blas(A, B, tol=tol, nbond=nbond, dense=dense, zip_tol=zip_tol, report=report)


def ms_combine(A, B):
    """Returns a new multiset_sop_operator representing A + B.

    :param A: The first operand.
    :type A: multiset_sop_operator
    :param B: The second operand.
    :type B: multiset_sop_operator
    :returns: A new multiset operator representing A + B.
    :rtype: multiset_sop_operator
    """
    return _dispatch("ms_combine", _ms_combine_blas, _ms_combine_cuda if _cuda_import else None, A, B)


def ttn_to_sop_options(dtype=complex):
    """Factory function for constructing a ttn_to_sop_options object bound to the given dtype.

    :param dtype: The dtype to use - must match the ttn(s) being promoted/combined.  (Default: complex)
    :type dtype: {float, complex}, optional
    :returns: A default-constructed options object (tol=0, max_total_terms=0 - exact, unlimited).
    :rtype: ttn_to_sop_options_complex | ttn_to_sop_options_real
    """
    if dtype is complex or not _real_import:
        return ttn_to_sop_options_complex()
    elif dtype is float:
        return ttn_to_sop_options_real()
    else:
        raise RuntimeError("Invalid dtype for ttn_to_sop_options.")
