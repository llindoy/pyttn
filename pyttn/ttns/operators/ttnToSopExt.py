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


def combine(A, B):
    """Returns a new sop_operator representing A + B.  A and B must share the same tree topology.

    :param A: The first operand.
    :type A: sop_operator
    :param B: The second operand.
    :type B: sop_operator
    :returns: A new operator representing A + B.
    :rtype: sop_operator
    """
    return _dispatch("combine", _combine_blas, _combine_cuda if _cuda_import else None, A, B)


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
