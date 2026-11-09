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

from pyttn._bound_classes import backend_modules, bound_classes, construct
from pyttn.ttnpp import ms_ttn_to_sop

_MODULES = backend_modules()

__all__ = [
    "ttn_to_sop",
    "ttn_to_sop_options",
    "combine",
    "to_dense_ttno",
    "to_sparse_ttno",
    "ms_combine",
    "to_dense_msttno",
    "to_sparse_msttno",
    "ms_ttn_to_sop",
]


def _function(name, backend):
    """Return the binding of a function on a backend."""
    if backend not in _MODULES:
        raise RuntimeError(f"Cannot call {name} on a {backend} operator - this build has no {backend} backend.")
    return getattr(_MODULES[backend], name)


def _dispatch(name, *ops):
    """Call the binding of a function on the backend its operator arguments share."""
    backends = {op.backend() for op in ops}
    if len(backends) != 1:
        raise RuntimeError(f"Invalid inputs for {name}.  All terms must share the same backend, got {sorted(backends)}.")
    return _function(name, backends.pop())(*ops)


def to_sparse_ttno(A):
    """Expands every dense section of A into a sparse sum-of-products.

    :param A: The operator to convert.
    :type A: sop_operator
    :returns: An equivalent, fully sparse operator.
    :rtype: sop_operator
    """
    return _dispatch("to_sparse_ttno", A)


def ttn_to_sop(A, *args, **kwargs):
    """Converts a ttn into a sop_operator on the ttn's own backend.

    :param A: The Tree Tensor Network.
    :type A: ttn
    :param `*args`: The options (a :func:`ttn_to_sop_options` object).
    :param `**kwargs`: The same, by keyword (``options``).
    :returns: The operator.
    :rtype: sop_operator
    """
    return _function("ttn_to_sop", A.backend())(A, *args, **kwargs)


def to_dense_ttno(A):
    """Converts a sparse sop_operator into an equivalent dense one.

    :param A: The sparse operator to convert.
    :type A: sop_operator
    :returns: An equivalent, fully dense operator.
    :rtype: sop_operator
    """
    return _dispatch("to_dense_ttno", A)


def to_sparse_msttno(A):
    """Expands every dense section of A into sparse sum-of-products form.

    :param A: The multiset operator to convert.
    :type A: multiset_sop_operator
    :returns: An equivalent, fully sparse multiset operator.
    :rtype: multiset_sop_operator
    """
    return _dispatch("to_sparse_msttno", A)


def to_dense_msttno(A):
    """Converts every block of a purely sparse multiset operator into dense form.

    :param A: The purely sparse multiset operator to convert.
    :type A: multiset_sop_operator
    :returns: An equivalent, fully dense multiset operator.
    :rtype: multiset_sop_operator
    """
    return _dispatch("to_dense_msttno", A)


def combine(A, B):
    """Return a new sop_operator representing A + B, which must share the same tree topology.

    :param A: The first term.
    :type A: sop_operator
    :param B: The second term.
    :type B: sop_operator
    :returns: A new operator representing A + B.
    :rtype: sop_operator
    """
    return _dispatch("combine", A, B)


def ms_combine(A, B):
    """Returns a new multiset_sop_operator representing A + B.

    :param A: The first term.
    :type A: multiset_sop_operator
    :param B: The second term.
    :type B: multiset_sop_operator
    :returns: A new multiset operator representing A + B.
    :rtype: multiset_sop_operator
    """
    return _dispatch("ms_combine", A, B)


def ttn_to_sop_options(dtype=complex):
    """Factory function for constructing a ttn_to_sop_options object bound to the given dtype.

    :param dtype: The dtype to use.  (Default: complex)
    :type dtype: {float, complex}, optional
    :returns: A default-constructed options object (tol=0, max_total_terms=0 - exact, unlimited).
    :rtype: ttn_to_sop_options_complex | ttn_to_sop_options_real
    """
    return construct(bound_classes("ttn_to_sop_options"), "blas", (), {}, dtype, "ttn_to_sop_options")
