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

from .sSOPExt import sOP
from .SOPExt import SOP
from .labelled_sSOP import lSOP
from .labelled_SOP import lCSOP

from typing import Optional, Union
from contextlib import contextmanager

from functools import wraps

class OperatorBuilder:
    """A helper class for constructing symbolic operator expressions using placeholder indices.

    This class allows operators to be defined using site labels rather than explicit
    integer indices. Internally, each new site label is assigned a unique integer index,
    which is later replaced during compilation to match the physical system layout.
    """

    def __init__(self):
        """Initialise the operator builder.

        This sets up internal mappings between site labels and placeholder indices.
        """

        self.label_to_index = {}
        self.index_to_label = {}
        self.next_index = 0

    def __get_index(self, site : str ) -> int:
        """Return the placeholder index associated with a given site label.

        If the site label has not yet been encountered, a new placeholder index
        is assigned and stored.

        :param site: The site label
        :type site: str
        :return: The placeholder index associated with the site
        :rtype: int
        """

        if site not in self.label_to_index:
            idx = self.next_index
            self.label_to_index[site] = idx
            self.index_to_label[idx] = site
            self.next_index += 1
        return self.label_to_index[site]


    def op(self, op_label, site):
        """Construct a non-fermionic operator acting on a labelled site.

        This creates a symbolic operator using a placeholder index corresponding
        to the given site label.

        :param op_label: The operator label (e.g. 'sx', 'sz', 'n')
        :type op_label: str
        :param site: The site label
        :type site: str
        :return: A single-site operator acting on the placeholder index
        :rtype: sOP
        """

        idx = self.__get_index(site)
        return sOP(op_label, idx)

    def fop(self, op_label, site):
        """Construct a fermionic operator acting on a labelled site.

        This creates a fermionic operator with the appropriate statistics flag set.

        :param op_label: The operator label (e.g. 'c', 'cdag')

        :type op_label: str
        :param site: The site label
        :type site: str
        :return: A single-site operator acting on the placeholder index
        :rtype: sOP
        """

        idx = self.__get_index(site)
        return sOP(op_label, idx, True)

    def wrap(self, expr, N: int = None) -> Union['lSOP', 'lCSOP']:
        """Wrap a symbolic operator expression with label metadata.

        This converts an expression into an lSOP object which stores both
        the operator expression and the mapping from placeholder indices
        to site labels.

        :param expr: The operator expression
        :type expr: OPBase
        :param N: Optional number of modes
        :type N: int, optional
        :return: A labelled operator object
        :rtype: Union[lSOP, lCSOP]
        """

        if N is None:
            return lSOP(expr, dict(self.index_to_label))
        if isinstance(expr, SOP):
            #if the number of modes in expr is not equal to N we need to create a new SOP
            if expr.nmodes() == N:
                sop = expr
            else:
                sop = SOP(N)
                sop += expr
        else:
            sop = SOP(N)
            sop += expr
        return lCSOP(sop, dict(self.index_to_label))

# Global builder context
_current_builder: Optional[OperatorBuilder] = None

# Operator construction functions
def op(op_label: str, site: str):
    """Construct a non-fermionic operator within the current context."""
    if _current_builder is not None:
        return _current_builder.op(op_label, site)
    b = OperatorBuilder()
    return b.wrap(b.op(op_label, site))

def fop(op_label: str, site: str):
    """Construct a fermionic operator within the current context."""
    if _current_builder is not None:
        return _current_builder.fop(op_label, site)
    b = OperatorBuilder()
    return b.wrap(b.fop(op_label, site))

# Explicit wrap (optional utility)
def wrap(expr):
    """Wrap an expression into an lSOP using the current context."""
    if _current_builder is None:
        raise RuntimeError("wrap() called outside of operator context. ""Use @operator decorator.")
    return _current_builder.wrap(expr)


class operator:
    """Decorator / context manager for building a labelled operator expression from
    placeholder-index :func:`op`/:func:`fop` calls.

    Used as a decorator (``@operator`` or ``@operator(N=...)``), the decorated function's own
    return value (an operator expression built from :func:`op`/:func:`fop`) is automatically
    wrapped into an :class:`~pyttn.ttns.sop.labelled_sSOP.lSOP` (or, if ``N`` is given, a
    compiled :class:`~pyttn.ttns.sop.labelled_SOP.lCSOP`) - the decorated function's own contract
    (it returns a labelled operator) is unaffected by which form is used. Used as a context
    manager, only a fresh :class:`OperatorBuilder` is pushed as the active one for the block; there
    is no single return value to wrap automatically, so call :meth:`OperatorBuilder.wrap`
    explicitly on whichever expression matters. Mirrors :class:`pyttn.lazy`'s own dual usage.

    :param func: The function to decorate, when used as a bare ``@operator`` (with no
        parentheses). Left as ``None`` for the parametrised ``@operator(N=...)`` or context-
        manager forms. (Default: None)
    :type func: callable, optional
    :param N: If given, the decorated function's returned expression is compiled to an
        :class:`~pyttn.ttns.sop.labelled_SOP.lCSOP` acting on this many modes; otherwise an
        uncompiled :class:`~pyttn.ttns.sop.labelled_sSOP.lSOP` is returned. Ignored for the
        context-manager form. (Default: None)
    :type N: int, optional

    :Example:

    >>> @operator
    ... def H():
    ...     return op("sx", "a") * op("sz", "b")
    >>> h = H()  # h is an lSOP

    >>> with operator() as b:
    ...     expr = op("sx", "a")
    ...     lsop = b.wrap(expr)
    """

    def __init__(self, func=None, *, N=None):
        self._func = func
        self._N = N
        if func is not None:
            wraps(func)(self)

    def __call__(self, *args, **kwargs):
        if self._func is not None:
            # bare `@operator`/parametrised-and-already-decorated usage: this instance itself
            # is the decorated callable.
            with self as builder:
                expr = self._func(*args, **kwargs)
                return builder.wrap(expr, N=self._N)
        # parametrised-decorator-factory usage: `operator(N=...)(func)` - args[0] is the
        # function being decorated.
        (func,) = args
        return operator(func, N=self._N)

    def __enter__(self):
        global _current_builder
        self._previous_builder = _current_builder
        _current_builder = OperatorBuilder()
        return _current_builder

    def __exit__(self, exc_type, exc_value, traceback):
        global _current_builder
        _current_builder = self._previous_builder
        return False


# Backwards-compatible standalone context manager (equivalent to ``with operator() as b:``).
@contextmanager
def operator_context():
    """Create a new operator builder context.

    All calls to op(...) and fop(...) inside this context will use
    the same underlying OperatorBuilder.
    """
    with operator() as builder:
        yield builder

#def sum(ops):
#    return reduce(lambda a,b: a+b, ops)

#def prod(ops):
#    return reduce(lambda a,b: a@b, ops)


def sum(ops):
    ops = iter(ops)

    try:
        result = next(ops)
    except StopIteration:
        raise ValueError("empty operator sum") from None

    for op in ops:
        result = result + op

    return result


def prod(ops):
    ops = iter(ops)

    try:
        result = next(ops)
    except StopIteration:
        raise ValueError("empty operator product") from None

    for op in ops:
        result = result * op

    return result
