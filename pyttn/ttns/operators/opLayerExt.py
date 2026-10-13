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

from abc import ABCMeta, abstractmethod
from typing import Union

import numpy as np

from pyttn.ttnpp import op_application_complex, op_layer_complex

try:
    from pyttn.ttnpp import op_application_real, op_layer_real

    _real_ttn_import = True
except ImportError:
    _real_ttn_import = False

try:
    from pyttn.ttnpp.cuda import op_application_complex as op_application_complex_cuda
    from pyttn.ttnpp.cuda import op_layer_complex as op_layer_complex_cuda

    _cuda_import = True
except ImportError:
    _cuda_import = False

try:
    from pyttn.ttnpp.cuda import op_application_real as op_application_real_cuda
    from pyttn.ttnpp.cuda import op_layer_real as op_layer_real_cuda

    _cuda_real_import = True
except ImportError:
    _cuda_real_import = False

__all__ = ["op_layer", "OpLayer", "op_application", "OpApplication"]


def _dispatch(name, blas_c, blas_r, cuda_c, cuda_r, *args, dtype, backend):
    if backend == "blas":
        table = (blas_c, blas_r if _real_ttn_import else None)
    elif backend == "cuda":
        if not _cuda_import:
            raise RuntimeError(f"Cannot construct a {name} with backend 'cuda' - this build has no cuda backend.")
        table = (cuda_c, cuda_r if _cuda_real_import else None)
    else:
        raise RuntimeError(f"Invalid backend '{backend}' for the {name} class.")

    if dtype is np.complex128 or dtype is complex:
        return table[0](*args)
    if dtype is np.float64 or dtype is float:
        if table[1] is None:
            raise RuntimeError(
                f"Cannot construct a real {name} - this build was configured without BUILD_REAL_TTN."
            )
        return table[1](*args)
    raise RuntimeError(f"Invalid dtype for the {name} class.")


class OpLayer(metaclass=ABCMeta):
    """A product of dense operators that can be mapped to a ttno."""

    def __new__(
        cls,
        *args,
        dtype: Union[float, complex, np.float64, np.complex128] = np.complex128,
        backend: str = "blas",
    ) -> "OpLayer":
        """Construct a new, empty operator layer.

        :param dtype: The dtype used for the layer.  (Default: np.complex128)
        :type dtype: Union[float, complex, np.float64, np.complex128], optional
        :param backend: The backend to use.  Either "blas" or "cuda".  (Default: "blas")
        :type backend: str, optional
        :returns: A pybind11 wrapped op_layer object
        :rtype: OpLayer
        """
        return _dispatch(
            "op_layer",
            op_layer_complex,
            op_layer_real if _real_ttn_import else None,
            op_layer_complex_cuda if _cuda_import else None,
            op_layer_real_cuda if _cuda_real_import else None,
            *args,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def append(self, op) -> "OpLayer":
        """Add an operator that acts after everything already in the layer.

        :param op: The operator to append
        :type op: Op
        :returns: The layer, so calls may be chained
        :rtype: OpLayer
        """
        pass

    @abstractmethod
    def size(self) -> int:
        """The number of operators accumulated so far.

        :rtype: int
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Remove every operator from the layer."""
        pass

    @abstractmethod
    def build(self, A, tol_op: float = 0.0, nbond_op: int = 0, dense: bool = True):
        """Build the tree tensor network operator representing the whole layer.

        :param A: The state with the correct topology
        :type A: ttn
        :param tol_op: Relative tolerance for truncating the operator's  bond dimensions, against the operator's Frobenius norm for overlapping operators. (Default: 0.0)
        :type tol_op: float, optional
        :param nbond_op: Cap on bond dimension. (Default: 0)
        :type nbond_op: int, optional
        :param dense: Whether each branch node is emitted as one dense block. (Default: True)
        :type dense: bool, optional
        :returns: The operator
        :rtype: sop_operator
        """
        pass

    @abstractmethod
    def build_contracted(self, A, tol_op: float = 0.0, nbond_op: int = 0, dense: bool = True):
        """Build the layer's ttno through the operator ttn whether or not its operators overlap.

        :param A: The state with the correct topology
        :type A: ttn
        :param tol_op: Tolerance for truncating the operator's bonds, relative to its Frobenius norm. (Default: 0.0)
        :type tol_op: float, optional
        :param nbond_op: Cap on bond dimension. (Default: 0)
        :type nbond_op: int, optional
        :param dense: Whether each branch node is emitted as one dense block. (Default: True)
        :type dense: bool, optional
        :returns: The operator
        :rtype: sop_operator
        """
        pass

    @abstractmethod
    def operator_ttn(self, A, tol_op: float = 0.0, nbond_op: int = 0, canonical: bool = True):
        """Build the layer as a host ttn on A's tree with one d*d leaf per mode, leaf index s*d+s' holding element (s, s').

        :param A: The state with the correct topology
        :type A: ttn
        :param tol_op: Tolerance for truncating the operator's bonds, relative to its Frobenius norm. (Default: 0.0)
        :type tol_op: float, optional
        :param nbond_op: Cap on bond dimension. (Default: 0)
        :type nbond_op: int, optional
        :param canonical: Keep every non-root node an isometry in the Hilbert-Schmidt inner product, rather than rescaling the leaves so untouched ones are the identity. (Default: True)
        :type canonical: bool, optional
        :returns: The operator ttn
        :rtype: ttn
        """
        pass

    @abstractmethod
    def active_nodes(self, A) -> list:
        """The modes this object acts on

        :param A: The state whose tree the classification refers to
        :type A: ttn
        :returns: Whether or not the operator acts on a given node in the tree
        :rtype: list[bool]
        """
        pass


class OpApplication(metaclass=ABCMeta):
    """A deferred application of a product of operators to a state."""

    def __new__( cls, *args, dtype: Union[float, complex, np.float64, np.complex128] = np.complex128, backend: str = "blas",) -> "OpApplication":
        """Construct this object application.

        :param `*args`: Either nothing, or ``(A, op)`` to start from a state and a first operator
        :param dtype: The dtype used.  (Default: np.complex128)
        :type dtype: Union[float, complex, np.float64, np.complex128], optional
        :param backend: The backend to use.  Either "blas" or "cuda".  (Default: "blas")
        :type backend: str, optional
        :rtype: OpApplication
        """
        return _dispatch(
            "op_application",
            op_application_complex,
            op_application_real if _real_ttn_import else None,
            op_application_complex_cuda if _cuda_import else None,
            op_application_real_cuda if _cuda_real_import else None,
            *args,
            dtype=dtype,
            backend=backend,
        )

    @abstractmethod
    def append(self, op) -> "OpApplication":
        """Add an operator that acts after everything already accumulated.

        :param op: The operator to append
        :type op: Op
        :rtype: OpApplication
        """
        pass

    @abstractmethod
    def evaluate(self, r=None):
        """Apply the accumulated operators, in a single sweep.

        :param r: Optionally, the state to write the result into.
        :type r: ttn, optional
        :returns: If r is None, the result
        :rtype: ttn
        """
        pass

    @abstractmethod
    def ttno(self):
        """Build the layer's tree tensor network operator without applying it.

        :rtype: sop_operator
        """
        pass

    @abstractmethod
    def size(self) -> int:
        """The number of operators accumulated so far.

        :rtype: int
        """
        pass


OpLayer.register(op_layer_complex)
OpApplication.register(op_application_complex)
if _real_ttn_import:
    OpLayer.register(op_layer_real)
    OpApplication.register(op_application_real)
if _cuda_import:
    OpLayer.register(op_layer_complex_cuda)
    OpApplication.register(op_application_complex_cuda)
if _cuda_real_import:
    OpLayer.register(op_layer_real_cuda)
    OpApplication.register(op_application_real_cuda)

op_layer = OpLayer
op_application = OpApplication
