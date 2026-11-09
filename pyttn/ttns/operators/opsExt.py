# This files is part of the pyTTN package.
# (C) Copyright 2025 NPL Management Limited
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

import numpy as np
import scipy as sp

import pyttn.linalg as la
from pyttn._bound_classes import bound_classes, construct, register

_OPS = {name: bound_classes(name, "ops") for name in ("identity", "matrix", "sparse_matrix", "diagonal_matrix")}


def _site_op(name, args, dtype, backend):
    """Construct the ops class of a name, backend and dtype, converting a scipy sparse matrix argument to csr arrays."""
    kwargs = {}
    if name == "sparse_matrix" and len(args) == 1 and isinstance(args[0], (sp.sparse.csr_matrix, sp.sparse.coo_matrix)):
        m = args[0].tocsr()
        dtype = np.complex128 if m.dtype == np.complex128 or dtype is complex or dtype == np.complex128 else np.float64
        args, kwargs = (m.data, m.indices, m.indptr), {"ncols": m.shape[1]}
    return construct(_OPS[name], backend, args, kwargs, dtype, "ops." + name)


class SiteOp(metaclass=ABCMeta):
    def __new__(cls, *args, type=None, dtype=np.complex128, backend="blas"):
        name = {"sparse matrix": "sparse_matrix", "diagonal matrix": "diagonal_matrix"}.get(type, type)
        if name in _OPS:
            return _site_op(name, args, dtype, backend)

    @abstractmethod
    def size(self) -> int:
        """Return the dimension of the space the siteOp acts on

        :return: The local Hilbert space dimension
        :rtype: int
        """
        pass

    @abstractmethod
    def is_identity(self) -> bool:
        """Returns whether or not the present operator is an identity operator

        :return: Whether the operator is an identity
        :rtype: bool
        """
        pass

    @abstractmethod
    def is_resizable(self) -> bool:
        """Returns whether or not the operator can be resized.

        :return: Whether the operator can be resized
        :rtype: bool
        """
        pass

    @abstractmethod
    def resize(self, n: int):
        """Resize the operator changing its local Hilbert space dimension

        :param n: The new size of the siteOp
        :type n: int
        """
        pass

    @abstractmethod
    def clone(self) -> "SiteOp":
        """Returns a copy of the present operator

        :return: A copy of the operator
        :rtype: siteOp
        """
        pass

    @abstractmethod
    def transpose(self) -> "SiteOp":
        """Returns the transpose present operator

        :return: The transpose of the operator
        :rtype: siteOp
        """
        pass

    @abstractmethod
    def complex_dtype(self) -> bool:
        """Returns whether or not the siteOp is storing a complex valued dtype

        :return: whether or not the siteOp is storing a complex valued dtype
        :rtype: bool
        """
        pass

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """
        Returns the NumPy dtype of the underlying operator representation.

        This corresponds to the scalar type used internally, e.g.
        ``np.float64`` or ``np.complex128``.

        :return: The dtype of the operator
        :rtype: numpy.dtype
        """
        pass
    
    @abstractmethod
    def __str__(self) -> str:
        """Return the string representation of the siteOp object

        :return: The string representation of the siteOp
        :rtype: str
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the siteOp

        :return: The backend type of the object
        :rtype: str
        """
        pass

siteOp=SiteOp

class Identity(SiteOp):
    """A class for handling identity valued site operators"""

    def __new__(cls, *args, dtype=np.complex128, backend="blas"):
        """Factory function for constructing an identity matrix site operator

        :type `*args`: Variable length list of arguments. Allowed options are
            - empty - Default construct identity operator
            - size (int) - Construct an identity operator of a specified size
        :param dtype: The dtype to use for the site operator.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use for the identity operator  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: identity operator
        :rtype: ops.identity_complex or ops.identity_real
        """
        return _site_op("identity", args, dtype, backend)


register(Identity, _OPS["identity"])

identity = Identity
class Matrix(SiteOp):
    """A class for handling matrix valued site operators"""

    def __new__(cls, *args, dtype=np.complex128, backend="blas"):
        """Factory function for constructing a matrix site operator

        :type `*args`: Variable length list of arguments. For details see the dense matrix constructors.
        :param dtype: The dtype to use for the site operator.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use for the matrix operator  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: matrix operator
        :rtype: ops.matrix_complex or ops.matrix_real
        """
        return _site_op("matrix", args, dtype, backend)

    def Matrix(self) -> la.Matrix:
        """Return the Matrix object defining this operator

        :return: The matrix representation of this operator
        :rtype: pyttn.linalg.Matrix
        """
        pass


register(Matrix, _OPS["matrix"])

matrix=Matrix
class SparseMatrix(SiteOp):
    """A class for handling sparse matrix valued site operators"""

    def __new__(cls, *args, dtype=np.complex128, backend="blas"):
        """Factory function for constructing a sparse matrix site operator

        :type `*args`: Variable length list of arguments. For details see the sparse matrix constructors
        :param dtype: The dtype to use for the site operator.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use for the sparse_matrix operator  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: sparse operator
        :rtype: ops.sparse_complex or ops.sparse_real
        """
        return _site_op("sparse_matrix", args, dtype, backend)

    def matrix(self) -> la.SparseMatrix:
        """Return the SparseMatrix object defining this operator

        :return: The matrix representation of this operator
        :rtype: pyttn.linalg.SparseMatrix
        """
        pass


register(SparseMatrix, _OPS["sparse_matrix"])

sparse_matrix = SparseMatrix

class DiagonalMatrix(SiteOp):
    """A class for handling diagonal matrix valued site operators"""

    def __new__(cls, *args, dtype=np.complex128, backend="blas"):
        """Factory function for constructing an diagonal matrix site operator

        :type `*args`: Variable length list of arguments. For details see the diagonal matrix constructors
        :param dtype: The dtype to use for the site operator.  (Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use for the diagonal_matrix operator  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: diagonal operator
        :rtype: ops.diagonal_complex or ops.diagonal_real
        """
        return _site_op("diagonal_matrix", args, dtype, backend)

    def matrix(self) -> la.DiagonalMatrix:
        """Return the DiagonalMatrix object defining this operator

        :return: The matrix representation of this operator
        :rtype: pyttn.linalg.DiagonalMatrix
        """
        pass


register(DiagonalMatrix, _OPS["diagonal_matrix"])

diagonal_matrix = DiagonalMatrix