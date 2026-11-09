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
from typing import Optional, Union

import numpy as np
from scipy.sparse import csr_matrix as spcsr

from pyttn._bound_classes import bound_classes, is_instance, register

from .tensorExt import Matrix, Vector

_CSR = bound_classes("csr_matrix", "linalg")
_DIAGONAL = bound_classes("diagonal_matrix", "linalg")


def _csr_class(backend, dtype):
    """Return the csr matrix class of a backend and dtype, an int dtype being real."""
    if dtype is int or dtype == np.float64 or dtype is float:
        return _CSR[(backend, False)]
    if dtype == np.complex128 or dtype is complex:
        return _CSR[(backend, True)]
    raise RuntimeError("Invalid dtype for csr matrix")


def _csr_matrix(backend, *args, dtype=None, **kwargs):
    if not args:
        raise RuntimeError("Default constructor not supported for csr_matrix")
    if len(args) == 3:
        if not all(isinstance(a, (list, np.ndarray)) for a in args):
            raise RuntimeError("Failed to construct csr matrix")
        if dtype is None:
            if isinstance(args[0], np.ndarray):
                dtype = args[0].dtype
            elif len(args[0]) > 0:
                dtype = type(args[0][0])
            else:
                raise RuntimeError("Failed to extract dtype from variable array.")
        dtype = np.float64 if dtype is int else dtype
        return _csr_class(backend, dtype)(np.array(args[0], dtype=dtype), np.array(args[1], dtype=int), np.array(args[2], dtype=int), **kwargs)
    if len(args) != 1:
        raise RuntimeError("Invalid arguments")
    A = args[0]
    if is_instance(A, _CSR):
        return _csr_class(backend, (np.complex128 if A.complex_dtype() else np.float64) if dtype is None else dtype)(A)
    if isinstance(A, spcsr):
        dtype = A.dtype if dtype is None else dtype
        dtype = np.float64 if dtype is int else dtype
        return _csr_class(backend, dtype)(np.array(A.data, dtype=dtype), A.indices, A.indptr, ncols=A.shape[1])
    if isinstance(A, list):
        dtype = np.float64 if dtype is None or dtype is int else dtype
        if not all(isinstance(t, tuple) and len(t) == 3 for t in A):
            raise RuntimeError("Invalid type for csr matrix coo constructor")
        return _csr_class(backend, dtype)([(t[0], t[1], dtype(t[2])) for t in A], **kwargs)
    raise RuntimeError("Invalid argument list option")


class CSRMatrix(metaclass=ABCMeta):
    def __new__(
        cls,
        *args,
        dtype: Optional[
            Union[float, complex, np.float64, np.complex128]
        ] = np.complex128,
        backend: str = "blas",
        **kwargs,
    ) -> 'CSRMatrix':
        """
        Construct a C++ linalg::csr_matrix<T> type that can be used by the C++ layer of pyTTN.

        :param `*args`: Variable length list of arguments. This function can handle two possible lists of arguments

            - csr matrix (CSRMatrix) - Copy construct csr matrix object
            - csr_matrix (scipy.sparse.csr_matrix) - construct csr matrix from scipy csr matrix
            - values (list[dtype]), indices (list[int]), rowptr (list[int]), ncols (int, optional) - Construct TTN object from slice of multiset ttn
            - coo array list[tuple(int, int, dtype)], nrows (int, optional), ncols (int, optional)

        :param dtype: The dtype to use for the site operator.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::csr_matrix<T> object
        :rtype: CSRMatrix
        """

        if (backend, True) not in _CSR:
            raise RuntimeError("Invalid backend type for linalg.csr_matrix")
        return _csr_matrix(backend, *args, dtype=dtype, **kwargs)

    @abstractmethod
    def complex_dtype(self) -> bool:
        """Returns whether or not the CSRMatrix is storing a complex valued dtype

        :return: whether or not the CSRMatrix is storing a complex valued dtype
        :rtype: bool
        """
        pass

    @abstractmethod
    def __matmul__(self, b: Union[Matrix, Vector]) -> Union[Matrix, Vector]:
        """CSR matrix - dense matrix multiplications.

        :param b: The dense matrix that the CSRMatrix acts on
        :type b: Matrix
        :return: The result of the CSRMatrix-Matrix multiplication
        :rtype: Matrix
        """
        pass

    @abstractmethod
    def __str__(self) -> str:
        """Return the string representation of the CSRMatrix object.

        :return: The string representation of the CSRMatrix
        :rtype: str
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the CSRMatrix

        :return: The backend type of the object
        :rtype: str
        """
        pass


class DiagonalMatrix(metaclass=ABCMeta):
    def __new__(
        cls,
        buffer: np.ndarray,
        dtype: Optional[
            Union[float, complex, np.float64, np.complex128]
        ] = np.complex128,
        backend: str = "blas",
        **kwargs,
    ):
        """
        Construct a C++ linalg::csr_matrix<T> type that can be used by the C++ layer of pyTTN.

        :param buffer: The numpy array defining the diagonals of the matrix
        :type buffer: np.ndarray
        :param dtype: The dtype to use for the site operator.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::diagonal_matrix<T> object
        :rtype: DiagonalMatrix
        """
        raise RuntimeError("Diagonal Matrix interface not yet implemented.")
    
    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the DiagonalMatrix

        :return: The backend type of the object
        :rtype: str
        """
        pass

register(CSRMatrix, _CSR)
register(DiagonalMatrix, _DIAGONAL)

SparseMatrix = CSRMatrix
csr_matrix = CSRMatrix
diagonal_matrix = DiagonalMatrix