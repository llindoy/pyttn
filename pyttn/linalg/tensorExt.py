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

from pyttn._bound_classes import backend_modules, bound_classes, is_instance, register
from pyttn.ttnpp import convert_to_dense

_TENSORS = {ndim: bound_classes(kind, "linalg") for ndim, kind in ((1, "vector"), (2, "matrix"), (3, "tensor_3"), (4, "tensor_4"))}


def available_backends():
    return list(backend_modules("linalg"))


def _is_tensor(Op):
    return any(is_instance(Op, classes) for classes in _TENSORS.values())


def _build(ndim, what, *args, dtype=None, backend="blas"):
    """Construct the tensor class of a rank, backend and dtype from no argument, a numpy array or a tensor, complex unless dtype or the array or tensor is real."""
    classes = _TENSORS[ndim]
    if (backend, True) not in classes:
        raise RuntimeError("Invalid backend type for " + what)
    if len(args) > 1:
        raise RuntimeError("Invalid arguments for " + what + " constructor")
    if args:
        v = np.asarray(args[0]) if ndim == 1 and isinstance(args[0], list) else args[0]
        if isinstance(v, np.ndarray):
            v = np.array(v, dtype=np.float64) if v.dtype == int else v
            dtype = v.dtype if dtype is None else dtype
        elif not is_instance(v, classes):
            raise RuntimeError("Invalid type for " + what)
        elif dtype is None:
            dtype = np.complex128 if v.complex_dtype() else np.float64
        args = (v,)
    if dtype is None or dtype == np.complex128 or dtype is complex:
        return classes[(backend, True)](*args)
    if dtype == np.float64 or dtype is float:
        return classes[(backend, False)](*args)
    raise RuntimeError("Invalid dtype for tensor build obj" + str(dtype))


class Tensor(metaclass=ABCMeta):

    def __new__(cls,
        T: Union[np.ndarray, "Vector", "Matrix", "Tensor3", "Tensor4"],
        dtype=None,
        backend: str = "blas",
    ) -> Union["Vector", "Matrix", "Tensor3", "Tensor4"]:
        """
        A function for converting from a numpy array to a C++ linalg::tensor<T,D> type
        for D<=4 used by the C++ layer of pyTTN.

        :param T: The numpy tensor
        :type T: np.ndarray
        :param dtype: The dtype to use for the Tensor.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: str, optional

        :returns: A pybind11 wrapped linalg::tensor<T, D> object
        :rtype: Vector | Matrix | Tensor3 | Tensor4
        """

        ndim = T.ndim if isinstance(T, np.ndarray) else (T.ndim() if _is_tensor(T) else None)
        if ndim not in _TENSORS:
            raise RuntimeError("Incompatible matrix dimensions")
        return _build(ndim, "Tensor", T, dtype=dtype, backend=backend)



    @abstractmethod
    def complex_dtype(self) -> bool:
        """Returns whether or not the Tensor is storing a complex valued dtype
        
        :return: whether or not the Tensor is storing a complex valued dtype
        :rtype: bool
        """
        pass

    @abstractmethod
    def __str__(self) -> str:
        """Return the string representation of the Tensor object 

        :return: The string representation of the Tensor
        :rtype: str
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the Tensor

        :return: The backend type of the object
        :rtype: str
        """
        pass

    @abstractmethod
    def ndim(self) -> int:
        """Returns the dimensionality of the tensor

        :return: The dimensionality of the tensor
        :rtype: int
        """
        pass

    @abstractmethod
    def shape(self, i) -> int:
        """Returns the shape along dimension i

        :param i: The index to consider
        :type i: int
        :return: The shape along dimension i
        :rtype: int
        """
        pass

    @abstractmethod
    def transpose(self, inds: list[int]) -> 'Tensor':
        """Return the transposed tensor with new ordered inds[0], inds[1], ..., inds[ndim]

        :param inds: The new order of indices
        :type inds: List[int]
        :return: The transposed tensor
        :rtype: Tensor
        """
        pass


class Vector(Tensor):
    """Wrapper of the linalg::tensor<T, 1> object used internally by pyTTN to represent vectors"""
    def __new__(
        cls,
        *args, 
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = None,
        backend: str = "blas",
    ) -> "Vector":
        """
        A function for converting from a 1 dimensional numpy array to a C++ linalg::tensor<T,1> type
        used by the C++ layer of pyTTN.

        :param `*args`: A variable list for specifying the Matrix object.  Valid options are

            - Default construct Vector
            - M (Union[np.ndarray,:class:`Vector`]) - Construct a vector from a numpy array or Vector
        :param dtype: The dtype to use for the Vector.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::tensor<T, 1> object
        :rtype: Vector
        """
        return _build(1, "Vector", *args, dtype=dtype, backend=backend)


class Matrix(Tensor):
    """Wrapper of the linalg::tensor<T, 2> object used internally by pyTTN to represent Matrices"""
    def __new__(
        cls,
        *args,
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = None,
        backend: str = "blas",
    ) -> "Matrix":
        """Construct a Matrix from a numpy array, a Matrix, or an OPBase and its system_modes.

        :param `*args`: A variable list for specifying the Matrix object.  Valid options are

            - Default construct Matrix
            - M (Union[np.ndarray,:class:`Matrix`]) - Construct a matrix from a numpy array or Matrix
            - Op (:class:`OPBase`), sysinf (:class:`system_modes`) - Construct a matrix from a string operator type and the system_modes info
        :param dtype: The dtype to use for the Matrix.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::tensor<T, 2> object
        :rtype: Matrix
        """
        if len(args) == 2:
            return convert_to_dense(args[0], args[1])
        return _build(2, "Matrix", *args, dtype=dtype, backend=backend)
        
    def transpose(self, inds: Optional[list[int]]) -> 'Matrix':
        """Either return the matrix transpose or the transposed tensor with new ordered inds[0], inds[1]

        :param inds: The new order of indices
        :type inds: List[int], optional
        :return: The matrix transpose
        :rtype: Matrix
        """
        pass

    def set_subblock(self, v: np.ndarray) -> None:
        """Set a subblock of the Tensor to the value stored in the buffer.

        :param v: The buffer to set the
        :type v: np.ndarray
        """
        pass

class Tensor3(Tensor): 
    def __new__(
        cls,
        *args,
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = None,
        backend: str = "blas",
    ) -> "Tensor3":
        """
        A function for converting from a numpy array to a C++ linalg::tensor<T,3> type
        used by the C++ layer of pyTTN.

        :param `*args`: A variable list for specifying the Tensor3 object.  Valid options are

            - Default construct Tensor4
            - M (Union[np.ndarray,:class:`Tensor3`]) - Construct a matrix from a numpy array or Tensor3        
        :param dtype: The dtype to use for the Tensor3.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::tensor<T, 3> object
        :rtype: Tensor3
        """
        return _build(3, "Tensor3", *args, dtype=dtype, backend=backend)

class Tensor4(Tensor):
    def __new__(
        cls,
        *args, 
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = None,
        backend: str = "blas",
    ) -> "Tensor4":
        """
        A function for converting from a numpy array to a C++ linalg::tensor<T,4> type
        used by the C++ layer of pyTTN.

        :param `*args`: A variable list for specifying the Tensor4 object.  Valid options are

            - Default construct Tensor4
            - M (Union[np.ndarray,:class:`Tensor4`]) - Construct a matrix from a numpy array or Tensor4        
        :param dtype: The dtype to use for the Tensor4.  If this is None this function attempts to infer the dtype from v (Default: None)
        :type dtype: {None, np.float64, np.complex128}, optional
        :param backend: The backend to use for calculation. Either blas or cuda. (Default: "blas")
        :type backend: {"blas", "cuda"}, optional

        :returns: A pybind11 wrapped linalg::tensor<T, 4> object
        :rtype: Tensor4
        """
        return _build(4, "Tensor4", *args, dtype=dtype, backend=backend)


register(Vector, _TENSORS[1])
register(Matrix, _TENSORS[2])
register(Tensor3, _TENSORS[3])
register(Tensor4, _TENSORS[4])

vector = Vector
matrix = Matrix
tensor_3 = Tensor3
tensor_4 = Tensor4
tensor = Tensor
