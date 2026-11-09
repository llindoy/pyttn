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

from pyttn._bound_classes import bound_classes, construct, register
from pyttn.ttnpp import system_modes
from pyttn.ttns.sop.sSOPExt import sNBO, sOP, sPOP

_PRODUCT_OPERATOR = bound_classes("product_operator")


class ProductOperator(metaclass=ABCMeta):
    """A class for handling product operators."""

    def __new__(
        cls,
        h: Union[sOP, sPOP, sNBO],
        sysinf: system_modes,
        *args,
        dtype: Optional[
            Union[float, complex, np.float64, np.complex128]
        ] = np.complex128,
        backend: str = "blas",
        use_sparse: bool = True,
    ) -> "ProductOperator":
        """Function for constructing a ProductOperator

        :param h: The product operator representation of the Hamiltonian
        :type h: Union[sOP, sPOP, sNBO]
        :param sysinf: The composition of the system defining the default dictionary to be considered for each node
        :type sysinf: system_modes
        :type ``*args``: Variable length list of arguments. Valid options are:

            - Empty: Build the product operator using the default operator dictionaries
            - opdict (:class:`operator_dictionary`): Build the product operator using a user defined operator dictionary

        :param dtype: The internal variable type for the product operator.(Default: np.complex128)
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The computational backend to use for the product operator  (Default: "blas")
        :type backend: {"blas", "cuda"}, optional
        :param use_sparse: Whether or not to use sparse matrix representations of operators, defaults to True
        :type use_sparse: bool, optional  
        """
        return construct(_PRODUCT_OPERATOR, backend, (h, sysinf, *args), {"use_sparse": use_sparse}, dtype, "ProductOperator")

    @abstractmethod
    def initialise(self, op: Union[sOP, sPOP, sNBO], sysinf: system_modes, *args, use_sparse: bool = True):
        """Initialise the ProductOperator object given a sOP and system_modes information

        :param op: The product operator representation of the Hamiltonian
        :type op: Union[sOP, sPOP, sNBO]
        :param sysinf: The information about the system degrees of freedom
        :type sysinf: system_modes
        :type ``*args``: Variable length list of arguments. Valid options are:

            - Empty: Build the product operator using the default operator dictionaries
            - opdict (:class:`operator_dictionary`): Build the product operator using a user defined operator dictionary

        :param use_sparse: Whether or not to use sparse matrix representations of operators, defaults to True
        :type use_sparse: bool, optional
        """
        pass

    @abstractmethod
    def assign(self, o: "ProductOperator"):
        """Assign the value of the product operator from another 

        :param o: The product operator to copy into this one
        :type o: ProductOperator
        """
        pass

    @abstractmethod
    def complex_dtype(self) -> bool:
        """Returns whether or not the ProductOperator is storing a complex valued dtype

        :return: whether or not the ProductOperator is storing a complex valued dtype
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
    def __copy__(self):
        """Function implementing shallow copy of the ProductOperator object"""
        pass

    @abstractmethod
    def __deepcopy__(self, memo):
        """Function implementing deep copy of the ProductOperator object"""
        pass

    @abstractmethod
    def __str__(self) -> str:
        """Return the string representation of the ProductOperator object

        :return: The string representation of the ProductOperator
        :rtype: str
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the ProductOperator

        :return: The backend type of the object
        :rtype: str
        """
        pass

    @abstractmethod
    def clear(self):
        """Clear and deallocate all internal buffers of the ttn"""
        pass

    @abstractmethod
    def nmodes(self) -> int:
        """
        :returns: The number of modes the product operator acts on
        :rtype: int
        """
        pass

register(ProductOperator, _PRODUCT_OPERATOR)

product_operator = ProductOperator
