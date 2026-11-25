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

from pyttn._bound_classes import bound_classes, register
from pyttn.ttns.algorithms._state_kind import state_kind

_RDMS = bound_classes("rdm")

class RDM(metaclass=ABCMeta):
    """The interface of the bound reduced density matrix classes :class:`rdm_complex` and :class:`rdm_real`, the latter only in builds with real valued TTNs."""

    def __new__(
        cls,
        *args,
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = np.complex128,
        **kwargs,
    ) -> "RDM":
        """Construct an RDM with buffers sized for the given TTN, or an empty one of the given dtype when there is none.

        :param A: A variable length list of arguments. Valid options are

            - none - in this case we call the default constructor of the rdm class to construct an empty rdm object.
            - **A** (:class:`ttn` ) - A TTN to define the topology and size of buffers needed to evaluate the tensor network.bra,
        
        :param dtype: The type to be stored in the rdm object object.  This is ignored if the a TTN object is passed in the first argument.
        :type dtype: {np.float64, np.complex128}, optional
        :param `**kwargs`: A dictionary containing optional input arguments.
        
            - **two_body** (bool, optional) - Whether or not the buffers for computing two-body RDMs should be allocated
            - **backend** (str, optional) - The backend used to define the RDM object.  This is only used if no args are passed.
        :returns: The RDM object
        :rtype: RDM
        """

        if args:
            rdm_type = _RDMS.get((args[0].backend(), args[0].complex_dtype())) if state_kind(args[0]) else None
            if rdm_type is None:
                raise RuntimeError("Invalid dtype for RDM")
            return rdm_type(*args, **kwargs)
        if 'backend' not in kwargs:
            raise Exception("No backend defined when creating RDM object")
        backend = kwargs['backend']
        if (backend, True) not in _RDMS:
            raise RuntimeError("Invalid backend for RDM")
        is_complex = bool(dtype == np.complex128 or dtype is complex)
        rdm_type = _RDMS.get((backend, is_complex)) if is_complex or dtype == np.float64 or dtype is float else None
        if rdm_type is None:
            raise RuntimeError("Invalid dtype for RDM")
        return rdm_type(**kwargs)

    @abstractmethod
    def assign(self, o):
        """Assign the value of this rdm object from another rdm object

        :param o: The other RDM object
        :type o: RDM
        """
        pass

    @abstractmethod
    def clear(self):
        "Clear and deallocate all internal buffers of the rdm object"
        pass

    @abstractmethod
    def resize(self, *args, **kwargs):
        """Resize the rdm object to fit the required wavefunctions

        :param `*args`: A variable length list of arguments. Valid options are

            - **A** (:class:`ttn` or :class:`ms_ttn`) - A TTN to define the topology and size of buffers needed to evaluate the tensor network.
            - **A** (:class:`ttn` or :class:`ms_ttn`), **B** (:class:`ttn` or :class:`ms_ttn`) - Two TTNs with the same topology defining the size of the bra and ket respectively.

        :param `**kwargs`: A dictionary containing optional input arguments.

            - **two_body** (int, optional) - Whether or not to allocate buffers needed to compute 2 rdm
        """
        pass

    @abstractmethod
    def _call_(self, A, *args, use_sparsity=True):
        """Function for evaluating the inner product of tensor network states with rdm objects

        :param `*args`: A variable length list of arguments. See below for a list of valid arguments.


        """
        pass

register(RDM, _RDMS)

rdm = RDM