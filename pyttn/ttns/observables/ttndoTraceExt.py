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
from typing import Optional, Union

import numpy as np

from pyttn._bound_classes import bound_classes, register
from pyttn.ttns.algorithms._state_kind import state_kind

_TTNDO_TRACES = bound_classes("ttndo_trace")


class TTNDOTrace(metaclass=ABCMeta):
    """A class for evaluating Tr[rho] (or Tr[O rho]) from a ttndo."""

    def __new__( cls, *args, dtype: Optional[Union[float, complex, np.float64, np.complex128]] = np.complex128, backend: str = 'blas', **kwargs,) -> "TTNDOTrace":
        """A factory method for constructing an object used for evaluating Tr[rho] (or Tr[O rho]) from a ttndo. 

        :param `*args`: A variable length list of arguments. Valid options are
            - none - in this case we call the default constructor to construct an empty ttndo_trace object.
            - **A** (:class:`ttn`) - A ttn (constructed with ``ttndo=True``) defining the topology and size of buffers needed.

        :param dtype: The type to be stored in the ttndo_trace object.  This is ignored if a ttn object is passed in the first argument.
        :type dtype: {np.float64, np.complex128}, optional
        :param backend: The backend to be used by the ttndo_trace object.  This is ignored if a ttn object is passed in the first argument
        :type backend: str
        :param `**kwargs`: A dictionary containing optional input arguments.

            - **nbuffers** (int, optional) - The number of buffers to allocate.
            - **use_capacity** (bool, optional) - Whether or not to use the capacity of the ttn to determine the size of the buffers.
        :returns: The TTNDOTrace object
        :rtype: TTNDOTrace
        """

        if args:
            trace = _TTNDO_TRACES.get((args[0].backend(), args[0].complex_dtype())) if state_kind(args[0]) == "dense" else None
            if trace is None:
                raise RuntimeError("Invalid dtype for TTNDOTrace")
            return trace(*args, **kwargs)
        if (backend, True) not in _TTNDO_TRACES:
            raise RuntimeError("Invalid backend for TTNDOTrace")
        is_complex = bool(dtype == np.complex128 or dtype is complex)
        trace = _TTNDO_TRACES.get((backend, is_complex)) if is_complex or dtype == np.float64 or dtype is float else None
        if trace is None:
            raise RuntimeError("Invalid dtype for TTNDOTrace")
        return trace(**kwargs)

    @abstractmethod
    def assign(self, o):
        """Assign the value of this ttndo_trace object from another ttndo_trace object

        :param o: The other TTNDOTrace object
        :type o: TTNDOTrace
        """
        pass

    @abstractmethod
    def clear(self):
        "Clear and deallocate all internal buffers of the ttndo_trace object"
        pass

    @abstractmethod
    def resize(self, *args, **kwargs):
        """Resize the ttndo_trace object to fit the required ttndo

        :param `*args`: A variable length list of arguments. Valid options are

            - **A** (:class:`ttn`) - A ttndo ttn defining the topology and size of buffers needed.

        :param `**kwargs`: A dictionary containing optional input arguments.

            - **nbuffers** (int, optional) - The number of buffers to allocate.
            - **use_capacity** (bool, optional) - Whether or not to use the capacity of the ttn to determine the size of the buffers.
        """
        pass


register(TTNDOTrace, _TTNDO_TRACES)

ttndo_trace = TTNDOTrace
