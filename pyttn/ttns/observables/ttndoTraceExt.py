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

from pyttn.ttnpp import ttndo_trace_complex, ttn_complex

try:
    from pyttn.ttnpp import ttndo_trace_real, ttn_real

    _use_real_ttndo_trace = True

except ImportError:
    _use_real_ttndo_trace = False


class TTNDOTrace(metaclass=ABCMeta):
    """A class defining the general interface for the pybind11 wrappers generated for the ttndo_trace object.  These wrapper classes are
    :class:`ttndo_trace_complex` and :class:`ttndo_trace_real` (with the real variant only present if the pybind11 wrapper has been built with
    support for real valued TTNs).  A ttndo_trace object evaluates Tr[rho] (or Tr[O rho] for a single-mode operator O) for a ttn constructed
    with ttndo=True - a root joining two mirrored "standard"/"tilde" subtrees.  There is no separate trace state needed, unlike the "paired"
    Liouville-space representation."""

    def __new__(
        cls,
        *args,
        dtype: Optional[Union[float, complex, np.float64, np.complex128]] = np.complex128,
        backend: str = 'blas',
        **kwargs,
    ) -> "TTNDOTrace":
        """A factory method for constructing an object used for evaluating Tr[rho] (or Tr[O rho]) from a ttndo. If this function is passed a
        ttndo ttn object it uses this to construct a TTNDOTrace suitable for evaluating traces of this class.  Otherwise this constructs an
        empty TTNDOTrace object with the required dtype.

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
            if isinstance(args[0], ttn_complex):
                return ttndo_trace_complex(*args, **kwargs)
            elif _use_real_ttndo_trace and isinstance(args[0], ttn_real):
                return ttndo_trace_real(*args, **kwargs)
            else:
                raise RuntimeError("Invalid dtype for TTNDOTrace")
        else:
            if backend == 'blas':
                if dtype == np.complex128 or dtype is complex:
                    return ttndo_trace_complex(**kwargs)
                elif _use_real_ttndo_trace and (dtype == np.float64 or dtype is float):
                    return ttndo_trace_real(**kwargs)
                else:
                    raise RuntimeError("Invalid dtype for TTNDOTrace")
            else:
                raise RuntimeError("Invalid backend for TTNDOTrace")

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


TTNDOTrace.register(ttndo_trace_complex)
if _use_real_ttndo_trace:
    TTNDOTrace.register(ttndo_trace_real)

ttndo_trace = TTNDOTrace
