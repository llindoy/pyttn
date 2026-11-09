# This files is part of the pyTTN package.
#(C) Copyright 2025 NPL Management Limited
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

from pyttn._bound_classes import bound_classes, is_instance, of_dtype, register

from .msttnExt import is_ms_ttn
from .ttnExt import ttn

_MS_TTN_SLICE = bound_classes("ms_ttn_slice")


def is_ms_ttn_slice(A) -> bool:
    """A function for determining whether a given object is a multiset ttn

    :param A: The object to test
    :returns: Whether or not the object is a ms_ttn
    :rtype: bool
    """
    return is_instance(A, _MS_TTN_SLICE)


def _msttn_slice(A, *args):
    """Construct the slice class of an ms_ttn's backend and dtype."""
    if not is_ms_ttn(A) or (A.backend(), True) not in _MS_TTN_SLICE:
        raise RuntimeError("Invalid arguments for msttn_slice")
    return of_dtype(_MS_TTN_SLICE, A.backend(), A.complex_dtype())(A, *args)


class msttnSlice(metaclass=ABCMeta):
    """Class for handling multiset tree tensor network state operator
    """   
    def __new__(cls, *args) -> 'msttnSlice':
        """Factory function for constructing a multiset tree tensor network state operator

        :param `*args`: Variable length list of arguments. This function can handle two possible lists of arguments

            - Default construct a multiset TTN object
            - slice (:class:`msttnSlice`), index (int) - Copy construct a multiset TTN slice object
            - msttn (:class:`multiset_ttn`), index (int) - Construct a multiset TTN slice as a slice of a given multiset ttn

        :returns: The Multiset Tree Tensor Network State Slice object
        :rtype: `msttnSlice`
        """   
        if len(args) == 1 or (len(args) == 2 and isinstance(args[1], int)):
            return _msttn_slice(*args)
        else:
            raise RuntimeError("Invalid arguments for msttnSlice constructor.")

    @abstractmethod
    def assign(self, tree : ttn):
        """Assign the value in the multiset ttn slice object from a ttn object

        :param tree: ttn
        :type tree: ttn
        """
        pass   
    
    @abstractmethod
    def complex_dtype(self):
        """Return the data type stored in the multiset ttn slice

        :returns: dtype
        :rtype: {np.complex128 or np.float64}
        """
        pass

    @property
    @abstractmethod
    def dtype(self) -> np.dtype:
        """
        Returns the NumPy dtype of the underlying ttn representation.

        This corresponds to the scalar type used internally, e.g.
        ``np.float64`` or ``np.complex128``.

        :return: The dtype of the operator
        :rtype: numpy.dtype
        """
        pass

    @abstractmethod
    def backend(self) -> str:
        """Returns a string labelling the backend of the multiset ttn slice object

        :returns: backend label
        :rtype: str
        """
        pass

    @abstractmethod
    def nset(self):
        """
        :returns: The number of set variables for the multiset TTN slice.  Here it is one
        :rtype: int
        """
        pass

register(msttnSlice, _MS_TTN_SLICE)

ms_ttn_slice = msttnSlice
multiset_ttn_slice = msttnSlice
