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

from typing import Dict, List, Optional, Union

import numpy as np


class ResultsBuffer:
    """Pre-allocated storage for simulation results.

    Stores a ``t`` column, a ``maxchi`` column, and one column per observable. Results can be exported to HDF5.

    :param labels: Observable labels.
    :type labels: list[str]
    :param nrecords: Number of records to preallocate.
    :type nrecords: int
    :param dtype: Observable data type.
    :type dtype: type, optional
    :param grow: Whether a record past the preallocated size grows the buffer rather than raising. (Default: False)
    :type grow: bool, optional
    """

    def __init__(self, labels: List[str], nrecords: int, dtype=np.complex128, grow: bool = False):
        self.nrecords = nrecords
        self.grow = grow
        self.dtype = dtype
        self.count = 0
        self.t = np.zeros(nrecords)
        self.maxchi = np.zeros(nrecords)
        self.runtime = np.zeros(nrecords)
        self.data: Dict[str, np.ndarray] = {label: np.zeros(nrecords, dtype=dtype) for label in labels}

    def record(self, index: int, t: float, values: Dict[str, Union[float, complex]], maxchi: Optional[float] = None, runtime: Optional[float] = None) -> None:
        """Record measurements at a given index.
         
        :param index: Record index.
        :type index: int
        :param t: Time or step coordinate.
        :type t: float
        :param values: Observable values keyed by label.
        :type values: dict[str, float | complex]
        :param maxchi: Maximum bond dimension.
        :type maxchi: float, optional
        :param runtime: Current wall-clock time.
        :type runtime: float, optional              
        """
        if index >= self.nrecords:
            if not self.grow:
                raise IndexError(f"Record index {index} out of range for buffer of size {self.nrecords}.")
            self._grow_to(index + 1)

        self.t[index] = t
        if maxchi is not None:
            self.maxchi[index] = maxchi
        if runtime is not None:
            self.runtime[index] = runtime
        for label, value in values.items():
            if label not in self.data:
                raise KeyError(f"Unknown observable label '{label}'; expected one of {list(self.data.keys())}.")
            self.data[label][index] = value
        self.count = max(self.count, index + 1)

    def _grow_to(self, nrecords: int) -> None:
        """Grow every column geometrically so that it holds at least ``nrecords`` records."""
        capacity = max(nrecords, 2 * self.nrecords, 1)
        pad = capacity - self.nrecords
        self.t = np.concatenate((self.t, np.zeros(pad)))
        self.maxchi = np.concatenate((self.maxchi, np.zeros(pad)))
        self.runtime = np.concatenate((self.runtime, np.zeros(pad)))
        self.data = {label: np.concatenate((arr, np.zeros(pad, dtype=self.dtype))) for label, arr in self.data.items()}
        self.nrecords = capacity

    def as_dict(self) -> Dict[str, np.ndarray]:
        """Return all recorded data as a dictionary of numpy arrays.

        :return: Recorded columns keyed by name.
        :rtype: dict[str, np.ndarray]
        """
        result = {"t": self.t[: self.count], "maxchi": self.maxchi[: self.count], "runtime": self.runtime[: self.count]}        
        result.update({label: arr[: self.count] for label, arr in self.data.items()})
        return result

    def to_hdf5(self, fname: str, mode: str = "w", attrs: Optional[Dict[str, object]] = None) -> None:
        """Write recorded data to an HDF5 file.

        :param fname: Output filename.
        :type fname: str
        :param mode: HDF5 file mode., defaults to "w" (overwrite)
        :type mode: str, optional
        :param attrs: Optional file attributes.
        :type attrs: dict, optional
        """
        import h5py

        with h5py.File(fname, mode) as h5:
            for name, data in self.as_dict().items():
                h5.create_dataset(name, data=data)
            if attrs:
                for key, value in attrs.items():
                    h5.attrs[key] = value
