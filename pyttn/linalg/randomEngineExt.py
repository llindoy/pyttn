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

from pyttn._bound_classes import backend_modules

_MODULES = backend_modules("linalg")


class RandomEngine(metaclass=ABCMeta):
    def __new__(cls, backend: str = "blas"):
        """Create a new random engine object associated with a given linear algebra backend

        :param backend: The backend to use for the created random engine object, defaults to "blas"
        :type backend: str, optional
        :return: The random engine object
        :rtype: RandomEngine
        """
        if backend not in _MODULES:
            raise RuntimeError("Backend not recognised.")
        return _MODULES[backend].random_engine()

    @abstractmethod
    def backend(self) -> str:
        """Returns the backend type of the C++ random number generator.

        :return: The backend type of the object
        :rtype: str
        """
        pass


for _mod in _MODULES.values():
    RandomEngine.register(_mod.random_engine)

random_engine = RandomEngine
