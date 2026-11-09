"""Wrapper of the Orthogonal Vector functionality"""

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

from pyttn._bound_classes import bound_classes
from pyttn.linalg.randomEngineExt import RandomEngine
from pyttn.linalg.tensorExt import Matrix, Vector

_ORTHOGONAL_VECTOR = bound_classes("orthogonal_vector", "linalg")


def _orthogonal_vector(a):
    """Return the orthogonal_vector class of a matrix's backend and dtype."""
    cls = _ORTHOGONAL_VECTOR.get((a.backend(), a.complex_dtype()))
    if cls is None:
        raise RuntimeError("Invalid backend detected")
    return cls


class OrthogonalVector:
    @staticmethod
    def pad_random(a: Matrix, i: int, rng: RandomEngine) -> None:
        """Pad the columns of the matrix starting at row index i with random vectors that are set to be orthogonal to all
        current vectors using Gram schmidt

        :param a: A matrix that will have all rows including the ith padded with random orthogonal vectors
        :type a: Matrix
        :param i: The starting index of the vector to be padded with random variables
        :type i: int
        :param rng: The random number object used for generating the random vectors
        :type rng: RandomEngine
        """

        if rng.backend() != a.backend():
            raise RuntimeError(
                "Failed to pad random vectors on matrix.  The matrix and random engine object do not have the same backend."
            )

        _orthogonal_vector(a).pad_random(a, i, rng)

    @staticmethod
    def generate(a: Matrix, rng: RandomEngine) -> Vector:
        """Generate a new matrix with random orthogonal rows that are also orthogonal to the rows of matrix a

        :param a: A matrix that will have all rows including the ith padded with random orthogonal vectors
        :type a: Matrix
        :param rng: The random number object used for generating the random vectors
        :type rng: RandomEngine
        :return: A newly generated matrix with random orthogonal rows that are also orthogonal to all rows of matrix a
        :rtype: Vector

        """
        if rng.backend() != a.backend():
            raise RuntimeError(
                "Failed to pad random vectors on matrix.  The matrix and random engine object do not have the same backend."
            )

        return _orthogonal_vector(a).generate(a, rng)
        
    @staticmethod
    def orthogonalize_and_compact(occupied: Matrix, candidates: Matrix, n: int) -> int:
        """Orthonormalise the first n rows of candidates in order against occupied and each other, compacting the independent rows to the front and zeroing the rest.

        :param occupied: A matrix with orthonormal rows
        :type occupied: Matrix
        :param candidates: A matrix whose first n rows are orthonormalised in place
        :type candidates: Matrix
        :param n: The number of candidate rows
        :type n: int
        :return: The number of independent candidates
        :rtype: int
        """
        if occupied.backend() != candidates.backend():
            raise RuntimeError("Failed to orthogonalise the candidates.  The two matrices do not have the same backend.")
        return _orthogonal_vector(candidates).orthogonalize_and_compact(occupied, candidates, n)

    @staticmethod
    def fill_random(a: Matrix, rng: RandomEngine) -> None:
        """Fill a matrix with random orthogonal vectors

        :param a: The matrix to fill
        :type a: Matrix
        :param rng: The random number object used for generating the random vectors
        :type rng: RandomEngine
        """

        return OrthogonalVector.pad_random(a, 0, rng)

orthogonal_vector = OrthogonalVector