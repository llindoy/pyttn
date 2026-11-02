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

import numpy as np
import scipy

# Here we have not made use of any of the knowledge of the form of the A matrix
# This will be left as future updates.


def ESPRIT(Ct: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Implementation of the Estimation of Signal Parameters via Rotational Invariant Techniques (ESPRIT)
    method for decomposing a signal into the form

    .. math:
        C(t) \\approx \\sum_{k=1}^K w_k \\exp(-\\nu t)

    A. Paulraj, R. Roy, and T. Kailath, Proceedings of the IEEE 74, 1044 (1986).

    :param Ct: An array containing the values to be fit
    :type Ct: np.ndarray
    :param K: The set of support points used for interpolating the function
    :type K: np.ndarray

    :returns:
        - w(np.ndarray) - The weights in the decomposition
        - nu(np.ndarray) - The exponents in the decomposition
        - Ctfit(np.ndarray) - The function fit at the same points as the original Ct
    """

    # extract the frequencies in the signal using ESPRIT
    expnu = ESPRIT_frequencies(Ct, K)

    # construct the time dependence of each of the frequency signals
    ENU, Kn = np.meshgrid(expnu, np.arange(Ct.shape[0]))
    A = np.power(ENU, Kn)

    # extract the coupling constants by performing a laest squares fit
    weights = np.linalg.lstsq(A, Ct, rcond=None)[0]

    # now return the weights, exponents and fit correlation function
    return weights, -np.log(expnu), A @ weights


# Here we have not made use of any of the knowledge of the form of the Y matrix.
# This will seriously limit the number of points in Ct that can be efficiently
# fit using this approach.


def ESPRIT_frequencies(Ct: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Extract the frequencies to be used in the ESPRIT algorithm

    :param Ct: An array containing the values to be fit
    :type Ct: np.ndarray
    :param K: The set of support points used for interpolating the function
    :type K: np.ndarray

    :returns:
        - expnu(np.ndarray) - The exponential of the frequencies to be used in the ESPRIT decomposition
    """
    ndata = Ct.shape[0]
    T = (ndata + 1) // 2
    # Form a hankel matrix from the vector of Cts.  This gives us
    # T signal points measured on an array of T detectors
    Y = scipy.linalg.hankel(Ct[:T], Ct[T - 1 : -1])

    # extract the signal subspace from the detector measurements
    U, _, _ = np.linalg.svd(Y)
    Us = U[:, :K]

    # divide into two virtual sub arrays
    S1 = Us[: T - 1, :]
    S2 = Us[1:, :]

    # and use these sub arrays to extract the frequencies
    P = np.linalg.lstsq(S1, S2, rcond=None)[0]
    ls, _ = np.linalg.eig(P)
    return ls[np.argsort(np.abs(ls))[::-1]]

def _hankel_matvec_factory(c: np.ndarray, m: int, n: int):
    """FFT-accelerated matrix-vector products for the Hankel matrix :math:`Y_{ij} = c_{i+j}`.

    The product :math:`(Yx)_i = \\sum_j c_{i+j} x_j` is a correlation, evaluated as a
    single length-:math:`L` FFT convolution, so both :math:`Yx` and :math:`Y^H x` cost
    :math:`O(L\\log L)` with :math:`L = m + n - 1` rather than the :math:`O(mn)` of a
    dense product - the structure exploitation the dense-SVD implementation above
    explicitly leaves on the table.

    :param c: The defining sequence of the Hankel matrix, of length at least m + n - 1
    :type c: np.ndarray
    :param m: The number of rows
    :type m: int
    :param n: The number of columns
    :type n: int
    :return: A pair of callables evaluating Y @ x and Y^H @ x
    :rtype: tuple[Callable, Callable]
    """
    L = int(2 ** np.ceil(np.log2(m + n - 1)))
    cf = np.fft.fft(c[: m + n - 1], L)

    def matvec(x):
        x = np.ravel(x)
        xf = np.fft.fft(x[::-1], L)
        full = np.fft.ifft(cf * xf)
        return full[n - 1 : n - 1 + m]

    cfc = np.fft.fft(np.conj(c[: m + n - 1]), L)

    def rmatvec(x):
        # (Y^H x)_j = sum_i conj(c_{i+j}) x_i: the same correlation with conj(c)
        # and the roles of the row and column dimensions exchanged
        x = np.ravel(x)
        xf = np.fft.fft(x[::-1], L)
        full = np.fft.ifft(cfc * xf)
        return full[m - 1 : m - 1 + n]

    return matvec, rmatvec


def fast_ESPRIT_frequencies(Ct: np.ndarray, K: int, tol: float = 0.0) -> np.ndarray:
    """Extract the ESPRIT frequencies using a partial SVD of the Hankel matrix.

    Follows the fast-ESPRIT approach of Potts and Tasche (Appl. Numer. Math. 88, 31
    (2015)): only the K leading left singular vectors of the Hankel matrix are
    required to span the signal subspace, so a Lanczos partial SVD driven by
    FFT-accelerated Hankel products replaces the full dense SVD, reducing the cost
    from :math:`O(N^3)` to :math:`O(NK\\log N)` per fit.  The remaining rotational
    invariance steps are identical to :func:`ESPRIT_frequencies`.

    :param Ct: An array containing the values to be fit
    :type Ct: np.ndarray
    :param K: The number of exponential terms
    :type K: int
    :param tol: The Lanczos singular value tolerance, defaults to 0 (machine precision)
    :type tol: float, optional
    :returns:
        - expnu(np.ndarray) - The exponential of the frequencies to be used in the ESPRIT decomposition
    """
    from scipy.sparse.linalg import LinearOperator, svds

    ndata = Ct.shape[0]
    T = (ndata + 1) // 2
    m, n = T, ndata - T + 1

    if K >= min(m, n) - 1:
        # the partial solver needs k < min(shape); tiny problems go dense
        return ESPRIT_frequencies(Ct, K)

    matvec, rmatvec = _hankel_matvec_factory(Ct, m, n)
    Y = LinearOperator((m, n), matvec=matvec, rmatvec=rmatvec, dtype=np.complex128)
    # a fixed random_state makes the iterative solver's start vector, and so the fit, reproducible
    U, _, _ = svds(Y, k=K, tol=tol, random_state=np.random.default_rng(0))
    # svds returns singular values ascending; order is irrelevant for the subspace
    Us = U

    S1 = Us[: m - 1, :]
    S2 = Us[1:, :]
    P = np.linalg.lstsq(S1, S2, rcond=None)[0]
    ls, _ = np.linalg.eig(P)
    return ls[np.argsort(np.abs(ls))[::-1]]


def fast_ESPRIT(Ct: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ESPRIT decomposition of :func:`ESPRIT` computed with the fast partial-SVD
    frequency extraction of :func:`fast_ESPRIT_frequencies`; identical output
    conventions.

    :param Ct: An array containing the values to be fit
    :type Ct: np.ndarray
    :param K: The number of exponential terms
    :type K: int
    :returns:
        - w(np.ndarray) - The weights in the decomposition
        - nu(np.ndarray) - The exponents in the decomposition
        - Ctfit(np.ndarray) - The function fit at the same points as the original Ct
    """
    expnu = fast_ESPRIT_frequencies(Ct, K)
    ENU, Kn = np.meshgrid(expnu, np.arange(Ct.shape[0]))
    A = np.power(ENU, Kn)
    weights = np.linalg.lstsq(A, Ct, rcond=None)[0]
    return weights, -np.log(expnu), A @ weights
