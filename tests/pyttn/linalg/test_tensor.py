
from pyttn.linalg.tensorExt import vector, matrix, tensor_3, tensor_4, tensor, available_backends
import pytest
import numpy as np
import os

os.environ["OMP_NUM_THREADS"] = "1"


@pytest.mark.parametrize(
    "N",
    [2, 8, 13, 12, 5])
def test_vector(N):
    for backend in available_backends():
        def run_test(dtype):
            m1 = np.random.uniform(size=(N))
            m2 = tensor(tensor(m1, dtype=dtype), dtype=dtype, backend=backend)

            m3 = np.array(tensor(m2, dtype=dtype))
            assert np.allclose(m1, m3)

            if dtype == np.complex128:
                assert m2.complex_dtype()
            else:
                assert not m2.complex_dtype()

            assert m2.ndim() == 1
            assert m2.shape(0) == N

            m2.clear()
            assert m2.shape(0) == 0

        run_test(np.float64)
        run_test(np.complex128)


"""
   .def("set_subblock", [](ttype &o, py::buffer &b)
"""


@pytest.mark.parametrize(
    "M, N",
    [(2, 2), (8, 8), (13, 11), (12, 15), (5, 3)])
def test_matrix(M, N):
    for backend in available_backends():

        def run_test(dtype):
            m1 = np.random.uniform(size=(M, N))
            m2 = tensor(tensor(m1, dtype=dtype), dtype=dtype, backend=backend)
            m3 = np.array(tensor(m2, dtype=dtype))
            assert np.allclose(m1, m3)

            if dtype == np.complex128:
                assert m2.complex_dtype()
            else:
                assert not m2.complex_dtype()

            m5 = m2.transpose([1, 0])@m2
            assert np.allclose(np.array(tensor(m5, dtype=dtype)), m1.T@m1)

            assert m2.ndim() == 2
            assert m2.shape(0) == M
            assert m2.shape(1) == N

            m4 = m2.transpose([1, 0])
            assert m4.shape(0) == N
            assert m4.shape(1) == M
            assert np.allclose(np.array(tensor(m4, dtype=dtype)), m1.T)

            m2.clear()
            assert m2.shape(0) == 0
            assert m2.shape(1) == 0

        run_test(np.float64)
        run_test(np.complex128)


@pytest.mark.parametrize(
    "M, N, L",
    [(2, 2, 4), (8, 8, 8), (13, 11, 6), (12, 15, 4), (5, 3, 2)])
def test_tensor_3(M, N, L):
    for backend in available_backends():

        def run_test(dtype):
            m1 = np.random.uniform(size=(M, N, L))
            m2 = tensor(tensor(m1, dtype=dtype), dtype=dtype, backend=backend)
            m3 = np.array(tensor(m2, dtype=dtype))
            assert np.allclose(m1, m3)

            if dtype == np.complex128:
                assert m2.complex_dtype()
            else:
                assert not m2.complex_dtype()

            assert m2.ndim() == 3
            assert m2.shape(0) == M
            assert m2.shape(1) == N
            assert m2.shape(2) == L

            m4 = m2.transpose([1, 0, 2])
            assert m4.shape(0) == N
            assert m4.shape(1) == M
            assert m4.shape(2) == L
            assert np.allclose(np.array(tensor(m4, dtype=dtype)), np.transpose(m1, [1, 0, 2]))

            m4 = m2.transpose([2, 0, 1])
            assert m4.shape(0) == L
            assert m4.shape(1) == M
            assert m4.shape(2) == N
            assert np.allclose(np.array(tensor(m4, dtype=dtype)), np.transpose(m1, [2, 0, 1]))

            m2.clear()
            assert m2.shape(0) == 0
            assert m2.shape(1) == 0
            assert m2.shape(2) == 0

        run_test(np.float64)
        run_test(np.complex128)


@pytest.mark.parametrize(
    "M, N, L, P",
    [(2, 2, 4, 2), (8, 8, 8, 8), (13, 11, 6, 3), (12, 15, 4, 5), (5, 3, 2, 4)])
def test_tensor_4(M, N, L, P):
    for backend in available_backends():

        def run_test(dtype):
            m1 = np.random.uniform(size=(M, N, L, P))
            m2 = tensor(tensor(m1,dtype=dtype), dtype=dtype, backend=backend)
            m3 = np.array(tensor(m2, dtype=dtype))
            assert np.allclose(m1, m3)

            if dtype == np.complex128:
                assert m2.complex_dtype()
            else:
                assert not m2.complex_dtype()

            assert m2.ndim() == 4
            assert m2.shape(0) == M
            assert m2.shape(1) == N
            assert m2.shape(2) == L
            assert m2.shape(3) == P

            m4 = m2.transpose([1, 0, 2, 3])
            assert m4.shape(0) == N
            assert m4.shape(1) == M
            assert m4.shape(2) == L
            assert m4.shape(3) == P

            assert np.allclose(np.array(tensor(m4, dtype=dtype)), np.transpose(m1, [1, 0, 2, 3]))

            m4 = m2.transpose([2, 0, 3, 1])
            assert m4.shape(0) == L
            assert m4.shape(1) == M
            assert m4.shape(2) == P
            assert m4.shape(3) == N
            assert np.allclose(np.array(tensor(m4, dtype=dtype)), np.transpose(m1, [2, 0, 3, 1]))

            m2.clear()
            assert m2.shape(0) == 0
            assert m2.shape(1) == 0
            assert m2.shape(2) == 0
            assert m2.shape(3) == 0

        run_test(np.float64)
        run_test(np.complex128)


@pytest.mark.parametrize("ndim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_copy_keeps_the_dtype_of_the_source(ndim, dtype):
    for backend in available_backends():
        src = tensor(np.random.uniform(size=(3,) * ndim), dtype=dtype, backend=backend)
        for build in (tensor, [vector, matrix, tensor_3, tensor_4][ndim - 1]):
            copy = build(src, backend=backend)
            assert copy.complex_dtype() == (dtype == np.complex128)
            np.testing.assert_array_equal(np.array(tensor(copy, dtype=dtype)), np.array(tensor(src, dtype=dtype)))
