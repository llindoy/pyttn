import numpy as np
import pytest

from pyttn._bound_classes import construct, of_dtype


class _Bound:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class _Complex(_Bound):
    pass


class _Real(_Bound):
    pass


class _CudaComplex(_Bound):
    def backend(self):
        return "cuda"


_TABLE = {("blas", True): _Complex, ("blas", False): _Real, ("cuda", True): _CudaComplex}


@pytest.mark.parametrize("dtype, cls", [(np.complex128, _Complex), (complex, _Complex), (np.float64, _Real), (float, _Real)])
def test_construct_selects_the_class_of_dtype(dtype, cls):
    obj = construct(_TABLE, "blas", (1, 2), {"k": 3}, dtype, "x")
    assert type(obj) is cls and obj.args == (1, 2) and obj.kwargs == {"k": 3}


def test_construct_copies_keep_or_promote_the_dtype():
    assert type(construct(_TABLE, "blas", (_Complex(),), {}, np.float64, "x")) is _Complex
    assert type(construct(_TABLE, "blas", (_Real(),), {}, np.float64, "x")) is _Real
    assert type(construct(_TABLE, "blas", (_Real(),), {}, np.complex128, "x")) is _Complex


def test_construct_without_a_real_class_is_complex():
    assert type(construct(_TABLE, "cuda", (), {}, np.float64, "x")) is _CudaComplex
    assert of_dtype(_TABLE, "cuda", False) is _CudaComplex
    assert of_dtype(_TABLE, "blas", False) is _Real


def test_construct_infers_the_backend_of_the_first_argument_with_one():
    assert type(construct(_TABLE, None, (1, _CudaComplex()), {}, np.complex128, "x")) is _CudaComplex
    assert type(construct(_TABLE, None, (1,), {}, np.complex128, "x")) is _Complex


def test_construct_rejects_unknown_dtype_and_backend():
    with pytest.raises(RuntimeError, match="Invalid dtype for x"):
        construct(_TABLE, "blas", (), {}, np.int32, "x")
    with pytest.raises(RuntimeError, match="Invalid backend type for x"):
        construct(_TABLE, "metal", (), {}, np.complex128, "x")
