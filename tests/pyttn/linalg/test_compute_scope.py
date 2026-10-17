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

"""pyttn.compute_scope and the host/device validity of cuda tensors."""

import numpy as np
import pytest

import pyttn

pytestmark = pytest.mark.skipif("cuda" not in pyttn.available_backends(), reason="cuda backend not available in this build")


def _matrix(seed=0, n=6):
    """A random complex n x n numpy matrix."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))


def _cuda(a):
    """A cuda matrix holding a."""
    from pyttn.ttnpp.cuda import linalg as cula

    return cula.matrix_complex(a)


def _to_numpy(t):
    """The contents of cuda matrix t, read on the active side."""
    from pyttn.ttnpp import linalg as la

    return np.array(la.matrix_complex(t))


def test_device_tensor_is_valid_on_device():
    t = _cuda(_matrix())
    assert t.is_valid_on("device")
    assert not t.is_valid_on("host")
    assert t.is_valid_on(pyttn.compute_side.device)


def test_host_read_mirrors_to_host():
    a = _matrix()
    t = _cuda(a)
    with pyttn.compute_scope("host"):
        b = _to_numpy(t)
    np.testing.assert_array_equal(b, a)
    assert t.is_valid_on("host")
    assert t.is_valid_on("device")


def test_host_write_is_host_only_until_read_on_device():
    a = _matrix()
    with pyttn.compute_scope("host"):
        t = _cuda(a)
    assert t.is_valid_on("host")
    assert not t.is_valid_on("device")

    np.testing.assert_array_equal(_to_numpy(t), a)
    assert t.is_valid_on("device")
    assert t.is_valid_on("host")


def test_nested_scopes_restore_the_outer_side():
    assert pyttn.active_compute_side() == "device"
    with pyttn.compute_scope("host"):
        assert pyttn.active_compute_side() == "host"
        with pyttn.compute_scope(pyttn.compute_side.device) as inner:
            assert inner.side == "device"
            assert pyttn.active_compute_side() == "device"
            t = _cuda(_matrix())
        assert pyttn.active_compute_side() == "host"
        u = _cuda(_matrix())
    assert pyttn.active_compute_side() == "device"
    assert t.is_valid_on("device") and not t.is_valid_on("host")
    assert u.is_valid_on("host") and not u.is_valid_on("device")


def test_host_product_matches_device_product():
    a = _cuda(_matrix(1))
    b = _cuda(_matrix(2))
    on_device = a @ b
    with pyttn.compute_scope("host"):
        on_host = a @ b
    assert on_device.is_valid_on("device") and not on_device.is_valid_on("host")
    assert on_host.is_valid_on("host") and not on_host.is_valid_on("device")

    expected = _matrix(1) @ _matrix(2)
    np.testing.assert_allclose(_to_numpy(on_host), _to_numpy(on_device), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_to_numpy(on_host), expected, rtol=1e-12, atol=1e-12)


def test_invalid_side_is_rejected():
    with pytest.raises(ValueError):
        pyttn.compute_scope("gpu")
    with pytest.raises(ValueError):
        _cuda(_matrix()).is_valid_on("gpu")


def test_scopes_must_exit_in_reverse_order():
    outer = pyttn.compute_scope("host")
    inner = pyttn.compute_scope("device")
    outer.__enter__()
    inner.__enter__()
    try:
        with pytest.raises(RuntimeError):
            outer.__exit__(None, None, None)
        assert pyttn.active_compute_side() == "device"
    finally:
        inner.__exit__(None, None, None)
        outer.__exit__(None, None, None)
    assert pyttn.active_compute_side() == "device"
    assert not outer.active() and not inner.active()
