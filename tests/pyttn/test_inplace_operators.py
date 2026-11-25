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

import numpy as np

from pyttn import SOP, ms_ttn, ntreeBuilder, sOP, sSOP, system_modes, tls_mode, ttn

# Python's in-place operators must scale the object they are applied to and leave the name bound to it, so that an
# alias taken before the operation sees the same object afterwards.


def _sop():
    H = SOP(2)
    H += sOP("sx", 0)
    H += sOP("sz", 0) * sOP("sz", 1)
    return H


def _dense(H):
    sysinf = system_modes(2)
    for i in range(2):
        sysinf[i] = tls_mode()
    return np.array(H.todense(sysinf))


def test_sop_inplace_ops_keep_the_object():
    H = _sop()
    ref = _dense(H)
    G = H
    G *= 1j
    assert G is H
    np.testing.assert_allclose(_dense(H), 1j * ref, atol=1e-14)
    G *= -1j
    assert G is H
    np.testing.assert_allclose(_dense(H), ref, atol=1e-14)
    G /= 2.0
    assert G is H
    np.testing.assert_allclose(_dense(H), 0.5 * ref, atol=1e-14)
    G += sOP("sx", 1)
    assert G is H


def test_ssop_inplace_ops_keep_the_object():
    S = sSOP(sOP("sx", 0))
    T = S
    T *= 2.0
    assert T is S
    T += sOP("sz", 1)
    assert T is S


def test_ttn_inplace_ops_keep_the_object_and_scale():
    A = ttn(ntreeBuilder.mps_tree([2] * 4, 2), dtype=np.complex128)
    A.random()
    A.normalise()
    B = A
    B *= 2.0
    assert B is A
    np.testing.assert_allclose(A.norm(), 2.0, rtol=1e-12)
    B /= 4.0
    assert B is A
    np.testing.assert_allclose(A.norm(), 0.5, rtol=1e-12)


def test_ms_ttn_inplace_division_divides():
    A = ms_ttn(2, ntreeBuilder.mps_tree([2] * 4, 2), dtype=np.complex128)
    A.random()
    A.normalise()
    B = A
    B *= 4.0
    assert B is A
    np.testing.assert_allclose(A.norm(), 4.0, rtol=1e-12)
    B /= 2.0
    assert B is A
    np.testing.assert_allclose(A.norm(), 2.0, rtol=1e-12)
