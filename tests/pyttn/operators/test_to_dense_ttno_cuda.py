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

import os

os.environ["OMP_NUM_THREADS"] = "1"

import sys

import numpy as np
import pytest

from pyttn import SOP, boson_mode, matrix_element, ntreeBuilder, sOP, sop_operator, system_modes, ttn
from pyttn import to_dense_ttno, to_sparse_ttno

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend_utils import assert_scalars_agree, identical_states, requires_cuda  # noqa: E402

# Operators carrying a dense section on the gpu.  ttn_to_sop() is blas-only, so
# to_dense_ttno() is how a dense section is reached on cuda: it converts an
# ordinary sparse sop_operator, which exists on both backends.
#
# A dense section drives two *different* code paths, and they must both be covered:
#   * the environment builders (sop_environment_traits), which matrix_element uses;
#   * sop_ttn_contraction's add_dense_block, which the contraction path (op @ A, and hence
#     ttnExpression) uses.  On cuda that is a dedicated kernel, so a test that only calls
#     matrix_element leaves it entirely unexercised.

N = 6
DIMS = [3] * N


def _model():
    sysinf = system_modes(N)
    for i in range(N):
        sysinf[i] = boson_mode(DIMS[i])
    sop = SOP(N)
    for i in range(N):
        sop += 0.7 * sOP("n", i)
    for i in range(N - 1):
        sop += 0.35 * (sOP("a", i) * sOP("adag", i + 1) + sOP("adag", i) * sOP("a", i + 1))
    return sysinf, sop


def _states(chi=8, seed=3):
    """The same state on every backend - see backend_utils.identical_states for why
    A.random() cannot be used for a cross-backend comparison."""
    return identical_states(ntreeBuilder.mps_tree(DIMS, chi), seed=seed)


def _expectations(backend, states=None):
    """<A|H|A> for the sparse operator, its dense form, and the dense->sparse round trip."""
    sysinf, sop = _model()
    A = (states if states is not None else _states())[backend]
    mel = matrix_element(A, nbuffers=1)

    H_sparse = sop_operator(sop, A, sysinf)
    H_dense = to_dense_ttno(H_sparse)
    H_round = to_sparse_ttno(H_dense)

    return (
        complex(mel(H_sparse, A)),
        complex(mel(H_dense, A)),
        complex(mel(H_round, A)),
    )


def test_dense_matches_sparse_cpu():
    """Baseline: on the cpu the dense section reproduces the sparse operator."""
    e_sparse, e_dense, e_round = _expectations("blas")
    assert abs(e_dense - e_sparse) < 1e-10, f"dense {e_dense} != sparse {e_sparse}"
    assert abs(e_round - e_sparse) < 1e-10, f"round trip {e_round} != sparse {e_sparse}"
    # the operator is not trivial - otherwise the comparison proves nothing
    assert abs(e_sparse) > 1e-3


@requires_cuda
def test_dense_matches_sparse_cuda():
    """The same identity must hold on the gpu, which needs the cuda add_dense_block."""
    e_sparse, e_dense, e_round = _expectations("cuda")
    assert abs(e_dense - e_sparse) < 1e-10, f"cuda dense {e_dense} != cuda sparse {e_sparse}"
    assert abs(e_round - e_sparse) < 1e-10, f"cuda round trip {e_round} != cuda sparse {e_sparse}"


@requires_cuda
def test_dense_expectation_cuda_matches_cpu():
    """And the gpu must agree with the cpu value, not merely be self-consistent.

    Both backends are given byte-identical states, so any deviation is the operator's.
    """
    states = _states()
    cpu = _expectations("blas", states)
    gpu = _expectations("cuda", states)
    assert_scalars_agree(cpu, gpu, 1e-10, "to_dense_ttno expectation values")


def _contracted_norms(backend, states=None):
    """<B|B> for B = H|A>, via the contraction path, for the sparse and dense operator forms."""
    sysinf, sop = _model()
    A = (states if states is not None else _states())[backend]

    H_sparse = sop_operator(sop, A, sysinf)
    H_dense = to_dense_ttno(H_sparse)

    out = []
    for H in (H_sparse, H_dense):
        B = H @ A
        out.append(complex(matrix_element(B, nbuffers=1)(B, B)))
    return out


def test_dense_section_contraction_path_cpu():
    """op @ A goes through sop_ttn_contraction's add_dense_block, not the environment
    builders that matrix_element uses - a separate code path needing its own coverage."""
    sparse, dense = _contracted_norms("blas")
    assert abs(dense - sparse) < 1e-10, f"dense {dense} != sparse {sparse}"
    assert abs(sparse) > 1e-3


@requires_cuda
def test_dense_section_contraction_path_cuda():
    """The cuda add_dense_block is a hand-written kernel with no blas fallback, so this is the
    only thing that exercises it."""
    sparse, dense = _contracted_norms("cuda")
    assert abs(dense - sparse) < 1e-10, f"cuda dense {dense} != cuda sparse {sparse}"


@requires_cuda
def test_dense_section_contraction_cuda_matches_cpu():
    states = _states()
    cpu = _contracted_norms("blas", states)
    gpu = _contracted_norms("cuda", states)
    assert_scalars_agree(cpu, gpu, 1e-10, "dense-section contraction")
