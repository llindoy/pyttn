/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

#ifndef PYTTN_LINALG_LINALG_CUH_
#define PYTTN_LINALG_LINALG_CUH_

#include "backends/cuda/cuda_backend.hpp"
#include "backends/cuda/cuda_algebra.cuh"
// the cuda specialisation of the pointer array batched gemm; included here, at
// the top of every cuda translation unit, so that it is declared before any
// header that could instantiate a call to it (ttns_lib's batched kronecker
// product).  The blas one comes in with linalg.hpp.
#include "backends/gemm_ptr_batch.cuh"
#include "linalg_forward_decl.hpp"

#include "dense.cuh"
#include "sparse.cuh"
#include "decompositions.cuh"

#include "utils/genrandom.cuh"
#include "utils/orthogonal_vector.hpp"

#endif // PYTTN_LINALG_LINALG_HPP_
