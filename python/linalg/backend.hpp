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

#ifndef PYTHON_BINDING_LINALG_CUDA_BACKEND_HPP
#define PYTHON_BINDING_LINALG_CUDA_BACKEND_HPP

#include <linalg/linalg.hpp>

#include "../utils.hpp"

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/cast.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pytypes.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

void initialise_blas_backend(py::module &m);

// Bound on the top level module rather than the linalg submodule: the BLAS
// thread count is genuinely global process state, so it gets a global entry
// point rather than being threaded through per-object constructors.
void initialise_blas_thread_control(py::module &m);

// The cost model that decides, per decomposition, whether the cuda backend runs a small dense
// singular value decomposition on the host with LAPACK; process-wide, like the above.
void initialise_host_svd_controls(py::module &m);

// The compute_side enum, the compute_scope context manager selecting the side tensor operations run on, and
// active_compute_side.  Bound on the top level module in every build; backends without a device ignore the scope.
void initialise_compute_scope(py::module &m);

// The dict form of those constants lives in host_svd_cost_dict.hpp, which every module
// that reads or writes them includes.

#ifdef PYTTN_BUILD_CUDA
void initialise_cuda_backend(py::module &m);
void initialise_plan_cache_cuda(py::module &m);
// the size limits of the small-problem grouped gemm kernel, and its test hook
void initialise_grouped_gemm_cuda(py::module &m);
#endif

#endif // PYTHON_BINDING_LINALG_CUDA_BACKEND_HPP