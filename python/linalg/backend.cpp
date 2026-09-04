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

#include "backend.hpp"
#include <linalg/linalg.hpp>
#include <common/omp.hpp>
#include <sstream>

void initialise_blas_backend(py::module &m)
{
    using namespace linalg;

    using size_type = typename linalg::traits<blas_backend>::size_type;

    // expose the ttn node class.  This is our core tensor network object.
    py::class_<blas_backend>(m, "backend")
        .def_static("initialise", [](size_type nthreads, bool batch_par)
                    { blas_backend::initialise(nthreads, batch_par); }, py::arg("nthreads") = 1, py::arg("batch_par") = false, R"mydelim(
            Initialise blas backend passing user defined arguments

            :param nthreads: The number of threads the linked BLAS library may use internally, equivalent to set_blas_num_threads (Default: 1)
            :type nthreads: int, optional
            :param batch_par: Whether or not to parallelise batched gemm operationrs (Default: false)
            :type bath_par: bool, optional
            )mydelim")
        .def_static("destroy", &blas_backend::destroy, R"mydelim(
            Clear the blas_backend object.   Free any resources allocated.
            )mydelim")
        .def_static("label", &blas_backend::label, R"mydelim(
            :returns: A string representing a blas backend
            :rtype: str
            )mydelim");
}

void initialise_blas_thread_control(py::module &m)
{
    using namespace linalg;

    using size_type = typename linalg::traits<blas_backend>::size_type;


    blas_backend::initialise();

    m.def("set_blas_num_threads", [](long long nthreads)
          { blas_backend::set_blas_num_threads(nthreads < 1 ? size_type(1) : static_cast<size_type>(nthreads)); }, py::arg("nthreads"), R"mydelim(
        Set the number of threads the linked BLAS library uses internally.

        This is process-wide state, and is deliberately separate from the
        per-algorithm `num_threads`/`set_var_num_threads` arguments accepted by
        dmrg, tdvp and als, which control pyTTN's own OpenMP dispatch.  The
        default is 1: BLAS's own internal threading is uncoordinated with
        pyTTN's dispatch-level parallelism, and letting both thread at once
        oversubscribes the machine.  For the matrix sizes typical of tree
        tensor network contractions this is not merely wasteful but measurably
        slower in wall-clock time than running BLAS serially and leaving all
        parallelism to pyTTN itself.  Raise it only if you are running pyTTN
        single-threaded and want BLAS to use the spare cores instead.

        :param nthreads: The number of threads BLAS may use internally. Values below 1 are clamped to 1.
        :type nthreads: int
        )mydelim");

    m.def("get_blas_num_threads", []()
          { return blas_backend::get_blas_num_threads(); }, R"mydelim(
        Get the number of threads the linked BLAS library has been told to use
        internally.

        :returns: The current BLAS internal thread count (Default: 1)
        :rtype: int
        )mydelim");

    // Signed for the same reason as set_blas_num_threads above.
    m.def("set_internal_dispatch_num_threads", [](long long nthreads)
          { blas_backend::set_internal_dispatch_num_threads(nthreads < 1 ? size_type(1) : static_cast<size_type>(nthreads)); }, py::arg("nthreads"), R"mydelim(
        Set the OpenMP dispatch width used by pyTTN's low level utility
        routines that parallelise internally but take no thread-count
        argument, namely the fallback batched gemm and the sum-of-product
        ttn contraction's per-node loop.

        This is a separate, independent setting from set_blas_num_threads:
        changing either has no effect on the other.  It is process-wide state
        and defaults to 1.  Most users should not need it - the per-algorithm
        `num_threads`/`set_var_num_threads` arguments to dmrg, tdvp and als
        control the parallelism that actually matters for a sweep.

        :param nthreads: The dispatch width for those internal routines. Values below 1 are clamped to 1.
        :type nthreads: int
        )mydelim");

    m.def("get_internal_dispatch_num_threads", []()
          { return blas_backend::get_internal_dispatch_num_threads(); }, R"mydelim(
        Get the OpenMP dispatch width used by pyTTN's low level internal
        utility routines.  Independent of get_blas_num_threads().

        :returns: The current internal dispatch width (Default: 1)
        :rtype: int
        )mydelim");

    m.def("get_openmp_num_threads", []()
          { return static_cast<size_type>(omp_get_max_threads()); }, R"mydelim(
        Get the number of threads an OpenMP parallel region opened by pyTTN
        would use (the OpenMP maximum thread count, so ``OMP_NUM_THREADS`` or
        ``omp_set_num_threads``).  This is the default ``set_var_num_threads``
        of a multiset sweep on the blas backend.  Returns 1 when pyTTN was
        built without OpenMP.

        :returns: The OpenMP maximum thread count
        :rtype: int
        )mydelim");
}

