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
#include "host_svd_cost_dict.hpp"
#include <linalg/linalg.hpp>
#include <common/omp.hpp>
#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition.hpp>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <cstdint>
#include <stdexcept>
#include <string>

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

    m.def("set_mkl_batched_gemm_min_work", [](long long work)
          { linalg::backend_algebra<blas_backend>::mkl_batched_gemm_min_work() = work < 0 ? size_t(0) : static_cast<size_t>(work); }, py::arg("work"), R"mydelim(
        Set the smallest product size (M*N*K) that a strided batched gemm hands to MKL's batched routine.

        Smaller batches loop over plain gemm calls, which reach MKL's small-matrix fast path.  Only
        acts on builds linked against MKL with USE_MKL; a no-op otherwise.

        :param work: The minimum M*N*K per product (Default: 32768)
        :type work: int
        )mydelim");
    m.def("get_mkl_batched_gemm_min_work", []()
          { return linalg::backend_algebra<blas_backend>::mkl_batched_gemm_min_work(); }, R"mydelim(
        The smallest product size (M*N*K) that a strided batched gemm hands to MKL's batched routine.

        :return: The minimum M*N*K per product
        :rtype: int
        )mydelim");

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


void initialise_host_svd_controls(py::module &m)
{
    using linalg::host_svd_costs;

    m.def("set_host_svd", [](bool enable)
          { host_svd_costs().enabled = enable; }, py::arg("enable"), R"mydelim(
        Enable or disable the host route of the cuda dense singular value decomposition.

        With this on, the cuda engine stages a small enough decomposition into page locked
        host memory, decomposes it with the blas engine, and puts U, S and V^H back into the
        device buffers the caller passed; which decompositions take the route is decided per
        decomposition by the cost model of set_host_svd_costs.  Process-wide state, read
        only by the cuda backend, and disabled by default because the route stalls the
        asynchronous device pipeline of a sweeping algorithm.

        :param enable: Whether a decomposition may be served on the host
        :type enable: bool
        )mydelim");

    m.def("get_host_svd", []()
          { return host_svd_costs().enabled; }, R"mydelim(
        Whether the host route of the cuda singular value decomposition is enabled.

        :returns: True if a small decomposition may be served by LAPACK on the host (Default: False)
        :rtype: bool
        )mydelim");

    m.def("set_host_svd_costs", [](py::object costs, py::kwargs kw)
          { pyttn_host_svd_costs::apply_args(costs, kw); }, py::arg("costs") = py::none(), R"mydelim(
        Set the constants of the cost model that places a cuda dense singular value
        decomposition on the device or on the host.

        Takes the dict get_host_svd_costs returns (so a set of constants round trips),
        keyword arguments, or both; anything not mentioned is left alone.  An unknown key, a
        value that is not a float, or one that is negative or not finite, is an error.

        For an ``m`` by ``n`` matrix with ``k = min(m, n)`` and ``w = m n k``, the model is

        .. math::

            t_\mathrm{device} = a + b\, w^{p}, \qquad
            t_\mathrm{host} = a_h + b_h\, w^{p_h} + 4 t_\mathrm{copy} + \frac{B}{\mathrm{BW}},

        where ``a``, ``b``, ``p`` belong to whichever cuSOLVER route the shape would
        otherwise take - a tall matrix's QR-first composite (``a_qr``, ``b_qr``, ``p_qr``,
        plus the cost of the gesvd of its ``n`` by ``n`` R factor) or the whole matrix
        bidiagonalisation (``a_gesvd``, ...) - and ``B`` is the number of bytes the host
        route moves across the bus.  The decomposition runs on the host iff
        ``t_host < t_device``.

        The times are wall times in milliseconds, the bandwidth is in GB/s and the copy
        latency in milliseconds.  The defaults are fitted on an A100 with CUDA 12 and MKL's
        LAPACK on the host, for complex double, with ``real_scale_device`` and
        ``real_scale_host`` carrying the real double case; they are exposed because they are
        machine specific and can be refitted with
        ``backend.initialise(mixed_residency_decompositions=True)``.

        The keys, with their defaults: ``a_gesvd`` 0.3501, ``b_gesvd`` 4.193e-2, ``p_gesvd``
        0.3885 (one cusolverDn gesvd call); ``a_qr`` 0.0, ``b_qr`` 2.788e-4, ``p_qr``
        0.556 (the QR-first composite, excluding the SVD of R); ``a_host`` 0.045,
        ``b_host`` 1.126e-5, ``p_host`` 0.846 (one LAPACK decomposition);
        ``pcie_bandwidth`` 2.89 (effective page locked bandwidth at these transfer sizes,
        GB/s); ``copy_latency`` 0.015 (one staged copy and its stream synchronisation, ms);
        ``real_scale_device`` 0.695 and ``real_scale_host`` 0.436.

        :param costs: The constants to set, as the dict get_host_svd_costs returns - any subset of the keys, the ``enabled`` flag included. (Default: None)
        :type costs: dict, optional
        :param kw: The same constants as keyword arguments, applied after ``costs``
        :type kw: float, optional
        )mydelim");

    m.def("get_host_svd_costs", []()
          { return pyttn_host_svd_costs::to_dict(); }, R"mydelim(
        The current constants of the host/device singular value decomposition cost model.

        :returns: The constants of set_host_svd_costs, plus the enabled flag
        :rtype: dict
        )mydelim");

    m.def("host_svd_statistics", []()
          {
              const auto s = linalg::host_svd_statistics();
              py::dict d;
              d["host"] = py::int_(static_cast<long long>(s.host));
              d["device"] = py::int_(static_cast<long long>(s.device));
              d["declined"] = py::int_(static_cast<long long>(s.declined));
              return d;
          }, R"mydelim(
        How many dense singular value decompositions each route has served since the
        counters were last reset.

        ``host`` counts the decompositions LAPACK served, ``device`` those cuSOLVER served,
        and ``declined`` those the cost model put on the host but which could not go there
        and were served on the device instead (also counted in ``device``).

        :returns: The per route decomposition counts
        :rtype: dict
        )mydelim");

    m.def("reset_host_svd_statistics", []()
          { linalg::reset_host_svd_statistics(); }, R"mydelim(
        Reset the counters of host_svd_statistics to zero.
        )mydelim");

    // Test plumbing, not public API: the address of this module's instance of the process wide
    // settings above, for the opt-in pyttn._svd_selftest to adopt rather than keeping its own.
    m.def("_host_svd_state_address", []()
          { return reinterpret_cast<std::uintptr_t>(linalg::host_svd_state_address()); },
          "The address of this module's host svd settings, for another module built from the same headers to adopt.  Not public API.");
}
