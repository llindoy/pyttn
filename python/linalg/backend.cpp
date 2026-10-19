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
#include "grouped_gemm_probe.hpp"
#include <linalg/linalg.hpp>
#include <linalg/backends/compute_scope.hpp>
#include <common/omp.hpp>
#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition.hpp>
#include <ttns_lib/ttn/placement_profile.hpp>
#include <utils/iterative_linear_algebra/expmv.hpp>
#include <utils/iterative_linear_algebra/arnoldi.hpp>
#include <utils/iterative_linear_algebra/bicgstabl.hpp>
#include <pybind11/numpy.h>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <sstream>
#include <cstdint>
#include <stdexcept>
#include <optional>
#include <string>
#include <thread>
#include <vector>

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

template <typename T>
struct gemm_scalar
{
    static T cast(const std::complex<double> &a) { return static_cast<T>(a.real()); }
};
template <typename T>
struct gemm_scalar<std::complex<T>>
{
    static std::complex<T> cast(const std::complex<double> &a) { return std::complex<T>(static_cast<T>(a.real()), static_cast<T>(a.imag())); }
};

// C = alpha op(A) op(B) + beta C through the blas backend's gemm, on column major numpy buffers;
// returns the seconds per product over the repeats.  For the tests and timings of the gemm paths.
template <typename T>
static void bind_blas_gemm(py::module &m)
{
    using array = py::array_t<T, py::array::f_style>;
    m.def("_blas_gemm", [](char opa, char opb, std::complex<double> alpha, array A, array B, std::complex<double> beta, array C, size_t repeats)
          {
              using alg = linalg::backend_algebra<linalg::blas_backend>;
              using int_type = alg::int_type;
              if (A.ndim() != 2 || B.ndim() != 2 || C.ndim() != 2)
              {
                  throw std::invalid_argument("_blas_gemm: the three arrays must be matrices.");
              }
              const bool na = (opa == 'N'), nb = (opb == 'N');
              const int_type M = static_cast<int_type>(C.shape(0)), N = static_cast<int_type>(C.shape(1));
              const int_type K = static_cast<int_type>(na ? A.shape(1) : A.shape(0));
              if ((na ? A.shape(0) : A.shape(1)) != M || (nb ? B.shape(1) : B.shape(0)) != N || (nb ? B.shape(0) : B.shape(1)) != K)
              {
                  throw std::invalid_argument("_blas_gemm: incompatible shapes.");
              }
              const T al = gemm_scalar<T>::cast(alpha), be = gemm_scalar<T>::cast(beta);
              const T *a = A.data(), *b = B.data();
              T *c = C.mutable_data();
              const int_type lda = static_cast<int_type>(A.shape(0)), ldb = static_cast<int_type>(B.shape(0)), ldc = M;
              const auto t0 = std::chrono::steady_clock::now();
              for (size_t r = 0; r < repeats; ++r)
              {
                  alg::gemm(opa, opb, M, N, K, al, a, lda, b, ldb, be, c, ldc);
              }
              return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / static_cast<double>(repeats ? repeats : 1);
          }, py::arg("opa"), py::arg("opb"), py::arg("alpha"), py::arg("A").noconvert(), py::arg("B").noconvert(), py::arg("beta"), py::arg("C").noconvert(), py::arg("repeats") = 1);
}

// The Krylov solvers on the hermitian matrix H with an action that raises on its fail_at-th application (0: never).  Returns the
// solution and the number of applications.  For the tests of how the solvers treat a failing action against a true breakdown.
static void bind_krylov_action_probe(py::module &m)
{
    using T = std::complex<double>;
    using array = py::array_t<T, py::array::c_style | py::array::forcecast>;
    m.def("_krylov_action_probe", [](const std::string &solver, array H, array x0, size_t krylov_dim, size_t fail_at)
          {
              using backend = linalg::blas_backend;
              if (H.ndim() != 2 || x0.ndim() != 1 || H.shape(0) != H.shape(1) || H.shape(0) != x0.shape(0))
              {
                  throw std::invalid_argument("_krylov_action_probe: H must be square and x0 a vector of its dimension.");
              }
              const size_t n = static_cast<size_t>(x0.shape(0));
              linalg::matrix<T, backend> Hm(n, n);
              linalg::vector<T, backend> x(n), b(n);
              for (size_t i = 0; i < n; ++i)
              {
                  x(i) = x0.at(i);
                  b(i) = x0.at(i);
                  for (size_t j = 0; j < n; ++j){Hm(i, j) = H.at(i, j);}
              }
              size_t napplied = 0;
              auto action = [&](const auto &v, auto &r)
              {
                  ++napplied;
                  if (napplied == fail_at){RAISE_EXCEPTION("_krylov_action_probe: the action failed.");}
                  CALL_AND_RETHROW(r = Hm * v);
              };
              if (solver == "expmv" || solver == "expmv_fixed_step")
              {
                  const T coeff(0.0, -1.0);
                  if (solver == "expmv")
                  {
                      utils::expmv<T, backend, true> integ(krylov_dim, n);
                      size_t order_used = 0, steps_used = 0;
                      integ(x, 1.0, coeff, size_t(2), order_used, steps_used, action);
                  }
                  else
                  {
                      utils::expmv<T, backend, false> integ(krylov_dim, n);
                      integ(x, 1.0, coeff, action);
                  }
              }
              else if (solver == "arnoldi")
              {
                  utils::arnoldi<T, backend> eig(krylov_dim, n);
                  eig.mode() = utils::eigenvalue_target::smallest_real;
                  T E(0);
                  size_t order_used = 0, niters_used = 0;
                  eig(x, E, size_t(2), order_used, niters_used, action);
              }
              else if (solver == "bicgstabl")
              {
                  utils::bicgstabl<T, utils::preconditioner::identity, backend> lin(2, n);
                  lin(x, b, action);
              }
              else
              {
                  throw std::invalid_argument("_krylov_action_probe: unknown solver.");
              }
              py::array_t<T> out(n);
              for (size_t i = 0; i < n; ++i){out.mutable_at(i) = x(i);}
              return py::make_tuple(out, napplied);
          }, py::arg("solver"), py::arg("H"), py::arg("x0"), py::arg("krylov_dim"), py::arg("fail_at") = 0);
}

void initialise_blas_thread_control(py::module &m)
{
    using namespace linalg;

    using size_type = typename linalg::traits<blas_backend>::size_type;


    blas_backend::initialise();

    m.def("set_mkl_batched_gemm_min_work", [](long long work)
          { linalg::backend_algebra<blas_backend>::mkl_batched_gemm_min_work() = work < 0 ? size_t(0) : static_cast<size_t>(work); }, py::arg("work"), R"mydelim(
        Set the smallest product size (M*N*K) that a strided batched gemm hands to MKL's batched routine.

        :param work: The minimum M*N*K per product (Default: 32768)
        :type work: int
        )mydelim");
    m.def("get_mkl_batched_gemm_min_work", []()
          { return linalg::backend_algebra<blas_backend>::mkl_batched_gemm_min_work(); }, R"mydelim(
        The smallest product size (M*N*K) that a strided batched gemm hands to MKL's batched routine.

        :return: The minimum M*N*K per product
        :rtype: int
        )mydelim");

    bind_blas_gemm<float>(m);
    bind_blas_gemm<double>(m);
    bind_blas_gemm<std::complex<float>>(m);
    bind_blas_gemm<std::complex<double>>(m);
    bind_krylov_action_probe(m);
    pyttn_grouped_gemm_probe::bind<linalg::blas_backend>(m);

    m.def("set_blas_num_threads", [](long long nthreads)
          { blas_backend::set_blas_num_threads(nthreads < 1 ? size_type(1) : static_cast<size_type>(nthreads)); }, py::arg("nthreads"), R"mydelim(
        Set the number of threads the linked BLAS library uses internally.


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
        Set the OpenMP nthreads used for internal dispatch of algorithms.
        :param nthreads: The dispatch width for those internal routines. Values below 1 are clamped to 1.
        :type nthreads: int
        )mydelim");

    m.def("get_internal_dispatch_num_threads", []()
          { return blas_backend::get_internal_dispatch_num_threads(); }, R"mydelim(
        Get the OpenMP num threads for pyTTN's low level routines

        :returns: The current internal dispatch width (Default: 1)
        :rtype: int
        )mydelim");

    m.def("get_openmp_num_threads", []()
          { return static_cast<size_type>(omp_get_max_threads()); }, R"mydelim(
        Get the number of threads an OpenMP parallel region will use pyTTN

        :returns: The OpenMP maximum thread count
        :rtype: int
        )mydelim");
}


void initialise_host_svd_controls(py::module &m)
{
    using linalg::host_svd_costs;

    m.def("set_host_svd", [](bool enable)
          { host_svd_costs().enabled = enable; }, py::arg("enable"), R"mydelim(
        Set whether or not cuda svd can use the host engine

        :param enable: Whether a decomposition may be served on the host
        :type enable: bool
        )mydelim");

    m.def("get_host_svd", []()
          { return host_svd_costs().enabled; }, R"mydelim(
        If the host route of the cuda singular value decomposition is allowed.

        :returns: True if a small decomposition may be served by LAPACK on the host (Default: False)
        :rtype: bool
        )mydelim");

    m.def("set_host_svd_costs", [](py::object costs, py::kwargs kw)
          { pyttn_host_svd_costs::apply_args(costs, kw); }, py::arg("costs") = py::none(), R"mydelim(
        Set up a cost model for determining where to dispatch decompositions to

        Four constants are not part of the cost model but placement crossovers, calibrated on the device the first time they are
        needed (see :func:`calibrate_placement`); values set here replace the calibrated ones.  ``default_gpu_threshold`` (shipped
        4096): a node of a cuda state that has set neither a gpu_threshold nor a placement profile is placed on the device when it has
        at least that many tensor elements: all of its sets together once its bonds are at capacity, its largest set while they can
        still grow.  ``node_host_elements`` (shipped 8000): a node placed on the
        device whose largest set has at most that many tensor elements has its SVDs done by LAPACK on the host, whether or not
        ``set_host_svd`` is enabled, its buffer copied to the host and back once; ``node_host_qr_elements`` (shipped 2000) is the
        same for its QRs (the decompositions that read no singular values).  ``host_svd_size`` (shipped 256): a
        dense SVD or Hermitian eigendecomposition on the device whose matrix (the R factor of a tall matrix's QR) has no dimension
        above it is done by LAPACK on the host, only that matrix and its factors crossing.  Setting the last three to 0 keeps every
        decomposition of a device node on the device, so that a state with ``gpu_threshold == 0`` keeps no host copy of anything.

        :param costs: The constants to set, as the dict get_host_svd_costs returns - any subset of the keys, the ``enabled`` flag included. (Default: None)
        :type costs: dict, optional
        :param kw: The same constants as keyword arguments, applied after ``costs``
        :type kw: float, optional
        )mydelim");

    m.def("get_host_svd_costs", []()
          { return pyttn_host_svd_costs::to_dict(); }, R"mydelim(
        The parameters of the host/device cost model.

        :returns: The constants of set_host_svd_costs, plus the enabled flag
        :rtype: dict
        )mydelim");

    m.def("set_placement_calibration", [](bool enable)
          {
              auto &state = linalg::detail::host_svd_state_data();
              state.placement_enabled = enable;
              state.placement_pending.store(enable);
          }, py::arg("enable"), R"mydelim(
        Whether the placement crossovers of the cuda backend (``default_gpu_threshold``, ``node_host_elements``,
        ``node_host_qr_elements`` and ``host_svd_size`` of :func:`get_host_svd_costs`) are calibrated on the device.  They are by default, once per process and device, the first
        time they are needed.  False keeps the values in force (the shipped ones unless set); True asks for a new calibration.

        :param enable: Whether to calibrate the crossovers when they are next needed
        :type enable: bool
        )mydelim");

    m.def("calibrate_placement", []()
          {
              auto &state = linalg::detail::host_svd_state_data();
              if (state.placement_calibration == nullptr){throw std::runtime_error("calibrate_placement requires a pyTTN build with CUDA support.");}
              state.placement_pending.store(false);
              const auto r = state.placement_calibration();
              py::dict d;
              d["default_gpu_threshold"] = py::float_(r.costs.default_gpu_threshold);
              d["node_host_elements"] = py::float_(r.costs.node_host_elements);
              d["node_host_qr_elements"] = py::float_(r.costs.node_host_qr_elements);
              d["host_svd_size"] = py::float_(r.costs.host_svd_size);
              d["calibration_ok"] = py::bool_(r.ok);
              d["calibration_seconds"] = py::float_(r.seconds);
              d["calibration_message"] = py::str(r.message);
              return d;
          }, R"mydelim(
        Calibrate the placement crossovers of the cuda backend on the device now and install them.  Each comes from the medians of
        the host and device times of the same work on device data, the device having to win by a margin: ``host_svd_size`` from a dense
        SVD at two sizes, ``default_gpu_threshold`` from a chain of small gemms with a scalar read back, and ``node_host_elements``
        and ``node_host_qr_elements`` from the SVD and the QR of a node including its route to the host and back, over a sweep of
        node sizes.  A batched multiset shaped
        chain (one launch over several sets and terms) is probed and reported alongside.  It takes well under a second.  A failed
        calibration keeps the values in force.  The placement of a particular workload can instead be measured with
        :func:`profile_placement`.

        :returns: The four crossovers, plus ``calibration_ok``, ``calibration_seconds`` and ``calibration_message``
        :rtype: dict
        )mydelim");

    m.def("_placement_recording", [](std::size_t nnodes){ttns::placement_recorder::get().start(nnodes);}, py::arg("nnodes"),
          "Start recording the per node visit and decomposition times of the sweeps that follow (see pyttn.profile_placement).  Not public API.");
    m.def("_placement_recorded", []()
          {
              auto &r = ttns::placement_recorder::get();
              r.active = false;
              py::dict d;
              d["visit"] = r.visit;
              d["decomposition"] = r.decomposition;
              d["elements"] = r.elements;
              return d;
          }, "Stop recording and return the times (ms) and largest set sizes recorded per node.  Not public API.");

    m.def("_host_svd_state_address", []()
          { return reinterpret_cast<std::uintptr_t>(linalg::host_svd_state_address()); },
          "The address of this module's host svd settings, for another module built from the same headers to adopt.  Not public API.");
}

namespace
{
    linalg::compute_side parse_compute_side(const std::string &side)
    {
        if (side == "host"){return linalg::compute_side::host;}
        if (side == "device"){return linalg::compute_side::device;}
        throw std::invalid_argument("Invalid compute side \"" + side + "\".  Expected one of \"host\" or \"device\".");
    }

    std::string compute_side_label(linalg::compute_side side)
    {
        return side == linalg::compute_side::host ? std::string("host") : std::string("device");
    }

    //A python context manager that opens a linalg::computeScope for the duration of a with block.  computeScope is
    //thread local and must be closed in LIFO order on the thread that opened it, so the scopes entered from python on
    //each thread are tracked and exiting anything but the innermost one, or exiting from another thread, is an error.
    class python_compute_scope
    {
    public:
        explicit python_compute_scope(linalg::compute_side side) : m_side(side) {}
        python_compute_scope(const python_compute_scope &) = delete;
        python_compute_scope &operator=(const python_compute_scope &) = delete;

        void enter()
        {
            if (m_scope.has_value()){throw std::runtime_error("Failed to enter a compute_scope.  It has already been entered.");}
            m_scope.emplace(m_side);
            m_thread = std::this_thread::get_id();
            open_scopes().push_back(this);
        }

        void exit()
        {
            if (!m_scope.has_value()){throw std::runtime_error("Failed to exit a compute_scope.  It has not been entered.");}
            if (m_thread != std::this_thread::get_id()){throw std::runtime_error("Failed to exit a compute_scope.  It must be exited on the thread that entered it.");}
            auto &open = open_scopes();
            if (open.empty() || open.back() != this){throw std::runtime_error("Failed to exit a compute_scope.  Scopes must be exited in the reverse of the order they were entered.");}
            open.pop_back();
            m_scope.reset();
        }

        linalg::compute_side side() const { return m_side; }
        bool active() const { return m_scope.has_value(); }

    private:
        static std::vector<python_compute_scope *> &open_scopes()
        {
            thread_local std::vector<python_compute_scope *> scopes;
            return scopes;
        }

        linalg::compute_side m_side;
        std::optional<linalg::computeScope> m_scope;
        std::thread::id m_thread;
    };
} // namespace

void initialise_compute_scope(py::module &m)
{
    py::enum_<linalg::compute_side>(m, "compute_side", "The side, host or device, on which tensor operations are performed.")
        .value("host", linalg::compute_side::host)
        .value("device", linalg::compute_side::device);

    py::class_<python_compute_scope>(m, "compute_scope", R"mydelim(
        A context manager selecting the side on which every tensor operation inside the with block runs.

        Data held by a cuda tensor moves to the selected side when it is accessed there.  Outside of any scope
        operations run on the device.  Scopes nest, the innermost one deciding the side.  The scope is thread local,
        so it must be used in a with statement on a single thread, and nested scopes must be exited in reverse order.
        Operations on a ttn or ms_ttn open their own scope for each node from its placement (see gpu_threshold), which
        takes precedence over this one inside them.  Backends without a device (blas) ignore it.

        :param side: The side to run on, "host" or "device"
        :type side: str | compute_side
        )mydelim")
        .def(py::init([](const std::string &side)
                      { return new python_compute_scope(parse_compute_side(side)); }),
             py::arg("side"))
        .def(py::init<linalg::compute_side>(), py::arg("side"))
        .def_property_readonly("side", [](const python_compute_scope &s)
                               { return compute_side_label(s.side()); }, "The side this scope selects, as \"host\" or \"device\".")
        .def("active", &python_compute_scope::active, "Whether the scope is currently entered.")
        .def("__enter__", [](python_compute_scope &s) -> python_compute_scope &
             { s.enter(); return s; }, py::return_value_policy::reference)
        .def("__exit__", [](python_compute_scope &s, const py::object &, const py::object &, const py::object &)
             { s.exit(); return false; });

    m.def("active_compute_side", []()
          { return compute_side_label(linalg::computeScope::active_compute_side()); }, R"mydelim(
        The side selected by the innermost open compute_scope on this thread.

        :returns: "host" or "device" ("device" outside of any scope)
        :rtype: str
        )mydelim");
}
