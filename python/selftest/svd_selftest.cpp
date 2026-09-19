/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

// Opt-in pybind11 module exposing the dense singular value decomposition engine to Python
// as `pyttn._svd_selftest`.  A test hook, not public API: built only with
// PYTTN_BUILD_SELFTEST and imported only by pytest.  It runs
// linalg::singular_value_decomposition on the requested backend in the requested mode and
// hands the factors back as numpy arrays with the wall time of the call.  In a cuda build
// this translation unit is compiled by nvcc and `backend="cuda"` runs the cuda engine; in
// a host only build it raises.

#ifdef PYTTN_BUILD_CUDA
#include <linalg/linalg.cuh>
#endif

#include <linalg/linalg.hpp>

#include "../linalg/host_svd_cost_dict.hpp"

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstdint>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace py = pybind11;

namespace pyttn_svd_selftest
{
    template <typename T>
    static linalg::matrix<T, linalg::blas_backend> from_numpy(const py::array_t<T, py::array::c_style | py::array::forcecast> &a)
    {
        if (a.ndim() != 2)
        {
            throw std::invalid_argument("svd_run: the input must be a 2d array");
        }
        const std::size_t m = static_cast<std::size_t>(a.shape(0));
        const std::size_t n = static_cast<std::size_t>(a.shape(1));
        linalg::matrix<T, linalg::blas_backend> h(m, n);
        const T *src = a.data();
        for (std::size_t i = 0; i < m * n; ++i)
        {
            h(i / n, i % n) = src[i];
        }
        return h;
    }

    template <typename T>
    static py::array_t<T> to_numpy(const linalg::matrix<T, linalg::blas_backend> &h)
    {
        py::array_t<T> out({static_cast<py::ssize_t>(h.shape(0)), static_cast<py::ssize_t>(h.shape(1))});
        T *dst = out.mutable_data();
        for (std::size_t i = 0; i < h.shape(0) * h.shape(1); ++i)
        {
            dst[i] = h(i / h.shape(1), i % h.shape(1));
        }
        return out;
    }

    template <typename backend>
    static void sync_device()
    {
#ifdef PYTTN_BUILD_CUDA
        if constexpr (std::is_same<backend, linalg::cuda_backend>::value)
        {
            cuda_safe_call(cudaStreamSynchronize(linalg::hCuda()));
        }
#endif
    }

    static linalg::svd_mode parse_mode(const std::string &mode)
    {
        if (mode == "gesvd")
        {
            return linalg::svd_mode::gesvd;
        }
        if (mode == "qr_first")
        {
            return linalg::svd_mode::qr_first;
        }
        if (mode == "qr_only")
        {
            return linalg::svd_mode::qr_only;
        }
        throw std::invalid_argument("svd_run: unknown mode '" + mode + "' (expected gesvd, qr_first or qr_only)");
    }

    // Does the engine offer the mode aware entry (the cuda one does)?
    template <typename E, typename A, typename S, typename U, typename V, typename = void>
    struct has_mode : std::false_type
    {
    };
    template <typename E, typename A, typename S, typename U, typename V>
    struct has_mode<E, A, S, U, V, decltype(void(std::declval<E &>()(std::declval<const A &>(), std::declval<S &>(), std::declval<U &>(), std::declval<V &>(), true, linalg::svd_mode::gesvd)))> : std::true_type
    {
    };

    template <typename E, typename A, typename S, typename U, typename V>
    static typename std::enable_if<has_mode<E, A, S, U, V>::value, bool>::type run(E &eng, const A &a, S &s, U &u, V &v, bool full, linalg::svd_mode mode)
    {
        return eng(a, s, u, v, full, mode);
    }
    template <typename E, typename A, typename S, typename U, typename V>
    static typename std::enable_if<!has_mode<E, A, S, U, V>::value, bool>::type run(E &eng, const A &a, S &s, U &u, V &v, bool full, linalg::svd_mode)
    {
        eng(a, s, u, v, full);
        return true;
    }

    template <typename T, typename backend>
    static py::dict svd_typed(const linalg::matrix<T, linalg::blas_backend> &hA, const std::string &mode, bool compute_full, std::size_t reps)
    {
        using real_type = typename linalg::get_real_type<T>::type;
        using mat_type = linalg::matrix<T, backend>;
        using dmat_type = linalg::diagonal_matrix<real_type, backend>;

        const linalg::svd_mode smode = parse_mode(mode);
        mat_type A;
        A = hA;
        mat_type U, Vh;
        dmat_type S;
        linalg::singular_value_decomposition<mat_type, false> svd(A, false);

        bool s_valid = true;
        double best = -1.0;
        for (std::size_t r = 0; r < (reps == 0 ? 1 : reps); ++r)
        {
            sync_device<backend>();
            const auto t0 = std::chrono::steady_clock::now();
            s_valid = run(svd, A, S, U, Vh, compute_full, smode);
            sync_device<backend>();
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (best < 0.0 || dt < best)
            {
                best = dt;
            }
        }

        linalg::matrix<T, linalg::blas_backend> hU, hVh;
        hU = U;
        hVh = Vh;
        linalg::diagonal_matrix<real_type, linalg::blas_backend> hS;
        hS = S;
        std::vector<real_type> sv(hS.shape(0) < hS.shape(1) ? hS.shape(0) : hS.shape(1));
        for (std::size_t i = 0; i < sv.size(); ++i)
        {
            sv[i] = hS(i, i);
        }

        py::dict d;
        d["U"] = to_numpy<T>(hU);
        d["Vh"] = to_numpy<T>(hVh);
        d["S"] = py::array_t<real_type>(static_cast<py::ssize_t>(sv.size()), sv.data());
        d["s_valid"] = py::bool_(s_valid);
        d["seconds"] = py::float_(best);
        return d;
    }

#ifdef PYTTN_BUILD_CUDA
    static void require_cuda_device()
    {
        try
        {
            linalg::cuda_backend::environment();
        }
        catch (const std::exception &ex)
        {
            throw std::runtime_error(std::string("no usable cuda device: ") + ex.what());
        }
        catch (...)
        {
            throw std::runtime_error("no usable cuda device");
        }
    }
#endif
} // namespace pyttn_svd_selftest

static bool cuda_built()
{
#ifdef PYTTN_BUILD_CUDA
    return true;
#else
    return false;
#endif
}

static bool cuda_device_available()
{
#ifdef PYTTN_BUILD_CUDA
    try
    {
        pyttn_svd_selftest::require_cuda_device();
        return true;
    }
    catch (...)
    {
        return false;
    }
#else
    return false;
#endif
}

static py::dict svd_run_real(py::array_t<double, py::array::c_style | py::array::forcecast> A, const std::string &backend, const std::string &mode, bool compute_full, std::size_t reps)
{
    auto hA = pyttn_svd_selftest::from_numpy<double>(A);
    if (backend == "blas")
    {
        return pyttn_svd_selftest::svd_typed<double, linalg::blas_backend>(hA, mode, compute_full, reps);
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_svd_selftest::require_cuda_device();
        return pyttn_svd_selftest::svd_typed<double, linalg::cuda_backend>(hA, mode, compute_full, reps);
#else
        throw std::runtime_error("cuda backend not built");
#endif
    }
    throw std::invalid_argument("svd_run: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::dict svd_run_complex(py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast> A, const std::string &backend, const std::string &mode, bool compute_full, std::size_t reps)
{
    auto hA = pyttn_svd_selftest::from_numpy<std::complex<double>>(A);
    if (backend == "blas")
    {
        return pyttn_svd_selftest::svd_typed<std::complex<double>, linalg::blas_backend>(hA, mode, compute_full, reps);
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_svd_selftest::require_cuda_device();
        return pyttn_svd_selftest::svd_typed<std::complex<double>, linalg::cuda_backend>(hA, mode, compute_full, reps);
#else
        throw std::runtime_error("cuda backend not built");
#endif
    }
    throw std::invalid_argument("svd_run: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

PYBIND11_MODULE(_svd_selftest, m)
{
    m.doc() = "Opt-in test hook for pyTTN's dense singular value decomposition engines (unit G-svd).  Not part of the public API.";
    m.attr("cuda_built") = py::bool_(cuda_built());
    m.def("cuda_device_available", &cuda_device_available, "Whether a cuda device can be initialised in this process.");
    m.def("svd_run_real", &svd_run_real, py::arg("A"), py::arg("backend"), py::arg("mode") = "qr_first", py::arg("compute_full") = false, py::arg("reps") = 1,
          "Decompose a real matrix.  Returns {U, S, Vh, s_valid, seconds}; seconds is the minimum over reps of the synchronised wall time of the decomposition alone.");
    m.def("svd_run_complex", &svd_run_complex, py::arg("A"), py::arg("backend"), py::arg("mode") = "qr_first", py::arg("compute_full") = false, py::arg("reps") = 1,
          "Decompose a complex matrix.  Same contract as svd_run_real.");
    // The process wide settings of the decomposition engines.  This module adopts ttnpp's
    // instance below rather than keeping its own, so these knobs and pyttn's are the same knobs.
    m.def("set_host_svd", [](bool enable)
          { linalg::host_svd_costs().enabled = enable; }, py::arg("enable"),
          "Enable or disable the host route of the cuda singular value decomposition.");
    m.def("get_host_svd", []()
          { return linalg::host_svd_costs().enabled; },
          "Whether the host route is enabled.");
    m.def("set_host_svd_costs", [](py::object costs, py::kwargs kw)
          { pyttn_host_svd_costs::apply_args(costs, kw); }, py::arg("costs") = py::none(),
          "Set the constants of the host/device singular value decomposition cost model, from a dict, keyword arguments, or both.  Same keys and validation as pyttn.set_host_svd_costs.");
    m.def("get_host_svd_costs", []()
          { return pyttn_host_svd_costs::to_dict(); },
          "The cost model constants in force.");
    m.def("host_svd_state_address", []()
          { return reinterpret_cast<std::uintptr_t>(linalg::host_svd_state_address()); },
          "The address of this module's own instance of those settings.  Not public API.");
    m.def("adopt_host_svd_state", [](std::uintptr_t address)
          { linalg::adopt_host_svd_state(reinterpret_cast<void *>(address)); }, py::arg("address"),
          "Use the settings instance at this address - the one another module built from the same headers published - instead of this module's own.  Not public API.");
    // and do exactly that with ttnpp's, so that a test can drive either module's knobs and
    // mean the same state; guarded so the module stays usable if pyttn cannot be imported.
    m.def("_owns_host_svd_state", []()
          { return linalg::host_svd_state_in_use() == linalg::host_svd_state_address(); },
          "Whether this module is still using its own settings instance rather than an adopted one.  Not public API.");
    try
    {
        py::object ttnpp = py::module_::import("pyttn").attr("ttnpp");
        if (py::hasattr(ttnpp, "_host_svd_state_address"))
        {
            linalg::adopt_host_svd_state(reinterpret_cast<void *>(ttnpp.attr("_host_svd_state_address")().cast<std::uintptr_t>()));
        }
    }
    catch (const std::exception &)
    {
        PyErr_Clear();
    }

#ifdef PYTTN_BUILD_CUDA
    // The calibration backend.initialise(mixed_residency_decompositions=True) runs, against
    // the constants in force, in a process whose cuda backend is already initialised.
    m.def("calibrate_host_svd_costs", []()
          {
              pyttn_svd_selftest::require_cuda_device();
              const auto r = linalg::calibrate_host_svd_costs();
              py::dict d = pyttn_host_svd_costs::to_dict();
              d["calibration_ok"] = py::bool_(r.ok);
              d["calibration_seconds"] = py::float_(r.seconds);
              d["calibration_message"] = py::str(r.message);
              return d;
          },
          "Calibrate this module's host/device cost model on the device, as backend.initialise(mixed_residency_decompositions=True) does, and return the constants now in force plus calibration_ok, calibration_seconds and calibration_message.");
#endif

    m.def("host_svd_statistics", []()
          {
              const auto s = linalg::host_svd_statistics();
              py::dict d;
              d["host"] = py::int_(static_cast<long long>(s.host));
              d["device"] = py::int_(static_cast<long long>(s.device));
              d["declined"] = py::int_(static_cast<long long>(s.declined));
              return d;
          },
          "How many decompositions each route has served in this module.");
    m.def("reset_host_svd_statistics", []()
          { linalg::reset_host_svd_statistics(); },
          "Reset this module's per route decomposition counters.");
    m.def("host_svd_predicted", [](std::size_t m, std::size_t n, std::size_t ku, bool tall, bool complex_values)
          {
              const std::size_t vb = complex_values ? sizeof(std::complex<double>) : sizeof(double);
              py::dict d;
              d["device_ms"] = py::float_(linalg::modelled_device_svd_time(m, n, tall, vb));
              d["host_ms"] = py::float_(linalg::modelled_host_svd_time(m, n, ku, vb, sizeof(double)));
              d["host"] = py::bool_(linalg::host_svd_preferred(m, n, ku, tall, vb, sizeof(double)));
              return d;
          },
          py::arg("m"), py::arg("n"), py::arg("ku"), py::arg("tall"), py::arg("complex_values") = true,
          "The cost model's two times, in ms, and its host/device verdict for a column major m x n decomposition (m >= n).");
}
