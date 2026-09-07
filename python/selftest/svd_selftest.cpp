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

// Opt-in pybind11 module exposing the dense singular value decomposition engine
// to Python as `pyttn._svd_selftest`, for tests/pyttn/linalg/test_qr_first_svd.py
// (unit G-svd: the QR-first tall skinny SVD of the cuda backend).
//
// A test hook, not public API: only built with PYTTN_BUILD_SELFTEST (see
// python/CMakeLists.txt), only imported by pytest.  It takes a numpy matrix,
// runs linalg::singular_value_decomposition on the requested backend in the
// requested mode, and hands the factors back as numpy arrays together with the
// wall time of the call (device synchronised) and whether the engine reported
// its singular values as valid.  Every check on the factors is made in numpy.
//
// Like _kron_selftest this has a cuda arm: in a cuda build the translation unit
// is compiled by nvcc and `backend="cuda"` runs the cuda engine; in a host only
// build nothing here names cuda_backend and `backend="cuda"` raises.

#ifdef PYTTN_BUILD_CUDA
#include <linalg/linalg.cuh>
#endif

#include <linalg/linalg.hpp>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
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
}
