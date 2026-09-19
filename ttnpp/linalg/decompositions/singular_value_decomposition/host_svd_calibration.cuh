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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_HOST_SVD_CALIBRATION_CUH_
#define PYTTN_LINALG_DECOMPOSITIONS_HOST_SVD_CALIBRATION_CUH_

#include "singular_value_decomposition.hpp"
#include "singular_value_decomposition_cuda.cuh"
#include "../../../common/logging.hpp"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace linalg
{
    // An optional, short, construction time calibration of the host/device singular value
    // decomposition cost model (host_svd_cost_constants) on the device this process has.
    // The three exponents are properties of the algorithms rather than of the machine, so
    // they, the real double scale factors and the copy latency are kept at their shipped
    // values and only (a, b) per route is fitted, which is a two point solve:
    //
    //   a + b w^p = t at two measured shapes  =>  b = (t2 - t1) / (w2^p - w1^p),
    //                                             a = t1 - b w1^p
    //
    // Seven probe shapes, complex double only and all graded over about eight decades,
    // timed device synchronised with one warm up call and the minimum of three reps:
    // gesvd 64 x 64 and 128 x 128 square in mode gesvd; qr 128 x 16 and 512 x 64 tall, with
    // the modelled cost of the SVD of their own R factor subtracted; host 16 x 16 and
    // 128 x 128 through the blas engine alone; bus 128 x 128 with the host route forced on,
    // whose excess over the bare LAPACK time gives the bandwidth.  The shapes straddle the
    // crossover, which is the only place the constants have to be right.
    //
    // A probe that throws, or a route whose two point solve is degenerate, leaves that
    // route's shipped constants in place and is reported in the result's message.  Nothing
    // here runs unless a caller asks for it (backend.initialise's
    // mixed_residency_decompositions).
    struct host_svd_calibration_result
    {
        bool ok = false;               // whether every route was fitted
        double seconds = 0.0;          // wall time of the whole calibration
        std::string message;           // the fitted constants, and any route left at its default
        host_svd_cost_constants costs; // the constants in force after the calibration
    };

    namespace detail
    {
        using calib_value_type = std::complex<double>;
        using calib_host_matrix = matrix<calib_value_type, blas_backend>;

        // A graded probe matrix: gaussian entries with the rows scaled log uniformly over
        // `decades`, so its singular values span about that range, which is the family a
        // truncating sweep hands the engine.
        inline calib_host_matrix calib_graded_matrix(std::size_t m, std::size_t n, std::mt19937_64 &rng, double decades = 8.0)
        {
            std::normal_distribution<double> dist(0.0, 1.0);
            calib_host_matrix h(m, n);
            const std::size_t k = (m < n ? m : n);
            for (std::size_t i = 0; i < m; ++i)
            {
                const double scale = (k > 1 && i < k) ? std::pow(10.0, -decades * static_cast<double>(i) / static_cast<double>(k - 1)) : 1.0;
                for (std::size_t j = 0; j < n; ++j)
                {
                    h(i, j) = calib_value_type(scale * dist(rng), scale * dist(rng));
                }
            }
            return h;
        }

        // The minimum over reps of the synchronised wall time, in ms, of one economy
        // decomposition of hA by the cuda engine in the given mode.
        inline double calib_time_device(const calib_host_matrix &hA, svd_mode mode, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, cuda_backend>;
            mat_type A;
            A = hA;
            mat_type U, Vh;
            diagonal_matrix<double, cuda_backend> S;
            singular_value_decomposition<mat_type, false> svd(A, false);

            // warm up: the first call allocates the engine's workspaces and, on the host
            // route, its page locked staging buffers
            svd(A, S, U, Vh, false, mode);
            cuda_safe_call(cudaStreamSynchronize(hCuda()));

            double best = -1.0;
            for (std::size_t r = 0; r < (reps == 0 ? 1 : reps); ++r)
            {
                cuda_safe_call(cudaStreamSynchronize(hCuda()));
                const auto t0 = std::chrono::steady_clock::now();
                svd(A, S, U, Vh, false, mode);
                cuda_safe_call(cudaStreamSynchronize(hCuda()));
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (best < 0.0 || dt < best){best = dt;}
            }
            return 1.0e3 * best;
        }

        // The same for the blas engine, which is the host route's own worker (gesdd, the
        // divide and conquer engine), with no transfers.
        inline double calib_time_host(const calib_host_matrix &hA, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, blas_backend>;
            mat_type A;
            A = hA;
            mat_type U, Vh;
            diagonal_matrix<double, blas_backend> S;
            singular_value_decomposition<mat_type, true> svd(A, false);

            svd(A, S, U, Vh, false);
            double best = -1.0;
            for (std::size_t r = 0; r < (reps == 0 ? 1 : reps); ++r)
            {
                const auto t0 = std::chrono::steady_clock::now();
                svd(A, S, U, Vh, false);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (best < 0.0 || dt < best){best = dt;}
            }
            return 1.0e3 * best;
        }

        // The two point solve of a + b w^p = t with p held fixed.  Returns false if it is
        // degenerate, and clamps a negative fixed cost to zero, re-anchoring b on the
        // larger shape (the one nearer the crossover).
        inline bool calib_two_point_fit(double w1, double t1, double w2, double t2, double p, double &a, double &b)
        {
            const double x1 = std::pow(w1, p);
            const double x2 = std::pow(w2, p);
            if (!(x2 > x1)){return false;}
            b = (t2 - t1) / (x2 - x1);
            a = t2 - b * x2;
            if (!std::isfinite(a) || !std::isfinite(b) || !(b > 0.0)){return false;}
            if (a < 0.0)
            {
                a = 0.0;
                b = t2 / x2;
            }
            return std::isfinite(b) && b > 0.0;
        }

        inline double calib_w(std::size_t m, std::size_t n)
        {
            const double k = static_cast<double>(m < n ? m : n);
            return static_cast<double>(m) * static_cast<double>(n) * k;
        }
    } // namespace detail

    // Calibrate the cost model on this device.  On success the fitted constants are
    // installed in host_svd_costs() with the route enabled; on failure the constants that
    // were in force on entry are left untouched.  Not thread safe, and not cheap enough to
    // be called in a loop: it is meant to be called once, from backend initialisation.
    inline host_svd_calibration_result calibrate_host_svd_costs()
    {
        using namespace detail;

        host_svd_calibration_result out;
        const host_svd_cost_constants shipped;                // the compiled in defaults
        const host_svd_cost_constants entry = host_svd_costs(); // what is in force now

        host_svd_cost_constants fitted = shipped;
        fitted.enabled = true;

        const auto t_start = std::chrono::steady_clock::now();
        std::vector<std::string> defaulted;
        std::ostringstream msg;
        msg << std::scientific << std::setprecision(4);

        try
        {
            std::mt19937_64 rng(20260919ull);
            const std::size_t reps = 3;

            const calib_host_matrix s16 = calib_graded_matrix(16, 16, rng);
            const calib_host_matrix s64 = calib_graded_matrix(64, 64, rng);
            const calib_host_matrix s128 = calib_graded_matrix(128, 128, rng);
            const calib_host_matrix t128 = calib_graded_matrix(128, 16, rng);
            const calib_host_matrix t512 = calib_graded_matrix(512, 64, rng);

            // ---- the device routes, with the host route out of the way -----------------
            host_svd_costs().enabled = false;

            // gesvd: mode gesvd goes straight to the whole matrix bidiagonalisation,
            // whatever the constants say
            const double tg1 = calib_time_device(s64, svd_mode::gesvd, reps);
            const double tg2 = calib_time_device(s128, svd_mode::gesvd, reps);

            // the QR-first composite, at the constants the engine will actually run with
            const double tq1 = calib_time_device(t128, svd_mode::qr_first, reps);
            const double tq2 = calib_time_device(t512, svd_mode::qr_first, reps);

            // ---- the host side ---------------------------------------------------------
            const double th1 = calib_time_host(s16, reps);
            const double th2 = calib_time_host(s128, reps);

            // ---- the bus: the host route forced on, against the bare LAPACK time -------
            {
                host_svd_cost_constants forced = shipped;
                forced.enabled = true;
                forced.a_host = 0.0;
                forced.b_host = 0.0;
                forced.copy_latency = 0.0;
                forced.pcie_bandwidth = 1.0e12;
                host_svd_costs() = forced;
            }
            const double tb = calib_time_device(s128, svd_mode::qr_first, reps);

            // ---- the fits ---------------------------------------------------------------
            double a = 0.0, b = 0.0;
            if (calib_two_point_fit(calib_w(64, 64), tg1, calib_w(128, 128), tg2, shipped.p_gesvd, a, b))
            {
                fitted.a_gesvd = a;
                fitted.b_gesvd = b;
            }
            else{defaulted.push_back("gesvd");}

            // the QR-first probes include the SVD of their own R factor, which the model
            // adds separately: subtract it at the constants just fitted
            const auto small_r = [&fitted](std::size_t n) -> double
            {
                const double wr = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
                return fitted.a_gesvd + fitted.b_gesvd * std::pow(wr, fitted.p_gesvd);
            };
            const double rq1 = tq1 - small_r(16);
            const double rq2 = tq2 - small_r(64);
            if (rq1 > 0.0 && rq2 > 0.0 && calib_two_point_fit(calib_w(128, 16), rq1, calib_w(512, 64), rq2, shipped.p_qr, a, b))
            {
                fitted.a_qr = a;
                fitted.b_qr = b;
            }
            else{defaulted.push_back("qr");}

            if (calib_two_point_fit(calib_w(16, 16), th1, calib_w(128, 128), th2, shipped.p_host, a, b))
            {
                fitted.a_host = a;
                fitted.b_host = b;
            }
            else{defaulted.push_back("host");}

            // the four staged copies of the 128 x 128 probe: the input, the two vector
            // blocks and the singular values, in both directions as the route moves them
            {
                const double vb = static_cast<double>(sizeof(calib_value_type));
                const double m = 128.0, n = 128.0, ku = 128.0;
                const double bytes = vb * (m * n + m * ku + n * n) + static_cast<double>(sizeof(double)) * n;
                const double dt = tb - th2 - 4.0 * fitted.copy_latency;
                const double bw = (dt > 0.0) ? bytes / (dt * 1.0e6) : -1.0;
                if (bw > 0.0 && std::isfinite(bw)){fitted.pcie_bandwidth = bw;}
                else{defaulted.push_back("pcie_bandwidth");}
            }

            out.ok = defaulted.empty();
            msg << "host svd cost model calibrated on this device in "
                << std::fixed << std::setprecision(3)
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() << " s"
                << std::scientific << std::setprecision(4)
                << " (probe times, ms: gesvd " << tg1 << "/" << tg2
                << ", qr " << tq1 << "/" << tq2
                << ", host " << th1 << "/" << th2
                << ", host route " << tb << ")"
                << "; fitted (shipped): a_gesvd " << fitted.a_gesvd << " (" << shipped.a_gesvd << ")"
                << ", b_gesvd " << fitted.b_gesvd << " (" << shipped.b_gesvd << ")"
                << ", a_qr " << fitted.a_qr << " (" << shipped.a_qr << ")"
                << ", b_qr " << fitted.b_qr << " (" << shipped.b_qr << ")"
                << ", a_host " << fitted.a_host << " (" << shipped.a_host << ")"
                << ", b_host " << fitted.b_host << " (" << shipped.b_host << ")"
                << ", pcie_bandwidth " << fitted.pcie_bandwidth << " (" << shipped.pcie_bandwidth << ")"
                << "; exponents, copy latency and real double scale factors kept at their shipped values";
            if (!defaulted.empty())
            {
                msg << "; left at the shipped constants (degenerate probe):";
                for (const auto &d : defaulted){msg << " " << d;}
            }

            host_svd_costs() = fitted;
            out.costs = fitted;
            out.message = msg.str();
        }
        catch (const std::exception &ex)
        {
            host_svd_costs() = entry;
            out.ok = false;
            out.costs = entry;
            out.message = std::string("host svd cost model calibration failed, keeping the shipped constants: ") + ex.what();
        }
        catch (...)
        {
            host_svd_costs() = entry;
            out.ok = false;
            out.costs = entry;
            out.message = "host svd cost model calibration failed for an unknown reason, keeping the shipped constants";
        }

        // the probes themselves are decompositions: do not leave them in the counters
        reset_host_svd_statistics();
        out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (out.ok){logging::info(out.message);}
        else{logging::warn(out.message);}
        return out;
    }
} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_HOST_SVD_CALIBRATION_CUH_
