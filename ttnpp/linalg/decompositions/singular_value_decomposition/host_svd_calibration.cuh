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
#include "../eigensolvers/eigensolver.hpp"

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
    namespace detail
    {
        using calib_value_type = std::complex<double>;
        using calib_host_matrix = matrix<calib_value_type, blas_backend>;

        //matrix used for testing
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

        // Cost of the host svd
        inline double calib_time_device(const calib_host_matrix &hA, svd_mode mode, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, cuda_backend>;
            mat_type A;
            A = hA;
            mat_type U, Vh;
            diagonal_matrix<double, cuda_backend> S;
            singular_value_decomposition<mat_type, false> svd(A, false);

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

        // cost of one host svd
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

        // Gram matrix A A^dagger of a graded matrix, the input of the gram route's eigensolver
        inline calib_host_matrix calib_gram_matrix(std::size_t n, std::mt19937_64 &rng)
        {
            const calib_host_matrix A = calib_graded_matrix(n, 2 * n, rng);
            calib_host_matrix G(n, n);
            G = A * adjoint(A);
            return G;
        }

        // Cost of one device Hermitian eigendecomposition (cuSOLVER heevd), best of reps
        inline double calib_time_eig_device(const calib_host_matrix &hG, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, cuda_backend>;
            mat_type G, W, V;
            G = hG;
            diagonal_matrix<double, cuda_backend> L;
            eigensolver<hermitian_matrix<calib_value_type, cuda_backend>> solver;
            W = G;
            solver(W, L, V);
            cuda_safe_call(cudaStreamSynchronize(hCuda()));
            double best = -1.0;
            for (std::size_t r = 0; r < (reps == 0 ? 1 : reps); ++r)
            {
                W = G;
                cuda_safe_call(cudaStreamSynchronize(hCuda()));
                const auto t0 = std::chrono::steady_clock::now();
                solver(W, L, V);
                cuda_safe_call(cudaStreamSynchronize(hCuda()));
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (best < 0.0 || dt < best){best = dt;}
            }
            return 1.0e3 * best;
        }

        // Cost of one host Hermitian eigendecomposition (LAPACK heevd), best of reps
        inline double calib_time_eig_host(const calib_host_matrix &hG, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, blas_backend>;
            mat_type W, V;
            diagonal_matrix<double, blas_backend> L;
            eigensolver<hermitian_matrix<calib_value_type, blas_backend>> solver;
            W = hG;
            solver(W, L, V);
            double best = -1.0;
            for (std::size_t r = 0; r < (reps == 0 ? 1 : reps); ++r)
            {
                W = hG;
                const auto t0 = std::chrono::steady_clock::now();
                solver(W, L, V);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (best < 0.0 || dt < best){best = dt;}
            }
            return 1.0e3 * best;
        }

        // Solve of a + b w^p = t with p held fixed.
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

    // Calibrate the cost model on this device. 
    inline host_svd_calibration_result calibrate_host_svd_costs()
    {
        using namespace detail;

        host_svd_calibration_result out;
        const host_svd_cost_constants shipped;                // the compiled in defaults
        const host_svd_cost_constants entry = host_svd_costs(); // what is in force now

        // the placement crossovers are calibrated separately (calibrate_placement) and kept
        host_svd_cost_constants fitted = shipped;
        fitted.enabled = true;
        fitted.default_gpu_threshold = entry.default_gpu_threshold;
        fitted.node_host_elements = entry.node_host_elements;
        fitted.host_svd_size = entry.host_svd_size;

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

            // every probe on the device stays there
            host_svd_costs().enabled = false;
            host_svd_costs().host_svd_size = 0.0;

            //timings for gsevd
            const double tg1 = calib_time_device(s64, svd_mode::gesvd, reps);
            const double tg2 = calib_time_device(s128, svd_mode::gesvd, reps);

            //timgin for qr then gesvd
            const double tq1 = calib_time_device(t128, svd_mode::qr_first, reps);
            const double tq2 = calib_time_device(t512, svd_mode::qr_first, reps);

            //host calibrations
            const double th1 = calib_time_host(s16, reps);
            const double th2 = calib_time_host(s128, reps);

            // the gram route's eigensolver on either side, at two sizes
            const calib_host_matrix g64 = calib_gram_matrix(64, rng);
            const calib_host_matrix g256 = calib_gram_matrix(256, rng);
            const double te1 = calib_time_eig_device(g64, reps);
            const double te2 = calib_time_eig_device(g256, reps);
            const double tl1 = calib_time_eig_host(g64, reps);
            const double tl2 = calib_time_eig_host(g256, reps);

            {
                host_svd_cost_constants forced = shipped;
                forced.enabled = true;
                forced.a_host = 0.0;
                forced.b_host = 0.0;
                forced.copy_latency = 0.0;
                forced.pcie_bandwidth = 1.0e12;
                forced.host_svd_size = 0.0;
                host_svd_costs() = forced;
            }
            const double tb = calib_time_device(s128, svd_mode::qr_first, reps);

            double a = 0.0, b = 0.0;
            if (calib_two_point_fit(calib_w(64, 64), tg1, calib_w(128, 128), tg2, shipped.p_gesvd, a, b))
            {
                fitted.a_gesvd = a;
                fitted.b_gesvd = b;
            }
            else{defaulted.push_back("gesvd");}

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

            {
                const double w1 = 64.0 * 64.0 * 64.0, w2 = 256.0 * 256.0 * 256.0;
                if (calib_two_point_fit(w1, te1, w2, te2, shipped.p_heevd, a, b)){fitted.a_heevd = a; fitted.b_heevd = b;}
                else{defaulted.push_back("heevd");}
                if (calib_two_point_fit(w1, tl1, w2, tl2, shipped.p_heevd_host, a, b)){fitted.a_heevd_host = a; fitted.b_heevd_host = b;}
                else{defaulted.push_back("heevd_host");}
            }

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
                << ", host route " << tb << ", heevd " << te1 << "/" << te2 << ", host heevd " << tl1 << "/" << tl2 << ")"
                << "; fitted (shipped): a_gesvd " << fitted.a_gesvd << " (" << shipped.a_gesvd << ")"
                << ", b_gesvd " << fitted.b_gesvd << " (" << shipped.b_gesvd << ")"
                << ", a_qr " << fitted.a_qr << " (" << shipped.a_qr << ")"
                << ", b_qr " << fitted.b_qr << " (" << shipped.b_qr << ")"
                << ", a_host " << fitted.a_host << " (" << shipped.a_host << ")"
                << ", b_host " << fitted.b_host << " (" << shipped.b_host << ")"
                << ", pcie_bandwidth " << fitted.pcie_bandwidth << " (" << shipped.pcie_bandwidth << ")"
                << ", a_heevd " << fitted.a_heevd << " (" << shipped.a_heevd << ")"
                << ", b_heevd " << fitted.b_heevd << " (" << shipped.b_heevd << ")"
                << ", a_heevd_host " << fitted.a_heevd_host << " (" << shipped.a_heevd_host << ")"
                << ", b_heevd_host " << fitted.b_heevd_host << " (" << shipped.b_heevd_host << ")"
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
        reset_host_svd_statistics();
        out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (out.ok){logging::info(out.message);}
        else{logging::warn(out.message);}
        return out;
    }

    namespace detail
    {
        // best of reps calls of f (after one untimed call) in a scope on side, in ms
        template <typename F>
        double calib_best_on(compute_side side, std::size_t reps, F &&f)
        {
            computeScope scope(side);
            f();
            cuda_safe_call(cudaStreamSynchronize(hCuda()));
            double best = -1.0;
            for (std::size_t r = 0; r < reps; ++r)
            {
                const auto t0 = std::chrono::steady_clock::now();
                f();
                cuda_safe_call(cudaStreamSynchronize(hCuda()));
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (best < 0.0 || dt < best){best = dt;}
            }
            return 1.0e3 * best;
        }

        // The element count c^3 from which the device beats the host at every larger probed c, the geometric mean of the last host
        // and first device win.  probe(c, side) times the work on a node of c^3 elements; the sweep stops after two device wins.
        template <typename F>
        double calib_crossover(const std::vector<std::size_t> &cs, F &&probe, std::ostringstream &msg)
        {
            double host_won = 0.0, device_won = 0.0;
            std::size_t wins = 0;
            for (std::size_t c : cs)
            {
                const double n = static_cast<double>(c * c * c);
                const double th = probe(c, compute_side::host);
                const double td = probe(c, compute_side::device);
                msg << " " << c << ":" << th << "/" << td;
                if (td < th)
                {
                    if (wins++ == 0){device_won = n;}
                    if (wins == 2){break;}
                }
                else{host_won = n; wins = 0;}
            }
            if (wins == 0){return 2.0 * host_won;}
            if (host_won == 0.0){return device_won;}
            return std::round(std::sqrt(host_won * device_won));
        }

        // a dense n x n SVD on a device matrix, done on side, the host side paying for the matrix's copy over and its factors' back
        inline double calib_time_small_svd(const calib_host_matrix &hA, compute_side side, std::size_t reps)
        {
            using mat_type = matrix<calib_value_type, cuda_backend>;
            mat_type A0, A, U, Vh, X;
            diagonal_matrix<double, cuda_backend> S;
            A0 = hA;
            singular_value_decomposition<mat_type, false> svd(A0, false);
            return calib_best_on(side, reps, [&]()
            {
                {
                    computeScope device(compute_side::device);
                    A = A0;
                }
                svd(A, S, U, Vh, false, svd_mode::gesvd);
                computeScope device(compute_side::device);
                X = U;
            });
        }

        // the largest n for which a_h + b_h (n^3)^p_h is below a_d + b_d (n^3)^p_d
        inline double calib_size_crossover(double ah, double bh, double ph, double ad, double bd, double pd)
        {
            double last = 0.0;
            for (double n = 1.0; n <= 8192.0; n += 1.0)
            {
                const double w = n * n * n;
                if (ah + bh * std::pow(w, ph) < ad + bd * std::pow(w, pd)){last = n;}
                else if (last > 0.0){break;}
            }
            return last;
        }
    } // namespace detail

    // Calibrate the placement crossovers on this device, each from the host and device times of the same work on device data in a
    // host and in a device scope: host_svd_size from a two point fit of a dense SVD, default_gpu_threshold from a krylov like chain
    // of dependent gemms on a (c^2 x c) node with a scalar read back, and node_host_elements from the decomposition of that node
    // (on the device through the route host_svd_size gives it).  A failure keeps the values in force.
    inline host_svd_calibration_result calibrate_placement()
    {
        using namespace detail;
        using mat_type = matrix<calib_value_type, cuda_backend>;

        host_svd_calibration_result out;
        auto &state = host_svd_counter_data();
        state.placement_pending.store(false);
        auto &costs = host_svd_costs();
        const host_svd_cost_constants entry = costs;
        const host_svd_counters counts = host_svd_statistics();
        const auto t_start = std::chrono::steady_clock::now();
        std::ostringstream msg;
        msg << std::setprecision(3);
        try
        {
            std::mt19937_64 rng(20261018ull);
            const std::size_t reps = 2;
            const std::vector<std::size_t> cs = {4, 6, 8, 12, 16, 24, 32, 48};

            costs.host_svd_size = 0.0;
            const double n1 = 32.0, n2 = 128.0;
            const calib_host_matrix s1 = calib_graded_matrix(32, 32, rng), s2 = calib_graded_matrix(128, 128, rng);
            const double th1 = calib_time_small_svd(s1, compute_side::host, reps), th2 = calib_time_small_svd(s2, compute_side::host, reps);
            const double td1 = calib_time_small_svd(s1, compute_side::device, reps), td2 = calib_time_small_svd(s2, compute_side::device, reps);
            const auto lap = [&t_start]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
            msg << "svd (n:host/device ms) 32:" << th1 << "/" << td1 << " 128:" << th2 << "/" << td2 << " at " << lap() << " s";
            double ah = 0.0, bh = 0.0, ad = 0.0, bd = 0.0;
            const double w1 = n1 * n1 * n1, w2 = n2 * n2 * n2;
            if (!calib_two_point_fit(w1, th1, w2, th2, entry.p_host, ah, bh) || !calib_two_point_fit(w1, td1, w2, td2, entry.p_gesvd, ad, bd))
            {
                throw std::runtime_error("degenerate svd probe");
            }
            costs.host_svd_size = calib_size_crossover(ah, bh, entry.p_host, ad, bd, entry.p_gesvd);

            msg << "; gemm chain (c:host/device ms)";
            const double gemm = calib_crossover(cs, [&](std::size_t c, compute_side side)
            {
                mat_type A, B, C, D;
                A = calib_graded_matrix(c * c, c, rng, 0.0);
                B = calib_graded_matrix(c, c, rng, 0.0);
                calib_value_type sum(0.0);
                return calib_best_on(side, reps, [&]()
                {
                    for (std::size_t k = 0; k < 2; ++k)
                    {
                        C = A * B;
                        D = C * B;
                        auto d = D.reinterpret_shape(D.size());
                        sum += dot_product(conj(d), d);
                    }
                });
            }, msg);

            msg << " at " << lap() << " s; node decomposition";
            const double node = calib_crossover(cs, [&](std::size_t c, compute_side side)
            {
                mat_type A0, A, U, Vh, X;
                diagonal_matrix<double, cuda_backend> S;
                A0 = calib_graded_matrix(c * c, c, rng);
                singular_value_decomposition<mat_type, false> svd(A0, false);
                return calib_best_on(side, reps, [&]()
                {
                    {
                        computeScope device(compute_side::device);
                        A = A0;
                    }
                    svd(A, S, U, Vh, false);
                    computeScope device(compute_side::device);
                    X = U;
                });
            }, msg);

            costs.default_gpu_threshold = gemm;
            costs.node_host_elements = node;
            out.ok = true;
        }
        catch (const std::exception &ex)
        {
            costs = entry;
            msg << "; failed, keeping the constants in force: " << ex.what();
        }
        catch (...)
        {
            costs = entry;
            msg << "; failed, keeping the constants in force";
        }
        state.host.store(counts.host);
        state.device.store(counts.device);
        state.declined.store(counts.declined);
        state.host_eig.store(counts.host_eig);
        state.device_eig.store(counts.device_eig);
        out.costs = costs;
        out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::ostringstream head;
        head << "placement crossovers " << (out.ok ? "calibrated" : "not calibrated") << " in " << out.seconds << " s: default_gpu_threshold "
             << costs.default_gpu_threshold << ", node_host_elements " << costs.node_host_elements << ", host_svd_size " << costs.host_svd_size
             << " (" << msg.str() << ")";
        out.message = head.str();
        if (out.ok){logging::info(out.message);}
        else{logging::warn(out.message);}
        return out;
    }
} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_HOST_SVD_CALIBRATION_CUH_
