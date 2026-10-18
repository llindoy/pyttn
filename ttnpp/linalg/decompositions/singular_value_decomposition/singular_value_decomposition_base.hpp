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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_BASE_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_BASE_HPP_

#include "../decompositions_common.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <string>

namespace linalg
{
    // How a dense singular value decomposition engine is asked to factorise a tall matrix;
    // only the cuda engine distinguishes the modes.
    //
    //   gesvd    - gesvd
    //   qr_first - Householder QR, SVD of the small R, U = Q U_R. 
    //   qr_only  - QR alone: U <- Q, the V^H slot <- R and S <- norm preserving placeholder
    //   qr_no_values - as qr_only with S zeroed, for a caller that reads nothing of the spectrum (the placeholder is a read back on a device)
    enum class svd_mode
    {
        gesvd = 0,
        qr_first = 1,
        qr_only = 2,
        qr_no_values = 3
    };

    struct host_svd_cost_constants
    {
        // off by default
        bool enabled = false;

        //fit on an A100 over square shaped matrices
        double a_gesvd = 0.3501;
        double b_gesvd = 4.193e-2;
        double p_gesvd = 0.3885;
        double a_qr = 0.0;
        double b_qr = 2.788e-4;
        double p_qr = 0.556;
        // LAPACK, through the blas engine (gesdd, with its gesvd fallback)
        double a_host = 0.045;
        double b_host = 1.126e-5;
        double p_host = 0.846;

        // estimates of band width and copy latency
        double pcie_bandwidth = 2.89;
        double copy_latency = 0.015;

        // scale for real
        double real_scale_device = 0.695;
        double real_scale_host = 0.436;

        // the Hermitian eigensolver of the gram route, as a + b w^p ms with w = n^3 for an n x n matrix: cuSOLVER heevd and LAPACK heevd
        // on one host thread, fit on an A100 (crossover near n = 80)
        double a_heevd = 0.5653;
        double b_heevd = 4.696e-3;
        double p_heevd = 0.3885;
        double a_heevd_host = 0.1707;
        double b_heevd_host = 1.727e-5;
        double p_heevd_host = 0.846;

        // The placement crossovers, calibrated on the device by calibrate_placement.  Setting the last two to 0 keeps every
        // decomposition of a device node on the device.
        //   default_gpu_threshold - the gpu_threshold of a state that has not set one (elements of a node's largest set)
        //   node_host_elements - a device node whose largest set has at most this many elements is decomposed on the host
        //   host_svd_size - a dense SVD or Hermitian eigendecomposition on the device whose matrix (the R factor of the QR first
        //                   route) has no dimension above this is done by LAPACK on the host
        double default_gpu_threshold = 4096.0;
        double node_host_elements = 8000.0;
        double host_svd_size = 256.0;
    };

    // the outcome of a calibration
    struct host_svd_calibration_result
    {
        bool ok = false;               // whether every option was fitted
        double seconds = 0.0;          // wall time of the whole calibration
        std::string message;           // the fitted constants, and any route left at its default
        host_svd_cost_constants costs; // the constants in force after the calibration
    };

    // How many decompositions each route has performed
    struct host_svd_counters
    {
        std::size_t host = 0;      // decompositions LAPACK performed
        std::size_t device = 0;    // decompositions cuSOLVER performed
        std::size_t declined = 0;  // host route wanted by the model but not take
        std::size_t host_eig = 0;   // gram eigendecompositions LAPACK performed
        std::size_t device_eig = 0; // gram eigendecompositions cuSOLVER performed
    };

    struct host_svd_state
    {
        host_svd_cost_constants costs;
        std::atomic<std::size_t> host{0};
        std::atomic<std::size_t> device{0};
        std::atomic<std::size_t> declined{0};
        std::atomic<std::size_t> host_eig{0};
        std::atomic<std::size_t> device_eig{0};
        // the calibration of the placement crossovers, registered by the cuda module and run once before they are first read
        host_svd_calibration_result (*placement_calibration)() = nullptr;
        std::atomic<bool> placement_pending{true};
        bool placement_enabled = true;
    };

    namespace detail
    {
        inline host_svd_state &host_svd_state_storage()
        {
            static host_svd_state s;
            return s;
        }
        inline host_svd_state *&host_svd_state_pointer()
        {
            static host_svd_state *p = &host_svd_state_storage();
            return p;
        }
        inline host_svd_state &host_svd_counter_data() { return *host_svd_state_pointer(); }
    } // namespace detail

    inline host_svd_cost_constants &host_svd_costs() { return detail::host_svd_state_pointer()->costs; }

    // host_svd_costs, with the placement crossovers calibrated on this device first if that is still pending
    inline host_svd_cost_constants &placement_costs()
    {
        auto &s = detail::host_svd_counter_data();
        if (s.placement_calibration != nullptr && s.placement_pending.load(std::memory_order_relaxed) && s.placement_pending.exchange(false)){s.placement_calibration();}
        return s.costs;
    }

    // whether a dense decomposition of an m x n matrix requested on the device is done on the host instead
    inline bool small_decomposition_on_host(std::size_t m, std::size_t n)
    {
        const double limit = host_svd_costs().host_svd_size;
        return limit > 0.0 && static_cast<double>(m) <= limit && static_cast<double>(n) <= limit;
    }

    inline void *host_svd_state_address() { return static_cast<void *>(&detail::host_svd_state_storage()); }
    inline void *host_svd_state_in_use() { return static_cast<void *>(detail::host_svd_state_pointer()); }
    inline void adopt_host_svd_state(void *p)
    {
        if (p != nullptr){detail::host_svd_state_pointer() = static_cast<host_svd_state *>(p);}
    }

    inline host_svd_counters host_svd_statistics()
    {
        auto &s = detail::host_svd_counter_data();
        host_svd_counters c;
        c.host = s.host.load(std::memory_order_relaxed);
        c.device = s.device.load(std::memory_order_relaxed);
        c.declined = s.declined.load(std::memory_order_relaxed);
        c.host_eig = s.host_eig.load(std::memory_order_relaxed);
        c.device_eig = s.device_eig.load(std::memory_order_relaxed);
        return c;
    }

    inline void reset_host_svd_statistics()
    {
        auto &s = detail::host_svd_counter_data();
        s.host.store(0, std::memory_order_relaxed);
        s.device.store(0, std::memory_order_relaxed);
        s.declined.store(0, std::memory_order_relaxed);
        s.host_eig.store(0, std::memory_order_relaxed);
        s.device_eig.store(0, std::memory_order_relaxed);
    }

    // estimate of device svd cost based on size.
    inline double modelled_device_svd_time(std::size_t m, std::size_t n, bool tall, std::size_t value_bytes)
    {
        const host_svd_cost_constants &c = host_svd_costs();
        const double w = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(n);
        const double wr = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
        const double scale = (value_bytes >= 2 * sizeof(double)) ? 1.0 : c.real_scale_device;
        const double small = c.a_gesvd + c.b_gesvd * std::pow(wr, c.p_gesvd);
        if (tall){return scale * (c.a_qr + c.b_qr * std::pow(w, c.p_qr) + small);}
        return scale * (c.a_gesvd + c.b_gesvd * std::pow(w, c.p_gesvd));
    }

    // estimate of host svd cost based on size.
    inline double modelled_host_svd_time(std::size_t m, std::size_t n, std::size_t ku, std::size_t value_bytes, std::size_t real_bytes)
    {
        const host_svd_cost_constants &c = host_svd_costs();
        const double w = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(n);
        const double bytes = static_cast<double>(value_bytes) * (static_cast<double>(m) * static_cast<double>(n) + static_cast<double>(m) * static_cast<double>(ku) + static_cast<double>(n) * static_cast<double>(n)) + static_cast<double>(real_bytes) * static_cast<double>(n);
        // bandwidth in GB/s, times in ms: bytes / (BW * 1e6) ms
        const double transfer = (c.pcie_bandwidth > 0.0) ? bytes / (c.pcie_bandwidth * 1.0e6) : 0.0;
        const double scale = (value_bytes >= 2 * sizeof(double)) ? 1.0 : c.real_scale_host;
        return scale * (c.a_host + c.b_host * std::pow(w, c.p_host) + 4.0 * c.copy_latency) + transfer;
    }

    inline bool host_svd_preferred(std::size_t m, std::size_t n, std::size_t ku, bool tall, std::size_t value_bytes, std::size_t real_bytes)
    {
        if (!host_svd_costs().enabled){return false;}
        if (m == 0 || n == 0){return false;}
        return modelled_host_svd_time(m, n, ku, value_bytes, real_bytes) < modelled_device_svd_time(m, n, tall, value_bytes);
    }

    // estimate of the device Hermitian eigensolver's cost for an n x n matrix
    inline double modelled_device_eig_time(std::size_t n, std::size_t value_bytes)
    {
        const host_svd_cost_constants &c = host_svd_costs();
        const double w = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
        const double scale = (value_bytes >= 2 * sizeof(double)) ? 1.0 : c.real_scale_device;
        return scale * (c.a_heevd + c.b_heevd * std::pow(w, c.p_heevd));
    }

    // estimate of the host Hermitian eigensolver's cost for an n x n matrix, with the matrix sent over and its eigenpairs back
    inline double modelled_host_eig_time(std::size_t n, std::size_t value_bytes, std::size_t real_bytes)
    {
        const host_svd_cost_constants &c = host_svd_costs();
        const double w = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
        const double bytes = static_cast<double>(value_bytes) * 2.0 * static_cast<double>(n) * static_cast<double>(n) + static_cast<double>(real_bytes) * static_cast<double>(n);
        const double transfer = (c.pcie_bandwidth > 0.0) ? bytes / (c.pcie_bandwidth * 1.0e6) : 0.0;
        const double scale = (value_bytes >= 2 * sizeof(double)) ? 1.0 : c.real_scale_host;
        return scale * (c.a_heevd_host + c.b_heevd_host * std::pow(w, c.p_heevd_host) + 3.0 * c.copy_latency) + transfer;
    }

    // whether the host route is enabled and the model has an n x n Hermitian eigendecomposition cheaper on the host
    inline bool host_eig_preferred(std::size_t n, std::size_t value_bytes, std::size_t real_bytes)
    {
        if (!host_svd_costs().enabled || n == 0){return false;}
        return modelled_host_eig_time(n, value_bytes, real_bytes) < modelled_device_eig_time(n, value_bytes);
    }

    enum svd_result_ordering
    {
        usv,
        vsu
    };

    namespace internal
    {
        struct svd_result_validation
        {
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_diagonal_matrix_type<vals_type>::value && traits<vals_type>::is_resizable, void>::type singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                if ((eigs.shape(0) != minmn) || (mat.shape(1) != minmn))
                {
                    // print out an info statement indicating that the eigensolver is resizing the eigenvalues array.
                    CALL_AND_HANDLE(eigs.resize(minmn, minmn), "Failed to reshape the singular values vector.");
                }
            }
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_diagonal_matrix_type<vals_type>::value && !traits<vals_type>::is_resizable, void>::type singular_values(const matrix_type &mat, vals_type &eigs)
            {
                ASSERT(((eigs.shape(0) == mat.shape(0)) && (mat.shape(1) == eigs.shape(1))), "The input singular values array does not have the correct shape.");
            }

            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_dense_tensor<vals_type>::value && traits<vals_type>::rank == 1 && traits<vals_type>::is_resizable, void>::type singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                if (minmn != eigs.shape(0))
                {
                    // print out an info statement indicating that the eigensolver is resizing the singular values array.
                    CALL_AND_HANDLE(eigs.resize(minmn), "Failed to reshape the singular values vector.");
                }
            }
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_dense_tensor<vals_type>::value && traits<vals_type>::rank == 1 && !traits<vals_type>::is_resizable, void>::type singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                ASSERT(minmn == eigs.shape(0), "The input singular values array does not have the correct shape.");
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<traits<vecs_type>::is_mutable, void>::type left_singular_vectors(const matrix_type &mat, vecs_type &U)
            {
                if (U.shape(0) != mat.shape(0) || U.shape(1) != mat.shape(0))
                {
                    // print out an info statement indicating that the eigensolver is resizing the eigenvector matrix.
                    CALL_AND_HANDLE(U.resize(mat.shape(0), mat.shape(0)), "Failed to reshape the left singular vectors matrix.");
                }
            }
            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<!traits<vecs_type>::is_mutable, void>::type left_singular_vectors(const matrix_type &mat, vecs_type &U)
            {
                ASSERT(U.shape(0) == mat.shape(0) && U.shape(1) == mat.shape(0), "The input left singular vector matrix does not have the correct shape.");
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<traits<vecs_type>::is_mutable, void>::type right_singular_vectors(const matrix_type &mat, vecs_type &VT)
            {
                if (VT.shape(0) != mat.shape(1) || VT.shape(1) != mat.shape(1))
                {
                    // print out an info statement indicating that the eigensolver is resizing the eigenvector matrix.
                    CALL_AND_HANDLE(VT.resize(mat.shape(1), mat.shape(1)), "Failed to reshape the right singular vectors matrix.");
                }
            }
            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<!traits<vecs_type>::is_mutable, void>::type right_singular_vectors(const matrix_type &mat, vecs_type &VT)
            {
                ASSERT(VT.shape(0) == mat.shape(1) && VT.shape(1) == mat.shape(1), "The input left singular vector matrix does not have the correct shape.");
            }

            // validation functions for computing the minimal number of singular values and vectors required to fill the tensor
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_diagonal_matrix_type<vals_type>::value && traits<vals_type>::is_resizable, void>::type minimal_singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                if (eigs.shape(0) != minmn && eigs.shape(1) != minmn)
                {
                    CALL_AND_HANDLE(eigs.resize(minmn, minmn), "Failed to reshape the singular values vector.");
                }
            }
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_diagonal_matrix_type<vals_type>::value && !traits<vals_type>::is_resizable, void>::type minimal_singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                ASSERT(((eigs.shape(0) == minmn) && (mat.shape(1) == minmn)), "The input singular values array does not have the correct shape.");
            }

            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_dense_tensor<vals_type>::value && traits<vals_type>::rank == 1 && traits<vals_type>::is_resizable, void>::type minimal_singular_values(const matrix_type &mat, vals_type &eigs)
            {
                CALL_AND_RETHROW(singular_values(mat, eigs));
            }
            template <typename matrix_type, typename vals_type>
            static inline typename std::enable_if<is_dense_tensor<vals_type>::value && traits<vals_type>::rank == 1 && !traits<vals_type>::is_resizable, void>::type minimal_singular_values(const matrix_type &mat, vals_type &eigs)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                ASSERT(minmn == eigs.shape(0), "The input singular values array does not have the correct shape.");
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<traits<vecs_type>::is_mutable, void>::type minimal_left_singular_vectors(const matrix_type &mat, vecs_type &U)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                if (U.shape(0) != mat.shape(0) || U.shape(1) != minmn)
                {
                    // print out an info statement indicating that the eigensolver is resizing the eigenvector matrix.
                    CALL_AND_HANDLE(U.resize(mat.shape(0), minmn), "Failed to reshape the left singular vectors matrix.");
                }
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<!traits<vecs_type>::is_mutable, void>::type minimal_left_singular_vectors(const matrix_type &mat, vecs_type &U)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                ASSERT(U.shape(0) == mat.shape(0) && U.shape(1) == minmn, "The input left singular vector matrix does not have the correct shape.");
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<traits<vecs_type>::is_mutable, void>::type minimal_right_singular_vectors(const matrix_type &mat, vecs_type &VT)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                if (VT.shape(0) != minmn || VT.shape(1) != mat.shape(1))
                {
                    // print out an info statement indicating that the eigensolver is resizing the eigenvector matrix.
                    CALL_AND_HANDLE(VT.resize(minmn, mat.shape(1)), "Failed to reshape the right singular vectors matrix.");
                }
            }
            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<!traits<vecs_type>::is_mutable, void>::type minimal_right_singular_vectors(const matrix_type &mat, vecs_type &VT)
            {
                auto minmn = (mat.shape(0) < mat.shape(1) ? mat.shape(0) : mat.shape(1));
                ASSERT(VT.shape(0) == minmn && VT.shape(1) == mat.shape(1), "The input left singular vector matrix does not have the correct shape.");
            }

            template <typename matrix_type, typename vecs_type>
            static inline typename std::enable_if<traits<vecs_type>::is_mutable, void>::type inplace_singular_vectors(const matrix_type &mat, vecs_type &R)
            {
                auto M = mat.shape(1);
                auto N = mat.shape(0);
                if (M < N)
                {
                    if (R.shape(0) != M || R.shape(1) != M)
                    {
                        CALL_AND_HANDLE(R.resize(M, M), "Failed to resizes the right singular vector matrix for the inplace transform.");
                    }
                }
                else
                {
                    if (R.shape(0) != N || R.shape(1) != N)
                    {
                        CALL_AND_HANDLE(R.resize(N, N), "Failed to resizes the left singular vector matrix for the inplace transform.");
                    }
                }
            }

        }; // struct svd_result_validation

        template <typename T, typename backend, bool use_divide_and_conquer = true>
        struct singular_value_decomposition_helper;
        
        template <typename matrix_type, bool use_divide_and_conquer = true, typename enabler = void>
        class dense_matrix_singular_value_decomposition
        {
            using value_type = typename std::remove_cv<typename traits<matrix_type>::value_type>::type;
            using backend_type = typename traits<matrix_type>::backend_type;
            using int_type = typename traits<backend_type>::int_type;

            using size_type = typename traits<backend_type>::size_type;
            using mem_trans = memory::transfer<backend_type, backend_type>;
        public:
            dense_matrix_singular_value_decomposition();
            dense_matrix_singular_value_decomposition(size_type m, size_type n, bool requires_matrix = true) ;
            template <typename mat_type, typename = typename std::enable_if<is_tensor<mat_type>::value, void>::type, typename = valid_decomp_matrix_type<matrix_type, mat_type, void>>
            dense_matrix_singular_value_decomposition(const mat_type &mat, bool requires_matrix = true);

            /////////////////////////////////////////////////////////////////////////////////////////
            // Functions for resizing the internal buffers required for computing a singular values//
            // decomposition                                                                       //
            /////////////////////////////////////////////////////////////////////////////////////////
            void resize(size_type m, size_type n, bool /*requires_matrix*/ = true); 
            
            template <typename mat_type>
            valid_decomp_matrix_type<matrix_type, mat_type, void> resize(const mat_type &mat, bool requires_matrix = true);
            void resize_work_space(size_type worksize);

            /////////////////////////////////////////////////////////////////////////////////////////
            // Functions for clearing the single value decomposition engine
            /////////////////////////////////////////////////////////////////////////////////////////
            void clear();

            /////////////////////////////////////////////////////////////////////////////////////////
            // Functions for computing the singular values decomposition of a general dense matrix //
            /////////////////////////////////////////////////////////////////////////////////////////

            // Functions for just computing the singular values
            template <typename mat_type, typename vals_type>
            valid_decomp_func<matrix_type, mat_type, void, validate_real_vals_type, vals_type> operator()(const mat_type &mat, vals_type &S);

            // Functions for computing the singular values and left and right singular vectors
            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            valid_decomp_func<matrix_type, mat_type, void, validate_real_vals_vecs_rl_type, vals_type, uvecs_type, vvecs_type> operator()(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh, bool compute_full = true);

            //////////////////////////////////////////////////////////////////////////////////////////
            //  Functions for determining the optimal workspace for singular valuesdecomposition    //
            //////////////////////////////////////////////////////////////////////////////////////////
            template <typename mat_type, typename vals_type>
            valid_decomp_func<matrix_type, mat_type, size_type, validate_vals_type, vals_type> query_work_space(const mat_type &mat, vals_type &S);

            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            valid_decomp_func<matrix_type, mat_type, size_type, validate_real_vals_vecs_rl_type, vals_type, uvecs_type, vvecs_type> query_work_space(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh, bool compute_full = true);
        };

    } // namespace internal
} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_BASE_HPP_
