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

#ifndef PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_CUDA_HPP_
#define PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_CUDA_HPP_

#include "singular_value_decomposition_base.hpp"
// the host worker of the host route below is the blas engine itself, LAPACK and all
#include "singular_value_decomposition_blas.hpp"

#include "../../backends/cuda/cuda_backend.cuh"
#include "../../backends/cuda/cusolver_wrapper.cuh"
#include "../../backends/cuda/host_dispatch.cuh"
#include "../../utils/memory_helper.cuh"

#include <algorithm>
#include <limits>

//TODO: Need to fix the code here.  We want to get this working like the CPU code with both inplace and out of place operations.
//In general we want to have this working with the decomposition engine object defined in singular_value_decomposition_blas.hpp
//which we will want to move to singular_value_decomposition.hpp.
//ToDO: Add support for minimal and inplace decompositions.  Additionally add support for gesvdj.
namespace linalg
{
    namespace internal
    {

        template <typename T>
        struct singular_value_decomposition_helper<T, cuda_backend, false>
        {
            using backend_type = cuda_backend;

            using int_type = typename traits<backend_type>::int_type;
            using size_type = typename traits<backend_type>::size_type;
            using value_type = typename linalg::device_type<T, backend_type>::type;
            using memfill = memory::filler<T, backend_type>;
            using real_type = typename linalg::get_real_type<T>::type;

            struct additional_working
            {
                tensor<real_type, 1, cuda_backend> m_rwork;
                tensor<int, 1, backend_type> m_gpu_info;
                tensor<int, 1> m_cpu_info;
                void resize(size_type m, size_type n)
                {
                    size_type mn = m < n ? m : n;
                    CALL_AND_HANDLE(m_rwork.resize(mn - 1), "Failed to resize rwork array.");
                    m_gpu_info.resize(1);
                    m_cpu_info.resize(1);

                }
                void clear() { CALL_AND_RETHROW(m_rwork.clear()); CALL_AND_RETHROW(m_cpu_info.clear()); CALL_AND_RETHROW(m_gpu_info.clear());}
            };
            static inline void call(bool compute_vectors, const int_type M, const int_type N, value_type *A, const int_type LDA, real_type *S, value_type *U, const int_type LDU, value_type *VT, const int_type LDVT, value_type *WORK, const int_type LWORK, additional_working &working)
            {
                char JOBZ = (compute_vectors ? 'A' : 'N');
                CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd(JOBZ, JOBZ, N, M, A, LDA, S, VT, LDVT, U, LDU, WORK, LWORK, working.m_rwork.buffer(), working.m_gpu_info.buffer()));
                CALL_AND_HANDLE(working.m_cpu_info = working.m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                CALL_AND_HANDLE(cusolver::gesvd_error_handling(working.m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
            }

            static inline int_type query_worksize(bool compute_vectors, const int_type M, const int_type N, value_type *A, const int_type LDA, real_type *S, value_type *U, const int_type LDU, value_type *VT, const int_type LDVT, additional_working &working)
            {
                value_type worksize;
                int_type lwork = -1;
                char JOBZ = (compute_vectors ? 'A' : 'N');
                CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd(JOBZ, JOBZ, N, M, A, LDA, S, VT, LDVT, U, LDU, &worksize, lwork, working.m_rwork.buffer(), working.m_gpu_info.buffer()));

                CALL_AND_HANDLE(working.m_cpu_info = working.m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                CALL_AND_HANDLE(cusolver::gesvd_error_handling(working.m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
                CALL_AND_RETHROW(return internal::worksize_as_integer(worksize));
            }

            static inline void call_inplace(const int_type M, const int_type N, value_type *A, const int_type LDA, real_type *S, value_type *R, const int_type LDR, value_type *WORK, const int_type LWORK, additional_working &working)
            {
                int_type MM = N;
                int_type NN = M;
                value_type nref;
                // if MM < NN then the second possible result argument (U^T) is not referenced so R must store (VT^T) and A will store U^T on exit
                if (MM < NN)
                {
                    CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd('A', 'O', MM, NN, A, LDA, S, R, LDR, &nref, 1, WORK, LWORK, working.m_rwork.buffer(), working.m_gpu_info.buffer()));
                }
                // otherwise the first result argument (VT^T) is not referenced
                else
                {
                    CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd('O', 'A', MM, NN, A, LDA, S, &nref, 1, R, LDR, WORK, LWORK, working.m_rwork.buffer(), working.m_gpu_info.buffer()));
                }
                CALL_AND_HANDLE(working.m_cpu_info = working.m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                CALL_AND_HANDLE(cusolver::gesvd_error_handling(working.m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
            }

            static inline int_type query_worksize_inplace(const int_type M, const int_type N, value_type *A, const int_type LDA, real_type *S, value_type *R, const int_type LDR, additional_working &working)
            {
                value_type worksize, nref;
                int_type lwork = -1;
                int_type MM = N;
                int_type NN = M;
                // if MM < NN then the second possible result argument (U^T) is not referenced so R must store (VT^T) and A will store U^T on exit
                if (MM < NN)
                {
                    CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd('A', 'O', MM, NN, A, LDA, S, R, LDR, &nref, 1, &worksize, lwork, working.m_rwork.buffer(), working.m_gpu_info.buffer()));
                }
                // otherwise the first result argument (VT^T) is not referenced
                else
                {
                    CALL_AND_RETHROW(backend_algebra<backend_type>::gesvd('O', 'A', MM, NN, A, LDA, S, &nref, 1, R, LDR, &worksize, lwork, working.m_rwork.buffer(), working.m_gpu_info.buffer()));
                }

                CALL_AND_HANDLE(working.m_cpu_info = working.m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                CALL_AND_HANDLE(cusolver::gesvd_error_handling(working.m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
                CALL_AND_RETHROW(return internal::worksize_as_integer(worksize));
            }
        };

        // A grow-only page locked staging buffer for the host route; copying an engine does
        // not copy it.
        template <typename P>
        struct svd_pinned_buffer
        {
            using allocator = memory::pinned_host_allocator<P>;
            P *ptr = nullptr;
            std::size_t size = 0;

            svd_pinned_buffer() = default;
            svd_pinned_buffer(const svd_pinned_buffer &) : ptr(nullptr), size(0) {}
            svd_pinned_buffer &operator=(const svd_pinned_buffer &) { return *this; }
            svd_pinned_buffer(svd_pinned_buffer &&o) noexcept : ptr(o.ptr), size(o.size)
            {
                o.ptr = nullptr;
                o.size = 0;
            }
            svd_pinned_buffer &operator=(svd_pinned_buffer &&o) noexcept
            {
                if (this != &o)
                {
                    release();
                    ptr = o.ptr;
                    size = o.size;
                    o.ptr = nullptr;
                    o.size = 0;
                }
                return *this;
            }
            ~svd_pinned_buffer()
            {
                try
                {
                    release();
                }
                catch (...)
                {
                }
            }

            void resize(std::size_t n)
            {
                if (n <= size){return;}
                CALL_AND_HANDLE(release(), "Failed to free a singular value decomposition staging buffer.");
                CALL_AND_HANDLE(ptr = allocator::allocate(n), "Failed to allocate a page locked singular value decomposition staging buffer.");
                size = n;
            }

            void release()
            {
                if (ptr != nullptr){CALL_AND_HANDLE(allocator::deallocate(ptr), "Failed to free a page locked singular value decomposition staging buffer.");}
                ptr = nullptr;
                size = 0;
            }
        };

        template <typename matrix_type>
        class dense_matrix_singular_value_decomposition<matrix_type, false, typename std::enable_if<is_dense_matrix<matrix_type>::value && std::is_same<typename traits<matrix_type>::backend_type, cuda_backend>::value, void>::type>
        {
        public:
            using int_type = typename traits<cuda_backend>::int_type;
            using value_type = typename std::remove_cv<typename traits<matrix_type>::value_type>::type;
            using real_type = typename get_real_type<value_type>::type;
            using backend_type = cuda_backend;
            using size_type = typename traits<backend_type>::size_type;
            using mem_trans = memory::transfer<backend_type, backend_type>;

        protected:
            tensor<value_type, 1, backend_type> m_work;
            tensor<value_type, 2, backend_type> m_mat;

            tensor<real_type, 1, backend_type> m_rwork;
            tensor<int, 1, backend_type> m_gpu_info;
            tensor<int, 1> m_cpu_info;
            tensor<value_type, 1, backend_type> m_nref;

            // QR-first tall skinny SVD scratch
            tensor<value_type, 1, backend_type> m_tau;
            tensor<value_type, 2, backend_type> m_r;
            tensor<value_type, 2, backend_type> m_ur;

            // ---- the host route ----------------------------------------------------------
            // the page locked staging of the input and of the three results
            svd_pinned_buffer<value_type> m_pin_a;
            svd_pinned_buffer<value_type> m_pin_u;
            svd_pinned_buffer<value_type> m_pin_v;
            svd_pinned_buffer<real_type> m_pin_s;
            // the host worker: the blas engine, unmodified, with its own buffers
            using host_matrix_type = matrix<value_type, blas_backend>;
            using host_engine_type = dense_matrix_singular_value_decomposition<host_matrix_type, true>;
            host_engine_type m_host_svd;
            host_matrix_type m_hin, m_hu, m_hvh;
            diagonal_matrix<real_type, blas_backend> m_hs;
            // how many singular values of the last decomposition are still sitting in
            // m_pin_s (0 unless the last decomposition took the host route)
            size_type m_host_s = 0;

        public:
            // Aspect ratio above which a tall skinny matrix takes the QR-first route
            // (Householder QR followed by an SVD of the small R factor) rather than a
            // whole-matrix gesvd.
            static constexpr double qr_first_aspect() { return 1.5; }

            static bool qr_first_eligible(size_type m, size_type n)
            {
                if (n == 0){return false;}
                return static_cast<double>(m) >= qr_first_aspect() * static_cast<double>(n);
            }

            // Whether the cost model puts this decomposition on the host; m, n are the
            // column major dimensions cuSOLVER would see (m >= n).
            static bool host_svd_route(size_type m, size_type n, size_type ku, bool tall)
            {
                return host_svd_preferred(static_cast<std::size_t>(m), static_cast<std::size_t>(n), static_cast<std::size_t>(ku), tall, sizeof(value_type), sizeof(real_type));
            }

            // The singular values of the last decomposition if it took the host route, so that
            // a caller needing them there need not copy them back (0/nullptr otherwise).
            size_type host_singular_values() const { return m_host_s; }
            const real_type *host_singular_value_data() const { return m_pin_s.ptr; }

        protected:
            void resize_qr_buffers(size_type m, size_type n)
            {
                size_type minmn = m < n ? m : n;
                if (m_tau.size() < minmn)
                {
                    CALL_AND_HANDLE(m_tau.resize(minmn), "Failed to resize tau buffer.");
                }
                if (m_r.shape(0) < minmn || m_r.shape(1) < minmn)
                {
                    CALL_AND_HANDLE(m_r.resize(minmn, minmn), "Failed to resize R buffer.");
                    CALL_AND_HANDLE(m_ur.resize(minmn, minmn), "Failed to resize U_R buffer.");
                }
            }

        public:
            dense_matrix_singular_value_decomposition()
            {
                try
                {
                    CALL_AND_HANDLE(m_gpu_info.resize(1), "Failed to allocate gpu info buffer.");
                    CALL_AND_HANDLE(m_cpu_info.resize(1), "Failed to allocate cpu info buffer.");
                    CALL_AND_HANDLE(m_nref.resize(1), "Failed to allocate nref buffer.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct singular value decomposition object.");
                }
            }

            dense_matrix_singular_value_decomposition(size_type m, size_type n, bool requires_square_matrix = true)
            try : dense_matrix_singular_value_decomposition()
            {
                CALL_AND_HANDLE(resize(m, n, requires_square_matrix), "Failed to resize internal buffers.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct singular value decomposition object.");
            }

            template <typename mat_type, typename = typename std::enable_if<is_tensor<mat_type>::value, void>::type, typename = valid_decomp_matrix_type<matrix_type, mat_type, void>>
            dense_matrix_singular_value_decomposition(const mat_type &mat, bool requires_square_matrix = true)
            try : dense_matrix_singular_value_decomposition(mat.shape(0), mat.shape(1), requires_square_matrix) {}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to construct singular value decomposition object.");
            }

            /////////////////////////////////////////////////////////////////////////////////////////
            // Functions for resizing the internal buffers required for computing a singular values//
            // decomposition                                                                       //
            /////////////////////////////////////////////////////////////////////////////////////////
            void resize(size_type m, size_type n, bool requires_square_matrix = true)
            {
                try
                {
                    if (requires_square_matrix)
                    {
                        size_type maxmn = m < n ? n : m;
                        CALL_AND_HANDLE(m_mat.resize(maxmn, maxmn), "Failed to resize singular value decomposition engine object.  Failed when resizing internal matrix.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(m_mat.resize(m, n), "Failed to resize singular value decomposition engine object.  Failed when resizing internal matrix.");
                    }
                    size_type minmn = m < n ? m : n;
                    CALL_AND_HANDLE(m_rwork.resize(minmn - 1), "Failed to resize rwork array.");
                    CALL_AND_HANDLE(resize_qr_buffers(m, n), "Failed to resize the QR-first buffers.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize singular value decomposition engine object.");
                }
            }

            template <typename mat_type>
            valid_decomp_matrix_type<matrix_type, mat_type, void> resize(const mat_type &mat, bool requires_square_matrix = true)
            {
                CALL_AND_HANDLE(resize(mat.shape(0), mat.shape(1), requires_square_matrix), "Failed to resize singular value decomposition object from a matrix.");
            }

            void resize_work_space(size_type worksize)
            {
                if (m_work.size() < worksize)
                {
                    CALL_AND_HANDLE(m_work.resize(worksize), "Failed to resize workspace of eigensolver object.");
                }
            }

            void clear()
            {
                try
                {
                    CALL_AND_HANDLE(m_mat.clear(), "Failed to clear the mat matrix.");
                    CALL_AND_HANDLE(m_work.clear(), "Failed to clear the work array.");
                    CALL_AND_HANDLE(m_rwork.clear(), "Failed to clear the rwork array.");
                    CALL_AND_HANDLE(m_nref.clear(), "Failed to clear the nref array.");
                    CALL_AND_HANDLE(m_tau.clear(), "Failed to clear the tau array.");
                    CALL_AND_HANDLE(m_r.clear(), "Failed to clear the R buffer.");
                    CALL_AND_HANDLE(m_ur.clear(), "Failed to clear the U_R buffer.");
                    // the host route's staging and worker
                    CALL_AND_HANDLE(m_pin_a.release(), "Failed to free the host route's input staging buffer.");
                    CALL_AND_HANDLE(m_pin_u.release(), "Failed to free the host route's left vector staging buffer.");
                    CALL_AND_HANDLE(m_pin_v.release(), "Failed to free the host route's right vector staging buffer.");
                    CALL_AND_HANDLE(m_pin_s.release(), "Failed to free the host route's singular value staging buffer.");
                    CALL_AND_HANDLE(m_hin.clear(), "Failed to clear the host route's input matrix.");
                    CALL_AND_HANDLE(m_hu.clear(), "Failed to clear the host route's left vector matrix.");
                    CALL_AND_HANDLE(m_hvh.clear(), "Failed to clear the host route's right vector matrix.");
                    CALL_AND_HANDLE(m_hs.clear(), "Failed to clear the host route's singular value matrix.");
                    CALL_AND_HANDLE(m_host_svd.clear(), "Failed to clear the host singular value decomposition engine.");
                    m_host_s = 0;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to clear singular value decomposition engine object.");
                }
            }

            /////////////////////////////////////////////////////////////////////////////////////////
            // Functions for computing the singular values decomposition of a general dense matrix //
            /////////////////////////////////////////////////////////////////////////////////////////
            template <typename mat_type, typename vals_type>
            valid_decomp_func<matrix_type, mat_type, void, validate_real_vals_type, vals_type> operator()(const mat_type &mat, vals_type &S)
            {
                try
                {
                    CALL_AND_HANDLE(validate(mat, S), "The input matrices are invalid.");
                    // a singular values only decomposition is never served by the host route
                    m_host_s = 0;

                    size_type M = mat.shape(0);
                    size_type N = mat.shape(1);
                    // if N < M we need to transpose our input matrix and reorder the results
                    if (N < M)
                    {
                        N = mat.shape(0);
                        M = mat.shape(1);
                        CALL_AND_HANDLE(m_mat = trans(mat), "Failed to compute matrix transpose necessary to form correct matrix shape for cusolver gesvd call.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(m_mat = mat, "Failed to copy input matrix for cusolver gesvd call.");
                    }
                    size_type worksize;
                    CALL_AND_HANDLE(worksize = query_work_space(m_mat, S), "Failed to query the optimal worksize of the input array.");
                    CALL_AND_HANDLE(resize_work_space(worksize), "Failed tor resize workspace buffer.");

                    char jobu = 'N';
                    char jobvt = 'N';
                    value_type U;
                    value_type VT;
                    CALL_AND_HANDLE(
                        backend_algebra<backend_type>::gesvd(jobu, jobvt, N, M, m_mat.buffer(), m_mat.shape(1), S.buffer(), &VT, 1, &U, 1, m_work.buffer(), worksize, m_rwork.buffer(), m_gpu_info.buffer()),
                        "Failed to evaluate cuda_backend gesvd call.");

                    CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                    CALL_AND_HANDLE(cusolver::gesvd_error_handling(m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("computing singular values of matrix.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute singular values of matrix.");
                }
            }

            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            valid_decomp_func<matrix_type, mat_type, void, validate_real_vals_vecs_rl_type, vals_type, uvecs_type, vvecs_type> operator()(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh, bool compute_full = true)
            {
                CALL_AND_RETHROW(operator()(mat, S, U, Vh, compute_full, svd_mode::qr_first));
            }

            // Mode aware entry - returns true when S holds the
            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            valid_decomp_func<matrix_type, mat_type, bool, validate_real_vals_vecs_rl_type, vals_type, uvecs_type, vvecs_type> operator()(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh, bool compute_full, svd_mode mode)
            {
                bool s_valid = true;
                try
                {
                    char jobu, jobvt;

                    size_type MM = mat.shape(0);
                    size_type NN = mat.shape(1);

                    if (NN < MM)
                    {
                        if (compute_full)
                        {
                            CALL_AND_RETHROW(validate(mat, S, U, Vh));
                            jobu = 'A';
                            jobvt = 'A';
                        }
                        else
                        {
                            CALL_AND_RETHROW(validate_minimal(mat, S, U, Vh));
                            jobu = 'S';
                            jobvt = 'S';
                        }
                        CALL_AND_HANDLE(m_mat = trans(mat), "Failed to compute matrix transpose necessary to form correct matrix shape for cusolver gesvd call.");
                    }
                    else
                    {
                        if (compute_full)
                        {
                            CALL_AND_RETHROW(validate(mat, S, U, Vh));
                            jobu = 'A';
                            jobvt = 'A';
                        }
                        else
                        {
                            CALL_AND_RETHROW(validate_minimal(mat, S, U, Vh));
                            jobu = 'S';
                            jobvt = 'S';
                        }
                        CALL_AND_HANDLE(m_mat = mat, "Failed to copy input matrix for cusolver gesvd call.");
                    }
                    size_type M = m_mat.shape(0);
                    size_type N = m_mat.shape(1);

                    const int_type cm = static_cast<int_type>(N);
                    const int_type cn = static_cast<int_type>(M);
                    const bool economy_job = (jobu == 'S');
                    auto *Uslot = (NN < MM) ? U.buffer() : Vh.buffer();
                    const int_type ldu = static_cast<int_type>((NN < MM) ? U.shape(0) : Vh.shape(1));
                    auto *VTslot = (NN < MM) ? Vh.buffer() : U.buffer();
                    const int_type ldvt = static_cast<int_type>((NN < MM) ? Vh.shape(0) : U.shape(1));

                    bool done = false;
                    m_host_s = 0;

                    // svd_mode::gesvd asks for the whole matrix bidiagonalisation outright.
                    const bool tall_route = economy_job && (mode != svd_mode::gesvd) && qr_first_eligible(N, M);
                    // The host route comes first because when it is taken nothing else here runs,
                    // not even the workspace query; qr_only is excluded and stays bit identical.
                    if (mode != svd_mode::qr_only && host_svd_costs().enabled)
                    {
                        const size_type ku = economy_job ? M : N;
                        if (host_svd_route(N, M, ku, tall_route))
                        {
                            CALL_AND_HANDLE(done = host_svd(cm, cn, m_mat.buffer(), static_cast<int_type>(m_mat.shape(1)), S.buffer(), Uslot, ldu, VTslot, ldvt, economy_job), "Failed to evaluate the host singular value decomposition.");
                            if (done)
                            {
                                s_valid = true;
                                detail::host_svd_counter_data().host.fetch_add(1, std::memory_order_relaxed);
                            }
                            else{detail::host_svd_counter_data().declined.fetch_add(1, std::memory_order_relaxed);}
                        }
                    }

                    if (!done)
                    {
                        detail::host_svd_counter_data().device.fetch_add(1, std::memory_order_relaxed);
                        size_type worksize;
                        CALL_AND_HANDLE(worksize = query_work_space(m_mat, S), "Failed to query the optimal worksize of the input array.");
                        CALL_AND_HANDLE(resize_work_space(worksize), "Failed tor resize workspace buffer.");
                    }

                    if (!done && tall_route)
                    {
                        const bool qr_only = (mode == svd_mode::qr_only) && (NN < MM);
                        CALL_AND_HANDLE(done = qr_first_svd(cm, cn, m_mat.buffer(), static_cast<int_type>(m_mat.shape(1)), S.buffer(), Uslot, ldu, VTslot, ldvt, qr_only, s_valid), "Failed to evaluate the QR-first singular value decomposition.");
                    }
                    if (!done)
                    {
                        s_valid = true;
                        CALL_AND_HANDLE(
                            backend_algebra<backend_type>::gesvd(jobu, jobvt, cm, cn, m_mat.buffer(), m_mat.shape(1), S.buffer(), Uslot, ldu, VTslot, ldvt, m_work.buffer(), m_work.size(), m_rwork.buffer(), m_gpu_info.buffer()),
                            "Failed to evaluate cuda_backend gesvd call.");
                        CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy status of cusolver gesvd call from device to host.");
                        CALL_AND_HANDLE(cusolver::gesvd_error_handling(m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");
                    }
                    // if we have transposed the input matrix we need to take that into account
                    if (NN < MM)
                    {
                        auto Ur = U.reinterpret_shape(U.shape(1), U.shape(0));
                        auto Vhr = Vh.reinterpret_shape(Vh.shape(1), Vh.shape(0));
                        // if we are computing the full decomposition then the VT and U matrices are both square and so we can apply the
                        // resulting transformation inplace
                        CALL_AND_HANDLE(m_mat = trans(Ur), "Failed to transpose U matrix to get correct result.");
                        CALL_AND_HANDLE(U = m_mat, "Failed to assign the transposed U matrix.");
                        CALL_AND_HANDLE(m_mat = trans(Vhr), "Failed to transpose Vh matrix to get correct result.");
                        CALL_AND_HANDLE(Vh = m_mat, "Failed to assign the transposed Vh matrix.");
                    }
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("computing singular value decomposition of matrix.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute singular value decomposition of matrix.");
                }
                return s_valid;
            }

        protected:
            // LAPACK serves the decomposition: A, Uslot, VTslot and S are the packed column
            // major buffers cuSOLVER would have been handed and, on return, hold exactly what
            // it would have written.  No transposition is needed, m_mat's buffer read on the
            // host as a row major n x m matrix being A^T, so the blas engine's V'^H buffer is
            // the column major U and its U' buffer the column major V^H.  Returns false,
            // having touched nothing, when the route cannot be taken.
            template <typename Tp, typename Rp>
            bool host_svd(int_type m, int_type n, Tp *A, int_type lda, Rp *S, Tp *Uslot, int_type ldu, Tp *VTslot, int_type ldvt, bool economy)
            {
                // Never while the heterogeneous dispatch has the host: there the host mirrors,
                // not the device buffers, are the authority.
                {
                    const void *terms[4] = {static_cast<const void *>(A), static_cast<const void *>(S), static_cast<const void *>(Uslot), static_cast<const void *>(VTslot)};
                    if (heterogeneous::choose_list(terms, 4) == heterogeneous::side::host){return false;}
                }
                ASSERT(lda == m && ldu == m && ldvt == n, "The host singular value decomposition route was handed buffers whose leading dimensions are not the packed ones it assumes.");

                using d2h = memory::transfer<cuda_backend, blas_backend>;
                using h2d = memory::transfer<blas_backend, cuda_backend>;

                const size_type sm = static_cast<size_type>(m);
                const size_type sn = static_cast<size_type>(n);
                const size_type ku = economy ? sn : sm;

                CALL_AND_HANDLE(m_pin_a.resize(sm * sn), "Failed to size the host route's input staging buffer.");
                CALL_AND_HANDLE(m_pin_u.resize(sm * ku), "Failed to size the host route's left vector staging buffer.");
                CALL_AND_HANDLE(m_pin_v.resize(sn * sn), "Failed to size the host route's right vector staging buffer.");
                CALL_AND_HANDLE(m_pin_s.resize(sn), "Failed to size the host route's singular value staging buffer.");

                CALL_AND_HANDLE(d2h::copy(A, sm * sn, m_pin_a.ptr), "Failed to stage the input matrix on the host.");

                CALL_AND_HANDLE(m_hin.resize(sn, sm), "Failed to resize the host route's input matrix.");
                CALL_AND_HANDLE(std::copy_n(m_pin_a.ptr, sm * sn, m_hin.buffer()), "Failed to fill the host route's input matrix.");

                const host_matrix_type &hin = m_hin;
                CALL_AND_HANDLE(m_host_svd(hin, m_hs, m_hu, m_hvh, !economy), "Failed to evaluate the host singular value decomposition.");

                ASSERT(m_hvh.shape(0) * m_hvh.shape(1) == sm * ku && m_hu.shape(0) == sn && m_hu.shape(1) == sn, "The host singular value decomposition returned factors of an unexpected shape.");
                CALL_AND_HANDLE(std::copy_n(m_hvh.buffer(), sm * ku, m_pin_u.ptr), "Failed to stage the left singular vectors.");
                CALL_AND_HANDLE(std::copy_n(m_hu.buffer(), sn * sn, m_pin_v.ptr), "Failed to stage the right singular vectors.");
                for (size_type i = 0; i < sn; ++i){m_pin_s.ptr[i] = m_hs(i, i);}

                CALL_AND_HANDLE(h2d::copy(m_pin_u.ptr, sm * ku, Uslot), "Failed to return the left singular vectors to the device.");
                CALL_AND_HANDLE(h2d::copy(m_pin_v.ptr, sn * sn, VTslot), "Failed to return the right singular vectors to the device.");
                CALL_AND_HANDLE(h2d::copy(m_pin_s.ptr, sn, S), "Failed to return the singular values to the device.");

                m_host_s = sn;
                return true;
            }

            //QR first factorisation of column major A matrix
            template <typename Tp, typename Rp>
            bool qr_first_svd(int_type m, int_type n, Tp *A, int_type lda, Rp *S, Tp *Uslot, int_type ldu, Tp *VTslot, int_type ldvt, bool qr_only, bool &s_valid)
            {
                using alg = backend_algebra<backend_type>;
                {
                    const void *terms[5] = {static_cast<const void *>(A), static_cast<const void *>(S), static_cast<const void *>(Uslot), static_cast<const void *>(VTslot), static_cast<const void *>(m_gpu_info.buffer())};
                    if (heterogeneous::choose_list(terms, 5) == heterogeneous::side::host)
                    {
                        return false;
                    }
                }
                CALL_AND_HANDLE(resize_qr_buffers(m, n), "Failed to size the QR-first buffers.");
                const int_type lwork = static_cast<int_type>(m_work.size());
                auto *tau = m_tau.buffer();
                auto *R = m_r.buffer();

                CALL_AND_HANDLE(alg::geqrf(m, n, A, lda, tau, m_work.buffer(), lwork, m_gpu_info.buffer()), "geqrf failed.");
                CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy geqrf status to host.");
                CALL_AND_HANDLE(cusolver::geqrf_error_handling(m_cpu_info(0), "geqrf"), "Cusolver geqrf call failed.");

                CALL_AND_HANDLE(alg::copy_matrix_subblock(n, n, A, lda, R, n), "Failed to extract R.");
                CALL_AND_HANDLE(alg::zero_strict_lower_col_major(n, R, n), "Failed to clear the lower triangle of R.");

                if (qr_only)
                {
                    CALL_AND_HANDLE(alg::copy_matrix_subblock(n, n, R, n, VTslot, ldvt), "Failed to store R.");

                    auto rr = alg::dot(true, static_cast<int_type>(n) * static_cast<int_type>(n), R, 1, R, 1);
                    const real_type fro = std::sqrt(static_cast<real_type>(real_part(rr)));
                    CALL_AND_HANDLE(alg::fill_n(S, static_cast<size_type>(n), static_cast<Rp>(fro / std::sqrt(static_cast<real_type>(n)))), "Failed to fill the placeholder singular values.");

                    CALL_AND_HANDLE(alg::orgqr(m, n, n, A, lda, tau, m_work.buffer(), lwork, m_gpu_info.buffer()), "orgqr failed.");
                    CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy orgqr status to host.");
                    CALL_AND_HANDLE(cusolver::geqrf_error_handling(m_cpu_info(0), "orgqr"), "Cusolver orgqr call failed.");
                    CALL_AND_HANDLE(alg::copy_matrix_subblock(n, m, A, lda, Uslot, ldu), "Failed to store Q.");
                    s_valid = false;
                    return true;
                }

                // small SVD of R
                auto *UR = m_ur.buffer();
                CALL_AND_HANDLE(alg::gesvd('S', 'S', n, n, R, n, S, UR, n, VTslot, ldvt, m_work.buffer(), lwork, m_rwork.buffer(), m_gpu_info.buffer()), "Small gesvd failed.");
                CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy gesvd status to host.");
                CALL_AND_HANDLE(cusolver::gesvd_error_handling(m_cpu_info(0), 'a'), "Cusolver gesvd call failed.");

                // U <- Q [U_R; 0]
                CALL_AND_HANDLE(alg::fill_n(Uslot, static_cast<size_type>(ldu) * static_cast<size_type>(n), Tp(0.0)), "Failed to zero the U slot.");
                CALL_AND_HANDLE(alg::copy_matrix_subblock(n, n, UR, n, Uslot, ldu), "Failed to place U_R.");
                CALL_AND_HANDLE(alg::ormqr_left(m, n, n, A, lda, tau, Uslot, ldu, m_work.buffer(), lwork, m_gpu_info.buffer()), "ormqr failed.");
                CALL_AND_HANDLE(m_cpu_info = m_gpu_info, "Failed to copy ormqr status to host.");
                CALL_AND_HANDLE(cusolver::geqrf_error_handling(m_cpu_info(0), "ormqr"), "Cusolver ormqr call failed.");
                s_valid = true;
                return true;
            }

            static double real_part(double v) { return v; }
            static float real_part(float v) { return v; }
            template <typename C>
            static auto real_part(const C &v) -> decltype(v.real()) { return v.real(); }

        public:
            //////////////////////////////////////////////////////////////////////////////////////////
            //  Functions for determining the optimal workspace for singular values decomposition   //
            //////////////////////////////////////////////////////////////////////////////////////////
            template <typename mat_type, typename vals_type>
            valid_decomp_func<matrix_type, mat_type, size_type, validate_vals_type, vals_type> query_work_space(const mat_type &mat, vals_type &S)
            {
                using device_value_type = typename device_type<value_type, backend_type>::type;
                int_type worksize;
                int_type M = mat.shape(0);
                int_type N = mat.shape(1);

                using gesvd_buff = backend_algebra<backend_type>::gesvd_buffersize<device_value_type>;
                const int_type cm = (N < M) ? M : N;
                const int_type cn = (N < M) ? N : M;
                CALL_AND_HANDLE(gesvd_buff::eval(cm, cn, worksize), "Failed to determine optimal buffer size for cusolver gesvd call.");

                using alg = backend_algebra<backend_type>;
                device_value_type *p = reinterpret_cast<device_value_type *>(m_mat.buffer());
                if (qr_first_eligible(static_cast<size_type>(cm), static_cast<size_type>(cn)))
                {
                    int_type w = 0;
                    CALL_AND_HANDLE(alg::geqrf_buffersize(cm, cn, p, cm, w), "Failed to determine geqrf buffer size.");
                    worksize = std::max(worksize, w);
                    CALL_AND_HANDLE(alg::orgqr_buffersize(cm, cn, cn, p, cm, p, w), "Failed to determine orgqr buffer size.");
                    worksize = std::max(worksize, w);
                    CALL_AND_HANDLE(alg::ormqr_left_buffersize(cm, cn, cn, p, cm, p, p, cm, w), "Failed to determine ormqr buffer size.");
                    worksize = std::max(worksize, w);
                    CALL_AND_HANDLE(gesvd_buff::eval(cn, cn, w), "Failed to determine optimal buffer size for the small cusolver gesvd call.");
                    worksize = std::max(worksize, w);
                }
                return static_cast<size_type>(worksize);
            }

            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            valid_decomp_func<matrix_type, mat_type, size_type, validate_real_vals_vecs_rl_type, vals_type, uvecs_type, vvecs_type> query_work_space(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh, bool compute_full = true)
            {
                CALL_AND_HANDLE(return query_work_space(mat, S), "Failed to query workspace.");
            }

        protected:
            /////////////////////////////////////////////////////////////////////////////////////////
            //  Helper Functions for validating inputs and resizing the to singular values         //
            //  decomposition engine for a general matrix                                          //
            /////////////////////////////////////////////////////////////////////////////////////////
            template <typename mat_type, typename vals_type>
            void validate(const mat_type &mat, vals_type &S)
            {
                CALL_AND_HANDLE(svd_result_validation::singular_values(mat, S), "Failed to singular values of matrix.  Failed to ensure the correct shape for the singular values array.");
                CALL_AND_HANDLE(resize(mat.shape(0), mat.shape(1), false), "Failed to compute singular values of matrix.  Failed resize buffers.");
            }

            template <typename mat_type, typename vals_type>
            void validate_minimal(const mat_type &mat, vals_type &S)
            {
                CALL_AND_HANDLE(svd_result_validation::minimal_singular_values(mat, S), "Failed to singular values of matrix.  Failed to ensure the correct shape for the singular values array.");
                CALL_AND_HANDLE(resize(mat.shape(0), mat.shape(1), false), "Failed to compute singular values of matrix.  Failed resize buffers.");
            }

            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            void validate(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh)
            {
                CALL_AND_HANDLE(svd_result_validation::singular_values(mat, S), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the singular values array.");
                CALL_AND_HANDLE(svd_result_validation::left_singular_vectors(mat, U), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the left singular vectors array.");
                CALL_AND_HANDLE(svd_result_validation::right_singular_vectors(mat, Vh), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the right singular vvectors array.");
                CALL_AND_HANDLE(resize(mat.shape(0), mat.shape(1), true), "Failed to compute singular value decomposition of matrix.  Failed resize buffers.");
            }

            template <typename mat_type, typename vals_type, typename uvecs_type, typename vvecs_type>
            void validate_minimal(const mat_type &mat, vals_type &S, uvecs_type &U, vvecs_type &Vh)
            {
                CALL_AND_HANDLE(svd_result_validation::minimal_singular_values(mat, S), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the singular values array.");
                CALL_AND_HANDLE(svd_result_validation::minimal_left_singular_vectors(mat, U), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the left singular vectors array.");
                CALL_AND_HANDLE(svd_result_validation::minimal_right_singular_vectors(mat, Vh), "Failed to singular value decomposition of matrix.  Failed to ensure the correct shape for the right singular vectors array.");
                CALL_AND_HANDLE(resize(mat.shape(0), mat.shape(1), false), "Failed to compute singular value decomposition of matrix.  Failed resize buffers.");
            }
        };

    } // namespace internal
} // namespace linalg

#endif // PYTTN_LINALG_DECOMPOSITIONS_SINGULAR_VALUE_DECOMPOSITION_CUDA_HPP_
