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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_BACKEND_ALGEBRA_HPP_
#define PYTTN_LINALG_BACKENDS_CUDA_BACKEND_ALGEBRA_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../utils/linalg_utils.hpp"
#include "../../../common/exception_handling.hpp"
#include "../backend.hpp"

#include "cuda_backend.hpp"
#include "cuda_backend.cuh"


#include <array>
#include <vector>

#include <limits>
#include <tuple>
#include <utility>
#include <type_traits>

#include <cub/device/device_reduce.cuh>


namespace linalg
{
    template <>
    class backend_algebra<cuda_backend>
    {
    public:
        using size_type = typename traits<cuda_backend>::size_type;
        using index_type = typename traits<cuda_backend>::index_type;
        using int_type = typename traits<cuda_backend>::int_type;
        using transform_type = cuda_transform_type;

    public:
        template <typename F, typename... Args>
        static inline void async_for(size_type start, size_type end, F &&f, Args &&...args)
        {
            try
            {
                ASSERT(cuda_backend::environment().is_initialised(), "Failed to perform async_for calculation on cuda_backend.  The backend has not been initialised.");
                ASSERT(start <= end, "Unable to perform async_for.  The final index must be less than the starting index");
                for (size_type i = start; i < end; ++i)
                {
                    f(i, std::forward<Args>(args)...);
                    cuda_backend::environment().increment_stream_id();
                }
                cuda_backend::environment().reset_stream_id();
                // now we sync all of the streams
                cuda_backend::synchronise();
            }
            catch (const common::invalid_value &ex)
            {
                logging::error(ex.what());
                RAISE_NUMERIC("evaluating for loop using asynchronous execution.");
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate for loop using asynchronous execution.");
            }
        }

public: 
    template <typename T1, typename T2, typename T3, typename T4, typename T5>
    static inline void dgmv_kernel_selector(bool conjA, bool conjB, size_type m, size_type n, T1 alpha, const T2 *A, int_type inca, const T3 *X, int_type incx, T4 beta, T5 *Y, int_type incy)
    {
        if (m == 0){return;}
        size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
        dim3 dg((m + nthreads - 1) / nthreads);
        dim3 db(nthreads);

        auto ecopt2 = [] __device__(const T2 &a){ return cuda_conj<T2>::eval(a); };
        auto ecopt3 = [] __device__(const T3 &a){ return cuda_conj<T3>::eval(a); };
        auto enopt2 = [] __device__(const T2 &a){ return a; };
        auto enopt3 = [] __device__(const T3 &a){ return a; };
        if (inca == 1 && incx == 1 && incy == 1)
        {
            if (conjA)
            {
                if (conjB)
                {
                    cuda_kernels::elementwise_multiplication<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, X, beta, Y, ecopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::elementwise_multiplication<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, X, beta, Y, ecopt2, enopt3);
                }
            }
            else
            {
                if (conjB)
                {
                    cuda_kernels::elementwise_multiplication<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, X, beta, Y, enopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::elementwise_multiplication<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, X, beta, Y, enopt2, enopt3);
                }
            }
        }
        else
        {
            if (conjA)
            {
                if (conjB)
                {
                    cuda_kernels::elementwise_multiplication_strided<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, inca, X, incx, beta, Y, incy, ecopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::elementwise_multiplication_strided<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, inca, X, incx, beta, Y, incy, ecopt2, enopt3);
                }
            }
            else
            {
                if (conjB)
                {
                    cuda_kernels::elementwise_multiplication_strided<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, inca, X, incx, beta, Y, incy, enopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::elementwise_multiplication_strided<<<dg, db, 0, hCuda()>>>(m, n, alpha, A, inca, X, incx, beta, Y, incy, enopt2, enopt3);
                }
            }
        }
    }

    template <typename T1, typename T2, typename T3, typename T4, typename T5>
    static inline void dgmm_kernel_parameter_selector(bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
    {
        // determine the TILE_DIM and BLOCK_ROWS parameters used for the dgmm operation.  This also checks whether this will result in to much shared memory and if it will then it
        // uses a kernel with a smaller TILE_DIM.  We will want to optimise this in the future.
        if (sizeof(T3) <= sizeof(float))
        {
            dgmm_kernel_launcher<32, 16>(sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
        }
        else
        {
            dgmm_kernel_launcher<16, 8>(sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
        }
    }

    template <size_t TILE_DIM, size_t BLOCK_ROWS, typename T1, typename T2, typename T3, typename T4, typename T5>
    static inline void dgmm_kernel_launcher(bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
    {
        if (m == 0 || n == 0){return;}
        bool conjA = false;
        bool conjB = false;
        bool transDense = false;

        dim3 dimBlock(TILE_DIM, BLOCK_ROWS, 1);

        auto ecopt2 = [] __device__(const T2 &a)
        { return cuda_conj<T2>::eval(a); };
        auto ecopt3 = [] __device__(const T3 &a)
        { return cuda_conj<T3>::eval(a); };
        auto enopt2 = [] __device__(const T2 &a)
        { return a; };
        auto enopt3 = [] __device__(const T3 &a)
        { return a; };
        auto stream = hCuda();
        // we will be calling the dgm_dm_m? kernels so we should determine what parameters we need
        if (sparse_left)
        {
            if (opA == transform_type::c || opA == transform_type::h)
            {
                conjA = true;
            }
            if (opB == transform_type::c || opB == transform_type::h)
            {
                conjB = true;
            }
            if (opB == transform_type::t || opB == transform_type::h)
            {
                transDense = true;
            }
            size_type max_km = m > k ? m : k;

            if (!transDense)
            {
                constexpr size_t smem = sizeof(T5) * TILE_DIM * (TILE_DIM + 1);
                dim3 dimGrid((n + TILE_DIM - 1) / TILE_DIM, (max_km + TILE_DIM - 1) / TILE_DIM, 1);
                if (conjA && conjB)
                {
                    cuda_kernels::dgm_dm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, ecopt2, ecopt3);
                }
                else if (conjA && !conjB)
                {
                    cuda_kernels::dgm_dm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, ecopt2, enopt3);
                }
                else if (!conjA && conjB)
                {
                    cuda_kernels::dgm_dm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, enopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::dgm_dm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, enopt2, enopt3);
                }
            }
            else
            {
                constexpr size_t smem = sizeof(T5) * TILE_DIM * (TILE_DIM + 2);
                dim3 dimGrid((max_km + TILE_DIM - 1) / TILE_DIM, (n + TILE_DIM - 1) / TILE_DIM, 1);
                if (conjA && conjB)
                {
                    cuda_kernels::dgm_dm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, ecopt2, ecopt3);
                }
                else if (conjA && !conjB)
                {
                    cuda_kernels::dgm_dm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, ecopt2, enopt3);
                }
                else if (!conjA && conjB)
                {
                    cuda_kernels::dgm_dm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, enopt2, ecopt3);
                }
                else
                {
                    cuda_kernels::dgm_dm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, enopt2, enopt3);
                }
            }
        }
        // if the sparse matrix is on the right then we need to call the dm_dgm_m? kernels
        else
        {
            if (opB == transform_type::c || opB == transform_type::h)
            {
                conjA = true;
            }
            if (opA == transform_type::c || opA == transform_type::h)
            {
                conjB = true;
            }
            if (opA == transform_type::t || opA == transform_type::h)
            {
                transDense = true;
            }
            size_type max_kn = n > k ? n : k;

            if (!transDense)
            {
                constexpr size_t smem = sizeof(T5) * TILE_DIM * (TILE_DIM + 1);
                dim3 dimGrid((max_kn + TILE_DIM - 1) / TILE_DIM, (m + TILE_DIM - 1) / TILE_DIM, 1);

                if (conjA && conjB)
                {
                    cuda_kernels::dm_dgm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, ecopt3, ecopt2);
                }
                else if (conjA && !conjB)
                {
                    cuda_kernels::dm_dgm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, ecopt3, enopt2);
                }
                else if (!conjA && conjB)
                {
                    cuda_kernels::dm_dgm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, enopt3, ecopt2);
                }
                else
                {
                    cuda_kernels::dm_dgm_m<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, enopt3, enopt2);
                }
            }
            else
            {
                constexpr size_t smem = sizeof(T5) * TILE_DIM * (TILE_DIM + 2);
                dim3 dimGrid((m + TILE_DIM - 1) / TILE_DIM, (max_kn + TILE_DIM - 1) / TILE_DIM, 1);

                if (conjA && conjB)
                {
                    cuda_kernels::dm_dgm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, ecopt3, ecopt2);
                }
                else if (conjA && !conjB)
                {
                    cuda_kernels::dm_dgm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, ecopt3, enopt2);
                }
                else if (!conjA && conjB)
                {
                    cuda_kernels::dm_dgm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, enopt3, ecopt2);
                }
                else
                {
                    cuda_kernels::dm_dgm_mt<TILE_DIM, BLOCK_ROWS><<<dimGrid, dimBlock, smem, stream>>>(m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, enopt3, enopt2);
                }
            }
        }
    }

    public:
        template <typename T>
        static inline bool is_equal(const T *a, const T *b, size_type N)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend is_equal call failed.  The cuda environment has not yet been initialised.");
            if (N == 0){return true;}


            cudaStream_t stream = hCuda();
            bool* d_compare;
            bool* d_result;
            cuda_safe_call(cudaMalloc(&d_compare, N*sizeof(bool)));
            cuda_safe_call(cudaMalloc(&d_result, sizeof(bool)));

            cuda_kernels::compare<<<(N+255)/256, 256, 0, stream>>>(a, b, N, d_compare);

            void *d_temp = nullptr;
            size_t temp_bytes = 0;

            //get temporary storage size
            cub::DeviceReduce::Reduce(nullptr, temp_bytes, d_compare, d_result, N, cuda_kernels::andOp(), true, stream);
            cuda_safe_call(cudaMalloc(&d_temp, temp_bytes));
            cub::DeviceReduce::Reduce(d_temp, temp_bytes, d_compare, d_result, N, cuda_kernels::andOp(), true, stream);

            bool h_result;
            cuda_safe_call(cudaMemcpyAsync(&h_result, d_result, sizeof(bool), cudaMemcpyDeviceToHost, stream));
            cuda_safe_call(cudaStreamSynchronize(stream));

            cuda_safe_call(cudaFree(d_compare));
            cuda_safe_call(cudaFree(d_result));
            cuda_safe_call(cudaFree(d_temp));

            return h_result;
        }

        template <typename T>
        static inline void vector_scalar_product(int_type N, T A, const T *X, int_type INCX, T *Y, int_type INCY)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend vector_scalar_product call failed.  The cuda environment has not yet been initialised.");
            if (N <= 0){return;}

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((N + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::vector_scalar_product<<<dg, db, 0, hCuda()>>>(N, A, X, INCX, Y, INCY);
        }
        
        template <typename T>
        static inline T trace(int_type N, const T *X, int_type INCX)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend vector_scalar_product call failed.  The cuda environment has not yet been initialised.");
            if (N <= 0){return T(0);}
            // X: read, span (N-1)*INCX+1.  The result is a host scalar, so
            // there is no output allocation and X decides the side.
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((N + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            cudaStream_t stream = hCuda();
            T* d_result;
            cuda_safe_call(cudaMalloc(&d_result, sizeof(T)));
            // the kernel accumulates into *d_result with atomicAdd, so it must start from zero
            cuda_safe_call(cudaMemsetAsync(d_result, 0, sizeof(T), stream));
            size_t shmem = nthreads*sizeof(T);

            cuda_kernels::trace_grid_atomic<T><<<dg, db, shmem, stream>>>(X, N, INCX, d_result);
            T h_result;
            cuda_safe_call(cudaMemcpyAsync(&h_result, d_result, sizeof(T), cudaMemcpyDeviceToHost, stream));
            cuda_safe_call(cudaStreamSynchronize(stream));
            cuda_safe_call(cudaFree(d_result));
            return h_result;
        }
        
        template <typename T>
        static inline void axpy(int_type N, T A, const T *X, int_type INCX, T *Y, int_type INCY)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend axpy call failed.  The cuda environment has not yet been initialised.");
 
            CALL_AND_HANDLE(cublas::axpy(hCublas(), N, &A, X, INCX, Y, INCY), "axpy call failed using cuda_backend.");
        }

        template <typename T>
        static inline void scal(int_type N, T A, T *X, int_type INCX)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend Scal call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cublas::scal(hCublas(), N, &A, X, INCX), "Scal call failed using cuda_backend.");
        }

        template <typename T>
        static inline T dot(bool conj, int_type N, const T *X, int_type INCX, const T *Y, int_type INCY)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend dot call failed.  The cuda environment has not yet been initialised.");

            CALL_AND_HANDLE(return cublas::dot(hCublas(), conj, N, X, INCX, Y, INCY), "Failed to compute dot product using cuda backend.");
        }

        template <typename T>
        static inline void
        gemv(transform_type trans, int_type m, int_type n, T alpha, const T *A, int_type lda, const T *x, int_type incx, T beta, T *y, int_type incy)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemv call failed.  The cuda environment has not yet been initialised.");

            // n and c both leave op(A) m x n; only t and h transpose it
            CALL_AND_HANDLE(cublas::gemv(hCublas(), map_op(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy), "Failed to compute general matrix vector product using cuda backend.");
        }

        template <typename T>
        static inline void
        gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A, int_type LDA, const T *B, int_type LDB, T BETA, T *C, int_type LDC)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemm call failed.  The cuda environment has not yet been initialised.");

            if (M == 1 && N == 1 && K > 1)
            {
                const bool conj_a = (TRANSA == transform_type::h || TRANSA == transform_type::c);
                const bool conj_b = (TRANSB == transform_type::h || TRANSB == transform_type::c);
                // the stride at which each term's K elements lie, given the column
                // major layout the transform implies
                const int_type sa = (TRANSA == transform_type::n || TRANSA == transform_type::c) ? LDA : 1;
                const int_type sb = (TRANSB == transform_type::t || TRANSB == transform_type::h) ? LDB : 1;

                const T *mat = nullptr;
                const T *vec = nullptr;
                int_type incv = 1;
                cublasOperation_t op = CUBLAS_OP_T;
                bool dispatch = false;
                if (conj_a != conj_b)
                {
                    if (conj_a && sa == 1)
                    {
                        mat = A; vec = B; incv = sb; op = CUBLAS_OP_C; dispatch = true;
                    }
                    else if (conj_b && sb == 1)
                    {
                        mat = B; vec = A; incv = sa; op = CUBLAS_OP_C; dispatch = true;
                    }
                }
                else if (!conj_a)
                {
                    if (sa == 1)
                    {
                        mat = A; vec = B; incv = sb; op = CUBLAS_OP_T; dispatch = true;
                    }
                    else if (sb == 1)
                    {
                        mat = B; vec = A; incv = sa; op = CUBLAS_OP_T; dispatch = true;
                    }
                }
                if (dispatch)
                {
                    CALL_AND_HANDLE(cublas::gemv(hCublas(), op, K, 1, &ALPHA, mat, K, vec, incv, &BETA, C, 1), "Failed to compute general matrix matrix product using cuda backend (inner product dispatch).");
                    return;
                }
            }

            if (N == 1 && TRANSB != transform_type::h && TRANSB != transform_type::c)
            {
                const int_type incx = (TRANSB == transform_type::n ? 1 : LDB);
                const int_type m = (TRANSA == transform_type::n ? M : K);
                const int_type n = (TRANSA == transform_type::n ? K : M);
                CALL_AND_HANDLE(cublas::gemv(hCublas(), map_op(TRANSA), m, n, &ALPHA, A, LDA, B, incx, &BETA, C, 1), "Failed to compute general matrix matrix product using cuda backend (gemv dispatch).");
                return;
            }
            if (M == 1 && TRANSA != transform_type::h && TRANSA != transform_type::c && TRANSB != transform_type::h && TRANSB != transform_type::c)
            {
                const int_type incx = (TRANSA == transform_type::n ? LDA : 1);
                const int_type m = (TRANSB == transform_type::n ? K : N);
                const int_type n = (TRANSB == transform_type::n ? N : K);
                const cublasOperation_t opB = (TRANSB == transform_type::n ? CUBLAS_OP_T : CUBLAS_OP_N);
                CALL_AND_HANDLE(cublas::gemv(hCublas(), opB, m, n, &ALPHA, B, LDB, A, incx, &BETA, C, LDC), "Failed to compute general matrix matrix product using cuda backend (gemv dispatch).");
                return;
            }
            CALL_AND_HANDLE(cublas::gemm(hCublas(), map_op(TRANSA), map_op(TRANSB), M, N, K, &ALPHA, A, LDA, B, LDB, &BETA, C, LDC), "Failed to compute general matrix matrix product using cuda backend.");
        }

        template <typename T>
        static inline void
        batched_gemm(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *A, int_type lda, long long int strideA, const T *B, int_type ldb, long long int strideB, T beta, T *C, int_type ldc, long long int strideC, int_type batchCount)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend batched_gemm call failed.  The cuda environment has not yet been initialised.");

            // a batch of one is a gemm, which has degenerate extent routes of its own
            if (batchCount == 1)
            {
                CALL_AND_HANDLE(gemm(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc), "Failed to compute a batch of one as a single gemm.");
                return;
            }

            const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
            const bool trans_b = (opB == transform_type::t || opB == transform_type::h);

            if (batchCount > 1 && k > 0 && m > 0 && n > 0)
            {
                const bool conj_a = (opA == transform_type::h || opA == transform_type::c);
                const bool conj_b = (opB == transform_type::h || opB == transform_type::c);
                const long long int ka = (trans_a ? 1 : static_cast<long long int>(lda)); // op(A_b)(0, kk)
                const long long int kb = (trans_b ? static_cast<long long int>(ldb) : 1); // op(B_b)(kk, 0)
                const long long int imax = static_cast<long long int>(std::numeric_limits<int_type>::max());

                if (m == 1 && strideB == 0 && !conj_a && ka == 1 && ldc == 1 && opB != transform_type::h &&
                    strideA >= static_cast<long long int>(k) && strideA <= imax &&
                    strideC >= static_cast<long long int>(n) && strideC <= imax)
                {
                    const cublasOperation_t opX = (opB == transform_type::n) ? CUBLAS_OP_T : ((opB == transform_type::t) ? CUBLAS_OP_N : CUBLAS_OP_C);
                    CALL_AND_HANDLE(cublas::gemm(hCublas(), opX, CUBLAS_OP_N, n, batchCount, k, &alpha, B, ldb, A, static_cast<int_type>(strideA), &beta, C, static_cast<int_type>(strideC)), "Failed to compute a single row strided batch as one gemm");
                    return;
                }
                if (n == 1 && strideA == 0 && !conj_b && kb == 1 && opA != transform_type::c &&
                    strideB >= static_cast<long long int>(k) && strideB <= imax &&
                    strideC >= static_cast<long long int>(m) && strideC <= imax)
                {
                    const cublasOperation_t opX = (opA == transform_type::n) ? CUBLAS_OP_N : ((opA == transform_type::t) ? CUBLAS_OP_T : CUBLAS_OP_C);
                    CALL_AND_HANDLE(cublas::gemm(hCublas(), opX, CUBLAS_OP_N, m, batchCount, k, &alpha, A, lda, B, static_cast<int_type>(strideB), &beta, C, static_cast<int_type>(strideC)), "Failed to compute a single column strided batch as one gemm");
                    return;
                }
            }

            CALL_AND_HANDLE(cublas::batched_gemm(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, A, lda, strideA, B, ldb, strideB, &beta, C, ldc, strideC, batchCount), "Failed to cublas strided batched gemm");
        }

        // outer contraction of rank 3 tensors
        template <typename T>
        static inline void outer_contract(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *A,
                                          int_type lda, long long int strideA, const T *B, int_type ldb, long long int strideB, T beta, T *C, int_type ldc,
                                          long long int strideC, int_type batchCount, T *res)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend outer_contract call failed.  The cuda environment has not yet been initialised.");

            if (batchCount == 1)
            {
                CALL_AND_HANDLE(gemm(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, res, ldc), "Failed to compute a batch of one outer contraction as a single gemm.");
                return;
            }
            {
            }
            T b(0.0);
            //  we go ahead and perform the many parallel small matrix products required
            CALL_AND_HANDLE(batched_gemm(opA, opB, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, b, C, ldc, strideC, batchCount), "Failed to compute contraction of outer indices of two rank three tensors.  Failed to compute the contraction over the last index.");

            //  we check that the backend has a large enough vector of ones to perform the final contraction using gemv.  If it isn't then we will throw an exception - as we don't want these routines to break thread safety.
            const T *ones = nullptr;
            CALL_AND_HANDLE(ones = cuda_internals::allocate_ones<T>(batchCount), "Failed to allocate ones array.");

            // now we set up the gemv call to contract over k.  To do this we do C_{ij} = \sum_k A_{kij} v_k where v_k = 1.  This can be
            // performed using a gemv call.
            T a(1.0);
            transform_type op = transform_type::n;
            int_type incx = 1;
            int_type incy = 1;
            int_type mv = m * n;
            int_type nv = batchCount;
            int_type ldav = mv;
            CALL_AND_HANDLE(gemv(op, mv, nv, a, C, ldav, ones, incx, beta, res, incy), "Failed to compute contraction of outer indices of two rank three tensor.  Failed to compute the contraction over the first index.");
        }

    public:
        // sparse matrix vector operations
        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmv(bool conjA, bool conjB, int_type m, int_type n, T1 alpha, const T2 *A, int_type inca, const T3 *X, int_type incx, T4 beta, T5 *Y, int_type incy)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend dgmv call failed.  The cuda environment has not yet been initialised.");

            dgmv_kernel_selector(conjA, conjB, m, n, alpha, A, inca, X, incx, beta, Y, incy);
        }

        // sparse matrix matrix operations
        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmm(bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend dgmm call failed.  The cuda environment has not yet been initialised.");

            dgmm_kernel_parameter_selector(sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
        }

    public:
        template <typename T>
        static inline void csrmv(transform_type opA, bool /*conjB*/, int_type m, int_type n, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy)
        {
            ASSERT(incx == 1 && incy == 1, "Failed to compute csrmv.  cuda spmv only supports contiguous vectors.");

            if (csrmv_dispatch(opA, false, m, n, nnz, alpha, A, rowptr, colind, X, incx, beta, Y, incy))
            {
                return;
            }
            auto _opA = map_sp_op(opA);

            CALL_AND_HANDLE(cusparse::spmv(hCusparse(), _opA, m, n, nnz, alpha, A, rowptr, colind, X, beta, Y), "Failed to compute csr matrix - matrix multiplication.");
        }

        template <typename T>
        static inline void csrmv(transform_type opA, bool conjB, int_type m, int_type n, size_type nnz, cuda::std::complex<T> alpha, const cuda::std::complex<T> *A, const int *rowptr, const int *colind, const cuda::std::complex<T> *X, int_type incx, cuda::std::complex<T> beta, cuda::std::complex<T> *Y, int_type incy)
        {
            ASSERT(!conjB, "Failed to compute csrmv.  cuda spmv does not support conjugated vectors.");
            ASSERT(incx == 1 && incy == 1, "Failed to compute csrmv.  cuda spmv only supports contiguous vectors.");
            // extents exactly as for the real overload above
            if (csrmv_dispatch(opA, conjB, m, n, nnz, alpha, A, rowptr, colind, X, incx, beta, Y, incy))
            {
                return;
            }
            auto _opA = map_sp_op(opA);

            CALL_AND_HANDLE(cusparse::spmv(hCusparse(), _opA, m, n, nnz, alpha, A, rowptr, colind, X, beta, Y), "Failed to compute csr matrix - matrix multiplication.");
        }

    private:

        template <typename T>
        static inline bool csrmv_dispatch(transform_type opA, bool conjB, int_type m, int_type n, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy)
        {

            const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
            const int_type xlen = (trans_a ? m : n);
            const int_type ylen = (trans_a ? n : m);
            return false;
        }
    public:
        template <typename T>
        static inline void csrmm(bool opres, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *B, size_type ldb, T beta, T *C, size_type ldc)
        {
            ASSERT(!opres, "cuda backend does not support csrmm with transposed results.");


            auto _opA = map_sp_op(opA);
            auto _opB = map_sp_op(opB);

            CALL_AND_HANDLE(cusparse::spmm(hCusparse(), _opA, _opB, m, n, k, nnz, alpha, A, rowptr, colind, B, ldb, beta, C, ldc), "Failed to compute csr matrix - matrix multiplication.");
        }

    public:
        template <typename T>
        static inline void complex_conjugate(size_type /*size*/, const T *const /*X*/, T *const /*Y*/){}

        template <typename T>
        static inline void complex_conjugate(size_type size, const cuda::std::complex<T> *const X, cuda::std::complex<T> *const Y)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend complex_conjugate call failed.  The cuda environment has not yet been initialised.");
            if (size == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((size + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::complex_conjugate<<<dg, db, 0, hCuda()>>>(X, size, Y);
        }

    private:



    public:
        template <typename T, typename expr>
        static inline void evaluate_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_add_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_sub_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_expression_strided_kernel<<<dg, db, 0, hCuda()>>>(res, n, stride, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_add_expression_strided_kernel<<<dg, db, 0, hCuda()>>>(res, n, stride, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_sub_expression_strided_kernel<<<dg, db, 0, hCuda()>>>(res, n, stride, e);
        }

    public:
        template <typename T>
        static inline void transpose(bool conj, int_type m, int_type n, const T &alpha, const T *in, const T &beta, T *out)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend transpose call failed.  The cuda environment has not yet been initialised.");
            ASSERT(in != out, "Failed to evaluate cuda_backend::transpose.  The input and output buffers must not be the same.");
            transform_type op = conj ? transform_type::h : transform_type::t;
            CALL_AND_HANDLE(cublas::geam(hCublas(), map_op(op), map_op(transform_type::n), m, n, &alpha, in, n, &beta, out, m, out, m), "Failed to evaluate cuda_backend::transpose.  Error when calling geam.");
        }

        template <typename T>
        static inline void batched_transpose(bool conj, size_type m, size_type n, const T &alpha, const T *in, const T &beta, T *out, size_type batchCount)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend batched_transpose call failed.  The cuda environment has not yet been initialised.");
            ASSERT(in != out, "Failed to evaluate cuda_backend::batched_transpose.  The input and output buffers must not be the same.");

            transform_type op = conj ? transform_type::h : transform_type::t;

            size_type skip = m * n;
            for (size_type i = 0; i < batchCount; ++i)
            {
                size_type bskip = skip * i;
                CALL_AND_HANDLE(cublas::geam(hCublas(), map_op(op), map_op(transform_type::n), m, n, &alpha, in + bskip, n, &beta, out + bskip, m, out + bskip, m), "Failed to evaluate cuda_backend::transpose.  Error when calling geam.");
                cuda_backend::environment().increment_stream_id();
            }
            cuda_backend::environment().reset_stream_id();

            if (cuda_backend::environment().nstreams() == 1)
            {
                CALL_AND_HANDLE(cuda_backend::environment().stream_synchronise(), "Failed to evaluate cuda_backend::batched_transpose.  Error when synchronising the stream.");
            }
            else
            {
                CALL_AND_HANDLE(cuda_backend::environment().synchronise_all_streams(), "Failed to evaluate cuda_backend::batched_transpose.  Error when synchronising the streams.");
            }
        }

        // function for copying between two buffers
        template <typename T>
        static inline void copy(const T *src, size_type n, T *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend copy operation failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpyAsync(dest, src, n * sizeof(T), cudaMemcpyDeviceToDevice, hCuda()))), "Failed to copy memory buffer from one buffer to another.  cudaMemcpyAsync call failed.");
        }

        template <typename T>
        static inline void rank_3_strided_copy(const T *src, size_type n1, size_type n2, size_type n3, T *dest, size_type n4)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n1 == 0 || n2 == 0 || n3 == 0){return;}
            size_t Bx = 32;
            size_t By = 4;
            size_t Bz = 1;
            dim3 dg((n3+Bx-1)/Bx, (n2+By-1)/By, (n1+Bz-1)/Bz);
            dim3 db(Bx, By,  Bz);
            cuda_kernels::copy_tensor3_strided<<<dg, db, 0, hCuda()>>>(src, dest, n1, n2, n3, n4);
        }

        template <typename T>
        static inline void rank_3_strided_append(const T *src, size_type n1, size_type n2, size_type n3, size_type iadd, T *dest, size_type n4)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n1 == 0 || iadd == 0 || n3 == 0){return;}
            size_t Bx = 32;
            size_t By = 4;
            size_t Bz = 1;
            dim3 dg((n3+Bx-1)/Bx, (iadd+By-1)/By, (n1+Bz-1)/Bz);
            dim3 db(Bx, By,  Bz);
            cuda_kernels::copy_tensor3_append<<<dg, db, 0, hCuda()>>>(src, dest, n1, n2, n3, iadd, n4);
        }

        template <typename T>
        static inline void assign(const T *src, size_type n, T *dest, T beta = T(0))
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend assign operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            if (beta == T(0)){CALL_AND_RETHROW(copy(src, n, dest));}
            else
            {
                if (beta != T(1)){CALL_AND_RETHROW(scal(static_cast<int_type>(n), beta, dest, 1));}
                size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
                dim3 dg((n + nthreads - 1) / nthreads);
                dim3 db(nthreads);
                cuda_kernels::addition_assign_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
            }
        }

        template <typename T>
        static inline void addition_assign(const T *src, size_type n, T *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::addition_assign_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }


        template <typename T>
        static inline void subtraction_assign(const T *src, size_type n, T *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::subtraction_assign_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void copy_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend copy_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::copy_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void addition_assign_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::addition_assign_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void subtraction_assign_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            if (n == 0){return;}
            // src: read, n reals.  dest: read+write (dest -= src), n complex.
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::subtraction_assign_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void copy_matrix_subblock(size_type m1, size_type n1, const T *src, size_type lda, T *dest, size_type ldb)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend copy_matrix_subblock operation failed.  The cuda environment has not yet been initialised.");


            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpy2DAsync(dest, ldb * sizeof(T), src, lda * sizeof(T), n1 * sizeof(T), m1, cudaMemcpyDeviceToDevice, hCuda()))), "Failed to copy memory buffer from one buffer to another.  cudaMemcpy2DAsync call failed.");
        }

        // function for filling a buffer with a value
        template <typename T>
        static inline void fill_n(T *dest, size_type n, const T &val)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend fill_n operation failed.  The cuda environment has not yet been initialised.");
            // an empty grid is an invalid launch, whose error is left for the next launch check to report
            if (n == 0){return;}

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::fill_n<<<dg, db, 0, hCuda()>>>(dest, n, val);
        }

        template <typename T, typename Func, typename... Args>
        static inline void func_fill_1(T *res, size_type m, Func &&f, Args &&...args)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_1 operation failed.  The cuda environment has not yet been initialised.");
            if (m == 0){return;}

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((m + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::fill_func_1<<<dg, db, 0, hCuda()>>>(res, m, std::forward<Func>(f), std::forward<Args>(args)...);
        }

        template <typename T, typename Func, typename... Args>
        static inline void func_fill_2(T *res, size_type m, size_type n, Func &&f, Args &&...args)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_2 operation failed.  The cuda environment has not yet been initialised.");
            if (m == 0 || n == 0){return;}
            dim3 dg, db;
            size_type mnt = cuda_backend::environment().maximum_threads_per_block();
            size_type mnx = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            size_type mny = cuda_backend::environment().maximum_dimensions_threads_per_block()[1];
            if (n >= mnt)
            {
                db.y = mnt < mny ? mnt : mny;
                db.x = mnt / db.y;
            }
            else
            {
                if (n >= 16 && (n & (n - 1)) == 0)
                {
                    db.y = n < mny ? n : mny;
                    db.x = mnt / db.y;
                } // if m >= 16 and m is a power of 2 then we use m as the value for db.x
                else
                {
                    db.y = 16 < mny ? 16 : mny;
                    db.x = mnt / db.y;
                } // otherwise we will just use 16 for db.x
            }
            db.x = db.x < mnx ? db.x : mnx;
            dg.x = (m + db.x - 1) / db.x;
            dg.y = (n + db.y - 1) / db.y;

            cuda_kernels::fill_func_2<<<dg, db, 0, hCuda()>>>(res, m, n, std::forward<Func>(f), std::forward<Args>(args)...);
        }

        template <typename T, typename Func, typename... Args>
        static inline void func_fill_3(T *res, size_type m, size_type n, size_type o, Func &&f, Args &&...args)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_3 operation failed.  The cuda environment has not yet been initialised.");
            if (m == 0 || n == 0 || o == 0){return;}
            dim3 dg, db;
            size_type mnt = cuda_backend::environment().maximum_threads_per_block();
            size_type mnx = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            size_type mny = cuda_backend::environment().maximum_dimensions_threads_per_block()[1];
            size_type mnz = cuda_backend::environment().maximum_dimensions_threads_per_block()[2];

            if (o >= mnt)
            {
                db.z = mnt < mnz ? mnt : mnz;

                size_type ncomp = mnt / db.z;
                if (n >= ncomp)
                {
                    db.y = ncomp < mny ? ncomp : mny;
                    db.x = ncomp / db.y;
                }
                else
                {
                    size_type maxy = mny < ncomp ? mny : ncomp;
                    if (n >= 8 && (n & (n - 1)) == 0)
                    {
                        db.y = n < maxy ? n : maxy;
                        db.x = ncomp / db.y;
                    } // if m >= 16 and m is a power of 2 then we use m as the value for db.x
                    else
                    {
                        db.y = 8 < maxy ? 8 : maxy;
                        db.x = ncomp / db.y;
                    } // otherwise we will just use 16 for db.x
                }
            }
            else
            {
                if (o >= 16 && (o & (o - 1)) == 0)
                {
                    db.z = o;
                }
                else
                {
                    db.z = 16;
                }
                db.z = db.z < mnz ? db.z : mnz;

                size_type ncomp = mnt / db.z;
                db.y = ncomp < mny ? ncomp : mny;
                db.x = ncomp / db.y;
                while (db.y > n)
                {
                    db.y = db.y >> 1;
                    db.x = db.x << 1;
                }
            }
            db.x = db.x < mnx ? db.x : mnx;

            dg.x = (m + db.x - 1) / db.x;
            dg.y = (n + db.y - 1) / db.y;
            dg.z = (o + db.z - 1) / db.z;
            cuda_kernels::fill_func_3<<<dg, db, 0, hCuda()>>>(res, m, n, o, std::forward<Func>(f), std::forward<Args>(args)...);
        }

        template <typename T>
        static inline void fill_matrix_block(const T *src, size_type m, size_type n, T *dest, size_type m2, size_type n2)
        {
            ASSERT(n <= n2 && m <= m2, "fill_block call failed.  The subblock is larger than the full matrix.");
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_2 operation failed.  The cuda environment has not yet been initialised.");
            if (m == 0 || n == 0){return;}

            dim3 dg, db;
            size_type mnt = cuda_backend::environment().maximum_threads_per_block();
            size_type mnx = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            size_type mny = cuda_backend::environment().maximum_dimensions_threads_per_block()[1];
            if (n >= mnt)
            {
                db.y = mnt < mny ? mnt : mny;
                db.x = mnt / db.y;
            }
            else
            {
                if (n >= 16 && (n & (n - 1)) == 0)
                {
                    db.y = n < mny ? n : mny;
                    db.x = mnt / db.y;
                } // if m >= 16 and m is a power of 2 then we use m as the value for db.x
                else
                {
                    db.y = 16 < mny ? 16 : mny;
                    db.x = mnt / db.y;
                } // otherwise we will just use 16 for db.x
            }
            db.x = db.x < mnx ? db.x : mnx;
            dg.x = (m + db.x - 1) / db.x;
            dg.y = (n + db.y - 1) / db.y;

            cuda_kernels::fill_matrix_block<<<dg, db, 0, hCuda()>>>(src, m, n, dest, m2, n2);
        }

        template <typename T, size_t D>
        static inline void set_tensor_block(const T* src, const std::array<size_type, D>& src_dims, T* dest, const std::array<size_type, D>& dest_dims, const std::array<size_type, D>& skip)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend fill_n operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::subblock_meta<>;
            static_assert(D <= meta_type::max_rank, "cuda backend set_tensor_block call failed.  D exceeds the maximum rank supported by the copy_tensor_subblock_nd kernel.");

            {
                std::size_t sn = 1;
                std::size_t dn = 1;
                for (size_type k = 0; k < D; ++k)
                {
                    sn *= static_cast<std::size_t>(src_dims[k]);
                    dn *= static_cast<std::size_t>(dest_dims[k]);
                }
            }

            std::array<size_type, D> dest_stride;
            std::array<size_type, D> src_stride;

            std::fill(dest_stride.begin(), dest_stride.end(), 1);
            std::fill(src_stride.begin(), src_stride.end(), 1);

            for(size_type k = 1; k < D; ++k)
            {
                size_type kd = D-(k+1);
                dest_stride[kd] = dest_stride[kd+1]*dest_dims[kd+1];
                src_stride[kd] = src_stride[kd+1]*src_dims[kd+1];
            }
            size_t n = src_stride[0]*src_dims[0];

            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            meta_type meta{};
            meta.D = D;
            for(size_type k = 0; k < D; ++k)
            {
                meta.src_strides[k] = src_stride[k];
                meta.src_dims[k] = src_dims[k];
                meta.dst_strides[k] = dest_stride[k];
                meta.dst_offset[k] = skip[k];
            }

            cuda_kernels::copy_tensor_subblock_nd<<<dg, db, 0, hCuda()>>>(src, dest, meta, n);
        }

        template <typename T>
        static inline void set_tensor_block(const T* src, const size_type* src_dims, T* dest, const size_type* dest_dims, const size_type* skip, size_type D)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend fill_n operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::subblock_meta<>;
            ASSERT(D <= meta_type::max_rank, "cuda backend set_tensor_block call failed.  D exceeds the maximum rank supported by the copy_tensor_subblock_nd kernel.");

            {
                std::size_t sn = 1;
                std::size_t dn = 1;
                for (size_type k = 0; k < D; ++k)
                {
                    sn *= static_cast<std::size_t>(src_dims[k]);
                    dn *= static_cast<std::size_t>(dest_dims[k]);
                }
            }

            std::vector<size_type> dest_stride(D, 1);
            std::vector<size_type> src_stride(D, 1);

            for(size_type k = 1; k < D; ++k)
            {
                size_type kd = D-(k+1);
                dest_stride[kd] = dest_stride[kd+1]*dest_dims[kd+1];
                src_stride[kd] = src_stride[kd+1]*src_dims[kd+1];
            }
            size_t n = src_stride[0]*src_dims[0];

            if (n == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            meta_type meta{};
            meta.D = D;
            for(size_type k = 0; k < D; ++k)
            {
                meta.src_strides[k] = src_stride[k];
                meta.src_dims[k] = src_dims[k];
                meta.dst_strides[k] = dest_stride[k];
                meta.dst_offset[k] = skip[k];
            }

            cuda_kernels::copy_tensor_subblock_nd<<<dg, db, 0, hCuda()>>>(src, dest, meta, n);
        }

        template <typename T>
        static inline void scatter_accumulate_block(const T &lcoeff, size_type coeff_index, const T *Ai, size_type Ai_rows, size_type Ai_cols, T *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend scatter_accumulate_block operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::scatter_block_meta<>;
            size_type N = Adims.size() - 1;
            ASSERT(N <= meta_type::max_rank, "cuda backend scatter_accumulate_block call failed.  N exceeds the maximum rank supported by the scatter_accumulate_block kernel.");

            size_t nelem = Ai_rows * Ai_cols;

            {
                std::size_t last = static_cast<std::size_t>(coeff_index);
                for (size_type d = 0; d < N; ++d){last += (Adims[d] > 0 ? Adims[d] - 1 : 0) * dest_stride[d];}
                last += (Ai_cols > 0 ? Ai_cols - 1 : 0) * dest_stride[N];
            }

            if (nelem == 0){return;}
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((nelem + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            // Adims/dest_stride go to the kernel by value 
            meta_type meta{};
            meta.N = N;
            for (size_type k = 0; k < N; ++k){meta.Adims[k] = Adims[k];}
            for (size_type k = 0; k < N + 1; ++k){meta.dest_stride[k] = dest_stride[k];}

            cuda_kernels::scatter_accumulate_block<<<dg, db, 0, hCuda()>>>(Ai, Ai_rows, Ai_cols, meta, lcoeff, coeff_index, Bv);
        }

        template <typename T, typename U>
        static inline void transfer_coo_tuple_to_csr(const std::vector<std::tuple<index_type, index_type, T>> &coo, U *vals, index_type *colinds)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend transfer_coo_tuple_to_csr operation failed.  The cuda environment has not yet been initialised.");

            T *h_vals;
            index_type *h_colinds;
            size_type n = coo.size();
            CALL_AND_HANDLE(h_vals = new T[n], "Failed to transfer coo tuple to csr object.  Error when allocating device vector for storing values.");
            CALL_AND_HANDLE(h_colinds = new index_type[n], "Failed to transfer coo tuple to csr object.  Error when allocating device vector for storing colinds.")

            // now we copy the vector buffer to set colinds
            for (size_type i = 0; i < n; ++i)
            {
                h_colinds[i] = std::get<1>(coo[i]);
                h_vals[i] = std::get<2>(coo[i]);
            }

            // and now we copy the results. 
            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpy(vals, reinterpret_cast<const U *>(h_vals), n * sizeof(U), cudaMemcpyHostToDevice))), "Failed to transfer coo tuple to csr object.  cudaMemcpy call failed.");
            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpy(colinds, h_colinds, n * sizeof(index_type), cudaMemcpyHostToDevice))), "Failed to transfer coo tuple to csr object.  cudaMemcpy call failed.");

            CALL_AND_HANDLE(delete[] h_vals, "Failed to transfer coo tuple to csr object.  Error when deallocating device vector for storing values.");
            CALL_AND_HANDLE(delete[] h_colinds, "Failed to transfer coo tuple to csr object.  Error when deallocating device vector for storing colinds.")
        }

    public:
        template <typename T>
        static inline void heev(eig_mode jobz, fill_mode uplo, int_type n, T *A, int_type lda, typename get_real_type<T>::type *W, T *work, int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");

            {
                CALL_AND_HANDLE(cusolver::heev(hCusolver(), map_eig_mode(jobz), map_fill(uplo), n, A, lda, W, work, lwork, devinfo), "cuda backend heev call failed.  Error when calling heev.");
            }
        }

        template <typename T>
        static inline void heev_buffersize(eig_mode jobz, fill_mode uplo, int_type n, T *A, int_type lda, typename get_real_type<T>::type *W, int *lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::heev_buffersize(hCusolver(), map_eig_mode(jobz), map_fill(uplo), n, A, lda, W, lwork), "cuda backend heev_buffersize call failed.  Error when calling determining the workspace buffer size.");
        }

    public:
        template <typename T>
        static inline void getrf(int_type m, int_type n, T *A, int_type lda, T *work, int *ipiv, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend getrf call failed.  The cuda environment has not yet been initialised.");


            CALL_AND_HANDLE(cusolver::getrf(hCusolver(), m, n, A, lda, work, ipiv, devinfo), "cuda backend getrf call failed.  Error when calling getrf.");
        }


        template <typename T>
        static inline void getrf_buffersize(int_type m, int_type n, T *A, int_type lda, int *lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend getrf call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::getrf_buffersize(hCusolver(), m, n, A, lda, lwork), "cuda backend getrf_buffersize call failed.  Error when determining the workspace buffer size.");
        }

    public:
        template <typename T>
        static inline void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, T *A, const int_type lda, typename get_real_type<T>::type *S, T *U, const int_type ldu, T *VT, const int_type ldvt, T *work, const int_type lwork, typename get_real_type<T>::type *rwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");


            {
                CALL_AND_HANDLE(cusolver::gesvd(hCusolver(), jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, devinfo), "cuda backend gesvd call failed.  Error when calling gesvd.");
            }
        }

        template <typename T>
        struct gesvd_buffersize
        {
            static inline void eval(int_type m, int_type n, int &lwork)
            {
                ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");
                CALL_AND_HANDLE(cusolver::gesvd_params<T>::buffersize(hCusolver(), m, n, lwork), "cuda backend gesvd_buffersize call failed.  Error when calling determining the workspace buffer size.");
            }
        };

        template <typename T>
        static inline void gesvdj_buffersize(eig_mode jobz, const int_type econ, const int_type m, const int_type n, T *A, const int_type lda, typename get_real_type<T>::type *S, T *U, const int_type ldu, T *VT, const int_type ldvt, int &lwork, void* params)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::gesvdj_buffersize(hCusolver(), map_eig_mode(jobz), econ, m, n, A, lda, S, U, ldu, VT, ldvt, lwork, static_cast<gesvdjInfo_t>(params)), "cuda backend gesvd_buffersize call failed.  Error when calling determining the workspace buffer size.");
        }
        

        template <typename T>
        static inline void gesvdj(eig_mode jobz, const int_type econ, const int_type m, const int_type n, T *A, const int_type lda, typename get_real_type<T>::type *S, T *U, const int_type ldu, T *VT, const int_type ldvt, T *work, const int_type lwork, int *devinfo, void* params)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");

            const int_type kmn = (m < n ? m : n);
            const int_type kv = (econ != 0 ? kmn : n);
            {
                CALL_AND_HANDLE(cusolver::gesvdj(hCusolver(), map_eig_mode(jobz), econ, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, devinfo, static_cast<gesvdjInfo_t>(params)), "cuda backend gesvd call failed.  Error when calling gesvd.");
            }
        }

        //  Householder QR pieces 
        template <typename T>
        static inline void geqrf(const int_type m, const int_type n, T *A, const int_type lda, T *tau, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend geqrf call failed.  The cuda environment has not yet been initialised.");

            {
                CALL_AND_HANDLE(cusolver::geqrf(hCusolver(), m, n, A, lda, tau, work, lwork, devinfo), "cuda backend geqrf call failed.");
            }
        }

        template <typename T>
        static inline void geqrf_buffersize(const int_type m, const int_type n, T *A, const int_type lda, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend geqrf_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::geqrf_buffersize(hCusolver(), m, n, A, lda, &lwork), "cuda backend geqrf_buffersize call failed.");
        }

        template <typename T>
        static inline void orgqr(const int_type m, const int_type n, const int_type k, T *A, const int_type lda, const T *tau, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend orgqr call failed.  The cuda environment has not yet been initialised.");
            {
                CALL_AND_HANDLE(cusolver::orgqr(hCusolver(), m, n, k, A, lda, tau, work, lwork, devinfo), "cuda backend orgqr call failed.");
            }
        }

        template <typename T>
        static inline void orgqr_buffersize(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend orgqr_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::orgqr_buffersize(hCusolver(), m, n, k, A, lda, tau, &lwork), "cuda backend orgqr_buffersize call failed.");
        }

        template <typename T>
        static inline void ormqr_left(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, T *C, const int_type ldc, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend ormqr call failed.  The cuda environment has not yet been initialised.");
            {
                CALL_AND_HANDLE(cusolver::ormqr(hCusolver(), CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, k, A, lda, tau, C, ldc, work, lwork, devinfo), "cuda backend ormqr call failed.");
            }
        }

        template <typename T>
        static inline void ormqr_left_buffersize(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, const T *C, const int_type ldc, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend ormqr_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::ormqr_buffersize(hCusolver(), CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, k, A, lda, tau, C, ldc, &lwork), "cuda backend ormqr_buffersize call failed.");
        }

        template <typename T>
        static inline void zero_strict_lower_col_major(const size_type n, T *R, const size_type ldr)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend zero_strict_lower_col_major call failed.  The cuda environment has not yet been initialised.");
            if (n < 2){return;}
            const size_type total = n * n;
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((total + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::zero_strict_lower_col_major<<<dg, db, 0, hCuda()>>>(static_cast<size_t>(n), R, static_cast<size_t>(ldr));
        }
    public:
        template <typename T, typename arr1, typename arr2, typename arr3, typename arr4>
        static inline void tensor_transpose(const T *in, const arr1 &dimsA, const arr2 &_strideA, T *out, const arr3 &dimsB, const arr4 &_strideB, const std::vector<size_type> &inds)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend tensor transpose call failed.  The cuda environment has not yet been initialised.");

            std::vector<int64_t> extentA(dimsA.size());
            std::vector<int64_t> extentB(dimsA.size());
            std::vector<int64_t> strideA(dimsA.size());
            std::vector<int64_t> strideB(dimsA.size());

            for (size_t i = 0; i < dimsA.size(); ++i)
            {
                extentA[i] = dimsA[i];
                strideA[i] = _strideA[i];
                extentB[i] = dimsB[i];
                strideB[i] = _strideB[i];
            }

            {
            }
            CALL_AND_HANDLE(cutensor::transpose<T>(hCutensor(), hCuda(), in, extentA, strideA, out, extentB, strideB, inds), "Failed to compute tensor transpose.")
        }

    private:
        template <typename T>
        static inline int tensordot_unary(bool conj){return (conj && is_cuda_complex<T>::value) ? 1 : 0;}

        static inline std::size_t tensordot_nelements(const std::vector<int64_t> &ext)
        {
            std::size_t n = 1;
            for (const auto &e : ext){n *= static_cast<std::size_t>(e);}
            return n;
        }

    public:

        template <typename T>
        static inline std::size_t tensordot_workspace(
            const T *A, const std::vector<int64_t> &extA, const std::vector<int64_t> &strA, const std::vector<int32_t> &modeA, bool conjA,
            const T *B, const std::vector<int64_t> &extB, const std::vector<int64_t> &strB, const std::vector<int32_t> &modeB, bool conjB,
            const T *C, const std::vector<int64_t> &extC, const std::vector<int64_t> &strC, const std::vector<int32_t> &modeC)
        {
            if (!cuda_backend::environment().is_initialised()){return 0;}
            using ctt = cutensor::cutensor_type<T>;
            std::size_t ws = 0;
            CALL_AND_HANDLE(cuda_backend::environment().acquire_plan(
                                1, ctt::type_id(), ctt::compute_id(),
                                extA, strA, modeA, extB, strB, modeB, extC, strC, modeC,
                                cutensor::pointer_alignment(A), cutensor::pointer_alignment(B), cutensor::pointer_alignment(C),
                                &ws, tensordot_unary<T>(conjA), tensordot_unary<T>(conjB)),
                            "Failed to size the cutensor contraction workspace.");
            return ws;
        }



        // D = alpha op(A) op(B) + beta C, in one cutensorContract.
        template <typename T>
        static inline bool tensordot_contract(
            const T *A, const std::vector<int64_t> &extA, const std::vector<int64_t> &strA, const std::vector<int32_t> &modeA, bool conjA,
            const T *B, const std::vector<int64_t> &extB, const std::vector<int64_t> &strB, const std::vector<int32_t> &modeB, bool conjB,
            T *C, const std::vector<int64_t> &extC, const std::vector<int64_t> &strC, const std::vector<int32_t> &modeC,
            const T &alpha, const T &beta,
            void *bound_ws, std::size_t bound_ws_bytes)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend tensordot call failed.  The cuda environment has not yet been initialised.");
           


            using ctt = cutensor::cutensor_type<T>;
            std::size_t ws = 0;
            void *cached = nullptr;
            CALL_AND_HANDLE(cached = cuda_backend::environment().acquire_plan(
                                1, ctt::type_id(), ctt::compute_id(),
                                extA, strA, modeA, extB, strB, modeB, extC, strC, modeC,
                                cutensor::pointer_alignment(A), cutensor::pointer_alignment(B), cutensor::pointer_alignment(C),
                                &ws, tensordot_unary<T>(conjA), tensordot_unary<T>(conjB)),
                            "Failed to acquire the cached contraction plan.");

            using workspace_allocator = memory::allocator<T, cuda_backend>;

            void *wsptr = nullptr;
            T *owned = nullptr;
            if (ws != 0)
            {
                if (bound_ws != nullptr && bound_ws_bytes >= ws){wsptr = bound_ws;}
                else
                {
                    const std::size_t nel = (ws + sizeof(T) - 1) / sizeof(T);
                    CALL_AND_HANDLE(owned = workspace_allocator::allocate(nel), "Failed to allocate the cutensor contraction workspace.");
                    wsptr = static_cast<void *>(owned);
                }
            }

            try
            {
                CALL_AND_HANDLE(cutensor_safe_call(cutensorContract(hCutensor(), reinterpret_cast<cutensorPlan_t>(cached),
                                                                    reinterpret_cast<const void *>(&alpha), reinterpret_cast<const void *>(A), reinterpret_cast<const void *>(B),
                                                                    reinterpret_cast<const void *>(&beta), reinterpret_cast<const void *>(C), reinterpret_cast<void *>(C),
                                                                    wsptr, static_cast<uint64_t>(ws), hCuda())),
                                "Failed to evaluate the cutensor contraction.");
            }
            catch (...)
            {
                if (owned != nullptr)
                {
                    workspace_allocator::deallocate(owned);
                }
                throw;
            }
            if (owned != nullptr)
            {
                CALL_AND_HANDLE(workspace_allocator::deallocate(owned), "Failed to release the cutensor contraction workspace.");
            }
            return true;
        }

        template <typename T>
        T determinant_reduction(T* red, size_t N)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend is_equal call failed.  The cuda environment has not yet been initialised.");


            T* d_result;
            cuda_safe_call(cudaMalloc(&d_result, sizeof(T)));

            void *d_temp = nullptr;
            size_t temp_bytes = 0;

            //get temporary storage size
            cub::DeviceReduce::Reduce(nullptr, temp_bytes, red, d_result, N, cuda_kernels::mulOp<T>(), T(1.0));
            cuda_safe_call(cudaMalloc(&d_temp, temp_bytes));
            cub::DeviceReduce::Reduce(d_temp, temp_bytes, red, d_result, N, cuda_kernels::mulOp<T>(), T(1.0));

            T h_result;
            cuda_safe_call(cudaMemcpy(&h_result, d_result, sizeof(T), cudaMemcpyDeviceToHost));

            cuda_safe_call(cudaFree(d_result));
            cuda_safe_call(cudaFree(d_temp));

            return h_result;
        }
    }; // backend_algebra<cuda_backend>

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_BACKEND_HPP_//
