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
#include "residency.cuh"
#include "host_dispatch.cuh"


#include <array>
#include <vector>

// PROBE (unit H, diagnostic only - every hook below is off unless its environment
// variable is set, and with none set this file is byte-for-byte the branch's own).
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <cstdarg>
#include <vector>
#include <algorithm>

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

            // a: read, N elements.  b: read, N elements.  No output buffer -
            // the answer is reduced to a host bool - so a is offered to
            // choose() as the term whose preference decides.
            const std::size_t nb = static_cast<std::size_t>(N) * sizeof(T);
            if (heterogeneous::choose(a, b) == heterogeneous::side::host)
            {
                bool res = false;
                CALL_AND_HANDLE(res = backend_algebra<blas_backend>::is_equal(heterogeneous::host_read(a, nb), heterogeneous::host_read(b, nb), N), "Host is_equal call failed.");
                return res;
            }
            heterogeneous::device_read(a, nb);
            heterogeneous::device_read(b, nb);

            // Everything here is issued on the current stream: the compare kernel used to be
            // launched on the null stream, which is only correct by accident when the
            // terms were produced on a (blocking) non-default stream.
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
            // X: read, span (N-1)*INCX+1.  Y: written, span (N-1)*INCY+1;
            // strided (INCY != 1) means the bytes it steps over stay live, so
            // it is acquired read-modify-write.
            const std::size_t xb = heterogeneous::span(N, INCX) * sizeof(T);
            const std::size_t yb = heterogeneous::span(N, INCY) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(Y, X) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hX = heterogeneous::host_read(X, xb);
                    auto *hY = (INCY == 1 ? heterogeneous::host_write(Y, yb) : heterogeneous::host_read_write(Y, yb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::vector_scalar_product(N, heterogeneous::hval(A), hX, INCX, hY, INCY), "Host vector_scalar_product call failed.");
                    return;
                }
            }
            heterogeneous::device_read(X, xb);
            if (INCY == 1)
            {
                heterogeneous::device_write(Y, yb);
            }
            else
            {
                heterogeneous::device_read_write(Y, yb);
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((N + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::vector_scalar_product<<<dg, db, 0, hCuda()>>>(N, A, X, INCX, Y, INCY);
        }
        
        template <typename T>
        static inline T trace(int_type N, const T *X, int_type INCX)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend vector_scalar_product call failed.  The cuda environment has not yet been initialised.");
            // X: read, span (N-1)*INCX+1.  The result is a host scalar, so
            // there is no output allocation and X decides the side.
            const std::size_t xb = heterogeneous::span(N, INCX) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(X) == heterogeneous::side::host)
                {
                    T res;
                    CALL_AND_HANDLE(res = heterogeneous::dval(backend_algebra<blas_backend>::trace(N, heterogeneous::host_read(X, xb), INCX)), "Host trace call failed.");
                    return res;
                }
            }
            heterogeneous::device_read(X, xb);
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
        
        // valid-1/2/3 via cublas routines.  Each stream owns a cublas handle that was bound to
        // it when the environment was initialised, and hCublas() returns the handle of the
        // current stream, so no per-call cublasSetStream is needed.
        template <typename T>
        static inline void axpy(int_type N, T A, const T *X, int_type INCX, T *Y, int_type INCY)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend axpy call failed.  The cuda environment has not yet been initialised.");
            // X: read, span (N-1)*INCX+1.  Y: read+write (Y += A*X), span
            // (N-1)*INCY+1.
            const std::size_t xb = heterogeneous::span(N, INCX) * sizeof(T);
            const std::size_t yb = heterogeneous::span(N, INCY) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(Y, X) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hX = heterogeneous::host_read(X, xb);
                    auto *hY = heterogeneous::host_read_write(Y, yb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::axpy(N, heterogeneous::hval(A), hX, INCX, hY, INCY), "Host axpy call failed.");
                    return;
                }
            }
            heterogeneous::device_read(X, xb);
            heterogeneous::device_read_write(Y, yb);
            CALL_AND_HANDLE(cublas::axpy(hCublas(), N, &A, X, INCX, Y, INCY), "axpy call failed using cuda_backend.");
        }

        template <typename T>
        static inline void scal(int_type N, T A, T *X, int_type INCX)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend Scal call failed.  The cuda environment has not yet been initialised.");
            // X: read+write (X *= A), span (N-1)*INCX+1.
            const std::size_t xb = heterogeneous::span(N, INCX) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(X) == heterogeneous::side::host)
                {
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::scal(N, heterogeneous::hval(A), heterogeneous::host_read_write(X, xb), INCX), "Host scal call failed.");
                    return;
                }
            }
            heterogeneous::device_read_write(X, xb);
            CALL_AND_HANDLE(cublas::scal(hCublas(), N, &A, X, INCX), "Scal call failed using cuda_backend.");
        }

        template <typename T>
        static inline T dot(bool conj, int_type N, const T *X, int_type INCX, const T *Y, int_type INCY)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend dot call failed.  The cuda environment has not yet been initialised.");
            // X, Y: both read only, spans (N-1)*INC{X,Y}+1; the result is a
            // host scalar, so X is the term offered to choose() as output.
            const std::size_t xb = heterogeneous::span(N, INCX) * sizeof(T);
            const std::size_t yb = heterogeneous::span(N, INCY) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(X, Y) == heterogeneous::side::host)
                {
                    T res;
                    CALL_AND_HANDLE(res = heterogeneous::dval(backend_algebra<blas_backend>::dot(conj, N, heterogeneous::host_read(X, xb), INCX, heterogeneous::host_read(Y, yb), INCY)), "Host dot call failed.");
                    return res;
                }
            }
            heterogeneous::device_read(X, xb);
            heterogeneous::device_read(Y, yb);
            ct_prof_scope _ctp(ct_prof_fmt("dot          N=%lld", (long long)N));
            CALL_AND_HANDLE(return cublas::dot(hCublas(), conj, N, X, INCX, Y, INCY), "Failed to compute dot product using cuda backend.");
        }

        template <typename T>
        static inline void
        gemv(transform_type trans, int_type m, int_type n, T alpha, const T *A, int_type lda, const T *x, int_type incx, T beta, T *y, int_type incy)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemv call failed.  The cuda environment has not yet been initialised.");
            // A is m x n BEFORE the transform, column major with leading
            // dimension lda: read, lda*n elements (an upper bound on the
            // lda*(n-1)+m it really spans).  x: read, the length op(A) needs
            // (n if untransformed, else m), strided by incx.  y: written,
            // length m/n as above, strided by incy; read as well when beta is
            // nonzero or the stride skips live elements.
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            // n and c both leave op(A) m x n; only t and h transpose it
            const bool trans_a = (trans == transform_type::t || trans == transform_type::h);
            const std::size_t xlen = (trans_a ? static_cast<std::size_t>(m) : static_cast<std::size_t>(n));
            const std::size_t ylen = (trans_a ? static_cast<std::size_t>(n) : static_cast<std::size_t>(m));
            const std::size_t xb = heterogeneous::span(xlen, incx) * sizeof(T);
            const std::size_t yb = heterogeneous::span(ylen, incy) * sizeof(T);
            const bool y_rmw = (beta != T(0)) || (incy != 1);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(y, A, x) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hx = heterogeneous::host_read(x, xb);
                    auto *hy = (y_rmw ? heterogeneous::host_read_write(y, yb) : heterogeneous::host_write(y, yb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::gemv(heterogeneous::hop(trans), m, n, heterogeneous::hval(alpha), hA, lda, hx, incx, heterogeneous::hval(beta), hy, incy), "Host gemv call failed.");
                    return;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(x, xb);
            if (y_rmw)
            {
                heterogeneous::device_read_write(y, yb);
            }
            else
            {
                heterogeneous::device_write(y, yb);
            }
            ct_prof_scope _ctp(ct_prof_fmt("gemv         op=%d m=%lld n=%lld incx=%lld incy=%lld", (int)trans, (long long)m, (long long)n, (long long)incx, (long long)incy));
            CALL_AND_HANDLE(cublas::gemv(hCublas(), map_op(trans), m, n, &alpha, A, lda, x, incx, &beta, y, incy), "Failed to compute general matrix vector product using cuda backend.");
        }

        // Column major C(M x N) = ALPHA op(A)(M x K) op(B)(K x N) + BETA C.
        //
        // Products with a single row or column are dispatched to gemv.  The row-major
        // matrix product wrappers reach this with M == 1 or N == 1 whenever a factor is a
        // single row/column, which is the shape of the environment contractions at the
        // root of a tree (hrank == 1: 1 x 1 x K) and of every vector-like term in the
        // multiset code, and the gemm kernel cublas selects for these degenerate shapes is
        // an order of magnitude slower than a gemv/dot kernel over the same K elements.
        // The gemv formulation cannot express a conjugated-but-not-transposed term, so
        // those (rare) cases fall through to gemm.
        template <typename T>
        static inline void
        gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A, int_type LDA, const T *B, int_type LDB, T BETA, T *C, int_type LDC)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemm call failed.  The cuda environment has not yet been initialised.");
            // Column major C(M x N) = ALPHA op(A)(M x K) op(B)(K x N) + BETA C.
            // A: read, LDA * (K or M) elements - the second dimension of A
            // before the transform.  B: read, LDB * (N or K).  C: written,
            // LDC*N; read as well when BETA is nonzero.  The gemv dispatch
            // below only reshapes the same terms, so the extents hold for it
            // too.
            const bool trans_a = (TRANSA == transform_type::t || TRANSA == transform_type::h);
            const bool trans_b = (TRANSB == transform_type::t || TRANSB == transform_type::h);
            const std::size_t ab = static_cast<std::size_t>(LDA) * static_cast<std::size_t>(trans_a ? M : K) * sizeof(T);
            const std::size_t bb = static_cast<std::size_t>(LDB) * static_cast<std::size_t>(trans_b ? K : N) * sizeof(T);
            const std::size_t cb = static_cast<std::size_t>(LDC) * static_cast<std::size_t>(N) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(C, A, B) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hB = heterogeneous::host_read(B, bb);
                    auto *hC = (BETA != T(0) ? heterogeneous::host_read_write(C, cb) : heterogeneous::host_write(C, cb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::gemm(heterogeneous::hop(TRANSA), heterogeneous::hop(TRANSB), M, N, K, heterogeneous::hval(ALPHA), hA, LDA, hB, LDB, heterogeneous::hval(BETA), hC, LDC), "Host gemm call failed.");
                    return;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(B, bb);
            if (BETA != T(0))
            {
                heterogeneous::device_read_write(C, cb);
            }
            else
            {
                heterogeneous::device_write(C, cb);
            }
            ct_prof_scope _ctp(ct_prof_fmt("gemm         opA=%d opB=%d m=%lld n=%lld k=%lld", (int)TRANSA, (int)TRANSB, (long long)M, (long long)N, (long long)K));

            //////////////////////////////////////////////////////////////////////////////
            //  C(1 x 1) = ALPHA * op(A)(1 x K) . op(B)(K x 1) + BETA * C - an INNER      //
            //  PRODUCT written as a gemm.                                                //
            //                                                                            //
            //  This is the shape the root of a tree produces (hrank == 1, so the spf and  //
            //  mean field closing products are 1 x 1 x |A|), and cuBLAS gives it a single //
            //  thread block: a 32 x 16 output tile over a 1 x 1 result, so the whole of   //
            //  the K element term streams through ONE SM at about 1.8 GB/s.  Measured  //
            //  on an A100 at K = 2^24 that is 765 ms a call, against 0.9 ms for the same  //
            //  K through a gemv.                                                          //
            //                                                                            //
            //  gemv conjugates an term only through CUBLAS_OP_C, which transposes as   //
            //  well, so a conjugated term has to be the one presented as the K x 1     //
            //  MATRIX - and a K x 1 matrix needs its K elements contiguous.  Every case   //
            //  that cannot be put in that form (both terms conjugated, or the only     //
            //  conjugated term strided) falls through to the gemm below, which is what //
            //  it did before.                                                             //
            //////////////////////////////////////////////////////////////////////////////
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
                if (dispatch && !gemm_inner_product_disabled())
                {
                    CALL_AND_HANDLE(cublas::gemv(hCublas(), op, K, 1, &ALPHA, mat, K, vec, incv, &BETA, C, 1), "Failed to compute general matrix matrix product using cuda backend (inner product dispatch).");
                    return;
                }
                if (!dispatch)
                {
                    // PROBE: an inner product this route could not take, so the caller
                    // still pays the single block gemm.  Recorded separately so an
                    // unhandled layout is visible rather than silent.
                    ct_prof_record(ct_prof_fmt("gemm-1x1-MISSED opA=%d opB=%d k=%lld lda=%lld ldb=%lld", (int)TRANSA, (int)TRANSB, (long long)K, (long long)LDA, (long long)LDB), 0.0);
                }
            }

            if (N == 1 && TRANSB != transform_type::h && TRANSB != transform_type::c)
            {
                // C(M x 1) = op(A)(M x K) x, with x the K vector op(B) reads as
                const int_type incx = (TRANSB == transform_type::n ? 1 : LDB);
                const int_type m = (TRANSA == transform_type::n ? M : K);
                const int_type n = (TRANSA == transform_type::n ? K : M);
                CALL_AND_HANDLE(cublas::gemv(hCublas(), map_op(TRANSA), m, n, &ALPHA, A, LDA, B, incx, &BETA, C, 1), "Failed to compute general matrix matrix product using cuda backend (gemv dispatch).");
                return;
            }
            if (M == 1 && TRANSA != transform_type::h && TRANSA != transform_type::c && TRANSB != transform_type::h && TRANSB != transform_type::c)
            {
                // C(1 x N)^T = op(B)^T (N x K) x, with x the K vector op(A) reads as, and
                // C^T the strided vector C[j LDC].  Transposing op(B) flips n <-> t and
                // turns h into a conjugate-only term, which is excluded above.
                const int_type incx = (TRANSA == transform_type::n ? LDA : 1);
                const int_type m = (TRANSB == transform_type::n ? K : N);
                const int_type n = (TRANSB == transform_type::n ? N : K);
                const cublasOperation_t opB = (TRANSB == transform_type::n ? CUBLAS_OP_T : CUBLAS_OP_N);
                CALL_AND_HANDLE(cublas::gemv(hCublas(), opB, m, n, &ALPHA, B, LDB, A, incx, &BETA, C, LDC), "Failed to compute general matrix matrix product using cuda backend (gemv dispatch).");
                return;
            }
            CALL_AND_HANDLE(cublas::gemm(hCublas(), map_op(TRANSA), map_op(TRANSB), M, N, K, &ALPHA, A, LDA, B, LDB, &BETA, C, LDC), "Failed to compute general matrix matrix product using cuda backend.");
        }


        //////////////////////////////////////////////////////////////////////////////////
        //  C_b(m x n) = alpha op(A_b)(m x k) op(B_b)(k x n) + beta C_b, b < batchCount,   //
        //  with A_b = A + b*strideA and so on.                                            //
        //                                                                                 //
        //  A batch whose per batch blocks are CONTIGUOUS in the degenerate direction is    //
        //  one gemm, not batchCount of them.  contract_mode(M, X, mode) - the n mode       //
        //  product that every kron_prod in the sweep is built from - lowers to this call   //
        //  with batchCount running over the modes BEFORE `mode` and m over the modes       //
        //  AFTER it, so contracting the LAST mode of a node whose hrank is 1 gives m == 1: //
        //  batchCount products of a single row against a shared operator (strideB == 0).   //
        //  At the root of a chi = 256 multiset tree that is one call issuing 65 536 gemms  //
        //  of (1 x 256).(256 x 256), and cuBLAS gives each one a 32 x 16 output tile over  //
        //  a 1 x 256 result, which is 7x slower than the same arithmetic as a single gemm. //
        //                                                                                 //
        //  With m == 1 the batch index and the destination's own column index are the      //
        //  SAME index, so stacking the rows over b is a reshape and not a copy:            //
        //                                                                                 //
        //      C'(n x batchCount) = alpha op(B)^T (n x k) A'(k x batchCount) + beta C'     //
        //                                                                                 //
        //  with A' the whole A buffer read as a column major k x batchCount matrix of      //
        //  leading dimension strideA and C' the whole C buffer read as n x batchCount of   //
        //  leading dimension strideC.  That reshape is exact - it addresses the same       //
        //  elements the batched call does - exactly when                                   //
        //                                                                                 //
        //    (i)   strideB == 0, so op(B) is one shared matrix rather than a batch;        //
        //    (ii)  op(A_b)'s single row is CONTIGUOUS in k (its k stride is 1: lda == 1    //
        //          untransposed, or any lda transposed) and strideA >= k;                  //
        //    (iii) op(C_b)'s single row is contiguous in n (ldc == 1) and strideC >= n;    //
        //    (iv)  op(B)^T is expressible as a cublas op - n -> T, t -> N, c -> C - and A  //
        //          is not conjugated, since A' enters untransposed and a gemm has no       //
        //          conjugate-without-transpose operation.  op_h on B and op_c/op_h on A    //
        //          are exactly the cases that need one, and fall through.                  //
        //                                                                                 //
        //  n == 1 is the mirror image with the roles of the two terms exchanged (the    //
        //  shared term is A, strideA == 0, and C_b's single COLUMN is contiguous for    //
        //  any ldc), and batchCount == 1 is not a batch at all.  Everything else - a       //
        //  degenerate extent whose per batch blocks are strided, k == 1 (whose result is   //
        //  rank 3 in (m, n, b) and so is not a gemm at all), or a conjugation that needs   //
        //  op_c - is left on the batched call and, when profiling, recorded as a miss so   //
        //  an unhandled degenerate shape is visible rather than silent.                    //
        //                                                                                 //
        //  alpha and beta are the gemm's own, so an accumulating call stays one call.  The //
        //  blas backend is deliberately untouched: its strided batch is a loop of gemms    //
        //  with no degeneracy problem, and folding it would change host summation          //
        //  blocking.  PYTTN_NO_BATCH_FOLD=1 restores the batched call while leaving the     //
        //  G-dot 1 x 1 gemv dispatch in place; PYTTN_NO_DOT_DISPATCH=1 turns off both.      //
        //////////////////////////////////////////////////////////////////////////////////
        template <typename T>
        static inline void
        batched_gemm(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *A, int_type lda, long long int strideA, const T *B, int_type ldb, long long int strideB, T beta, T *C, int_type ldc, long long int strideC, int_type batchCount)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend batched_gemm call failed.  The cuda environment has not yet been initialised.");

            // a batch of one is a gemm, which has degenerate extent routes of its own
            if (batchCount == 1 && !batch_fold_disabled())
            {
                CALL_AND_HANDLE(gemm(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc), "Failed to compute a batch of one as a single gemm.");
                return;
            }
            // Batch b lives at A + b*strideA etc, so each term spans
            // stride*(batchCount-1) + (one matrix) elements.  A: read.  B:
            // read.  C: written but NOT as a contiguous prefix whenever
            // strideC exceeds one matrix, so it is acquired read-modify-write
            // unconditionally.
            const std::size_t bc = (batchCount > 0 ? static_cast<std::size_t>(batchCount) - 1 : 0);
            const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
            const bool trans_b = (opB == transform_type::t || opB == transform_type::h);
            const std::size_t ab = (bc * static_cast<std::size_t>(strideA) + static_cast<std::size_t>(lda) * static_cast<std::size_t>(trans_a ? m : k)) * sizeof(T);
            const std::size_t bb = (bc * static_cast<std::size_t>(strideB) + static_cast<std::size_t>(ldb) * static_cast<std::size_t>(trans_b ? k : n)) * sizeof(T);
            const std::size_t cb = (bc * static_cast<std::size_t>(strideC) + static_cast<std::size_t>(ldc) * static_cast<std::size_t>(n)) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(C, A, B) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hB = heterogeneous::host_read(B, bb);
                    auto *hC = heterogeneous::host_read_write(C, cb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::batched_gemm(heterogeneous::hop(opA), heterogeneous::hop(opB), m, n, k, heterogeneous::hval(alpha), hA, lda, static_cast<std::size_t>(strideA), hB, ldb, static_cast<std::size_t>(strideB), heterogeneous::hval(beta), hC, ldc, static_cast<std::size_t>(strideC), static_cast<std::size_t>(batchCount)), "Host batched_gemm call failed.");
                    return;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(B, bb);
            heterogeneous::device_read_write(C, cb);

            if (!batch_fold_disabled() && batchCount > 1 && k > 0 && m > 0 && n > 0)
            {
                const bool conj_a = (opA == transform_type::h || opA == transform_type::c);
                const bool conj_b = (opB == transform_type::h || opB == transform_type::c);
                // the stride, WITHIN one batch, along the contracted index of the
                // degenerate term, in the column major layout its transform implies
                const long long int ka = (trans_a ? 1 : static_cast<long long int>(lda)); // op(A_b)(0, kk)
                const long long int kb = (trans_b ? static_cast<long long int>(ldb) : 1); // op(B_b)(kk, 0)
                const long long int imax = static_cast<long long int>(std::numeric_limits<int_type>::max());

                if (m == 1 && strideB == 0 && !conj_a && ka == 1 && ldc == 1 && opB != transform_type::h &&
                    strideA >= static_cast<long long int>(k) && strideA <= imax &&
                    strideC >= static_cast<long long int>(n) && strideC <= imax)
                {
                    // op(B)^T (n x k): stored k x n needs a transpose, stored n x k does not
                    const cublasOperation_t opX = (opB == transform_type::n) ? CUBLAS_OP_T : ((opB == transform_type::t) ? CUBLAS_OP_N : CUBLAS_OP_C);
                    ct_prof_scope _ctp(ct_prof_fmt("batched-fold m=1 opA=%d opB=%d n=%lld k=%lld nb=%lld", (int)opA, (int)opB, (long long)n, (long long)k, (long long)batchCount));
                    CALL_AND_HANDLE(cublas::gemm(hCublas(), opX, CUBLAS_OP_N, n, batchCount, k, &alpha, B, ldb, A, static_cast<int_type>(strideA), &beta, C, static_cast<int_type>(strideC)), "Failed to compute a single row strided batch as one gemm");
                    return;
                }
                if (n == 1 && strideA == 0 && !conj_b && kb == 1 && opA != transform_type::c &&
                    strideB >= static_cast<long long int>(k) && strideB <= imax &&
                    strideC >= static_cast<long long int>(m) && strideC <= imax)
                {
                    const cublasOperation_t opX = (opA == transform_type::n) ? CUBLAS_OP_N : ((opA == transform_type::t) ? CUBLAS_OP_T : CUBLAS_OP_C);
                    ct_prof_scope _ctp(ct_prof_fmt("batched-fold n=1 opA=%d opB=%d m=%lld k=%lld nb=%lld", (int)opA, (int)opB, (long long)m, (long long)k, (long long)batchCount));
                    CALL_AND_HANDLE(cublas::gemm(hCublas(), opX, CUBLAS_OP_N, m, batchCount, k, &alpha, A, lda, B, static_cast<int_type>(strideB), &beta, C, static_cast<int_type>(strideC)), "Failed to compute a single column strided batch as one gemm");
                    return;
                }
                if ((m == 1 || n == 1 || k == 1) && ct_prof_enabled())
                {
                    // PROBE: a degenerate extent this route could not fold, so the caller
                    // still pays the batched call.  Recorded with the strides that decided
                    // it, so an unhandled layout is visible rather than silent.
                    ct_prof_record(ct_prof_fmt("batched-MISSED opA=%d opB=%d m=%lld n=%lld k=%lld nb=%lld lda=%lld ldb=%lld ldc=%lld sa=%lld sb=%lld sc=%lld",
                                               (int)opA, (int)opB, (long long)m, (long long)n, (long long)k, (long long)batchCount,
                                               (long long)lda, (long long)ldb, (long long)ldc, strideA, strideB, strideC),
                                   0.0);
                }
            }

            ct_prof_scope _ctp(ct_prof_fmt("batched_gemm opA=%d opB=%d m=%lld n=%lld k=%lld nb=%lld lda=%lld ldb=%lld ldc=%lld sa=%lld sb=%lld sc=%lld",
                                           (int)opA, (int)opB, (long long)m, (long long)n, (long long)k, (long long)batchCount,
                                           (long long)lda, (long long)ldb, (long long)ldc, strideA, strideB, strideC));
            CALL_AND_HANDLE(cublas::batched_gemm(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, A, lda, strideA, B, ldb, strideB, &beta, C, ldc, strideC, batchCount), "Failed to cublas strided batched gemm");
        }

        // outer contraction of rank 3 tensors
        template <typename T>
        static inline void outer_contract(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *A,
                                          int_type lda, long long int strideA, const T *B, int_type ldb, long long int strideB, T beta, T *C, int_type ldc,
                                          long long int strideC, int_type batchCount, T *res)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend outer_contract call failed.  The cuda environment has not yet been initialised.");

            // A batch of one is a single gemm STRAIGHT INTO res: the t*m*n scratch and the
            // `ones` gemv that reduces it both exist only to sum over the batch, and there
            // is nothing to sum.  This is what the blas backend's loop already does for
            // batchCount == 1, so the two backends agree on it exactly.
            if (batchCount == 1 && !batch_fold_disabled())
            {
                CALL_AND_HANDLE(gemm(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, res, ldc), "Failed to compute a batch of one outer contraction as a single gemm.");
                return;
            }
            // A, B: read, the batched_gemm extents.  res: the m x n result with
            // leading dimension ldc, accumulated over the batch, so read+write
            // whenever beta is nonzero.  C is scratch that only the DEVICE path
            // uses (the host analogue contracts straight into res), so it is
            // acquired on the device path alone.
            //
            // The device path below reaches batched_gemm and gemv, which
            // dispatch in their own right; it is only entered when this
            // operation as a whole belongs on the device, and the `ones` vector
            // gemv contracts against is an unregistered cudaMalloc buffer,
            // which pins that gemv to the device regardless.
            {
                const std::size_t nb = (batchCount > 0 ? static_cast<std::size_t>(batchCount) - 1 : 0);
                const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
                const bool trans_b = (opB == transform_type::t || opB == transform_type::h);
                const std::size_t ab = (nb * static_cast<std::size_t>(strideA) + static_cast<std::size_t>(lda) * static_cast<std::size_t>(trans_a ? m : k)) * sizeof(T);
                const std::size_t bb = (nb * static_cast<std::size_t>(strideB) + static_cast<std::size_t>(ldb) * static_cast<std::size_t>(trans_b ? k : n)) * sizeof(T);
                const std::size_t rb = static_cast<std::size_t>(ldc) * static_cast<std::size_t>(n) * sizeof(T);
                if constexpr (heterogeneous::is_host_value<T>::value)
                {
                    if (heterogeneous::choose(res, A, B) == heterogeneous::side::host)
                    {
                        // reads resolved before the write; see host_dispatch.cuh
                        const auto *hA = heterogeneous::host_read(A, ab);
                        const auto *hB = heterogeneous::host_read(B, bb);
                        auto *hres = (beta != T(0) ? heterogeneous::host_read_write(res, rb) : heterogeneous::host_write(res, rb));
                        CALL_AND_HANDLE(backend_algebra<blas_backend>::outer_contract(heterogeneous::hop(opA), heterogeneous::hop(opB), m, n, k, heterogeneous::hval(alpha), hA, lda, static_cast<std::size_t>(strideA), hB, ldb, static_cast<std::size_t>(strideB), heterogeneous::hval(beta), static_cast<typename heterogeneous::host_type<T> *>(nullptr), ldc, static_cast<std::size_t>(strideC), static_cast<std::size_t>(batchCount), hres), "Host outer_contract call failed.");
                        return;
                    }
                }
            }
            ct_prof_scope _ctp(ct_prof_fmt("outer_contr  opA=%d opB=%d m=%lld n=%lld k=%lld nb=%lld", (int)opA, (int)opB, (long long)m, (long long)n, (long long)k, (long long)batchCount));
            T b(0.0);
            // first we go ahead and perform the many parallel small matrix products required
            CALL_AND_HANDLE(batched_gemm(opA, opB, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, b, C, ldc, strideC, batchCount), "Failed to compute contraction of outer indices of two rank three tensors.  Failed to compute the contraction over the last index.");

            // first we check that the backend has a large enough vector of ones to perform the final contraction using gemv.  If it isn't then we will throw an exception - as we don't want these routines to break thread safety.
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
            // Diagonal matrix - vector product.  A (the diagonal): read, span
            // (m-1)*inca+1.  X: read, span (m-1)*incx+1.  Y: written for all n
            // entries (the tail m..n is zero filled by both backends), span
            // (n-1)*incy+1; read as well when beta is nonzero or the stride
            // steps over live elements.
            const std::size_t ab = heterogeneous::span(m, inca) * sizeof(T2);
            const std::size_t xb = heterogeneous::span(m, incx) * sizeof(T3);
            const std::size_t yb = heterogeneous::span(n, incy) * sizeof(T5);
            const bool y_rmw = (beta != T4(0)) || (incy != 1);
            if constexpr (heterogeneous::is_host_value<T1>::value && heterogeneous::is_host_value<T2>::value && heterogeneous::is_host_value<T3>::value && heterogeneous::is_host_value<T4>::value && heterogeneous::is_host_value<T5>::value)
            {
                if (heterogeneous::choose(Y, A, X) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hX = heterogeneous::host_read(X, xb);
                    auto *hY = (y_rmw ? heterogeneous::host_read_write(Y, yb) : heterogeneous::host_write(Y, yb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::dgmv(conjA, conjB, m, n, heterogeneous::hval(alpha), hA, inca, hX, incx, heterogeneous::hval(beta), hY, incy), "Host dgmv call failed.");
                    return;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(X, xb);
            if (y_rmw)
            {
                heterogeneous::device_read_write(Y, yb);
            }
            else
            {
                heterogeneous::device_write(Y, yb);
            }
            dgmv_kernel_selector(conjA, conjB, m, n, alpha, A, inca, X, incx, beta, Y, incy);
        }

        // sparse matrix matrix operations
        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmm(bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend dgmm call failed.  The cuda environment has not yet been initialised.");
            // Diagonal matrix - dense matrix product.  A (the diagonal): read,
            // at most max(m,k) entries of stride inca.  B: read, the dense
            // factor, at most ldb*max(n,k) elements.  C: read+write (it is
            // ldc-strided, and accumulated into when beta is nonzero), at most
            // ldc*max(m,n).  All three are upper bounds on the true span, which
            // is what the registry wants: it moves whole allocations and clamps
            // an extent that runs past the end of one.
            const std::size_t ab = heterogeneous::span((m > k ? m : k), inca) * sizeof(T2);
            const std::size_t bb = static_cast<std::size_t>(ldb) * static_cast<std::size_t>(n > k ? n : k) * sizeof(T3);
            const std::size_t cb = static_cast<std::size_t>(ldc) * static_cast<std::size_t>(m > n ? m : n) * sizeof(T5);
            if constexpr (heterogeneous::is_host_value<T1>::value && heterogeneous::is_host_value<T2>::value && heterogeneous::is_host_value<T3>::value && heterogeneous::is_host_value<T4>::value && heterogeneous::is_host_value<T5>::value)
            {
                if (heterogeneous::choose(C, A, B) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hB = heterogeneous::host_read(B, bb);
                    auto *hC = heterogeneous::host_read_write(C, cb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::dgmm(sparse_left, heterogeneous::hop(opA), heterogeneous::hop(opB), m, n, k, heterogeneous::hval(alpha), hA, inca, hB, ldb, heterogeneous::hval(beta), hC, ldc), "Host dgmm call failed.");
                    return;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(B, bb);
            heterogeneous::device_read_write(C, cb);
            dgmm_kernel_parameter_selector(sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
        }

    public:
        template <typename T>
        static inline void csrmv(transform_type opA, bool /*conjB*/, int_type m, int_type n, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy)
        {
            ASSERT(incx == 1 && incy == 1, "Failed to compute csrmv.  cuda spmv only supports contiguous vectors.");
            // A (values): read, nnz.  rowptr: read, m+1 ints.  colind: read,
            // nnz ints.  X: read, n (incx is asserted to be 1).  Y: written, m
            // (incy asserted 1); read as well when beta is nonzero.  The
            // cusparse scratch buffer of the device path is a bare cudaMalloc
            // that the registry does not track and does not need to.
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
        /*
         * Residency resolution shared by the two csrmv overloads: acquire every
         * term on the chosen side and, if that side is the host, run the
         * blas csrmv there and report that the caller is done.
         */
        template <typename T>
        static inline bool csrmv_dispatch(transform_type opA, bool conjB, int_type m, int_type n, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy)
        {
            // A is m x n, so op(A) is m x n for n/c and n x m for t/h: the
            // transposed operators swap which of X and Y is the m vector
            const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
            const int_type xlen = (trans_a ? m : n);
            const int_type ylen = (trans_a ? n : m);
            const std::size_t ab = static_cast<std::size_t>(nnz) * sizeof(T);
            const std::size_t rb = (static_cast<std::size_t>(m) + 1) * sizeof(int);
            const std::size_t ib = static_cast<std::size_t>(nnz) * sizeof(int);
            const std::size_t xb = heterogeneous::span(xlen, incx) * sizeof(T);
            const std::size_t yb = heterogeneous::span(ylen, incy) * sizeof(T);
            const bool y_rmw = (beta != T(0)) || (incy != 1);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                // every opA is dispatchable: backend_algebra<blas_backend>::csrmv
                // now covers the transposed operators too, through its
                // csrmv_transposed scatter loop
                if (heterogeneous::choose(Y, A, rowptr, colind, X) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hA = heterogeneous::host_read(A, ab);
                    const auto *hrow = heterogeneous::host_read(rowptr, rb);
                    const auto *hcol = heterogeneous::host_read(colind, ib);
                    const auto *hX = heterogeneous::host_read(X, xb);
                    auto *hY = (y_rmw ? heterogeneous::host_read_write(Y, yb) : heterogeneous::host_write(Y, yb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::csrmv(heterogeneous::hop(opA), conjB, m, n, nnz, heterogeneous::hval(alpha), hA, hrow, hcol, hX, incx, heterogeneous::hval(beta), hY, incy), "Host csrmv call failed.");
                    return true;
                }
            }
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(rowptr, rb);
            heterogeneous::device_read(colind, ib);
            heterogeneous::device_read(X, xb);
            if (y_rmw)
            {
                heterogeneous::device_read_write(Y, yb);
            }
            else
            {
                heterogeneous::device_write(Y, yb);
            }
            return false;
        }
    public:
        template <typename T>
        static inline void csrmm(bool opres, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, size_type nnz, T alpha, const T *A, const int *rowptr, const int *colind, const T *B, size_type ldb, T beta, T *C, size_type ldc)
        {
            ASSERT(!opres, "cuda backend does not support csrmm with transposed results.");

            // A (values): read, nnz.  rowptr: read, m+1 ints.  colind: read,
            // nnz ints.  B: read, the dense factor, ldb*max(n,k) elements (an
            // upper bound - the true span depends on opB).  C: read+write, the
            // ldc-strided m x n result, ldc*m elements.
            {
                const std::size_t ab = static_cast<std::size_t>(nnz) * sizeof(T);
                const std::size_t rb = (static_cast<std::size_t>(m) + 1) * sizeof(int);
                const std::size_t ib = static_cast<std::size_t>(nnz) * sizeof(int);
                const std::size_t bb = static_cast<std::size_t>(ldb) * static_cast<std::size_t>(n > k ? n : k) * sizeof(T);
                const std::size_t cb = static_cast<std::size_t>(ldc) * static_cast<std::size_t>(m) * sizeof(T);
                if constexpr (heterogeneous::is_host_value<T>::value)
                {
                    if (heterogeneous::choose(C, A, rowptr, colind, B) == heterogeneous::side::host)
                    {
                        // reads resolved before the write; see host_dispatch.cuh
                        const auto *hA = heterogeneous::host_read(A, ab);
                        const auto *hrow = heterogeneous::host_read(rowptr, rb);
                        const auto *hcol = heterogeneous::host_read(colind, ib);
                        const auto *hB = heterogeneous::host_read(B, bb);
                        auto *hC = heterogeneous::host_read_write(C, cb);
                        CALL_AND_HANDLE(backend_algebra<blas_backend>::csrmm(opres, heterogeneous::hop(opA), heterogeneous::hop(opB), m, n, k, nnz, heterogeneous::hval(alpha), hA, hrow, hcol, hB, ldb, heterogeneous::hval(beta), hC, ldc), "Host csrmm call failed.");
                        return;
                    }
                }
                heterogeneous::device_read(A, ab);
                heterogeneous::device_read(rowptr, rb);
                heterogeneous::device_read(colind, ib);
                heterogeneous::device_read(B, bb);
                heterogeneous::device_read_write(C, cb);
            }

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
            // X: read, size elements.  Y: written, size elements.
            const std::size_t nb = static_cast<std::size_t>(size) * sizeof(cuda::std::complex<T>);
            if (heterogeneous::choose(Y, X) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hX = heterogeneous::host_read(X, nb);
                auto *hY = heterogeneous::host_write(Y, nb);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::complex_conjugate(size, hX, hY), "Host complex_conjugate call failed.");
                return;
            }
            heterogeneous::device_read(X, nb);
            heterogeneous::device_write(Y, nb);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((size + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::complex_conjugate<<<dg, db, 0, hCuda()>>>(X, size, Y);
        }

    private:
        /*
         * Residency resolution for the elementwise expression tree evaluators.
         *
         * The tree is a value holding its leaves' device pointers, so moving an
         * evaluation to the host is a matter of resolving each of those
         * pointers to the corresponding place in its allocation's host mirror
         * and then reading the tree with the SAME operator[]s, which are
         * __host__ __device__ for exactly this reason (see
         * algebra/expressions/elemental/cuda/expression.cuh).  remap_expression
         * and visit_expression_leaves are found by argument dependent lookup on
         * the expression type.
         *
         * res: written (MODE 0) or read+written (MODE 1 add, MODE 2 subtract),
         * spanning (n-1)*stride+1 elements.  Every leaf: read.  A leaf's own
         * extent is not needed - the registry moves whole allocations - so the
         * leaves are acquired with an extent of zero, which acquire_read
         * ignores.
         *
         * Returns true when the evaluation has been performed here, on the
         * host, and the caller must not launch its kernel.  Only ever called
         * once something in the run is host resident; the caller's fast path is
         * a single relaxed atomic load.
         */
        /*
         * The contiguous host evaluation of an elementwise expression tree.
         *
         * Kept in its own function so that the loop the vectoriser sees has a
         * compile time unit stride and a single, statically known accumulation
         * mode.  MODE 0 assigns, 1 adds, 2 subtracts, matching the three
         * evaluate_*_expression_tree entry points.
         */
        static constexpr size_type host_evaluate_parallel_min = 4096;

        template <int MODE, typename H, typename expr>
        static inline void host_evaluate(H *hres, size_type n, const expr &he)
        {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n >= host_evaluate_parallel_min)
#endif
            for (size_type i = 0; i < n; ++i)
            {
                if constexpr (MODE == 0)
                {
                    hres[i] = heterogeneous::hval(he[i]);
                }
                else if constexpr (MODE == 1)
                {
                    hres[i] += heterogeneous::hval(he[i]);
                }
                else
                {
                    hres[i] -= heterogeneous::hval(he[i]);
                }
            }
        }

        template <int MODE, typename T, typename expr>
        static inline bool dispatch_expression_tree(T *res, size_type n, size_type stride, const expr &e)
        {
            // terms for choose(): the output first, then the leaves.  A
            // handful is all any expression in the library has; a tree with
            // more simply has the excess leaves left out of the DECISION (they
            // are still acquired below either way).
            static constexpr std::size_t max_terms = 16;
            const void *terms[max_terms];
            std::size_t nops = 0;
            terms[nops++] = static_cast<const void *>(res);
            /*
             * The leaves are collected and NOT individually resolved.
             *
             * A registry::find() per leaf was one lock acquisition per leaf on
             * top of choose_n's own, and this is the hottest registry caller in
             * a host placed run - roughly four leaves times 145 000 evaluations
             * a step, measured.  choose_n already reports whether every term
             * resolved, in the term scan it has to make anyway, so the
             * "a leaf with no host mirror pins the evaluation to the device"
             * guard costs nothing extra.
             */
            visit_expression_leaves(e, [&](const void *p)
                                    {
                if (nops < max_terms)
                {
                    terms[nops++] = p;
                } });

            const std::size_t rb = heterogeneous::span(n, stride) * sizeof(T);
            const bool res_rmw = (MODE != 0) || (stride != 1);

            residency::side chosen = residency::side::device;
            bool all_registered = false;
            if (residency::registry::scoped_choose(terms, nops, chosen))
            {
                // scoped_choose only answers host when every term resolved
                all_registered = true;
            }
            else
            {
                chosen = residency::registry::choose_n(terms, nops, &all_registered);
            }

            if (all_registered && chosen == residency::side::host)
            {
                residency::detail::trace_phase tp(residency::detail::phase::host_expression);
                /*
                 * Every leaf and the output are resolved in ONE registry lock.
                 *
                 * A lock per leaf plus one for the output is most of the cost
                 * of a small evaluation - a 40 element expression at chi = 4 is
                 * almost all call overhead - and the batch keeps the ordering
                 * the per-term helpers document: the reads land before the
                 * output is acquired for writing, which matters when a leaf
                 * shares the output's allocation, since a prefix write would
                 * otherwise declare that allocation host valid without its
                 * contents ever having been paged in.
                 *
                 * A pointer the batch cannot resolve leaves everything
                 * untouched and falls through to the device path below, exactly
                 * as a vetoed choose() would.
                 */
                void *leaf_mirrors[residency::registry::host_batch_max];
                void *res_mirror = nullptr;
                const std::size_t nleaves = nops - 1;
                if (residency::registry::acquire_host_batch(terms + 1, nleaves, leaf_mirrors,
                                                            terms[0], rb, res_rmw, &res_mirror))
                {
                    const expr he = remap_expression(e, [&](auto *p)
                                                     {
                        using ret_type = decltype(heterogeneous::host_read_raw(p, std::size_t(0)));
                        for (std::size_t i = 0; i < nleaves; ++i)
                        {
                            if (terms[i + 1] == static_cast<const void *>(p))
                            {
                                return reinterpret_cast<ret_type>(leaf_mirrors[i]);
                            }
                        }
                        // a leaf past max_terms, which the collection above
                        // truncated: resolve it on its own
                        return heterogeneous::host_read_raw(p, std::size_t(0)); });
                    auto *hres = reinterpret_cast<heterogeneous::host_type<T> *>(res_mirror);
                    if (residency::detail::trace_enabled().load(std::memory_order_relaxed))
                    {
                        residency::detail::trace_activity().host_expr_elements += static_cast<std::uint64_t>(n);
                    }
                    /*
                     * Unit stride is split out, and it is not a micro
                     * optimisation.
                     *
                     * With the stride a run time value the compiler has to emit
                     * a scalar, non vectorised, non unrollable loop with a
                     * multiply per element: measured on the A100 at ~3.5 ns per
                     * complex element, which made this branch 59 % of an all
                     * host chi = 32 sbm step.  Every expression the sweeping
                     * algorithms evaluate through evaluate_expression_tree has
                     * stride 1; hoisting that case into its own loop gives the
                     * vectoriser the contiguous store it needs, and the strided
                     * form below stays for the (rare) callers that really are
                     * strided.
                     *
                     * The parallel form is guarded on a size at which the
                     * fork/join is worth it.  Nested parallelism is off by
                     * default, so this runs serially when the sweep has already
                     * parallelised over operator terms or sets and in parallel
                     * when it has not, which is the same discipline the rest of
                     * the host path follows.
                     */
                    if (stride == 1)
                    {
                        host_evaluate<MODE>(hres, n, he);
                    }
                    else
                    {
                        for (size_type i = 0; i < n; ++i)
                        {
                            if constexpr (MODE == 0)
                            {
                                hres[i * stride] = heterogeneous::hval(he[i]);
                            }
                            else if constexpr (MODE == 1)
                            {
                                hres[i * stride] += heterogeneous::hval(he[i]);
                            }
                            else
                            {
                                hres[i * stride] -= heterogeneous::hval(he[i]);
                            }
                        }
                    }
                    return true;
                }
            }

            visit_expression_leaves(e, [](const void *p)
                                    { CALL_AND_HANDLE(residency::registry::acquire_read(p, 0, residency::side::device), "Failed to resolve the residency of an expression tree leaf."); });
            if (res_rmw)
            {
                heterogeneous::device_read_write(res, rb);
            }
            else
            {
                heterogeneous::device_write(res, rb);
            }
            return false;
        }

    public:
        template <typename T, typename expr>
        static inline void evaluate_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<0>(res, n, size_type(1), e))
            {
                return;
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<1>(res, n, size_type(1), e))
            {
                return;
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_add_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree(T *res, size_type n, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<2>(res, n, size_type(1), e))
            {
                return;
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_sub_expression_kernel<<<dg, db, 0, hCuda()>>>(res, n, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<0>(res, n, stride, e))
            {
                return;
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_expression_strided_kernel<<<dg, db, 0, hCuda()>>>(res, n, stride, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<1>(res, n, stride, e))
            {
                return;
            }
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::eval_add_expression_strided_kernel<<<dg, db, 0, hCuda()>>>(res, n, stride, e);
        }

        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend evaluate expression tree call failed.  The cuda environment has not yet been initialised.");
            if (residency::registry::host_state_count() != 0 && dispatch_expression_tree<2>(res, n, stride, e))
            {
                return;
            }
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
            // in: read, m*n elements.  out: read+write when beta is nonzero,
            // written otherwise; m*n elements.
            //
            // out = alpha*op(in) + beta*OUT.  The geam call used to pass `in`
            // as its second (beta) term, so beta multiplied the INPUT, which
            // is not what backend_algebra<blas_backend>::transpose computes
            // (`B = alpha*opa(A) + beta*B`).  The blas semantics are the
            // reference, so the beta term is now `out` itself - the in place
            // form geam supports, since the second term is untransposed and
            // aliases C - and any beta can be dispatched to either side.
            const std::size_t nb = static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(out, in) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hin = heterogeneous::host_read(in, nb);
                    auto *hout = (beta != T(0) ? heterogeneous::host_read_write(out, nb) : heterogeneous::host_write(out, nb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::transpose(conj, m, n, heterogeneous::hval(alpha), hin, heterogeneous::hval(beta), hout), "Host transpose call failed.");
                    return;
                }
            }
            heterogeneous::device_read(in, nb);
            heterogeneous::device_read_write(out, nb);
            transform_type op = conj ? transform_type::h : transform_type::t;
            CALL_AND_HANDLE(cublas::geam(hCublas(), map_op(op), map_op(transform_type::n), m, n, &alpha, in, n, &beta, out, m, out, m), "Failed to evaluate cuda_backend::transpose.  Error when calling geam.");
        }

        // we might want to modify this in the future so that it uses a specialised kernel for performing the batched transpose operation.  This is likely to lead to improved performance
        // for problems in which the overhead of the kernel launches dominates the time to run the operation.
        template <typename T>
        static inline void batched_transpose(bool conj, size_type m, size_type n, const T &alpha, const T *in, const T &beta, T *out, size_type batchCount)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend batched_transpose call failed.  The cuda environment has not yet been initialised.");
            ASSERT(in != out, "Failed to evaluate cuda_backend::batched_transpose.  The input and output buffers must not be the same.");
            // in: read, m*n*batchCount elements.  out: read+write when beta is
            // nonzero, written otherwise; the same count (the batches are
            // contiguous, skip == m*n).
            //
            // Two defects in the geam loop below are fixed here, both against
            // backend_algebra<blas_backend>::batched_transpose as the
            // reference.  It used to pass `in` rather than `in + bskip` as its
            // transposed term, so every batch transposed the FIRST block;
            // and it passed `in + bskip` as the beta term, so beta
            // multiplied the input rather than the output.  With those fixed
            // the two backends agree for every batch count and every beta, so
            // the whole operation is dispatchable.
            const std::size_t nb = static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * static_cast<std::size_t>(batchCount) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(out, in) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hin = heterogeneous::host_read(in, nb);
                    auto *hout = (beta != T(0) ? heterogeneous::host_read_write(out, nb) : heterogeneous::host_write(out, nb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::batched_transpose(conj, m, n, heterogeneous::hval(alpha), hin, heterogeneous::hval(beta), hout, batchCount), "Host batched_transpose call failed.");
                    return;
                }
            }
            heterogeneous::device_read(in, nb);
            heterogeneous::device_read_write(out, nb);
            transform_type op = conj ? transform_type::h : transform_type::t;

            size_type skip = m * n;
            for (size_type i = 0; i < batchCount; ++i)
            {
                size_type bskip = skip * i;
                CALL_AND_HANDLE(cublas::geam(hCublas(), map_op(op), map_op(transform_type::n), m, n, &alpha, in + bskip, n, &beta, out + bskip, m, out + bskip, m), "Failed to evaluate cuda_backend::transpose.  Error when calling geam.");
                cuda_backend::environment().increment_stream_id();
            }
            cuda_backend::environment().reset_stream_id();
            // Ordering guard for the round robin dispatch above.  The geam calls
            // were issued to streams owned by the environment, so wait on those
            // streams rather than on the whole device: with a single stream
            // every geam went to the caller's own stream, otherwise the loop
            // really did spread the batch over several of them.  (Previously an
            // unchecked, whole device cudaDeviceSynchronize.)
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
            // Issue the device-to-device copy on the caller's current stream
            // rather than the legacy default stream.  On the apply path this
            // primitive is invoked from the decomposition engine and the leaf /
            // branch merges; running it on the current stream keeps it correctly
            // ordered against the kernels around it when several compute streams
            // are active (a bare cudaMemcpy on the null stream would not be
            // ordered against a non-blocking stream).  With a single stream the
            // current stream simply is that stream, so ordering is unchanged.
            //
            // The copy reads src and overwrites dest on the device, so both
            // allocations have to be device resident afterwards; see
            // residency.cuh.  Both calls collapse to an atomic load while no
            // allocation in the run is host resident.
            //
            // src: read, n elements.  dest: written, n elements.
            const std::size_t nb = static_cast<std::size_t>(n) * sizeof(T);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, nb);
                auto *hdest = heterogeneous::host_write(dest, nb);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::copy(hsrc, n, hdest), "Host copy call failed.");
                return;
            }
            heterogeneous::device_read(src, nb);
            heterogeneous::device_write(dest, nb);
            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpyAsync(dest, src, n * sizeof(T), cudaMemcpyDeviceToDevice, hCuda()))), "Failed to copy memory buffer from one buffer to another.  cudaMemcpyAsync call failed.");
        }

        template <typename T>
        static inline void rank_3_strided_copy(const T *src, size_type n1, size_type n2, size_type n3, T *dest, size_type n4)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            // src: read, n1*n2*n3 elements.  dest: STRIDED write of the same
            // n1*n2*n3 elements spread over n1*n4*n3 - the (n4 - n2) rows it
            // skips per slice stay live, so it is acquired read-modify-write.
            const std::size_t sb = static_cast<std::size_t>(n1) * static_cast<std::size_t>(n2) * static_cast<std::size_t>(n3) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(n1) * static_cast<std::size_t>(n4) * static_cast<std::size_t>(n3) * sizeof(T);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_read_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::rank_3_strided_copy(hsrc, n1, n2, n3, hdest, n4), "Host rank_3_strided_copy call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_read_write(dest, db_);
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
            // src (the pad): read, n1*iadd*n3 elements (indexed (j*n1+i)*n3+k
            // with j < iadd, i < n1).  dest: STRIDED write of rows n2..n2+iadd
            // of each slice, spanning n1*n4*n3; everything else in that span
            // stays live, so read-modify-write.
            const std::size_t sb = static_cast<std::size_t>(n1) * static_cast<std::size_t>(iadd) * static_cast<std::size_t>(n3) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(n1) * static_cast<std::size_t>(n4) * static_cast<std::size_t>(n3) * sizeof(T);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_read_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::rank_3_strided_append(hsrc, n1, n2, n3, iadd, hdest, n4), "Host rank_3_strided_append call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_read_write(dest, db_);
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
            // Matches the blas backend's semantics: beta == 0 overwrites dest,
            // otherwise dest = beta*dest + src.  The previous implementation
            // launched addition_assign_array unconditionally (dest += src,
            // beta ignored), silently accumulating into stale destination
            // memory whenever dest was not already zero-filled.
            // src: read, n elements.  dest: written for beta == 0, read+write
            // (dest = beta*dest + src) otherwise; n elements either way.
            const std::size_t nb = static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hsrc = heterogeneous::host_read(src, nb);
                    auto *hdest = (beta == T(0) ? heterogeneous::host_write(dest, nb) : heterogeneous::host_read_write(dest, nb));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::assign(hsrc, n, hdest, heterogeneous::hval(beta)), "Host assign call failed.");
                    return;
                }
            }
            if (beta == T(0))
            {
                // copy() resolves the residency of both buffers itself
                CALL_AND_RETHROW(copy(src, n, dest));
            }
            else
            {
                if (beta != T(1))
                {
                    // scal() resolves dest's residency itself
                    CALL_AND_RETHROW(scal(static_cast<int_type>(n), beta, dest, 1));
                }
                heterogeneous::device_read(src, nb);
                heterogeneous::device_read_write(dest, nb);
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
            // src: read, n elements.  dest: read+write (dest += src), n elements.
            const std::size_t nb = static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hsrc = heterogeneous::host_read(src, nb);
                    auto *hdest = heterogeneous::host_read_write(dest, nb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::addition_assign(hsrc, n, hdest), "Host addition_assign call failed.");
                    return;
                }
            }
            heterogeneous::device_read(src, nb);
            heterogeneous::device_read_write(dest, nb);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::addition_assign_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }


        template <typename T>
        static inline void subtraction_assign(const T *src, size_type n, T *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            // src: read, n elements.  dest: read+write (dest -= src), n elements.
            const std::size_t nb = static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hsrc = heterogeneous::host_read(src, nb);
                    auto *hdest = heterogeneous::host_read_write(dest, nb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::subtraction_assign(hsrc, n, hdest), "Host subtraction_assign call failed.");
                    return;
                }
            }
            heterogeneous::device_read(src, nb);
            heterogeneous::device_read_write(dest, nb);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::subtraction_assign_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void copy_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend copy_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            // src: read, n reals.  dest: written, n complex.
            const std::size_t sb = static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(n) * sizeof(cuda::std::complex<T>);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::copy_real_to_complex(hsrc, n, hdest), "Host copy_real_to_complex call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_write(dest, db_);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::copy_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void addition_assign_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            // src: read, n reals.  dest: read+write (dest += src), n complex.
            const std::size_t sb = static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(n) * sizeof(cuda::std::complex<T>);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_read_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::addition_assign_real_to_complex(hsrc, n, hdest), "Host addition_assign_real_to_complex call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_read_write(dest, db_);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::addition_assign_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        // This used to launch the ADDITION kernel, so on the device it computed
        // dest += src rather than dest -= src.  It now launches the matching
        // subtraction kernel and so agrees with
        // backend_algebra<blas_backend>::subtraction_assign_real_to_complex,
        // which is the reference; the two sides can therefore be dispatched
        // interchangeably like every other entry point.
        template <typename T>
        static inline void subtraction_assign_real_to_complex(const T *src, size_type n, cuda::std::complex<T> *dest)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend addition_assign_real_to_complex operation failed.  The cuda environment has not yet been initialised.");
            // src: read, n reals.  dest: read+write (dest -= src), n complex.
            const std::size_t sb = static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(n) * sizeof(cuda::std::complex<T>);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_read_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::subtraction_assign_real_to_complex(hsrc, n, hdest), "Host subtraction_assign_real_to_complex call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_read_write(dest, db_);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::subtraction_assign_real_to_complex_array<<<dg, db, 0, hCuda()>>>(src, n, dest);
        }

        template <typename T>
        static inline void copy_matrix_subblock(size_type m1, size_type n1, const T *src, size_type lda, T *dest, size_type ldb)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend copy_matrix_subblock operation failed.  The cuda environment has not yet been initialised.");
            // lda/ldb are src's/dest's own row strides respectively (matching blas_algebra's
            // identical copy_matrix_subblock: dest[i*ldb+j] = src[i*lda+j]) - cudaMemcpy2D's own
            // parameter order is (dst, dpitch, src, spitch, ...), so dpitch must come from ldb and
            // spitch from lda, not the other way around (this was previously swapped, which only
            // produced a wrong result/cudaErrorInvalidValue for calls where lda != ldb).
            // Issue on the caller's current stream (see copy() above): this is an
            // apply-path device-to-device copy invoked from the decomposition
            // engine, and it must stay ordered against the surrounding kernels
            // once more than one compute stream is active.  A single stream makes
            // this identical to the previous blocking null-stream copy.
            //
            // This writes a STRIDED subblock, so the bytes it skips over stay
            // live; the destination is acquired for reading on the device first
            // (a strided write is never the prefix that lets acquire_write skip
            // that) so that they are not lost.  m1*ldb is the extent of dest the
            // subblock spans, not the number of bytes written.
            //
            // src: read, m1*lda elements.  dest: strided write of an m1 x n1
            // block over an m1*ldb span, so read-modify-write.
            const std::size_t sb = static_cast<std::size_t>(m1) * static_cast<std::size_t>(lda) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(m1) * static_cast<std::size_t>(ldb) * sizeof(T);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_read_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::copy_matrix_subblock(m1, n1, hsrc, lda, hdest, ldb), "Host copy_matrix_subblock call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_read_write(dest, db_);
            CALL_AND_HANDLE(cuda_safe_call((cudaMemcpy2DAsync(dest, ldb * sizeof(T), src, lda * sizeof(T), n1 * sizeof(T), m1, cudaMemcpyDeviceToDevice, hCuda()))), "Failed to copy memory buffer from one buffer to another.  cudaMemcpy2DAsync call failed.");
        }

        // function for filling a buffer with a value
        template <typename T>
        static inline void fill_n(T *dest, size_type n, const T &val)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend fill_n operation failed.  The cuda environment has not yet been initialised.");
            // dest: written, n elements.  There is no blas_backend::fill_n, so
            // the host analogue is std::fill_n over the mirror, which is what
            // the blas backend's callers use directly.
            const std::size_t nb = static_cast<std::size_t>(n) * sizeof(T);
            if (heterogeneous::choose(dest) == heterogeneous::side::host)
            {
                auto *hdest = heterogeneous::host_write(dest, nb);
                CALL_AND_HANDLE(std::fill_n(hdest, n, heterogeneous::hval(val)), "Host fill_n call failed.");
                return;
            }
            heterogeneous::device_write(dest, nb);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::fill_n<<<dg, db, 0, hCuda()>>>(dest, n, val);
        }

        template <typename T, typename Func, typename... Args>
        static inline void func_fill_1(T *res, size_type m, Func &&f, Args &&...args)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_1 operation failed.  The cuda environment has not yet been initialised.");
            // res: written, m elements.  DEVICE ONLY.
            //
            // f is a device callable (the call sites in determinant.cuh and
            // linear_solver.cu use __host__ __device__ lambdas, so f itself
            // could run on the host) but the argument pack it is applied to
            // carries RAW DEVICE POINTERS - the matrix buffer and the pivot
            // array in both of those call sites - which the dispatch layer has
            // no way to translate to host mirrors, since it does not know which
            // of the arguments are buffers or how long they are.  Running the
            // functor on the host would therefore dereference device memory.
            // The fill stays on the device and its inputs are made device
            // resident here.
            heterogeneous::device_write(res, static_cast<std::size_t>(m) * sizeof(T));
            heterogeneous::device_read_pointer_args(args...);
            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((m + nthreads - 1) / nthreads);
            dim3 db(nthreads);
            cuda_kernels::fill_func_1<<<dg, db, 0, hCuda()>>>(res, m, std::forward<Func>(f), std::forward<Args>(args)...);
        }

        template <typename T, typename Func, typename... Args>
        static inline void func_fill_2(T *res, size_type m, size_type n, Func &&f, Args &&...args)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend func_fill_2 operation failed.  The cuda environment has not yet been initialised.");
            // res: written, m*n elements.  DEVICE ONLY - see func_fill_1.
            heterogeneous::device_write(res, static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(T));
            heterogeneous::device_read_pointer_args(args...);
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
            // res: written, m*n*o elements.  DEVICE ONLY - see func_fill_1.
            heterogeneous::device_write(res, static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * static_cast<std::size_t>(o) * sizeof(T));
            heterogeneous::device_read_pointer_args(args...);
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
            // src: read, m*n elements.  dest: written, ALL m2*n2 elements - the
            // block is copied in and the surrounding padding is zeroed, by both
            // backends - so it is a full write of its window.
            const std::size_t sb = static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t db_ = static_cast<std::size_t>(m2) * static_cast<std::size_t>(n2) * sizeof(T);
            if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
            {
                // reads resolved before the write; see host_dispatch.cuh
                const auto *hsrc = heterogeneous::host_read(src, sb);
                auto *hdest = heterogeneous::host_write(dest, db_);
                CALL_AND_HANDLE(backend_algebra<blas_backend>::fill_matrix_block(hsrc, m, n, hdest, m2, n2), "Host fill_matrix_block call failed.");
                return;
            }
            heterogeneous::device_read(src, sb);
            heterogeneous::device_write(dest, db_);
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
                // src: read, prod(src_dims) elements.  dest: STRIDED write of
                // that many elements placed at `skip` inside a prod(dest_dims)
                // tensor, so read-modify-write over the whole destination.
                std::size_t sn = 1;
                std::size_t dn = 1;
                for (size_type k = 0; k < D; ++k)
                {
                    sn *= static_cast<std::size_t>(src_dims[k]);
                    dn *= static_cast<std::size_t>(dest_dims[k]);
                }
                if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hsrc = heterogeneous::host_read(src, sn * sizeof(T));
                    auto *hdest = heterogeneous::host_read_write(dest, dn * sizeof(T));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::set_tensor_block(hsrc, src_dims, hdest, dest_dims, skip), "Host set_tensor_block call failed.");
                    return;
                }
                heterogeneous::device_read(src, sn * sizeof(T));
                heterogeneous::device_read_write(dest, dn * sizeof(T));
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

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            // src_stride/src_dims/dest_stride/skip are small host-resident arrays (D <= a handful
            // of elements) which the kernel cannot dereference from host memory.  They used to be
            // staged through four cudaMalloc + blocking cudaMemcpy + cudaFree triples per call;
            // they are now copied into a plain stack-resident POD struct and handed to the kernel
            // BY VALUE, which lands them in constant parameter space with no device allocation,
            // no host-to-device transfer and no implicit stream synchronisation at all.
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

        //arbitrary-rank fallback for D beyond whatever compile-time dispatch the caller maintains -
        //src_dims/dest_dims/skip are ordinary host arrays of runtime length D (the strides derived
        //from them are computed here, on the host, then staged to device memory exactly as the
        //compile-time-D overload above does).  D must not exceed cuda_kernels::copy_tensor_subblock_nd's
        //MAX_D template parameter (32 by default), since the kernel keeps a per-thread coordinate
        //array of that fixed size on its local stack.
        template <typename T>
        static inline void set_tensor_block(const T* src, const size_type* src_dims, T* dest, const size_type* dest_dims, const size_type* skip, size_type D)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend fill_n operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::subblock_meta<>;
            ASSERT(D <= meta_type::max_rank, "cuda backend set_tensor_block call failed.  D exceeds the maximum rank supported by the copy_tensor_subblock_nd kernel.");

            {
                // extents exactly as for the compile-time-D overload above
                std::size_t sn = 1;
                std::size_t dn = 1;
                for (size_type k = 0; k < D; ++k)
                {
                    sn *= static_cast<std::size_t>(src_dims[k]);
                    dn *= static_cast<std::size_t>(dest_dims[k]);
                }
                if (heterogeneous::choose(dest, src) == heterogeneous::side::host)
                {
                    // reads resolved before the write; see host_dispatch.cuh
                    const auto *hsrc = heterogeneous::host_read(src, sn * sizeof(T));
                    auto *hdest = heterogeneous::host_read_write(dest, dn * sizeof(T));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::set_tensor_block(hsrc, src_dims, hdest, dest_dims, skip, D), "Host set_tensor_block call failed.");
                    return;
                }
                heterogeneous::device_read(src, sn * sizeof(T));
                heterogeneous::device_read_write(dest, dn * sizeof(T));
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

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((n + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            // metadata is passed by value in the kernel's parameter space - see the compile-time-D
            // overload above for why the previous device staging was removed.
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

        // GPU port of sop_ttn_contraction.hpp's add_block - see that file's own comment for the
        // meaning of lcoeff/coeff_index/Adims/dest_stride (the same dest_dims/offset generalisation
        // used there).  Adims/dest_stride are host-resident (built once per add_block call, small -
        // length nmodes()+1), staged to device memory exactly like set_tensor_block above.  Ai is a
        // device buffer of shape (Ai_rows, Ai_cols); Bv (dest) is the destination's own device
        // buffer, scatter-accumulated into atomically (see cuda_kernels::scatter_accumulate_block's
        // own comment for why this needs atomics rather than plain placement).
        template <typename T>
        static inline void scatter_accumulate_block(const T &lcoeff, size_type coeff_index, const T *Ai, size_type Ai_rows, size_type Ai_cols, T *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend scatter_accumulate_block operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::scatter_block_meta<>;
            size_type N = Adims.size() - 1;
            ASSERT(N <= meta_type::max_rank, "cuda backend scatter_accumulate_block call failed.  N exceeds the maximum rank supported by the scatter_accumulate_block kernel.");

            size_t nelem = Ai_rows * Ai_cols;

            {
                // Ai: read, Ai_rows*Ai_cols elements.  Bv: SCATTERED
                // accumulation (+=) into coeff_index + sum_d coord[d]*
                // dest_stride[d] + ah*dest_stride[N], so both read and written,
                // over a span running to the largest such index.
                std::size_t last = static_cast<std::size_t>(coeff_index);
                for (size_type d = 0; d < N; ++d)
                {
                    last += (Adims[d] > 0 ? Adims[d] - 1 : 0) * dest_stride[d];
                }
                last += (Ai_cols > 0 ? Ai_cols - 1 : 0) * dest_stride[N];
                const std::size_t bvb = (last + 1) * sizeof(T);
                const std::size_t aib = nelem * sizeof(T);
                if constexpr (heterogeneous::is_host_value<T>::value)
                {
                    if (heterogeneous::choose(Bv, Ai) == heterogeneous::side::host)
                    {
                        // reads resolved before the write; see host_dispatch.cuh
                        const auto *hAi = heterogeneous::host_read(Ai, aib);
                        auto *hBv = heterogeneous::host_read_write(Bv, bvb);
                        CALL_AND_HANDLE(backend_algebra<blas_backend>::scatter_accumulate_block(heterogeneous::hval(lcoeff), coeff_index, hAi, Ai_rows, Ai_cols, hBv, Adims, dest_stride), "Host scatter_accumulate_block call failed.");
                        return;
                    }
                }
                heterogeneous::device_read(Ai, aib);
                heterogeneous::device_read_write(Bv, bvb);
            }

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((nelem + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            // Adims/dest_stride go to the kernel by value in its constant parameter space rather
            // than through a per-call cudaMalloc + blocking cudaMemcpy + cudaFree pair.
            meta_type meta{};
            meta.N = N;
            for (size_type k = 0; k < N; ++k)
            {
                meta.Adims[k] = Adims[k];
            }
            for (size_type k = 0; k < N + 1; ++k)
            {
                meta.dest_stride[k] = dest_stride[k];
            }

            cuda_kernels::scatter_accumulate_block<<<dg, db, 0, hCuda()>>>(Ai, Ai_rows, Ai_cols, meta, lcoeff, coeff_index, Bv);
        }

        // GPU port of sop_ttn_contraction.hpp's add_dense_block - see that function and
        // cuda_kernels::scatter_accumulate_dense_block for the index algebra.  `w` is the node's
        // dense coefficient block (device-resident, nrows x dw) and base0 is the term's own
        // placement offset, precomputed on the host exactly as the blas path does.  The whole
        // dense section goes in one launch: issuing one scatter_accumulate_block per (row, column)
        // pair instead would cost nrows*dw launches.
        template <typename T>
        static inline void scatter_accumulate_dense_block(const T &rcoeff, size_type base0, const T *Ai, size_type Ai_rows, size_type Ai_cols, const T *w, size_type nrows, size_type dw, T *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dense_dims, const std::vector<size_type> &dest_stride)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend scatter_accumulate_dense_block operation failed.  The cuda environment has not yet been initialised.");
            using meta_type = cuda_kernels::scatter_dense_block_meta<>;
            size_type N = Adims.size() - 1;
            ASSERT(N <= meta_type::max_rank, "cuda backend scatter_accumulate_dense_block call failed.  N exceeds the maximum rank supported by the kernel.");
            ASSERT(dense_dims.size() == N, "cuda backend scatter_accumulate_dense_block call failed.  The dense block's child dimensions do not match the node's number of children.");

            size_t nelem = nrows * dw * Ai_rows * Ai_cols;
            if (nelem == 0)
            {
                return;
            }

            {
                // Ai: read, Ai_rows*Ai_cols elements.  w (the dense
                // coefficients): read, nrows*dw elements.  Bv: SCATTERED
                // accumulation into base0 + cbase(flat) + adoff(ad) + o*Ai_cols
                // + ah, so read and written, spanning up to the largest such
                // index.
                std::size_t last = static_cast<std::size_t>(base0);
                for (size_type d = 0; d < N; ++d)
                {
                    last += (dense_dims[d] > 0 ? dense_dims[d] - 1 : 0) * Adims[d] * dest_stride[d];
                    last += (Adims[d] > 0 ? Adims[d] - 1 : 0) * dest_stride[d];
                }
                last += (dw - 1) * Ai_cols + (Ai_cols - 1);
                const std::size_t bvb = (last + 1) * sizeof(T);
                const std::size_t aib = static_cast<std::size_t>(Ai_rows) * static_cast<std::size_t>(Ai_cols) * sizeof(T);
                const std::size_t wb = static_cast<std::size_t>(nrows) * static_cast<std::size_t>(dw) * sizeof(T);
                if constexpr (heterogeneous::is_host_value<T>::value)
                {
                    if (heterogeneous::choose(Bv, Ai, w) == heterogeneous::side::host)
                    {
                        // reads resolved before the write; see host_dispatch.cuh
                        const auto *hAi = heterogeneous::host_read(Ai, aib);
                        const auto *hw = heterogeneous::host_read(w, wb);
                        auto *hBv = heterogeneous::host_read_write(Bv, bvb);
                        CALL_AND_HANDLE(backend_algebra<blas_backend>::scatter_accumulate_dense_block(heterogeneous::hval(rcoeff), base0, hAi, Ai_rows, Ai_cols, hw, nrows, dw, hBv, Adims, dense_dims, dest_stride), "Host scatter_accumulate_dense_block call failed.");
                        return;
                    }
                }
                heterogeneous::device_read(Ai, aib);
                heterogeneous::device_read(w, wb);
                heterogeneous::device_read_write(Bv, bvb);
            }

            size_type nthreads = cuda_backend::environment().maximum_dimensions_threads_per_block()[0];
            dim3 dg((nelem + nthreads - 1) / nthreads);
            dim3 db(nthreads);

            // Adims/dense_dims/dest_stride go to the kernel by value in its constant parameter
            // space rather than through three per-call cudaMalloc + blocking cudaMemcpy + cudaFree
            // triples.
            meta_type meta{};
            meta.N = N;
            for (size_type k = 0; k < N; ++k)
            {
                meta.Adims[k] = Adims[k];
                meta.dense_dims[k] = dense_dims[k];
            }
            for (size_type k = 0; k < N + 1; ++k)
            {
                meta.dest_stride[k] = dest_stride[k];
            }

            cuda_kernels::scatter_accumulate_dense_block<<<dg, db, 0, hCuda()>>>(Ai, Ai_rows, Ai_cols, w, nrows, dw, meta, rcoeff, base0, Bv);
        }

        template <typename T, typename U>
        static inline void transfer_coo_tuple_to_csr(const std::vector<std::tuple<index_type, index_type, T>> &coo, U *vals, index_type *colinds)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend transfer_coo_tuple_to_csr operation failed.  The cuda environment has not yet been initialised.");
            // vals: written, coo.size() values.  colinds: written, coo.size()
            // indices.  Both are filled from the host side tuple vector, so the
            // host path is simply the blas entry point applied to the mirrors -
            // no staging buffer and no transfer at all.
            using host_value = remove_cvref_t<heterogeneous::host_type<U>>;
            if constexpr (std::is_same<host_value, T>::value && std::is_same<index_type, typename traits<blas_backend>::index_type>::value)
            {
                const std::size_t vb = coo.size() * sizeof(U);
                const std::size_t cb = coo.size() * sizeof(index_type);
                if (heterogeneous::choose(vals, colinds) == heterogeneous::side::host)
                {
                    auto *hvals = heterogeneous::host_write(vals, vb);
                    auto *hcolinds = heterogeneous::host_write(colinds, cb);
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::transfer_coo_tuple_to_csr(coo, hvals, hcolinds), "Host transfer_coo_tuple_to_csr call failed.");
                    return;
                }
            }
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

            // and now we copy the results.  vals and colinds are the device side
            // buffers being FILLED, so the host staging arrays are the sources
            // and the device buffers the destinations; the two transfers used
            // to name their arguments the other way round, which under
            // cudaMemcpyHostToDevice copied the (uninitialised) device buffers
            // over the staging arrays and left the csr matrix holding whatever
            // the allocator had handed out.  Fixed here, with the destinations
            // declared to the registry as device side writes, so that the
            // operation can also run on the host (below) and agree.
            CALL_AND_HANDLE(residency::registry::acquire_write(vals, n * sizeof(U), residency::side::device), "Failed to resolve the residency of a csr value buffer.");
            CALL_AND_HANDLE(residency::registry::acquire_write(colinds, n * sizeof(index_type), residency::side::device), "Failed to resolve the residency of a csr column index buffer.");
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
            // A: read+write (overwritten with the eigenvectors), lda*n
            // elements.  W: written, n reals.  work: device scratch, lwork
            // elements, read+written.  devinfo: written, one int.
            //
            // The host path does not reuse `work`: its length came from a
            // cuSOLVER buffer size query and means nothing to LAPACK, which is
            // asked for its own optimal length instead (see
            // heterogeneous::lapack::heev).  `work` is therefore left untouched -
            // scratch whose contents nothing reads across the call - and
            // devinfo's mirror is set to zero, since the blas heev reports a
            // failure by raising rather than through info.
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t wb = static_cast<std::size_t>(n) * sizeof(typename get_real_type<T>::type);
            const std::size_t kb = static_cast<std::size_t>(lwork) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(A, W, devinfo) == heterogeneous::side::host)
                {
                    auto *hA = heterogeneous::host_read_write(A, ab);
                    auto *hW = heterogeneous::host_write(W, wb);
                    int *hinfo = heterogeneous::host_write(devinfo, sizeof(int));
                    CALL_AND_HANDLE(heterogeneous::lapack::heev((jobz == eig_mode::vectors ? 'V' : 'N'), (uplo == fill_mode::upper ? 'U' : 'L'), n, hA, lda, hW), "Host heev call failed.");
                    hinfo[0] = 0;
                    return;
                }
            }
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_write(W, wb);
            heterogeneous::device_read_write(work, kb);
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("heev         n=%lld", (long long)n));
                CALL_AND_HANDLE(cusolver::heev(hCusolver(), map_eig_mode(jobz), map_fill(uplo), n, A, lda, W, work, lwork, devinfo), "cuda backend heev call failed.  Error when calling heev.");
            }
        }
        // A size query: it reads no data on either side and so needs no
        // residency resolution.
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
            // A: read+write (overwritten by its LU factors), lda*n elements.
            // ipiv: written, min(m,n) ints (1 based on both sides).  work:
            // device scratch, whose length is a cuSOLVER answer and which
            // LAPACK does not use, so the host path leaves it alone.  devinfo:
            // written, one int, zeroed on the host path because the blas getrf
            // raises rather than reporting through info.
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t pb = static_cast<std::size_t>(m < n ? m : n) * sizeof(int);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(A, ipiv, devinfo) == heterogeneous::side::host)
                {
                    auto *hA = heterogeneous::host_read_write(A, ab);
                    int *hipiv = heterogeneous::host_write(ipiv, pb);
                    int *hinfo = heterogeneous::host_write(devinfo, sizeof(int));
                    CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(m, n, hA, lda, hipiv), "Host getrf call failed.");
                    hinfo[0] = 0;
                    return;
                }
            }
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_write(ipiv, pb);
            // scratch of unknown length; the write covers the allocation from
            // its base, which is all acquire_write needs to know
            heterogeneous::device_write(work, 0);
            heterogeneous::device_write(devinfo, sizeof(int));
            CALL_AND_HANDLE(cusolver::getrf(hCusolver(), m, n, A, lda, work, ipiv, devinfo), "cuda backend getrf call failed.  Error when calling getrf.");
        }

        // A size query: it reads no data on either side and so needs no
        // residency resolution.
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
            // A: read+write (destroyed by the factorisation), lda*n elements.
            // S: written, min(m,n) reals.  U: written, at most ldu*m elements.
            // VT: written, at most ldvt*n.  work / rwork: scratch, written.
            // devinfo: written, one int.
            //
            // U is referenced only when jobu != 'N', and VT only when
            // jobv != 'N'; under 'N' neither backend touches the corresponding
            // pointer at all.  Several call sites exploit that by passing a
            // HOST STACK ADDRESS for the unused output (see
            // singular_value_decomposition_cuda.cuh's values-only path, which
            // passes &VT and &U with jobu == jobv == 'N').  Such a pointer
            // belongs to no registered allocation, so leaving it in the term
            // set would have heterogeneous::choose veto the dispatch for an term
            // the call never reads or writes.  It is therefore excluded from
            // both the choice and the acquires, and a local stands in for it in
            // the LAPACK call.  Anything other than 'N' stays conservative: an
            // unregistered U or VT that really is an output still pins the call
            // to the device.
            //
            // As for heev, the host path sizes its own LAPACK workspace rather
            // than reusing cuSOLVER's.
            const bool uses_u = (jobu != 'N');
            const bool uses_vt = (jobv != 'N');
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t sb = static_cast<std::size_t>(m < n ? m : n) * sizeof(typename get_real_type<T>::type);
            const std::size_t ub = static_cast<std::size_t>(ldu) * static_cast<std::size_t>(m) * sizeof(T);
            const std::size_t vb = static_cast<std::size_t>(ldvt) * static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                const void *terms[5];
                std::size_t nops = 0;
                terms[nops++] = static_cast<const void *>(A);
                terms[nops++] = static_cast<const void *>(S);
                if (uses_u)
                {
                    terms[nops++] = static_cast<const void *>(U);
                }
                if (uses_vt)
                {
                    terms[nops++] = static_cast<const void *>(VT);
                }
                terms[nops++] = static_cast<const void *>(devinfo);

                if (heterogeneous::choose_list(terms, nops) == heterogeneous::side::host)
                {
                    using host_value = remove_cvref_t<heterogeneous::host_type<T>>;
                    host_value u_unused{};
                    host_value vt_unused{};
                    // every term whose contents matter first, then the pure
                    // writes; read-modify-write for U / VT because the job
                    // codes decide how much of them is written
                    auto *hA = heterogeneous::host_read_write(A, ab);
                    host_value *hU = (uses_u ? heterogeneous::host_read_write(U, ub) : &u_unused);
                    host_value *hVT = (uses_vt ? heterogeneous::host_read_write(VT, vb) : &vt_unused);
                    auto *hS = heterogeneous::host_write(S, sb);
                    int *hinfo = heterogeneous::host_write(devinfo, sizeof(int));
                    CALL_AND_HANDLE(heterogeneous::lapack::gesvd(jobu, jobv, m, n, hA, lda, hS, hU, ldu, hVT, ldvt), "Host gesvd call failed.");
                    hinfo[0] = 0;
                    return;
                }
            }
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_write(S, sb);
            if (uses_u)
            {
                heterogeneous::device_read_write(U, ub);
            }
            if (uses_vt)
            {
                heterogeneous::device_read_write(VT, vb);
            }
            heterogeneous::device_write(work, 0);
            heterogeneous::device_write(rwork, 0);
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("gesvd        m=%lld n=%lld", (long long)m, (long long)n));
                CALL_AND_HANDLE(cusolver::gesvd(hCusolver(), jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, devinfo), "cuda backend gesvd call failed.  Error when calling gesvd.");
            }
        }

        // A size query: it reads no data on either side and so needs no
        // residency resolution.
        template <typename T>
        struct gesvd_buffersize
        {
            static inline void eval(int_type m, int_type n, int &lwork)
            {
                ASSERT(cuda_backend::environment().is_initialised(), "cuda backend heev call failed.  The cuda environment has not yet been initialised.");
                CALL_AND_HANDLE(cusolver::gesvd_params<T>::buffersize(hCusolver(), m, n, lwork), "cuda backend gesvd_buffersize call failed.  Error when calling determining the workspace buffer size.");
            }
        };

        // A size query: cusolver's gesvdj_bufferSize inspects only the shapes,
        // not the contents, so like the other buffer size queries this needs no
        // residency resolution.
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
            // A: read+write (destroyed).  S: written, min(m,n) reals.  U:
            // written, at most ldu*m.  VT: written, at most ldvt*n.  work:
            // device scratch.  devinfo: written, one int.
            //
            // cusolverDn's Jacobi SVD returns V, where LAPACK's gesvd returns
            // V^H, so the host path has to conjugate transpose the factor that
            // heterogeneous::lapack::gesvd produces before it lands in this routine's
            // VT (really V) buffer.  econ selects the thin (jobu/jobvt = 'S')
            // or full ('A') factorisation; jobz == no_vectors asks for the
            // singular values alone.  The gesvdj tolerance / sweep limit in
            // `params` has no analogue on the host path, which is exact to
            // machine precision and so at least as accurate.
            const int_type kmn = (m < n ? m : n);
            const int_type kv = (econ != 0 ? kmn : n);
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t sb = static_cast<std::size_t>(kmn) * sizeof(typename get_real_type<T>::type);
            const std::size_t ub = static_cast<std::size_t>(ldu) * static_cast<std::size_t>(m) * sizeof(T);
            const std::size_t vb = static_cast<std::size_t>(ldvt) * static_cast<std::size_t>(n) * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                const bool want_vectors = (jobz == eig_mode::vectors);
                if (heterogeneous::choose(A, S, U, VT, devinfo) == heterogeneous::side::host)
                {
                    using host_value = remove_cvref_t<heterogeneous::host_type<T>>;
                    ASSERT(econ == 0 || econ == 1, "cuda backend gesvdj host dispatch failed.  Only econ 0 and 1 are implemented.");

                    // reads resolved before the writes; see host_dispatch.cuh
                    auto *hA = heterogeneous::host_read_write(A, ab);
                    auto *hU = heterogeneous::host_read_write(U, ub);
                    auto *hV = heterogeneous::host_read_write(VT, vb);
                    auto *hS = heterogeneous::host_write(S, sb);
                    int *hinfo = heterogeneous::host_write(devinfo, sizeof(int));

                    if (!want_vectors)
                    {
                        host_value u_unused{};
                        host_value vt_unused{};
                        CALL_AND_HANDLE(heterogeneous::lapack::gesvd('N', 'N', m, n, hA, lda, hS, &u_unused, 1, &vt_unused, 1), "Host gesvdj call failed.");
                    }
                    else
                    {
                        const char job = (econ != 0 ? 'S' : 'A');
                        // LAPACK writes V^H as a kv x n column major block; the
                        // caller's buffer wants V, an n x kv block of leading
                        // dimension ldvt, so it is staged and transposed
                        std::vector<host_value> vt_tmp(static_cast<std::size_t>(kv) * static_cast<std::size_t>(n));
                        CALL_AND_HANDLE(heterogeneous::lapack::gesvd(job, job, m, n, hA, lda, hS, hU, ldu, vt_tmp.data(), kv), "Host gesvdj call failed.");
                        for (int_type j = 0; j < kv; ++j)
                        {
                            for (int_type i = 0; i < n; ++i)
                            {
                                hV[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldvt)] = heterogeneous::conj_value(vt_tmp[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(kv)]);
                            }
                        }
                    }
                    hinfo[0] = 0;
                    return;
                }
            }
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_write(S, sb);
            heterogeneous::device_read_write(U, ub);
            heterogeneous::device_read_write(VT, vb);
            heterogeneous::device_write(work, static_cast<std::size_t>(lwork) * sizeof(T));
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("gesvdj       m=%lld n=%lld", (long long)m, (long long)n));
                CALL_AND_HANDLE(cusolver::gesvdj(hCusolver(), map_eig_mode(jobz), econ, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, devinfo, static_cast<gesvdjInfo_t>(params)), "cuda backend gesvd call failed.  Error when calling gesvd.");
            }
        }

        ///////////////////////////////////////////////////////////////////////
        //  Householder QR pieces for the QR-first tall skinny SVD (unit      //
        //  G-svd, singular_value_decomposition_cuda.cuh).  Column major,     //
        //  cusolver semantics.                                               //
        //                                                                    //
        //  These are DEVICE ONLY entry points: the composite that calls them //
        //  has already resolved the residency of its terms with the same  //
        //  term list gesvd uses and takes the gesvd (host LAPACK) route   //
        //  when that answer is the host, so a host mirror is never asked to  //
        //  run a geqrf.  The acquires below page a host resident term in  //
        //  should one ever arrive here, which is correct, just not the fast  //
        //  path.                                                             //
        ///////////////////////////////////////////////////////////////////////
        template <typename T>
        static inline void geqrf(const int_type m, const int_type n, T *A, const int_type lda, T *tau, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend geqrf call failed.  The cuda environment has not yet been initialised.");
            // A: read+write, lda*n.  tau: written, min(m,n).  work: scratch.  devinfo: one int.
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t tb = static_cast<std::size_t>(m < n ? m : n) * sizeof(T);
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_write(tau, tb);
            heterogeneous::device_write(work, 0);
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("geqrf        m=%lld n=%lld", (long long)m, (long long)n));
                CALL_AND_HANDLE(cusolver::geqrf(hCusolver(), m, n, A, lda, tau, work, lwork, devinfo), "cuda backend geqrf call failed.");
            }
        }

        // A size query: reads no data on either side, no residency resolution.
        template <typename T>
        static inline void geqrf_buffersize(const int_type m, const int_type n, T *A, const int_type lda, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend geqrf_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::geqrf_buffersize(hCusolver(), m, n, A, lda, &lwork), "cuda backend geqrf_buffersize call failed.");
        }

        // explicit thin Q (m x n, k reflectors) in place over the geqrf output
        template <typename T>
        static inline void orgqr(const int_type m, const int_type n, const int_type k, T *A, const int_type lda, const T *tau, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend orgqr call failed.  The cuda environment has not yet been initialised.");
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(n) * sizeof(T);
            const std::size_t tb = static_cast<std::size_t>(k) * sizeof(T);
            heterogeneous::device_read_write(A, ab);
            heterogeneous::device_read(tau, tb);
            heterogeneous::device_write(work, 0);
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("orgqr        m=%lld n=%lld", (long long)m, (long long)n));
                CALL_AND_HANDLE(cusolver::orgqr(hCusolver(), m, n, k, A, lda, tau, work, lwork, devinfo), "cuda backend orgqr call failed.");
            }
        }

        template <typename T>
        static inline void orgqr_buffersize(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend orgqr_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::orgqr_buffersize(hCusolver(), m, n, k, A, lda, tau, &lwork), "cuda backend orgqr_buffersize call failed.");
        }

        // C (m x n) <- Q C with Q the m x m product of the k reflectors held in A (lda x k)
        template <typename T>
        static inline void ormqr_left(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, T *C, const int_type ldc, T *work, const int_type lwork, int *devinfo)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend ormqr call failed.  The cuda environment has not yet been initialised.");
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(k) * sizeof(T);
            const std::size_t tb = static_cast<std::size_t>(k) * sizeof(T);
            const std::size_t cb = static_cast<std::size_t>(ldc) * static_cast<std::size_t>(n) * sizeof(T);
            heterogeneous::device_read(A, ab);
            heterogeneous::device_read(tau, tb);
            heterogeneous::device_read_write(C, cb);
            heterogeneous::device_write(work, 0);
            heterogeneous::device_write(devinfo, sizeof(int));
            {
                ct_prof_scope _ctp(ct_prof_fmt("ormqr        m=%lld n=%lld k=%lld", (long long)m, (long long)n, (long long)k));
                CALL_AND_HANDLE(cusolver::ormqr(hCusolver(), CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, k, A, lda, tau, C, ldc, work, lwork, devinfo), "cuda backend ormqr call failed.");
            }
        }

        template <typename T>
        static inline void ormqr_left_buffersize(const int_type m, const int_type n, const int_type k, const T *A, const int_type lda, const T *tau, const T *C, const int_type ldc, int &lwork)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend ormqr_buffersize call failed.  The cuda environment has not yet been initialised.");
            CALL_AND_HANDLE(cusolver::ormqr_buffersize(hCusolver(), CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, k, A, lda, tau, C, ldc, &lwork), "cuda backend ormqr_buffersize call failed.");
        }

        // zero the strictly lower triangle of the leading n x n block of a column major
        // matrix of leading dimension ldr (device resident)
        template <typename T>
        static inline void zero_strict_lower_col_major(const size_type n, T *R, const size_type ldr)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend zero_strict_lower_col_major call failed.  The cuda environment has not yet been initialised.");
            if (n < 2)
            {
                return;
            }
            heterogeneous::device_read_write(R, static_cast<std::size_t>(ldr) * static_cast<std::size_t>(n) * sizeof(T));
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
            // in: read, strideA[0]*dimsA[0] elements (the tensor's own span).
            // out: written, the same number of elements, permuted - the
            // permutation covers every element of the result, so it is a full
            // write of its window.
            {
                const std::size_t nel = (dimsA.size() == 0 ? 0 : static_cast<std::size_t>(_strideA[0]) * static_cast<std::size_t>(dimsA[0]));
                const std::size_t nb = nel * sizeof(T);
                if constexpr (heterogeneous::is_host_value<T>::value)
                {
                    if (heterogeneous::choose(out, in) == heterogeneous::side::host)
                    {
                        // reads resolved before the write; see host_dispatch.cuh
                        const auto *hin = heterogeneous::host_read(in, nb);
                        auto *hout = heterogeneous::host_write(out, nb);
                        CALL_AND_HANDLE(backend_algebra<blas_backend>::tensor_transpose(hin, dimsA, _strideA, hout, dimsB, _strideB, inds), "Host tensor_transpose call failed.");
                        return;
                    }
                }
                heterogeneous::device_read(in, nb);
                heterogeneous::device_write(out, nb);
            }
            ct_prof_scope _ctp(ct_prof_fmt("tens_transp  nel=%lld rank=%lld", (long long)(dimsA.size() == 0 ? 0 : (long long)_strideA[0] * (long long)dimsA[0]), (long long)dimsA.size()));
            CALL_AND_HANDLE(cutensor::transpose<T>(hCutensor(), hCuda(), in, extentA, strideA, out, extentB, strideB, inds), "Failed to compute tensor transpose.")
        }

        ///////////////////////////////////////////////////////////////////////////////////
        //  tensordot (unit D3): one cutensorContract over the ORIGINAL terms.        //
        ///////////////////////////////////////////////////////////////////////////////////
        //  The blas backend evaluates a tensordot as "permute whichever terms cannot
        //  be used as they lie, then a single GEMM".  cuTENSOR needs neither half of
        //  that: the mode labels themselves say which index of A pairs with which index
        //  of B and in what order the result's indices come out, so the contraction runs
        //  straight off the terms' own buffers with no materialised permutation and
        //  no permutation buffer to allocate.  Conjugation is likewise an term
        //  attribute (CUTENSOR_OP_CONJ) rather than an extra pass, so the conjugation
        //  workspace the GEMM route needs does not exist here either.
        //
        //  alpha and beta are cuTENSOR's own, so an accumulation (res += / res -=) and a
        //  scalar prefactor are folded into the same single call rather than costing a
        //  temporary and a second pass.
        //
        //  Everything below is a pure function of the shapes: the plan (and every
        //  descriptor it owns) comes from the cuda_environment's cache, so a contraction
        //  that is repeated - which, in a sweep, every contraction is - builds nothing.
        ///////////////////////////////////////////////////////////////////////////////////
    private:
        // The elementwise operator id an term enters the contraction under.  A
        // conjugation of a REAL term is a no-op that cuTENSOR need not be told about,
        // and telling it would only split the plan cache in two.
        template <typename T>
        static inline int tensordot_unary(bool conj)
        {
            return (conj && is_cuda_complex<T>::value) ? 1 : 0;
        }

        static inline std::size_t tensordot_nelements(const std::vector<int64_t> &ext)
        {
            std::size_t n = 1;
            for (const auto &e : ext)
            {
                n *= static_cast<std::size_t>(e);
            }
            return n;
        }

    private:
        ///////////////////////////////////////////////////////////////////////////////////
        //  PROBE: per-descriptor timing of every cutensorContract this process issues.   //
        //                                                                               //
        //  PYTTN_CT_PROFILE=1 brackets each contraction with a stream synchronisation    //
        //  and accumulates the elapsed time against the shape triple, then prints the    //
        //  table at exit.  The synchronisation serialises the sweep, so wall clock       //
        //  numbers taken under it are not comparable with an unprofiled run - the point  //
        //  is the ATTRIBUTION, not the total.                                            //
        ///////////////////////////////////////////////////////////////////////////////////
        struct ct_prof_row
        {
            std::size_t count = 0;
            double ns = 0.0;
            double worst = 0.0;
        };

        // deliberately leaked: an atexit handler registered BEFORE these were first
        // touched would otherwise run after their destructors and read freed keys
        static std::map<std::string, ct_prof_row> &ct_prof_table()
        {
            static std::map<std::string, ct_prof_row> *t = new std::map<std::string, ct_prof_row>();
            return *t;
        }

        static std::mutex &ct_prof_mutex()
        {
            static std::mutex *m = new std::mutex();
            return *m;
        }

        static void ct_prof_dump()
        {
            std::lock_guard<std::mutex> lock(ct_prof_mutex());
            std::vector<std::pair<std::string, ct_prof_row>> rows(ct_prof_table().begin(), ct_prof_table().end());
            std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.second.ns > b.second.ns; });
            double total = 0.0;
            std::size_t ncalls = 0;
            for (const auto &r : rows)
            {
                total += r.second.ns;
                ncalls += r.second.count;
            }
            std::fprintf(stderr, "CTPROF total %.6f s over %zu contractions in %zu shapes\n", total * 1e-9, ncalls, rows.size());
            for (const auto &r : rows)
            {
                std::fprintf(stderr, "CTPROF %10.6f s  %8zu calls  %10.4f ms/call  %10.4f ms max  %5.1f%%  %s\n",
                             r.second.ns * 1e-9, r.second.count, r.second.ns * 1e-6 / static_cast<double>(r.second.count),
                             r.second.worst * 1e-6, (total > 0 ? 100.0 * r.second.ns / total : 0.0), r.first.c_str());
            }
            std::fflush(stderr);
        }

        // PROBE kill switch: PYTTN_NO_DOT_DISPATCH=1 restores the pre-fix behaviour
        // (the 1 x 1 gemm), so the same binary measures both sides of the change.
        static bool gemm_inner_product_disabled()
        {
            static const bool off = []() {
                const char *e = std::getenv("PYTTN_NO_DOT_DISPATCH");
                return (e != nullptr && e[0] != '\0' && e[0] != '0');
            }();
            return off;
        }

        // PROBE kill switch for the degenerate-extent strided batch folds (unit G-dot2).
        // PYTTN_NO_BATCH_FOLD=1 restores the batched call while LEAVING the G-dot 1 x 1
        // gemv dispatch in place, which is what isolates this unit's effect from that
        // one's; PYTTN_NO_DOT_DISPATCH=1 turns off both, as it did before.
        static bool batch_fold_disabled()
        {
            static const bool off = []() {
                const char *e = std::getenv("PYTTN_NO_BATCH_FOLD");
                return (e != nullptr && e[0] != '\0' && e[0] != '0');
            }();
            return off || gemm_inner_product_disabled();
        }

        static bool ct_prof_enabled()
        {
            static const bool on = []() {
                const char *e = std::getenv("PYTTN_CT_PROFILE");
                const bool v = (e != nullptr && e[0] != '\0' && e[0] != '0');
                if (v)
                {
                    std::atexit(&backend_algebra<cuda_backend>::ct_prof_dump);
                }
                return v;
            }();
            return on;
        }

    public:
        // PROBE: a scope that attributes the device time between its construction and
        // its destruction to `key`.  It synchronises at both ends, so it serialises the
        // stream - attribution, not throughput.
        struct ct_prof_scope
        {
            std::string key;
            std::chrono::steady_clock::time_point t0;
            bool on;
            explicit ct_prof_scope(std::string k) : key(std::move(k)), on(ct_prof_enabled())
            {
                if (on)
                {
                    cudaStreamSynchronize(hCuda());
                    t0 = std::chrono::steady_clock::now();
                }
            }
            ~ct_prof_scope()
            {
                if (on)
                {
                    cudaStreamSynchronize(hCuda());
                    ct_prof_record(key, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
                }
            }
        };

        static std::string ct_prof_fmt(const char *fmt, ...)
        {
            // the key is only ever read when profiling is on, and this is called on
            // every device entry point, so building it is short circuited when it is off
            if (!ct_prof_enabled())
            {
                return std::string();
            }
            char buf[256];
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(buf, sizeof(buf), fmt, ap);
            va_end(ap);
            return std::string(buf);
        }

    private:
        static void ct_prof_append(std::string &s, const std::vector<int64_t> &v)
        {
            s += '[';
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                if (i != 0)
                {
                    s += ',';
                }
                s += std::to_string(v[i]);
            }
            s += ']';
        }

        static void ct_prof_append(std::string &s, const std::vector<int32_t> &v)
        {
            s += '[';
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                if (i != 0)
                {
                    s += ',';
                }
                s += std::to_string(v[i]);
            }
            s += ']';
        }

        static std::string ct_prof_key(const std::vector<int64_t> &extA, const std::vector<int32_t> &modeA, bool conjA,
                                       const std::vector<int64_t> &extB, const std::vector<int32_t> &modeB, bool conjB,
                                       const std::vector<int64_t> &extC, const std::vector<int32_t> &modeC,
                                       std::size_t ws, unsigned alignA, unsigned alignB, unsigned alignC)
        {
            std::string s = "A";
            ct_prof_append(s, extA);
            ct_prof_append(s, modeA);
            s += conjA ? "C" : "-";
            s += " B";
            ct_prof_append(s, extB);
            ct_prof_append(s, modeB);
            s += conjB ? "C" : "-";
            s += " C";
            ct_prof_append(s, extC);
            ct_prof_append(s, modeC);
            s += " ws=" + std::to_string(ws);
            s += " al=" + std::to_string(alignA) + "/" + std::to_string(alignB) + "/" + std::to_string(alignC);
            return s;
        }

        static void ct_prof_record(const std::string &key, double ns)
        {
            std::lock_guard<std::mutex> lock(ct_prof_mutex());
            auto &row = ct_prof_table()[key];
            ++row.count;
            row.ns += ns;
            if (ns > row.worst)
            {
                row.worst = ns;
            }
        }

    public:
        /**
         * @brief The workspace, in bytes, that the cached plan for this contraction needs.
         *
         * Answered without touching any data, so a call site can size and bind a
         * workspace before the contraction is ever evaluated.  C may be null - it is only
         * consulted for its alignment, and a null pointer reports the 256 byte alignment
         * of a base allocation, which is what a destination that is a whole tensor has.
         *
         * @return The plan's required workspace in bytes, or 0 if the cuda environment is
         *     not initialised (in which case there is nothing to size for yet).
         */
        template <typename T>
        static inline std::size_t tensordot_workspace(
            const T *A, const std::vector<int64_t> &extA, const std::vector<int64_t> &strA, const std::vector<int32_t> &modeA, bool conjA,
            const T *B, const std::vector<int64_t> &extB, const std::vector<int64_t> &strB, const std::vector<int32_t> &modeB, bool conjB,
            const T *C, const std::vector<int64_t> &extC, const std::vector<int64_t> &strC, const std::vector<int32_t> &modeC)
        {
            if (!cuda_backend::environment().is_initialised())
            {
                return 0;
            }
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

        /**
         * @brief D = alpha op(A) op(B) + beta C, in one cutensorContract.
         *
         * C and D are the same buffer, as they are for every accumulation this library
         * performs; beta == 0 overwrites it (and, as with a gemm, does not read it).
         *
         * @param bound_ws A workspace the caller has already bound, or null.  It is used
         *     when it is at least as large as the plan asks for; otherwise an owning
         *     device scratch buffer is allocated through the ordinary device allocator -
         *     never a raw cudaMalloc, so the allocation is registered with the residency
         *     registry like every other device buffer - and released before returning.
         * @return true when the contraction ran on the device.  false means the terms
         *     are currently host resident and the caller must run its own host route; no
         *     device work has been issued and nothing has been transferred.
         */
        template <typename T>
        static inline bool tensordot_contract(
            const T *A, const std::vector<int64_t> &extA, const std::vector<int64_t> &strA, const std::vector<int32_t> &modeA, bool conjA,
            const T *B, const std::vector<int64_t> &extB, const std::vector<int64_t> &strB, const std::vector<int32_t> &modeB, bool conjB,
            T *C, const std::vector<int64_t> &extC, const std::vector<int64_t> &strC, const std::vector<int32_t> &modeC,
            const T &alpha, const T &beta,
            void *bound_ws, std::size_t bound_ws_bytes)
        {
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend tensordot call failed.  The cuda environment has not yet been initialised.");

            // A, B: read in full.  C: read as well as written whenever beta is non zero,
            // a pure write of the whole result otherwise.
            const std::size_t nba = tensordot_nelements(extA) * sizeof(T);
            const std::size_t nbb = tensordot_nelements(extB) * sizeof(T);
            const std::size_t nbc = tensordot_nelements(extC) * sizeof(T);

            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                // A host resident contraction has no cuTENSOR route: hand it back to the
                // caller, which still has its transpose + host GEMM path.  Nothing has
                // been read, written or transferred at this point.
                if (heterogeneous::choose(C, A, B) == heterogeneous::side::host)
                {
                    return false;
                }
            }
            heterogeneous::device_read(A, nba);
            heterogeneous::device_read(B, nbb);
            if (beta == T(0.0))
            {
                heterogeneous::device_write(C, nbc);
            }
            else
            {
                heterogeneous::device_read_write(C, nbc);
            }

            using ctt = cutensor::cutensor_type<T>;
            std::size_t ws = 0;
            void *cached = nullptr;
            CALL_AND_HANDLE(cached = cuda_backend::environment().acquire_plan(
                                1, ctt::type_id(), ctt::compute_id(),
                                extA, strA, modeA, extB, strB, modeB, extC, strC, modeC,
                                cutensor::pointer_alignment(A), cutensor::pointer_alignment(B), cutensor::pointer_alignment(C),
                                &ws, tensordot_unary<T>(conjA), tensordot_unary<T>(conjB)),
                            "Failed to acquire the cached contraction plan.");

            // the ordinary device allocator, so the scratch is served from the
            // environment's memory pool and registered with the residency registry like
            // every other device buffer (a raw cudaMalloc would be neither)
            using workspace_allocator = memory::allocator<T, cuda_backend>;

            void *wsptr = nullptr;
            T *owned = nullptr;
            if (ws != 0)
            {
                if (bound_ws != nullptr && bound_ws_bytes >= ws)
                {
                    wsptr = bound_ws;
                }
                else
                {
                    const std::size_t nel = (ws + sizeof(T) - 1) / sizeof(T);
                    CALL_AND_HANDLE(owned = workspace_allocator::allocate(nel), "Failed to allocate the cutensor contraction workspace.");
                    wsptr = static_cast<void *>(owned);
                }
            }

            const bool profile = ct_prof_enabled();
            std::chrono::steady_clock::time_point t0;
            if (profile)
            {
                cudaStreamSynchronize(hCuda());
                t0 = std::chrono::steady_clock::now();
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
            if (profile)
            {
                cudaStreamSynchronize(hCuda());
                const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                ct_prof_record(ct_prof_key(extA, modeA, conjA, extB, modeB, conjB, extC, modeC, ws,
                                           cutensor::pointer_alignment(A), cutensor::pointer_alignment(B), cutensor::pointer_alignment(C)),
                               ns);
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

            // red: read, N elements; the product of them is returned as a host
            // scalar, so there is no output allocation and red decides the
            // side.  d_result / d_temp below are cub's own cudaMalloc scratch,
            // untracked by the registry and reached only on the device path.
            const std::size_t nb = N * sizeof(T);
            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                if (heterogeneous::choose(red) == heterogeneous::side::host)
                {
                    const auto *hred = heterogeneous::host_read(red, nb);
                    using host_value = remove_cvref_t<heterogeneous::host_type<T>>;
                    host_value acc(1.0);
                    for (size_t i = 0; i < N; ++i)
                    {
                        acc *= hred[i];
                    }
                    return heterogeneous::dval(acc);
                }
            }
            heterogeneous::device_read(red, nb);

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
