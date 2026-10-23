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

#ifndef PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_
#define PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../gemm_ptr_batch.hpp"

#include "cuda_backend.hpp"
#include "cuda_backend.cuh"
#include "cuda_algebra.cuh"
#include "cuda_dispatch.cuh"

//cuda specialisation of gemm_ptr_batch
//other cublas call requires three pointer arrays in device memory so this call costs a
//host to device copy

namespace linalg
{

    namespace cublas_ptr
    {
        //wrappers for cublas batched gemm 
        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const float *ALPHA, const float *const *A, int LDA, const float *const *B, int LDB,
                                        const float *BETA, float *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasSgemmBatched(handle, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const double *ALPHA, const double *const *A, int LDA, const double *const *B, int LDB,
                                        const double *BETA, double *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasDgemmBatched(handle, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const cuda::std::complex<float> *ALPHA, const cuda::std::complex<float> *const *A, int LDA,
                                        const cuda::std::complex<float> *const *B, int LDB, const cuda::std::complex<float> *BETA,
                                        cuda::std::complex<float> *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasCgemmBatched(handle, TRANSA, TRANSB, M, N, K, (const cuComplex *)ALPHA,
                                                                 (const cuComplex *const *)A, LDA, (const cuComplex *const *)B, LDB,
                                                                 (const cuComplex *)BETA, (cuComplex *const *)C, LDC, batchCount)));
        }

        static inline void gemm_batched(cublasHandle_t handle, cublasOperation_t TRANSA, cublasOperation_t TRANSB, int M, int N, int K,
                                        const cuda::std::complex<double> *ALPHA, const cuda::std::complex<double> *const *A, int LDA,
                                        const cuda::std::complex<double> *const *B, int LDB, const cuda::std::complex<double> *BETA,
                                        cuda::std::complex<double> *const *C, int LDC, int batchCount)
        {
            CALL_AND_RETHROW(cublas_safe_call(cublasZgemmBatched(handle, TRANSA, TRANSB, M, N, K, (const cuDoubleComplex *)ALPHA,
                                                                 (const cuDoubleComplex *const *)A, LDA, (const cuDoubleComplex *const *)B, LDB,
                                                                 (const cuDoubleComplex *)BETA, (cuDoubleComplex *const *)C, LDC, batchCount)));
        }

    } // namespace cublas_ptr

    namespace ptr_batch_detail
    {
        //storage (for each thread) of ptrs needed for gemm_ptr_batch call.
        class ptr_batch_scratch
        {
        public:
            // enough slots that the host can run well ahead of the device before a slot comes round again and has to be waited on
            static constexpr std::size_t nslots = 64;

            ptr_batch_scratch() = default;
            ptr_batch_scratch(const ptr_batch_scratch &) = delete;
            ptr_batch_scratch &operator=(const ptr_batch_scratch &) = delete;

            ~ptr_batch_scratch()
            {
                // as for the staging ring: may run at exit after the environment is gone
                if (cuda_backend::is_live())
                {
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_host[i] != nullptr){cudaFreeHost(static_cast<void *>(m_host[i]));}
                        if (m_event[i] != nullptr){cudaEventDestroy(m_event[i]);}
                    }
                    if (m_device != nullptr){cudaFree(m_device);}
                }
                m_device = nullptr;
                m_capacity = 0;
            }

            //Rotate to the next slot and make sure it can store enough pointers
            const void **acquire(std::size_t n)
            {
                m_slot = (m_slot + 1) % nslots;
                if (n > m_capacity)
                {
                    // an even capacity keeps every slot of the device buffer 16 byte aligned, as the grouped gemm records need
                    const std::size_t target = (std::max(n, 2 * m_capacity) + 1) & ~std::size_t(1);
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_event[i] != nullptr){CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[i])), "Failed to sync a gemm_ptr_batch slot before growing it.");}
                        if (m_host[i] != nullptr)
                        {
                            CALL_AND_HANDLE(cuda_safe_call(cudaFreeHost(static_cast<void *>(m_host[i]))), "Failed to free a gemm_ptr_batch pinned staging buffer.");
                            m_host[i] = nullptr;
                        }
                        void *hraw = nullptr;
                        CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&hraw, target * sizeof(void *))), "Failed to allocate a gemm_ptr_batch pinned staging buffer.");
                        m_host[i] = static_cast<void **>(hraw);
                    }
                    if (m_device != nullptr)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaFree(m_device)), "Failed to free the gemm_ptr_batch device staging buffer.");
                        m_device = nullptr;
                    }
                    void *raw = nullptr;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&raw, nslots * target * sizeof(void *))), "Failed to allocate the gemm_ptr_batch device staging buffer.");
                    m_device = static_cast<void **>(raw);
                    m_capacity = target;
                }
                else if (m_event[m_slot] != nullptr)
                {
                    //wait for the last copy on this slot
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[m_slot])), "Failed to sync a gemm_ptr_batch staging slot before filling it.");
                }
                return const_cast<const void **>(m_host[m_slot]);
            }

            // The device array associated with the slot
            void **device() const { return m_device + m_slot * m_capacity; }

            // The slot the last acquire() returned
            std::size_t slot() const { return m_slot; }

            /// Record that the copy for the current slot has been issued.
            void released(){released(m_slot);}

            /// Record that the work reading slot s has been issued: its next reuse waits for it.
            void released(std::size_t s)
            {
                if (m_event[s] == nullptr){CALL_AND_HANDLE(cuda_safe_call(cudaEventCreateWithFlags(&m_event[s], cudaEventDisableTiming)), "Failed to create a gemm_ptr_batch staging event.");}
                CALL_AND_HANDLE(cuda_safe_call(cudaEventRecord(m_event[s], hCuda())), "Failed to record a gemm_ptr_batch staging event.");
            }

        private:
            void **m_device = nullptr;
            std::size_t m_capacity = 0;
            std::size_t m_slot = 0;
            void **m_host[nslots] = {};
            cudaEvent_t m_event[nslots] = {};
        };

        // inline, not static: one staging scratch per thread for the whole library, rather than one per translation unit
        inline ptr_batch_scratch &scratch()
        {
            static thread_local ptr_batch_scratch s;
            return s;
        }

        // the output of a grouped gemm launch that block b belongs to: a binary search of the outputs' first blocks
        __device__ inline int grouped_output(const grouped_gemm_detail::output_record *__restrict__ outs, int nout, int b)
        {
            int lo = 0, hi = nout - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi + 1) >> 1;
                if (outs[mid].tbegin <= b){lo = mid;}
                else{hi = mid - 1;}
            }
            return lo;
        }

        // The small-problem kernel of a grouped gemm: one 16 x 16 thread block per 16 x 16 tile of an output, found by a binary
        // search of the outputs' first tiles.  Each thread owns one element of C and sums every product of its output, a 16 wide
        // slice of k at a time through shared memory, in a fixed order, so the result is deterministic and needs no atomics.  The
        // operands are loaded so that the threads of a half warp read consecutive elements whatever the transform.
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_gemm_kernel(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                   const T *__restrict__ coefs, const grouped_gemm_detail::product_record *__restrict__ prods, int nout)
        {
            constexpr int TS = static_cast<int>(grouped_gemm_detail::tile);
            constexpr int LD = TS + 1;
            // raw storage: a __shared__ array of a type with a constructor (cuda::std::complex) is not allowed
            __shared__ __align__(16) unsigned char smem[2 * TS * LD * sizeof(T)];
            T *sA = reinterpret_cast<T *>(smem); // sA[l LD + r] = op(A)[i0 + r, l0 + l]
            T *sB = sA + TS * LD;                // sB[l LD + c] = op(B)[l0 + l, j0 + c]

            const int tile = static_cast<int>(blockIdx.x);
            const grouped_gemm_detail::output_record o = outs[grouped_output(outs, nout, tile)];
            const int tiles_m = (o.m + TS - 1) / TS;
            const int local = tile - o.tbegin;
            const int i0 = (local % tiles_m) * TS, j0 = (local / tiles_m) * TS;
            const int tx = static_cast<int>(threadIdx.x), ty = static_cast<int>(threadIdx.y);

            T acc = T(0);
            for (int p = o.pbegin; p < o.pend; ++p)
            {
                const grouped_gemm_detail::product_record q = prods[p];
                const T *A = static_cast<const T *>(table[q.a]);
                const T *B = static_cast<const T *>(table[q.b]);
                const int opA = q.ops & 3, opB = (q.ops >> 2) & 3;
                for (int l0 = 0; l0 < q.k; l0 += TS)
                {
                    {
                        // op(A)[r, l]: N reads A[r + l lda], so tx walks r; T and H read A[l + r lda], so tx walks l
                        const int r = opA == grouped_gemm_detail::gop_n ? tx : ty;
                        const int l = opA == grouped_gemm_detail::gop_n ? ty : tx;
                        const int gr = i0 + r, gl = l0 + l;
                        T v = T(0);
                        if (gr < o.m && gl < q.k)
                        {
                            v = opA == grouped_gemm_detail::gop_n ? A[gr + static_cast<std::size_t>(gl) * q.lda] : A[gl + static_cast<std::size_t>(gr) * q.lda];
                            if (opA == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                        }
                        sA[l * LD + r] = v;
                    }
                    {
                        // op(B)[l, c]: N reads B[l + c ldb], so tx walks l; T and H read B[c + l ldb], so tx walks c
                        const int l = opB == grouped_gemm_detail::gop_n ? tx : ty;
                        const int c = opB == grouped_gemm_detail::gop_n ? ty : tx;
                        const int gl = l0 + l, gc = j0 + c;
                        T v = T(0);
                        if (gc < o.n && gl < q.k)
                        {
                            v = opB == grouped_gemm_detail::gop_n ? B[gl + static_cast<std::size_t>(gc) * q.ldb] : B[gc + static_cast<std::size_t>(gl) * q.ldb];
                            if (opB == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                        }
                        sB[l * LD + c] = v;
                    }
                    __syncthreads();
#pragma unroll
                    for (int l = 0; l < TS; ++l){acc += sA[l * LD + tx] * sB[l * LD + ty];}
                    __syncthreads();
                }
            }

            const int i = i0 + tx, j = j0 + ty;
            if (i < o.m && j < o.n)
            {
                T *C = static_cast<T *>(table[o.c]) + i + static_cast<std::size_t>(j) * o.ldc;
                const T alpha = coefs[2 * o.coef], beta = coefs[2 * o.coef + 1];
                // C is not read when beta is zero, as in blas, so that an output that was never set is never read
                *C = beta == T(0) ? alpha * acc : alpha * acc + beta * (*C);
            }
        }

        // The kernel of a vector group of a grouped gemm, whose outputs are all single columns: one block of 32 x 8 threads per 32
        // rows of an output.  Lane x owns row i0 + x and warp y sums every eighth term of the products taken in turn, starting from
        // term y; the eight partial sums are then added in warp order, so the result is deterministic and needs no atomics.  The
        // single element of a one row output (a dot product) is instead split across all W R threads of its block, in thread order.
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_gemv_kernel(void *const *__restrict__ table, const grouped_gemm_detail::output_record *__restrict__ outs,
                                                                   const T *__restrict__ coefs, const grouped_gemm_detail::product_record *__restrict__ prods, int nout)
        {
            constexpr int R = static_cast<int>(grouped_gemm_detail::vector_rows), W = 8;
            __shared__ __align__(16) unsigned char smem[W * R * sizeof(T)];
            T *part = reinterpret_cast<T *>(smem);

            const int b = static_cast<int>(blockIdx.x);
            const grouped_gemm_detail::output_record o = outs[grouped_output(outs, nout, b)];
            const int tx = static_cast<int>(threadIdx.x), ty = static_cast<int>(threadIdx.y);
            const bool dot = o.m == 1;
            const int i = dot ? 0 : (b - o.tbegin) * R + tx;
            const int S = dot ? W * R : W, s = dot ? ty * R + tx : ty;

            T acc = T(0);
            if (i < o.m)
            {
                // the terms of the products in order, every S-th from term s on, with base the number of earlier terms mod S
                for (int p = o.pbegin, base = 0; p < o.pend; ++p)
                {
                    const grouped_gemm_detail::product_record q = prods[p];
                    const int l0 = ((s - base) % S + S) % S;
                    base = (base + q.k) % S;
                    if (l0 >= q.k){continue;}
                    const T *A = static_cast<const T *>(table[q.a]);
                    const T *B = static_cast<const T *>(table[q.b]);
                    const int opA = q.ops & 3, opB = (q.ops >> 2) & 3;
#pragma unroll 4
                    for (int l = l0; l < q.k; l += S)
                    {
                        T a = opA == grouped_gemm_detail::gop_n ? A[i + static_cast<std::size_t>(l) * q.lda] : A[l + static_cast<std::size_t>(i) * q.lda];
                        if (opA == grouped_gemm_detail::gop_h){a = cuda_conj<T>::eval(a);}
                        T v = opB == grouped_gemm_detail::gop_n ? B[l] : B[static_cast<std::size_t>(l) * q.ldb];
                        if (opB == grouped_gemm_detail::gop_h){v = cuda_conj<T>::eval(v);}
                        acc += a * v;
                    }
                }
            }
            part[ty * R + tx] = acc;
            __syncthreads();

            if (dot ? s == 0 : ty == 0 && i < o.m)
            {
                for (int w = 1; w < S; ++w){acc += part[dot ? w : w * R + tx];}
                T *C = static_cast<T *>(table[o.c]) + i;
                const T alpha = coefs[2 * o.coef], beta = coefs[2 * o.coef + 1];
                *C = beta == T(0) ? alpha * acc : alpha * acc + beta * (*C);
            }
        }

        // the diagonals of a group, one thread an element: record of element e by a binary search of the records' first elements
        template <typename T>
        __global__ void __launch_bounds__(256) grouped_diagonal_kernel(void *const *__restrict__ table, const grouped_gemm_detail::diagonal_record *__restrict__ recs,
                                                                       const T *__restrict__ coefs, int nrec, std::int64_t nelem)
        {
            for (std::int64_t e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < nelem; e += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
            {
                int lo = 0, hi = nrec - 1;
                while (lo < hi){const int mid = (lo + hi + 1) / 2; if (recs[mid].begin <= e){lo = mid;} else{hi = mid - 1;}}
                const grouped_gemm_detail::diagonal_record x = recs[lo];
                const std::int64_t l = e - x.begin;
                const std::int64_t j = (l / x.npost) % x.d;
                const T v = coefs[2 * x.coef] * static_cast<const T *>(table[x.diag])[j] * static_cast<const T *>(table[x.in])[l];
                static_cast<T *>(table[x.out])[x.rotate ? (l % x.npost) * x.d + j : l] = v;
            }
        }

    } // namespace ptr_batch_detail

    template <>
    class ptr_batch_algebra<cuda_backend>
    {
    public:
        using transform_type = typename cuda_backend::transform_type;
        using int_type = typename traits<cuda_backend>::int_type;

        template <typename T>
        static inline void
        gemm_ptr_batch(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, const T *const *A,
                       int_type lda, const T *const *B, int_type ldb, T beta, T *const *C, int_type ldc, std::size_t count,
                       const gemm_ptr_batch_extents &extents = gemm_ptr_batch_extents{})
        {
            ASSERT(opA != cuda_backend::op_c && opB != cuda_backend::op_c, "gemm_ptr_batch does not implement the conjugate-without-transpose pseudo transform.");
            if (count == 0){return;}
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemm_ptr_batch call failed.  The cuda environment has not yet been initialised.");

            //the pointers are on the side the active computeScope selects, so on the host each element is a host gemm
            if (computeScope::on_host())
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    CALL_AND_HANDLE(cuda_host_ops::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Host gemm_ptr_batch element failed.");
                }
                return;
            }

            //for small batches we just do the individual gemms
            if (count < ptr_batch_min_count)
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    CALL_AND_HANDLE(backend_algebra<cuda_backend>::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc),
                                    "Failed to compute a small pointer batch as a loop of gemms.");
                }
                return;
            }

            ASSERT(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "gemm_ptr_batch: the batch count exceeds what cublas accepts.");

            auto &sc = ptr_batch_detail::scratch();
            const void **host = sc.acquire(3 * count);
            for (std::size_t i = 0; i < count; ++i)
            {
                host[i] = static_cast<const void *>(A[i]);
                host[count + i] = static_cast<const void *>(B[i]);
                host[2 * count + i] = static_cast<const void *>(C[i]);
            }
            void **device = sc.device();
            CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(device, host, 3 * count * sizeof(void *), cudaMemcpyHostToDevice, hCuda())), "Failed to stage the gemm_ptr_batch pointer arrays onto the device.");
            sc.released();

            const T *const *dA = reinterpret_cast<const T *const *>(device);
            const T *const *dB = reinterpret_cast<const T *const *>(device + count);
            T *const *dC = reinterpret_cast<T *const *>(device + 2 * count);

            CALL_AND_HANDLE(cublas_ptr::gemm_batched(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc, static_cast<int>(count)), "Failed to compute a cublas pointer array batched gemm.");
            // record again behind the gemm, so that reusing the slot also waits for the gemm that reads its device copy (which matters
            // when the slot is next used from another stream)
            sc.released();
        }
    };

    // On the device the table lives in a pinned staging slot and is copied over in one transfer; on the host side it is used in place.
    template <>
    class ptr_batch_table<cuda_backend>
    {
    public:
        using transform_type = typename cuda_backend::transform_type;
        using int_type = typename traits<cuda_backend>::int_type;

        void **host(std::size_t n)
        {
            m_on_host = computeScope::on_host();
            if (m_on_host)
            {
                if (m_ptrs.size() < n){m_ptrs.resize(n);}
                m_host = m_ptrs.data();
            }
            else
            {
                m_scratch = &ptr_batch_detail::scratch();
                m_host = n == 0 ? nullptr : const_cast<void **>(m_scratch->acquire(n));
            }
            m_ring = (m_on_host || n == 0) ? nullptr : m_scratch;
            m_slot = m_ring != nullptr ? m_ring->slot() : 0;
            m_device = m_host;
            m_size = n;
            return m_host;
        }

        // stages the slot host() acquired, from the same scratch
        void stage(std::size_t n)
        {
            ASSERT(n <= m_size, "A gemm pointer table was staged with more pointers than host() made room for.");
            if (m_on_host || n == 0){return;}
            ASSERT(m_scratch != nullptr && m_host != nullptr, "A gemm pointer table was staged without a host() call.");
            m_device = m_scratch->device();
            ASSERT(m_device != nullptr, "A gemm pointer table has no device staging buffer.");
            CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(m_device, m_host, n * sizeof(void *), cudaMemcpyHostToDevice, hCuda())), "Failed to stage a gemm pointer table onto the device.");
            m_scratch->released();
            m_scratch = nullptr;
        }

        template <typename T>
        void gemm(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, int_type lda, int_type ldb, T beta, int_type ldc, std::size_t offset, std::size_t count)
        {
            ASSERT(opA != cuda_backend::op_c && opB != cuda_backend::op_c, "A gemm pointer table does not implement the conjugate-without-transpose pseudo transform.");
            if (count == 0 || m == 0 || n == 0){return;}
            ASSERT(k > 0, "A gemm pointer table call has an empty contraction.");
            ASSERT(offset + 3 * count <= m_size, "A gemm pointer table call reads past the table.");
            const T *const *A = reinterpret_cast<const T *const *>(m_host + offset);
            const T *const *B = reinterpret_cast<const T *const *>(m_host + offset + count);
            T *const *C = reinterpret_cast<T *const *>(m_host + offset + 2 * count);
            if (m_on_host)
            {
                for (std::size_t i = 0; i < count; ++i){CALL_AND_HANDLE(cuda_host_ops::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Host gemm pointer table element failed.");}
                return;
            }
            if (count < ptr_batch_min_count)
            {
                for (std::size_t i = 0; i < count; ++i){CALL_AND_HANDLE(backend_algebra<cuda_backend>::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc), "Failed to compute a small gemm pointer table call.");}
                return;
            }
            ASSERT(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "A gemm pointer table call exceeds the batch count cublas accepts.");
            void **d = m_device + offset;
            CALL_AND_HANDLE(cublas_ptr::gemm_batched(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, reinterpret_cast<const T *const *>(d), lda,
                                                     reinterpret_cast<const T *const *>(d + count), ldb, &beta, reinterpret_cast<T *const *>(d + 2 * count), ldc, static_cast<int>(count)),
                            "Failed to compute a gemm pointer table call.");
        }

        // Stage the first n pointers, which plan was finalised for, with the plan's kernel records copied in behind them, in one copy.
        template <typename T>
        void stage(std::size_t n, const grouped_gemm_plan<T, cuda_backend> &plan)
        {
            if (!plan.built() || n != plan.nptr()){RAISE_EXCEPTION("A grouped gemm plan was staged with a pointer table it was not finalised for.");}
            if (m_on_host || plan.record_bytes() == 0){CALL_AND_RETHROW(stage(n)); return;}
            const std::size_t words = plan.table_words();
            if (words > m_size || m_host == nullptr){RAISE_EXCEPTION("A grouped gemm pointer table has no room for the plan's kernel records.");}
            std::memcpy(static_cast<void *>(m_host + plan.record_offset()), static_cast<const void *>(plan.records()), plan.record_bytes());
            CALL_AND_RETHROW(stage(words));
        }

        // Group g of plan.  On the host side every item is a loop of host gemms.  On the device, the items too large for the
        // kernel go to cuBLAS (a batch as one pointer-array call, an output as a gemm per product) and every small output of the
        // group is computed by one launch of the small-problem kernel, or of the vector kernel when they are all single columns.
        template <typename T>
        void grouped(const grouped_gemm_plan<T, cuda_backend> &plan, std::size_t g)
        {
            const auto &gr = plan.group(g);
            if (m_on_host)
            {
                for (std::size_t i = plan.group_batch_begin(g); i < gr.batch_end; ++i)
                {
                    const auto &x = plan.batch(i);
                    CALL_AND_RETHROW(gemm<T>(x.opA, x.opB, x.m, x.n, x.k, x.alpha, x.lda, x.ldb, x.beta, x.ldc, x.offset, x.count));
                }
                for (std::size_t o = plan.group_output_begin(g); o < gr.output_end; ++o)
                {
                    CALL_AND_RETHROW(plan.loop_output(o, m_host, [](auto &&...a){cuda_host_ops::gemm(a...);}));
                }
                for (std::size_t i = plan.group_diagonal_begin(g); i < gr.diagonal_end; ++i){plan.loop_diagonal(i, m_host);}
                return;
            }

            for (std::size_t l = gr.large_begin; l < gr.large_end; ++l)
            {
                const auto &item = plan.large(l);
                if (item.batch)
                {
                    const auto &x = plan.batch(item.index);
                    CALL_AND_RETHROW(gemm<T>(x.opA, x.opB, x.m, x.n, x.k, x.alpha, x.lda, x.ldb, x.beta, x.ldc, x.offset, x.count));
                }
                else
                {
                    CALL_AND_RETHROW(plan.loop_output(item.index, m_host, [](auto &&...a){backend_algebra<cuda_backend>::gemm(a...);}));
                }
            }

            if (gr.tiles == 0 && gr.elements == 0){return;}
            if (m_device == nullptr || m_device == m_host){RAISE_EXCEPTION("A grouped gemm group was run before its pointer table was staged.");}
            using output_record = grouped_gemm_detail::output_record;
            using product_record = grouped_gemm_detail::product_record;
            const unsigned char *rec = reinterpret_cast<const unsigned char *>(m_device + plan.record_offset());
            if (gr.elements != 0)
            {
                const auto *diags = reinterpret_cast<const grouped_gemm_detail::diagonal_record *>(rec + plan.diagonal_offset()) + plan.group_diagonal_begin(g);
                const int nrec = static_cast<int>(gr.diagonal_end - plan.group_diagonal_begin(g));
                const std::int64_t nelem = static_cast<std::int64_t>(gr.elements);
                const unsigned int blocks = static_cast<unsigned int>(std::min<std::int64_t>((nelem + 255) / 256, 65535));
                ptr_batch_detail::grouped_diagonal_kernel<T><<<blocks, 256, 0, hCuda()>>>(m_device, diags, reinterpret_cast<const T *>(rec + plan.coef_offset()), nrec, nelem);
                CALL_AND_HANDLE(cuda_safe_call(cudaPeekAtLastError()), "Failed to launch the grouped diagonal kernel.");
            }
            if (gr.tiles == 0){return;}
            const output_record *outs = reinterpret_cast<const output_record *>(rec) + gr.small_begin;
            const T *coefs = reinterpret_cast<const T *>(rec + plan.coef_offset());
            const product_record *prods = reinterpret_cast<const product_record *>(rec + plan.product_offset());
            const int nout = static_cast<int>(gr.small_end - gr.small_begin);
            if (gr.vector){ptr_batch_detail::grouped_gemv_kernel<T><<<static_cast<unsigned int>(gr.tiles), dim3(static_cast<unsigned int>(grouped_gemm_detail::vector_rows), 8, 1), 0, hCuda()>>>(m_device, outs, coefs, prods, nout);}
            else
            {
                const dim3 block(static_cast<unsigned int>(grouped_gemm_detail::tile), static_cast<unsigned int>(grouped_gemm_detail::tile), 1);
                ptr_batch_detail::grouped_gemm_kernel<T><<<static_cast<unsigned int>(gr.tiles), block, 0, hCuda()>>>(m_device, outs, coefs, prods, nout);
            }
            CALL_AND_HANDLE(cuda_safe_call(cudaPeekAtLastError()), "Failed to launch the grouped gemm kernel.");
        }

        // Record the staged slot's event again behind the work issued from it, so that its reuse (from any stream) waits for the
        // launches that read its device copy and not only for the copy.  Called after the last group or call of a table.
        void finish()
        {
            if (m_ring == nullptr){return;}
            CALL_AND_RETHROW(m_ring->released(m_slot));
            m_ring = nullptr;
        }

    private:
        std::vector<void *> m_ptrs;
        ptr_batch_detail::ptr_batch_scratch *m_scratch = nullptr;
        ptr_batch_detail::ptr_batch_scratch *m_ring = nullptr; // the ring and slot host() acquired, for finish()
        std::size_t m_slot = 0;
        void **m_host = nullptr;
        void **m_device = nullptr;
        std::size_t m_size = 0;
        bool m_on_host = false;
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_
