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
#include <limits>
#include <vector>

#include "gemm_ptr_batch.hpp"

#include "cuda/cuda_backend.hpp"
#include "cuda/cuda_backend.cuh"
#include "cuda/cuda_algebra.cuh"
#include "cuda/host_dispatch.cuh"
#include "cuda/residency.cuh"

/*
 * The cuda specialisation of gemm_ptr_batch (see gemm_ptr_batch.hpp for what
 * the primitive is and why the strided batch cannot express it).
 *
 * cublas?gemmBatched wants its three pointer arrays in DEVICE memory, so a call
 * is one host-to-device copy of 3 * count pointers followed by the batched
 * launch, both issued on the current stream (in that order, so the copy is
 * complete before the kernel reads the arrays).  The staging buffer is a per
 * thread scratch that grows geometrically and is reused across calls; the host
 * side of the copy is ordinary PAGEABLE memory, for which cudaMemcpyAsync
 * stages the bytes before it returns, so the host array may be refilled by the
 * next call without waiting on the stream.
 *
 * The scratch is a raw cudaMalloc that is deliberately NOT registered with the
 * residency registry: it holds device ADDRESSES, not values, and must never
 * acquire a host mirror or be paged anywhere.  This is the same treatment
 * outer_contract's `ones` vector and cub's reduction temporaries already get.
 *
 * The cublas?gemmBatched wrappers live here rather than in
 * backends/cuda/cublas_wrapper.cuh so that this unit adds no lines to that
 * file; they follow its conventions exactly (cublas_safe_call, cuComplex casts
 * over cuda::std::complex).
 */
namespace linalg
{

    namespace cublas_ptr
    {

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

        /*
         * Per thread staging for the three device pointer arrays of one
         * gemm_ptr_batch call.  One device allocation holds all three back to
         * back (A, then B, then C), so a call is one memcpy rather than three.
         *
         * The host side of that memcpy is PINNED, and there are `nslots` of
         * them used round robin with one cuda event each.  Both properties are
         * needed to keep the staging off the critical path:
         *
         *   - a cudaMemcpyAsync out of PAGEABLE host memory synchronises the
         *     stream before it starts, which would make every batched call a
         *     stream sync - exactly the per call cost the batching is meant to
         *     remove.  Out of pinned memory it is genuinely asynchronous.
         *   - which in turn means the host array must not be refilled until
         *     the copy that read it has completed.  Each slot records an event
         *     after its copy and waits on that event (long since passed, in
         *     the steady state, four calls later) before it is refilled, so
         *     the rotation is correct rather than merely usually correct.
         *
         * Both allocations are raw cuda runtime allocations, deliberately NOT
         * registered with the residency registry: they hold device ADDRESSES,
         * not values, and must never acquire a host mirror or be paged
         * anywhere.  This is the same treatment outer_contract's `ones` vector
         * and cub's reduction temporaries already get.
         */
        class ptr_batch_scratch
        {
        public:
            static constexpr std::size_t nslots = 4;

            ptr_batch_scratch() = default;
            ptr_batch_scratch(const ptr_batch_scratch &) = delete;
            ptr_batch_scratch &operator=(const ptr_batch_scratch &) = delete;

            ~ptr_batch_scratch()
            {
                // A thread_local is destroyed at thread (or process) exit, by
                // which time the cuda context may already be gone - freeing then
                // is what turns a clean exit into a driver error.  The allocation
                // is reclaimed by the process teardown in that case.
                if (cuda_backend::is_initialised())
                {
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_host[i] != nullptr)
                        {
                            cudaFreeHost(static_cast<void *>(m_host[i]));
                        }
                        if (m_event[i] != nullptr)
                        {
                            cudaEventDestroy(m_event[i]);
                        }
                    }
                    if (m_device != nullptr)
                    {
                        cudaFree(m_device);
                    }
                }
                m_device = nullptr;
                m_capacity = 0;
            }

            /// Rotate to the next slot and make sure both its arrays hold at
            /// least n pointers, growing geometrically.  Returns the pinned
            /// host array to fill.
            const void **acquire(std::size_t n)
            {
                m_slot = (m_slot + 1) % nslots;
                if (n > m_capacity)
                {
                    const std::size_t target = std::max(n, 2 * m_capacity);
                    // every slot's arrays are resized together, so that a slot
                    // does not have to remember its own capacity
                    for (std::size_t i = 0; i < nslots; ++i)
                    {
                        if (m_event[i] != nullptr)
                        {
                            CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[i])), "Failed to drain a gemm_ptr_batch staging slot before growing it.");
                        }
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
                        CALL_AND_HANDLE(cuda_safe_call(cudaFree(m_device)), "Failed to free the gemm_ptr_batch pointer staging buffer.");
                        m_device = nullptr;
                    }
                    void *raw = nullptr;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&raw, nslots * target * sizeof(void *))), "Failed to allocate the gemm_ptr_batch pointer staging buffer.");
                    m_device = static_cast<void **>(raw);
                    m_capacity = target;
                }
                else if (m_event[m_slot] != nullptr)
                {
                    // wait for the copy that last read this slot; in the steady
                    // state it completed nslots calls ago and this returns at once
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[m_slot])), "Failed to drain a gemm_ptr_batch staging slot before refilling it.");
                }
                return const_cast<const void **>(m_host[m_slot]);
            }

            /// The device array matching the slot acquire() just returned.
            void **device() const { return m_device + m_slot * m_capacity; }

            /// Record that the staging copy of the current slot has been issued.
            void released()
            {
                if (m_event[m_slot] == nullptr)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventCreateWithFlags(&m_event[m_slot], cudaEventDisableTiming)), "Failed to create a gemm_ptr_batch staging event.");
                }
                CALL_AND_HANDLE(cuda_safe_call(cudaEventRecord(m_event[m_slot], hCuda())), "Failed to record a gemm_ptr_batch staging event.");
            }

        private:
            void **m_device = nullptr;
            std::size_t m_capacity = 0;
            std::size_t m_slot = 0;
            void **m_host[nslots] = {nullptr, nullptr, nullptr, nullptr};
            cudaEvent_t m_event[nslots] = {nullptr, nullptr, nullptr, nullptr};
        };

        static inline ptr_batch_scratch &scratch()
        {
            static thread_local ptr_batch_scratch s;
            return s;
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
            if (count == 0)
            {
                return;
            }
            ASSERT(cuda_backend::environment().is_initialised(), "cuda backend gemm_ptr_batch call failed.  The cuda environment has not yet been initialised.");

            // The extents of ONE element, in bytes; the same expressions the
            // strided form uses for its per batch blocks.
            const bool trans_a = (opA == transform_type::t || opA == transform_type::h);
            const bool trans_b = (opB == transform_type::t || opB == transform_type::h);
            const std::size_t ab = static_cast<std::size_t>(lda) * static_cast<std::size_t>(trans_a ? m : k) * sizeof(T);
            const std::size_t bb = static_cast<std::size_t>(ldb) * static_cast<std::size_t>(trans_b ? k : n) * sizeof(T);
            const std::size_t cb = static_cast<std::size_t>(ldc) * static_cast<std::size_t>(n) * sizeof(T);

            if constexpr (heterogeneous::is_host_value<T>::value)
            {
                // Nothing in the run is host resident on the ordinary device
                // path, and then this whole block is one relaxed atomic load.
                if (residency::registry::host_state_count() != 0)
                {
                    heterogeneous::side s = heterogeneous::side::device;
                    if (extents.described())
                    {
                        s = heterogeneous::choose(extents.C, extents.A, extents.B);
                    }
                    else
                    {
                        // Undescribed: ask about every operand of every element.
                        // O(count) rather than O(1), which is why kron_prod_batched
                        // (and anything else in a hot loop) describes its stacks.
                        std::vector<const void *> operands;
                        operands.reserve(3 * count);
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            operands.push_back(static_cast<const void *>(C[i]));
                        }
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            operands.push_back(static_cast<const void *>(A[i]));
                            operands.push_back(static_cast<const void *>(B[i]));
                        }
                        s = heterogeneous::choose_list(operands.data(), operands.size());
                    }

                    if (s == heterogeneous::side::host)
                    {
                        // Element by element, reads before the in/out write, as
                        // every host dispatch in this backend does.  The pointer
                        // arrays are resolved through the registry one element at
                        // a time because an element's operands need not lie in the
                        // same allocation as any other element's.
                        for (std::size_t i = 0; i < count; ++i)
                        {
                            const auto *hA = heterogeneous::hread(A[i], ab);
                            const auto *hB = heterogeneous::hread(B[i], bb);
                            auto *hC = heterogeneous::hrmw(C[i], cb);
                            CALL_AND_HANDLE(backend_algebra<blas_backend>::gemm(heterogeneous::hop(opA), heterogeneous::hop(opB), m, n, k,
                                                                               heterogeneous::hval(alpha), hA, lda, hB, ldb, heterogeneous::hval(beta), hC, ldc),
                                            "Host gemm_ptr_batch element failed.");
                        }
                        return;
                    }
                }
            }

            /*
             * SMALL BATCHES GO ROUND THE STAGING ENTIRELY.
             *
             * A pointer array batch costs one pinned fill plus one host to
             * device copy plus one batched launch, against `count` plain gemm
             * launches for the loop.  Below the crossover the loop is cheaper,
             * and a node with two or three terms must not be made slower by
             * machinery that exists for nodes with dozens.  Measured on the
             * A100 the two are level at three to four elements of the shapes a
             * branch node produces, so the loop is taken below
             * ptr_batch_min_count (4) - and count == 1 in particular reaches
             * the gemm entry point, whose degenerate extent routes (the dot and
             * gemv dispatches) a batched call would not take at all.
             *
             * The loop is numerically the same thing as the batch: independent
             * gemms, one per element, in the same order.
             */
            if (count < ptr_batch_min_count)
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    CALL_AND_HANDLE(backend_algebra<cuda_backend>::gemm(opA, opB, m, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc),
                                    "Failed to compute a small pointer batch as a loop of gemms.");
                }
                return;
            }

            for (std::size_t i = 0; i < count; ++i)
            {
                heterogeneous::dread(A[i], ab);
                heterogeneous::dread(B[i], bb);
                heterogeneous::drmw(C[i], cb);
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
            CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(device, host, 3 * count * sizeof(void *), cudaMemcpyHostToDevice, hCuda())),
                            "Failed to stage the gemm_ptr_batch pointer arrays onto the device.");
            sc.released();

            const T *const *dA = reinterpret_cast<const T *const *>(device);
            const T *const *dB = reinterpret_cast<const T *const *>(device + count);
            T *const *dC = reinterpret_cast<T *const *>(device + 2 * count);

            using algebra = backend_algebra<cuda_backend>;
            typename algebra::ct_prof_scope _ctp(algebra::ct_prof_fmt("gemm_ptr_batch opA=%d opB=%d m=%lld n=%lld k=%lld nb=%lld", (int)opA, (int)opB,
                                                                      (long long)m, (long long)n, (long long)k, (long long)count));
            CALL_AND_HANDLE(cublas_ptr::gemm_batched(hCublas(), map_op(opA), map_op(opB), m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc, static_cast<int>(count)),
                            "Failed to compute a cublas pointer array batched gemm.");
        }
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_CUH_
