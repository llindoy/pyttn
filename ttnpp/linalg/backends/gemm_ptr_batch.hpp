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

#ifndef PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_HPP_
#define PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_HPP_

#include <cstddef>
#include <vector>

#include "../linalg_forward_decl.hpp"
#include "blas/blas_algebra.hpp"
#include "blas/mkl_gemm_batch.hpp"
#include "grouped_gemm_plan.hpp"

//batched gemm for pointer arrays - used for batched dispatch over Hamiltonian sums
namespace linalg
{

    //batch size threshold for performing looped vs batched contractions
    static constexpr std::size_t ptr_batch_min_count = 4;

    //contiguous arrays for handling gemm_ptr_batch
    struct gemm_ptr_batch_extents
    {
        const void *A = nullptr;
        std::size_t A_bytes = 0;
        const void *B = nullptr;
        std::size_t B_bytes = 0;
        void *C = nullptr;
        std::size_t C_bytes = 0;
        bool described() const { return A != nullptr && B != nullptr && C != nullptr; }
    };

    template <typename backend>
    class ptr_batch_algebra;

    template <>
    class ptr_batch_algebra<blas_backend>
    {
    public:
        using transform_type = typename blas_backend::transform_type;
        using int_type = typename traits<blas_backend>::int_type;

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        gemm_ptr_batch(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *const *A,
                       int_type LDA, const T *const *B, int_type LDB, T BETA, T *const *C, int_type LDC, std::size_t count,
                       const gemm_ptr_batch_extents & = gemm_ptr_batch_extents{})
        {
            ASSERT(TRANSA != blas_backend::op_c && TRANSB != blas_backend::op_c, "gemm_ptr_batch does not support conjugate without transpose.");
            if (count == 0){return;}
#ifdef USE_MKL
            if (count < ptr_batch_min_count || small_gemm::serves(static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * static_cast<std::size_t>(K)))
            {
                //small batches, and shapes the JIT small gemm path serves (faster per term than MKL's batch call), are done serially
                for (std::size_t i = 0; i < count; ++i){backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC);}
                return;
            }
            //otherwise (if using MKL) do the batched gemm
            mkl_extensions::batched_ptr_gemm(TRANSA, TRANSB, M, N, K, ALPHA, const_cast<const T **>(A), LDA, const_cast<const T **>(B), LDB,
                                             BETA, const_cast<T **>(C), LDC, static_cast<typename mkl_extensions::blas_int_type>(count));
#else
#ifdef PARALLELISE_EXTENDED_BLAS
            if (static_cast<int_type>(count) >= K)
            {
                //if no MKL and parallelise extended blass then launch this with parallel for
                linalg::blas_backend::parallel_for(count, linalg::blas_backend::get_internal_dispatch_num_threads(), size_t(0), [&](size_t i, size_t)
                                                   { backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC); });
            }
            else
#endif
            {
                //otherwise fall back to serial variant
                for (std::size_t i = 0; i < count; ++i){backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC);}
            }
#endif
        }
    };

    //evaluate C[b] = alpha op(A[b]) op(B[b]) + beta C[b] for b < count
    template <typename backend, typename T>
    static inline void gemm_ptr_batch(typename backend::transform_type opA, typename backend::transform_type opB,
                                      typename traits<backend>::int_type m, typename traits<backend>::int_type n, typename traits<backend>::int_type k,
                                      T alpha, const T *const *A, typename traits<backend>::int_type lda,
                                      const T *const *B, typename traits<backend>::int_type ldb,
                                      T beta, T *const *C, typename traits<backend>::int_type ldc, std::size_t count,
                                      const gemm_ptr_batch_extents &extents = gemm_ptr_batch_extents{})
    {
        CALL_AND_RETHROW(ptr_batch_algebra<backend>::gemm_ptr_batch(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, count, extents));
    }

    // The pointer arrays of several pointer-array gemms, staged in one copy.  host(n) gives room for n pointers, filled with the
    // A, B and C arrays of each call one after the other; stage(n) makes them visible to the device, after which gemm() runs
    // the call whose arrays start at offset.  host() must not be called again before the calls are issued.
    //
    // A grouped gemm (grouped_gemm_plan) runs over the same table: host(plan.table_words()) gives room for the pointers and the
    // plan's kernel records, and its first plan.nptr() entries are filled with the pointers (the last, plan.scratch_slot(), with
    // device scratch of plan.scratch_elements() elements, or null when there are none); stage(plan.nptr(), plan) copies the
    // records in behind them and stages both in one copy; grouped(plan, g) runs group g, in order; finish() follows the last group.
    template <typename backend>
    class ptr_batch_table;

    template <>
    class ptr_batch_table<blas_backend>
    {
    public:
        using transform_type = typename blas_backend::transform_type;
        using int_type = typename traits<blas_backend>::int_type;

        void **host(std::size_t n)
        {
            if (m_ptrs.size() < n){m_ptrs.resize(n);}
            return m_ptrs.data();
        }
        void stage(std::size_t) {}

        template <typename T>
        void gemm(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, T alpha, int_type lda, int_type ldb, T beta, int_type ldc, std::size_t offset, std::size_t count)
        {
            void **p = m_ptrs.data() + offset;
            CALL_AND_RETHROW((ptr_batch_algebra<blas_backend>::gemm_ptr_batch(opA, opB, m, n, k, alpha, reinterpret_cast<const T *const *>(p), lda,
                                                                             reinterpret_cast<const T *const *>(p + count), ldb, beta, reinterpret_cast<T *const *>(p + 2 * count), ldc, count)));
        }

        // nothing to stage on the host: the plan's records are only read by the device kernel
        template <typename T>
        void stage(std::size_t, const grouped_gemm_plan<T, blas_backend> &) {}

        // group g of plan: each batch through gemm(), each output as a loop of gemms that sums its products, each diagonal as a loop
        template <typename T>
        void grouped(const grouped_gemm_plan<T, blas_backend> &plan, std::size_t g)
        {
            const auto &gr = plan.group(g);
            for (std::size_t i = plan.group_batch_begin(g); i < gr.batch_end; ++i)
            {
                const auto &x = plan.batch(i);
                if (x.count == 0 || x.m == 0 || x.n == 0){continue;}
                CALL_AND_RETHROW(gemm<T>(x.opA, x.opB, x.m, x.n, x.k, x.alpha, x.lda, x.ldb, x.beta, x.ldc, x.offset, x.count));
            }
            for (std::size_t o = plan.group_output_begin(g); o < gr.output_end; ++o)
            {
                CALL_AND_RETHROW(plan.loop_output(o, m_ptrs.data(), [](auto &&...a){backend_algebra<blas_backend>::gemm(a...);}));
            }
            for (std::size_t i = plan.group_diagonal_begin(g); i < gr.diagonal_end; ++i){plan.loop_diagonal(i, m_ptrs.data());}
        }

        void finish() {}

    private:
        std::vector<void *> m_ptrs;
    };

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_HPP_
