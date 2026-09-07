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

#include "../linalg_forward_decl.hpp"
#include "blas/blas_algebra.hpp"
#include "blas/mkl_gemm_batch.hpp"

/*
 * POINTER ARRAY batched gemm.
 *
 * backend_algebra<backend>::batched_gemm is the STRIDED batch: every element's
 * operands sit at a constant stride from the previous element's.  That is what
 * contract_mode(M, X, mode) lowers to, and it is enough whenever one operand is
 * shared across the whole batch (strideA == 0) or laid out contiguously.
 *
 * It is NOT enough for the batched Kronecker product of Phase G.  There the
 * batch runs over (term, npre) pairs: the STATE advances by one rank 3 slab per
 * npre step and by a whole node per term, while the OPERATOR is constant across
 * npre and advances by one d x d block per term.  Two batch levels with
 * different strides on different operands cannot be written as one strided
 * call, so the primitive below takes an explicit array of pointers per operand
 * instead:
 *
 *     C_b(m x n) = alpha op(A_b)(m x k) op(B_b)(k x n) + beta C_b,   b < count
 *
 * with A_b = A[b], B_b = B[b], C_b = C[b] and one shared (transform, extent,
 * leading dimension) triple for the whole batch, exactly as the strided form
 * has.  Each element is an INDEPENDENT gemm - nothing accumulates between
 * elements, every element writes its own C - so a batch is numerically a loop
 * of gemm calls and carries no summation order question of its own.  On the
 * serial fallback it IS that loop, element for element, which is what makes the
 * batched Kronecker product bit-identical to the per term chain it replaces.
 *
 * The op_c pseudo transform (conjugate WITHOUT transpose, which no BLAS or
 * cuBLAS gemm implements - the expression layer resolves it into a conjugated
 * copy before it reaches a backend) is rejected here rather than silently
 * mishandled.
 *
 * RESIDENCY (cuda only).  The strided form asks residency::choose which side of
 * a dual resident allocation its operands live on and, if the answer is the
 * host, runs the same batch through the blas backend on the host mirrors.  A
 * pointer array has no single base pointer to ask about, so the cuda
 * specialisation takes an OPTIONAL description of the contiguous allocations
 * the pointer arrays index into (gemm_ptr_batch_extents).  When it is supplied
 * the dispatch decision costs the same one call it does for a strided batch;
 * when it is not, the decision falls back to scanning the pointer arrays
 * themselves.  Either way the whole thing collapses to a single relaxed atomic
 * load while nothing in the run is host resident, which is every pure device
 * run.
 */
namespace linalg
{

    /**
     * Below this many elements a pointer array batch is issued as a LOOP of
     * plain gemm calls rather than as a batch.
     *
     * A batched call has a fixed cost the loop does not (on cuda, filling and
     * staging the pointer arrays; on blas under MKL, the group descriptor), and
     * a batch of one is not a batch at all.  A node whose sum over terms has
     * two or three members must not be made slower by machinery that exists for
     * nodes with dozens, so below the crossover the primitive does what the
     * unbatched code would have done.  See the cuda specialisation for the
     * measured crossover.
     */
    static constexpr std::size_t ptr_batch_min_count = 4;

    /**
     * The contiguous allocations a gemm_ptr_batch's three pointer arrays index
     * into, for the cuda backend's residency dispatch.  Each is a base pointer
     * and the number of BYTES the batch touches from it, in the same sense as
     * the byte extents every other cuda entry point records (see
     * backends/cuda/host_dispatch.cuh).
     *
     * Default constructed (every base null) means "not described": the cuda
     * specialisation then resolves residency from the pointer arrays directly,
     * which is correct but O(count) rather than O(1).  Ignored entirely by the
     * blas backend, which has no residency to resolve.
     */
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

    /**
     * Backend implementation of gemm_ptr_batch.  Specialised per backend in the
     * same way backend_algebra is - blas here, cuda in
     * backends/gemm_ptr_batch.cuh, which a cuda build includes from
     * linalg/linalg.cuh before anything that could call it.
     */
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
            ASSERT(TRANSA != blas_backend::op_c && TRANSB != blas_backend::op_c, "gemm_ptr_batch does not implement the conjugate-without-transpose pseudo transform.");
            if (count == 0)
            {
                return;
            }
#ifdef USE_MKL
            if (count < ptr_batch_min_count)
            {
                // below the crossover the group form's descriptor is not worth
                // building - see ptr_batch_min_count.  Identical arithmetic
                // either way: independent gemms in the same order.
                for (std::size_t i = 0; i < count; ++i)
                {
                    backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC);
                }
                return;
            }
            // group form, one group: every element shares the transforms, the
            // extents and the leading dimensions, and differs only in operands.
            mkl_extensions::batched_ptr_gemm(TRANSA, TRANSB, M, N, K, ALPHA, const_cast<const T **>(A), LDA, const_cast<const T **>(B), LDB,
                                             BETA, const_cast<T **>(C), LDC, static_cast<typename mkl_extensions::blas_int_type>(count));
#else
#ifdef PARALLELISE_EXTENDED_BLAS
            if (static_cast<int_type>(count) >= K)
            {
                // Same dispatch width, and the same threshold, as
                // backend_algebra<blas_backend>::default_batched_gemm: BLAS is
                // single threaded inside this loop either way.
                linalg::blas_backend::parallel_for(count, linalg::blas_backend::get_internal_dispatch_num_threads(), size_t(0), [&](size_t i, size_t)
                                                   { backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC); });
            }
            else
#endif
            {
                for (std::size_t i = 0; i < count; ++i)
                {
                    backend_algebra<blas_backend>::gemm(TRANSA, TRANSB, M, N, K, ALPHA, A[i], LDA, B[i], LDB, BETA, C[i], LDC);
                }
            }
#endif
        }
    };

    /**
     * C[b] = alpha op(A[b]) op(B[b]) + beta C[b] for b < count, one independent
     * gemm per batch element.
     *
     * :param opA/opB: transforms applied to the two operands, in the backend's
     *                 own spelling (backend::op_n etc).  op_c is rejected.
     * :param m/n/k: the extents of ONE element, column major:
     *               op(A[b]) is m x k, op(B[b]) is k x n, C[b] is m x n.
     * :param lda/ldb/ldc: the leading dimensions of one element, shared by the
     *                     whole batch.
     * :param A/B/C: arrays of `count` pointers each.  On the cuda backend these
     *               are HOST arrays of DEVICE pointers; the specialisation
     *               stages them into device memory itself.
     * :param count: the number of gemms in the batch.  Zero is a no-op.
     * :param extents: optional description of the allocations the pointer
     *                 arrays index into, for the cuda backend's residency
     *                 dispatch; ignored on blas.
     */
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

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GEMM_PTR_BATCH_HPP_
