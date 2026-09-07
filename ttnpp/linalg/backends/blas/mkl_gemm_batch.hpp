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

#ifndef PYTTN_LINALG_BACKENDS_BLAS_MKL_GEMM_BATCH_HPP_
#define PYTTN_LINALG_BACKENDS_BLAS_MKL_GEMM_BATCH_HPP_

#include "mkl_wrapper.hpp"

/*
 * MKL's POINTER ARRAY batched gemm, cblas_?gemm_batch.
 *
 * mkl_wrapper.hpp already wraps the STRIDED form (cblas_?gemm_batch_strided),
 * which is what backend_algebra<blas_backend>::batched_gemm lowers to.  That
 * form can only express a batch whose per element operands sit at a constant
 * stride from one another, and the batched Kronecker product of Phase G needs
 * one that cannot: the term index and the npre index of a middle mode step are
 * two batch levels with different operand strides (the operator is constant
 * across npre and varies across terms).  The group form below takes an explicit
 * array of pointers per operand instead, with group_count = 1 - one group whose
 * every element shares the same transforms, extents and leading dimensions.
 *
 * Each element of the batch is an INDEPENDENT gemm - MKL makes no statement
 * about the order in which they are issued because there is no accumulation
 * between them (each writes its own C) - so this introduces no summation order
 * question of its own.
 *
 * These are `inline` rather than the bare non-inline definitions the rest of
 * mkl_wrapper.hpp uses, so that the header can be included from more than one
 * translation unit without an ODR violation at link time.
 */
#ifdef USE_MKL

namespace linalg
{
    namespace mkl_extensions
    {

        inline void batched_ptr_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, float ALPHA, const float **A,
                                     blas_int_type LDA, const float **B, blas_int_type LDB, float BETA, float **C, blas_int_type LDC,
                                     blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_sgemm_batch(CblasColMajor, &transa, &transb, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC, 1, &batchCount);
        }

        inline void batched_ptr_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, double ALPHA, const double **A,
                                     blas_int_type LDA, const double **B, blas_int_type LDB, double BETA, double **C, blas_int_type LDC,
                                     blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_dgemm_batch(CblasColMajor, &transa, &transb, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC, 1, &batchCount);
        }

        inline void batched_ptr_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<float> ALPHA, const std::complex<float> **A,
                                     blas_int_type LDA, const std::complex<float> **B, blas_int_type LDB, std::complex<float> BETA, std::complex<float> **C, blas_int_type LDC,
                                     blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_cgemm_batch(CblasColMajor, &transa, &transb, &M, &N, &K, reinterpret_cast<const void *>(&ALPHA), reinterpret_cast<const void **>(A), &LDA,
                              reinterpret_cast<const void **>(B), &LDB, reinterpret_cast<const void *>(&BETA), reinterpret_cast<void **>(C), &LDC, 1, &batchCount);
        }

        inline void batched_ptr_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<double> ALPHA, const std::complex<double> **A,
                                     blas_int_type LDA, const std::complex<double> **B, blas_int_type LDB, std::complex<double> BETA, std::complex<double> **C, blas_int_type LDC,
                                     blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_zgemm_batch(CblasColMajor, &transa, &transb, &M, &N, &K, reinterpret_cast<const void *>(&ALPHA), reinterpret_cast<const void **>(A), &LDA,
                              reinterpret_cast<const void **>(B), &LDB, reinterpret_cast<const void *>(&BETA), reinterpret_cast<void **>(C), &LDC, 1, &batchCount);
        }

    } // namespace mkl_extensions
} // namespace linalg

#endif // USE_MKL

#endif // PYTTN_LINALG_BACKENDS_BLAS_MKL_GEMM_BATCH_HPP_
