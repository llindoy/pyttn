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
