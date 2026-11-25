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

#ifndef PYTTN_LINALG_BACKENDS_MKL_WRAPPER_HPP_
#define PYTTN_LINALG_BACKENDS_MKL_WRAPPER_HPP_

#include "blas_wrapper.hpp"

#ifdef USE_MKL
#define MKL_Complex8 std::complex<float>
#define MKL_Complex16 std::complex<double>

#include "mkl_types.h"
#include "mkl.h"

namespace linalg
{
    namespace mkl_extensions
    {
        using blas_int_type = blas::blas_int_type;

        inline CBLAS_TRANSPOSE get_cblas_transpose(char a)
        {
            switch (a)
            {
            case ('N'):
                return CblasNoTrans;
            case ('n'):
                return CblasNoTrans;
            case ('T'):
                return CblasTrans;
            case ('t'):
                return CblasTrans;
            case ('C'):
                return CblasConjTrans;
            case ('c'):
                return CblasConjTrans;
            default:
                RAISE_EXCEPTION("Invalid type");
            };
        }

        inline void gemm3m(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, float ALPHA, const float *A,
                    blas_int_type LDA, const float *B, blas_int_type LDB, float BETA, float *C, blas_int_type LDC)
        {
            blas::gemm(&TRANSA, &TRANSB, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC);
        }

        inline void gemm3m(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, double ALPHA, const double *A,
                    blas_int_type LDA, const double *B, blas_int_type LDB, double BETA, double *C, blas_int_type LDC)
        {
            blas::gemm(&TRANSA, &TRANSB, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC);
        }

        inline void gemm3m(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<float> ALPHA, const std::complex<float> *A,
                    blas_int_type LDA, const std::complex<float> *B, blas_int_type LDB, std::complex<float> BETA, std::complex<float> *C, blas_int_type LDC)
        {
            cgemm3m(&TRANSA, &TRANSB, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC);
        }

        inline void gemm3m(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<double> ALPHA, const std::complex<double> *A,
                    blas_int_type LDA, const std::complex<double> *B, blas_int_type LDB, std::complex<double> BETA, std::complex<double> *C, blas_int_type LDC)
        {
            zgemm3m(&TRANSA, &TRANSB, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC);
        }

        inline void batched_strided_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, float ALPHA, const float *A,
                                  blas_int_type LDA, blas_int_type strideA, const float *B, blas_int_type LDB, blas_int_type strideB, float BETA, float *C, blas_int_type LDC,
                                  blas_int_type strideC, blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_sgemm_batch_strided(CblasColMajor, transa, transb, M, N, K, ALPHA, A, LDA, strideA, B, LDB, strideB, BETA, C, LDC, strideC, batchCount);
        }

        inline void batched_strided_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, double ALPHA, const double *A,
                                  blas_int_type LDA, blas_int_type strideA, const double *B, blas_int_type LDB, blas_int_type strideB, double BETA, double *C, blas_int_type LDC,
                                  blas_int_type strideC, blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_dgemm_batch_strided(CblasColMajor, transa, transb, M, N, K, ALPHA, A, LDA, strideA, B, LDB, strideB, BETA, C, LDC, strideC, batchCount);
        }

        inline void batched_strided_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<float> ALPHA, const std::complex<float> *A,
                                  blas_int_type LDA, blas_int_type strideA, const std::complex<float> *B, blas_int_type LDB, blas_int_type strideB, std::complex<float> BETA, std::complex<float> *C, blas_int_type LDC,
                                  blas_int_type strideC, blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_cgemm_batch_strided(CblasColMajor, transa, transb, M, N, K, reinterpret_cast<const void *>(&ALPHA), reinterpret_cast<const void *>(A), LDA, strideA, reinterpret_cast<const void *>(B), LDB, strideB, reinterpret_cast<const void *>(&BETA), reinterpret_cast<void *>(C), LDC, strideC, batchCount);
        }

        inline void batched_strided_gemm(char TRANSA, char TRANSB, blas_int_type M, blas_int_type N, blas_int_type K, std::complex<double> ALPHA, const std::complex<double> *A,
                                  blas_int_type LDA, blas_int_type strideA, const std::complex<double> *B, blas_int_type LDB, blas_int_type strideB, std::complex<double> BETA, std::complex<double> *C, blas_int_type LDC,
                                  blas_int_type strideC, blas_int_type batchCount)
        {
            CBLAS_TRANSPOSE transa = get_cblas_transpose(TRANSA);
            CBLAS_TRANSPOSE transb = get_cblas_transpose(TRANSB);
            cblas_zgemm_batch_strided(CblasColMajor, transa, transb, M, N, K, reinterpret_cast<const void *>(&ALPHA), reinterpret_cast<const void *>(A), LDA, strideA, reinterpret_cast<const void *>(B), LDB, strideB, reinterpret_cast<const void *>(&BETA), reinterpret_cast<void *>(C), LDC, strideC, batchCount);
        }

    }
}
#else
inline void mkl_set_dynamic(size_t) {}
inline void mkl_set_num_threads(size_t) {}
#endif

#endif // PYTTN_LINALG_BACKENDS_MKL_WRAPPER_HPP_
