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

#ifndef PYTTN_LINALG_BACKENDS_BLAS_BACKEND_ALGEBRA_HPP_
#define PYTTN_LINALG_BACKENDS_BLAS_BACKEND_ALGEBRA_HPP_

#include "../../linalg_forward_decl.hpp"
#include "../../utils/linalg_utils.hpp"
#include "../backend.hpp"

#ifdef USE_MKL
#define blas_set_num_threads(x) mkl_set_num_threads(x)
#else
#define blas_set_num_threads(x)
#endif

#ifdef USE_LIBXSMM
#include <libxsmm.h>
#endif

#include "extended_blas_functions.hpp"
#include "blas_wrapper.hpp"
#include "mkl_wrapper.hpp"
#include "lapack_wrapper.hpp"
#include "blas_backend.hpp"

#include <random>
#include <vector>
#include <tuple>
#include <algorithm>

// fix up the const correctness here
namespace linalg
{
    template <>
    class backend_algebra<blas_backend>
    {
    public:
        using size_type = typename traits<blas_backend>::size_type;
        using index_type = typename traits<blas_backend>::index_type;
        using int_type = typename traits<blas_backend>::int_type;

#ifndef USE_MKL
        using select_type = bool;
#else
        using select_type = int_type;
#endif

    protected:
        template <typename T>
        struct eCop
        {
            inline T operator()(const T &a) { return a; }
        };
        template <typename T>
        struct eCop<std::complex<T>>
        {
            inline std::complex<T> operator()(const std::complex<T> &a) { return conj(a); }
        };
        template <typename T>
        struct eNop
        {
            inline T operator()(const T &a) { return a; }
        };

    public:
        using transform_type = char;
        static constexpr transform_type op_n = 'N';
        static constexpr transform_type op_t = 'T';
        static constexpr transform_type op_h = 'C';
        static constexpr transform_type op_c = 'I';

    public:
        template <typename T>
        static inline bool is_equal(const T *a, const T *b, size_type n) { return std::equal(a, a + n, b); }

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type vector_scalar_product(size_t N, T A, const T *X, size_t INCX, T *Y, size_t INCY)
        {
            if (A != T(1.0))
            {
                for (size_type i = 0; i < N; ++i)
                {
                    Y[i * INCY] = A * X[i * INCX];
                }
            }
            else
            {
                for (size_type i = 0; i < N; ++i)
                {
                    Y[i * INCY] = X[i * INCX];
                }
            }
        }

        // implementations of the various linear algebra operations required.
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type axpy(int_type N, T A, const T *X, int_type INCX, T *Y, int_type INCY) { blas::axpy(&N, &A, X, &INCX, Y, &INCY); }

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type scal(int_type N, T A, T *X, int_type INCX) { blas::scal(&N, &A, X, &INCX); }

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, T>::type dot(bool _conj, int_type N, const T *X, int_type INCX, const T *Y, int_type INCY)
        {
            // A unit stride X is an N x 1 column-major matrix, so X^H Y is one gemv, which uses the
            // library's vectorised kernel and avoids the Fortran complex dot return convention.
            if (INCX == 1 && N >= 64)
            {
                T ret(0);
                gemv(_conj ? blas_backend::op_h : blas_backend::op_t, N, int_type(1), T(1), X, N, Y, INCY, T(0), &ret, int_type(1));
                return ret;
            }
            if (!_conj)
            {
                return eblas_kernels::dot(N, X, INCX, Y, INCY);
            }
            else
            {
                return eblas_kernels::conj_dot(N, X, INCX, Y, INCY);
            }
        }

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, T>::type trace(int_type N, const T *X, int_type INCX) { return eblas_kernels::trace(N, X, INCX); }

        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        gemv(transform_type TRANSA, int_type M, int_type N, T ALPHA, const T *A, int_type LDA, const T *X, int_type INCX, T BETA, T *Y, int_type INCY)
        {
            blas::gemv(&TRANSA, &M, &N, &ALPHA, A, &LDA, X, &INCX, &BETA, Y, &INCY);
        }

    protected:
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        default_gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A, int_type LDA, const T *B, int_type LDB, T BETA, T *C, int_type LDC)
        {
#if defined(USE_MKL) && defined(USE_GEMM3M)
            mkl_extensions::gemm3m(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC);
#else
            blas::gemm(&TRANSA, &TRANSB, &M, &N, &K, &ALPHA, A, &LDA, B, &LDB, &BETA, C, &LDC);
#endif
        }

    public:
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A, int_type LDA, const T *B, int_type LDB, T BETA, T *C, int_type LDC)
        {
            // currently we do not bother support libxsmm as it currently doesn't treat complex matrices.  If this is added in the future it will potentially
            // be worth using it, the majority of the matrix operations involved are small matri operations and this could therefore benefit significantly
            // from LIBXSMM
#ifdef USE_LIBXSMM
            // if we are in one of the regimes
            if (ALPHA == T(1) && BETA == T(0) && TRANSA == op_n)
            {
#ifdef USE_OPENMP
                // libxsmm_gemm_omp()
#else
                // libxsmm_gemm()
#endif
            }
            else
            {
                default_gemm(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC);
            }
#else
            default_gemm(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC);
#endif
        }

    protected:
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        default_batched_gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A,
                             int_type LDA, size_t strideA, const T *B, int_type LDB, size_t strideB, T BETA, T *C, int_type LDC,
                             size_t strideC, size_t batchCount)
        {
#ifdef USE_MKL
            // MKL's strided batched gemm misses the small-matrix fast path a direct gemm call takes,
            // costing ~4x more per product on tiny matrices, so only large enough products go to it.
            if (static_cast<size_t>(M) * static_cast<size_t>(N) * static_cast<size_t>(K) >= mkl_batched_gemm_min_work())
            {
                // here we perform the batched_gemm using the MKL implementation of it.  Due to the fact that we are attempting to keep all of the operations consistent with a column major
                // representation we need to specify that the matrices are in column major order
                mkl_extensions::batched_strided_gemm(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, strideA, B, LDB, strideB, BETA, C, LDC, strideC, batchCount);
                return;
            }
#endif
#ifdef PARALLELISE_EXTENDED_BLAS
            if (static_cast<int_type>(batchCount) >= K)
            {
                // Internal utility dispatch width, deliberately NOT the vendor
                // BLAS thread count (which this loop's scoped_single_thread
                // guard collapses to 1 anyway while these threads run).
                linalg::blas_backend::parallel_for(batchCount, linalg::blas_backend::get_internal_dispatch_num_threads(), size_t(0), [&](size_t i, size_t)
                {
                    gemm(TRANSA, TRANSB, M, N, K, ALPHA, A + i * strideA, LDA, B + i * strideB, LDB, BETA, C + i * strideC, LDC);
                });
            }
            else
#endif
            {
                for (size_t i = 0; i < batchCount; ++i)
                {
                    gemm(TRANSA, TRANSB, M, N, K, ALPHA, A + i * strideA, LDA, B + i * strideB, LDB, BETA, C + i * strideC, LDC);
                }
            }
        }

    public:
        // The smallest product (M*N*K) handed to MKL's strided batched gemm; smaller batches loop
        // over plain gemm.
        static size_t &mkl_batched_gemm_min_work()
        {
            static size_t work = 32768;
            return work;
        }

        // batched matrix matrix product
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        batched_gemm(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A,
                     int_type LDA, size_t strideA, const T *B, int_type LDB, size_t strideB, T BETA, T *C, int_type LDC,
                     size_t strideC, size_t batchCount)
        {
            // currently we do not bother support libxsmm as it currently doesn't treat complex matrices.  If this is added in the future it will potentially
            // be worth using it, the majority of the matrix operations involved are small matri operations and this could therefore benefit significantly
            // from LIBXSMM
#ifdef USE_LIBXSMM
            // if we are in one of the regimes
            if (ALPHA == T(1) && BETA == T(0) && TRANSA == op_n)
            {
#ifdef USE_OPENMP
                // libxsmm_gemm_batch_omp()
#else
                // libxsmm_gemm_bath()
#endif
            }
            else
            {
                default_batched_gemm(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, strideA, B, LDB, strideB, BETA, C, LDC, strideC, batchCount);
            }
#else
            default_batched_gemm(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, strideA, B, LDB, strideB, BETA, C, LDC, strideC, batchCount);
#endif
        }

        // rank 3-rank 3 to rank 2 tensor contraction implementation
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type
        outer_contract(transform_type TRANSA, transform_type TRANSB, int_type M, int_type N, int_type K, T ALPHA, const T *A,
                       int_type LDA, size_t strideA, const T *B, int_type LDB, size_t strideB, T BETA, T * /*C*/, int_type LDC,
                       size_t /*strideC*/, size_t batchCount, T *res)
        {
            for (size_t i = 0; i < batchCount; ++i)
            {
                gemm(TRANSA, TRANSB, M, N, K, ALPHA, A + i * strideA, LDA, B + i * strideB, LDB, BETA, res, LDC);
                BETA = 1.0;
            }
        }

        // complex conjugation of array
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<T>::value, void>::type complex_conjugate(int_type /*size*/, const T *const /*X*/, T *const /*Y*/) {}
        template <typename T>
        static inline typename std::enable_if<is_valid_value_type<std::complex<T>>::value, void>::type complex_conjugate(int_type size, const std::complex<T> *const X, std::complex<T> *const Y)
        {
            for (int_type i = 0; i < size; ++i)
            {
                Y[i] = conj(X[i]);
            }
        }

        // function for copying between two dense buffers
        template <typename T>
        static inline void copy(const T *src, size_type n, T *dest) { std::copy_n(src, n, dest); }

        template <typename T>
        static inline void rank_3_strided_copy(const T *src, size_type n1, size_type n2, size_type n3, T *dest, size_type n4)
        {
            for (size_type i = 0; i < n1; ++i)
            {
                for (size_type j = 0; j < n2; ++j)
                {
                    for (size_type k = 0; k < n3; ++k)
                    {
                        dest[(i * n4 + j) * n3 + k] = src[(i * n2 + j) * n3 + k];
                    }
                }
            }
        }

        template <typename T>
        static inline void rank_3_strided_append(const T *pad, size_type n1, size_type n2, size_type n3, size_type iadd, T *dest, size_type n4)
        {
            for (size_type i = 0; i < n1; ++i)
            {
                for (size_type j = 0; j < iadd; ++j)
                {
                    size_type aj = j + n2;
                    for (size_type k = 0; k < n3; ++k)
                    {
                        dest[(i * n4 + aj) * n3 + k] = pad[(j * n1 + i) * n3 + k];
                    }
                }
            }
        }

        template <typename T>
        static inline void assign(const T *src, size_type n, T *dest, T beta = T(0))
        {
            if (beta == T(0))
            {
                copy(src, n, dest);
            }
            else
            {
                for (size_type i = 0; i < n; ++i)
                {
                    dest[i] = beta * dest[i] + src[i];
                }
            }
        }

        template <typename T>
        static inline void assign_real_to_complex(const T *src, size_type n, T *dest, T beta = T(0))
        {
            if (beta == T(0))
            {
                for (size_type i = 0; i < n; ++i)
                {
                    dest[i] = std::complex<T>(src[i], 0.0);
                }
            }
            else
            {
                for (size_type i = 0; i < n; ++i)
                {
                    dest[i] = beta * src[i] + std::complex<T>(src[i], 0.0);
                }
            }
        }

        template <typename T>
        static inline void addition_assign(const T *src, size_type n, T *dest)
        {
            for (size_type i = 0; i < n; ++i)
            {
                dest[i] += src[i];
            }
        }

        template <typename T>
        static inline void subtraction_assign(const T *src, size_type n, T *dest)
        {
            for (size_type i = 0; i < n; ++i)
            {
                dest[i] -= src[i];
            }
        }

        template <typename T>
        static inline void copy_real_to_complex(const T *src, size_type n, std::complex<T> *dest)
        {
            for (size_type i = 0; i < n; ++i)
            {
                dest[i] = std::complex<T>(src[i], 0.0);
            }
        }

        template <typename T>
        static inline void addition_assign_real_to_complex(const T *src, size_type n, std::complex<T> *dest)
        {
            for (size_type i = 0; i < n; ++i)
            {
                dest[i] += std::complex<T>(src[i], 0.0);
            }
        }

        template <typename T>
        static inline void subtraction_assign_real_to_complex(const T *src, size_type n, std::complex<T> *dest)
        {
            for (size_type i = 0; i < n; ++i)
            {
                dest[i] -= std::complex<T>(src[i], 0.0);
            }
        }
        template <typename T, typename Func, typename... Args>
        static void func_fill_1(T *res, size_type m, Func &&f, Args &&...args)
        {
            for (size_type i = 0; i < m; ++i)
            {
                CALL_AND_HANDLE(res[i] = std::forward<Func>(f)(i, std::forward<Args>(args)...), "Failed to fill 1d tensor array from functor.");
            }
        }

        template <typename T, typename Func, typename... Args>
        static void func_fill_2(T *res, size_type m, size_type n, Func &&f, Args &&...args)
        {
            for (size_type i = 0; i < m; ++i)
            {
                size_type ind = i * n;
                for (size_type j = 0; j < n; ++j)
                {
                    CALL_AND_HANDLE(res[ind + j] = std::forward<Func>(f)(i, j, std::forward<Args>(args)...), "Failed to fill 2d tensor array from functor.");
                }
            }
        }

        template <typename T, typename Func, typename... Args>
        static void func_fill_3(T *res, size_type m, size_type n, size_type o, Func &&f, Args &&...args)
        {
            for (size_type i = 0; i < m; ++i)
            {
                size_type ind = i * n;
                for (size_type j = 0; j < n; ++j)
                {
                    size_type ind2 = (ind + j) * o;
                    for (size_type k = 0; k < o; ++k)
                    {
                        CALL_AND_HANDLE(res[ind2 + k] = std::forward<Func>(f)(i, j, k, std::forward<Args>(args)...), "Failed to fill 3d tensor array from functor.");
                    }
                }
            }          
        }


        template <typename T>
        static inline void copy_matrix_subblock(size_type m1, size_type n1, const T *src, size_type lda, T *dest, size_type ldb)
        {
            for (size_t i = 0; i < m1; ++i)
            {
                for (size_t j = 0; j < n1; ++j)
                {
                    dest[i * ldb + j] = src[i * lda + j];
                }
            }
        }

        template <typename T>
        static inline void fill_matrix_block(const T *src, size_type m1, size_type n1, T *dest, size_type m2, size_type n2)
        {
            ASSERT(n1 <= n2 && m1 <= m2, "fill_block call failed.  The subblock is larger than the full matrix.");
            for (size_t i = 0; i < m1; ++i)
            {
                for (size_t j = 0; j < n1; ++j)
                {
                    dest[i * n2 + j] = src[i * n1 + j];
                }
                for (size_t j = n1; j < n2; ++j)
                {
                    dest[i * n2 + j] = T(0);
                }
            }
            for (size_t i = m1; i < m2; ++i)
            {
                for (size_t j = 0; j < n2; ++j)
                {
                    dest[i * n2 + j] = T(0);
                }
            }
        }

        template <typename T, size_t D>
        static inline void set_tensor_block(const T* src, const std::array<size_type, D>& src_dims, T* dest, const std::array<size_type, D>& dest_dims, const std::array<size_type, D>& skip)
        {
            size_type n_to_add = 1;
            for(size_type i = 0; i < D; ++i)
            {
                ASSERT(src_dims[i] + skip[i] <= dest_dims[i], "fill tensor block call failed.  The sublock cannot fit in the location specified");
                n_to_add *= src_dims[i];
            }

            //set up an array of the indices
            std::array<size_type, D> index;
            std::fill(index.begin(), index.end(), 0);

            std::array<size_type, D> dest_stride;
            std::fill(dest_stride.begin(), dest_stride.end(), 1);
            for(size_type k = 1; k < D; ++k)
            {
                size_type kd = D-(k+1);
                dest_stride[kd] = dest_stride[kd+1]*dest_dims[kd+1];
            }


            //now iterate over the source dims array
            for(size_type ind = 0; ind < n_to_add; ++ind)
            {
                size_type dest_index = 0;
                for(size_type k = 0; k < D; ++k)
                {
                    size_type kd = D-(k+1);
                    dest_index += (index[kd]+skip[kd])*dest_stride[kd];
                }

                dest[dest_index] = src[ind];

                //now advance the current index in the tensor
                if(ind+1 != n_to_add)
                {
                    bool update_index = true;
                    for(size_type k = 0; k < D && update_index; ++k)
                    {
                        size_type kd = D-(k+1);
                        index[kd] += 1;
                        if (index[kd] < src_dims[kd])
                        {
                            update_index = false;
                        }
                        else
                        {
                            index[kd] = 0;
                            update_index = true;
                        }
                    }
                }
            }
            for(size_t i = 0; i < D; ++i)
            {
                ASSERT(index[i]+1 == src_dims[i], "Something when wrong when setting tensor block.");
            }
        }

        //arbitrary-rank fallback for D beyond whatever compile-time dispatch the caller maintains -
        //src_dims/dest_dims/skip are ordinary host arrays of runtime length D.  Used when D exceeds
        //the range a caller is willing to instantiate the templated, compile-time-D overload above for.
        template <typename T>
        static inline void set_tensor_block(const T* src, const size_type* src_dims, T* dest, const size_type* dest_dims, const size_type* skip, size_type D)
        {
            size_type n_to_add = 1;
            for(size_type i = 0; i < D; ++i)
            {
                ASSERT(src_dims[i] + skip[i] <= dest_dims[i], "fill tensor block call failed.  The sublock cannot fit in the location specified");
                n_to_add *= src_dims[i];
            }

            //set up an array of the indices
            std::vector<size_type> index(D, 0);

            std::vector<size_type> dest_stride(D, 1);
            for(size_type k = 1; k < D; ++k)
            {
                size_type kd = D-(k+1);
                dest_stride[kd] = dest_stride[kd+1]*dest_dims[kd+1];
            }

            //now iterate over the source dims array
            for(size_type ind = 0; ind < n_to_add; ++ind)
            {
                size_type dest_index = 0;
                for(size_type k = 0; k < D; ++k)
                {
                    size_type kd = D-(k+1);
                    dest_index += (index[kd]+skip[kd])*dest_stride[kd];
                }

                dest[dest_index] = src[ind];

                //now advance the current index in the tensor
                if(ind+1 != n_to_add)
                {
                    bool update_index = true;
                    for(size_type k = 0; k < D && update_index; ++k)
                    {
                        size_type kd = D-(k+1);
                        index[kd] += 1;
                        if (index[kd] < src_dims[kd])
                        {
                            update_index = false;
                        }
                        else
                        {
                            index[kd] = 0;
                            update_index = true;
                        }
                    }
                }
            }
            for(size_t i = 0; i < D; ++i)
            {
                ASSERT(index[i]+1 == src_dims[i], "Something when wrong when setting tensor block.");
            }
        }

        template <typename T>
        static inline void fill_matrix_upper_triangle(const T *src, size_type m1, size_type n1, T *dest, size_type m2, size_type n2)
        {
            ASSERT(n1 <= n2 && m1 <= m2, "fill_block call failed.  The subblock is larger than the full matrix.");
            for (size_t i = 0; i < m1; ++i)
            {
                for (size_t j = 0; j < n1; ++j)
                {
                    dest[i * n2 + j] = src[i * n1 + j];
                }
                for (size_t j = n1; j < n2; ++j)
                {
                    dest[i * n2 + j] = T(0);
                }
            }
            for (size_t i = m1; i < m2; ++i)
            {
                for (size_t j = 0; j < n2; ++j)
                {
                    dest[i * n2 + j] = T(0);
                }
            }
        }

        /*
         * Host analogues of the cuda backend's scatter_accumulate_block /
         * scatter_accumulate_dense_block.
         *
         * The blas path of sop_ttn_contraction.hpp does this work itself, in
         * add_block / add_dense_block, over tensor objects rather than raw
         * buffers.  These are the same index algebra expressed against the same
         * (buffer, dims, strides) signature as the cuda entry points, so that
         * the cuda backend's host dispatch has a same-named function to call
         * when the terms are host resident; see cuda_kernels.cuh's
         * scatter_accumulate_block for the derivation of the index.
         *
         * Both ACCUMULATE into Bv: different terms can legitimately target the
         * same destination element.  On the host that is a plain +=, since the
         * loop is single threaded (the parallelism in the blas path is over
         * whole nodes, not over the terms of one node).
         */
        template <typename T>
        static inline void scatter_accumulate_block(const T &lcoeff, size_type coeff_index, const T *Ai, size_type Ai_rows, size_type Ai_cols, T *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dest_stride)
        {
            const size_type N = Adims.size() - 1;
            std::vector<size_type> coord(N, 0);
            for (size_type ad = 0; ad < Ai_rows; ++ad)
            {
                // ad unravelled over Adims[0..N-1], last axis fastest
                size_type tmp = ad;
                for (size_type id = 0; id < N; ++id)
                {
                    const size_type d = N - 1 - id;
                    coord[d] = tmp % Adims[d];
                    tmp /= Adims[d];
                }
                size_type base = coeff_index;
                for (size_type d = 0; d < N; ++d)
                {
                    base += coord[d] * dest_stride[d];
                }
                for (size_type ah = 0; ah < Ai_cols; ++ah)
                {
                    Bv[base + ah * dest_stride[N]] += lcoeff * Ai[ad * Ai_cols + ah];
                }
            }
        }

        template <typename T>
        static inline void scatter_accumulate_dense_block(const T &rcoeff, size_type base0, const T *Ai, size_type Ai_rows, size_type Ai_cols, const T *w, size_type nrows, size_type dw, T *Bv, const std::vector<size_type> &Adims, const std::vector<size_type> &dense_dims, const std::vector<size_type> &dest_stride)
        {
            const size_type N = Adims.size() - 1;
            ASSERT(dense_dims.size() == N, "Failed to scatter the dense section.  The dense block's child dimensions do not match the node's number of children.");
            if (nrows == 0 || dw == 0 || Ai_rows == 0 || Ai_cols == 0)
            {
                return;
            }

            // ad -> its contribution to the destination index, hoisted out of
            // the (flat, o) loops exactly as add_dense_block's adoff is
            std::vector<size_type> adoff(Ai_rows, 0);
            for (size_type ad = 0; ad < Ai_rows; ++ad)
            {
                size_type tmp = ad;
                size_type s = 0;
                for (size_type id = 0; id < N; ++id)
                {
                    const size_type d = N - 1 - id;
                    s += (tmp % Adims[d]) * dest_stride[d];
                    tmp /= Adims[d];
                }
                adoff[ad] = s;
            }

            for (size_type flat = 0; flat < nrows; ++flat)
            {
                size_type tmp = flat;
                size_type cbase = 0;
                for (size_type id = 0; id < N; ++id)
                {
                    const size_type d = N - 1 - id;
                    cbase += (tmp % dense_dims[d]) * Adims[d] * dest_stride[d];
                    tmp /= dense_dims[d];
                }
                const T *wrow = w + flat * dw;
                for (size_type o = 0; o < dw; ++o)
                {
                    const T wv = rcoeff * wrow[o];
                    if (wv == T(0))
                    {
                        continue;
                    }
                    for (size_type ad = 0; ad < Ai_rows; ++ad)
                    {
                        T *dst = Bv + (base0 + cbase + adoff[ad] + o * Ai_cols);
                        const T *arow = Ai + ad * Ai_cols;
                        for (size_type ah = 0; ah < Ai_cols; ++ah)
                        {
                            dst[ah] += wv * arow[ah];
                        }
                    }
                }
            }
        }

        // functions for copying
    public:
        // all for use of mkl implementation of the sparse matrix multiplications

        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmv(bool conjA, bool conjB, int_type m, int_type n, T1 alpha, const T2 *A, int_type inca, const T3 *X, int_type incx, T4 beta, T5 *Y, int_type incy)
        {
            ASSERT(m >= 0 && n >= 0 && inca >= 0 && incx >= 0 && incy >= 0, "dgmv Call Failed. Input indices must all be positive.");
            if (conjA)
            {
                if (conjB)
                {
                    eblas_kernels::elementwise_multiplication(m, alpha, A, inca, X, incx, beta, Y, incy, eCop<T2>(), eCop<T3>());
                }
                else
                {
                    eblas_kernels::elementwise_multiplication(m, alpha, A, inca, X, incx, beta, Y, incy, eCop<T2>(), eNop<T3>());
                }
            }
            else
            {
                if (conjB)
                {
                    eblas_kernels::elementwise_multiplication(m, alpha, A, inca, X, incx, beta, Y, incy, eNop<T2>(), eCop<T3>());
                }
                else
                {
                    eblas_kernels::elementwise_multiplication(m, alpha, A, inca, X, incx, beta, Y, incy, eNop<T2>(), eNop<T3>());
                }
            }
            // now pad the remaining elements of Y with 0 zeros
            for (size_t i = m; i < static_cast<size_t>(n); ++i)
            {
                Y[i * incy] = T5(0);
            }
        }

    public:
        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmm(bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
        {
            if (sizeof(T5) <= sizeof(float))
            {
                dgmm_kernel_selector(6, 6, sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
            }
            else if (sizeof(T5) <= sizeof(double))
            {
                dgmm_kernel_selector(5, 5, sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
            }
            else
            {
                dgmm_kernel_selector(4, 4, sparse_left, opA, opB, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc);
            }
        }

    private:
        // helper functions for selecting the block size used for the dgmm call if the dense matrix must be transposed to evaluate the kernel.
        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        static inline void dgmm_kernel_selector(size_t MDMi, size_t MDNi, bool sparse_left, transform_type opA, transform_type opB, size_type m, size_type n, size_type k, T1 alpha, const T2 *A, size_type inca, const T3 *B, size_type ldb, T4 beta, T5 *C, size_type ldc)
        {
            bool conjA = false;
            bool conjB = false;
            bool transDense = false;

            size_t TDM = 1 << MDMi;
            if (m == 1)
            {
                TDM = 1;
            }
            else
            {
                while (m < TDM)
                {
                    TDM = TDM >> 1;
                }
            }
            size_t TDN = 1 << MDNi;
            if (n == 1)
            {
                TDN = 1;
            }
            else
            {
                while (n < TDN)
                {
                    TDN = TDN >> 1;
                }
            }

            if (sparse_left)
            {
                if (opA == op_c || opA == op_h)
                {
                    conjA = true;
                }
                if (opB == op_c || opB == op_h)
                {
                    conjB = true;
                }
                if (opB == op_t || opB == op_h)
                {
                    transDense = true;
                }

                if (!transDense)
                {
                    if (conjA && conjB)
                    {
                        eblas_kernels::dgm_dm_m::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eCop<T2>(), eCop<T3>());
                    }
                    else if (conjA && !conjB)
                    {
                        eblas_kernels::dgm_dm_m::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eCop<T2>(), eNop<T3>());
                    }
                    else if (!conjA && conjB)
                    {
                        eblas_kernels::dgm_dm_m::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eNop<T2>(), eCop<T3>());
                    }
                    else
                    {
                        eblas_kernels::dgm_dm_m::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eNop<T2>(), eNop<T3>());
                    }
                }
                else
                {
                    if (conjA && conjB)
                    {
                        eblas_kernels::dgm_dm_mt::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eCop<T2>(), eCop<T3>());
                    }
                    else if (conjA && !conjB)
                    {
                        eblas_kernels::dgm_dm_mt::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eCop<T2>(), eNop<T3>());
                    }
                    else if (!conjA && conjB)
                    {
                        eblas_kernels::dgm_dm_mt::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eNop<T2>(), eCop<T3>());
                    }
                    else
                    {
                        eblas_kernels::dgm_dm_mt::eval(TDM, TDN, m, n, k, alpha, A, inca, B, ldb, beta, C, ldc, eNop<T2>(), eNop<T3>());
                    }
                }
            }
            // if the sparse matrix is on the right then we need to call the dm_dgm_m? kernels
            else
            {
                if (opB == op_c || opB == op_h)
                {
                    conjA = true;
                }
                if (opA == op_c || opA == op_h)
                {
                    conjB = true;
                }
                if (opA == op_t || opA == op_h)
                {
                    transDense = true;
                }

                if (!transDense)
                {
                    if (conjA && conjB)
                    {
                        eblas_kernels::dm_dgm_m::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eCop<T3>(), eCop<T2>());
                    }
                    else if (conjA && !conjB)
                    {
                        eblas_kernels::dm_dgm_m::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eCop<T3>(), eNop<T2>());
                    }
                    else if (!conjA && conjB)
                    {
                        eblas_kernels::dm_dgm_m::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eNop<T3>(), eCop<T2>());
                    }
                    else
                    {
                        eblas_kernels::dm_dgm_m::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eNop<T3>(), eNop<T2>());
                    }
                }
                else
                {
                    if (conjA && conjB)
                    {
                        eblas_kernels::dm_dgm_mt::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eCop<T3>(), eCop<T2>());
                    }
                    else if (conjA && !conjB)
                    {
                        eblas_kernels::dm_dgm_mt::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eCop<T3>(), eNop<T2>());
                    }
                    else if (!conjA && conjB)
                    {
                        eblas_kernels::dm_dgm_mt::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eNop<T3>(), eCop<T2>());
                    }
                    else
                    {
                        eblas_kernels::dm_dgm_mt::eval(TDM, TDN, m, n, k, alpha, B, ldb, A, inca, beta, C, ldc, eNop<T3>(), eNop<T2>());
                    }
                }
            }
        }

    public:
        /*
         * y = alpha * op(A)^T x + beta * y for a CSR matrix A, with op the
         * identity or complex conjugation.
         *
         * eblas_kernels::csrmv walks A by row and so can only form A x; the
         * transposed product needs the opposite traversal - each stored element
         * scatters into y[colind] rather than gathering into y[row] - which is
         * why it is a separate loop rather than a flag on that kernel.  A is
         * m x n, so op(A)^T is n x m: x has m entries and y has n.
         */
        template <typename T, typename OPA, typename OPB>
        static inline void csrmv_transposed(int_type m, int_type n, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy, OPA &&opa, OPB &&opb)
        {
            if (beta == T(0))
            {
                for (int_type i = 0; i < n; ++i)
                {
                    Y[i * incy] = T(0);
                }
            }
            else if (beta != T(1))
            {
                for (int_type i = 0; i < n; ++i)
                {
                    Y[i * incy] *= beta;
                }
            }

            for (int_type r = 0; r < m; ++r)
            {
                const T xr = alpha * opb(X[r * incx]);
                if (xr == T(0))
                {
                    continue;
                }
                for (int k = rowptr[r]; k < rowptr[r + 1]; ++k)
                {
                    Y[static_cast<int_type>(colind[k]) * incy] += opa(A[k]) * xr;
                }
            }
        }

        template <typename T>
        static inline void csrmv(transform_type opA, bool /* conjB */, int_type m, int_type n, size_type /*nnz*/, T alpha, const T *A, const int *rowptr, const int *colind, const T *X, int_type incx, T beta, T *Y, int_type incy)
        {
            if (opA == op_t || opA == op_h)
            {
                // real values, so conjugation is the identity either way
                CALL_AND_RETHROW(csrmv_transposed(m, n, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const T &a)
                                                  { return a; }, [](const T &a)
                                                  { return a; }));
                return;
            }
            eblas_kernels::csrmv::eval(m, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const T &a)
                                       { return a; }, [](const T &a)
                                       { return a; });
        }

        template <typename T>
        static inline void csrmv(transform_type opA, bool conjB, int_type m, int_type n, size_type /*nnz*/, std::complex<T> alpha, const std::complex<T> *A, const int *rowptr, const int *colind, const std::complex<T> *X, int_type incx, std::complex<T> beta, std::complex<T> *Y, int_type incy)
        {
            using ct = std::complex<T>;
            if (opA == op_t || opA == op_h)
            {
                // op_h conjugates A as well as transposing it; op_t does not
                const bool conjA = (opA == op_h);
                if (conjA)
                {
                    if (conjB)
                    {
                        CALL_AND_RETHROW(csrmv_transposed(m, n, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const ct &a)
                                                          { return conj(a); }, [](const ct &a)
                                                          { return conj(a); }));
                    }
                    else
                    {
                        CALL_AND_RETHROW(csrmv_transposed(m, n, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const ct &a)
                                                          { return conj(a); }, [](const ct &a)
                                                          { return a; }));
                    }
                }
                else
                {
                    if (conjB)
                    {
                        CALL_AND_RETHROW(csrmv_transposed(m, n, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const ct &a)
                                                          { return a; }, [](const ct &a)
                                                          { return conj(a); }));
                    }
                    else
                    {
                        CALL_AND_RETHROW(csrmv_transposed(m, n, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const ct &a)
                                                          { return a; }, [](const ct &a)
                                                          { return a; }));
                    }
                }
                return;
            }
            if (opA == op_c)
            {
                if (conjB)
                {
                    eblas_kernels::csrmv::eval(m, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const std::complex<T> &a)
                                               { return conj(a); }, [](const std::complex<T> &a)
                                               { return conj(a); });
                }
                else
                {
                    eblas_kernels::csrmv::eval(m, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const std::complex<T> &a)
                                               { return conj(a); }, [](const std::complex<T> &a)
                                               { return a; });
                }
            }
            else
            {
                if (conjB)
                {
                    eblas_kernels::csrmv::eval(m, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const std::complex<T> &a)
                                               { return a; }, [](const std::complex<T> &a)
                                               { return conj(a); });
                }
                else
                {
                    eblas_kernels::csrmv::eval(m, alpha, A, rowptr, colind, X, incx, beta, Y, incy, [](const std::complex<T> &a)
                                               { return a; }, [](const std::complex<T> &a)
                                               { return a; });
                }
            }
        }

    public:
        template <typename T>
        static inline void csrmm(bool opres, transform_type opA, transform_type opB, size_type m, size_type n, size_type /*k*/, size_type /*nnz*/, T alpha, const T *A, const int *rowptr, const int *colind, const T *B, size_type ldb, T beta, T *C, size_type ldc)
        {
            csrmm_kernel_selector<5, 5>(opres, opA, opB, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, [](const T &a)
                                        { return a; }, [](const T &a)
                                        { return a; });
        }

        template <typename T>
        static inline void csrmm(bool opres, transform_type opA, transform_type opB, size_type m, size_type n, size_type /*k*/, size_type /*nnz*/, std::complex<T> alpha, const std::complex<T> *A, const int *rowptr, const int *colind, const std::complex<T> *B, size_type ldb, std::complex<T> beta, std::complex<T> *C, size_type ldc)
        {
            csrmm_kernel_selector<4, 4>(opres, opA, opB, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, [](const std::complex<T> &a)
                                        { return conj(a); }, [](const std::complex<T> &a)
                                        { return a; });
        }

    private:
        template <typename Func, bool trans_res>
        struct csrmm_kernel_launcher
        {
            template <typename T, typename COP, typename NOP>
            static inline void launch(size_type TDM, size_type TDN, size_type m, size_type n, T alpha, const T *A, const int *rowptr, const int *colind, const T *B, size_type ldb, T beta, T *C, size_type ldc, COP &&conj_op, NOP &&none_op, bool conjA, bool conjB)
            {
                if (conjA)
                {
                    if (conjB)
                    {
                        Func::template eval<trans_res>(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<COP>(conj_op));
                    }
                    else
                    {
                        Func::template eval<trans_res>(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<NOP>(none_op));
                    }
                }
                else
                {
                    if (conjB)
                    {
                        Func::template eval<trans_res>(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<NOP>(none_op), std::forward<COP>(conj_op));
                    }
                    else
                    {
                        Func::template eval<trans_res>(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<NOP>(none_op), std::forward<NOP>(none_op));
                    }
                }
            }
        };

        // helper functions for selecting the block size used for the csrmm call if the dense matrix must be transposed to evaluate the kernel.
        template <size_t MDMi, size_t MDNi, typename T, typename COP, typename NOP>
        static inline void csrmm_kernel_selector(bool transRes, transform_type opA, transform_type opB, size_type m, size_type n, T alpha, const T *A, const int *rowptr, const int *colind, const T *B, size_type ldb, T beta, T *C, size_type ldc, COP &&conj_op, NOP &&none_op)
        {
            ASSERT(opA == op_c || opA == op_n, "csr matrix matrix multiplication kernel cannot handle a transposed csr matrix.");
            bool conjA = (opA == op_c);
            bool conjB = (opB == op_h || opB == op_c);

            bool transDense = (opB == op_h || opB == op_t);

            constexpr size_type MAXDIM_M = 1 << MDMi;
            constexpr size_type MAXDIM_N = 1 << MDNi;
            size_type TDM = MAXDIM_M;
            if (m == 1)
            {
                TDM = 1;
            }
            else
            {
                while (m < TDM)
                {
                    TDM = TDM >> 1;
                }
            }
            size_type TDN = MAXDIM_N;
            if (n == 1)
            {
                TDN = 1;
            }
            else
            {
                while (n < TDN)
                {
                    TDN = TDN >> 1;
                }
            }

            if (transDense)
            {
                using eval_type = eblas_kernels::csr_dm_mt<MAXDIM_M, MAXDIM_N>;
                if (transRes)
                {
                    csrmm_kernel_launcher<eval_type, true>::launch(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<NOP>(none_op), conjA, conjB);
                }
                else
                {
                    csrmm_kernel_launcher<eval_type, false>::launch(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<NOP>(none_op), conjA, conjB);
                }
            }
            else
            {
                using eval_type = eblas_kernels::csr_dm_m<MAXDIM_M, MAXDIM_N>;
                if (transRes)
                {
                    csrmm_kernel_launcher<eval_type, true>::launch(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<NOP>(none_op), conjA, conjB);
                }
                else
                {
                    csrmm_kernel_launcher<eval_type, false>::launch(TDM, TDN, m, n, alpha, A, rowptr, colind, B, ldb, beta, C, ldc, std::forward<COP>(conj_op), std::forward<NOP>(none_op), conjA, conjB);
                }
            }
        }

        // #ifndef USE_MKL
    private:
        template <int_type MAX_M, int_type MIN_M, typename... Args>
        static inline void itranspose_kps(int_type m, Args &&...args)
        {
            if (MAX_M == MIN_M || m > MAX_M)
            {
                eblas_kernels::itranspose<MAX_M>::eval(m, std::forward<Args>(args)...);
                ;
            }
            else
            {
                itranspose_kps<MAX_M / 2, MIN_M>(m, std::forward<Args>(args)...);
            }
        }

    public:
        template <typename T>
        static inline void itranspose(bool _conj, int_type m, const T &alpha, T *mat, const T &beta)
        {
            if (!_conj)
            {
                itranspose_kps<64, 8>(m, alpha, mat, beta, [](const T &a)
                                      { return a; });
            }
            else
            {
                itranspose_kps<64, 8>(m, alpha, mat, beta, [](const T &a)
                                      { return conj(a); });
            }
        }

    private:
        template <int_type M, int_type MAX_N, int_type MIN_N, typename... Args>
        static inline void transpose_ksps(int_type m, int_type n, Args &&...args)
        {
            if (MAX_N == MIN_N || n > MAX_N)
            {
                eblas_kernels::transpose<MAX_N, M>::eval(n, m, std::forward<Args>(args)...);
            }
            else
            {
                transpose_ksps<M, MAX_N / 2, MIN_N>(m, n, std::forward<Args>(args)...);
            }
        }

        // functions for determining the block size to use for the transpose operation
        template <int_type MAX_M, int_type MIN_M, int_type MAX_N, int_type MIN_N, typename... Args>
        static inline void transpose_kfps(int_type m, int_type n, Args &&...args)
        {
            if (MAX_M == MIN_M || m > MAX_M)
            {
                transpose_ksps<MAX_M, MAX_N, MIN_N>(m, n, std::forward<Args>(args)...);
            }
            else
            {
                transpose_kfps<MAX_M / 2, MIN_M, MAX_N, MIN_N>(m, n, std::forward<Args>(args)...);
            }
        }

    public:
        // matrix transpose implementations
        template <typename T>
        static inline void transpose(bool _conj, int_type m, int_type n, const T &alpha, const T *in, const T &beta, T *out)
        {
            if (in == out)
            {
                ASSERT(n == m, "Failed to evaluate blas_backend::transpose.  If an inplace transpose is requested both m and n must be the same.");
                itranspose(_conj, m, alpha, out, beta);
            }
            else
            {
                ASSERT(in != out, "Failed to evaluate blas_backend::transpose.  The input and output buffers must not be the same.");
                if (!_conj)
                {
                    transpose_kfps<64, 8, 64, 8>(m, n, alpha, in, beta, out, [](const T &a)
                                                 { return a; });
                }
                else
                {
                    transpose_kfps<64, 8, 64, 8>(m, n, alpha, in, beta, out, [](const T &a)
                                                 { return conj(a); });
                }
            }
        }

        template <typename T>
        static inline void batched_transpose(bool _conj, int_type m, int_type n, const T &alpha, const T *in, const T &beta, T *out, int_type batchCount)
        {
            ASSERT(in != out, "Failed to evaluate blas_backend::batched_transpose.  The input and output buffers must not be the same.");

            if (!_conj)
            {
                transpose_kfps<64, 8, 64, 8>(m, n, batchCount, alpha, in, beta, out, [](const T &a)
                                             { return a; });
            }
            else
            {
                transpose_kfps<64, 8, 64, 8>(m, n, batchCount, alpha, in, beta, out, [](const T &a)
                                             { return conj(a); });
            }
        }

        // #else

        // #endif

    public:
        template <typename T>
        static inline void transfer_coo_tuple_to_csr(const std::vector<std::tuple<index_type, index_type, T>> &coo, T *vals, index_type *colinds)
        {
            // now we copy the vector buffer to set colinds
            for (size_type i = 0; i < coo.size(); ++i)
            {
                colinds[i] = std::get<1>(coo[i]);
                vals[i] = std::get<2>(coo[i]);
            }
        }

        template <typename T>
        static inline void transfer_coo_tuple_to_csc(const std::vector<std::tuple<index_type, index_type, T>> &coo, T *vals, index_type *rowinds)
        {
            // now we copy the vector buffer to set colinds
            for (size_type i = 0; i < coo.size(); ++i)
            {
                rowinds[i] = std::get<0>(coo[i]);
                vals[i] = std::get<2>(coo[i]);
            }
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                         Wrappers of the tridiagonalisation routines                                    //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
    private:
        // general matrices
        static inline void sytrd_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "sytrd call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to reduce a hermitian matrix to a symmetric tridiagonal form.  ", oss.str());
            }
        }

    public:
        static inline void sytrd(const char uplo, const int_type n, float *a, const int_type lda, float *d, float *e, float *tau, float *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            ssytrd_(&uplo, &n, a, &lda, d, e, tau, work, &lwork, &info);
            CALL_AND_RETHROW(sytrd_error_handling(info, 's'));
        }
        static inline void sytrd(const char uplo, const int_type n, double *a, const int_type lda, double *d, double *e, double *tau, double *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            dsytrd_(&uplo, &n, a, &lda, d, e, tau, work, &lwork, &info);
            CALL_AND_RETHROW(sytrd_error_handling(info, 'd'));
        }
        static inline void sytrd(const char uplo, const int_type n, std::complex<float> *a, const int_type lda, float *d, float *e, std::complex<float> *tau, std::complex<float> *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            chetrd_(&uplo, &n, a, &lda, d, e, tau, work, &lwork, &info);
            CALL_AND_RETHROW(sytrd_error_handling(info, 'c'));
        }
        static inline void sytrd(const char uplo, const int_type n, std::complex<double> *a, const int_type lda, double *d, double *e, std::complex<double> *tau, std::complex<double> *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            zhetrd_(&uplo, &n, a, &lda, d, e, tau, work, &lwork, &info);
            CALL_AND_RETHROW(sytrd_error_handling(info, 'z'));
        }

    private:
        // general matrices
        static inline void ormtr_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "ormtr call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to apply orthogonal matrix stored in elementary reflectors.  ", oss.str());
            }
        }

    public:
        static inline void ormtr(const char side, const char uplo, const char trans, const int_type m, const int_type n, float *a, const int_type lda, float *tau, float *c, const int_type ldc, float *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            sormtr_(&side, &uplo, &trans, &m, &n, a, &lda, tau, c, &ldc, work, &lwork, &info);
            CALL_AND_RETHROW(ormtr_error_handling(info, 's'));
        }
        static inline void ormtr(const char side, const char uplo, const char trans, const int_type m, const int_type n, double *a, const int_type lda, double *tau, double *c, const int_type ldc, double *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            dormtr_(&side, &uplo, &trans, &m, &n, a, &lda, tau, c, &ldc, work, &lwork, &info);
            CALL_AND_RETHROW(ormtr_error_handling(info, 'd'));
        }
        static inline void ormtr(const char side, const char uplo, const char trans, const int_type m, const int_type n, std::complex<float> *a, const int_type lda, std::complex<float> *tau, std::complex<float> *c, const int_type ldc, std::complex<float> *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            cunmtr_(&side, &uplo, &trans, &m, &n, a, &lda, tau, c, &ldc, work, &lwork, &info);
            CALL_AND_RETHROW(ormtr_error_handling(info, 'c'));
        }
        static inline void ormtr(const char side, const char uplo, const char trans, const int_type m, const int_type n, std::complex<double> *a, const int_type lda, std::complex<double> *tau, std::complex<double> *c, const int_type ldc, std::complex<double> *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            zunmtr_(&side, &uplo, &trans, &m, &n, a, &lda, tau, c, &ldc, work, &lwork, &info);
            CALL_AND_RETHROW(ormtr_error_handling(info, 'z'));
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                         Wrappers of the lapack generalised eigendecomposition routines                             //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
    private:
        // general matrices
        static inline void ggev_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "ggev call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << "ggev call failed.  The QR algorithm failed to compute all of the eigenvalues and so no eigenvectors were computed.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the eigenvalues of a general matrix.  ", oss.str());
            }
        }

    public:
        static inline void ggev(const char JOBVL, const char JOBVR, const int_type N, float *A, const int_type LDA, float *B, const int_type LDB, float *WR, float *WI, float *beta, float *VL, const int_type LDVL, float *VR, const int_type LDVR, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sggev_(&JOBVL, &JOBVR, &N, A, &LDA, B, &LDB, WR, WI, beta, VL, &LDVL, VR, &LDVR, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ggev_error_handling(INFO, 's'));
        }
        static inline void ggev(const char JOBVL, const char JOBVR, const int_type N, double *A, const int_type LDA, double *B, const int_type LDB, double *WR, double *WI, double *beta, double *VL, const int_type LDVL, double *VR, const int_type LDVR, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dggev_(&JOBVL, &JOBVR, &N, A, &LDA, B, &LDB, WR, WI, beta, VL, &LDVL, VR, &LDVR, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ggev_error_handling(INFO, 'd'));
        }
        static inline void ggev(const char JOBVL, const char JOBVR, const int_type N, std::complex<float> *A, const int_type LDA, std::complex<float> *B, const int_type LDB, std::complex<float> *W, std::complex<float> *beta, std::complex<float> *VL, const int_type LDVL, std::complex<float> *VR, const int_type LDVR, std::complex<float> *WORK, const int_type LWORK, float *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            cggev_(&JOBVL, &JOBVR, &N, A, &LDA, B, &LDB, W, beta, VL, &LDVL, VR, &LDVR, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(ggev_error_handling(INFO, 'c'));
        }
        static inline void ggev(const char JOBVL, const char JOBVR, const int_type N, std::complex<double> *A, const int_type LDA, std::complex<double> *B, const int_type LDB, std::complex<double> *W, std::complex<double> *beta, std::complex<double> *VL, const int_type LDVL, std::complex<double> *VR, const int_type LDVR, std::complex<double> *WORK, const int_type LWORK, double *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            zggev_(&JOBVL, &JOBVR, &N, A, &LDA, B, &LDB, W, beta, VL, &LDVL, VR, &LDVR, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(ggev_error_handling(INFO, 'z'));
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                         Wrappers of the lapack eigendecomposition routines                             //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
    private:
        // symmetric tridiagonal matrices
        static inline void stev_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::string method_name;
                if (type == 's' || type == 'd')
                {
                    method_name = "stev";
                }
                else
                {
                    method_name = "stedc";
                }
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << method_name << " call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << method_name << " call failed.  The algorithm failed to compute an eigenvalue while working on a submatrix.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the eigenvalues of a symmetric tridiagonal matrix.  ", oss.str());
            }
        }

    public:
        static inline void stev(const char COMPZ, const int_type N, float *D, float *E, float *Z, const int_type LDZ, float *WORK)
        {
            int_type INFO;
            using namespace lapack;
            sstev_(&COMPZ, &N, D, E, Z, &LDZ, WORK, &INFO);
            CALL_AND_RETHROW(stev_error_handling(INFO, 's'));
        }
        static inline void stev(const char COMPZ, const int_type N, double *D, double *E, double *Z, const int_type LDZ, double *WORK)
        {
            int_type INFO;
            using namespace lapack;
            dstev_(&COMPZ, &N, D, E, Z, &LDZ, WORK, &INFO);
            CALL_AND_RETHROW(stev_error_handling(INFO, 'd'));
        }
        //    static inline void stev(const char COMPZ, const int_type N, std::complex<float>* D, std::complex<float>* E, std::complex<float>* Z, const int_type LDZ, std::complex<float>* WORK, const int_type LWORK, float* RWORK, const int_type LRWORK, int* IWORK, const int_type LIWORK)
        //    {int_type INFO;   using namespace lapack; cstedc_(&COMPZ, &N, D, E, Z, &LDZ, WORK, &LWORK, RWORK, &LRWORK, IWORK, &LIWORK, &INFO);     CALL_AND_RETHROW(stev_error_handling(INFO, 'c'));}
        //    static inline void stev(const char COMPZ, const int_type N, std::complex<double>* D, std::complex<double>* E, std::complex<double>* Z, const int_type LDZ, std::complex<double>* WORK, const int_type LWORK, double* RWORK, const int_type LRWORK, int* IWORK, const int_type LIWORK)
        //    {int_type INFO;   using namespace lapack; zstedc_(&COMPZ, &N, D, E, Z, &LDZ, WORK, &LWORK, RWORK, &LRWORK, IWORK, &LIWORK, &INFO);     CALL_AND_RETHROW(stev_error_handling(INFO, 'z'));}

    private:
        // hermitian matrices
        static inline void heev_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::string method_name;
                if (type == 's' || type == 'd')
                {
                    method_name = "syev";
                }
                else
                {
                    method_name = "heev";
                }
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << method_name << "call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << method_name << "call failed.  The algorithm failed to converge.  " << INFO << " off-diagonal elements of an intermediate tridiagonal form did not converge to zero.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the eigenvalues of a hermitian (or real symmetric matrix).  ", oss.str());
            }
        }

    public:
        static inline void heev(const char JOBZ, const char UPLO, const int_type N, float *A, const int_type LDA, float *W, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            ssyev_(&JOBZ, &UPLO, &N, A, &LDA, W, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(heev_error_handling(INFO, 's'));
        }
        static inline void heev(const char JOBZ, const char UPLO, const int_type N, double *A, const int_type LDA, double *W, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dsyev_(&JOBZ, &UPLO, &N, A, &LDA, W, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(heev_error_handling(INFO, 'd'));
        }
        static inline void heev(const char JOBZ, const char UPLO, const int_type N, std::complex<float> *A, const int_type LDA, float *W, std::complex<float> *WORK, const int_type LWORK, float *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            cheev_(&JOBZ, &UPLO, &N, A, &LDA, W, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(heev_error_handling(INFO, 'c'));
        }
        static inline void heev(const char JOBZ, const char UPLO, const int_type N, std::complex<double> *A, const int_type LDA, double *W, std::complex<double> *WORK, const int_type LWORK, double *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            zheev_(&JOBZ, &UPLO, &N, A, &LDA, W, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(heev_error_handling(INFO, 'z'));
        }

    private:
        // general matrices
        static inline void geev_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "geev call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << "geev call failed.  The QR algorithm failed to compute all of the eigenvalues and so no eigenvectors were computed.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the eigenvalues of a general matrix.  ", oss.str());
            }
        }

    public:
        static inline void geev(const char JOBVL, const char JOBVR, const int_type N, float *A, const int_type LDA, float *WR, float *WI, float *VL, const int_type LDVL, float *VR, const int_type LDVR, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sgeev_(&JOBVL, &JOBVR, &N, A, &LDA, WR, WI, VL, &LDVL, VR, &LDVR, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geev_error_handling(INFO, 's'));
        }
        static inline void geev(const char JOBVL, const char JOBVR, const int_type N, double *A, const int_type LDA, double *WR, double *WI, double *VL, const int_type LDVL, double *VR, const int_type LDVR, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dgeev_(&JOBVL, &JOBVR, &N, A, &LDA, WR, WI, VL, &LDVL, VR, &LDVR, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geev_error_handling(INFO, 'd'));
        }
        static inline void geev(const char JOBVL, const char JOBVR, const int_type N, std::complex<float> *A, const int_type LDA, std::complex<float> *W, std::complex<float> *VL, const int_type LDVL, std::complex<float> *VR, const int_type LDVR, std::complex<float> *WORK, const int_type LWORK, float *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            cgeev_(&JOBVL, &JOBVR, &N, A, &LDA, W, VL, &LDVL, VR, &LDVR, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(geev_error_handling(INFO, 'c'));
        }
        static inline void geev(const char JOBVL, const char JOBVR, const int_type N, std::complex<double> *A, const int_type LDA, std::complex<double> *W, std::complex<double> *VL, const int_type LDVL, std::complex<double> *VR, const int_type LDVR, std::complex<double> *WORK, const int_type LWORK, double *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            zgeev_(&JOBVL, &JOBVR, &N, A, &LDA, W, VL, &LDVL, VR, &LDVR, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(geev_error_handling(INFO, 'z'));
        }

        // upper hessenberg matrices
    private:
        // eigenvalues of upper hessenberg matrix
        static inline void hseqr_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "hseqr call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << "hseqr call failed to compute all of the eigenvalues.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the eigenvalues of a Hessenberg matrix H.  ", oss.str());
            }
        }

    public:
        static inline void hseqr(const char JOB, const char COMPZ, const int_type N, const int_type ILO, const int_type IHI, float *H, const int_type LDH, float *WR, float *WI, float *Z, const int_type LDZ, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            shseqr_(&JOB, &COMPZ, &N, &ILO, &IHI, H, &LDH, WR, WI, Z, &LDZ, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(hseqr_error_handling(INFO, 's'));
        }
        static inline void hseqr(const char JOB, const char COMPZ, const int_type N, const int_type ILO, const int_type IHI, double *H, const int_type LDH, double *WR, double *WI, double *Z, const int_type LDZ, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dhseqr_(&JOB, &COMPZ, &N, &ILO, &IHI, H, &LDH, WR, WI, Z, &LDZ, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(hseqr_error_handling(INFO, 'd'));
        }
        static inline void hseqr(const char JOB, const char COMPZ, const int_type N, const int_type ILO, const int_type IHI, std::complex<float> *H, const int_type LDH, std::complex<float> *W, std::complex<float> *Z, const int_type LDZ, std::complex<float> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            chseqr_(&JOB, &COMPZ, &N, &ILO, &IHI, H, &LDH, W, Z, &LDZ, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(hseqr_error_handling(INFO, 'c'));
        }
        static inline void hseqr(const char JOB, const char COMPZ, const int_type N, const int_type ILO, const int_type IHI, std::complex<double> *H, const int_type LDH, std::complex<double> *W, std::complex<double> *Z, const int_type LDZ, std::complex<double> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            zhseqr_(&JOB, &COMPZ, &N, &ILO, &IHI, H, &LDH, W, Z, &LDZ, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(hseqr_error_handling(INFO, 'z'));
        }

    private:
        // eigenvectors of the upper hessenberg matrix
        static inline void trevc_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::ostringstream oss;
                    oss << type << "trevc call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute eigenvectors of upper quasi-triangular matrix T.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute eigenvectors of upper quasi-triangular matrix T.");
                }
            }
        }

    public:
        static inline int_type trevc(const char SIDE, const char HOWMNY, select_type *SELECT, const int_type N, float *T, const int_type LDT, float *VL, const int_type LDVL, float *VR, const int_type LDVR, const int_type MM, float *WORK)
        {
            int_type INFO, M;
            M = 0;
            using namespace lapack;
            strevc_(&SIDE, &HOWMNY, SELECT, &N, T, &LDT, VL, &LDVL, VR, &LDVR, &MM, &M, WORK, &INFO);
            CALL_AND_RETHROW(trevc_error_handling(INFO, 's'));
            return M;
        }
        static inline int_type trevc(const char SIDE, const char HOWMNY, select_type *SELECT, const int_type N, double *T, const int_type LDT, double *VL, const int_type LDVL, double *VR, const int_type LDVR, const int_type MM, double *WORK)
        {
            int_type INFO, M;
            M = 0;
            using namespace lapack;
            dtrevc_(&SIDE, &HOWMNY, SELECT, &N, T, &LDT, VL, &LDVL, VR, &LDVR, &MM, &M, WORK, &INFO);
            CALL_AND_RETHROW(trevc_error_handling(INFO, 'd'));
            return M;
        }
        static inline int_type trevc(const char SIDE, const char HOWMNY, select_type *SELECT, const int_type N, std::complex<float> *T, const int_type LDT, std::complex<float> *VL, const int_type LDVL, std::complex<float> *VR, const int_type LDVR, const int_type MM, std::complex<float> *WORK, float *RWORK)
        {
            int_type INFO, M;
            M = 0;
            using namespace lapack;
            ctrevc_(&SIDE, &HOWMNY, SELECT, &N, T, &LDT, VL, &LDVL, VR, &LDVR, &MM, &M, WORK, RWORK, &INFO);
            CALL_AND_RETHROW(trevc_error_handling(INFO, 'c'));
            return M;
        }
        static inline int_type trevc(const char SIDE, const char HOWMNY, select_type *SELECT, const int_type N, std::complex<double> *T, const int_type LDT, std::complex<double> *VL, const int_type LDVL, std::complex<double> *VR, const int_type LDVR, const int_type MM, std::complex<double> *WORK, double *RWORK)
        {
            int_type INFO, M;
            M = 0;
            using namespace lapack;
            ztrevc_(&SIDE, &HOWMNY, SELECT, &N, T, &LDT, VL, &LDVL, VR, &LDVR, &MM, &M, WORK, RWORK, &INFO);
            CALL_AND_RETHROW(trevc_error_handling(INFO, 'z'));
            return M;
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                           Wrappers for the lapack lu decomposition routines                            //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        static inline void getrf_error_handling(int_type INFO, const char type)
        {
            if (INFO < 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "getrf call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the singular values decomposition of a matrix.  ", oss.str());
            }
        }

        static void getrf(const int_type M, const int_type N, float *A, const int_type LDA, int *IPIV)
        {
            int_type info;
            using namespace lapack;
            sgetrf_(&M, &N, A, &LDA, IPIV, &info);
            CALL_AND_RETHROW(getrf_error_handling(info, 's'));
        }
        static void getrf(const int_type M, const int_type N, double *A, const int_type LDA, int *IPIV)
        {
            int_type info;
            using namespace lapack;
            dgetrf_(&M, &N, A, &LDA, IPIV, &info);
            CALL_AND_RETHROW(getrf_error_handling(info, 'd'));
        }
        static void getrf(const int_type M, const int_type N, std::complex<float> *A, const int_type LDA, int *IPIV)
        {
            int_type info;
            using namespace lapack;
            cgetrf_(&M, &N, A, &LDA, IPIV, &info);
            CALL_AND_RETHROW(getrf_error_handling(info, 'c'));
        }
        static void getrf(const int_type M, const int_type N, std::complex<double> *A, const int_type LDA, int *IPIV)
        {
            int_type info;
            using namespace lapack;
            zgetrf_(&M, &N, A, &LDA, IPIV, &info);
            CALL_AND_RETHROW(getrf_error_handling(info, 'z'));
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                             Wrappers for the lapack linear solver routines                             //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        static inline void getrs_error_handling(int_type INFO, const char type)
        {
            if (INFO < 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "getrs call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the singular values decomposition of a matrix.  ", oss.str());
            }
        }

        static void getrs(const char TRANS, const int_type N, const int_type NRHS, float *A, const int_type LDA, int *IPIV, float *B, const int_type LDB)
        {
            int_type info;
            using namespace lapack;
            sgetrs_(&TRANS, &N, &NRHS, A, &LDA, IPIV, B, &LDB, &info);
            CALL_AND_RETHROW(getrs_error_handling(info, 's'));
        }
        static void getrs(const char TRANS, const int_type N, const int_type NRHS, double *A, const int_type LDA, int *IPIV, double *B, const int_type LDB)
        {
            int_type info;
            using namespace lapack;
            dgetrs_(&TRANS, &N, &NRHS, A, &LDA, IPIV, B, &LDB, &info);
            CALL_AND_RETHROW(getrs_error_handling(info, 'd'));
        }
        static void getrs(const char TRANS, const int_type N, const int_type NRHS, std::complex<float> *A, const int_type LDA, int *IPIV, std::complex<float> *B, const int_type LDB)
        {
            int_type info;
            using namespace lapack;
            cgetrs_(&TRANS, &N, &NRHS, A, &LDA, IPIV, B, &LDB, &info);
            CALL_AND_RETHROW(getrs_error_handling(info, 'c'));
        }
        static void getrs(const char TRANS, const int_type N, const int_type NRHS, std::complex<double> *A, const int_type LDA, int *IPIV, std::complex<double> *B, const int_type LDB)
        {
            int_type info;
            using namespace lapack;
            zgetrs_(&TRANS, &N, &NRHS, A, &LDA, IPIV, B, &LDB, &info);
            CALL_AND_RETHROW(getrs_error_handling(info, 'z'));
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
        //                     Wrappers for the lapack singular value decomposition routines                      //
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////
    private:
        static inline void gesvd_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "gesvd call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << "gesvd call failed.  DBSQR failed to converge.  " << INFO << " superdiagonal of an intermediate bidiagonal form did not converge to zero.";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the singular values decomposition of a matrix.  ", oss.str());
            }
        }

    public:
        // singular value decomposition
        static void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, float *A, const int_type lda, float *S, float *U, const int_type ldu, float *vt, const int_type ldvt, float *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            sgesvd_(&jobu, &jobv, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, &info);
            CALL_AND_RETHROW(gesvd_error_handling(info, 's'));
        }
        static void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, double *A, const int_type lda, double *S, double *U, const int_type ldu, double *vt, const int_type ldvt, double *work, const int_type lwork)
        {
            int_type info;
            using namespace lapack;
            dgesvd_(&jobu, &jobv, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, &info);
            CALL_AND_RETHROW(gesvd_error_handling(info, 'd'));
        }
        static void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, std::complex<float> *A, const int_type lda, float *S, std::complex<float> *U, const int_type ldu, std::complex<float> *vt, const int_type ldvt, std::complex<float> *work, const int_type lwork, float *rwork)
        {
            int_type info;
            using namespace lapack;
            cgesvd_(&jobu, &jobv, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, rwork, &info);
            CALL_AND_RETHROW(gesvd_error_handling(info, 'c'));
        }
        static void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, std::complex<double> *A, const int_type lda, double *S, std::complex<double> *U, const int_type ldu, std::complex<double> *vt, const int_type ldvt, std::complex<double> *work, const int_type lwork, double *rwork)
        {
            int_type info;
            using namespace lapack;
            zgesvd_(&jobu, &jobv, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, rwork, &info);
            CALL_AND_RETHROW(gesvd_error_handling(info, 'z'));
        }

    private:
        static inline void gesdd_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                std::ostringstream oss;
                if (INFO < 0)
                {
                    oss << type << "gesdd call failed.  The argument at the " << -INFO << " position is invalid.";
                }
                else
                {
                    oss << type << "gesdd call failed.  DBBSDC failed to converge.  ";
                }
                RAISE_EXCEPTION_MESSSTR("Failed to compute the singular values decomposition of a matrix.  ", oss.str());
            }
        }

    public:
        // divide and conquer singular values decomposition
        static void gesdd(const char jobz, const int_type m, const int_type n, float *A, const int_type lda, float *S, float *U, const int_type ldu, float *vt, const int_type ldvt, float *work, const int_type lwork, int *iwork)
        {
            int_type info;
            using namespace lapack;
            sgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, iwork, &info);
            CALL_AND_RETHROW(gesdd_error_handling(info, 's'));
        }
        static void gesdd(const char jobz, const int_type m, const int_type n, double *A, const int_type lda, double *S, double *U, const int_type ldu, double *vt, const int_type ldvt, double *work, int_type lwork, int *iwork)
        {
            int_type info;
            using namespace lapack;
            dgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, iwork, &info);
            CALL_AND_RETHROW(gesdd_error_handling(info, 'd'));
        }
        static void gesdd(const char jobz, const int_type m, const int_type n, std::complex<float> *A, const int_type lda, float *S, std::complex<float> *U, const int_type ldu, std::complex<float> *vt, const int_type ldvt, std::complex<float> *work, const int_type lwork, float *rwork, int *iwork)
        {
            int_type info;
            using namespace lapack;
            cgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, rwork, iwork, &info);
            CALL_AND_RETHROW(gesdd_error_handling(info, 'c'));
        }
        static void gesdd(const char jobz, const int_type m, const int_type n, std::complex<double> *A, const int_type lda, double *S, std::complex<double> *U, const int_type ldu, std::complex<double> *vt, const int_type ldvt, std::complex<double> *work, const int_type lwork, double *rwork, int *iwork)
        {
            int_type info;
            using namespace lapack;
            zgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, vt, &ldvt, work, &lwork, rwork, iwork, &info);
            CALL_AND_RETHROW(gesdd_error_handling(info, 'z'));
        }

        // helper function for the singular values decomposition.  Expands out the vectors resulting from an inplace evaluation
        template <typename T>
        static inline void expand_svd_vects(int_type nt, T *A, int_type ni, int_type nf, T *work)
        {
            if (ni != nf)
            {
                for (int_type i = 0; i < nt; ++i)
                {
                    int_type ia = i * ni;
                    int_type iw = i * nf;
                    for (int_type j = 0; j < ni; ++j)
                    {
                        work[iw + j] = A[ia + j];
                    }
                    for (int_type j = ni; j < nf; ++j)
                    {
                        work[iw + j] = T(0.0);
                    }
                }
                copy(work, nt * nf, A);
            }
        }

    private:
        static inline void geqp3_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::ostringstream oss;
                    oss << type << "geqp3 call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute lq decomposition.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute lq decomposition.");
                }
            }
        }

    public:
        // interface for constructing the qr - here this gives us the lq decomposition as all of our matrices are transposed
        static inline void geqp3(const int_type M, const int_type N, float *A, const int_type LDA, int_type *JPVT, float *TAU, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sgeqp3_(&M, &N, A, &LDA, JPVT, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqp3_error_handling(INFO, 's'));
        }
        static inline void geqp3(const int_type M, const int_type N, double *A, const int_type LDA, int_type *JPVT, double *TAU, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dgeqp3_(&M, &N, A, &LDA, JPVT, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqp3_error_handling(INFO, 'd'));
        }
        static inline void geqp3(const int_type M, const int_type N, std::complex<float> *A, const int_type LDA, int_type *JPVT, std::complex<float> *TAU, std::complex<float> *WORK, const int_type LWORK, float *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            cgeqp3_(&M, &N, A, &LDA, JPVT, TAU, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(geqp3_error_handling(INFO, 'c'));
        }
        static inline void geqp3(const int_type M, const int_type N, std::complex<double> *A, const int_type LDA, int_type *JPVT, std::complex<double> *TAU, std::complex<double> *WORK, const int_type LWORK, double *RWORK)
        {
            int_type INFO;
            using namespace lapack;
            zgeqp3_(&M, &N, A, &LDA, JPVT, TAU, WORK, &LWORK, RWORK, &INFO);
            CALL_AND_RETHROW(geqp3_error_handling(INFO, 'z'));
        }

    private:
        static inline void geqrf_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::ostringstream oss;
                    oss << type << "geqrf call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute lq decomposition.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute lq decomposition.");
                }
            }
        }

    public:
        // interface for constructing the qr - here this gives us the lq decomposition as all of our matrices are transposed
        static inline void geqrf(const int_type M, const int_type N, float *A, const int_type LDA, float *TAU, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sgeqrf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqrf_error_handling(INFO, 's'));
        }
        static inline void geqrf(const int_type M, const int_type N, double *A, const int_type LDA, double *TAU, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dgeqrf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqrf_error_handling(INFO, 'd'));
        }
        static inline void geqrf(const int_type M, const int_type N, std::complex<float> *A, const int_type LDA, std::complex<float> *TAU, std::complex<float> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            cgeqrf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqrf_error_handling(INFO, 'c'));
        }
        static inline void geqrf(const int_type M, const int_type N, std::complex<double> *A, const int_type LDA, std::complex<double> *TAU, std::complex<double> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            zgeqrf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(geqrf_error_handling(INFO, 'z'));
        }

    private:
        static inline void ungqr_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::string method_name;
                    if (type == 's' || type == 'd')
                    {
                        method_name = "orgqr";
                    }
                    else
                    {
                        method_name = "ungqr";
                    }

                    std::ostringstream oss;
                    oss << type << " " << method_name << "call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute orthogonal Q matrix from elementary reflecators returned by geqp3.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute orthogonal Q matrix from elementary reflecators returned by geqp3.");
                }
            }
        }

    public:
        static inline void ungqr(const int_type M, const int_type N, const int_type K, float *A, const int_type LDA, float *TAU, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sorgqr_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ungqr_error_handling(INFO, 's'));
        }
        static inline void ungqr(const int_type M, const int_type N, const int_type K, double *A, const int_type LDA, double *TAU, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dorgqr_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ungqr_error_handling(INFO, 'd'));
        }
        static inline void ungqr(const int_type M, const int_type N, const int_type K, std::complex<float> *A, const int_type LDA, std::complex<float> *TAU, std::complex<float> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            cungqr_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ungqr_error_handling(INFO, 'c'));
        }
        static inline void ungqr(const int_type M, const int_type N, const int_type K, std::complex<double> *A, const int_type LDA, std::complex<double> *TAU, std::complex<double> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            zungqr_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(ungqr_error_handling(INFO, 'z'));
        }

    private:
        static inline void gelqf_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::ostringstream oss;
                    oss << type << "gelqf call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute qr decomposition.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute qr decomposition.");
                }
            }
        }

    public:
        // interface for constructing the qr - here this gives us the lq decomposition as all of our matrices are transposed
        static inline void gelqf(const int_type M, const int_type N, float *A, const int_type LDA, float *TAU, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sgelqf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(gelqf_error_handling(INFO, 's'));
        }
        static inline void gelqf(const int_type M, const int_type N, double *A, const int_type LDA, double *TAU, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dgelqf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(gelqf_error_handling(INFO, 'd'));
        }
        static inline void gelqf(const int_type M, const int_type N, std::complex<float> *A, const int_type LDA, std::complex<float> *TAU, std::complex<float> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            cgelqf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(gelqf_error_handling(INFO, 'c'));
        }
        static inline void gelqf(const int_type M, const int_type N, std::complex<double> *A, const int_type LDA, std::complex<double> *TAU, std::complex<double> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            zgelqf_(&M, &N, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(gelqf_error_handling(INFO, 'z'));
        }

        static inline void unglq_error_handling(int_type INFO, const char type)
        {
            if (INFO != 0)
            {
                if (INFO < 0)
                {
                    std::string method_name;
                    if (type == 's' || type == 'd')
                    {
                        method_name = "orglq";
                    }
                    else
                    {
                        method_name = "unglq";
                    }

                    std::ostringstream oss;
                    oss << type << " " << method_name << "call failed.  The argument at the " << -INFO << " position is invalid.";
                    RAISE_EXCEPTION_MESSSTR("Failed to compute orthogonal Q matrix from elementary reflecators returned by gelqf.  ", oss.str());
                }
                else
                {
                    RAISE_EXCEPTION("Failed to compute orthogonal Q matrix from elementary reflecators returned by gelqf.");
                }
            }
        }

    public:
        static inline void unglq(const int_type M, const int_type N, const int_type K, float *A, const int_type LDA, float *TAU, float *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            sorglq_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(unglq_error_handling(INFO, 's'));
        }
        static inline void unglq(const int_type M, const int_type N, const int_type K, double *A, const int_type LDA, double *TAU, double *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            dorglq_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(unglq_error_handling(INFO, 'd'));
        }
        static inline void unglq(const int_type M, const int_type N, const int_type K, std::complex<float> *A, const int_type LDA, std::complex<float> *TAU, std::complex<float> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            cunglq_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(unglq_error_handling(INFO, 'c'));
        }
        static inline void unglq(const int_type M, const int_type N, const int_type K, std::complex<double> *A, const int_type LDA, std::complex<double> *TAU, std::complex<double> *WORK, const int_type LWORK)
        {
            int_type INFO;
            using namespace lapack;
            zunglq_(&M, &N, &K, A, &LDA, TAU, WORK, &LWORK, &INFO);
            CALL_AND_RETHROW(unglq_error_handling(INFO, 'z'));
        }

    public:
        template <typename T, typename enabled = void>
        class random_number;

        template <typename T>
        class random_number<std::complex<T>, typename std::enable_if<std::is_arithmetic<T>::value, void>::type>
        {
        public:
            template <typename dist, typename rng>
            static inline std::complex<T> generate_normal(dist &_dist, rng &_rng)
            {
                return std::complex<T>(_dist(_rng), _dist(_rng));
            }
        };

        template <typename T>
        class random_number<T, typename std::enable_if<std::is_arithmetic<T>::value, void>::type>
        {
        public:
            template <typename dist, typename rng>
            static inline T generate_normal(dist &_dist, rng &_rng)
            {
                return _dist(_rng);
            }
        };

    public:
        template <typename T, typename rng>
        static inline void fill_random_normal(T *t, size_type n, rng &_rng)
        {
            std::uniform_real_distribution<typename get_real_type<T>::type> dist(0, 1);
            for (size_type i = 0; i < n; ++i)
            {
                t[i] = random_number<T>::generate_normal(dist, _rng);
            }
        }

    public:
        template <typename arr2>
        static inline void index_to_inds(size_type index, const arr2 &strides, std::vector<size_type> &inds)
        {
            for (size_type i = 0; i < inds.size(); ++i)
            {
                inds[i] = index / strides[i];
                index -= inds[i] * strides[i];
            }
        }

        template <typename arr2>
        static inline size_type inds_to_index(const std::vector<size_type> &inds, const std::vector<size_type> &order, const arr2 &strides)
        {
            size_type ind = 0;
            for (size_type i = 0; i < inds.size(); ++i)
            {
                ind += strides[i] * inds[order[i]];
            }
            return ind;
        }

        template <typename T, typename arr1, typename arr2, typename arr3, typename arr4>
        static inline void tensor_transpose(const T *in, const arr1 &dims, const arr2 &stride, T *out, const arr3 & /*dimsB*/, const arr4 & /*stride*/, const std::vector<size_type> &inds)
        {
            size_type N = inds.size();
            std::vector<size_type> permuted_stride(N);
            permuted_stride[N - 1] = 1;
            for (size_type i = 1; i < N; ++i)
            {
                permuted_stride[N - (i + 1)] = permuted_stride[N - i] * dims[inds[N - i]];
            }

            size_t D = stride[0] * dims[0];

            std::vector<size_type> ind(N);
            for (size_type i = 0; i < D; ++i)
            {
                index_to_inds(i, stride, ind);

                out[inds_to_index(ind, inds, permuted_stride)] = in[i];
            }
        }
    };
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_BLAS_BACKEND_HPP_
