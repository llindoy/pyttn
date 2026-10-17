/**
 * This file is part of the pyTTN package.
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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_CUDA_DISPATCH_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_CUDA_DISPATCH_CUH_

#include <algorithm>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include <common/exception_handling.hpp>
#include "../dispatch.hpp"
#include "../blas/blas_algebra.hpp"
#include "../../decompositions/decompositions_common.hpp"
#include "cuda_backend.cuh"
#include "cuda_algebra.cuh"

namespace linalg
{
    namespace cuda_host
    {
        //the host type matching a cuda device type
        template <typename T>
        struct host_type_of{using type = T;};
        template <typename T>
        struct host_type_of<cuda::std::complex<T>>{using type = std::complex<T>;};
        template <typename T>
        struct host_type_of<const T>{using type = const typename host_type_of<T>::type;};
        template <typename T>
        using host_type = typename host_type_of<T>::type;

        template <typename T>
        struct is_std_complex : std::false_type {};
        template <typename T>
        struct is_std_complex<std::complex<T>> : std::true_type {};

        static inline char hop(cuda_transform_type op)
        {
            switch (op)
            {
                case cuda_transform_type::n: return 'N';
                case cuda_transform_type::t: return 'T';
                case cuda_transform_type::h: return 'C';
                case cuda_transform_type::c: return 'I';
            }
            return 'N';
        }

        //convert an argument of a cuda algebra call to the matching argument of the blas algebra call
        template <typename A>
        inline decltype(auto) to_host(A &&a)
        {
            using D = std::remove_cv_t<std::remove_reference_t<A>>;
            if constexpr (std::is_pointer_v<D>){return reinterpret_cast<host_type<std::remove_pointer_t<D>> *>(a);}
            else if constexpr (is_cuda_complex<D>::value){return std::complex<typename D::value_type>(a.real(), a.imag());}
            else if constexpr (std::is_same_v<D, cuda_transform_type>){return hop(a);}
            else{return std::forward<A>(a);}
        }

        //convert the result of a blas algebra call back to the type the cuda algebra call returns
        template <typename R>
        inline decltype(auto) to_device(R &&r)
        {
            using D = std::remove_cv_t<std::remove_reference_t<R>>;
            if constexpr (is_std_complex<D>::value){return cuda::std::complex<typename D::value_type>(r.real(), r.imag());}
            else{return std::forward<R>(r);}
        }

        template <typename F, typename... Args>
        inline decltype(auto) call(F &&f, Args &&...args)
        {
            using R = decltype(f(to_host(std::forward<Args>(args))...));
            if constexpr (std::is_void_v<R>){f(to_host(std::forward<Args>(args))...);}
            else{return to_device(f(to_host(std::forward<Args>(args))...));}
        }

        //host LAPACK calls that allocate their own workspace
        template <typename T>
        inline void heev(char jobz, char uplo, int n, T *A, int lda, T *W)
        {
            using blas_alg = backend_algebra<blas_backend>;
            T query(0);
            CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, &query, -1), "Failed to query the host workspace size for heev.");
            const int lwork = static_cast<int>(query) > 1 ? static_cast<int>(query) : 1;
            std::vector<T> work(static_cast<std::size_t>(lwork));
            CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, work.data(), lwork), "Host heev call failed.");
        }

        template <typename T>
        inline void heev(char jobz, char uplo, int n, std::complex<T> *A, int lda, T *W)
        {
            using blas_alg = backend_algebra<blas_backend>;
            std::complex<T> query(0);
            std::vector<T> rwork(static_cast<std::size_t>(3 * n > 1 ? 3 * n : 1));
            CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, &query, -1, rwork.data()), "Failed to query the host workspace size for heev.");
            const int lwork = static_cast<int>(query.real()) > 1 ? static_cast<int>(query.real()) : 1;
            std::vector<std::complex<T>> work(static_cast<std::size_t>(lwork));
            CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, work.data(), lwork, rwork.data()), "Host heev call failed.");
        }

        template <typename T>
        inline void gesvd(char jobu, char jobv, int m, int n, T *A, int lda, T *S, T *U, int ldu, T *VT, int ldvt)
        {
            using blas_alg = backend_algebra<blas_backend>;
            internal::flush_negligible_components(A, static_cast<std::size_t>(lda) * static_cast<std::size_t>(n));
            T query(0);
            CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, &query, -1), "Failed to query the host workspace size for gesvd.");
            const int lwork = static_cast<int>(query) > 1 ? static_cast<int>(query) : 1;
            std::vector<T> work(static_cast<std::size_t>(lwork));
            CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work.data(), lwork), "Host gesvd call failed.");
        }

        template <typename T>
        inline void gesvd(char jobu, char jobv, int m, int n, std::complex<T> *A, int lda, T *S, std::complex<T> *U, int ldu, std::complex<T> *VT, int ldvt)
        {
            using blas_alg = backend_algebra<blas_backend>;
            internal::flush_negligible_components(A, static_cast<std::size_t>(lda) * static_cast<std::size_t>(n));
            const int mn = (m < n ? m : n);
            std::vector<T> rwork(static_cast<std::size_t>(5 * mn > 1 ? 5 * mn : 1));
            std::complex<T> query(0);
            CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, &query, -1, rwork.data()), "Failed to query the host workspace size for gesvd.");
            const int lwork = static_cast<int>(query.real()) > 1 ? static_cast<int>(query.real()) : 1;
            std::vector<std::complex<T>> work(static_cast<std::size_t>(lwork));
            CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work.data(), lwork, rwork.data()), "Host gesvd call failed.");
        }

        template <typename T>
        inline T conj_value(const T &v) { return v; }
        template <typename T>
        inline std::complex<T> conj_value(const std::complex<T> &v) { return std::conj(v); }
    }

    //The operations of the cuda backend run on the host.  Pointers are host pointers to the host side of the buffers.
    //Operations with a blas equivalent are forwarded with their arguments converted; the rest are implemented here.
    struct cuda_host_ops
    {
        using size_type = typename backend_algebra<cuda_backend>::size_type;
        using int_type = typename backend_algebra<cuda_backend>::int_type;
        using index_type = typename backend_algebra<cuda_backend>::index_type;

#define PYTTN_CUDA_HOST_OP(name)                                                                                                           \
    template <typename... Args>                                                                                                            \
    static inline decltype(auto) name(Args &&...args)                                                                                      \
    {                                                                                                                                      \
        return cuda_host::call([](auto &&...h) -> decltype(auto) { return backend_algebra<blas_backend>::name(std::forward<decltype(h)>(h)...); }, \
                               std::forward<Args>(args)...);                                                                               \
    }

        PYTTN_CUDA_HOST_OP(is_equal)
        PYTTN_CUDA_HOST_OP(vector_scalar_product)
        PYTTN_CUDA_HOST_OP(trace)
        PYTTN_CUDA_HOST_OP(axpy)
        PYTTN_CUDA_HOST_OP(scal)
        PYTTN_CUDA_HOST_OP(dot)
        PYTTN_CUDA_HOST_OP(gemv)
        PYTTN_CUDA_HOST_OP(gemm)
        PYTTN_CUDA_HOST_OP(batched_gemm)
        PYTTN_CUDA_HOST_OP(outer_contract)
        PYTTN_CUDA_HOST_OP(dgmv)
        PYTTN_CUDA_HOST_OP(dgmm)
        PYTTN_CUDA_HOST_OP(csrmv)
        PYTTN_CUDA_HOST_OP(csrmm)
        PYTTN_CUDA_HOST_OP(complex_conjugate)
        PYTTN_CUDA_HOST_OP(transpose)
        PYTTN_CUDA_HOST_OP(batched_transpose)
        PYTTN_CUDA_HOST_OP(copy)
        PYTTN_CUDA_HOST_OP(rank_3_strided_copy)
        PYTTN_CUDA_HOST_OP(rank_3_strided_append)
        PYTTN_CUDA_HOST_OP(assign)
        PYTTN_CUDA_HOST_OP(addition_assign)
        PYTTN_CUDA_HOST_OP(subtraction_assign)
        PYTTN_CUDA_HOST_OP(copy_real_to_complex)
        PYTTN_CUDA_HOST_OP(addition_assign_real_to_complex)
        PYTTN_CUDA_HOST_OP(subtraction_assign_real_to_complex)
        PYTTN_CUDA_HOST_OP(copy_matrix_subblock)
        PYTTN_CUDA_HOST_OP(fill_matrix_block)
        PYTTN_CUDA_HOST_OP(set_tensor_block)
        PYTTN_CUDA_HOST_OP(scatter_accumulate_block)
        PYTTN_CUDA_HOST_OP(transfer_coo_tuple_to_csr)
        PYTTN_CUDA_HOST_OP(tensor_transpose)
        PYTTN_CUDA_HOST_OP(func_fill_1)
        PYTTN_CUDA_HOST_OP(func_fill_2)
        PYTTN_CUDA_HOST_OP(func_fill_3)

#undef PYTTN_CUDA_HOST_OP

        template <typename T>
        static inline void fill_n(T *dest, size_type n, const T &val)
        {
            auto *hdest = cuda_host::to_host(dest);
            CALL_AND_HANDLE(std::fill_n(hdest, n, cuda_host::to_host(val)), "Host fill_n call failed.");
        }

        //elemental expression trees.  Their leaves were taken on the host side, so the expression is evaluated directly.
        template <typename T, typename expr>
        static inline void evaluate_expression_tree(T *res, size_type n, const expr &e) { evaluate<0>(res, n, size_type(1), e); }
        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree(T *res, size_type n, const expr &e) { evaluate<1>(res, n, size_type(1), e); }
        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree(T *res, size_type n, const expr &e) { evaluate<2>(res, n, size_type(1), e); }
        template <typename T, typename expr>
        static inline void evaluate_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e) { evaluate<0>(res, n, stride, e); }
        template <typename T, typename expr>
        static inline void evaluate_add_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e) { evaluate<1>(res, n, stride, e); }
        template <typename T, typename expr>
        static inline void evaluate_sub_expression_tree_strided(T *res, size_type n, size_type stride, const expr &e) { evaluate<2>(res, n, stride, e); }

        //cuTENSOR contractions are not available on the host, so the caller falls back to a gemm
        template <typename... Args>
        static inline bool tensordot_contract(Args &&...) { return false; }
        template <typename... Args>
        static inline std::size_t tensordot_workspace(Args &&...) { return 0; }

        //dense eigen and singular value decompositions on the host.  The device workspace arguments are unused.
        template <typename T>
        static inline void heev(eig_mode jobz, fill_mode uplo, int_type n, T *A, int_type lda, typename get_real_type<T>::type *W, T *, int_type, int *devinfo)
        {
            CALL_AND_HANDLE(cuda_host::heev((jobz == eig_mode::vectors ? 'V' : 'N'), (uplo == fill_mode::upper ? 'U' : 'L'), n, cuda_host::to_host(A), lda, W), "Host heev call failed.");
            devinfo[0] = 0;
        }

        template <typename T>
        static inline void heev_buffersize(eig_mode, fill_mode, int_type, T *, int_type, typename get_real_type<T>::type *, int *lwork) { *lwork = 1; }

        template <typename T>
        static inline void getrf(int_type m, int_type n, T *A, int_type lda, T *, int *ipiv, int *devinfo)
        {
            CALL_AND_HANDLE(backend_algebra<blas_backend>::getrf(m, n, cuda_host::to_host(A), lda, ipiv), "Host getrf call failed.");
            devinfo[0] = 0;
        }

        template <typename T>
        static inline void getrf_buffersize(int_type, int_type, T *, int_type, int *lwork) { *lwork = 1; }

        template <typename T>
        static inline void gesvd(const char jobu, const char jobv, const int_type m, const int_type n, T *A, const int_type lda, typename get_real_type<T>::type *S, T *U, const int_type ldu, T *VT, const int_type ldvt, T *, const int_type, typename get_real_type<T>::type *, int *devinfo)
        {
            using host_value = std::remove_cv_t<cuda_host::host_type<T>>;
            host_value u_unused{};
            host_value vt_unused{};
            host_value *hU = (jobu != 'N' ? cuda_host::to_host(U) : &u_unused);
            host_value *hVT = (jobv != 'N' ? cuda_host::to_host(VT) : &vt_unused);
            CALL_AND_HANDLE(cuda_host::gesvd(jobu, jobv, m, n, cuda_host::to_host(A), lda, S, hU, ldu, hVT, ldvt), "Host gesvd call failed.");
            devinfo[0] = 0;
        }

        template <typename T>
        static inline void gesvdj(eig_mode jobz, const int_type econ, const int_type m, const int_type n, T *A, const int_type lda, typename get_real_type<T>::type *S, T *U, const int_type ldu, T *VT, const int_type ldvt, T *, const int_type, int *devinfo, void *)
        {
            using host_value = std::remove_cv_t<cuda_host::host_type<T>>;
            ASSERT(econ == 0 || econ == 1, "Host gesvdj call failed.  Only econ 0 and 1 are implemented.");
            auto *hA = cuda_host::to_host(A);
            auto *hU = cuda_host::to_host(U);
            auto *hV = cuda_host::to_host(VT);
            if (jobz != eig_mode::vectors)
            {
                host_value u_unused{};
                host_value vt_unused{};
                CALL_AND_HANDLE(cuda_host::gesvd('N', 'N', m, n, hA, lda, S, &u_unused, 1, &vt_unused, 1), "Host gesvdj call failed.");
            }
            else
            {
                //gesvdj returns V rather than V^H
                const int_type kmn = (m < n ? m : n);
                const int_type kv = (econ != 0 ? kmn : n);
                const char job = (econ != 0 ? 'S' : 'A');
                std::vector<host_value> vt_tmp(static_cast<std::size_t>(kv) * static_cast<std::size_t>(n));
                CALL_AND_HANDLE(cuda_host::gesvd(job, job, m, n, hA, lda, S, hU, ldu, vt_tmp.data(), kv), "Host gesvdj call failed.");
                for (int_type j = 0; j < kv; ++j)
                {
                    for (int_type i = 0; i < n; ++i)
                    {
                        hV[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(ldvt)] = cuda_host::conj_value(vt_tmp[static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(kv)]);
                    }
                }
            }
            devinfo[0] = 0;
        }

        template <typename T>
        static inline void gesvdj_buffersize(eig_mode, const int_type, const int_type, const int_type, T *, const int_type, typename get_real_type<T>::type *, T *, const int_type, T *, const int_type, int &lwork, void *) { lwork = 1; }

        template <typename T>
        static inline T determinant_reduction(const T *red, std::size_t N)
        {
            using host_value = std::remove_cv_t<cuda_host::host_type<T>>;
            const auto *hred = cuda_host::to_host(red);
            host_value acc(1.0);
            for (std::size_t i = 0; i < N; ++i){acc *= hred[i];}
            return cuda_host::to_device(acc);
        }

    private:
        static constexpr size_type host_evaluate_parallel_min = 4096;

        template <int MODE, typename T, typename expr>
        static inline void evaluate(T *res, size_type n, size_type stride, const expr &e)
        {
            auto *hres = cuda_host::to_host(res);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n >= host_evaluate_parallel_min)
#endif
            for (size_type i = 0; i < n; ++i)
            {
                if constexpr (MODE == 0){hres[i * stride] = cuda_host::to_host(e[i]);}
                else if constexpr (MODE == 1){hres[i * stride] += cuda_host::to_host(e[i]);}
                else{hres[i * stride] -= cuda_host::to_host(e[i]);}
            }
        }
    };

    //Operations on cuda backend objects run on the device unless the active computeScope selects the host
    template <>
    struct dispatcher<cuda_backend>
    {
        template <typename F>
        static inline decltype(auto) run(F &&f)
        {
            using R = decltype(f(backend_algebra<cuda_backend>{}));
            if (computeScope::on_host())
            {
                if constexpr (std::is_void_v<R>){f(cuda_host_ops{}); return;}
                else{return static_cast<R>(f(cuda_host_ops{}));}
            }
            return f(backend_algebra<cuda_backend>{});
        }
    };
}

#endif
