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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_HOST_DISPATCH_CUH_
#define PYTTN_LINALG_BACKENDS_CUDA_HOST_DISPATCH_CUH_

#include <common/exception_handling.hpp>

#include "cuda_backend.hpp"
#include "cuda_backend.cuh"
#include "residency.cuh"

#include "../blas/blas_algebra.hpp"

#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace linalg
{
     //handle distribution of code to the host if the heterogeneous preference is host
    namespace heterogeneous
    {
        using residency::preference;
        using residency::side;

        template <typename T>
        struct host_type_of{using type = T;};
        template <typename T>
        struct host_type_of<cuda::std::complex<T>>{using type = std::complex<T>;};
        template <typename T>
        struct host_type_of<const T>{using type = const typename host_type_of<T>::type;};

        template <typename T>
        using host_type = typename host_type_of<T>::type;

        template <typename T>
        struct is_host_value : public is_valid_value_type<remove_cvref_t<host_type<T>>>{};

        // Scalar conversion
        template <typename T>
        static inline typename std::enable_if<!is_cuda_complex<T>::value, T>::type hval(const T &v) { return v; }
        template <typename T>
        static inline std::complex<T> hval(const cuda::std::complex<T> &v) { return std::complex<T>(v.real(), v.imag()); }

        // Complex conjugation of a host objects
        template <typename T>
        static inline typename std::enable_if<!is_complex<T>::value, T>::type conj_value(const T &v) { return v; }
        template <typename T>
        static inline std::complex<T> conj_value(const std::complex<T> &v) { return std::conj(v); }

        // conversion to device value
        template <typename T>
        static inline T dval(const T &v) { return v; }
        template <typename T>
        static inline cuda::std::complex<T> dval(const std::complex<T> &v) { return cuda::std::complex<T>(v.real(), v.imag()); }

        // cuda_transform_type -> blas character (op_n/op_t/op_h/op_c = N/T/C/I).
        static inline char hop(cuda_transform_type op)
        {
            switch (op)
            {
                case cuda_transform_type::n:
                    return 'N';
                case cuda_transform_type::t:
                    return 'T';
                case cuda_transform_type::h:
                    return 'C';
                case cuda_transform_type::c:
                    return 'I';
            }
            return 'N';
        }

        // n * stride inc
        static inline std::size_t span(std::size_t n, std::size_t inc) { return (n == 0 ? 0 : (n - 1) * inc + 1); }

        namespace detail
        {
            // Get host pointer
            template <typename T>
            static inline host_type<T> *mirror_of(void *m, std::size_t avail, std::size_t nbytes)
            {
                (void)avail;
                (void)nbytes;
                return reinterpret_cast<host_type<T> *>(m);
            }
        } // namespace detail

        //which side an operation runs on
        template <typename... Ptrs>
        static inline side choose(const void *out, Ptrs... ins)
        {
            if (residency::registry::host_state_count() == 0){return side::device;}
            const void *terms[] = {out, static_cast<const void *>(ins)...};
            side s = side::device;
            if (residency::registry::scoped_choose(terms, sizeof...(Ptrs) + 1, s)){return s;}
            bool all_registered = false;
            CALL_AND_RETHROW(s = residency::registry::choose_n(terms, sizeof...(Ptrs) + 1, &all_registered));
            if (s == side::host && !all_registered){return side::device;}
            return s;
        }

        //choose side a runtime term list wants to run on
        static inline side choose_list(const void *const *terms, std::size_t n)
        {
            if (residency::registry::host_state_count() == 0){return side::device;}
            side s = side::device;
            if (residency::registry::scoped_choose(terms, n, s)){return s;}
            bool all_registered = false;
            CALL_AND_RETHROW(s = residency::registry::choose_n(terms, n, &all_registered));
            if (s == side::host && !all_registered){return side::device;}
            return s;
        }

        //handle host side terms

        // read nbytes of ptr on host 
        template <typename T>
        static inline const host_type<T> *host_read(const T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror(static_cast<const void *>(ptr), &avail, nullptr, nullptr, nbytes), "Failed to acquire the host mirror of an term.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its terms does not belong to a registered device allocation.");
            return detail::mirror_of<const T>(m, avail, nbytes);
        }

        // write nbytes to ptr on host
        template <typename T>
        static inline host_type<T> *host_write(T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror_write(static_cast<const void *>(ptr), nbytes, false, &avail), "Failed to acquire the host mirror of an output term.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its terms does not belong to a registered device allocation.");
            return detail::mirror_of<T>(m, avail, nbytes);
        }

        // read and write to pointer on host
        template <typename T>
        static inline host_type<T> *host_read_write(T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror_write(static_cast<const void *>(ptr), nbytes, true, &avail), "Failed to acquire the host mirror of an in/out term.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its terms does not belong to a registered device allocation.");
            return detail::mirror_of<T>(m, avail, nbytes);
        }

        //host read but keeping device element type
        template <typename T>
        static inline const T *host_read_raw(const T *ptr, std::size_t nbytes){return reinterpret_cast<const T *>(host_read(ptr, nbytes));}

        template <typename T>
        static inline void device_read(const T *ptr, std::size_t nbytes){CALL_AND_HANDLE(residency::registry::acquire_read(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an term read on the device.");}

        template <typename T>
        static inline void device_write(T *ptr, std::size_t nbytes){CALL_AND_HANDLE(residency::registry::acquire_write(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an term written on the device.");}

        // read and write on device
        template <typename T>
        static inline void device_read_write(T *ptr, std::size_t nbytes){CALL_AND_HANDLE(residency::registry::aquire_readevice_write(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an term read and written on the device.");}

        // device read for every argument that is an object pointer ignoring the rest.
        static inline void device_read_pointer_args() {}

        template <typename A, typename... As>
        static inline void device_read_pointer_args(A &&a, As &&...as)
        {
            using bare = remove_cvref_t<A>;
            if constexpr (std::is_pointer<bare>::value && !std::is_function<typename std::remove_pointer<bare>::type>::value){CALL_AND_RETHROW(device_read(a, 0));}
            CALL_AND_RETHROW(device_read_pointer_args(std::forward<As>(as)...));
        }

        //lapack wrappers with type conversions needed
        namespace lapack
        {
            template <typename T>
            static inline void heev(char jobz, char uplo, int n, T *A, int lda, T *W)
            {
                residency::detail::trace_phase tp(residency::detail::phase::host_lapack);
                using blas_alg = backend_algebra<blas_backend>;
                T query(0);
                CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, &query, -1), "Failed to query the host workspace size for heev.");
                const int lwork = static_cast<int>(query) > 1 ? static_cast<int>(query) : 1;
                std::vector<T> work(static_cast<std::size_t>(lwork));
                CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, work.data(), lwork), "Host heev call failed.");
            }

            template <typename T>
            static inline void heev(char jobz, char uplo, int n, std::complex<T> *A, int lda, T *W)
            {
                residency::detail::trace_phase tp(residency::detail::phase::host_lapack);
                using blas_alg = backend_algebra<blas_backend>;
                std::complex<T> query(0);
                std::vector<T> rwork(static_cast<std::size_t>(3 * n > 1 ? 3 * n : 1));
                CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, &query, -1, rwork.data()), "Failed to query the host workspace size for heev.");
                const int lwork = static_cast<int>(query.real()) > 1 ? static_cast<int>(query.real()) : 1;
                std::vector<std::complex<T>> work(static_cast<std::size_t>(lwork));
                CALL_AND_HANDLE(blas_alg::heev(jobz, uplo, n, A, lda, W, work.data(), lwork, rwork.data()), "Host heev call failed.");
            }

            template <typename T>
            static inline void gesvd(char jobu, char jobv, int m, int n, T *A, int lda, T *S, T *U, int ldu, T *VT, int ldvt)
            {
                residency::detail::trace_phase tp(residency::detail::phase::host_lapack);
                using blas_alg = backend_algebra<blas_backend>;
                T query(0);
                CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, &query, -1), "Failed to query the host workspace size for gesvd.");
                const int lwork = static_cast<int>(query) > 1 ? static_cast<int>(query) : 1;
                std::vector<T> work(static_cast<std::size_t>(lwork));
                CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work.data(), lwork), "Host gesvd call failed.");
            }

            template <typename T>
            static inline void gesvd(char jobu, char jobv, int m, int n, std::complex<T> *A, int lda, T *S, std::complex<T> *U, int ldu, std::complex<T> *VT, int ldvt)
            {
                residency::detail::trace_phase tp(residency::detail::phase::host_lapack);
                using blas_alg = backend_algebra<blas_backend>;
                const int mn = (m < n ? m : n);
                std::vector<T> rwork(static_cast<std::size_t>(5 * mn > 1 ? 5 * mn : 1));
                std::complex<T> query(0);
                CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, &query, -1, rwork.data()), "Failed to query the host workspace size for gesvd.");
                const int lwork = static_cast<int>(query.real()) > 1 ? static_cast<int>(query.real()) : 1;
                std::vector<std::complex<T>> work(static_cast<std::size_t>(lwork));
                CALL_AND_HANDLE(blas_alg::gesvd(jobu, jobv, m, n, A, lda, S, U, ldu, VT, ldvt, work.data(), lwork, rwork.data()), "Host gesvd call failed.");
            }
        } // namespace lapack

    } // namespace heterogeneous
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_HOST_DISPATCH_CUH_//
