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
    /*
     * Host dispatch for the cuda backend.
     *
     * Every entry point of backend_algebra<cuda_backend> asks choose() which
     * side of the dual resident allocations its operands live on and, when the
     * answer is the host, runs the SAME operation through
     * backend_algebra<blas_backend> on the allocations' host mirrors instead of
     * launching a kernel.  This file holds the small helper family that makes
     * such a branch a two line affair:
     *
     *     const auto s = heterogeneous::choose(out, in);
     *     if (s == heterogeneous::side::host)
     *     {
     *         // out: written, n elements; in: read, n elements
     *         backend_algebra<blas_backend>::f(heterogeneous::hwrite(out, nb), heterogeneous::hread(in, nb), ...);
     *     }
     *     else
     *     {
     *         heterogeneous::dread(in, nb);  heterogeneous::dwrite(out, nb);
     *         ... existing device code, unchanged ...
     *     }
     *
     * COST.  While nothing in the run is host resident (the default, and the
     * whole of a pure GPU run) residency::detail::host_state_count() is zero,
     * choose() returns side::device after a single relaxed atomic load and each
     * of dread/dwrite/drmw collapses to the same load.  No map lookup, no lock,
     * no allocation; the device path is the P0 path with a handful of atomic
     * loads in front of it.
     *
     * EXTENTS.  Every helper takes the number of BYTES the operation touches at
     * the pointer.  The registry always transfers whole allocations, so the
     * count is not what decides how much moves; it exists so that the extents
     * are written down at each call site (they are the thing that a partial
     * transfer policy would need, and the thing a reviewer has to check), and
     * so that an extent which overshoots its allocation is caught.  An extent
     * that runs past the end of the allocation is clamped rather than rejected,
     * since several of the backend's extents are upper bounds (lda*n for a
     * matrix whose last column is short, say) rather than exact spans.
     *
     * READ vs WRITE.  hwrite is for a write that covers the whole window from
     * the pointer onwards - the registry's prefix-write rule then lets it skip
     * paging the allocation in.  hrmw is for everything else: an operand that
     * is read as well as written (axpy's Y, gemm's C with beta != 0, every
     * *_assign), and any write that is strided or otherwise leaves live bytes
     * inside the window it spans (copy_matrix_subblock, set_tensor_block, the
     * batched and strided forms).  When in doubt use hrmw: it costs a transfer
     * that hwrite would have skipped, never a wrong answer.
     */
    namespace heterogeneous
    {
        using residency::preference;
        using residency::side;

        /*
         * The host type corresponding to a cuda backend value type.
         *
         * The device backend spells complex numbers cuda::std::complex<T>,
         * which is layout compatible with std::complex<T> but is not the same
         * type, and backend_algebra<blas_backend> only accepts the latter (see
         * is_valid_value_type).  Everything else - float, double, int, size_t -
         * maps to itself.
         */
        template <typename T>
        struct host_type_of
        {
            using type = T;
        };
        template <typename T>
        struct host_type_of<cuda::std::complex<T>>
        {
            using type = std::complex<T>;
        };
        template <typename T>
        struct host_type_of<const T>
        {
            using type = const typename host_type_of<T>::type;
        };

        template <typename T>
        using host_type = typename host_type_of<T>::type;

        // Can backend_algebra<blas_backend> be asked to operate on this element
        // type at all?  Buffers of int / size_t (csr row pointers, pivot
        // arrays, index buffers) reach several of the entry points below and
        // have no blas analogue, so those calls stay on the device.
        template <typename T>
        struct is_host_value : public is_valid_value_type<remove_cvref_t<host_type<T>>>
        {
        };

        // Scalar conversion, for the alpha/beta parameters that travel
        // alongside the buffers.
        template <typename T>
        static inline typename std::enable_if<!is_cuda_complex<T>::value, T>::type hval(const T &v) { return v; }
        template <typename T>
        static inline std::complex<T> hval(const cuda::std::complex<T> &v) { return std::complex<T>(v.real(), v.imag()); }

        // Complex conjugation of a HOST spelling value, for the host paths that
        // have to transform a factor rather than just hand it on (gesvdj, whose
        // device routine returns V where LAPACK returns V^H).
        template <typename T>
        static inline typename std::enable_if<!is_complex<T>::value, T>::type conj_value(const T &v) { return v; }
        template <typename T>
        static inline std::complex<T> conj_value(const std::complex<T> &v) { return std::conj(v); }

        // and back again, for the scalar RESULTS (dot, trace) that a host
        // dispatched operation has to return in the device spelling.
        template <typename T>
        static inline T dval(const T &v) { return v; }
        template <typename T>
        static inline cuda::std::complex<T> dval(const std::complex<T> &v) { return cuda::std::complex<T>(v.real(), v.imag()); }

        // cuda_transform_type -> the char that backend_algebra<blas_backend>
        // uses for the same operation (op_n/op_t/op_h/op_c = N/T/C/I).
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

        // Number of elements spanned by n entries of stride inc.
        static inline std::size_t span(std::size_t n, std::size_t inc) { return (n == 0 ? 0 : (n - 1) * inc + 1); }

        namespace detail
        {
            // Translate ptr to its host mirror, having already acquired the
            // allocation on the host.  nbytes is the caller's window, clamped
            // to the end of the allocation.
            template <typename T>
            static inline host_type<T> *mirror_of(void *m, std::size_t avail, std::size_t nbytes)
            {
                (void)avail;
                (void)nbytes;
                return reinterpret_cast<host_type<T> *>(m);
            }
        } // namespace detail

        /*
         * Which side should an operation writing out and reading ins run on.
         *
         * This is registry::choose plus one guard: an operation is only moved
         * to the host if EVERY one of its operands resolves to a registered
         * allocation, since an operand that does not has no host mirror to run
         * against.  The guard can only ever answer "device" where choose()
         * answered "host", so it cannot make a wrongly placed operation, only a
         * conservatively placed one.  The pointers it rejects are foreign
         * memory wrapped in a tensor_view, the backend's own cudaMalloc scratch
         * buffers (the `ones` vector of outer_contract, cub's reduction
         * temporaries), and the host stack addresses that the SVD call sites
         * pass for outputs the job code says are unused.
         *
         * The guard is resolved inside the registry's own operand scan (the
         * all_registered out parameter of choose_n) rather than with a find()
         * per operand afterwards, so a dispatch decision costs ONE registry
         * lock acquisition rather than one plus one per operand.
         */
        template <typename... Ptrs>
        static inline side choose(const void *out, Ptrs... ins)
        {
            if (residency::registry::host_state_count() == 0)
            {
                return side::device;
            }
            const void *operands[] = {out, static_cast<const void *>(ins)...};
            side s = side::device;
            // inside a node update the side, and often the veto too, are known
            // without touching the registry at all
            if (residency::registry::scoped_choose(operands, sizeof...(Ptrs) + 1, s))
            {
                return s;
            }
            bool all_registered = false;
            CALL_AND_RETHROW(s = residency::registry::choose_n(operands, sizeof...(Ptrs) + 1, &all_registered));
            if (s == side::host && !all_registered)
            {
                return side::device;
            }
            return s;
        }

        /*
         * choose() for an operand list assembled at run time, for an operation
         * whose operand SET depends on its arguments - gesvd, whose U and VT
         * are not referenced at all under the corresponding 'N' job code, and
         * so must not be allowed to veto the dispatch.  operands[0] is the
         * output.  Same rule, same unregistered-operand guard, same fast path.
         */
        static inline side choose_list(const void *const *operands, std::size_t n)
        {
            if (residency::registry::host_state_count() == 0)
            {
                return side::device;
            }
            side s = side::device;
            if (residency::registry::scoped_choose(operands, n, s))
            {
                return s;
            }
            bool all_registered = false;
            CALL_AND_RETHROW(s = residency::registry::choose_n(operands, n, &all_registered));
            if (s == side::host && !all_registered)
            {
                return side::device;
            }
            return s;
        }

        ///////////////////////////////////////////////////////////////////////
        //                        host side operands                         //
        ///////////////////////////////////////////////////////////////////////
        /*
         * ORDERING.  Within a host branch, resolve EVERY operand whose contents
         * matter (hread, and hrmw) BEFORE any pure hwrite.  hwrite applies the
         * registry's prefix-write rule: at offset zero it marks the allocation
         * host valid WITHOUT paging it in, so a later hread of an operand that
         * shares that allocation would find the host side already "valid" and
         * read an unpopulated mirror.  Assign each result to a local rather
         * than nesting the calls in one expression, where the evaluation order
         * is unspecified.
         */

        // Read nbytes at ptr on the host.  Pages the allocation in if the
        // device holds the only valid copy; both sides are valid afterwards.
        template <typename T>
        static inline const host_type<T> *hread(const T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror(static_cast<const void *>(ptr), &avail, nullptr, nullptr, nbytes), "Failed to acquire the host mirror of an operand.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its operands does not belong to a registered device allocation.");
            return detail::mirror_of<const T>(m, avail, nbytes);
        }

        // Overwrite nbytes at ptr on the host.  Only for a write that covers
        // the whole window from ptr onwards - see the file comment.
        template <typename T>
        static inline host_type<T> *hwrite(T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror_write(static_cast<const void *>(ptr), nbytes, false, &avail), "Failed to acquire the host mirror of an output operand.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its operands does not belong to a registered device allocation.");
            return detail::mirror_of<T>(m, avail, nbytes);
        }

        // Read and write nbytes at ptr on the host: an in/out operand, or a
        // write that leaves live bytes inside the window it spans.
        template <typename T>
        static inline host_type<T> *hrmw(T *ptr, std::size_t nbytes)
        {
            std::size_t avail = 0;
            void *m = nullptr;
            CALL_AND_HANDLE(m = residency::registry::acquire_host_mirror_write(static_cast<const void *>(ptr), nbytes, true, &avail), "Failed to acquire the host mirror of an in/out operand.");
            ASSERT(m != nullptr, "Failed to run an operation on the host.  One of its operands does not belong to a registered device allocation.");
            return detail::mirror_of<T>(m, avail, nbytes);
        }

        /*
         * hread, but keeping the DEVICE spelling of the element type.
         *
         * The expression tree evaluators read their leaves through operator[]s
         * that are compiled for cuda::std::complex<T>; since that type has the
         * same layout as std::complex<T> and the mirror holds the same bytes,
         * the host evaluation can use the same code on the mirror provided the
         * pointer keeps its type.  Only for that case - do not use it to feed a
         * backend_algebra<blas_backend> call, which needs the host spelling.
         */
        template <typename T>
        static inline const T *hread_raw(const T *ptr, std::size_t nbytes)
        {
            return reinterpret_cast<const T *>(hread(ptr, nbytes));
        }

        ///////////////////////////////////////////////////////////////////////
        //                       device side operands                        //
        ///////////////////////////////////////////////////////////////////////

        template <typename T>
        static inline void dread(const T *ptr, std::size_t nbytes)
        {
            CALL_AND_HANDLE(residency::registry::acquire_read(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an operand read on the device.");
        }

        template <typename T>
        static inline void dwrite(T *ptr, std::size_t nbytes)
        {
            CALL_AND_HANDLE(residency::registry::acquire_write(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an operand written on the device.");
        }

        // The read and the write of an in/out operand are resolved together,
        // under one registry lock rather than two; the outcome is exactly that
        // of an acquire_read followed by an acquire_write on the same side.
        template <typename T>
        static inline void drmw(T *ptr, std::size_t nbytes)
        {
            CALL_AND_HANDLE(residency::registry::acquire_rmw(static_cast<const void *>(ptr), nbytes, side::device), "Failed to resolve the residency of an operand read and written on the device.");
        }

        /*
         * acquire_read(device) for every argument that is an object pointer,
         * ignoring the rest.
         *
         * func_fill_1/2/3 forward an arbitrary argument pack to a device
         * functor, and those arguments routinely include raw device buffers
         * (determinant.cuh passes the matrix and the pivot array).  The
         * dispatch layer cannot see which of them are buffers by name, but it
         * can see which are pointers, and a pointer that turns out not to
         * belong to a registered allocation is ignored by the registry anyway.
         */
        static inline void dread_pointer_args() {}

        template <typename A, typename... As>
        static inline void dread_pointer_args(A &&a, As &&...as)
        {
            using bare = remove_cvref_t<A>;
            if constexpr (std::is_pointer<bare>::value && !std::is_function<typename std::remove_pointer<bare>::type>::value)
            {
                CALL_AND_RETHROW(dread(a, 0));
            }
            CALL_AND_RETHROW(dread_pointer_args(std::forward<As>(as)...));
        }

        ///////////////////////////////////////////////////////////////////////
        //                    host LAPACK shims                              //
        ///////////////////////////////////////////////////////////////////////
        /*
         * backend_algebra<blas_backend>'s LAPACK wrappers are overloaded on the
         * concrete value type, and the complex overloads carry the extra real
         * RWORK argument that the real ones do not.  These shims give them one
         * signature each so that the cuda entry points can call them from a
         * single template, and size the host workspaces themselves (a LAPACK
         * workspace query) rather than reusing the device side workspace, whose
         * size came from a cuSOLVER query and means nothing to LAPACK.
         */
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
