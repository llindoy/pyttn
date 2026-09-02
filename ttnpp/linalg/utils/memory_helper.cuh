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

#ifndef PYTTN_LINALG_UTILS_MEMORY_HELPER_CUH_
#define PYTTN_LINALG_UTILS_MEMORY_HELPER_CUH_

#include <common/exception_handling.hpp>
#include "memory_helper.hpp"
#include "../backends/cuda/cuda_backend.hpp"
#include "../backends/cuda/cuda_algebra.cuh"
#include "../backends/cuda/cuda_utils.cuh"

#include "../linalg_forward_decl.hpp"

#include <type_traits>

namespace linalg
{
    namespace memory
    {
        // Process-wide latch recording whether device allocations are currently
        // being served from the cuda_environment's stream-ordered memory pool.
        // It is set the first time a pool allocation succeeds and is never
        // cleared.  This matters for correctness of deallocate(): memory obtained
        // from cudaMallocAsync / cudaMallocFromPoolAsync MUST be released with
        // cudaFreeAsync (a plain cudaFree cannot free it), and vice versa.  Pool
        // support is a device property that does not change during a run, so a
        // single latch keeps the alloc and free paths matched even for a buffer
        // that outlives the cuda_environment that created the pool (during
        // static teardown the environment may already report uninitialised, but
        // the pointer still has to go through cudaFreeAsync).
        inline bool &cuda_device_pool_in_use()
        {
            static bool in_use = false;
            return in_use;
        }

        template <typename T>
        class allocator<T, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            // Device buffer allocation.
            //
            // Design (VRAM project phase 2a): rather than issuing a fresh
            // cudaMalloc / cudaFree syscall for every per-node tensor buffer on
            // every evaluation pass, allocations are served from a CUDA-12
            // stream-ordered memory pool (the cudaMallocAsync backend) owned by
            // the cuda_environment.  The pool retains freed buffers (its release
            // threshold is set to the maximum) so that after warm-up an
            // allocate / deallocate pair is satisfied entirely inside the driver
            // with no syscall - which is what collapses the structural
            // cudaMalloc / cudaFree time seen on the A100 profile.
            //
            // Ordering / correctness: every allocation and free is issued on the
            // legacy default (null) stream (stream 0).  In the backend's default
            // blocking-stream configuration all device work - kernels, cub
            // reductions, the many bare cudaMemcpy calls, and the environment's
            // own stream 0 - runs on (or implicitly serialises against) the null
            // stream, so a stream-0-ordered free is ordered after every kernel
            // that could still be reading the buffer, exactly as the old
            // fully-synchronous cudaMalloc / cudaFree were.  Because both the
            // alloc and the free use the same stream there is no cross-stream
            // free hazard.  The opt-in non-blocking-stream mode deliberately
            // removes that implicit null-stream ordering and is already
            // documented as requiring the backend's bare null-stream call sites
            // to be made stream aware before it can be used as a default; making
            // the pooled free stream aware belongs to that same follow-up
            // (residency manager, phase 2b), not here.
            static inline T* allocate(size_type n)
            {
                T* res = nullptr;
                const size_type nbytes = n * sizeof(T);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                void *pool = cuda_backend::environment().memory_pool();
                if (pool != nullptr)
                {
                    cuda_device_pool_in_use() = true;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMallocFromPoolAsync(reinterpret_cast<void **>(&res), nbytes, static_cast<cudaMemPool_t>(pool), cudaStream_t(0))), "Failed to allocate memory buffer from the device memory pool.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                return res;
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr)
                {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                    if (cuda_device_pool_in_use())
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaFreeAsync(static_cast<void *>(v), cudaStream_t(0))), "Failed to deallocate memory buffer.");
                        v = nullptr;
                        return;
                    }
#endif
                    CALL_AND_HANDLE(cuda_safe_call(cudaFree(v)), "Failed to deallocate memory buffer.");
                }
                v = nullptr;
            }
        };

        // Allocator for page-locked (pinned) host memory.  This is deliberately a
        // standalone class rather than a specialisation of allocator<T, backend>
        // so that it cannot perturb the behaviour of allocator<T, blas_backend>,
        // which is the allocator used for every host side buffer in the library.
        //
        // Pinned host memory is required for cudaMemcpyAsync to be genuinely
        // asynchronous: a copy issued from (or to) pageable host memory is staged
        // through an internal bounce buffer by the driver and therefore behaves
        // synchronously with respect to the host regardless of the stream it is
        // issued on.  It is a scarce resource (it is physically resident and
        // unswappable), so it should only be used for buffers that are copied
        // often - for example the host mirror of a device tensor that the
        // residency manager is actively paging in and out of VRAM.
        template <typename T>
        class pinned_host_allocator
        {
            using size_type = typename traits<cuda_backend>::size_type;
            // T may be const qualified (allocator<T, blas_backend> supports that
            // via new/delete[], and host_access is instantiated with const value
            // types by the const tensor slice specialisations), but the cuda
            // runtime allocation API deals only in void*.
            using mutable_type = typename std::remove_const<T>::type;

        public:
            static inline T *allocate(size_type n)
            {
                void *res = nullptr;
                CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&res, n * sizeof(T))), "Failed to allocate pinned host memory buffer.");
                return static_cast<T *>(res);
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaFreeHost(const_cast<mutable_type *>(v))), "Failed to deallocate pinned host memory buffer.");
                }
                v = nullptr;
            }
        };

        namespace internal
        {
            class cuda_transfer
            {
            public:
                using size_type = typename traits<cuda_backend>::size_type;
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpy(dest, src, n * sizeof(T), type)), "cudaMemcpy call failed.");
                }

                // Stream ordered copy.  This issues a cudaMemcpyAsync on the supplied
                // stream and does NOT synchronise: the caller is responsible for
                // ordering any subsequent access to either buffer, either by issuing
                // that work on the same stream or by synchronising the stream (see
                // cuda_environment::stream_synchronise).
                //
                // NOTE: a host to device or device to host copy only genuinely overlaps
                // with other work when the host side buffer is page locked (see
                // pinned_host_allocator above).  For pageable host memory the driver
                // stages the transfer through an internal buffer and the call behaves
                // synchronously from the host's point of view; it remains correct, it
                // simply does not overlap.  Device to device copies are always
                // asynchronous with respect to the host.
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type, cudaStream_t stream)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(dest, src, n * sizeof(T), type, stream)), "cudaMemcpyAsync call failed.");
                }

                template <typename T, size_t D>
                static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, T *dest, const std::array<size_type, D> &d_strides, cudaMemcpyKind type)
                {
                    RAISE_EXCEPTION("Noncontiguous copy not supported by cuda transfer.");
                }

                template <typename T, size_t D>
                static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, T *dest, const std::array<size_type, D> &d_strides, cudaMemcpyKind type, cudaStream_t stream)
                {
                    RAISE_EXCEPTION("Noncontiguous copy not supported by cuda transfer.");
                }
            };

        } // namespace internal

        // blas to cuda memory transfer
        template <>
        class transfer<blas_backend, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;
        public:
            template <typename T, typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy(const T *const src, size_type n, DT *const dest) { CALL_AND_HANDLE(internal::cuda_transfer::copy(reinterpret_cast<const DT*>(src), n, dest, cudaMemcpyHostToDevice), "Failed to perform host to device memory transfer."); }
            template <typename T, typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy(const T *const src, size_type n, DT *const dest, cudaStream_t stream) { CALL_AND_HANDLE(internal::cuda_transfer::copy(reinterpret_cast<const DT*>(src), n, dest, cudaMemcpyHostToDevice, stream), "Failed to perform asynchronous host to device memory transfer."); }

            template <typename T, size_t D,  typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy_noncontiguous(const T *const src, const std::array<size_t, D> &strides, size_type n, DT *const dest)
            {
                CALL_AND_RETHROW(internal::cuda_transfer::copy_noncontiguous(reinterpret_cast<const DT*>(src), strides, n, dest, cudaMemcpyHostToDevice));
            }

            template <typename T, size_t D,  typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, DT *dest, const std::array<size_type, D> &d_strides)
            {
                CALL_AND_RETHROW(internal::cuda_transfer::copy_noncontiguous(reinterpret_cast<const DT*>(src), size, s_strides, dest, d_strides, cudaMemcpyHostToDevice));
            }

            template <typename T, size_t D, typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, DT *dest, const std::array<size_type, D> &d_strides, cudaStream_t stream)
            {
                CALL_AND_RETHROW(internal::cuda_transfer::copy_noncontiguous(reinterpret_cast<const DT*>(src), size, s_strides, dest, d_strides, cudaMemcpyHostToDevice, stream));
            }
        };

        // cuda to blas memory transfer
        template <>
        class transfer<cuda_backend, blas_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            template <typename T, typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy(const DT *const src, size_type n, T *const dest) { CALL_AND_HANDLE(internal::cuda_transfer::copy(reinterpret_cast<const T*>(src), n, dest, cudaMemcpyDeviceToHost), "Failed to perform device to host memory transfer."); }
            template <typename T, typename DT =  typename device_type<T, cuda_backend>::type>
            static inline void copy(const DT *const src, size_type n, T *const dest, cudaStream_t stream) { CALL_AND_HANDLE(internal::cuda_transfer::copy(reinterpret_cast<const T*>(src), n, dest, cudaMemcpyDeviceToHost, stream), "Failed to perform asynchronous device to host memory transfer."); }
        };

        // cuda to cuda memory transfer
        template <>
        class transfer<cuda_backend, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            template <typename T>
            static inline void copy(const T *const src, size_type n, T *const dest) { CALL_AND_HANDLE(internal::cuda_transfer::copy(src, n, dest, cudaMemcpyDeviceToDevice), "Failed to perform device to device memory transfer."); }
            template <typename T>
            static inline void copy(const T *const src, size_type n, T *const dest, cudaStream_t stream) { CALL_AND_HANDLE(internal::cuda_transfer::copy(src, n, dest, cudaMemcpyDeviceToDevice, stream), "Failed to perform asynchronous device to device memory transfer."); }

            template <typename T, size_t D>
            static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, T *dest, const std::array<size_type, D> &d_strides)
            {
                CALL_AND_RETHROW(internal::cuda_transfer::copy_noncontiguous(src, size, s_strides, dest, d_strides, cudaMemcpyDeviceToDevice));
            }

            template <typename T, size_t D>
            static inline void copy_noncontiguous(const T *const src, const std::array<size_type, D> &size, const std::array<size_type, D> &s_strides, T *dest, const std::array<size_type, D> &d_strides, cudaStream_t stream)
            {
                CALL_AND_RETHROW(internal::cuda_transfer::copy_noncontiguous(src, size, s_strides, dest, d_strides, cudaMemcpyDeviceToDevice, stream));
            }
        };

        template <typename T>
        class filler<T, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            template <typename U>
            static inline void fill(T *dest, size_type n, const U &val) { backend_algebra<cuda_backend>::fill_n(dest, n, T(val)); }
        }; // class filler<cuda_backend>
    } // namespace memory
} // namespace linalg

#endif // PYTTN_LINALG_UTILS_MEMORY_HELPER_CUH_//
