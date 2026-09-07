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
#include "../backends/cuda/residency.cuh"

#include "../linalg_forward_decl.hpp"

#include <cstdlib>
#include <limits>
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

        /*TODO: Remove poisoning from code and tests when confirmed working.
         * Device allocation poisoning (diagnostic, default off).
         *
         * PYTTN_CUDA_POISON_ALLOC=1 makes every device allocation come back
         * filled with 0xFF bytes instead of whatever the stream ordered memory
         * pool last had in that block.  0xFF... is a quiet NaN for float and
         * double, and therefore for the complex types built out of them, so an
         * algorithm that reads a buffer it never wrote produces NaN from the
         * first such read rather than a plausible looking number computed from
         * a previous tensor's contents.  That is what distinguishes a genuine
         * uninitialised read from ordinary floating point noise: without it the
         * defect only shows as a result that depends on allocation history.
         *
         * The size filters exist for bisection.  Once the poison says that SOME
         * buffer is read before it is written, narrowing the poison to a byte
         * range narrows the search to the allocations of that size:
         *
         *   PYTTN_CUDA_POISON_MIN_BYTES   poison only allocations >= this
         *   PYTTN_CUDA_POISON_MAX_BYTES   poison only allocations <= this
         *   PYTTN_CUDA_POISON_BYTE        fill byte, decimal or 0x prefixed
         *
         * Each is read once, on first use.  A run that does not set
         * PYTTN_CUDA_POISON_ALLOC pays one already-loaded bool test per
         * allocation.
         */
        namespace poison
        {
            inline bool enabled()
            {
                static const bool e = []() -> bool
                {
                    const char *v = std::getenv("PYTTN_CUDA_POISON_ALLOC");
                    return (v != nullptr && v[0] == '1');
                }();
                return e;
            }

            inline int fill_byte()
            {
                static const int b = []() -> int
                {
                    const char *v = std::getenv("PYTTN_CUDA_POISON_BYTE");
                    if (v == nullptr)
                    {
                        return 0xFF;
                    }
                    return static_cast<int>(std::strtol(v, nullptr, 0) & 0xFF);
                }();
                return b;
            }

            inline std::size_t min_bytes()
            {
                static const std::size_t m = []() -> std::size_t
                {
                    const char *v = std::getenv("PYTTN_CUDA_POISON_MIN_BYTES");
                    return (v == nullptr ? std::size_t(0) : static_cast<std::size_t>(std::strtoull(v, nullptr, 0)));
                }();
                return m;
            }

            inline std::size_t max_bytes()
            {
                static const std::size_t m = []() -> std::size_t
                {
                    const char *v = std::getenv("PYTTN_CUDA_POISON_MAX_BYTES");
                    return (v == nullptr ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(std::strtoull(v, nullptr, 0)));
                }();
                return m;
            }

            // Fill a freshly allocated device buffer with the poison pattern.
            // Issued on the legacy default stream, which is the stream the
            // allocation itself was ordered on, so the fill is ordered ahead of
            // every use of the buffer without a synchronise.
            inline void fill(void *ptr, std::size_t nbytes)
            {
                if (ptr == nullptr || nbytes == 0 || !enabled())
                {
                    return;
                }
                if (nbytes < min_bytes() || nbytes > max_bytes())
                {
                    return;
                }
                CALL_AND_HANDLE(cuda_safe_call(cudaMemsetAsync(ptr, fill_byte(), nbytes, cudaStream_t(0))), "Failed to poison a freshly allocated device buffer.");
            }
        } // namespace poison

        template <typename T>
        class allocator<T, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            // Device buffer allocation.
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
                    // diagnostic only; a no-op unless PYTTN_CUDA_POISON_ALLOC is set
                    CALL_AND_HANDLE(poison::fill(static_cast<void *>(res), nbytes), "Failed to poison a pooled device allocation.");
                    CALL_AND_HANDLE(residency::registry::add(const_cast<void *>(static_cast<const void *>(res)), nbytes), "Failed to register a pooled device allocation with the residency registry.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                // diagnostic only; a no-op unless PYTTN_CUDA_POISON_ALLOC is set
                CALL_AND_HANDLE(poison::fill(static_cast<void *>(res), nbytes), "Failed to poison a device allocation.");
                CALL_AND_HANDLE(residency::registry::add(const_cast<void *>(static_cast<const void *>(res)), nbytes), "Failed to register a device allocation with the residency registry.");
                return res;
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr)
                {
                    CALL_AND_HANDLE(residency::registry::remove(const_cast<void *>(static_cast<const void *>(v))), "Failed to unregister a device allocation from the residency registry.");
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

        // Allocator for pinned host memory
        template <typename T>
        class pinned_host_allocator
        {
            using size_type = typename traits<cuda_backend>::size_type;
            using mutable_type = typename std::remove_const<T>::type;

        public:
            static inline T *allocate(size_type n)
            {
                void *res = nullptr;
                CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&res, n * sizeof(T))), "Failed to allocate pinned host buffer.");
                return static_cast<T *>(res);
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr){CALL_AND_HANDLE(cuda_safe_call(cudaFreeHost(const_cast<mutable_type *>(v))), "Failed to deallocate pinned host buffer.");}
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
                static inline bool acquire_operands(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    const std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(T);
                    if (type == cudaMemcpyDeviceToHost)
                    {
                        if (!residency::registry::is_valid_on(src, residency::side::device))
                        {
                            std::size_t avail = 0;
                            void *mirror = residency::registry::acquire_host_mirror(src, &avail, nullptr, nullptr, nbytes);
                            if (mirror != nullptr && avail >= nbytes)
                            {
                                std::memcpy(static_cast<void *>(dest), mirror, nbytes);
                                return true;
                            }
                        }
                        return false;
                    }
                    if (type == cudaMemcpyHostToDevice)
                    {
                        if (residency::registry::host_state_count() != 0)
                        {
                            const void *ops[1] = {static_cast<const void *>(dest)};
                            bool all_registered = false;
                            residency::side s = residency::side::device;
                            if (!residency::registry::scoped_choose(ops, 1, s))
                            {
                                CALL_AND_RETHROW(s = residency::registry::choose_n(ops, 1, &all_registered));
                            }
                            else{all_registered = true;}
                            if (all_registered && s == residency::side::host)
                            {
                                std::size_t avail = 0;
                                void *hdest = nullptr;
                                CALL_AND_HANDLE(hdest = residency::registry::acquire_host_mirror_write(static_cast<const void *>(dest), nbytes, false, &avail), "Failed to acquire the host mirror of a host to device copy's destination.");
                                if (hdest != nullptr && avail >= nbytes)
                                {
                                    std::memmove(hdest, static_cast<const void *>(src), nbytes);
                                    return true;
                                }
                            }
                        }
                        CALL_AND_RETHROW(residency::registry::acquire_write(dest, nbytes, residency::side::device, false));
                        return false;
                    }
                    if (type == cudaMemcpyDeviceToDevice)
                    {
                        const void *ops[2] = {static_cast<const void *>(dest), static_cast<const void *>(src)};
                        bool all_registered = false;
                        residency::side s = residency::side::device;
                        CALL_AND_RETHROW(s = residency::registry::choose_n(ops, 2, &all_registered));
                        if (all_registered && s == residency::side::host)
                        {
                            std::size_t src_avail = 0;
                            std::size_t dest_avail = 0;
                            void *hsrc = nullptr;
                            void *hdest = nullptr;

                            CALL_AND_HANDLE(hsrc = residency::registry::acquire_host_mirror(static_cast<const void *>(src), &src_avail, nullptr, nullptr, nbytes), "Failed to acquire the host mirror of a device to device copy's source.");
                            CALL_AND_HANDLE(hdest = residency::registry::acquire_host_mirror_write(static_cast<const void *>(dest), nbytes, true, &dest_avail), "Failed to acquire the host mirror of a device to device copy's destination.");
                            if (hsrc != nullptr && hdest != nullptr && src_avail >= nbytes && dest_avail >= nbytes)
                            {
                                std::memmove(hdest, hsrc, nbytes);
                                return true;
                            }

                        }
                        CALL_AND_RETHROW(residency::registry::acquire_read(src, nbytes, residency::side::device));
                        CALL_AND_RETHROW(residency::registry::acquire_write(dest, nbytes, residency::side::device));
                    }
                    return false;
                }

                //synchronous copy
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_operands(src, n, dest, type), "Failed to resolve the residency of a memory transfer's operands.");
                    if (served){return;}
                    cudaStream_t stream = reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(dest, src, n * sizeof(T), type, stream)), "cudaMemcpyAsync call failed.");
                    if (type != cudaMemcpyDeviceToDevice)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise stream following host <-> device memory transfer.");
                    }
                    if (type == cudaMemcpyHostToDevice)
                    {
                        CALL_AND_RETHROW(residency::registry::poison_stale(dest, residency::side::host));
                    }
                }

                // Streamed copy.
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type, cudaStream_t stream)
                {
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_operands(src, n, dest, type), "Failed to resolve the residency of a memory transfer's operands.");
                    if (served){return;}
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(dest, src, n * sizeof(T), type, stream)), "cudaMemcpyAsync call failed.");
                    if (type == cudaMemcpyHostToDevice && residency::registry::poison())
                    {
                        // debug only: the deferred poisoning must not race the copy
                        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise stream before poisoning a stale host mirror.");
                        CALL_AND_RETHROW(residency::registry::poison_stale(dest, residency::side::host));
                    }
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
            static inline void fill(T *dest, size_type n, const U &val)
            {
                backend_algebra<cuda_backend>::fill_n(dest, n, T(val));
            }
        }; // class filler<cuda_backend>
    } // namespace memory
} // namespace linalg

#endif // PYTTN_LINALG_UTILS_MEMORY_HELPER_CUH_//
