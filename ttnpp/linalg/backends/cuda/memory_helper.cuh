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
#include "../blas/memory_helper.hpp"
#include "cuda_backend.hpp"
#include "cuda_algebra.cuh"
#include "cuda_utils.cuh"

#include "../../linalg_forward_decl.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace linalg
{
    namespace memory
    {
        template <typename T>
        class allocator<T, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            // Device buffer allocation.
            static inline T* allocate(size_type n)
            {
                std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(T);
                return static_cast<T *>(allocate_raw(nbytes));
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr){CALL_AND_HANDLE(free_block(static_cast<void *>(v)), "Failed to deallocate memory buffer.");}
                v = nullptr;
            }

        private:
            static inline void free_block(void *p)
            {
                if (p == nullptr){return;}
                ASSERT(cuda_backend::is_initialised(), "The cuda_backend has not been initialised.  Please call cuda_backend::initialise() before deallocating memory.");

#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                auto &environment = cuda_backend::environment();
                if (environment.memory_pool_supported())
                {
                    void *pool_handle = environment.memory_pool();
                    ASSERT(pool_handle != nullptr, "The cuda_environment memory pool is not available.  Please ensure that the cuda_environment has been initialised with a valid memory pool.");
                    const cudaStream_t stream = static_cast<cudaStream_t>(environment.current_stream());
                    CALL_AND_HANDLE(cuda_safe_call(cudaFreeAsync(p, stream)), "Failed to deallocate memory buffer.");
                    return;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaFree(p)), "Failed to deallocate memory buffer.");
            }

            static inline void *allocate_raw(std::size_t nbytes)
            {
                ASSERT(cuda_backend::is_initialised(), "The cuda_backend has not been initialised.  Please call cuda_backend::initialise() before allocating memory.");
                if(nbytes == 0){return nullptr;}
                void *res = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                auto &environment = cuda_backend::environment();
                if (environment.memory_pool_supported())
                {
                    void *pool_handle = environment.memory_pool();
                    ASSERT(pool_handle != nullptr, "The cuda_environment memory pool is not available.  Please ensure that the cuda_environment has been initialised with a valid memory pool.");
                    const cudaMemPool_t pool = static_cast<cudaMemPool_t>(pool_handle);
                    const cudaStream_t stream = static_cast<cudaStream_t>(environment.current_stream());
                    
                    CALL_AND_HANDLE(cuda_safe_call(cudaMallocFromPoolAsync(&res, nbytes, pool, stream)), "Failed to allocate memory buffer from the device memory pool.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                return res;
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
            // A ring of pinned host slots (for each thread) that small host to device copies are staged through.  The data is copied
            // into a slot and sent from there asynchronously, so the source can be reused as soon as upload returns and the stream is
            // not synchronised.  A slot is only waited on when the ring comes back round to it, until the copy that last read it is done.
            class h2d_staging
            {
            public:
                static constexpr std::size_t nslots = 16;
                static constexpr std::size_t slot_bytes = std::size_t(128) * 1024;

                h2d_staging() = default;
                h2d_staging(const h2d_staging &) = delete;
                h2d_staging &operator=(const h2d_staging &) = delete;

                ~h2d_staging()
                {
                    // a worker thread's ring can be destroyed at exit after the environment: is_live never re-initialises it
                    if (cuda_backend::is_live())
                    {
                        for (std::size_t i = 0; i < nslots; ++i)
                        {
                            if (m_event[i] != nullptr)
                            {
                                cudaEventSynchronize(m_event[i]);
                                cudaEventDestroy(m_event[i]);
                            }
                            if (m_host[i] != nullptr){cudaFreeHost(m_host[i]);}
                        }
                    }
                }

                // Copy nbytes from the host pointer src to the device pointer dest on stream.  Returns false without doing anything when
                // the copy does not fit in a slot.
                bool upload(void *dest, const void *src, std::size_t nbytes, cudaStream_t stream)
                {
                    if (nbytes > slot_bytes){return false;}
                    m_slot = (m_slot + 1) % nslots;
                    if (m_host[m_slot] == nullptr)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaMallocHost(&m_host[m_slot], slot_bytes)), "Failed to allocate a host to device staging slot.");
                    }
                    else if (m_event[m_slot] != nullptr)
                    {
                        // the slot must not be overwritten before the copy that last read it has completed
                        CALL_AND_HANDLE(cuda_safe_call(cudaEventSynchronize(m_event[m_slot])), "Failed to wait for a host to device staging slot.");
                    }
                    if (nbytes != 0){std::memcpy(m_host[m_slot], src, nbytes);}
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(dest, m_host[m_slot], nbytes, cudaMemcpyHostToDevice, stream)), "cudaMemcpyAsync call failed.");
                    if (m_event[m_slot] == nullptr)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaEventCreateWithFlags(&m_event[m_slot], cudaEventDisableTiming)), "Failed to create a host to device staging event.");
                    }
                    CALL_AND_HANDLE(cuda_safe_call(cudaEventRecord(m_event[m_slot], stream)), "Failed to record a host to device staging event.");
                    return true;
                }

            private:
                std::size_t m_slot = 0;
                void *m_host[nslots] = {};
                cudaEvent_t m_event[nslots] = {};
            };

            // inline, not static: one ring for each thread for the whole library, rather than one for each translation unit
            inline h2d_staging &h2d_staging_ring()
            {
                static thread_local h2d_staging s;
                return s;
            }

            class cuda_transfer
            {
            public:
                using size_type = typename traits<cuda_backend>::size_type;

                // A copy that is complete from the host's point of view on return: the source may be reused and a device to host
                // result is on the host.  A small host to device copy is staged through a pinned slot and is not waited for; any later
                // work on the stream is ordered after it.  With non blocking streams there is no implicit ordering against the other
                // streams, so there it still synchronises.
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    cudaStream_t stream = reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
                    if (type == cudaMemcpyHostToDevice && !cuda_backend::non_blocking_streams())
                    {
                        bool staged = false;
                        CALL_AND_HANDLE(staged = h2d_staging_ring().upload(static_cast<void *>(dest), static_cast<const void *>(src), static_cast<std::size_t>(n) * sizeof(T), stream), "Failed to stage a host to device memory transfer.");
                        if (staged){return;}
                    }
                    CALL_AND_HANDLE(cuda_safe_call(cudaMemcpyAsync(dest, src, n * sizeof(T), type, stream)), "cudaMemcpyAsync call failed.");
                    if (type != cudaMemcpyDeviceToDevice)
                    {
                        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(stream)), "Failed to synchronise stream following host <-> device memory transfer.");
                    }
                }

                // Streamed copy.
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

            // copy between ranges that may overlap.  An overlapping device to device copy is undefined, so it goes through a temporary
            template <typename T>
            static inline void move(const T *const src, size_type n, T *const dest)
            {
                using device_allocator = allocator<T, cuda_backend>;
                if (n == 0 || src == dest){return;}
                if (dest >= src + n || src >= dest + n){CALL_AND_RETHROW(copy(src, n, dest)); return;}
                T *temp = nullptr;
                CALL_AND_HANDLE(temp = device_allocator::allocate(n), "Failed to allocate the temporary of an overlapping device to device move.");
                try
                {
                    copy(src, n, temp);
                    copy(static_cast<const T *>(temp), n, dest);
                }
                catch (...)
                {
                    device_allocator::deallocate(temp);
                    throw;
                }
                CALL_AND_RETHROW(device_allocator::deallocate(temp));
            }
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
