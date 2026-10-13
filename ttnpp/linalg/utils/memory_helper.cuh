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

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

namespace linalg
{
    namespace memory
    {
        inline bool &cuda_device_pool_in_use()
        {
            static bool in_use = false;
            return in_use;
        }

        // A recycling cache for device allocations made inside a host scope.
        class allocator_cache
        {
        public:
            struct cache_stats
            {
                std::size_t parked_bytes = 0;
                std::size_t parked_blocks = 0;
                std::uint64_t hits = 0;
                std::uint64_t misses = 0;
                std::uint64_t parks = 0;
                std::uint64_t evictions = 0;
            };

            //blocks at or below this size are rounded to a multiple of it
            static constexpr std::size_t small_step = 256;
            static constexpr std::size_t small_limit = std::size_t(64) << 10;
            //blocks larger than this are never cached
            static constexpr std::size_t max_block = std::size_t(64) << 20;
            static constexpr std::size_t blocks_per_class = 64;
            static constexpr std::size_t default_limit = std::size_t(256) << 20;

            static inline std::size_t size_class(std::size_t nbytes)
            {
                if (nbytes == 0 || nbytes > max_block){return 0;}
                if (nbytes <= small_limit){return (nbytes + small_step - 1) & ~(small_step - 1);}
                std::size_t e = 0;
                for (std::size_t v = nbytes; v > 1; v >>= 1){++e;}
                const std::size_t step = std::size_t(1) << (e - 3);
                const std::size_t rounded = ((nbytes + step - 1) / step) * step;
                return (rounded > max_block ? 0 : rounded);
            }

            static inline std::size_t limit() { return detail_limit(); }
            static inline void set_limit(std::size_t bytes)
            {
                std::lock_guard<std::mutex> lock(detail_mutex());
                detail_limit() = bytes;
            }

            static inline cache_stats stats()
            {
                std::lock_guard<std::mutex> lock(detail_mutex());
                return detail_stats();
            }

            static inline void *take(std::size_t cls)
            {
                void *res = nullptr;
                {
                    std::lock_guard<std::mutex> lock(detail_mutex());
                    cache_stats &s = detail_stats();
                    auto it = detail_bins().find(cls);
                    if (it == detail_bins().end() || it->second.empty())
                    {
                        ++s.misses;
                        return nullptr;
                    }
                    res = it->second.back();
                    it->second.pop_back();
                    s.parked_bytes -= cls;
                    --s.parked_blocks;
                    ++s.hits;
                }
                CALL_AND_HANDLE(residency::registry::recycle(res, cls), "Failed to recycle a parked device allocation.");
                return res;
            }

            static inline bool park(void *dev)
            {
                std::size_t bytes = 0;
                CALL_AND_HANDLE(bytes = residency::registry::park(dev), "Failed to park a device allocation.");
                if (bytes == 0 || bytes > max_block){return false;}
                std::lock_guard<std::mutex> lock(detail_mutex());
                cache_stats &s = detail_stats();
                std::vector<void *> &bin = detail_bins()[bytes];
                if (bin.size() >= blocks_per_class || s.parked_bytes + bytes > detail_limit())
                {
                    ++s.evictions;
                    return false;
                }
                bin.push_back(dev);
                s.parked_bytes += bytes;
                ++s.parked_blocks;
                ++s.parks;
                return true;
            }

            //free every parked block
            static inline void clear()
            {
                std::vector<void *> blocks;
                {
                    std::lock_guard<std::mutex> lock(detail_mutex());
                    for (auto &bin : detail_bins())
                    {
                        blocks.insert(blocks.end(), bin.second.begin(), bin.second.end());
                        bin.second.clear();
                    }
                    detail_bins().clear();
                    cache_stats &s = detail_stats();
                    s.parked_bytes = 0;
                    s.parked_blocks = 0;
                }
                for (void *p : blocks)
                {
                    CALL_AND_HANDLE(residency::registry::remove(p), "Failed to unregister a parked device allocation from the residency registry.");
                    CALL_AND_HANDLE(free_block(p), "Failed to free a parked device allocation.");
                }
            }

            // The raw device free, matched to the path the block was allocated
            // on (see cuda_device_pool_in_use).
            static inline void free_block(void *p)
            {
                if (p == nullptr){return;}
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                if (cuda_device_pool_in_use())
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaFreeAsync(p, cudaStream_t(0))), "Failed to deallocate memory buffer.");
                    return;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaFree(p)), "Failed to deallocate memory buffer.");
            }

        private:
            static inline std::mutex &detail_mutex()
            {
                static std::mutex m;
                return m;
            }

            static inline std::map<std::size_t, std::vector<void *>> &detail_bins()
            {
                static std::map<std::size_t, std::vector<void *>> b;
                return b;
            }

            static inline cache_stats &detail_stats()
            {
                static cache_stats s;
                return s;
            }

            static inline std::size_t &detail_limit()
            {
                static std::size_t l = default_limit;
                return l;
            }
        };

        template <typename T>
        class allocator<T, cuda_backend>
        {
            using size_type = typename traits<cuda_backend>::size_type;

        public:
            // Device buffer allocation.
            static inline T* allocate(size_type n)
            {
                std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(T);
                if (residency::current_side() == residency::side::host)
                {
                    const std::size_t cls = allocator_cache::size_class(nbytes);
                    if (cls != 0)
                    {
                        void *cached = nullptr;
                        CALL_AND_HANDLE(cached = allocator_cache::take(cls), "Failed to take a device allocation from the recycling cache.");
                        if (cached != nullptr)
                        {
                            return static_cast<T *>(cached);
                        }
                        nbytes = cls;
                    }
                }
                return static_cast<T *>(allocate_raw(nbytes));
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr)
                {
                    if (residency::current_side() == residency::side::host)
                    {
                        bool parked = false;
                        CALL_AND_HANDLE(parked = allocator_cache::park(static_cast<void *>(v)), "Failed to park a device allocation in the recycling cache.");
                        if (parked)
                        {
                            v = nullptr;
                            return;
                        }
                    }
                    CALL_AND_HANDLE(residency::registry::remove(const_cast<void *>(static_cast<const void *>(v))), "Failed to unregister a device allocation from the residency registry.");
                    CALL_AND_HANDLE(allocator_cache::free_block(static_cast<void *>(v)), "Failed to deallocate memory buffer.");
                }
                v = nullptr;
            }

        private:
            static inline void *allocate_raw(std::size_t nbytes)
            {
                void *res = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
                void *pool = cuda_backend::environment().memory_pool();
                if (pool != nullptr)
                {
                    cuda_device_pool_in_use() = true;
                    CALL_AND_HANDLE(cuda_safe_call(cudaMallocFromPoolAsync(&res, nbytes, static_cast<cudaMemPool_t>(pool), cudaStream_t(0))), "Failed to allocate memory buffer from the device memory pool.");
                    CALL_AND_HANDLE(residency::registry::add(res, nbytes), "Failed to register a pooled device allocation with the residency registry.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                CALL_AND_HANDLE(residency::registry::add(res, nbytes), "Failed to register a device allocation with the residency registry.");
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
            class cuda_transfer
            {
            public:
                using size_type = typename traits<cuda_backend>::size_type;

                // Resolve the residency of a copy's terms. 
                template <typename T, typename size_type>
                static inline bool acquire_terms(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    using residency::access;
                    using residency::side;
                    const std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(T);
                    const bool host_scope = (residency::current_side() == side::host);
                    if (type == cudaMemcpyDeviceToHost)
                    {
                        const void *mirror = nullptr;
                        CALL_AND_RETHROW(mirror = residency::registry::host_mirror_if_valid(static_cast<const void *>(src), nbytes));
                        if (mirror != nullptr)
                        {
                            std::memcpy(static_cast<void *>(dest), mirror, nbytes);
                            return true;
                        }
                        if (residency::registry::host_state_count() != 0){CALL_AND_RETHROW(residency::acquire(static_cast<const void *>(src), nbytes, side::device, access::read));}
                        return false;
                    }
                    if (type == cudaMemcpyHostToDevice)
                    {
                        if (host_scope)
                        {
                            void *hdest = nullptr;
                            CALL_AND_HANDLE(hdest = residency::acquire(static_cast<const void *>(dest), nbytes, side::host, access::write), "Failed to acquire the host mirror of a host to device copy's destination.");
                            if (hdest != nullptr)
                            {
                                std::memmove(hdest, static_cast<const void *>(src), nbytes);
                                return true;
                            }
                        }
                        if (residency::registry::host_state_count() != 0){CALL_AND_RETHROW(residency::acquire(static_cast<const void *>(dest), nbytes, side::device, access::write));}
                        return false;
                    }
                    if (type == cudaMemcpyDeviceToDevice)
                    {
                        if (host_scope)
                        {
                            void *hsrc = nullptr;
                            void *hdest = nullptr;
                            CALL_AND_HANDLE(hsrc = residency::acquire(static_cast<const void *>(src), nbytes, side::host, access::read), "Failed to acquire the host mirror of a device to device copy's source.");
                            if (hsrc != nullptr)
                            {
                                CALL_AND_HANDLE(hdest = residency::acquire(static_cast<const void *>(dest), nbytes, side::host, access::write), "Failed to acquire the host mirror of a device to device copy's destination.");
                            }
                            if (hsrc != nullptr && hdest != nullptr)
                            {
                                std::memmove(hdest, hsrc, nbytes);
                                return true;
                            }
                        }
                        if (residency::registry::host_state_count() != 0)
                        {
                            CALL_AND_RETHROW(residency::acquire(static_cast<const void *>(src), nbytes, side::device, access::read));
                            CALL_AND_RETHROW(residency::acquire(static_cast<const void *>(dest), nbytes, side::device, access::write));
                        }
                    }
                    return false;
                }

                //synchronous copy
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_terms(src, n, dest, type), "Failed to resolve the residency of a memory transfer's terms.");
                    if (served){return;}
                    cudaStream_t stream = reinterpret_cast<cudaStream_t>(const_cast<void *>(cuda_backend::environment().current_stream()));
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
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_terms(src, n, dest, type), "Failed to resolve the residency of a memory transfer's terms.");
                    if (served){return;}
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
