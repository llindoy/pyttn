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

        /*
         * A recycling cache for device allocations made inside a host scope.
         *
         * Node updates that run on the host still create and destroy the same
         * device backed temporaries as a device update does, and each pair
         * costs a cudaMallocFromPoolAsync / cudaFreeAsync (about a microsecond
         * each), a registry insert and erase, and on first host access a mirror
         * malloc and free.  On the multiset Holstein benchmark with every node
         * on the host that is of the order of a hundred thousand pairs per step.
         * None of it buys anything: the block is handed straight back.
         *
         * So inside a host scope a freed block is parked instead of freed and
         * the next allocation of the same size class takes it back.  This is
         * only done inside a host scope, where it is safe to reuse a block
         * immediately: host scope work reaches device memory only through the
         * residency transfers, which synchronise the whole device first, so no
         * kernel can still be reading a parked block by the time its bytes are
         * touched again.  Outside a host scope (a pure device run never enters
         * one) the allocator behaves exactly as it did before.
         *
         * Size classes keep the hit rate high without unbounded waste: a
         * multiple of 256 B up to 64 KB, then three bits of mantissa, so a
         * recycled block is never more than 12.5 % larger than the request.
         * The record's byte count is the class size; it is a capacity, and
         * nothing in the registry needs it to be the exact request.
         */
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

            // The class nbytes is served from, or 0 when the request is too
            // large to cache.
            static inline std::size_t size_class(std::size_t nbytes)
            {
                if (nbytes == 0 || nbytes > max_block){return 0;}
                if (nbytes <= small_limit){return (nbytes + small_step - 1) & ~(small_step - 1);}
                //three bits of mantissa: step = 2^(floor(log2(n)) - 3), itself a
                //multiple of 256 for every n above small_limit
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

            // Take a block of the class cls, or nullptr.  The record is reset
            // to the state a fresh allocation would leave it in.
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

            // Park a block instead of freeing it.  Returns false when the block
            // is not a registered allocation or the caps are already met, in
            // which case the caller frees it the usual way.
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
                // Inside a host scope the recycling cache is consulted first and
                // a miss allocates the rounded class size so that the block can
                // be reused later.  Outside one (every allocation of a pure
                // device run) this is a thread local load and a compare.
                if (residency::current_side() == residency::side::host)
                {
                    const std::size_t cls = allocator_cache::size_class(nbytes);
                    if (cls != 0)
                    {
                        void *cached = nullptr;
                        CALL_AND_HANDLE(cached = allocator_cache::take(cls), "Failed to take a device allocation from the recycling cache.");
                        if (cached != nullptr)
                        {
                            // diagnostic only; a no-op unless PYTTN_CUDA_POISON_ALLOC is set
                            CALL_AND_HANDLE(poison::fill(cached, cls), "Failed to poison a recycled device allocation.");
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
                    // diagnostic only; a no-op unless PYTTN_CUDA_POISON_ALLOC is set
                    CALL_AND_HANDLE(poison::fill(res, nbytes), "Failed to poison a pooled device allocation.");
                    CALL_AND_HANDLE(residency::registry::add(res, nbytes), "Failed to register a pooled device allocation with the residency registry.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                // diagnostic only; a no-op unless PYTTN_CUDA_POISON_ALLOC is set
                CALL_AND_HANDLE(poison::fill(res, nbytes), "Failed to poison a device allocation.");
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

                // Resolve the residency of a copy's terms.  Returns true when
                // the copy has been served entirely through host mirrors and
                // the caller has nothing left to do.
                //
                //   device -> host (unregistered host memory): served from the
                //     mirror whenever the host copy is valid, no side decision
                //     involved; otherwise the source is read on the device.
                //   host -> device: inside a host scope the destination mirror
                //     is written directly; otherwise a device side write.
                //   device -> device: inside a host scope both mirrors are used;
                //     otherwise a device read and a device write.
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
