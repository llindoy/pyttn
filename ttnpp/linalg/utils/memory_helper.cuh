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
            //
            // Residency: every buffer handed out here is registered with
            // residency::registry, which from this point owns the host mirror
            // of the allocation and the record of which side - device, host or
            // both - currently holds its contents.  Registering at the
            // allocator rather than at the tensor is what makes the mirror a
            // property of the ALLOCATION, so that a view, a slice or a copy of
            // a tensor shares one mirror and one notion of validity with it.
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
                    CALL_AND_HANDLE(residency::registry::add(const_cast<void *>(static_cast<const void *>(res)), nbytes), "Failed to register a pooled device allocation with the residency registry.");
                    return res;
                }
#endif
                CALL_AND_HANDLE(cuda_safe_call(cudaMalloc(&res, nbytes)), "Failed to allocate memory buffer.");
                CALL_AND_HANDLE(residency::registry::add(const_cast<void *>(static_cast<const void *>(res)), nbytes), "Failed to register a device allocation with the residency registry.");
                return res;
            }

            static inline void deallocate(T *&v)
            {
                if (v != nullptr)
                {
                    // release the allocation's host mirror before the device
                    // buffer it mirrors goes back to the pool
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

                /*
                 * Bring the residency state of the operands into line with the copy
                 * that is about to be issued, and take the shortcut that the state
                 * sometimes allows.
                 *
                 * Returns true when the copy has already been performed here and the
                 * caller must not issue it again; that happens for a device to host
                 * copy of an allocation whose device bytes are stale, where the
                 * contents the caller asked for are sitting in the allocation's host
                 * mirror and a plain memcpy serves them without touching the device.
                 *
                 * It also happens for a DEVICE TO DEVICE copy whose operands the
                 * registry places on the host - see the device to device branch
                 * below for why that placement has to be honoured rather than
                 * overridden.
                 *
                 * Otherwise the copy goes ahead on the device and this has recorded
                 * its effect: a host to device or device to device copy makes the
                 * destination allocation device-only (paging it in first when the
                 * write lands part way into it), and a device to device copy also
                 * requires the source to be device valid.
                 *
                 * Pointers that belong to no registered allocation - foreign memory
                 * and every host side buffer - are ignored by the registry, so this
                 * is a no-op for them.  So is the whole function while nothing in the
                 * run is host resident, which costs one relaxed atomic load.
                 */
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
                        /*
                         * A host to device copy whose destination is placed on
                         * the HOST is made into the mirror instead.
                         *
                         * The same reasoning as the device to device branch
                         * below: a copy follows the placement rather than
                         * setting it.  Staging to the device and leaving the
                         * allocation device-only makes the next host operation
                         * on it page the bytes straight back - measured as the
                         * whole of the residual transfer traffic of an all-host
                         * step, expmv_base::integrate_step handing its Krylov
                         * coefficient vector to a gemv that then runs on the
                         * host (591 round trips of 192 bytes per sbm chi = 4
                         * step, each with a stream synchronise).
                         *
                         * memmove because src may be the destination
                         * allocation's own host mirror (push_to_device), which
                         * is also why the device path below defers the debug
                         * poisoning of that mirror until the copy has been read
                         * out of it.
                         */
                        if (residency::registry::host_state_count() != 0)
                        {
                            const void *ops[1] = {static_cast<const void *>(dest)};
                            bool all_registered = false;
                            residency::side s = residency::side::device;
                            if (!residency::registry::scoped_choose(ops, 1, s))
                            {
                                CALL_AND_RETHROW(s = residency::registry::choose_n(ops, 1, &all_registered));
                            }
                            else
                            {
                                all_registered = true;
                            }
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
                                // an unresolvable (or too short) mirror leaves
                                // the copy to the device path, always correct
                            }
                        }
                        CALL_AND_RETHROW(residency::registry::acquire_write(dest, nbytes, residency::side::device, false));
                        return false;
                    }
                    if (type == cudaMemcpyDeviceToDevice)
                    {
                        /*
                         * A same backend copy is the one operation in the
                         * library that carries no arithmetic, so where it runs
                         * looks like it cannot matter.  It matters a great
                         * deal.  Issuing it on the device leaves BOTH
                         * allocations device-only, and choose()'s "wherever the
                         * most operand bytes already are" rule then sends every
                         * LATER operation on them to the device as well - even
                         * when a residency policy has asked for the host.  A
                         * placement therefore stops propagating at the first
                         * copy, and the buffers a solver copies between (its
                         * right hand side and its iterate, say) drag its whole
                         * working set back across.  The run then alternates
                         * between the two backends for the same recurrence, so
                         * the effective operator stops being a function of its
                         * argument - which no iterative solver can tolerate
                         * below the resulting floor, however small the per
                         * operation difference is (measured at one ulp).
                         *
                         * So a copy follows the placement instead of setting
                         * it: when both operands resolve to registered
                         * allocations and choose() puts them on the host, the
                         * copy is made between the two host mirrors.  memmove
                         * rather than memcpy because a self assignment reaches
                         * here with dest == src.  Unregistered operands, and
                         * every run with no host state at all, take the device
                         * path below exactly as before.
                         */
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
                            // the read is resolved before the write, exactly as
                            // in the dispatch layer: a write acquired first
                            // could declare the allocation host valid without
                            // its contents ever having been paged in
                            CALL_AND_HANDLE(hsrc = residency::registry::acquire_host_mirror(static_cast<const void *>(src), &src_avail, nullptr, nullptr, nbytes), "Failed to acquire the host mirror of a device to device copy's source.");
                            CALL_AND_HANDLE(hdest = residency::registry::acquire_host_mirror_write(static_cast<const void *>(dest), nbytes, true, &dest_avail), "Failed to acquire the host mirror of a device to device copy's destination.");
                            if (hsrc != nullptr && hdest != nullptr && src_avail >= nbytes && dest_avail >= nbytes)
                            {
                                std::memmove(hdest, hsrc, nbytes);
                                return true;
                            }
                            // a mirror that could not be resolved (or is
                            // shorter than the window) leaves the copy to the
                            // device path, which is always correct
                        }
                        CALL_AND_RETHROW(residency::registry::acquire_read(src, nbytes, residency::side::device));
                        CALL_AND_RETHROW(residency::registry::acquire_write(dest, nbytes, residency::side::device));
                    }
                    return false;
                }

                // Synchronous-semantics copy issued on the current stream rather than the
                // legacy null stream.  A null-stream cudaMemcpy is a device wide fence: it
                // waits for every blocking stream and every blocking stream waits for it,
                // which serialises the per-worker streams of cuda_backend::parallel_for
                // around each tensor assignment.  Issuing on the current stream keeps the
                // ordering the caller actually relies on (the copy is ordered after the
                // work that produced src on this stream) without fencing the others.
                // Device to device copies need no host synchronisation; transfers that
                // touch host memory are followed by a stream synchronise so that, exactly
                // as with cudaMemcpy, the host buffer is safe to read (D2H) or reuse (H2D)
                // as soon as this returns - including when the host buffer is page locked
                // and the driver would otherwise let the copy run on in the background.
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type)
                {
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_operands(src, n, dest, type), "Failed to resolve the residency of a memory transfer's operands.");
                    if (served)
                    {
                        return;
                    }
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
                //
                // NOTE: the residency bookkeeping below can itself have to page an
                // allocation across, and it issues that transfer on the CURRENT
                // stream and synchronises it, not on the stream supplied here.  That
                // is only ever reached when the operand is not already resident on
                // the side this copy needs, which cannot happen while all compute
                // runs on the device; a caller mixing stream ordered copies with host
                // resident operands has to order the two itself.
                template <typename T, typename size_type>
                static inline void copy(const T *const src, size_type n, T *const dest, cudaMemcpyKind type, cudaStream_t stream)
                {
                    bool served = false;
                    CALL_AND_HANDLE(served = acquire_operands(src, n, dest, type), "Failed to resolve the residency of a memory transfer's operands.");
                    if (served)
                    {
                        return;
                    }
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
            /*
             * The fill declares nothing of its own: backend_algebra<cuda_backend>::fill_n
             * chooses a side and acquires dest on THAT side.
             *
             * This used to acquire dest for writing on the device first, which
             * made every fill_zeros() of a host placed buffer a device write
             * immediately undone by a host one.  Two consequences, both
             * measured on the A100: the record was left device-only, so the
             * host fill_n that followed paged the allocation straight back in
             * (13,937 such writes and 11,429 page-ins in one all-host sbm
             * chi = 4 step, 0.28 s of a 0.55 s step); and for a SCRATCH buffer
             * it recorded a device write inside a host scoped node update,
             * which is exactly the cross-side use the scratch contract
             * forbids - the multiset all-host runs failed on it.
             */
            template <typename U>
            static inline void fill(T *dest, size_type n, const U &val)
            {
                backend_algebra<cuda_backend>::fill_n(dest, n, T(val));
            }
        }; // class filler<cuda_backend>
    } // namespace memory
} // namespace linalg

#endif // PYTTN_LINALG_UTILS_MEMORY_HELPER_CUH_//
