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

#ifndef PYTTN_LINALG_BACKENDS_CUDA_ENVIRONMENT_HPP_
#define PYTTN_LINALG_BACKENDS_CUDA_ENVIRONMENT_HPP_

#include <iostream>
#include <vector>
#include <tuple>
#include <utility>
#include <array>

namespace linalg
{
    class cuda_backend;

    // class wrapping the cuda environment.  This allows for easy setup of devices and allocation of global workspace variables
    // that are required for performing linear algebra operations.
    class cuda_environment
    {
    public:
        using size_type = std::size_t;
        using index_type = int32_t;
        // this is a friend of the cuda_backend type
        friend class cuda_backend;

        friend std::ostream &operator<<(std::ostream &out, const cuda_environment &s);

    public:
        cuda_environment() ;
        cuda_environment(int device_id, int nstreams, bool non_blocking_streams = false) ;
        cuda_environment(cuda_environment &&other);
        ~cuda_environment();

        cuda_environment &operator=(cuda_environment &&other) noexcept;

        /*
         * functions for updating the state of the cuda_environment
         *
         * non_blocking_streams selects how the streams held by the environment
         * are created.
         *
         *  false (the default, and the historical behaviour): stream index 0 is
         *      the legacy default (null) stream and indices 1..N-1 are ordinary
         *      blocking streams created with cudaStreamCreate.  Blocking streams
         *      implicitly synchronise against the legacy default stream, which
         *      is what makes the library's many bare cudaMemcpy / cub reduction
         *      calls (all of which run on the null stream) correctly ordered
         *      against kernels launched on an environment stream.  It also means
         *      that round robin dispatch across these streams cannot actually
         *      overlap.
         *
         *  true: every stream, index 0 included, is created with
         *      cudaStreamCreateWithFlags(cudaStreamNonBlocking), so none of them
         *      implicitly synchronises with the legacy default stream and work
         *      issued to different streams can genuinely overlap.  This is
         *      opt in because it removes the implicit ordering that the bare
         *      null stream cudaMemcpy calls elsewhere in the backend currently
         *      rely on; those call sites must be made stream aware before this
         *      can become the default.
         *
         * The flag may also be forced on, without changing any call site, by
         * setting the environment variable PYTTN_CUDA_NON_BLOCKING_STREAMS to a
         * value other than 0/n/N/f/F/empty.
         */
        void init(int device_id, int nstreams = 1, bool non_blocking_streams = false);
        void destroy();

        bool is_initialised() const;
        bool non_blocking_streams() const;

        void* current_stream() const;
        void* stream(size_type i) const;
        void increment_stream_id();
        void reset_stream_id();
        void set_stream_id(size_type id);
        size_type stream_id() const;
        size_type nstreams() const;

        // stream scoped synchronisation.  Every synchronisation point in the
        // backend was previously a whole device barrier (cudaDeviceSynchronize);
        // these wait only on the stream(s) the environment owns.
        void stream_synchronise() const;
        void stream_synchronise(size_type i) const;
        void synchronise_all_streams() const;

        // accessors device specific properties required for determining kernel execution parameters
        size_type total_global_memory() const;
        size_type shared_mem_per_block() const;
        int warpsize() const;
        int maximum_threads_per_block() const;
        std::array<int, 3> maximum_dimensions_threads_per_block() const;

        const void* cublas_handle() const;
        const void* cusolver_dn_handle() const;
        const void* cusparse_handle() const;
        const void* cutensor_handle() const;

        // Stream-ordered device memory pool (the cudaMallocAsync backend, CUDA
        // 11.2+).  The pool is created in init() for this environment's device
        // and released in destroy(); the device allocator
        // (memory::allocator<T, cuda_backend>) serves every device tensor
        // buffer from it so that freed buffers are recycled within the pool
        // instead of triggering a cudaMalloc / cudaFree syscall on every
        // evaluation pass.
        //
        // memory_pool() returns the pool as an opaque handle (it is really a
        // cudaMemPool_t) or nullptr when the device / driver does not support
        // stream ordered allocation, in which case callers fall back to plain
        // cudaMalloc / cudaFree.  It is declared as void* precisely so that this
        // header - which is pulled into CPU-only translation units via
        // dense.hpp - never has to see a CUDA runtime type.
        void* memory_pool() const;
        bool memory_pool_supported() const;

        // Return retained (cached) device memory held by the pool back to the
        // operating system, keeping at least keep_bytes reserved.  This is a
        // no-op when pooling is unsupported.  The device is synchronised first
        // so that no stream-ordered free is still in flight against the pool.
        // Use it at natural boundaries after a large transient allocation so
        // that the pool does not permanently retain an unusually large peak.
        void trim_memory_pool(size_type keep_bytes = 0) const;

        void set_device() const;

        // accessors for general properties of the cuda install that do not require a cuda_environment instance
        static int number_of_devices();

        static std::ostream &list_devices(std::ostream &out);
    
    protected:
        struct impl;
        impl* m_impl;
    };

    std::ostream &operator<<(std::ostream &out, const cuda_environment &inst);

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_ENVIRONMENT_HPP_//
