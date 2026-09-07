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
#include <cstddef>
#include <cstdint>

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

        //////////////////////////////////////////////////////////////////////
        //                      cuTENSOR plan cache                         //
        //////////////////////////////////////////////////////////////////////
        // Every cuTENSOR operation needs a plan, and building one means
        // creating (and eventually destroying) a tensor descriptor per operand,
        // an operation descriptor, a plan preference and the plan itself.  None
        // of those objects depend on the data pointers, only on the shape of
        // the problem, so they are cached here - in the one object that already
        // owns the cutensor handle and its lifetime - and reused.
        //
        // The cache is keyed on everything cuTENSOR needs in order to build the
        // plan: the operation kind, the scalar and compute types, the extents,
        // strides and mode labels of each operand, each operand's alignment,
        // and the workspace limit the plan was built under.  Pointers are
        // deliberately not part of it (a plan does not capture them), but
        // pointer ALIGNMENT is, because a descriptor declares it and offset
        // pointers (buffer() + r * msize, as the mean field code passes) are not
        // 256 byte aligned.
        //
        // The API is deliberately POD only: this header is pulled into CPU only
        // translation units through dense.hpp, so no cutensor type may appear in
        // it.  Everything cutensor typed lives in the pimpl (cuda_environment.cu).
        struct plan_cache_stats
        {
            std::size_t hits = 0;
            std::size_t misses = 0;
            std::size_t evictions = 0;
            std::size_t size = 0;
            std::size_t bytes_workspace_limit = 0;
        };

        //: LRU capacity used unless set_plan_cache_capacity says otherwise.  The
        //: number of DISTINCT shapes a run sees is small (a handful per node
        //: geometry), so this is only a backstop against a pathological run.
        static constexpr std::size_t default_plan_cache_capacity = 4096;

        /**
         * @brief Return a cuTENSOR plan for the described operation, building it on a miss.
         *
         * The returned plan is owned by the cache, not by the caller; it stays valid
         * until it is evicted or clear_plans() is called.  Thread safe.
         *
         * @param op_kind 0 for a permutation (no C operand: pass empty C vectors and
         *     alignC == 0), 1 for a contraction (D = alpha op(A) op(B) + beta C, with C
         *     and D sharing a descriptor and a mode list).
         * @param dtype Scalar type id (see cutensor_wrapper.cuh's cutensor_type<T>::type_id()).
         * @param compute Compute type id (cutensor_type<T>::compute_id()).
         * @param workspace_size_out If non null, receives the plan's required workspace
         *     in bytes (0 for every permutation plan).
         * @param unary_a The elementwise operator applied to operand A on the way in:
         *     0 for the identity, 1 for complex conjugation.  Contractions only - a
         *     permutation is always built with the identity.
         * @param unary_b The same for operand B.
         * @return The cutensorPlan_t for the operation, as an opaque pointer.
         */
        void *acquire_plan(int op_kind, int dtype, int compute,
                           const std::vector<std::int64_t> &extA, const std::vector<std::int64_t> &strA, const std::vector<std::int32_t> &modeA,
                           const std::vector<std::int64_t> &extB, const std::vector<std::int64_t> &strB, const std::vector<std::int32_t> &modeB,
                           const std::vector<std::int64_t> &extC, const std::vector<std::int64_t> &strC, const std::vector<std::int32_t> &modeC,
                           std::uint32_t alignA, std::uint32_t alignB, std::uint32_t alignC,
                           std::size_t *workspace_size_out, int unary_a = 0, int unary_b = 0) const;

        // The workspaceSizeLimit every subsequently built plan is created with.
        // The default, 0, reproduces the historical behaviour exactly (the
        // permutation path hard coded 0), so changing nothing changes no
        // arithmetic.  It is part of the cache key, so raising it does not hand
        // back plans built under the old limit.
        //
        // NOTE that the limit is not the same thing as the requirement.  A plan
        // built under a limit of zero may still report a non zero
        // CUTENSOR_PLAN_REQUIRED_WORKSPACE (measured: a fully contracted pair of
        // rank 2 operands asks for 128 KiB), and the caller has to supply it.
        // acquire_plan therefore reports the requirement through
        // workspace_size_out and the contraction path honours THAT, not this.
        // A contraction whose plan cannot be built under the configured limit at
        // all is rebuilt under cuTENSOR's own CUTENSOR_WORKSPACE_MIN estimate,
        // which is the smallest limit under which a plan is guaranteed to exist;
        // that fallback is a pure function of the operation descriptor, so the
        // cached plan is still fully determined by the key.
        void set_plan_workspace_limit(std::size_t bytes);
        std::size_t plan_workspace_limit() const;

        // LRU capacity, in entries.  Clamped to at least 1.
        void set_plan_cache_capacity(std::size_t entries);
        std::size_t plan_cache_capacity() const;

        // Destroy every cached plan and everything it owns.  Called from
        // destroy() BEFORE the cutensor handle itself is destroyed.
        void clear_plans() const;

        plan_cache_stats plan_cache_statistics() const;
        void reset_plan_cache_statistics() const;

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
