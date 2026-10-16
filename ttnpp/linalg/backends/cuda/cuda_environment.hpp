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
        cuda_environment(cuda_environment &&other) noexcept;
        cuda_environment &operator=(cuda_environment &&other) noexcept;
        ~cuda_environment() noexcept;

        /*
         * functions for updating the state of the cuda_environment
         */
        void init(int device_id, int nstreams = 1, bool non_blocking_streams = false);
        void destroy();

        bool is_initialised() const noexcept;
        bool non_blocking_streams() const noexcept;

        void* current_stream() const;
        void* stream(size_type i) const;
        void increment_stream_id();
        void reset_stream_id();
        void set_stream_id(size_type id);
        size_type stream_id() const;
        size_type nstreams() const noexcept;

        // stream synchronisation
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

        //memory pool valid with stream access
        void* memory_pool() const noexcept;
        bool memory_pool_supported() const noexcept;

        // Deallocate some memory from the pool ensuring keep_bytes is remained
        void trim_memory_pool(size_type keep_bytes = 0) const;

        //helper for caching cuTENSOR plans to allow reuse between cutensor calls
        struct plan_cache_stats
        {
            std::size_t hits = 0;
            std::size_t misses = 0;
            std::size_t evictions = 0;
            std::size_t size = 0;
            std::size_t bytes_workspace_limit = 0;
        };

        //default capacity of the plan cache
        static constexpr std::size_t default_plan_cache_capacity = 4096;

        //return a cuTENSOR plan for a given operation - build it if there is no such plan
        void *acquire_plan(int op_kind, int dtype, int compute,
                           const std::vector<std::int64_t> &extA, const std::vector<std::int64_t> &strA, const std::vector<std::int32_t> &modeA,
                           const std::vector<std::int64_t> &extB, const std::vector<std::int64_t> &strB, const std::vector<std::int32_t> &modeB,
                           const std::vector<std::int64_t> &extC, const std::vector<std::int64_t> &strC, const std::vector<std::int32_t> &modeC,
                           std::uint32_t alignA, std::uint32_t alignB, std::uint32_t alignC,
                           std::size_t *workspace_size_out, int unary_a = 0, int unary_b = 0) const;

        // Set the limit of workspace used for constructing cutensor plans
        void set_plan_workspace_limit(std::size_t bytes);
        std::size_t plan_workspace_limit() const;

        //plan cache capacity
        void set_plan_cache_capacity(std::size_t entries);
        std::size_t plan_cache_capacity() const;

        // Destroy every cached plan
        void clear_plans() const;

        plan_cache_stats plan_cache_statistics() const;
        void reset_plan_cache_statistics() const;

        void set_device() const;

        // Bind an environment-owned worker thread to this environment's device.
        // Repeated calls are cheap until the environment is reinitialised.
        void ensure_worker_device() const;

        static int number_of_devices();

        static std::ostream &list_devices(std::ostream &out);
    
    protected:
        struct impl;
        impl* m_impl;
    };

    std::ostream &operator<<(std::ostream &out, const cuda_environment &inst);

} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_CUDA_ENVIRONMENT_HPP_//
