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

    #include <linalg/backends/cuda/cuda_environment.hpp>
    #include <linalg/backends/cuda/cuda_utils.cuh>

    #include <linalg/backends/cuda/cublas_wrapper.cuh>
    #include <linalg/backends/cuda/cusolver_wrapper.cuh>
    #include <linalg/backends/cuda/cusparse_wrapper.cuh>
    #include <linalg/backends/cuda/cutensor_wrapper.cuh>

    #include <common/exception_handling.hpp>

    #include <vector>
    #include <tuple>
    #include <utility>
    #include <iostream>
    #include <cstdlib>
    #include <cstdint>
    #include <atomic>
    #include <cstddef>
    #include <deque>
    #include <list>
    #include <mutex>
    #include <unordered_map>

    #include <cuda_runtime.h>



    std::ostream &operator<<(std::ostream &out, const cudaDeviceProp &prop)
    {
        out << "\tDevice Name: " << prop.name << std::endl;
        out << "\tCompute Capability: " << prop.major << "." << prop.minor << std::endl;
        out << "\tCompute Mode: " << (prop.computeMode == cudaComputeModeDefault ? "Multithreaded" : (prop.computeMode == cudaComputeModeExclusive ? "Singlethreaded" : "No")) << " Device Access" << std::endl;
        out << "\tConcurrent Kernel Execution: " << (prop.concurrentKernels == 1 ? "True" : "False") << std::endl
            << std::endl;
        out << "\tClock Speed (GHz): " << prop.clockRate / 1.0e6 << std::endl
            << std::endl;
        out << "\tMemory Clock Speed (GHz): " << prop.memoryClockRate / 1.0e6 << std::endl;
        out << "\tTotal Global Memory (GB): " << prop.totalGlobalMem / (1.0e9) << std::endl;
        out << "\tMemory Bus Width (bits): " << prop.memoryBusWidth << std::endl;
        out << "\tPeak Memory Bandwidth (GB/s): " << 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6 << std::endl
            << std::endl;
        out << "\tWarp Size: " << prop.warpSize << std::endl;
        out << "\tMaximum threads Per Block: " << prop.maxThreadsPerBlock << std::endl;
        out << "\tMaximum thread Dimensions: (" << prop.maxThreadsDim[0] << ", " << prop.maxThreadsDim[1] << ", " << prop.maxThreadsDim[2] << ")" << std::endl;
        out << "\tMaximum Grid Size: (" << prop.maxGridSize[0] << ", " << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << ")" << std::endl;
        return out;
    }

    namespace linalg
    {

        struct cuda_environment::impl
        {
            struct stream_resources
            {
                cudaStream_t stream = nullptr;
                cusparseHandle_t cusparse_handle = nullptr;
                cublasHandle_t cublas_handle = nullptr;
                cusolverDnHandle_t cusolver_dn_handle = nullptr;
            };

            // the cuda device properties
            int device_id = -1;
            bool initialised = false;
            std::uint64_t generation = 0;

            cudaDeviceProp prop{};

            // When blocking the code defaults uses the default stream 0
            std::vector<stream_resources> streams;
            bool non_blocking = false;
            cutensorHandle_t cutensor_handle = nullptr;

            // memory pool accessible by streams
    #if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
            cudaMemPool_t mempool = nullptr;
    #endif
            bool mempool_supported = false;

            //cutensor storage and plan cache

            //key for storing for accessing plan properties in cache.
            struct plan_key
            {
                int op_kind = 0;
                int dtype = 0;
                int compute = 0;
                std::vector<std::int64_t> extA, strA;
                std::vector<std::int32_t> modeA;
                std::vector<std::int64_t> extB, strB;
                std::vector<std::int32_t> modeB;
                std::vector<std::int64_t> extC, strC;
                std::vector<std::int32_t> modeC;
                std::uint32_t alignA = 0, alignB = 0, alignC = 0;
                int unary_a = 0, unary_b = 0;
                std::size_t workspace_limit = 0;

                bool operator==(const plan_key &o) const
                {
                    return op_kind == o.op_kind && dtype == o.dtype && compute == o.compute &&
                        alignA == o.alignA && alignB == o.alignB && alignC == o.alignC &&
                        unary_a == o.unary_a && unary_b == o.unary_b &&
                        workspace_limit == o.workspace_limit &&
                        extA == o.extA && strA == o.strA && modeA == o.modeA &&
                        extB == o.extB && strB == o.strB && modeB == o.modeB &&
                        extC == o.extC && strC == o.strC && modeC == o.modeC;
                }
            };

            //hash for plan keys
            struct plan_key_hash
            {
                static void mix(std::size_t &h, std::size_t v)
                {
                    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                }
                template <typename U>
                static void mix_vector(std::size_t &h, const std::vector<U> &v)
                {
                    mix(h, v.size());
                    for (const auto &x : v)
                    {
                        mix(h, static_cast<std::size_t>(x));
                    }
                }
                std::size_t operator()(const plan_key &k) const
                {
                    std::size_t h = 0xcbf29ce484222325ULL;
                    mix(h, static_cast<std::size_t>(k.op_kind));
                    mix(h, static_cast<std::size_t>(k.dtype));
                    mix(h, static_cast<std::size_t>(k.compute));
                    mix_vector(h, k.extA);
                    mix_vector(h, k.strA);
                    mix_vector(h, k.modeA);
                    mix_vector(h, k.extB);
                    mix_vector(h, k.strB);
                    mix_vector(h, k.modeB);
                    mix_vector(h, k.extC);
                    mix_vector(h, k.strC);
                    mix_vector(h, k.modeC);
                    mix(h, static_cast<std::size_t>(k.alignA));
                    mix(h, static_cast<std::size_t>(k.alignB));
                    mix(h, static_cast<std::size_t>(k.alignC));
                    mix(h, static_cast<std::size_t>(k.unary_a));
                    mix(h, static_cast<std::size_t>(k.unary_b));
                    mix(h, k.workspace_limit);
                    return h;
                }
            };

            // A single plan in the plan cache
            struct plan_entry
            {
                cutensorTensorDescriptor_t descA = nullptr;
                cutensorTensorDescriptor_t descB = nullptr;
                cutensorTensorDescriptor_t descC = nullptr;
                cutensorOperationDescriptor_t op = nullptr;
                cutensorPlanPreference_t pref = nullptr;
                cutensorPlan_t plan = nullptr;
                std::size_t workspace_size = 0;
                std::list<plan_key>::iterator lru{};
            };

            static plan_entry take_plan_entry(plan_entry &source)
            {
                plan_entry result;

                result.descA = std::exchange(source.descA, nullptr);
                result.descB = std::exchange(source.descB, nullptr);
                result.descC = std::exchange(source.descC, nullptr);
                result.op = std::exchange(source.op, nullptr);
                result.pref = std::exchange(source.pref, nullptr);
                result.plan = std::exchange(source.plan, nullptr);
                result.workspace_size = source.workspace_size;
                result.lru = source.lru;

                return result;
            }

            static void destroy_plan_entry(plan_entry &e)
            {
                if (e.plan != nullptr) { cutensorDestroyPlan(e.plan); e.plan = nullptr; }
                if (e.pref != nullptr) { cutensorDestroyPlanPreference(e.pref); e.pref = nullptr; }
                if (e.op != nullptr) { cutensorDestroyOperationDescriptor(e.op); e.op = nullptr; }
                if (e.descC != nullptr) { cutensorDestroyTensorDescriptor(e.descC); e.descC = nullptr; }
                if (e.descB != nullptr) { cutensorDestroyTensorDescriptor(e.descB); e.descB = nullptr; }
                if (e.descA != nullptr) { cutensorDestroyTensorDescriptor(e.descA); e.descA = nullptr; }
            }

            std::mutex plan_mutex;
            std::unordered_map<plan_key, plan_entry, plan_key_hash> plans;
            std::list<plan_key> plan_lru;   //list of plans
            std::deque<plan_entry> plan_retired;
            static constexpr std::size_t plan_retire_depth = 256;

            std::size_t plan_capacity = cuda_environment::default_plan_cache_capacity;
            std::size_t plan_ws_limit = 0;
            std::size_t plan_hits = 0;
            std::size_t plan_misses = 0;
            std::size_t plan_evictions = 0;

            //remove entry from plan cache
            void retire_plan_entry(plan_entry &entry)
            {
                plan_retired.push_back(take_plan_entry(entry));

                while (plan_retired.size() > plan_retire_depth)
                {
                    destroy_plan_entry(plan_retired.front());
                    plan_retired.pop_front();
                }
            }

            // Destroy everything plan cache owns
            void clear_plan_cache()
            {
                for (auto &kv : plans){destroy_plan_entry(kv.second);}
                plans.clear();
                plan_lru.clear();
                for (auto &e : plan_retired){destroy_plan_entry(e);}
                plan_retired.clear();
            }

            static thread_local size_t t_current_stream;

            impl() = default;

            size_t nstreams() const { return streams.size(); }

            stream_resources &current()
            {
                ASSERT(initialised, "Cannot access the current CUDA stream because the environment has not been initialised.");
                ASSERT(!streams.empty(), "The initialised CUDA environment does not own any streams.");
                return streams[t_current_stream % streams.size()];
            }

            const stream_resources &current() const
            {
                ASSERT(initialised,"Cannot access the current CUDA stream because the environment has not been initialised.");
                ASSERT(!streams.empty(),"The initialised CUDA environment does not own any streams.");
                return streams[t_current_stream % streams.size()];
            }
        };

        thread_local size_t cuda_environment::impl::t_current_stream = 0;

    namespace
    {
        std::uint64_t next_environment_generation()
        {
            static std::atomic<std::uint64_t> generation{0};
            return generation.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        thread_local std::uint64_t worker_device_generation = 0;
    } // namespace

    /*
    *  Constructor implementaiton
    */
    cuda_environment::cuda_environment()  : m_impl(new impl())
    {
        try{init(0, 1);}
        catch (...)
        {
            delete m_impl;
            m_impl = nullptr;
            throw;
        }        
    }

    cuda_environment::cuda_environment(int device_id, int nstreams, bool non_blocking_streams) : m_impl(new impl())
    {
        try{CALL_AND_HANDLE(init(device_id, nstreams, non_blocking_streams), "Failed to construct cuda_environment object.  Error when initialising the device properties.");}
        catch (...)
        {
            delete m_impl;
            m_impl = nullptr;
            throw;
        }
    }
    
    cuda_environment::cuda_environment(cuda_environment &&other) noexcept : m_impl(other.m_impl) 
    {
        other.m_impl = nullptr;
    }
    cuda_environment &cuda_environment::operator=(cuda_environment &&other) noexcept
    {
        if (this != &other)
        {
            cuda_environment temp(std::move(other));
            std::swap(m_impl, temp.m_impl);
        }
        return *this;
    }
    cuda_environment::~cuda_environment() noexcept
    {
        if (m_impl == nullptr){return;}

        try{destroy();}
        catch (const std::exception &error){logging::error(error.what());}
        catch (...){logging::error("Unknown error while destroying the CUDA environment.");}

        delete m_impl;
        m_impl = nullptr;
    }

    // functions for updating the state of the cuda_environment
    void cuda_environment::init(int device_id, int nstreams, bool non_blocking_streams)
    {
        // ASSERT(!m_initialised, "Failed to initialise cuda_environment object.  Cannot initialise an already initialised object.");
        destroy();

        try
        {
            int nDevices;
            CALL_AND_HANDLE(cuda_safe_call(cudaGetDeviceCount(&nDevices)), "Failed to query the number of available CUDA devices.");
            ASSERT(device_id >=0 && device_id < nDevices, "Failed to initialise cuda_environment object.  The requested device id does not exist.");

            // initialise the device object
            CALL_AND_HANDLE(cuda_safe_call(cudaGetDeviceProperties(&m_impl->prop, device_id)), "Failed to initialise cuda_environment object.  Error when accessing device properties.");
            CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(device_id)), "Failed to initialise the cuda_environment object.  Error when calling cudaSetDevice.");
            m_impl->device_id = device_id;

            // Create the memory pool if it is supported
            m_impl->mempool_supported = false;
    #if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
            m_impl->mempool = nullptr;
            {
                int pools_supported = 0;
                cudaError_t attr_err = cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device_id);

                cudaGetLastError();
                if (attr_err == cudaSuccess && pools_supported != 0)
                {
                    cudaMemPoolProps props = {};
                    props.allocType = cudaMemAllocationTypePinned;
                    props.handleTypes = cudaMemHandleTypeNone;
                    props.location.type = cudaMemLocationTypeDevice;
                    props.location.id = device_id;
                    if (cudaMemPoolCreate(&m_impl->mempool, &props) == cudaSuccess)
                    {
                        std::uint64_t threshold = UINT64_MAX;
                        cudaMemPoolSetAttribute(m_impl->mempool, cudaMemPoolAttrReleaseThreshold, &threshold);
                        m_impl->mempool_supported = true;
                    }
                    else
                    {
                        m_impl->mempool = nullptr;
                        cudaGetLastError();
                    }
                }
            }
    #endif

            // set up the resources of each stream
            if (nstreams < 1){nstreams = 1;}
            m_impl->non_blocking = non_blocking_streams;
            m_impl->streams.assign(static_cast<size_t>(nstreams), impl::stream_resources());
            impl::t_current_stream = 0;

            for (size_t i = 0; i < m_impl->streams.size(); ++i)
            {
                auto &res = m_impl->streams[i];
                if (m_impl->non_blocking)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaStreamCreateWithFlags(&res.stream, cudaStreamNonBlocking)), "Failed to initialise cuda_environment object.  Error when creating a non blocking cuda stream.");
                }
                else if (i == 0)
                {
                    res.stream = 0;
                }
                else
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaStreamCreate(&res.stream)), "Failed to initialise cuda_environment object.  Error when creating a cuda stream.");
                }

                CALL_AND_HANDLE(cublas_safe_call(cublasCreate(&res.cublas_handle)), "Failed to initialise cuda_environment object.  Error when setting up cublas_handle object.");
                CALL_AND_HANDLE(cublas_safe_call(cublasSetStream(res.cublas_handle, res.stream)), "Failed to initialise cuda_environment object.  Error when binding cublas_handle to its stream.");

                CALL_AND_HANDLE(cusparse_safe_call(cusparseCreate(&res.cusparse_handle)), "Failed to initialise cuda_environment object.  Error when setting up the cusparse_handle object.");
                CALL_AND_HANDLE(cusparse_safe_call(cusparseSetStream(res.cusparse_handle, res.stream)), "Failed to initialise cuda_environment object.  Error when binding cusparse_handle to its stream.");

                CALL_AND_HANDLE(cusolver_safe_call(cusolverDnCreate(&res.cusolver_dn_handle)), "Failed to initialise cuda_environment object.  Error when setting up cusolver_dn_handle object.");
                CALL_AND_HANDLE(cusolver_safe_call(cusolverDnSetStream(res.cusolver_dn_handle, res.stream)), "Failed to initialise cuda_environment object.  Error when binding cusolver_dn_handle to its stream.");
            }

            // cutensor takes its stream as an explicit per-call argument
            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreate(&m_impl->cutensor_handle)), "Failed to initialise cuda_environment object.  Error when setting up cutensor_handle object.");
            m_impl->generation = next_environment_generation();
            worker_device_generation = m_impl->generation;
            m_impl->initialised = true;
        }
        catch (...)
        {
            const std::exception_ptr original = std::current_exception();

            try{destroy();}
            catch (const std::exception &cleanup_error){logging::error(cleanup_error.what());}
            catch (...){logging::error("Unknown error while rolling back CUDA environment initialisation.");}

            std::rethrow_exception(original);
        }
    }

        void cuda_environment::destroy()
        {
            if (m_impl == nullptr){return;}
            bool device_selected = false;
            if (m_impl->device_id >= 0)
            {
                CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(m_impl->device_id)), "Failed to select the CUDA device during environment teardown.");
                device_selected = true;
            }

            bool owns_cuda_resources = !m_impl->streams.empty() || m_impl->cutensor_handle != nullptr || !m_impl->plans.empty() || !m_impl->plan_retired.empty();
    #if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
            owns_cuda_resources = owns_cuda_resources || m_impl->mempool != nullptr;
    #endif
            if(device_selected && owns_cuda_resources)
            {
                CALL_AND_HANDLE(cuda_safe_call(cudaDeviceSynchronize()) ,"Failed to synchronize the CUDA device during environment teardown.");
            }

            // Delete all of the plans then get rid of cutensor
            CALL_AND_HANDLE(clear_plans(), "Failed to destroy cuda_environment object.  Error when clearing the cutensor plan cache.");
            if(m_impl->cutensor_handle != nullptr)
            {
                CALL_AND_HANDLE(cutensor_safe_call(cutensorDestroy(m_impl->cutensor_handle)), "Failed to initialise cuda_environment object.  Error when destroying cutensor_handle object.");
                m_impl->cutensor_handle = nullptr;
            }

            for (auto& stream : m_impl->streams)
            {
                if(stream.cublas_handle != nullptr)
                {
                    CALL_AND_HANDLE(cublas_safe_call(cublasDestroy(stream.cublas_handle)), "Failed to destroy cuda_environment object.  Error when destroying cublas_handle object.");
                    stream.cublas_handle = nullptr;
                }
                if(stream.cusolver_dn_handle != nullptr)
                {
                    CALL_AND_HANDLE(cusolver_safe_call(cusolverDnDestroy(stream.cusolver_dn_handle)), "Failed to destroy cuda_environment object.  Error when destroying cusolver_dn_handle object.");
                    stream.cusolver_dn_handle = nullptr;
                }
                if(stream.cusparse_handle != nullptr)
                {
                    CALL_AND_HANDLE(cusparse_safe_call(cusparseDestroy(stream.cusparse_handle)), "Failed to destroy cuda_environment object.  Error when destroying cusparse_handle object.");
                    stream.cusparse_handle = nullptr;
                }
                if(stream.stream != nullptr)
                {
                    CALL_AND_HANDLE(cuda_safe_call(cudaStreamDestroy(stream.stream)), "Failed to destroy cuda_environment object.  Error when destroying stream objects.");
                    stream.stream = nullptr;
                }
            }
            m_impl->streams.clear();
            
            // Delete the memory pool
        #if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
            if (m_impl->mempool != nullptr)
            {
                CALL_AND_HANDLE(cuda_safe_call(cudaMemPoolDestroy(m_impl->mempool)), "Failed to destroy cuda_environment object.  Error when destroying the device memory pool.");
            }
            m_impl->mempool = nullptr;
        #endif
            m_impl->mempool_supported = false;
            m_impl->non_blocking = false;
            m_impl->initialised = false;
            m_impl->device_id = -1;
            m_impl->prop = cudaDeviceProp{};
            impl::t_current_stream = 0;
        }

    /*
    *  Accessor and helper functions
    */
    bool cuda_environment::is_initialised() const noexcept{ return m_impl != nullptr && m_impl->initialised; }
    bool cuda_environment::non_blocking_streams() const noexcept { return m_impl != nullptr && m_impl->non_blocking; }
    void* cuda_environment::current_stream() const 
    { 
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access a cuda_environment stream.  The cuda_environment has not been initialised.");
        return m_impl->current().stream; 
    }

    void* cuda_environment::stream(size_type i) const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access a cuda_environment stream.  The cuda_environment has not been initialised.");
        ASSERT(i < m_impl->streams.size(), "Failed to access a cuda_environment stream.  The requested stream id is out of range.");
        return m_impl->streams[i].stream;
    }

    void cuda_environment::stream_synchronise() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to synchronise the cuda_environment's current stream.  The cuda_environment has not been initialised.");
        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->current().stream)), "Failed to synchronise the cuda_environment's current stream.");
    }

    void cuda_environment::stream_synchronise(size_type i) const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to synchronise a cuda_environment stream.  The cuda_environment has not been initialised.");
        ASSERT(i < m_impl->streams.size(), "Failed to synchronise a cuda_environment stream.  The requested stream id is out of range.");
        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->streams[i].stream)), "Failed to synchronise a cuda_environment stream.");
    }

    void cuda_environment::synchronise_all_streams() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised && !m_impl->streams.empty(), "Failed to synchronise the cuda_environment's streams.  The cuda_environment has not been initialised.");
        for (size_t i = 0; i < m_impl->streams.size(); ++i)
        {
            CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->streams[i].stream)), "Failed to synchronise the cuda_environment's streams.");
        }
    }

    void cuda_environment::increment_stream_id()
    {
        ASSERT(m_impl != nullptr && m_impl->initialised && !m_impl->streams.empty(), "Failed to increment the cuda_environment's current stream.  The cuda_environment has not been initialised.");
        size_t next = impl::t_current_stream + 1;
        impl::t_current_stream = (next == m_impl->streams.size()) ? 0 : next;
    }

    void cuda_environment::reset_stream_id() { impl::t_current_stream = 0; }

    void cuda_environment::set_stream_id(size_type id)
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to set the cuda_environment's current stream.  The cuda_environment has not been initialised.");
        ASSERT(id < m_impl->streams.size(), "Failed to set the cuda_environment's current stream.  The requested stream id is out of range.");
        impl::t_current_stream = id;
    }

    cuda_environment::size_type cuda_environment::stream_id() const 
    {
        ASSERT( m_impl != nullptr && m_impl->initialised && !m_impl->streams.empty(), "Failed to access the current CUDA stream ID. The CUDA environment has not been initialised.");
        return impl::t_current_stream % m_impl->streams.size(); 
    }
    cuda_environment::size_type cuda_environment::nstreams() const noexcept { return m_impl == nullptr ? size_type(0) : static_cast<size_type>(m_impl->streams.size()); }

    // accessors device specific properties required for determining kernel execution parameters
    size_t cuda_environment::total_global_memory() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's amount of global memory.  The cuda_environment has not been initialised.");
        return m_impl->prop.totalGlobalMem;
    }
    size_t cuda_environment::shared_mem_per_block() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's amount of shared mem per block.  The cuda_environment has not been initialised.");
        return m_impl->prop.sharedMemPerBlock;
    }
    int cuda_environment::warpsize() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's warp size.  The cuda_environment has not been initialised.");
        return m_impl->prop.warpSize;
    }
    int cuda_environment::maximum_threads_per_block() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's maximum threads per block.  The cuda_environment has not been initialised.");
        return m_impl->prop.maxThreadsPerBlock;
    }
    std::array<int, 3> cuda_environment::maximum_dimensions_threads_per_block() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's maximum thread dimension.  The cuda_environment has not been initialised.");
        return std::array<int, 3>{{m_impl->prop.maxThreadsDim[0], m_impl->prop.maxThreadsDim[1], m_impl->prop.maxThreadsDim[2]}};
    }

    const void* cuda_environment::cublas_handle() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's cublas handle.  The cuda_environment has not been initialised.");
        return m_impl->current().cublas_handle;
    }

    const void* cuda_environment::cusolver_dn_handle() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to access the cuda_environment object's cusolver dense handle.  The cuda_environment has not been initialised.");
        return m_impl->current().cusolver_dn_handle;
    }

    const void* cuda_environment::cusparse_handle() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to acces the cuda_environment object's cusparse handle.  The cuda_environment has not been initialised.");
        return m_impl->current().cusparse_handle;
    }

    const void* cuda_environment::cutensor_handle() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to acces the cuda_environment object's cutensor handle.  The cuda_environment has not been initialised.");
        return m_impl->cutensor_handle;
    }

    void* cuda_environment::memory_pool() const noexcept
    {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        if (memory_pool_supported())
        {
            return static_cast<void *>(m_impl->mempool);
        }
#endif
        return nullptr;
    }

    bool cuda_environment::memory_pool_supported() const noexcept
    { 
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        return m_impl != nullptr && m_impl->initialised && m_impl->mempool_supported && m_impl->mempool != nullptr;
#else
        return false;
#endif    
    }

    void cuda_environment::trim_memory_pool(size_type keep_bytes) const
    {
    #if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        if (!memory_pool_supported()){return;}

        CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(m_impl->device_id)),"Failed to select the CUDA device before trimming its memory pool.");
        CALL_AND_HANDLE(cuda_safe_call(cudaDeviceSynchronize()),"Failed to synchronise the CUDA device before trimming its memory pool.");
        CALL_AND_HANDLE(cuda_safe_call(cudaMemPoolTrimTo(m_impl->mempool, static_cast<std::size_t>(keep_bytes))), "Failed to trim the CUDA memory pool.");
    #else
        (void)keep_bytes;
    #endif
    }


    namespace
    {
        //index to cutensor type
        cutensorDataType_t map_cutensor_dtype(int id)
        {
            ASSERT(id >= 0 && id <= 3, "Failed to build a cutensor plan.  Unrecognised scalar type id.");
            switch (id)
            {
                case 0:
                    return CUTENSOR_R_32F;
                case 1:
                    return CUTENSOR_R_64F;
                case 2:
                    return CUTENSOR_C_32F;
                default:
                    break;
            }
            return CUTENSOR_C_64F;
        }

        // operations applied to tensors
        cutensorOperator_t map_cutensor_unary(int id)
        {
            ASSERT(id == 0 || id == 1, "Failed to build a cutensor plan.  Unrecognised elementwise operator id (expected 0 for the identity or 1 for conjugation).");
            return (id == 1) ? CUTENSOR_OP_CONJ : CUTENSOR_OP_IDENTITY;
        }

        cutensorComputeDescriptor_t map_cutensor_compute(int id)
        {
            ASSERT(id >= 0 && id <= 1, "Failed to build a cutensor plan.  Unrecognised compute type id.");
            if (id == 0){return CUTENSOR_COMPUTE_DESC_32F;}
            return CUTENSOR_COMPUTE_DESC_64F;
        }
    } // namespace

    void *cuda_environment::acquire_plan(int op_kind, int dtype, int compute,
                                        const std::vector<std::int64_t> &extA, const std::vector<std::int64_t> &strA, const std::vector<std::int32_t> &modeA,
                                        const std::vector<std::int64_t> &extB, const std::vector<std::int64_t> &strB, const std::vector<std::int32_t> &modeB,
                                        const std::vector<std::int64_t> &extC, const std::vector<std::int64_t> &strC, const std::vector<std::int32_t> &modeC,
                                        std::uint32_t alignA, std::uint32_t alignB, std::uint32_t alignC,
                                        std::size_t *workspace_size_out, int unary_a, int unary_b) const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to acquire a cutensor plan.  The cuda_environment has not been initialised.");
        ASSERT(extA.size() == strA.size() && extA.size() == modeA.size(), "Failed to acquire a cutensor plan.  A's extent, stride and mode arrays have different lengths.");
        ASSERT(extB.size() == strB.size() && extB.size() == modeB.size(), "Failed to acquire a cutensor plan.  B's extent, stride and mode arrays have different lengths.");
        ASSERT(extC.size() == strC.size() && extC.size() == modeC.size(), "Failed to acquire a cutensor plan.  C's extent, stride and mode arrays have different lengths.");

        impl::plan_key key;
        key.op_kind = op_kind;
        key.dtype = dtype;
        key.compute = compute;
        key.extA = extA;
        key.strA = strA;
        key.modeA = modeA;
        key.extB = extB;
        key.strB = strB;
        key.modeB = modeB;
        key.extC = extC;
        key.strC = strC;
        key.modeC = modeC;
        key.alignA = alignA;
        key.alignB = alignB;
        key.alignC = alignC;
        key.unary_a = unary_a;
        key.unary_b = unary_b;

        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        key.workspace_limit = m_impl->plan_ws_limit;

        auto it = m_impl->plans.find(key);
        if (it != m_impl->plans.end())
        {
            ++m_impl->plan_hits;
            m_impl->plan_lru.splice(m_impl->plan_lru.begin(), m_impl->plan_lru, it->second.lru);
            it->second.lru = m_impl->plan_lru.begin();
            if (workspace_size_out != nullptr)
            {
                *workspace_size_out = it->second.workspace_size;
            }
            return static_cast<void *>(it->second.plan);
        }

        ++m_impl->plan_misses;

        ASSERT(op_kind == 0 || op_kind == 1, "Failed to build a cutensor plan.  Unrecognised operation kind (expected 0 for a permutation or 1 for a contraction).");

        cutensorHandle_t handle = m_impl->cutensor_handle;
        impl::plan_entry entry;
        try
        {
            const cutensorDataType_t dt = map_cutensor_dtype(dtype);
            const cutensorComputeDescriptor_t dc = map_cutensor_compute(compute);

            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateTensorDescriptor(handle, &entry.descA, static_cast<std::uint32_t>(extA.size()), extA.data(), strA.data(), dt, alignA)), "Failed to create the tensor descriptor for term A.");
            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateTensorDescriptor(handle, &entry.descB, static_cast<std::uint32_t>(extB.size()), extB.data(), strB.data(), dt, alignB)), "Failed to create the tensor descriptor for term B.");
            if (!extC.empty())
            {
                CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateTensorDescriptor(handle, &entry.descC, static_cast<std::uint32_t>(extC.size()), extC.data(), strC.data(), dt, alignC)), "Failed to create the tensor descriptor for term C.");
            }

            if (op_kind == 0)
            {
                // permutation: B = alpha * A
                ASSERT(extC.empty(), "Failed to build a cutensor permutation plan.  A permutation has no C term.");
                CALL_AND_HANDLE(cutensor_safe_call(cutensorCreatePermutation(handle, &entry.op, entry.descA, modeA.data(), CUTENSOR_OP_IDENTITY, entry.descB, modeB.data(), dc)), "Failed to construct the permutation operation descriptor.");
            }
            else if (op_kind == 1)
            {
                // contraction: D = alpha * op(A) * op(B) + beta * C
                ASSERT(!extC.empty(), "Failed to build a cutensor contraction plan.  A contraction needs a C term.");
                CALL_AND_HANDLE(cutensor_safe_call(cutensorCreateContraction(handle, &entry.op,
                                                                            entry.descA, modeA.data(), map_cutensor_unary(unary_a),
                                                                            entry.descB, modeB.data(), map_cutensor_unary(unary_b),
                                                                            entry.descC, modeC.data(), CUTENSOR_OP_IDENTITY,
                                                                            entry.descC, modeC.data(), dc)),
                                "Failed to construct the contraction operation descriptor.");

                cutensorDataType_t scalar_type;
                CALL_AND_HANDLE(cutensor_safe_call(cutensorOperationDescriptorGetAttribute(handle, entry.op, CUTENSOR_OPERATION_DESCRIPTOR_SCALAR_TYPE, &scalar_type, sizeof(scalar_type))), "Failed to read the contraction's scalar type.");
                ASSERT(scalar_type == dt, "Failed to build a cutensor contraction plan.  cuTENSOR derived a scalar type for alpha/beta that is not the terms' own type, so the prefactor could not be passed by address.");
            }

            CALL_AND_HANDLE(cutensor_safe_call(cutensorCreatePlanPreference(handle, &entry.pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE)), "Failed to construct the plan preferences.");

            // setup workspace limits using values set in: set_plan_workspace_limit
            const std::uint64_t configured = static_cast<std::uint64_t>(key.workspace_limit);
            cutensorStatus_t plan_status = cutensorCreatePlan(handle, &entry.plan, entry.op, entry.pref, configured);
            if (plan_status != CUTENSOR_STATUS_SUCCESS && op_kind == 1)
            {
                std::uint64_t estimate = 0;
                CALL_AND_HANDLE(cutensor_safe_call(cutensorEstimateWorkspaceSize(handle, entry.op, entry.pref, CUTENSOR_WORKSPACE_MIN, &estimate)), "Failed to estimate the contraction's workspace requirement.");
                if (estimate > configured){plan_status = cutensorCreatePlan(handle, &entry.plan, entry.op, entry.pref, estimate);}
            }
            CALL_AND_HANDLE(cutensor_safe_call(plan_status), "Failed to construct the plan.");

            std::uint64_t required = 0;
            CALL_AND_HANDLE(cutensor_safe_call(cutensorPlanGetAttribute(handle, entry.plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &required, sizeof(required))), "Failed to query the plan's required workspace.");
            entry.workspace_size = static_cast<std::size_t>(required);
        }
        catch (const std::exception &ex)
        {
            impl::destroy_plan_entry(entry);
            logging::error(ex.what());
            RAISE_EXCEPTION("Failed to acquire a cutensor plan.");
        }

        m_impl->plan_lru.push_front(key);
        entry.lru = m_impl->plan_lru.begin();
        void *result = static_cast<void *>(entry.plan);
        m_impl->plans.emplace(std::move(key), entry);

        // remove plans if we have reached the cache capacity
        while (m_impl->plans.size() > m_impl->plan_capacity && m_impl->plan_lru.size() > 1)
        {
            auto vit = m_impl->plans.find(m_impl->plan_lru.back());
            if (vit != m_impl->plans.end())
            {
                m_impl->retire_plan_entry(vit->second);
                m_impl->plans.erase(vit);
            }
            m_impl->plan_lru.pop_back();
            ++m_impl->plan_evictions;
        }

        if (workspace_size_out != nullptr){*workspace_size_out = entry.workspace_size;}
        return result;
    }

    void cuda_environment::set_plan_workspace_limit(std::size_t bytes)
    {
        ASSERT(m_impl != nullptr, "Failed to set the cutensor plan workspace limit.  The cuda_environment has not been initialised.");
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        m_impl->plan_ws_limit = bytes;
    }

    std::size_t cuda_environment::plan_workspace_limit() const
    {
        ASSERT(m_impl != nullptr, "Failed to query the cutensor plan workspace limit.  The cuda_environment has not been initialised.");
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        return m_impl->plan_ws_limit;
    }

    void cuda_environment::set_plan_cache_capacity(std::size_t entries)
    {
        ASSERT(m_impl != nullptr, "Failed to set the cutensor plan cache capacity.  The cuda_environment has not been initialised.");
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        m_impl->plan_capacity = (entries < 1 ? 1 : entries);
    }

    std::size_t cuda_environment::plan_cache_capacity() const
    {
        ASSERT(m_impl != nullptr, "Failed to query the cutensor plan cache capacity.  The cuda_environment has not been initialised.");
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        return m_impl->plan_capacity;
    }

    void cuda_environment::clear_plans() const
    {
        ASSERT(m_impl != nullptr, "Failed to clear the cutensor plan cache.  The cuda_environment has not been initialised.");
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        m_impl->clear_plan_cache();
    }

    cuda_environment::plan_cache_stats cuda_environment::plan_cache_statistics() const
    {
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        plan_cache_stats s;
        s.hits = m_impl->plan_hits;
        s.misses = m_impl->plan_misses;
        s.evictions = m_impl->plan_evictions;
        s.size = m_impl->plans.size();
        s.bytes_workspace_limit = m_impl->plan_ws_limit;
        return s;
    }

    void cuda_environment::reset_plan_cache_statistics() const
    {
        std::lock_guard<std::mutex> lock(m_impl->plan_mutex);
        m_impl->plan_hits = 0;
        m_impl->plan_misses = 0;
        m_impl->plan_evictions = 0;
    }

    void cuda_environment::set_device() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to move to cuda_environment's device.  The cuda_environment has not been initialised.");
        CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(m_impl->device_id)), "Failed to move to cuda_environment's device.  Error when calling cudaSetDevice.");
        worker_device_generation = m_impl->generation;
    }

    void cuda_environment::ensure_worker_device() const
    {
        ASSERT(m_impl != nullptr && m_impl->initialised, "Failed to move a worker to cuda_environment's device.  The cuda_environment has not been initialised.");
        if (worker_device_generation != m_impl->generation)
        {
            set_device();
        }
    }

    // accessors for general properties of the cuda install that do not require a cuda_environment instance
    int cuda_environment::number_of_devices()
    {
        int nDevices;
        CALL_AND_HANDLE(cuda_safe_call(cudaGetDeviceCount(&nDevices)), "Failed to query the number of available CUDA devices.");        
        return nDevices;
    }

    std::ostream &cuda_environment::list_devices(std::ostream &out)
    {
        const int nDevices = number_of_devices();
        for (int i = 0; i < nDevices; i++)
        {
            cudaDeviceProp prop;
            CALL_AND_HANDLE(cuda_safe_call(cudaGetDeviceProperties(&prop, i)), "Failed to query CUDA device properties.");
            out << "Device Number: " << i << std::endl;
            out << prop;
        }
        return out;
    }

    std::ostream &operator<<(std::ostream &out, const cuda_environment &inst)
    {
        out << "Device Number: " << inst.m_impl->device_id << std::endl;
        out << inst.m_impl->prop << std::endl;
        return out;
    }

    } // namespace linalg
