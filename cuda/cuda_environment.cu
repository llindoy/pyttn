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
    out << "\tMaximum Threads Per Block: " << prop.maxThreadsPerBlock << std::endl;
    out << "\tMaximum Thread Dimensions: (" << prop.maxThreadsDim[0] << ", " << prop.maxThreadsDim[1] << ", " << prop.maxThreadsDim[2] << ")" << std::endl;
    out << "\tMaximum Grid Size: (" << prop.maxGridSize[0] << ", " << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << ")" << std::endl;
    return out;
}

namespace linalg
{

    struct cuda_environment::impl
    {
        // All resources that need to be distinct per CUDA stream so that
        // concurrent work issued to different streams never contends on
        // shared mutable library-handle state.  cutensor is the exception:
        // its calls take the stream as an explicit argument rather than
        // having it bound to the handle, so a single cutensor handle is
        // shared across streams (matches existing cutensor_wrapper.cuh call
        // sites, which already pass hCuda() explicitly).
        struct stream_resources
        {
            cudaStream_t stream = 0;
            cusparseHandle_t cusparse_handle;
            cublasHandle_t cublas_handle;
            cusolverDnHandle_t cusolver_dn_handle;
        };

        // the cuda device properties
        int device_id = 0;
        bool initialised = false;

        cudaDeviceProp prop;

        // In the default (blocking) configuration index 0 uses the legacy
        // default (null) stream, matching the pre-existing single-stream
        // behaviour exactly, and indices 1..N-1 are ordinary blocking streams.
        // When non_blocking is set every index, 0 included, holds a stream
        // created with cudaStreamCreateWithFlags(cudaStreamNonBlocking).  The
        // currently selected index is tracked per host thread (see
        // t_current_stream below) so that different threads can safely use
        // different streams concurrently.
        std::vector<stream_resources> streams;
        bool non_blocking = false;
        cutensorHandle_t cutensor_handle;

        // Stream-ordered memory pool (cudaMallocAsync backend).  Created in
        // init() when the device supports it, destroyed in destroy().  When
        // mempool_supported is false the device allocator falls back to plain
        // cudaMalloc / cudaFree.  See cuda_environment.hpp and
        // memory_helper.cuh for the rationale.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        cudaMemPool_t mempool = nullptr;
#endif
        bool mempool_supported = false;

        static thread_local size_t t_current_stream;

        impl() = default;

        size_t nstreams() const { return streams.size(); }

        stream_resources &current() { return streams[t_current_stream % streams.size()]; }
        const stream_resources &current() const { return streams[t_current_stream % streams.size()]; }
    };

    thread_local size_t cuda_environment::impl::t_current_stream = 0;

namespace
{
    // Escape hatch allowing the non blocking stream configuration to be turned
    // on for a whole process without any call site (or python binding) change.
    bool non_blocking_streams_requested_by_environment()
    {
        const char *v = std::getenv("PYTTN_CUDA_NON_BLOCKING_STREAMS");
        if (v == nullptr)
        {
            return false;
        }
        const char c = v[0];
        return !(c == '\0' || c == '0' || c == 'n' || c == 'N' || c == 'f' || c == 'F');
    }
} // namespace

/*
 *  Constructor implementaiton
 */
cuda_environment::cuda_environment() : m_impl(new impl())
{
    init(0, 1);
}
cuda_environment::cuda_environment(int device_id, int nstreams, bool non_blocking_streams) : m_impl(new impl())
{
    CALL_AND_HANDLE(init(device_id, nstreams, non_blocking_streams), "Failed to construct cuda_environment object.  Error when initialising the device properties.");
}
cuda_environment::cuda_environment(cuda_environment &&other) : m_impl(other.m_impl)
{
    other.m_impl = nullptr;
}

cuda_environment & cuda_environment::operator=(cuda_environment &&other)  noexcept 
{
    if(this != &other)
    {
        delete m_impl;
        m_impl = other.m_impl;
        other.m_impl = nullptr;
    }
    return *this;
}

cuda_environment::~cuda_environment() 
{
    if(m_impl)
    {
        destroy();
        delete m_impl;
    }
}



// functions for updating the state of the cuda_environment
void cuda_environment::init(int device_id, int nstreams, bool non_blocking_streams)
{
    // ASSERT(!m_initialised, "Failed to initialise cuda_environment object.  Cannot initialise an already initialised object.");
    if (m_impl->initialised)
    {
        destroy();
    }

    m_impl->device_id = device_id;

    int nDevices;
    cudaGetDeviceCount(&nDevices);
    ASSERT(device_id < nDevices, "Failed to initialise cuda_environment object.  The requested device id does not exist.");

    // initialise the device object
    CALL_AND_HANDLE(cuda_safe_call(cudaGetDeviceProperties(&m_impl->prop, device_id)), 
        "Failed to initialise cuda_environment object.  Error when accessing device properties.");
    CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(device_id)),
        "Failed to initialise the cuda_environment object.  Error when calling cudaSetDevice.");

    // Create the stream-ordered memory pool used by the device allocator.  This
    // is a near drop-in replacement for the per-buffer cudaMalloc / cudaFree
    // that the allocator used to issue on every evaluation pass; the release
    // threshold is set to the maximum so that freed buffers are retained inside
    // the pool for reuse rather than handed straight back to the OS (which is
    // what removes the per-allocation syscall after warm-up).  Everything is
    // guarded so that a pre-11.2 runtime, or a device without pool support,
    // simply leaves mempool_supported false and the allocator keeps using plain
    // cudaMalloc / cudaFree with exactly the previous behaviour.
    m_impl->mempool_supported = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    m_impl->mempool = nullptr;
    {
        int pools_supported = 0;
        cudaError_t attr_err = cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device_id);
        // Clear any error state set by probing the attribute on an old driver
        // that does not know it, so that it cannot be mistaken for a genuine
        // failure by a later cuda_safe_call.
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

    // now set up the per-stream resources.  In the default (blocking)
    // configuration index 0 reuses the legacy default (null) stream so that
    // nstreams == 1 behaves identically to the pre-existing single-stream
    // implementation.  In the non blocking configuration every index gets a
    // real, non blocking stream - see the discussion in cuda_environment.hpp.
    if (nstreams < 1){nstreams = 1;}
    m_impl->non_blocking = non_blocking_streams || non_blocking_streams_requested_by_environment();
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

    // cutensor takes its stream as an explicit per-call argument rather
    // than binding it to the handle, so a single handle is shared safely
    // across all streams.
    CALL_AND_HANDLE(cutensor_safe_call(cutensorCreate(&m_impl->cutensor_handle)), "Failed to initialise cuda_environment object.  Error when setting up cutensor_handle object.");
    m_impl->initialised = true;
}

void cuda_environment::destroy()
{
    if (m_impl->initialised)
    {
        for (size_t i = 0; i < m_impl->streams.size(); ++i)
        {
            auto &res = m_impl->streams[i];
            CALL_AND_HANDLE(cublas_safe_call(cublasDestroy(res.cublas_handle)), "Failed to destroy cuda_environment object.  Error when destroying cublas_handle object.");
            CALL_AND_HANDLE(cusolver_safe_call(cusolverDnDestroy(res.cusolver_dn_handle)), "Failed to destroy cuda_environment object.  Error when destroying cusolver_dn_handle object.");
            CALL_AND_HANDLE(cusparse_safe_call(cusparseDestroy(res.cusparse_handle)), "Failed to destroy cuda_environment object.  Error when destroying cusparse_handle object.");
            // res.stream == 0 is the legacy default stream, which is not ours
            // to destroy.  Everything else was created by init.
            if (res.stream != 0)
            {
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamDestroy(res.stream)), "Failed to destroy cuda_environment object.  Error when destroying stream objects.");
            }
        }
        m_impl->streams.clear();
        m_impl->non_blocking = false;
        CALL_AND_HANDLE(cutensor_safe_call(cutensorDestroy(m_impl->cutensor_handle)), "Failed to initialise cuda_environment object.  Error when destroying cutensor_handle object.");

        // Tear down the stream-ordered memory pool.  Synchronise the whole
        // device first so that no stream-ordered free is still pending against
        // the pool.  Any device tensor buffers still holding pool allocations at
        // this point keep the pool alive until they are freed (cudaMemPoolDestroy
        // defers reclamation until the last outstanding allocation is released),
        // and their eventual cudaFreeAsync remains valid.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        if (m_impl->mempool_supported && m_impl->mempool != nullptr)
        {
            cudaDeviceSynchronize();
            CALL_AND_HANDLE(cuda_safe_call(cudaMemPoolDestroy(m_impl->mempool)), "Failed to destroy cuda_environment object.  Error when destroying the device memory pool.");
        }
        m_impl->mempool = nullptr;
#endif
        m_impl->mempool_supported = false;
        m_impl->initialised = false;
    }
}

/*
 *  Accessor and helper functions
 */

bool cuda_environment::is_initialised() const { return m_impl->initialised; }

bool cuda_environment::non_blocking_streams() const { return m_impl->non_blocking; }

void* cuda_environment::current_stream() const { return m_impl->current().stream; }

void* cuda_environment::stream(size_type i) const
{
    ASSERT(m_impl->initialised, "Failed to access a cuda_environment stream.  The cuda_environment has not been initialised.");
    ASSERT(i < m_impl->streams.size(), "Failed to access a cuda_environment stream.  The requested stream id is out of range.");
    return m_impl->streams[i].stream;
}

void cuda_environment::stream_synchronise() const
{
    ASSERT(m_impl->initialised, "Failed to synchronise the cuda_environment's current stream.  The cuda_environment has not been initialised.");
    CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->current().stream)), "Failed to synchronise the cuda_environment's current stream.");
}

void cuda_environment::stream_synchronise(size_type i) const
{
    ASSERT(m_impl->initialised, "Failed to synchronise a cuda_environment stream.  The cuda_environment has not been initialised.");
    ASSERT(i < m_impl->streams.size(), "Failed to synchronise a cuda_environment stream.  The requested stream id is out of range.");
    CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->streams[i].stream)), "Failed to synchronise a cuda_environment stream.");
}

void cuda_environment::synchronise_all_streams() const
{
    ASSERT(m_impl->initialised, "Failed to synchronise the cuda_environment's streams.  The cuda_environment has not been initialised.");
    for (size_t i = 0; i < m_impl->streams.size(); ++i)
    {
        CALL_AND_HANDLE(cuda_safe_call(cudaStreamSynchronize(m_impl->streams[i].stream)), "Failed to synchronise the cuda_environment's streams.");
    }
}

void cuda_environment::increment_stream_id()
{
    ASSERT(m_impl->initialised, "Failed to increment the cuda_environment's current stream.  The cuda_environment has not been initialised.");
    size_t next = impl::t_current_stream + 1;
    impl::t_current_stream = (next == m_impl->streams.size()) ? 0 : next;
}

void cuda_environment::reset_stream_id() { impl::t_current_stream = 0; }

void cuda_environment::set_stream_id(size_type id)
{
    ASSERT(m_impl->initialised, "Failed to set the cuda_environment's current stream.  The cuda_environment has not been initialised.");
    ASSERT(id < m_impl->streams.size(), "Failed to set the cuda_environment's current stream.  The requested stream id is out of range.");
    impl::t_current_stream = id;
}

cuda_environment::size_type cuda_environment::stream_id() const { return impl::t_current_stream % m_impl->streams.size(); }

cuda_environment::size_type cuda_environment::nstreams() const { return m_impl->nstreams(); }

// accessors device specific properties required for determining kernel execution parameters
size_t cuda_environment::total_global_memory() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's amount of global memory.  The cuda_environment has not been initialised.");
    return m_impl->prop.totalGlobalMem;
}
size_t cuda_environment::shared_mem_per_block() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's amount of shared mem per block.  The cuda_environment has not been initialised.");
    return m_impl->prop.sharedMemPerBlock;
}
int cuda_environment::warpsize() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's warp size.  The cuda_environment has not been initialised.");
    return m_impl->prop.warpSize;
}
int cuda_environment::maximum_threads_per_block() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's maximum threads per block.  The cuda_environment has not been initialised.");
    return m_impl->prop.maxThreadsPerBlock;
}
std::array<int, 3> cuda_environment::maximum_dimensions_threads_per_block() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's maximum thread dimension.  The cuda_environment has not been initialised.");
    return std::array<int, 3>{{m_impl->prop.maxThreadsDim[0], m_impl->prop.maxThreadsDim[1], m_impl->prop.maxThreadsDim[2]}};
}

const void* cuda_environment::cublas_handle() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's cublas handle.  The cuda_environment has not been initialised.");
    return m_impl->current().cublas_handle;
}

const void* cuda_environment::cusolver_dn_handle() const
{
    ASSERT(m_impl->initialised, "Failed to access the cuda_environment object's cusolver dense handle.  The cuda_environment has not been initialised.");
    return m_impl->current().cusolver_dn_handle;
}

const void* cuda_environment::cusparse_handle() const
{
    ASSERT(m_impl->initialised, "Failed to acces the cuda_environment object's cusparse handle.  The cuda_environment has not been initialised.");
    return m_impl->current().cusparse_handle;
}

const void* cuda_environment::cutensor_handle() const
{
    ASSERT(m_impl->initialised, "Failed to acces the cuda_environment object's cutensor handle.  The cuda_environment has not been initialised.");
    return m_impl->cutensor_handle;
}

void* cuda_environment::memory_pool() const
{
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (m_impl->initialised && m_impl->mempool_supported)
    {
        return static_cast<void *>(m_impl->mempool);
    }
#endif
    return nullptr;
}

bool cuda_environment::memory_pool_supported() const { return m_impl->mempool_supported; }

void cuda_environment::trim_memory_pool(size_type keep_bytes) const
{
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (m_impl->initialised && m_impl->mempool_supported && m_impl->mempool != nullptr)
    {
        // Any outstanding stream-ordered free must have completed before the
        // pool can hand its retained memory back to the OS.
        CALL_AND_HANDLE(cuda_safe_call(cudaDeviceSynchronize()), "Failed to trim the device memory pool.  Error when synchronising the device.");
        CALL_AND_HANDLE(cuda_safe_call(cudaMemPoolTrimTo(m_impl->mempool, static_cast<std::size_t>(keep_bytes))), "Failed to trim the device memory pool.");
    }
#else
    (void)keep_bytes;
#endif
}

void cuda_environment::set_device() const
{
    ASSERT(m_impl->initialised, "Failed to move to cuda_environment's device.  The cuda_environment has not been initialised.");
    CALL_AND_HANDLE(cuda_safe_call(cudaSetDevice(m_impl->device_id)), "Failed to move to cuda_environment's device.  Error when calling cudaSetDevice.");
}

// accessors for general properties of the cuda install that do not require a cuda_environment instance
int cuda_environment::number_of_devices()
{
    int nDevices;
    cudaGetDeviceCount(&nDevices);
    return nDevices;
}

std::ostream &cuda_environment::list_devices(std::ostream &out)
{
    int nDevices;
    cudaGetDeviceCount(&nDevices);
    for (int i = 0; i < nDevices; i++)
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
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

