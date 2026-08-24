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

        // Index 0 always uses the legacy default (null) stream, matching
        // the pre-existing single-stream behaviour exactly; indices 1..N-1
        // are explicitly created streams.  The currently selected index is
        // tracked per host thread (see t_current_stream below) so that
        // different threads can safely use different streams concurrently.
        std::vector<stream_resources> streams;
        cutensorHandle_t cutensor_handle;

        static thread_local size_t t_current_stream;

        impl() = default;

        size_t nstreams() const { return streams.size(); }

        stream_resources &current() { return streams[t_current_stream % streams.size()]; }
        const stream_resources &current() const { return streams[t_current_stream % streams.size()]; }
    };

    thread_local size_t cuda_environment::impl::t_current_stream = 0;

/*
 *  Constructor implementaiton
 */
cuda_environment::cuda_environment() : m_impl(new impl()) 
{
    init(0, 1);
}
cuda_environment::cuda_environment(int device_id, int nstreams) : m_impl(new impl())
{
    CALL_AND_HANDLE(init(device_id, nstreams), "Failed to construct cuda_environment object.  Error when initialising the device properties.");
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
void cuda_environment::init(int device_id, int nstreams)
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

    // now set up the per-stream resources.  Index 0 always reuses the
    // legacy default (null) stream so that nstreams == 1 (the default)
    // behaves identically to the pre-existing single-stream implementation.
    if (nstreams < 1){nstreams = 1;}
    m_impl->streams.assign(static_cast<size_t>(nstreams), impl::stream_resources());
    impl::t_current_stream = 0;

    for (size_t i = 0; i < m_impl->streams.size(); ++i)
    {
        auto &res = m_impl->streams[i];
        if (i == 0)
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
            if (i != 0)
            {
                CALL_AND_HANDLE(cuda_safe_call(cudaStreamDestroy(res.stream)), "Failed to destroy cuda_environment object.  Error when destroying stream objects.");
            }
        }
        m_impl->streams.clear();
        CALL_AND_HANDLE(cutensor_safe_call(cutensorDestroy(m_impl->cutensor_handle)), "Failed to initialise cuda_environment object.  Error when destroying cutensor_handle object.");
        m_impl->initialised = false;
    }
}

/*
 *  Accessor and helper functions
 */

bool cuda_environment::is_initialised() const { return m_impl->initialised; }

void* cuda_environment::current_stream() const { return m_impl->current().stream; }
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

