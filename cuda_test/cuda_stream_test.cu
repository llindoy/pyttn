// Native C++ verification of cuda_backend's multi-stream support: per-stream
// cudaStream_t/cublas/cusolver/cusparse handle pools, thread-local current
// stream selection, and safe concurrent use from multiple host threads.

#include <linalg/backends/cuda/cuda_backend.hpp>
#include <linalg/backends/cuda/cuda_backend.cuh>
#include <linalg/backends/cuda/cuda_environment.hpp>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <atomic>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using backend = linalg::cuda_backend;
using linalg::hCuda;
using linalg::hCublas;
using linalg::hCusolver;
using linalg::hCusparse;

namespace
{
    void require(bool condition, const char *message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    // Default (nstreams == 1) behaviour must be completely unchanged: stream
    // 0 is the legacy default/null stream, exactly as before this change.
    void test_default_single_stream()
    {
        backend::initialise();
        require(backend::nstreams() == 1, "default initialise() did not produce exactly one stream");
        require(backend::stream_id() == 0, "default stream id is not 0");
        require(hCuda() == nullptr, "default stream is not the legacy null stream");
        backend::destroy();
    }

    // Every stream must have its own distinct cudaStream_t (stream 0 being
    // the shared null stream is the one intentional exception) and its own
    // distinct cublas/cusolver/cusparse handles.
    void test_stream_and_handle_identity(int n)
    {
        backend::initialise(0, n);
        require(backend::nstreams() == static_cast<backend::size_type>(n), "nstreams() does not match requested count");

        std::vector<cudaStream_t> streams(n);
        std::vector<cublasHandle_t> cublas_handles(n);
        std::vector<cusolverDnHandle_t> cusolver_handles(n);
        std::vector<cusparseHandle_t> cusparse_handles(n);

        for (int i = 0; i < n; ++i)
        {
            backend::set_stream_id(i);
            require(backend::stream_id() == static_cast<backend::size_type>(i), "stream_id() did not reflect set_stream_id()");
            streams[i] = hCuda();
            cublas_handles[i] = hCublas();
            cusolver_handles[i] = hCusolver();
            cusparse_handles[i] = hCusparse();
        }

        require(streams[0] == nullptr, "stream 0 is not the legacy default/null stream");
        for (int i = 1; i < n; ++i)
        {
            require(streams[i] != nullptr, "a created stream is unexpectedly the null stream");
        }
        for (int i = 0; i < n; ++i)
        {
            for (int j = i + 1; j < n; ++j)
            {
                require(streams[i] != streams[j], "two distinct stream ids share the same cudaStream_t");
                require(cublas_handles[i] != cublas_handles[j], "two distinct stream ids share the same cublas handle");
                require(cusolver_handles[i] != cusolver_handles[j], "two distinct stream ids share the same cusolver handle");
                require(cusparse_handles[i] != cusparse_handles[j], "two distinct stream ids share the same cusparse handle");
            }
        }

        backend::reset_stream_id();
        require(backend::stream_id() == 0, "reset_stream_id() did not return to stream 0");
        backend::destroy();
    }

    // increment_stream_id() must cycle 0, 1, ..., n-1, 0, ... as it did
    // before, now backed by thread-local rather than shared state.
    void test_round_robin_increment(int n)
    {
        backend::initialise(0, n);
        backend::reset_stream_id();
        for (int cycle = 0; cycle < 2; ++cycle)
        {
            for (int i = 0; i < n; ++i)
            {
                require(backend::stream_id() == static_cast<backend::size_type>(i), "round-robin stream id out of sequence");
                linalg::cuda_backend::environment().increment_stream_id();
            }
        }
        backend::destroy();
    }

    // The core regression this work fixes: with the old single shared
    // cublas/cusolver/cusparse handle design, concurrent host threads
    // calling cublasSetStream()+cublas ops from different streams could
    // race on the shared handle's stream binding.  With a dedicated handle
    // per stream, each thread's work is fully isolated.  Verify this by
    // running independent DAXPY work concurrently on every stream and
    // checking every stream's result is exactly what that stream alone
    // should have produced.
    void test_concurrent_streams_functional(int n)
    {
        backend::initialise(0, n);
        auto &env = linalg::cuda_backend::environment();

        const int N = 1 << 18;
        std::atomic<bool> all_ok(true);
        std::vector<std::thread> threads;
        threads.reserve(n);

        for (int t = 0; t < n; ++t)
        {
            threads.emplace_back([t, N, &all_ok, &env]()
            {
                try
                {
                    env.set_device();
                    backend::stream_scope scope(t);

                    double *dx = nullptr;
                    double *dy = nullptr;
                    if (cudaMalloc(&dx, N * sizeof(double)) != cudaSuccess) { all_ok = false; return; }
                    if (cudaMalloc(&dy, N * sizeof(double)) != cudaSuccess) { cudaFree(dx); all_ok = false; return; }

                    std::vector<double> hx(N, static_cast<double>(t + 1));
                    std::vector<double> hy(N, 2.0);
                    cudaMemcpyAsync(dx, hx.data(), N * sizeof(double), cudaMemcpyHostToDevice, hCuda());
                    cudaMemcpyAsync(dy, hy.data(), N * sizeof(double), cudaMemcpyHostToDevice, hCuda());

                    double alpha = 3.0;
                    if (cublasDaxpy(hCublas(), N, &alpha, dx, 1, dy, 1) != CUBLAS_STATUS_SUCCESS)
                    {
                        all_ok = false;
                    }

                    std::vector<double> result(N);
                    cudaMemcpyAsync(result.data(), dy, N * sizeof(double), cudaMemcpyDeviceToHost, hCuda());
                    cudaStreamSynchronize(hCuda());

                    const double expected = 2.0 + alpha * static_cast<double>(t + 1);
                    for (int i = 0; i < N; ++i)
                    {
                        if (std::abs(result[i] - expected) > 1e-9)
                        {
                            all_ok = false;
                            break;
                        }
                    }

                    cudaFree(dx);
                    cudaFree(dy);
                }
                catch (...)
                {
                    all_ok = false;
                }
            });
        }
        for (auto &th : threads)
        {
            th.join();
        }
        require(all_ok.load(), "concurrent per-stream daxpy produced an incorrect result on at least one stream");
        backend::destroy();
    }

    // cuda_backend::parallel_for must round-robin work items across
    // streams (worker_group + i % effective_streams), issuing all of them
    // from the single calling host thread, and must have every dispatched
    // item's asynchronous work complete by the time the call returns
    // (its internal synchronise()).  Verify both the stream-assignment
    // pattern and functional correctness with nitems > nstreams, so at
    // least one stream receives more than one item.
    void test_parallel_for_round_robin_streams(int n_streams, int nitems)
    {
        backend::initialise(0, n_streams);

        std::vector<backend::size_type> assigned_stream(nitems);
        std::vector<double> result(nitems, 0.0);

        backend::parallel_for(static_cast<backend::size_type>(nitems), static_cast<backend::size_type>(n_streams), backend::size_type(0),
            [&](backend::size_type i, backend::size_type worker)
            {
                assigned_stream[i] = worker;
                require(backend::stream_id() == worker, "parallel_for did not bind the reported worker id as the active stream");

                const int N = 1024;
                double *dx = nullptr;
                if (cudaMalloc(&dx, N * sizeof(double)) != cudaSuccess) { throw std::runtime_error("cudaMalloc failed"); }
                std::vector<double> hx(N, static_cast<double>(i + 1));
                cudaMemcpyAsync(dx, hx.data(), N * sizeof(double), cudaMemcpyHostToDevice, hCuda());

                double alpha = 2.0;
                double *dy = nullptr;
                if (cudaMalloc(&dy, N * sizeof(double)) != cudaSuccess) { cudaFree(dx); throw std::runtime_error("cudaMalloc failed"); }
                std::vector<double> hy(N, 1.0);
                cudaMemcpyAsync(dy, hy.data(), N * sizeof(double), cudaMemcpyHostToDevice, hCuda());

                if (cublasDaxpy(hCublas(), N, &alpha, dx, 1, dy, 1) != CUBLAS_STATUS_SUCCESS)
                {
                    cudaFree(dx);
                    cudaFree(dy);
                    throw std::runtime_error("cublasDaxpy failed");
                }

                std::vector<double> hres(N);
                cudaMemcpyAsync(hres.data(), dy, N * sizeof(double), cudaMemcpyDeviceToHost, hCuda());
                cudaStreamSynchronize(hCuda());
                result[i] = hres[0];

                cudaFree(dx);
                cudaFree(dy);
            });

        for (int i = 0; i < nitems; ++i)
        {
            require(assigned_stream[i] == static_cast<backend::size_type>(i % n_streams), "parallel_for did not assign streams in round-robin order");
            const double expected = 1.0 + 2.0 * static_cast<double>(i + 1);
            require(std::abs(result[i] - expected) < 1e-9, "parallel_for dispatched item did not complete correctly before the call returned");
        }
        require(backend::stream_id() == 0, "parallel_for left the calling thread's stream selection changed");
        backend::destroy();
    }

    // stream_scope must be exception-safe: it restores the previously
    // selected stream even if the guarded region throws.
    void test_stream_scope_restores_on_exception()
    {
        backend::initialise(0, 3);
        backend::set_stream_id(1);
        try
        {
            backend::stream_scope scope(2);
            require(backend::stream_id() == 2, "stream_scope did not select the requested stream");
            throw std::runtime_error("expected");
        }
        catch (const std::runtime_error &)
        {
            // expected
        }
        require(backend::stream_id() == 1, "stream_scope did not restore the previous stream after an exception");
        backend::destroy();
    }
}

int main()
{
    try
    {
        test_default_single_stream();
        test_stream_and_handle_identity(4);
        test_round_robin_increment(3);
        test_concurrent_streams_functional(4);
        test_parallel_for_round_robin_streams(3, 8);
        test_stream_scope_restores_on_exception();
        std::cout << "cuda multi-stream native verification passed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
