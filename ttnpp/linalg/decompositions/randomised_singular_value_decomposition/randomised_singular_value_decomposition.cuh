/**
 * (C) Copyright 2026 NPL Management Limited
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef PYTTN_LINALG_RANDOMISED_SINGULAR_VALUE_DECOMPOSITION_CUH_
#define PYTTN_LINALG_RANDOMISED_SINGULAR_VALUE_DECOMPOSITION_CUH_
#include "randomised_singular_value_decomposition.hpp"
#include "../../backends/cuda/cuda_algebra.cuh"
#include "../../backends/dispatch.hpp"
#include <limits>
#include <string>

namespace linalg { namespace internal {
/** CUDA QR and economy Jacobi SVD, using column-major scratch buffers.
 * Only the Gaussian sketch and solver status cross the host/device boundary.
 */
template <typename T>
struct randomised_svd_operations<T, cuda_backend>
{
    using matrix_type = matrix<T, cuda_backend>;
    using real_type = typename get_real_type<T>::type;
    using alg = backend_algebra<cuda_backend>;
    matrix_type qr_storage, svd_storage, left, right;
    tensor<T, 1, cuda_backend> tau, work;
    tensor<int, 1, cuda_backend> info;
    tensor<int, 1, blas_backend> host_info;
    gesvdjInfo_t params = nullptr;

    randomised_svd_operations() = default;
    randomised_svd_operations(const randomised_svd_operations &) = delete;
    randomised_svd_operations &operator=(const randomised_svd_operations &) = delete;
    ~randomised_svd_operations() { if (params) cusolverDnDestroyGesvdjInfo(params); }

    void status(const char *operation)
    {
        host_info = info;
        if (host_info(0) != 0)
            throw std::runtime_error(std::string("Randomised SVD CUDA ")+operation+
                                     " failed: info="+std::to_string(host_info(0)));
    }
    void workspace(int size)
    { if (work.size() < static_cast<std::size_t>(size)) work.resize(size); }

    void orthonormalise(const matrix_type &a, matrix_type &q)
    {
        const int m = a.shape(0), n = a.shape(1);
        qr_storage.resize(n,m); qr_storage = trans(a);
        tau.resize(n); info.resize(1);
        {
            // geqrf and orgqr have no host implementation, so the QR always runs on the device
            computeScope dev(compute_side::device);
            int w1=0, w2=0;
            alg::geqrf_buffersize(m,n,qr_storage.read_write(),m,w1);
            alg::orgqr_buffersize(m,n,n,qr_storage.read(),m,tau.read_write(),w2);
            workspace(std::max(w1,w2));
            alg::geqrf(m,n,qr_storage.read_write(),m,tau.write(),work.write(),work.size(),info.write());
            status("geqrf");
            alg::orgqr(m,n,n,qr_storage.read_write(),m,tau.read(),work.write(),work.size(),info.write());
            status("orgqr");
        }
        q.resize(m,n); q = trans(qr_storage);
    }

    template <typename S>
    void svd(const matrix_type &a, S &s, matrix_type &u, matrix_type &vh)
    {
        if (!params)
        {
            cusolver_safe_call(cusolverDnCreateGesvdjInfo(&params));
            cusolver_safe_call(cusolverDnXgesvdjSetTolerance(params, 10*std::numeric_limits<real_type>::epsilon()));
            cusolver_safe_call(cusolverDnXgesvdjSetMaxSweeps(params, 100));
            cusolver_safe_call(cusolverDnXgesvdjSetSortEig(params, 1));
        }
        // Always give gesvdj a tall matrix, using A^H for wide inputs.
        const bool wide = a.shape(0) < a.shape(1);
        const int m = std::max(a.shape(0),a.shape(1));
        const int n = std::min(a.shape(0),a.shape(1));
        svd_storage.resize(n,m);
        if (wide) svd_storage = conj(a);
        else svd_storage = trans(a);
        left.resize(n,m); right.resize(n,n); s.resize(n); info.resize(1);
        dispatch<cuda_backend>([&](auto ops)
        {
            // the workspace size depends on the side gesvdj runs on, so it is queried in the same dispatch
            int lwork=0;
            ops.gesvdj_buffersize(eig_mode::vectors,1,m,n,svd_storage.read_write(),m,
                s.write(),left.write(),m,right.write(),n,lwork,static_cast<void *>(params));
            workspace(lwork);
            ops.gesvdj(eig_mode::vectors,1,m,n,svd_storage.read_write(),m,s.write(),
                left.write(),m,right.write(),n,work.write(),work.size(),info.write(),static_cast<void *>(params));
        });
        status("gesvdj");
        u.resize(a.shape(0),n); vh.resize(n,a.shape(1));
        if (wide) { u = trans(right); vh = conj(left); }
        else { u = trans(left); vh = conj(right); }
    }
    void clear()
    {
        qr_storage.clear(); svd_storage.clear(); left.clear(); right.clear();
        tau.clear(); work.clear(); info.clear(); host_info.clear();
    }
};
}}
#endif
