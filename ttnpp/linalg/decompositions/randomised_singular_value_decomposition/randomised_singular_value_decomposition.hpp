/**
 * (C) Copyright 2026 NPL Management Limited
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef PYTTN_LINALG_RANDOMISED_SINGULAR_VALUE_DECOMPOSITION_HPP_
#define PYTTN_LINALG_RANDOMISED_SINGULAR_VALUE_DECOMPOSITION_HPP_

#include "../qr/qr.hpp"
#include "../singular_value_decomposition/singular_value_decomposition.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace linalg
{
namespace internal
{
    template <typename T, typename Backend> struct randomised_svd_operations;

    template <typename T>
    struct randomised_svd_operations<T, blas_backend>
    {
        using matrix_type = matrix<T, blas_backend>;
        qr<matrix_type> qr_engine;
        singular_value_decomposition<matrix_type, true> svd_engine;
        matrix_type r;
        void orthonormalise(const matrix_type &a, matrix_type &q) { qr_engine(a, q, r); }
        template <typename S>
        void svd(const matrix_type &a, S &s, matrix_type &u, matrix_type &vh)
        { svd_engine(a, s, u, vh, false); }
        void clear() { qr_engine.clear(); svd_engine.clear(); r.clear(); }
    };
}

/** Fixed-rank approximation A ~= U diag(S) Vh, preserving A.
 *
 * Gaussian range finder with QR after every multiply in a power iteration (Halko, Martinsson and
 * Tropp, Algorithm 4.4); outputs have shapes (m,k), (k), (k,n) and no error certificate is
 * implied.  A wide input uses a right range finder rather than a materialised transpose, the
 * sketch is generated on the host and copied to the matrix's own backend, and workspaces are
 * reused, so instances are not safe for concurrent calls and inputs must not alias outputs.
 */
template <typename Matrix>
class randomised_singular_value_decomposition
{
public:
    using value_type = typename traits<Matrix>::value_type;
    using backend_type = typename traits<Matrix>::backend_type;
    using real_type = typename get_real_type<value_type>::type;
    using size_type = typename traits<backend_type>::size_type;
    using matrix_type = matrix<value_type, backend_type>;
    using values_type = tensor<real_type, 1, backend_type>;
    static_assert(is_dense_matrix<Matrix>::value, "Randomised SVD requires a dense matrix");

    explicit randomised_singular_value_decomposition(std::uint64_t seed_value = 5489)
        : m_rng(seed_value) {}
    void seed(std::uint64_t value) { m_rng.seed(value); }

    void resize(size_type m, size_type n, size_type rank, size_type oversampling = 8)
    {
        const auto d = std::min(m, n);
        if (!m || !n || !rank || rank > d)
            throw std::invalid_argument("Randomised SVD requires 1 <= rank <= min(m,n)");
        const auto ell = rank + std::min(oversampling, d-rank);
        if (m < n) std::swap(m, n);
        m_omega_host.resize(n, ell); m_omega.resize(n, ell);
        m_y.resize(m, ell); m_q.resize(m, ell);
        m_z.resize(n, ell); m_p.resize(n, ell);
        m_b.resize(ell, n); m_uk.resize(ell, rank);
    }

    // The input may be any dense rank 2 tensor with this engine's scalar type and backend,
    // a view onto a tree node's tensor included, and is only read.
    template <typename InMat, typename S>
    typename std::enable_if<is_dense_matrix<InMat>::value, void>::type
    operator()(const InMat &a, S &s, matrix_type &u, matrix_type &vh,
               size_type rank, size_type oversampling = 8, size_type power_iterations = 1)
    {
        static_assert(std::is_same<typename std::remove_cv<typename traits<InMat>::value_type>::type, value_type>::value,
                      "The input must use this engine's scalar type");
        static_assert(std::is_same<typename traits<InMat>::backend_type, backend_type>::value,
                      "The input must use this engine's backend");
        static_assert(std::is_same<typename traits<S>::backend_type, backend_type>::value,
                      "Singular values must use the input backend");
        static_assert(std::is_same<typename traits<S>::value_type, real_type>::value,
                      "Singular values must use the matching real scalar type");
        if (static_cast<const void *>(&u) == static_cast<const void *>(&vh) ||
            (a.buffer() && (static_cast<const void *>(a.buffer()) == static_cast<const void *>(u.buffer()) ||
                            static_cast<const void *>(a.buffer()) == static_cast<const void *>(vh.buffer()))))
            throw std::invalid_argument("Randomised SVD input and outputs must not alias");
        const auto m = a.shape(0), n = a.shape(1);
        resize(m, n, rank, oversampling);
        const bool wide = m < n;
        const auto ell = m_omega.shape(1);
        std::normal_distribution<real_type> normal(0, 1);
        for (size_type i = 0; i < m_omega.shape(0); ++i)
            for (size_type j = 0; j < ell; ++j)
            {
                if constexpr (is_complex<value_type>::value)
                {
                    const real_type re = normal(m_rng), im = normal(m_rng);
                    m_omega_host(i,j) = value_type(re, im) / std::sqrt(real_type(2));
                }
                else { m_omega_host(i,j) = normal(m_rng); }
            }
        m_omega = m_omega_host;
        if (wide) m_y = adjoint(a) * m_omega;
        else m_y = a * m_omega;
        m_ops.orthonormalise(m_y, m_q);
        for (size_type iteration = 0; iteration < power_iterations; ++iteration)
        {
            if (wide) m_z = a * m_q;
            else m_z = adjoint(a) * m_q;
            m_ops.orthonormalise(m_z, m_p);
            if (wide) m_y = adjoint(a) * m_p;
            else m_y = a * m_p;
            m_ops.orthonormalise(m_y, m_q);
        }
        if (wide) m_b = adjoint(m_q) * adjoint(a);
        else m_b = adjoint(m_q) * a;
        m_ops.svd(m_b, m_s, m_ub, m_vhb);
        // Extract leading columns/rows from row-major factors.
        backend_algebra<backend_type>::copy_matrix_subblock(ell, rank,
            m_ub.buffer(), m_ub.shape(1), m_uk.buffer(), rank);
        u.resize(m, rank); vh.resize(rank, n);
        if (wide)
        {
            m_vk.resize(rank, m);
            backend_algebra<backend_type>::copy_matrix_subblock(rank, m,
                m_vhb.buffer(), m, m_vk.buffer(), m);
            u = adjoint(m_vk);
            m_product.resize(n, rank); m_product = m_q * m_uk;
            vh = adjoint(m_product);
        }
        else
        {
            u = m_q * m_uk;
            backend_algebra<backend_type>::copy_matrix_subblock(rank, n,
                m_vhb.buffer(), n, vh.buffer(), n);
        }
        s.resize(rank);
        backend_algebra<backend_type>::copy_matrix_subblock(1, rank,
            m_s.buffer(), rank, s.buffer(), rank);
    }

    // keep_inputs=false permits overwriting, but this range finder needs A throughout the
    // iteration, so both modes preserve it.
    template <typename S>
    void operator()(Matrix &a, S &s, matrix_type &u, matrix_type &vh,
                    size_type rank, size_type oversampling, size_type power_iterations,
                    bool /* keep_inputs */)
    {
        (*this)(static_cast<const Matrix &>(a), s, u, vh, rank, oversampling, power_iterations);
    }

    void clear()
    {
        m_omega_host.clear(); m_omega.clear(); m_y.clear(); m_q.clear();
        m_z.clear(); m_p.clear(); m_b.clear(); m_ub.clear(); m_vhb.clear();
        m_uk.clear(); m_vk.clear(); m_product.clear(); m_s.clear(); m_ops.clear();
    }

private:
    std::mt19937_64 m_rng;
    matrix<value_type, blas_backend> m_omega_host;
    matrix_type m_omega, m_y, m_q, m_z, m_p, m_b, m_ub, m_vhb, m_uk, m_vk, m_product;
    values_type m_s;
    internal::randomised_svd_operations<value_type, backend_type> m_ops;
};
}
#endif
