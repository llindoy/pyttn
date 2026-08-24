/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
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

#include <linalg/linalg.hpp>
#include <linalg/decompositions/matrix_functions/matrix_exponential_pade.hpp>

#include <iostream>
#include <cmath>
#include <complex>
#include <random>

using value_type = std::complex<double>;
using real_type = double;
using backend_type = linalg::blas_backend;
using mat_type = linalg::matrix<value_type, backend_type>;

static int g_failures = 0;

static void check(bool cond, const std::string &msg)
{
    if (!cond)
    {
        std::cerr << "FAILED: " << msg << std::endl;
        ++g_failures;
    }
    else
    {
        std::cout << "passed: " << msg << std::endl;
    }
}

static real_type max_abs_diff(const mat_type &A, const mat_type &B)
{
    real_type m = 0;
    for (size_t i = 0; i < A.shape(0); ++i)
    {
        for (size_t j = 0; j < A.shape(1); ++j)
        {
            real_type d = std::abs(A(i, j) - B(i, j));
            if (d > m)
            {
                m = d;
            }
        }
    }
    return m;
}

static void test_identity_case()
{
    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    mat_type A(3, 3);
    A.fill_zeros();
    mat_type result = pade(A, value_type(0.0, 0.0));

    mat_type I(3, 3);
    I.fill_zeros();
    for (size_t i = 0; i < 3; ++i)
    {
        I(i, i) = value_type(1.0, 0.0);
    }
    check(max_abs_diff(result, I) < 1e-12, "pade: exp(0*A) is the identity matrix");
}

static void test_diagonal_case()
{
    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    mat_type A(3, 3);
    A.fill_zeros();
    value_type d0(0.3, 0.9), d1(-0.2, 1.4), d2(0.05, -0.6);
    A(0, 0) = d0;
    A(1, 1) = d1;
    A(2, 2) = d2;

    value_type scale(0.5, -0.7);
    mat_type result = pade(A, scale);

    mat_type expected(3, 3);
    expected.fill_zeros();
    expected(0, 0) = std::exp(scale * d0);
    expected(1, 1) = std::exp(scale * d1);
    expected(2, 2) = std::exp(scale * d2);

    check(max_abs_diff(result, expected) < 1e-10, "pade: diagonal matrix matches elementwise exp");
}

static void test_nilpotent_case()
{
    // A=[[0,1],[0,0]], exp(t*A) = [[1,t],[0,1]] - exact, closed form,
    // and (unlike the eigendecomposition path) Pade needs no eigenvectors
    // so this exactly-defective Jordan-block case is not a problem here.
    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    mat_type A(2, 2);
    A.fill_zeros();
    A(0, 1) = value_type(1.0, 0.0);

    value_type t(0.7, 0.0);
    mat_type result = pade(A, t);

    mat_type expected(2, 2);
    expected.fill_zeros();
    expected(0, 0) = value_type(1.0, 0.0);
    expected(1, 1) = value_type(1.0, 0.0);
    expected(0, 1) = t;

    check(max_abs_diff(result, expected) < 1e-10, "pade: exactly-defective nilpotent (Jordan block) matrix matches closed form");
}

static void test_rotation_generator()
{
    // A = [[0,-theta],[theta,0]] (skew-symmetric generator), exp(t*A) is a
    // rotation matrix by angle t*theta.
    real_type theta = 1.3;
    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    mat_type A(2, 2);
    A.fill_zeros();
    A(0, 1) = value_type(-theta, 0.0);
    A(1, 0) = value_type(theta, 0.0);

    real_type t = 0.6;
    mat_type result = pade(A, value_type(t, 0.0));

    real_type angle = t * theta;
    mat_type expected(2, 2);
    expected(0, 0) = value_type(std::cos(angle), 0.0);
    expected(0, 1) = value_type(-std::sin(angle), 0.0);
    expected(1, 0) = value_type(std::sin(angle), 0.0);
    expected(1, 1) = value_type(std::cos(angle), 0.0);

    check(max_abs_diff(result, expected) < 1e-10, "pade: rotation generator matches closed form");
}

static void test_near_degenerate_case()
{
    // deliberately reproduces the near-defective small-matrix regime that
    // made MKL's zhseqr non-convergent (see the session's investigation);
    // Pade must handle this cleanly since it never computes eigenvectors.
    value_type a(0.30, 1.20);
    value_type d(0.31, 1.19);
    value_type b(1.0, -0.5);

    mat_type A(2, 2);
    A.fill_zeros();
    A(0, 0) = a;
    A(0, 1) = b;
    A(1, 1) = d;

    value_type t(0.5, -0.9);
    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    mat_type result = pade(A, t);

    // closed form for 2x2 upper triangular [[a,b],[0,d]]
    using std::abs;
    using std::exp;
    value_type phi;
    if (abs(a - d) < 1e-10)
    {
        phi = t * exp(t * a);
    }
    else
    {
        phi = (exp(t * a) - exp(t * d)) / (a - d);
    }
    mat_type expected(2, 2);
    expected.fill_zeros();
    expected(0, 0) = exp(t * a);
    expected(0, 1) = b * phi;
    expected(1, 1) = exp(t * d);

    check(max_abs_diff(result, expected) < 1e-9, "pade: near-degenerate eigenvalue case matches closed form");
}

static void test_larger_random_well_conditioned()
{
    // realistic Krylov-dimension-scale (8x8) random skew-Hermitian
    // generator - cross-check against the eigendecomposition-based
    // approach's own result would require duplicating that machinery, so
    // instead we check the defining property exp(t*A)*exp(-t*A) = I,
    // which any correct exp implementation must satisfy for finite matrices.
    std::mt19937 rng(42);
    std::normal_distribution<real_type> dist(0.0, 1.0);
    size_t n = 8;
    mat_type H(n, n);
    for (size_t i = 0; i < n; ++i)
    {
        H(i, i) = value_type(dist(rng), 0.0);
        for (size_t j = i + 1; j < n; ++j)
        {
            value_type v(dist(rng), dist(rng));
            H(i, j) = v;
            H(j, i) = std::conj(v);
        }
    }

    linalg::pade_matrix_exponential<value_type, backend_type> pade;
    value_type t(0.0, 0.3);
    mat_type expA = pade(H, t);
    mat_type expNegA = pade(H, -t);

    mat_type product = expA * expNegA;
    mat_type I(n, n);
    I.fill_zeros();
    for (size_t i = 0; i < n; ++i)
    {
        I(i, i) = value_type(1.0, 0.0);
    }
    check(max_abs_diff(product, I) < 1e-8, "pade: exp(tA)*exp(-tA)=I for an 8x8 random Hermitian generator");
}

int main()
{
    try
    {
        test_identity_case();
        test_diagonal_case();
        test_nilpotent_case();
        test_rotation_generator();
        test_near_degenerate_case();
        test_larger_random_well_conditioned();

        std::cout << (g_failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << std::endl;
        return g_failures == 0 ? 0 : 1;
    }
    catch (const std::exception &ex)
    {
        logging::error(ex.what());
        return 1;
    }
}
