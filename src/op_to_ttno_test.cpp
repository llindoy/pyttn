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

// Tests for op_to_ttno: decomposing a dense N-body Op into a TTNO laid out on the state's
// own tree.  Three independent checks, in increasing order of how much they pin down:
//
//   * against a dense oracle - the operator embedded over every mode with identity
//     elsewhere, applied to the state's own dense amplitude vector;
//   * against the pre-existing two-body path, which was independently validated long before
//     this code existed, for the ndim <= 2 cases it also handles;
//   * unitarity - a unitary gate must preserve the norm exactly.  A generic random matrix
//     hides leg-permutation and (row,col) transposition errors; a unitary does not.

#include <ttns_lib/ttns.hpp>
#include <ttns_lib/operators/op_to_ttno.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ttnExpression.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>

#include <iostream>
#include <iomanip>
#include <random>
#include <vector>

using namespace ttns;
using T = std::complex<double>;
using backend_type = linalg::blas_backend;

static int failures = 0;

void check(bool ok, const std::string &what)
{
    if (!ok)
    {
        ++failures;
        std::cout << "  FAIL: " << what << std::endl;
    }
}

std::vector<T> dense_state(const ttn<T, backend_type> &A)
{
    linalg::vector<T, backend_type> v;
    to_dense(A, v);
    std::vector<T> out(v.size());
    for (size_t i = 0; i < v.size(); ++i)
    {
        out[i] = v(i);
    }
    return out;
}

// phi = (M on `modes`, identity elsewhere) * psi
std::vector<T> apply_dense(const std::vector<T> &psi, const linalg::matrix<T> &M,
                           const std::vector<size_t> &modes, const std::vector<size_t> &alldims)
{
    size_t n = alldims.size();
    std::vector<size_t> stride(n, 1);
    for (size_t i = n - 1; i-- > 0;)
    {
        stride[i] = stride[i + 1] * alldims[i + 1];
    }
    size_t nact = modes.size();
    std::vector<size_t> adim(nact), astride(nact, 1);
    for (size_t i = 0; i < nact; ++i)
    {
        adim[i] = alldims[modes[i]];
    }
    for (size_t i = nact - 1; i-- > 0;)
    {
        astride[i] = astride[i + 1] * adim[i + 1];
    }
    size_t D = 1;
    for (auto d : adim)
    {
        D *= d;
    }

    std::vector<T> phi(psi.size(), T(0));
    std::vector<size_t> digit(n);
    for (size_t in = 0; in < psi.size(); ++in)
    {
        size_t rem = in;
        for (size_t i = 0; i < n; ++i)
        {
            digit[i] = rem / stride[i];
            rem -= digit[i] * stride[i];
        }
        size_t in_a = 0;
        for (size_t i = 0; i < nact; ++i)
        {
            in_a += digit[modes[i]] * astride[i];
        }
        for (size_t out_a = 0; out_a < D; ++out_a)
        {
            T c = M(out_a, in_a);
            if (c == T(0))
            {
                continue;
            }
            size_t o = out_a, out = in;
            for (size_t i = 0; i < nact; ++i)
            {
                size_t dg = o / astride[i];
                o -= dg * astride[i];
                out += (dg - digit[modes[i]]) * stride[modes[i]];
            }
            phi[out] += c * psi[in];
        }
    }
    return phi;
}

double maxdiff(const std::vector<T> &a, const std::vector<T> &b)
{
    if (a.size() != b.size())
    {
        return 1e30;
    }
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

void run(const std::string &label, ntree<size_t> topology, size_t N, const std::vector<size_t> &modes,
         std::mt19937 &rng)
{

    std::vector<size_t> alldims(N, 2);
    std::normal_distribution<double> nd(0, 1);

    ttn<T, backend_type> A(topology);
    int seed = 17;
    A.set_seed(seed);
    A.random();
    A.normalise();
    std::vector<T> psi = dense_state(A);

    size_t D = 1;
    std::vector<size_t> mdims;
    for (auto m : modes)
    {
        D *= alldims[m];
        mdims.push_back(alldims[m]);
    }
    linalg::matrix<T> M(D, D);
    for (size_t i = 0; i < D; ++i)
    {
        for (size_t j = 0; j < D; ++j)
        {
            M(i, j) = T(nd(rng), nd(rng));
        }
    }
    Op<T, backend_type> op(M, modes, mdims);

    std::vector<bool> active;
    auto W = op_to_ttno<T, backend_type>(op, A, op_ttno_options<T>(), &active);

    ttnExpression<T, backend_type> expr;
    expr += sop_ttn_contraction<ttn<T, backend_type>>(W, A);
    ttn<T, backend_type> B;
    expr.evaluate(B);

    std::vector<T> got = dense_state(B);
    std::vector<T> want = apply_dense(psi, M, modes, alldims);
    double err = maxdiff(got, want);

    size_t nact = 0;
    for (bool b : active)
    {
        nact += b ? 1 : 0;
    }

    std::cout << std::setw(28) << std::left << label << " modes={";
    for (size_t i = 0; i < modes.size(); ++i)
    {
        std::cout << modes[i] << (i + 1 < modes.size() ? "," : "");
    }
    std::cout << "} active=" << nact << "/" << active.size()
              << " err=" << std::scientific << std::setprecision(3) << err << std::endl;
    check(err < 1e-10, label + ": application does not match the dense oracle");
}


// Compare the new ttno path against the existing (independently validated) two-body path.
void run_vs_legacy(const std::string &label, ntree<size_t> topology, size_t N,
                   const std::vector<size_t> &modes, std::mt19937 &rng)
{
    std::vector<size_t> alldims(N, 2);
    std::normal_distribution<double> nd(0, 1);

    size_t D = 1;
    std::vector<size_t> mdims;
    for (auto m : modes) { D *= alldims[m]; mdims.push_back(alldims[m]); }
    linalg::matrix<T> M(D, D);
    for (size_t i = 0; i < D; ++i) { for (size_t j = 0; j < D; ++j) { M(i, j) = T(nd(rng), nd(rng)); } }
    Op<T, backend_type> op(M, modes, mdims);

    int seed = 23;
    ttn<T, backend_type> A(topology);
    A.set_seed(seed); A.random(); A.normalise();

    // legacy in-place path
    ttn<T, backend_type> L(A);
    L.apply_operator(op);
    std::vector<T> got_legacy = dense_state(L);

    // new ttno path
    auto W = op_to_ttno<T, backend_type>(op, A);
    ttnExpression<T, backend_type> expr;
    expr += sop_ttn_contraction<ttn<T, backend_type>>(W, A);
    ttn<T, backend_type> B;
    expr.evaluate(B);
    std::vector<T> got_new = dense_state(B);

    double err = maxdiff(got_legacy, got_new);
    std::cout << std::setw(28) << std::left << label << " err(new vs legacy)=" << std::scientific
              << std::setprecision(3) << err << std::endl;
    check(err < 1e-10, label + ": ttno path disagrees with the existing two-body path");
}

// A unitary gate must preserve the norm exactly - catches leg permutation and (s,s')
// transposition errors that a generic random matrix hides.
void run_unitary(const std::string &label, ntree<size_t> topology, size_t N,
                 const std::vector<size_t> &modes, std::mt19937 &rng)
{
    std::vector<size_t> alldims(N, 2);
    std::normal_distribution<double> nd(0, 1);
    size_t D = 1;
    std::vector<size_t> mdims;
    for (auto m : modes) { D *= alldims[m]; mdims.push_back(alldims[m]); }

    // Haar-ish unitary via QR of a random complex matrix
    linalg::matrix<T> G(D, D);
    for (size_t i = 0; i < D; ++i) { for (size_t j = 0; j < D; ++j) { G(i, j) = T(nd(rng), nd(rng)); } }
    // Gram-Schmidt the columns
    for (size_t j = 0; j < D; ++j)
    {
        for (size_t k = 0; k < j; ++k)
        {
            T dot(0);
            for (size_t i = 0; i < D; ++i) { dot += std::conj(G(i, k)) * G(i, j); }
            for (size_t i = 0; i < D; ++i) { G(i, j) -= dot * G(i, k); }
        }
        double nrm = 0;
        for (size_t i = 0; i < D; ++i) { nrm += std::norm(G(i, j)); }
        nrm = std::sqrt(nrm);
        for (size_t i = 0; i < D; ++i) { G(i, j) /= nrm; }
    }
    Op<T, backend_type> op(G, modes, mdims);

    int seed = 31;
    ttn<T, backend_type> A(topology);
    A.set_seed(seed); A.random(); A.normalise();
    std::vector<T> psi = dense_state(A);
    double n0 = 0; for (auto &v : psi) { n0 += std::norm(v); }

    auto W = op_to_ttno<T, backend_type>(op, A);
    ttnExpression<T, backend_type> expr;
    expr += sop_ttn_contraction<ttn<T, backend_type>>(W, A);
    ttn<T, backend_type> B;
    expr.evaluate(B);
    std::vector<T> phi = dense_state(B);
    double n1 = 0; for (auto &v : phi) { n1 += std::norm(v); }

    std::cout << std::setw(28) << std::left << label << " |psi|^2=" << std::fixed << std::setprecision(12)
              << n0 << " -> " << n1 << std::endl;
    check(std::abs(n1 - n0) < 1e-10, label + ": a unitary gate did not preserve the norm");
}

int main()
{
    std::mt19937 rng(5);

    std::vector<size_t> d8(8, 2), d6(6, 2), d4(4, 2);

    auto mps8 = ntree_builder<size_t>::mps_tree(d8, size_t(32));
    auto mps4 = ntree_builder<size_t>::mps_tree(d4, size_t(16));
    // balanced binary trees, written out directly: leaves carry their physical dimension,
    // internal nodes their bond dimension
    ntree<size_t> bal4("(1(8(2))(8(2))(8(2))(8(2)))");
    ntree<size_t> bal4b("(1(8(8(2))(8(2)))(8(8(2))(8(2))))");
    ntree<size_t> bal8("(1(16(8(8(2))(8(2)))(8(8(2))(8(2))))(16(8(8(2))(8(2)))(8(8(2))(8(2)))))");

    std::cout << "--- one body ---" << std::endl;
    run("mps8 1-body", mps8, 8, {3}, rng);
    run("bal8 1-body", bal8, 8, {5}, rng);

    std::cout << "--- two body ---" << std::endl;
    run("mps4 adjacent", mps4, 4, {0, 1}, rng);
    run("mps4 distant", mps4, 4, {0, 3}, rng);
    run("bal4 flat cross-branch", bal4, 4, {1, 2}, rng);
    run("bal4 deep cross-branch", bal4b, 4, {1, 2}, rng);
    run("bal4 deep distant", bal4b, 4, {0, 3}, rng);
    run("bal8 distant", bal8, 8, {0, 5}, rng);
    run("mps8 distant", mps8, 8, {1, 6}, rng);

    std::cout << "--- three and more ---" << std::endl;
    run("bal4 3-body", bal4, 4, {0, 1, 2}, rng);
    run("bal4 4-body", bal4, 4, {0, 1, 2, 3}, rng);
    run("bal8 3-body", bal8, 8, {1, 2, 6}, rng);
    run("bal8 4-body spread", bal8, 8, {0, 3, 4, 7}, rng);
    run("mps8 3-body", mps8, 8, {2, 4, 7}, rng);
    run("mps8 5-body", mps8, 8, {0, 1, 4, 5, 7}, rng);

    std::cout << "--- new path vs existing two-body path ---" << std::endl;
    run_vs_legacy("mps4 legacy {0,1}", mps4, 4, {0, 1}, rng);
    run_vs_legacy("mps4 legacy {0,3}", mps4, 4, {0, 3}, rng);
    run_vs_legacy("mps8 legacy {1,6}", mps8, 8, {1, 6}, rng);
    run_vs_legacy("bal8 legacy {0,5}", bal8, 8, {0, 5}, rng);
    run_vs_legacy("bal4b legacy {1,2}", bal4b, 4, {1, 2}, rng);
    run_vs_legacy("mps8 legacy 1-body", mps8, 8, {4}, rng);

    std::cout << "--- unitarity ---" << std::endl;
    run_unitary("mps8 unitary 2-body", mps8, 8, {2, 5}, rng);
    run_unitary("bal8 unitary 3-body", bal8, 8, {1, 2, 6}, rng);
    run_unitary("mps8 unitary 4-body", mps8, 8, {0, 3, 5, 6}, rng);

    if (failures == 0)
    {
        std::cout << "\nALL PASSED" << std::endl;
    }
    else
    {
        std::cout << "\n" << failures << " FAILURES" << std::endl;
    }
    return failures == 0 ? 0 : 1;
}
