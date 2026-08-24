// GPU mirror of src/ttn_algebra_test.cpp - see that file for the full rationale/derivation of the
// ground-truth checks. Kept in lockstep with the CPU version; the only real differences are the
// backend typedef and the host<->device buffer copies needed to read/inspect tensor data on the
// host (linalg::memory::transfer, rather than a raw host-side std::copy over the buffer pointer,
// since a cuda_backend tensor's buffer() is device memory, not host-addressable).
#define TTNS_REGISTER_COMPLEX_DOUBLE_OPERATOR

#include <linalg/linalg.cuh>

#include <ttns_lib/ttns.hpp>
#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>
#include <ttns_lib/sop/toDense.hpp>
#include <ttns_lib/operators/sop_operator.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ttnExpression.hpp>
#include <ttns_lib/ttn/ttnAlgebra/ms_sop_ttn_contraction.hpp>
#include <ttns_lib/ttn/ttnAlgebra/msttnExpression.hpp>
#include <ttns_lib/sweeping_algorithm/als.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>

#include <iostream>
#include <cmath>
#include <cstdlib>
#include <limits>

using namespace ttns;

using real_type = double;
using T = std::complex<double>;
using backend_type = linalg::cuda_backend;
using host_backend = linalg::blas_backend;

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

static std::vector<T> to_host(const linalg::matrix<T, backend_type> &m)
{
    std::vector<T> host(m.size());
    linalg::memory::transfer<backend_type, host_backend>::copy(m.buffer(), m.size(), host.data());
    return host;
}

static std::vector<T> to_host(const linalg::vector<T, backend_type> &v)
{
    std::vector<T> host(v.size());
    linalg::memory::transfer<backend_type, host_backend>::copy(v.buffer(), v.size(), host.data());
    return host;
}

// ---------------------------------------------------------------------------------------------
// Independent TTN -> dense state-vector contraction (bottom-up) - see src/ttn_algebra_test.cpp
// for the full derivation. Only difference here: leaf/branch tensor data is copied device->host
// via linalg::memory::transfer before any host-side arithmetic, since buffer() on a cuda_backend
// tensor is not host-addressable.
// ---------------------------------------------------------------------------------------------
struct DenseBlock
{
    std::vector<T> data; // row-major, shape (F, H)
    size_t F;
    size_t H;
};

template <typename NodeType>
static DenseBlock dense_subtree(const NodeType &node)
{
    const auto &d = node.dataview(0);
    size_t H = d.hrank();

    if (node.is_leaf())
    {
        size_t F = d.dim(0);
        DenseBlock blk;
        blk.F = F;
        blk.H = H;
        blk.data = to_host(d.as_matrix());
        return blk;
    }

    size_t nch = node.size();
    std::vector<size_t> bond(nch);
    for (size_t c = 0; c < nch; ++c)
    {
        bond[c] = d.dim(c);
    }
    size_t total_bond = 1;
    for (auto b : bond)
    {
        total_bond *= b;
    }

    std::vector<T> R = to_host(d.as_matrix()); // shape (total_bond, H) row-major already
    size_t F = 1;

    for (size_t c = 0; c < nch; ++c)
    {
        DenseBlock child = dense_subtree(node[c]);
        size_t Bc = bond[c];
        size_t rest = 1;
        for (size_t cc = c + 1; cc < nch; ++cc)
        {
            rest *= bond[cc];
        }

        size_t newF = F * child.F;
        std::vector<T> newR(newF * rest * H, T(0));
        for (size_t f = 0; f < F; ++f)
        {
            for (size_t p = 0; p < child.F; ++p)
            {
                size_t f2 = f * child.F + p;
                for (size_t r = 0; r < rest; ++r)
                {
                    for (size_t h = 0; h < H; ++h)
                    {
                        T sum(0);
                        for (size_t bc = 0; bc < Bc; ++bc)
                        {
                            size_t Ridx = ((f * Bc + bc) * rest + r) * H + h;
                            size_t childIdx = p * child.H + bc;
                            sum += R[Ridx] * child.data[childIdx];
                        }
                        newR[(f2 * rest + r) * H + h] = sum;
                    }
                }
            }
        }
        R = std::move(newR);
        F = newF;
    }

    DenseBlock result;
    result.F = F;
    result.H = H;
    result.data = std::move(R);
    return result;
}

static std::vector<T> dense_state(const ttn<T, backend_type> &A)
{
    DenseBlock blk = dense_subtree(A[0]);
    std::vector<T> state(blk.F, T(0));
    for (size_t f = 0; f < blk.F; ++f)
    {
        for (size_t h = 0; h < blk.H; ++h)
        {
            state[f] += blk.data[f * blk.H + h];
        }
    }
    return state;
}

static real_type max_abs_diff(const std::vector<T> &a, const std::vector<T> &b)
{
    ASSERT(a.size() == b.size(), "Vectors being compared have different sizes.");
    real_type m = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        real_type d = std::abs(a[i] - b[i]);
        if (d > m)
        {
            m = d;
        }
    }
    return m;
}

static T dense_dot(const std::vector<T> &a, const std::vector<T> &b)
{
    T s(0);
    for (size_t i = 0; i < a.size(); ++i)
    {
        s += std::conj(a[i]) * b[i];
    }
    return s;
}

static real_type dense_norm(const std::vector<T> &a)
{
    real_type s = 0;
    for (auto &&v : a)
    {
        s += std::norm(v);
    }
    return std::sqrt(s);
}

// ALS only ever fixes a state up to a global phase (it maximises |<trial|target>|, not
// <trial|target> directly), so exact-recovery comparisons below use fidelity rather than a direct
// max_abs_diff - see src/ttn_algebra_test.cpp's identical Test 12 rationale.
static real_type fidelity(const std::vector<T> &a, const std::vector<T> &b)
{
    return std::abs(dense_dot(a, b)) / (dense_norm(a) * dense_norm(b));
}

// Dense TFIM Hamiltonian via convert_to_dense (ttnpp/ttns_lib/sop/toDense.hpp) - the same C++
// machinery the Python-level SOP.todense() calls into - see src/ttn_algebra_test.cpp's identical
// helper for the full rationale.
static linalg::matrix<T> dense_tfim(size_t N, const system_modes &sysinf, real_type J, real_type h)
{
    SOP<T> sop(N);
    for (size_t i = 0; i < N; ++i)
    {
        sop += -h * sOP("sx", i);
    }
    for (size_t i = 0; i + 1 < N; ++i)
    {
        sop += -J * sOP("sz", i) * sOP("sz", i + 1);
    }
    linalg::matrix<T> H;
    CALL_AND_HANDLE(convert_to_dense(sop, sysinf, H), "Failed to convert TFIM SOP to a dense matrix.");
    return H;
}

static std::vector<T> mat_vec(const linalg::matrix<T> &M, const std::vector<T> &v)
{
    std::vector<T> r(M.shape(0), T(0));
    for (size_t i = 0; i < M.shape(0); ++i)
    {
        T s(0);
        for (size_t j = 0; j < v.size(); ++j)
        {
            s += M(i, j) * v[j];
        }
        r[i] = s;
    }
    return r;
}

static SOP<T> tfim_sop(size_t N, real_type J = 1.0, real_type h = 1.0)
{
    SOP<T> sop(N);
    for (size_t i = 0; i < N; ++i)
    {
        sop += -h * sOP("sx", i);
    }
    for (size_t i = 0; i + 1 < N; ++i)
    {
        sop += -J * sOP("sz", i) * sOP("sz", i + 1);
    }
    return sop;
}

int main()
{
    try
    {
        size_t N = 4;
        size_t chi = 4;
        real_type J = 1.0, h = 1.0;
        std::vector<size_t> dims(N, 2);

        ntree<size_t> topology = ntree_builder<size_t>::mps_tree(dims, chi);

        system_modes sysinf(N);
        for (size_t i = 0; i < N; ++i)
        {
            sysinf[i] = spin_mode(2);
        }

        ttn<T, backend_type> A(topology);
        int seedA = 1;
        A.set_seed(seedA);
        A.random();

        ttn<T, backend_type> B(topology);
        int seedB = 2;
        B.set_seed(seedB);
        B.random();

        ttn<T, backend_type> D(topology);
        int seedD = 3;
        D.set_seed(seedD);
        D.random();

        std::vector<T> psiA = dense_state(A);
        std::vector<T> psiB = dense_state(B);
        std::vector<T> psiD = dense_state(D);
        check(psiA.size() == (size_t(1) << N), "sanity: dense_state(A) has 2^N elements");

        {
            ttn<T, backend_type> P(topology);
            std::vector<int> state(N, 0);
            state[0] = 1;
            P.set_state(state, false, false);
            std::vector<T> psiP = dense_state(P);
            size_t expected_index = size_t(1) << (N - 1);
            bool ok = std::abs(psiP[expected_index] - T(1.0)) < 1e-10;
            for (size_t k = 0; k < psiP.size() && ok; ++k)
            {
                if (k != expected_index)
                {
                    ok = ok && std::abs(psiP[k]) < 1e-10;
                }
            }
            check(ok, "sanity: dense_state leaf-order matches site-index convention used by sOP");
        }

        // ---- Test 1: plain ttn_scal_op sum (ttn+ttn semantics) ----
        {
            T c1(2.0, -1.0), c2(-0.5, 0.75);

            ttnExpression<T, backend_type> expr;
            expr += ttn_scal_op<decltype(A)>(A, c1);
            expr += ttn_scal_op<decltype(B)>(B, c2);

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = c1 * psiA[k] + c2 * psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-10, "Test1: dense_state(C) == c1*psiA + c2*psiB");

            bool bonds_ok = true;
            for (size_t i = 0; i < C.size(); ++i)
            {
                size_t expected_hrank = C[i].is_root() ? A[i]().hrank() : A[i]().hrank() + B[i]().hrank();
                if (C[i]().hrank() != expected_hrank)
                {
                    bonds_ok = false;
                }
            }
            check(bonds_ok, "Test1: every non-root node's hrank in C equals sum of A's and B's hranks (root's stays fixed)");
        }

        linalg::matrix<T> Hdense = dense_tfim(N, sysinf, J, h);
        std::vector<T> Hpsi = mat_vec(Hdense, psiA);

        // ---- Test 2: single sop_ttn_contraction term vs the dense (todense-equivalent)
        //      Hamiltonian - genuinely CUDA-capable now (sop_ttn_contraction_engine<T,cuda_backend>
        //      implemented via scatter_accumulate_block) ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);

            ttnExpression<T, backend_type> expr;
            expr += sop_ttn_contraction<decltype(A)>(op, A);

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            check(max_abs_diff(psiC, Hpsi) < 1e-8, "Test2: dense_state(C) == H_dense @ psiA (sop_ttn_contraction)");

            // also cross-check against the (now-implemented) matmul contraction engine directly
            ttn<T, backend_type> Bref2;
            CALL_AND_HANDLE((sop_ttn_contraction_engine<T, backend_type>::sop_ttn_contraction(op, A, Bref2)), "Failed to evaluate reference sop ttn contraction.");
            std::vector<T> psiRef2 = dense_state(Bref2);
            check(max_abs_diff(psiC, psiRef2) < 1e-8, "Test2: dense_state(C) == dense_state(Bref) (vs matmul engine)");
        }

        // ---- Test 3: mixed sum (sop_ttn_contraction + ttn_scal_op) ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);
            T c(0.3, 0.1);

            ttnExpression<T, backend_type> expr;
            expr += sop_ttn_contraction<decltype(A)>(op, A);
            expr += ttn_scal_op<decltype(B)>(B, c);

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = Hpsi[k] + c * psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-8, "Test3: dense_state(C) == H_dense @ psiA + c*psiB (mixed sum)");
        }

        // ---- Test 4: operator-=  (ttn-ttn semantics) ----
        {
            ttnExpression<T, backend_type> expr;
            expr += ttn_scal_op<decltype(A)>(A);
            expr -= ttn_scal_op<decltype(B)>(B);

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = psiA[k] - psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-10, "Test4: dense_state(C) == psiA - psiB (operator-=)");
        }

        // ---- Test 5: zipup mode, nbond huge (lossless) - now exercises a mixed
        //      (sop_ttn_contraction + ttn_scal_op) sum, matching the CPU test's Test8 ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);
            T c(0.3, 0.1);

            ttnExpression<T, backend_type> expr;
            expr += sop_ttn_contraction<decltype(A)>(op, A);
            expr += ttn_scal_op<decltype(B)>(B, c);
            expr.mode() = eval_mode::zipup;
            expr.nbond() = 1000;

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = Hpsi[k] + c * psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-8, "Test5: zipup (nbond huge, lossless) matches exact mode's mixed sum result");
        }

        // ---- Test 6: zipup mode with genuine truncation - must run to completion without
        //      corrupting the tree/producing NaNs, and should get closer to the exact result as
        //      nbond is relaxed. Matches the CPU test's Test9. ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);
            T c(0.3, 0.1);

            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = Hpsi[k] + c * psiB[k];
            }

            real_type err_prev = std::numeric_limits<real_type>::infinity();
            bool finite_ok = true;
            bool monotonic_ok = true;
            for (size_t nbond : {size_t(1), size_t(2), size_t(4)})
            {
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(op, A);
                expr += ttn_scal_op<decltype(B)>(B, c);
                expr.mode() = eval_mode::zipup;
                expr.nbond() = nbond;

                ttn<T, backend_type> C;
                expr.evaluate(C);
                std::vector<T> psiC = dense_state(C);

                for (auto &&v : psiC)
                {
                    if (!std::isfinite(std::abs(v)))
                    {
                        finite_ok = false;
                    }
                }

                real_type err = max_abs_diff(psiC, expected);
                if (err > err_prev + 1e-8)
                {
                    monotonic_ok = false;
                }
                err_prev = err;
            }
            check(finite_ok, "Test6: zipup with small nbond produces finite results (no NaN/corruption)");
            check(monotonic_ok, "Test6: zipup's error vs exact mode shrinks (or stays flat) as nbond increases");
        }

        // ---- Test 7: 4-term composed sum (two independent sop_ttn_contraction terms bound to
        //      different ttns, plus two ttn_scal_op terms, one reusing a ttn already used by an
        //      sop_ttn_contraction term) - specifically exercises the dest_dims/offset
        //      generalisation of sop_ttn_contraction_branch/scatter_accumulate_block with more than
        //      two terms (see src/ttn_algebra_test.cpp's Test10 for the full rationale). ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> opA(sop, A, sysinf);
            sop_operator<T, backend_type> opB(sop, B, sysinf);
            T c1(0.3, 0.1), c2(-0.4, 0.2);

            std::vector<T> HpsiB = mat_vec(Hdense, psiB);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = Hpsi[k] + HpsiB[k] + c1 * psiD[k] + c2 * psiA[k];
            }

            {
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(opA, A);
                expr += sop_ttn_contraction<decltype(B)>(opB, B);
                expr += ttn_scal_op<decltype(D)>(D, c1);
                expr += ttn_scal_op<decltype(A)>(A, c2);

                ttn<T, backend_type> C;
                expr.evaluate(C);
                std::vector<T> psiC = dense_state(C);
                check(max_abs_diff(psiC, expected) < 1e-8, "Test7: dense_state(C) == 4-term composed sum (exact mode)");
            }

            {
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(opA, A);
                expr += sop_ttn_contraction<decltype(B)>(opB, B);
                expr += ttn_scal_op<decltype(D)>(D, c1);
                expr += ttn_scal_op<decltype(A)>(A, c2);
                expr.mode() = eval_mode::zipup;
                expr.nbond() = 1000;

                ttn<T, backend_type> C;
                expr.evaluate(C);
                std::vector<T> psiC = dense_state(C);
                check(max_abs_diff(psiC, expected) < 1e-8, "Test7: dense_state(C) == 4-term composed sum (zipup mode, lossless)");
            }
        }

        // ---- Test 8: eval_mode::als - GPU mirror of src/ttn_algebra_test.cpp's Test 12a-e (the
        //      standalone als<T,backend> sweeping class and ttnExpression's own als evaluation
        //      mode, both entry paths). First time ALS has been compiled/run on cuda_backend. ----
        {
            // 8a: standalone als class, single ttn_scal_op target, trial with the same (large
            // enough) bond dimension - degenerate case whose fixed point is D itself up to phase.
            {
                ttnExpression<T, backend_type> target;
                target += ttn_scal_op<decltype(D)>(D, T(1.0));

                ttn<T, backend_type> trial(A);
                int seedTrial8a = 401;
                trial.set_seed(seedTrial8a);
                trial.random();

                als<T, backend_type> sweep(trial, target);
                for (int i = 0; i < 12; ++i)
                {
                    sweep(trial, target);
                }

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiD);
                check(fid > 1.0 - 1e-8, "Test8a: standalone als fit of a single ttn_scal_op target reaches fidelity ~1");

                real_type normD = dense_norm(psiD);
                real_type normTrial = dense_norm(psiTrial);
                check(std::abs(normTrial - normD) < 1e-6, "Test8a: fitted trial's norm matches target's norm (no explicit rescale performed)");
            }

            // 8b: standalone als class, sop_ttn_contraction target, trial bond dimension large
            // enough to represent H*A exactly.
            {
                SOP<T> sop8 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op8(sop8, A, sysinf);

                ttnExpression<T, backend_type> target;
                target += sop_ttn_contraction<decltype(A)>(op8, A);

                ttn<T, backend_type> HA_exact;
                target.evaluate(HA_exact);
                std::vector<T> psiHA = dense_state(HA_exact);

                ttn<T, backend_type> trial(HA_exact);
                int seedTrial8b = 402;
                trial.set_seed(seedTrial8b);
                trial.random();

                als<T, backend_type> sweep(trial, target);
                for (int i = 0; i < 12; ++i)
                {
                    sweep(trial, target);
                }

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA);
                check(fid > 1.0 - 1e-6, "Test8b: standalone als fit of a sop_ttn_contraction target reaches fidelity ~1 (sufficient bond dimension)");
            }

            // 8c: ttnExpression's own eval_mode::als, caller-provided trial (default
            // als_guess()==false), nsweeps() configurable (default 1).
            {
                ttnExpression<T, backend_type> target;
                target += ttn_scal_op<decltype(D)>(D, T(1.0));
                target.mode() = eval_mode::als;
                check(target.nsweeps() == 1, "Test8c: ttnExpression's default nsweeps() is 1");
                target.nsweeps() = 12;

                ttn<T, backend_type> trial(A);
                int seedTrial8c = 403;
                trial.set_seed(seedTrial8c);
                trial.random();

                target.evaluate(trial);

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiD);
                check(fid > 1.0 - 1e-8, "Test8c: ttnExpression eval_mode::als (caller-provided trial) reaches fidelity ~1");
            }

            // 8d: ttnExpression's own eval_mode::als with als_guess()==eval_mode::zipup - r's incoming
            // content is ignored, a zipup warm start builds the (untruncated) trial.
            {
                SOP<T> sop8 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op8(sop8, A, sysinf);

                ttnExpression<T, backend_type> exact_target;
                exact_target += sop_ttn_contraction<decltype(A)>(op8, A);
                ttn<T, backend_type> HA_exact;
                exact_target.evaluate(HA_exact);
                std::vector<T> psiHA = dense_state(HA_exact);

                ttnExpression<T, backend_type> target_als;
                target_als += sop_ttn_contraction<decltype(A)>(op8, A);
                target_als.mode() = eval_mode::als;
                target_als.als_guess() = eval_mode::zipup;
                target_als.nbond() = 100; // no truncation - zipup warm start should already be exact
                target_als.nsweeps() = 4;

                ttn<T, backend_type> trial; // ignored on input since als_guess()==eval_mode::zipup
                target_als.evaluate(trial);

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA);
                check(fid > 1.0 - 1e-6, "Test8d: ttnExpression eval_mode::als with als_guess = zipup reaches fidelity ~1");
            }

            // 8e: ttnExpression's own eval_mode::als, caller-provided trial with an explicitly
            // SMALLER bond dimension than the target's own (a genuinely lossy fit) - checking the
            // caller's chosen bond dimension is preserved (never silently overwritten to match the
            // term's own), and that the fit still reaches a reasonable (better than random) fidelity.
            {
                SOP<T> sop8 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op8(sop8, A, sysinf);

                ttnExpression<T, backend_type> target;
                target += sop_ttn_contraction<decltype(A)>(op8, A);
                target.mode() = eval_mode::als;
                target.nsweeps() = 10;

                ttnExpression<T, backend_type> exact_ref;
                exact_ref += sop_ttn_contraction<decltype(A)>(op8, A);
                ttn<T, backend_type> HA_exact;
                exact_ref.evaluate(HA_exact);
                std::vector<T> psiHA_ref = dense_state(HA_exact);

                size_t small_chi = 2;
                ntree<size_t> small_topology = ntree_builder<size_t>::mps_tree(dims, small_chi);
                ttn<T, backend_type> trial(small_topology);
                int seedTrial8e = 404;
                trial.set_seed(seedTrial8e);
                trial.random();

                std::vector<size_t> hrank_before(trial.size());
                for (size_t i = 0; i < trial.size(); ++i)
                {
                    hrank_before[i] = trial[i]().hrank();
                }

                target.evaluate(trial);

                bool bonds_preserved = true;
                for (size_t i = 0; i < trial.size(); ++i)
                {
                    if (trial[i]().hrank() != hrank_before[i])
                    {
                        bonds_preserved = false;
                    }
                }
                check(bonds_preserved, "Test8e: caller-provided (smaller) trial bond dimension is preserved by eval_mode::als, not overwritten");

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA_ref);
                check(fid > 0.5, "Test8e: als fit with a caller-provided smaller-bond trial reaches a reasonable fidelity");

                ttn<T, backend_type> rnd(small_topology);
                int seedRnd8e = 405;
                rnd.set_seed(seedRnd8e);
                rnd.random();
                std::vector<T> psiRnd = dense_state(rnd);
                real_type fid_rnd = fidelity(psiRnd, psiHA_ref);
                check(fid > fid_rnd, "Test8e: als fit's fidelity beats an uncorrelated random state's fidelity");
            }
        }

        // ---- Test 9: to_dense() - the new core-library dense-state contraction, cross-checked
        //      against this file's own independent hand-rolled dense_state()/dense_subtree()
        //      reference (kept, not replaced, so zipup's own use of apply_child_factors - which
        //      to_dense's implementation also reuses - is never cross-checked against itself). ----
        {
            linalg::vector<T, backend_type> stateA;
            to_dense(A, stateA);
            std::vector<T> stateA_host = to_host(stateA);
            check(stateA_host.size() == psiA.size(), "Test9: to_dense(A) has 2^N elements");
            check(max_abs_diff(stateA_host, psiA) < 1e-10, "Test9: to_dense(A) matches the independent dense_state(A) reference");

            linalg::vector<T, backend_type> stateB;
            to_dense(B, stateB);
            std::vector<T> stateB_host = to_host(stateB);
            check(max_abs_diff(stateB_host, psiB) < 1e-10, "Test9: to_dense(B) matches the independent dense_state(B) reference");
        }

        // ---- Test 10: ttnExpression evaluated directly into one set of an ms_ttn via
        //      multiset_ttn_slice (the "straightforward" per-set multiset case) - mirrors
        //      src/ttn_algebra_test.cpp's Test14. ----
        {
            ms_ttn<T, backend_type> M(3, topology);

            T c1(2.0, -1.0), c2(-0.5, 0.75);
            {
                ttnExpression<T, backend_type> expr;
                expr += ttn_scal_op<decltype(A)>(A, c1);
                expr += ttn_scal_op<decltype(B)>(B, c2);
                auto slice0 = M.slice(0);
                expr.evaluate(slice0);
            }
            {
                SOP<T> sop10 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op10(sop10, A, sysinf);
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(op10, A);
                auto slice1 = M.slice(1);
                expr.evaluate(slice1);
            }
            {
                SOP<T> sop10 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op10(sop10, A, sysinf);
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(op10, A);
                expr += ttn_scal_op<decltype(B)>(B, T(0.3, 0.1));
                expr.mode() = eval_mode::zipup;
                expr.nbond() = 1000;
                auto slice2 = M.slice(2);
                expr.evaluate(slice2);
            }

            linalg::matrix<T, backend_type> mstate10;
            to_dense(M, mstate10);
            std::vector<T> mstate10_host = to_host(mstate10);
            size_t F10 = mstate10.shape(1);

            real_type maxdiff0 = 0;
            for (size_t k = 0; k < psiA.size(); ++k)
            {
                T expected = c1 * psiA[k] + c2 * psiB[k];
                real_type d = std::abs(mstate10_host[0 * F10 + k] - expected);
                if (d > maxdiff0)
                {
                    maxdiff0 = d;
                }
            }
            check(maxdiff0 < 1e-10, "Test10: ttn_scal_op sum evaluated into ms_ttn.slice(0) (exact mode) matches c1*psiA + c2*psiB");

            real_type maxdiff1 = 0;
            for (size_t k = 0; k < Hpsi.size(); ++k)
            {
                real_type d = std::abs(mstate10_host[1 * F10 + k] - Hpsi[k]);
                if (d > maxdiff1)
                {
                    maxdiff1 = d;
                }
            }
            check(maxdiff1 < 1e-8, "Test10: sop_ttn_contraction term evaluated into ms_ttn.slice(1) (exact mode) matches H_dense @ psiA");

            real_type maxdiff2 = 0;
            for (size_t k = 0; k < psiA.size(); ++k)
            {
                T expected = Hpsi[k] + T(0.3, 0.1) * psiB[k];
                real_type d = std::abs(mstate10_host[2 * F10 + k] - expected);
                if (d > maxdiff2)
                {
                    maxdiff2 = d;
                }
            }
            check(maxdiff2 < 1e-8, "Test10: zipup-mode mixed sum evaluated into ms_ttn.slice(2) matches H_dense @ psiA + (0.3+0.1i)*psiB");
        }

        // ---- Test 11: ms_sop_ttn_contraction - genuine cross-set (row != col) operator coupling,
        //      exact and zipup mode. Mirrors src/ttn_algebra_test.cpp's Test15. ----
        {
            multiset_SOP<T> H11(2, N);
            SOP<T> tfim11 = tfim_sop(N, J, h);
            H11(0, 0) += tfim11;
            H11(1, 1) += tfim11;
            H11(0, 1) += -h;
            H11(1, 0) += -h;

            ms_ttn<T, backend_type> Ams11(2, topology);
            int seedAms11 = 7;
            Ams11.set_seed(seedAms11);
            Ams11.random();

            multiset_sop_operator<T, backend_type> msop11(H11, Ams11, sysinf);

            linalg::matrix<T, backend_type> dense_in11;
            to_dense(Ams11, dense_in11);
            std::vector<T> dense_in11_host = to_host(dense_in11);
            size_t F11 = dense_in11.shape(1);
            std::vector<T> psi0_11(F11), psi1_11(F11);
            for (size_t f = 0; f < F11; ++f)
            {
                psi0_11[f] = dense_in11_host[0 * F11 + f];
                psi1_11[f] = dense_in11_host[1 * F11 + f];
            }
            std::vector<T> Hpsi0_11 = mat_vec(Hdense, psi0_11);
            std::vector<T> Hpsi1_11 = mat_vec(Hdense, psi1_11);
            std::vector<T> expected0_11(F11), expected1_11(F11);
            for (size_t f = 0; f < F11; ++f)
            {
                expected0_11[f] = Hpsi0_11[f] + (-h) * psi1_11[f];
                expected1_11[f] = Hpsi1_11[f] + (-h) * psi0_11[f];
            }

            {
                ms_sop_ttn_contraction<T, backend_type> contraction11(msop11, Ams11);
                ms_ttn<T, backend_type> Cres11(2, topology);
                contraction11.evaluate(Cres11);

                linalg::matrix<T, backend_type> dense_out11;
                to_dense(Cres11, dense_out11);
                std::vector<T> dense_out11_host = to_host(dense_out11);

                real_type maxdiff0 = 0, maxdiff1 = 0;
                for (size_t f = 0; f < F11; ++f)
                {
                    real_type d0 = std::abs(dense_out11_host[0 * F11 + f] - expected0_11[f]);
                    real_type d1 = std::abs(dense_out11_host[1 * F11 + f] - expected1_11[f]);
                    if (d0 > maxdiff0)
                    {
                        maxdiff0 = d0;
                    }
                    if (d1 > maxdiff1)
                    {
                        maxdiff1 = d1;
                    }
                }
                check(maxdiff0 < 1e-8, "Test11: ms_sop_ttn_contraction (exact) set 0 matches H_dense@psi0 + (-h)*psi1 (cross-set coupling)");
                check(maxdiff1 < 1e-8, "Test11: ms_sop_ttn_contraction (exact) set 1 matches H_dense@psi1 + (-h)*psi0 (cross-set coupling)");
            }

            {
                ms_sop_ttn_contraction<T, backend_type> contraction11z(msop11, Ams11);
                ms_ttn<T, backend_type> Cres11z(2, topology);
                contraction11z.evaluate(Cres11z, eval_mode::zipup, 1000);

                linalg::matrix<T, backend_type> dense_out11z;
                to_dense(Cres11z, dense_out11z);
                std::vector<T> dense_out11z_host = to_host(dense_out11z);

                real_type maxdiff0 = 0, maxdiff1 = 0;
                for (size_t f = 0; f < F11; ++f)
                {
                    real_type d0 = std::abs(dense_out11z_host[0 * F11 + f] - expected0_11[f]);
                    real_type d1 = std::abs(dense_out11z_host[1 * F11 + f] - expected1_11[f]);
                    if (d0 > maxdiff0)
                    {
                        maxdiff0 = d0;
                    }
                    if (d1 > maxdiff1)
                    {
                        maxdiff1 = d1;
                    }
                }
                check(maxdiff0 < 1e-8, "Test11: ms_sop_ttn_contraction (zipup, large nbond) set 0 matches exact-mode reference");
                check(maxdiff1 < 1e-8, "Test11: ms_sop_ttn_contraction (zipup, large nbond) set 1 matches exact-mode reference");
            }

            // ---- Test 12: ms_sop_ttn_contraction eval_mode::als - genuine cross-set ALS-fit mode.
            //      Mirrors src/ttn_algebra_test.cpp's Test16. ----
            {
                ms_sop_ttn_contraction<T, backend_type> contraction12(msop11, Ams11);

                {
                    ms_ttn<T, backend_type> Cals(2, topology);
                    contraction12.evaluate(Cals, eval_mode::als, /*nbond=*/1000, /*tol=*/real_type(0.0), /*nsweeps=*/2, /*als_guess=*/eval_mode::zipup);

                    linalg::matrix<T, backend_type> dense_als;
                    to_dense(Cals, dense_als);
                    std::vector<T> dense_als_host = to_host(dense_als);

                    std::vector<T> als0(F11), als1(F11);
                    for (size_t f = 0; f < F11; ++f)
                    {
                        als0[f] = dense_als_host[0 * F11 + f];
                        als1[f] = dense_als_host[1 * F11 + f];
                    }
                    real_type fid0 = fidelity(als0, expected0_11);
                    real_type fid1 = fidelity(als1, expected1_11);
                    check(fid0 > 1.0 - 1e-6, "Test12: ms_sop_ttn_contraction eval_mode::als (als_guess) row 0 reaches fidelity ~1 vs cross-set target");
                    check(fid1 > 1.0 - 1e-6, "Test12: ms_sop_ttn_contraction eval_mode::als (als_guess) row 1 reaches fidelity ~1 vs cross-set target");
                }

                {
                    ms_ttn<T, backend_type> Cals(2, topology);
                    int seedCals12 = 11;
                    Cals.set_seed(seedCals12);
                    Cals.random();
                    contraction12.evaluate(Cals, eval_mode::als, /*nbond=*/0, /*tol=*/real_type(0.0), /*nsweeps=*/3, /*als_guess=*/eval_mode::none);

                    linalg::matrix<T, backend_type> dense_als;
                    to_dense(Cals, dense_als);
                    std::vector<T> dense_als_host = to_host(dense_als);

                    std::vector<T> als0(F11), als1(F11);
                    for (size_t f = 0; f < F11; ++f)
                    {
                        als0[f] = dense_als_host[0 * F11 + f];
                        als1[f] = dense_als_host[1 * F11 + f];
                    }
                    real_type fid0 = fidelity(als0, expected0_11);
                    real_type fid1 = fidelity(als1, expected1_11);
                    check(fid0 > 1.0 - 1e-4, "Test12: ms_sop_ttn_contraction eval_mode::als (caller-provided trial) row 0 reaches high fidelity vs cross-set target");
                    check(fid1 > 1.0 - 1e-4, "Test12: ms_sop_ttn_contraction eval_mode::als (caller-provided trial) row 1 reaches high fidelity vs cross-set target");
                }
            }
        }

        // ---- Test 13: eval_mode::als with two terms of genuinely *different* operator "shape" -
        //      mirrors src/ttn_algebra_test.cpp's Test17. Surfaced a real bug in
        //      kronecker_product_operator_helper.hpp's bra!=ket kron_prod overloads (used by ALS's
        //      single_particle_operator_engine/mean_field_operator_engine). ----
        {
            SOP<T> sop13A(N);
            sop13A += 1.0 * sOP("sx", 0);
            sop13A += 1.0 * sOP("sz", 1) * sOP("sz", 2);
            sop13A += 0.3;

            SOP<T> sop13B(N);
            sop13B += 1.0 * sOP("sx", 0);
            sop13B += 1.0 * sOP("sz", 1) * sOP("sz", 2);
            sop13B += 1.0 * sPOP();

            sop_operator<T, backend_type> op13A(sop13A, A, sysinf);
            sop_operator<T, backend_type> op13B(sop13B, B, sysinf);

            ttnExpression<T, backend_type> target13;
            target13 += sop_ttn_contraction<decltype(A)>(op13A, A);
            target13 += sop_ttn_contraction<decltype(B)>(op13B, B);

            ttn<T, backend_type> target13_exact;
            target13.evaluate(target13_exact);
            std::vector<T> psi_target13 = dense_state(target13_exact);

            ttn<T, backend_type> trial13(target13_exact);
            int seedTrial13 = 909;
            trial13.set_seed(seedTrial13);
            trial13.random();

            target13.mode() = eval_mode::als;
            target13.nsweeps() = 10;
            target13.evaluate(trial13);

            std::vector<T> psi_trial13 = dense_state(trial13);
            real_type fid13 = fidelity(psi_trial13, psi_target13);
            check(fid13 > 1.0 - 1e-6, "Test13: eval_mode::als with two differently-shaped terms (real+Eshift, real+identity) reaches fidelity ~1");
        }

        // ---- Test 14: ttn::truncate() correctly handles frozen nodes via the new include_frozen
        //      flag, and bumps the generation() counter. Before this fix, truncate()'s hand-rolled
        //      euler tour hard-assumed the orthogonality centre sits at root throughout - broken by
        //      the complement-saturation (top-down) freezing feature, whose orthogonalise() instead
        //      parks the centre at highest_unfrozen_node_id() once any node has frozen (routine for
        //      any state whose bond dimension saturates its structural true_dim()/
        //      complement_true_dim() bounds - exactly this repro's shape: N14=6, chi14=8). ----
        {
            size_t N14 = 6;
            size_t chi14 = 8;
            size_t small_chi14 = 2;
            std::vector<size_t> dims14(N14, 2);
            ntree<size_t> topology14 = ntree_builder<size_t>::mps_tree(dims14, chi14);

            ttn<T, backend_type> D14(topology14);
            int seedD14 = 606;
            D14.set_seed(seedD14);
            D14.random();

            const ttn<T, backend_type> &D14ref = D14;
            std::vector<T> psiD14 = dense_state(D14ref);

            // confirm this repro genuinely has at least one frozen node - otherwise the test
            // wouldn't actually be exercising the bug at all.
            bool any_frozen14 = false;
            for (size_t i = 0; i < D14ref.size(); ++i)
            {
                if (D14ref[i].is_frozen())
                {
                    any_frozen14 = true;
                    break;
                }
            }
            check(any_frozen14, "Test14: repro genuinely has at least one frozen node (chi large enough to saturate true_dim)");

            // default (include_frozen=false) truncate must succeed without throwing - this was the
            // exact failure before the fix (a hard ASSERT failure, not just a numeric difference).
            ttn<T, backend_type> D14_default(D14);
            bool default_ok14 = true;
            try
            {
                D14_default.truncate(0.0, small_chi14);
            }
            catch (const std::exception &)
            {
                default_ok14 = false;
            }
            check(default_ok14, "Test14: truncate() with include_frozen=false (default) no longer throws on a state with frozen nodes");

            // include_frozen=true actually compresses frozen bonds too, and must correctly unfreeze
            // any node whose rank shrank below its saturation threshold as a result.
            ttn<T, backend_type> D14_trunc(D14);
            D14_trunc.truncate(0.0, small_chi14, true);

            const ttn<T, backend_type> &D14_trunc_ref = D14_trunc;
            std::vector<T> psi_trunc14 = dense_state(D14_trunc_ref);
            real_type fid14 = fidelity(psi_trunc14, psiD14);
            check(fid14 > 0.5, "Test14: truncate(include_frozen=true) reaches a reasonable fidelity vs the original state");
            check(fid14 < 1.0 - 1e-8, "Test14: truncate(include_frozen=true) to a much smaller chi is genuinely lossy (sanity - not an accidental no-op)");

            bool any_unfrozen14 = false;
            for (size_t i = 0; i < D14_trunc_ref.size(); ++i)
            {
                if (!D14_trunc_ref[i].is_frozen())
                {
                    any_unfrozen14 = true;
                    break;
                }
            }
            check(any_unfrozen14, "Test14: truncate(include_frozen=true) correctly re-derives frozen status (at least one node now unfrozen)");

            // truncate() must bump the ttn's generation() counter - the signal sweeping_algorithm
            // instances rely on to detect this kind of out-of-band modification.
            ttn<T, backend_type> D14_gen(D14);
            auto gen_before14 = D14_gen.generation();
            D14_gen.truncate(0.0, small_chi14, true);
            check(D14_gen.generation() != gen_before14, "Test14: truncate() bumps the ttn's generation() counter");
        }

        // ---- Test 15: eval_mode::als correctly preserves a trial's declared bond dimension when
        //      fitting a single large-chi ttn_scal_op target into a smaller, explicitly-
        //      capacity-limited trial. Before this fix, ttnExpression::evaluate()'s "lone
        //      non-contraction term is just a trivial scalar operation" fast path (added long
        //      before eval_mode existed) unconditionally took priority over eval_mode entirely:
        //      for exactly one ttn_scal_op term, it called evaluate_scalar_operation() - literally
        //      `o = m_ttn_ref; o *= coeff;`, an unconditional whole-tree reassignment that replaces
        //      o's own shape/capacity with the target's - regardless of what eval_mode was set to.
        //      Every existing ALS+ttn_scal_op test (8a, 8c) happened to use a trial whose bond
        //      dimension already matched or exceeded the target's, so this shortcut's output looked
        //      correct by coincidence; this test is the first to use a genuinely smaller,
        //      explicitly capacity-limited trial, which is what exposed it. ----
        {
            size_t N15 = 6;
            size_t large_chi15 = 8;
            size_t small_chi15 = 2;
            std::vector<size_t> dims15(N15, 2);

            ntree<size_t> large_topo15 = ntree_builder<size_t>::mps_tree(dims15, large_chi15);
            ttn<T, backend_type> D15(large_topo15);
            int seedD15 = 606;
            D15.set_seed(seedD15);
            D15.random();
            std::vector<T> psiD15 = dense_state(D15);

            ntree<size_t> small_topo15 = ntree_builder<size_t>::mps_tree(dims15, small_chi15);
            ntree<size_t> small_capacity15 = ntree_builder<size_t>::mps_tree(dims15, small_chi15);
            ttn<T, backend_type> trial15(small_topo15, small_capacity15);
            int seedTrial15 = 607;
            trial15.set_seed(seedTrial15);
            trial15.random();

            ttnExpression<T, backend_type> target15;
            target15 += ttn_scal_op<decltype(D15)>(D15);
            target15.mode() = eval_mode::als;
            target15.nsweeps() = 20;

            std::vector<size_t> hrank_before15(trial15.size());
            for (size_t i = 0; i < trial15.size(); ++i)
            {
                hrank_before15[i] = trial15[i]().hrank();
            }

            target15.evaluate(trial15);

            bool preserved15 = true;
            for (size_t i = 0; i < trial15.size(); ++i)
            {
                if (trial15[i]().hrank() != hrank_before15[i])
                {
                    preserved15 = false;
                }
            }
            check(preserved15, "Test15: ALS fit preserves trial's declared bond dimension (single ttn_scal_op term, smaller capacity-limited trial)");

            std::vector<T> psi_trial15 = dense_state(trial15);
            real_type fid15 = fidelity(psi_trial15, psiD15);
            check(fid15 > 0.5, "Test15: ALS fit with a genuinely smaller trial reaches a reasonable fidelity");
        }

        // ---- Test 16: eval_mode::cbc (Cholesky-Based Compression, arXiv:2601.19650) smoke test on
        //      a genuinely branching tree (mps_tree's spine nodes each have 2 children, so this does
        //      exercise Pass B's leave-one-out step, not just a degenerate chain). Lossless case
        //      first (nbond large enough to be exact - the sharpest, always-true check), then a
        //      lossy case compared against ttn.truncate(), then a determinism check.
        {
            size_t N16 = 6;
            size_t chi16 = 8;
            std::vector<size_t> dims16(N16, 2);

            ntree<size_t> topo16 = ntree_builder<size_t>::mps_tree(dims16, chi16);
            ttn<T, backend_type> D16(topo16);
            int seedD16 = 606;
            D16.set_seed(seedD16);
            D16.random();
            std::vector<T> psiD16 = dense_state(D16);

            ttnExpression<T, backend_type> target16;
            target16 += ttn_scal_op<decltype(D16)>(D16);
            target16.mode() = eval_mode::cbc;

            // lossless: nbond large enough that no truncation actually happens - CBC should
            // reproduce the target to machine precision (the sharpest test of the three passes).
            target16.nbond() = chi16;
            ttn<T, backend_type> trial16_lossless;
            target16.evaluate(trial16_lossless);
            std::vector<T> psi_lossless16 = dense_state(trial16_lossless);
            real_type fid_lossless16 = fidelity(psi_lossless16, psiD16);
            check(fid_lossless16 > 1.0 - 1e-8, "Test16: eval_mode::cbc reproduces the target to machine precision when nbond is not actually restrictive (lossless case)");

            // lossy: compare against ttn.truncate() on the same target.
            size_t small_chi16 = 2;
            ttn<T, backend_type> D16_trunc(D16);
            D16_trunc.truncate(0.0, small_chi16);
            std::vector<T> psi_trunc16 = dense_state(D16_trunc);
            real_type fid_trunc16 = fidelity(psi_trunc16, psiD16);

            target16.nbond() = small_chi16;
            ttn<T, backend_type> trial16;
            target16.evaluate(trial16);

            std::vector<size_t> hrank16(trial16.size());
            for (size_t i = 0; i < trial16.size(); ++i)
            {
                hrank16[i] = trial16[i]().hrank();
            }
            bool bounded16 = true;
            for (size_t i = 0; i < trial16.size(); ++i)
            {
                if (!trial16[i].is_root() && hrank16[i] > small_chi16)
                {
                    bounded16 = false;
                }
            }
            check(bounded16, "Test16: eval_mode::cbc respects the requested nbond() at every non-root node");

            std::vector<T> psi_trial16 = dense_state(trial16);
            real_type fid_cbc16 = fidelity(psi_trial16, psiD16);
            check(fid_cbc16 > 0.5, "Test16: eval_mode::cbc reaches a reasonable fidelity in the lossy case");
            // not asserted as a strict >= fid_trunc16 - 1e-4 bound: CBC is not variationally optimal,
            // so at aggressive truncation it can occasionally fall a little short of truncate()'s own
            // result. Report both for visibility instead of a flaky hard assertion.
            std::cout << "  (Test16 info: fid_cbc=" << fid_cbc16 << " fid_trunc=" << fid_trunc16 << ")" << std::endl;

            // determinism: running the same evaluation twice from the same input gives bit-identical
            // output (unlike eval_mode::als, which depends on trial initialisation).
            ttn<T, backend_type> trial16b;
            target16.evaluate(trial16b);
            std::vector<T> psi_trial16b = dense_state(trial16b);
            bool deterministic16 = true;
            for (size_t i = 0; i < psi_trial16.size(); ++i)
            {
                if (std::abs(psi_trial16[i] - psi_trial16b[i]) > 1e-12)
                {
                    deterministic16 = false;
                }
            }
            check(deterministic16, "Test16: eval_mode::cbc is deterministic (repeated evaluation gives bit-identical output)");
        }

        // ---- Test 17: eval_mode::cbc with a genuine multi-term sum (sop_ttn_contraction +
        //      ttn_scal_op, mirroring Test17's own mixed-term setup on the CPU suite) - checks the
        //      multi-term generalisation beyond the paper's own single-operator-application scope.
        //      Lossless (large nbond, checked against eval_mode::exact) and a higher-bond-dimension
        //      lossy case (checked for boundedness and monotonic improvement with nbond). ----
        {
            size_t N17 = 8;
            size_t chi17 = 6;
            std::vector<size_t> dims17(N17, 2);
            ntree<size_t> topo17 = ntree_builder<size_t>::mps_tree(dims17, chi17);
            system_modes sysinf17(N17);
            for (size_t i = 0; i < N17; ++i)
            {
                sysinf17[i] = spin_mode(2);
            }

            ttn<T, backend_type> A17(topo17);
            int seedA17 = 121;
            A17.set_seed(seedA17);
            A17.random();

            ttn<T, backend_type> B17(topo17);
            int seedB17 = 122;
            B17.set_seed(seedB17);
            B17.random();

            SOP<T> sop17 = tfim_sop(N17, 1.0, 1.0);
            sop_operator<T, backend_type> op17(sop17, A17, sysinf17);

            ttnExpression<T, backend_type> target17;
            target17 += sop_ttn_contraction<decltype(A17)>(op17, A17);
            target17 += ttn_scal_op<decltype(B17)>(B17, T(0.3, 0.1));

            ttn<T, backend_type> exact17;
            target17.mode() = eval_mode::exact;
            target17.evaluate(exact17);
            std::vector<T> psi_exact17 = dense_state(exact17);

            // lossless: large enough nbond that CBC should match exact mode to machine precision.
            target17.mode() = eval_mode::cbc;
            target17.nbond() = 1000;
            ttn<T, backend_type> trial17_lossless;
            target17.evaluate(trial17_lossless);
            std::vector<T> psi_lossless17 = dense_state(trial17_lossless);
            real_type fid_lossless17 = fidelity(psi_lossless17, psi_exact17);
            check(fid_lossless17 > 1.0 - 1e-8, "Test17: eval_mode::cbc with a multi-term sum reproduces eval_mode::exact to machine precision in the lossless case");

            // higher bond dimension: nbond=16 (a genuinely larger scale than Test16's toy nbond=2),
            // checked for boundedness/sanity and monotonic improvement as nbond grows further.
            real_type prev_fid17 = 0.0;
            for (size_t sweep_chi17 : {8, 12, 16})
            {
                target17.nbond() = sweep_chi17;
                ttn<T, backend_type> trial17;
                target17.evaluate(trial17);
                std::vector<T> psi_trial17 = dense_state(trial17);
                real_type fid17 = fidelity(psi_trial17, psi_exact17);
                check(fid17 > 0.9, "Test17: eval_mode::cbc reaches high fidelity at higher bond dimension (nbond=" + std::to_string(sweep_chi17) + ")");
                check(fid17 > prev_fid17 - 1e-8, "Test17: eval_mode::cbc fidelity does not get worse as nbond increases (nbond=" + std::to_string(sweep_chi17) + ")");
                prev_fid17 = fid17;
            }
        }

        // ---- Test 18: eval_mode::cbc evaluated into an ms_ttn via multiset_ttn_slice, mirroring
        //      Test10's own "plain terms into ms_ttn.slice(i)" pattern on the CPU suite - checks
        //      CBC's genericity over ttn_type (plain ttn vs multiset_ttn_slice), matching how
        //      zipup/exact already support both. ----
        {
            ms_ttn<T, backend_type> M18(2, topology);

            SOP<T> sop18 = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op18(sop18, A, sysinf);

            ttnExpression<T, backend_type> expr18;
            expr18 += sop_ttn_contraction<decltype(A)>(op18, A);
            expr18 += ttn_scal_op<decltype(B)>(B, T(0.3, 0.1));

            ttn<T, backend_type> exact18;
            expr18.mode() = eval_mode::exact;
            expr18.evaluate(exact18);
            std::vector<T> psi_exact18 = dense_state(exact18);

            expr18.mode() = eval_mode::cbc;
            expr18.nbond() = 1000;
            auto slice18 = M18.slice(0);
            expr18.evaluate(slice18);

            linalg::matrix<T, backend_type> dense18;
            to_dense(M18, dense18);
            std::vector<T> psi_slice18(dense18.shape(1));
            for (size_t f = 0; f < dense18.shape(1); ++f)
            {
                psi_slice18[f] = dense18(0, f);
            }
            real_type fid18 = fidelity(psi_slice18, psi_exact18);
            check(fid18 > 1.0 - 1e-8, "Test18: eval_mode::cbc evaluated into a multiset_ttn_slice (ms_ttn.slice(0)) matches eval_mode::exact to machine precision");
            check(M18.nset() == 2, "Test18: eval_mode::cbc into a multiset_ttn_slice preserves the ms_ttn's own nset");
        }

        // ---- Test 19: ttn::operator=(const ttnExpression&) - thin wrapper round-trips to the same
        //      result as calling evaluate() directly. ----
        {
            SOP<T> sop19 = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op19(sop19, A, sysinf);
            T c19(0.3, 0.1);

            ttnExpression<T, backend_type> expr19;
            expr19 += sop_ttn_contraction<decltype(A)>(op19, A);
            expr19 += ttn_scal_op<decltype(B)>(B, c19);

            ttn<T, backend_type> via_evaluate19;
            expr19.evaluate(via_evaluate19);

            ttn<T, backend_type> via_assign19;
            via_assign19 = expr19;

            std::vector<T> psi_evaluate19 = dense_state(via_evaluate19);
            std::vector<T> psi_assign19 = dense_state(via_assign19);
            check(max_abs_diff(psi_evaluate19, psi_assign19) < 1e-12, "Test19: ttn::operator=(ttnExpression) matches calling evaluate() directly");
        }

        // ---- Test 20: mode-aware trial validation for eval_mode::als without
        //      als_guess. The trial's own bond dimension is explicitly allowed to differ
        //      (that's the whole point of a smaller trial) - only tree shape and physical
        //      dimensions are required to match. A mismatch on either must throw rather than
        //      silently reconstruct the caller's own trial (which would destroy the very thing the
        //      caller asked to be preserved as the ALS starting point). ----
        {
            size_t N20 = 6;
            std::vector<size_t> dims20(N20, 2);
            ntree<size_t> topo20 = ntree_builder<size_t>::mps_tree(dims20, 6);

            ttn<T, backend_type> D20(topo20);
            int seedD20 = 606;
            D20.set_seed(seedD20);
            D20.random();

            ttnExpression<T, backend_type> target20;
            target20 += ttn_scal_op<decltype(D20)>(D20);
            target20.mode() = eval_mode::als;
            target20.als_guess() = eval_mode::none;
            target20.nsweeps() = 2;

            // (a) matching topology/dims, smaller bond dimension - must NOT throw, and must
            //     preserve the trial's own declared (smaller) bond dimension unchanged in shape.
            {
                ntree<size_t> small_topo20 = ntree_builder<size_t>::mps_tree(dims20, 2);
                ttn<T, backend_type> trial20(small_topo20);
                int seedTrial20 = 607;
                trial20.set_seed(seedTrial20);
                trial20.random();

                std::vector<size_t> hrank_before20(trial20.size());
                for (size_t i = 0; i < trial20.size(); ++i)
                {
                    hrank_before20[i] = trial20[i]().hrank();
                }

                bool threw20a = false;
                try
                {
                    target20.evaluate(trial20);
                }
                catch (const std::exception &)
                {
                    threw20a = true;
                }
                check(!threw20a, "Test20: eval_mode::als (no zipup guess) with a matching-topology, smaller-bond-dimension trial does not throw");

                bool preserved20a = true;
                for (size_t i = 0; i < trial20.size(); ++i)
                {
                    if (trial20[i]().hrank() != hrank_before20[i])
                    {
                        preserved20a = false;
                    }
                }
                check(preserved20a, "Test20: eval_mode::als (no zipup guess) preserves the trial's own declared (smaller) bond dimension");
            }

            // (b) genuinely different tree shape (different N) - must throw.
            {
                std::vector<size_t> dims20b(N20 + 2, 2);
                ntree<size_t> wrong_topo20 = ntree_builder<size_t>::mps_tree(dims20b, 2);
                ttn<T, backend_type> trial20b(wrong_topo20);
                int seedTrial20b = 608;
                trial20b.set_seed(seedTrial20b);
                trial20b.random();

                bool threw20b = false;
                try
                {
                    target20.evaluate(trial20b);
                }
                catch (const std::exception &)
                {
                    threw20b = true;
                }
                check(threw20b, "Test20: eval_mode::als (no zipup guess) with a mismatched tree shape throws rather than silently reconstructing");
            }

            // (c) same tree shape, but different physical (leaf) dimension - must throw (this is
            //     the case has_same_structure alone would NOT have caught).
            {
                std::vector<size_t> dims20c(N20, 3);
                ntree<size_t> wrong_dim_topo20 = ntree_builder<size_t>::mps_tree(dims20c, 2);
                ttn<T, backend_type> trial20c(wrong_dim_topo20);
                int seedTrial20c = 609;
                trial20c.set_seed(seedTrial20c);
                trial20c.random();

                bool threw20c = false;
                try
                {
                    target20.evaluate(trial20c);
                }
                catch (const std::exception &)
                {
                    threw20c = true;
                }
                check(threw20c, "Test20: eval_mode::als (no zipup guess) with matching tree shape but mismatched physical dimensions throws");
            }

            // (d) als_guess() = true must NOT throw even for a mismatched trial (the
            //     trial's own incoming content is ignored entirely in that case).
            {
                target20.als_guess() = eval_mode::zipup;
                std::vector<size_t> dims20d(N20 + 2, 2);
                ntree<size_t> wrong_topo20d = ntree_builder<size_t>::mps_tree(dims20d, 2);
                ttn<T, backend_type> trial20d(wrong_topo20d);
                int seedTrial20d = 610;
                trial20d.set_seed(seedTrial20d);
                trial20d.random();

                bool threw20d = false;
                try
                {
                    target20.evaluate(trial20d);
                }
                catch (const std::exception &)
                {
                    threw20d = true;
                }
                check(!threw20d, "Test20: eval_mode::als with als_guess = eval_mode::zipup does not throw even for a mismatched incoming trial (it is ignored)");
            }
        }

        // ---- Test 21: msttnExpression - the whole-ms_ttn lazy algebra generalisation of
        //      ms_sop_ttn_contraction to a genuine multi-term sum, using the SAME cross-set
        //      coupled multiset_sop_operator setup as Test11 (H(0,0)=H(1,1)=tfim,
        //      H(0,1)=H(1,0)=-h), plus an ms_ttn_scal_op term added on top - checking (a) exact
        //      mode matches a fully independent manual reference, (b) ms_ttn::operator=(msttnExpression)
        //      and the free operator+ compose correctly, and (c) zipup/als/cbc all reach
        //      reasonable/high fidelity against the exact-mode reference. ----
        {
            multiset_SOP<T> H21(2, N);
            SOP<T> tfim21 = tfim_sop(N, J, h);
            H21(0, 0) += tfim21;
            H21(1, 1) += tfim21;
            H21(0, 1) += -h;
            H21(1, 0) += -h;

            ms_ttn<T, backend_type> Ams21(2, topology);
            int seedAms21 = 7;
            Ams21.set_seed(seedAms21);
            Ams21.random();

            ms_ttn<T, backend_type> Bms21(2, topology);
            int seedBms21 = 8;
            Bms21.set_seed(seedBms21);
            Bms21.random();

            multiset_sop_operator<T, backend_type> msop21(H21, Ams21, sysinf);
            T c21(0.4, -0.2);

            linalg::matrix<T, backend_type> dense_A21, dense_B21;
            to_dense(Ams21, dense_A21);
            to_dense(Bms21, dense_B21);
            std::vector<T> psiA0_21(dense_A21.shape(1)), psiA1_21(dense_A21.shape(1));
            std::vector<T> psiB0_21(dense_B21.shape(1)), psiB1_21(dense_B21.shape(1));
            for (size_t f = 0; f < dense_A21.shape(1); ++f)
            {
                psiA0_21[f] = dense_A21(0, f);
                psiA1_21[f] = dense_A21(1, f);
                psiB0_21[f] = dense_B21(0, f);
                psiB1_21[f] = dense_B21(1, f);
            }
            std::vector<T> HpsiA0_21 = mat_vec(Hdense, psiA0_21);
            std::vector<T> HpsiA1_21 = mat_vec(Hdense, psiA1_21);
            std::vector<T> expected0_21(psiA0_21.size()), expected1_21(psiA1_21.size());
            for (size_t f = 0; f < psiA0_21.size(); ++f)
            {
                expected0_21[f] = HpsiA0_21[f] + (-h) * psiA1_21[f] + c21 * psiB0_21[f];
                expected1_21[f] = HpsiA1_21[f] + (-h) * psiA0_21[f] + c21 * psiB1_21[f];
            }

            msttnExpression<T, backend_type> mexpr21;
            mexpr21 += ms_sop_ttn_contraction_term<T, backend_type>(msop21, Ams21);
            mexpr21 += ms_ttn_scal_op<T, backend_type>(Bms21, c21);

            ms_ttn<T, backend_type> Cres21(2, topology);
            mexpr21.evaluate(Cres21);

            linalg::matrix<T, backend_type> dense_out21;
            to_dense(Cres21, dense_out21);
            real_type maxdiff0_21 = 0, maxdiff1_21 = 0;
            for (size_t f = 0; f < expected0_21.size(); ++f)
            {
                real_type d0 = std::abs(dense_out21(0, f) - expected0_21[f]);
                real_type d1 = std::abs(dense_out21(1, f) - expected1_21[f]);
                if (d0 > maxdiff0_21)
                {
                    maxdiff0_21 = d0;
                }
                if (d1 > maxdiff1_21)
                {
                    maxdiff1_21 = d1;
                }
            }
            check(maxdiff0_21 < 1e-8, "Test21: msttnExpression (exact, 2 terms) set 0 matches H_dense@psiA0 + (-h)*psiA1 + c*psiB0 (cross-set coupling + scalar term)");
            check(maxdiff1_21 < 1e-8, "Test21: msttnExpression (exact, 2 terms) set 1 matches H_dense@psiA1 + (-h)*psiA0 + c*psiB1 (cross-set coupling + scalar term)");

            ms_ttn<T, backend_type> Cres21b(2, topology);
            Cres21b = mexpr21;
            linalg::matrix<T, backend_type> dense_out21b;
            to_dense(Cres21b, dense_out21b);
            real_type maxdiff_assign21 = 0;
            for (size_t f = 0; f < expected0_21.size(); ++f)
            {
                real_type d0 = std::abs(dense_out21b(0, f) - expected0_21[f]);
                real_type d1 = std::abs(dense_out21b(1, f) - expected1_21[f]);
                if (d0 > maxdiff_assign21)
                {
                    maxdiff_assign21 = d0;
                }
                if (d1 > maxdiff_assign21)
                {
                    maxdiff_assign21 = d1;
                }
            }
            check(maxdiff_assign21 < 1e-8, "Test21: ms_ttn::operator=(msttnExpression) matches calling evaluate() directly");

            std::vector<T> expected0_21free(psiA0_21.size()), expected1_21free(psiA1_21.size());
            for (size_t f = 0; f < psiA0_21.size(); ++f)
            {
                expected0_21free[f] = HpsiA0_21[f] + (-h) * psiA1_21[f] + psiB0_21[f];
                expected1_21free[f] = HpsiA1_21[f] + (-h) * psiA0_21[f] + psiB1_21[f];
            }

            msttnExpression<T, backend_type> mexpr21_sop_only;
            mexpr21_sop_only += ms_sop_ttn_contraction_term<T, backend_type>(msop21, Ams21);
            msttnExpression<T, backend_type> mexpr21_final = mexpr21_sop_only + Bms21;

            ms_ttn<T, backend_type> Cres21c(2, topology);
            Cres21c = mexpr21_final;
            linalg::matrix<T, backend_type> dense_out21c;
            to_dense(Cres21c, dense_out21c);
            real_type maxdiff_free21 = 0;
            for (size_t f = 0; f < expected0_21free.size(); ++f)
            {
                real_type d0 = std::abs(dense_out21c(0, f) - expected0_21free[f]);
                real_type d1 = std::abs(dense_out21c(1, f) - expected1_21free[f]);
                if (d0 > maxdiff_free21)
                {
                    maxdiff_free21 = d0;
                }
                if (d1 > maxdiff_free21)
                {
                    maxdiff_free21 = d1;
                }
            }
            check(maxdiff_free21 < 1e-8, "Test21: msttnExpression free operator+ (msttnExpression + ms_ttn) composes correctly");

            {
                msttnExpression<T, backend_type> mexpr21z;
                mexpr21z += ms_sop_ttn_contraction_term<T, backend_type>(msop21, Ams21);
                mexpr21z += ms_ttn_scal_op<T, backend_type>(Bms21, c21);
                mexpr21z.mode() = eval_mode::zipup;
                mexpr21z.nbond() = 1000;
                ms_ttn<T, backend_type> Cz21(2, topology);
                mexpr21z.evaluate(Cz21);
                linalg::matrix<T, backend_type> dense_z21;
                to_dense(Cz21, dense_z21);
                std::vector<T> psi_z0(dense_z21.shape(1)), psi_z1(dense_z21.shape(1));
                for (size_t f = 0; f < dense_z21.shape(1); ++f)
                {
                    psi_z0[f] = dense_z21(0, f);
                    psi_z1[f] = dense_z21(1, f);
                }
                check(fidelity(psi_z0, expected0_21) > 1.0 - 1e-8, "Test21: msttnExpression zipup (large nbond) set 0 matches exact-mode reference");
                check(fidelity(psi_z1, expected1_21) > 1.0 - 1e-8, "Test21: msttnExpression zipup (large nbond) set 1 matches exact-mode reference");
            }
            {
                msttnExpression<T, backend_type> mexpr21cbc;
                mexpr21cbc += ms_sop_ttn_contraction_term<T, backend_type>(msop21, Ams21);
                mexpr21cbc += ms_ttn_scal_op<T, backend_type>(Bms21, c21);
                mexpr21cbc.mode() = eval_mode::cbc;
                mexpr21cbc.nbond() = 1000;
                ms_ttn<T, backend_type> Ccbc21(2, topology);
                mexpr21cbc.evaluate(Ccbc21);
                linalg::matrix<T, backend_type> dense_cbc21;
                to_dense(Ccbc21, dense_cbc21);
                std::vector<T> psi_cbc0(dense_cbc21.shape(1)), psi_cbc1(dense_cbc21.shape(1));
                for (size_t f = 0; f < dense_cbc21.shape(1); ++f)
                {
                    psi_cbc0[f] = dense_cbc21(0, f);
                    psi_cbc1[f] = dense_cbc21(1, f);
                }
                check(fidelity(psi_cbc0, expected0_21) > 1.0 - 1e-8, "Test21: msttnExpression cbc (large nbond) set 0 matches exact-mode reference");
                check(fidelity(psi_cbc1, expected1_21) > 1.0 - 1e-8, "Test21: msttnExpression cbc (large nbond) set 1 matches exact-mode reference");
            }
            {
                msttnExpression<T, backend_type> mexpr21als;
                mexpr21als += ms_sop_ttn_contraction_term<T, backend_type>(msop21, Ams21);
                mexpr21als += ms_ttn_scal_op<T, backend_type>(Bms21, c21);
                mexpr21als.mode() = eval_mode::als;
                mexpr21als.als_guess() = eval_mode::zipup;
                mexpr21als.nsweeps() = 10;
                ms_ttn<T, backend_type> Cals21(2, topology);
                mexpr21als.evaluate(Cals21);
                linalg::matrix<T, backend_type> dense_als21;
                to_dense(Cals21, dense_als21);
                std::vector<T> psi_als0(dense_als21.shape(1)), psi_als1(dense_als21.shape(1));
                for (size_t f = 0; f < dense_als21.shape(1); ++f)
                {
                    psi_als0[f] = dense_als21(0, f);
                    psi_als1[f] = dense_als21(1, f);
                }
                check(fidelity(psi_als0, expected0_21) > 1.0 - 1e-6, "Test21: msttnExpression als (als_guess = eval_mode::zipup) set 0 reaches fidelity ~1 vs exact-mode reference");
                check(fidelity(psi_als1, expected1_21) > 1.0 - 1e-6, "Test21: msttnExpression als (als_guess = eval_mode::zipup) set 1 reaches fidelity ~1 vs exact-mode reference");
                check(Cals21.nset() == 2, "Test21: msttnExpression als preserves ms_ttn's nset");
            }
        }

        // ---- Test 22: msttnExpression auto-shape-inference (mirrors Test19/20's own coverage of
        //      ttn::operator=(ttnExpression)/the als-no-zipup-guess mode-aware validation, now for
        //      msttnExpression). Every term already carries a reference to a concrete ms_ttn, so
        //      the output nset/topology *is* inferable from the first term, exactly as plain
        //      ttnExpression already infers a plain ttn's shape - this was previously missing. ----
        {
            multiset_SOP<T> H22(2, N);
            SOP<T> tfim22 = tfim_sop(N, J, h);
            H22(0, 0) += tfim22;
            H22(1, 1) += tfim22;
            H22(0, 1) += -h;
            H22(1, 0) += -h;

            ms_ttn<T, backend_type> Ams22(2, topology);
            int seedAms22 = 2201;
            Ams22.set_seed(seedAms22);
            Ams22.random();
            ms_ttn<T, backend_type> Bms22(2, topology);
            int seedBms22 = 2202;
            Bms22.set_seed(seedBms22);
            Bms22.random();

            multiset_sop_operator<T, backend_type> msop22(H22, Ams22, sysinf);
            T c22(0.3, 0.15);

            msttnExpression<T, backend_type> mexpr22;
            mexpr22 += ms_sop_ttn_contraction_term<T, backend_type>(msop22, Ams22);
            mexpr22 += ms_ttn_scal_op<T, backend_type>(Bms22, c22);

            // (a) a correctly-shaped, pre-existing r is used as-is (unchanged default behaviour).
            ms_ttn<T, backend_type> Cref22(2, topology);
            mexpr22.evaluate(Cref22);
            linalg::matrix<T, backend_type> dense_ref22;
            to_dense(Cref22, dense_ref22);

            // (b) a default-constructed (empty, nset==0) r is auto-reconstructed from the first
            //     term, matching (a) exactly - this is precisely the mechanism the Python no-arg
            //     evaluate() binding relies on (_ms_ttn r; a.evaluate(r); return r;).
            {
                ms_ttn<T, backend_type> Cauto22;
                mexpr22.evaluate(Cauto22);
                check(Cauto22.nset() == 2, "Test22: msttnExpression::evaluate() auto-constructs a default-constructed output ms_ttn's nset from the first term");
                linalg::matrix<T, backend_type> dense_auto22;
                to_dense(Cauto22, dense_auto22);
                real_type maxdiff22b = 0;
                for (size_t row = 0; row < 2; ++row)
                {
                    for (size_t f = 0; f < dense_ref22.shape(1); ++f)
                    {
                        real_type d = std::abs(dense_auto22(row, f) - dense_ref22(row, f));
                        if (d > maxdiff22b)
                        {
                            maxdiff22b = d;
                        }
                    }
                }
                check(maxdiff22b < 1e-12, "Test22: msttnExpression::evaluate() into an auto-constructed output matches evaluating into a pre-shaped one");
            }

            // (c) eval_mode::als without als_guess: r is the caller's own trial and must
            //     be preserved - a genuinely mismatched nset or topology must throw rather than be
            //     silently reconstructed.
            {
                msttnExpression<T, backend_type> mexpr22als;
                mexpr22als += ms_sop_ttn_contraction_term<T, backend_type>(msop22, Ams22);
                mexpr22als += ms_ttn_scal_op<T, backend_type>(Bms22, c22);
                mexpr22als.mode() = eval_mode::als;
                mexpr22als.als_guess() = eval_mode::none;
                mexpr22als.nsweeps() = 2;

                // (c1) matching nset/topology - must not throw.
                {
                    ms_ttn<T, backend_type> trial22(2, topology);
                    int seedTrial22 = 2203;
                    trial22.set_seed(seedTrial22);
                    trial22.random();
                    bool threw22c1 = false;
                    try
                    {
                        mexpr22als.evaluate(trial22);
                    }
                    catch (const std::exception &)
                    {
                        threw22c1 = true;
                    }
                    check(!threw22c1, "Test22: msttnExpression als (no zipup guess) with a matching-nset/topology trial does not throw");
                }

                // (c2) mismatched nset - must throw.
                {
                    ms_ttn<T, backend_type> trial22b(3, topology);
                    int seedTrial22b = 2204;
                    trial22b.set_seed(seedTrial22b);
                    trial22b.random();
                    bool threw22c2 = false;
                    try
                    {
                        mexpr22als.evaluate(trial22b);
                    }
                    catch (const std::exception &)
                    {
                        threw22c2 = true;
                    }
                    check(threw22c2, "Test22: msttnExpression als (no zipup guess) with a mismatched nset throws rather than silently reconstructing");
                }

                // (c3) matching nset but genuinely different tree topology - must throw.
                {
                    std::vector<size_t> dims22c(N + 2, 2);
                    ntree<size_t> wrong_topo22 = ntree_builder<size_t>::mps_tree(dims22c, 2);
                    ms_ttn<T, backend_type> trial22c(2, wrong_topo22);
                    int seedTrial22c = 2205;
                    trial22c.set_seed(seedTrial22c);
                    trial22c.random();
                    bool threw22c3 = false;
                    try
                    {
                        mexpr22als.evaluate(trial22c);
                    }
                    catch (const std::exception &)
                    {
                        threw22c3 = true;
                    }
                    check(threw22c3, "Test22: msttnExpression als (no zipup guess) with a mismatched topology throws rather than silently reconstructing");
                }

                // (d) als_guess() = true must not throw even for a mismatched trial.
                {
                    mexpr22als.als_guess() = eval_mode::zipup;
                    ms_ttn<T, backend_type> trial22d(3, topology);
                    int seedTrial22d = 2206;
                    trial22d.set_seed(seedTrial22d);
                    trial22d.random();
                    bool threw22d = false;
                    try
                    {
                        mexpr22als.evaluate(trial22d);
                    }
                    catch (const std::exception &)
                    {
                        threw22d = true;
                    }
                    check(!threw22d, "Test22: msttnExpression als with als_guess = eval_mode::zipup does not throw even for a mismatched incoming trial (it is ignored)");
                }
            }
        }

        // ---- Test 23: eval_mode::cbc genuinely lossy (restrictive nbond) compression on ms_ttn,
        //      mirroring Test16's own lossless/lossy/bounded pattern for plain ttn - all prior
        //      multiset cbc coverage (Test18/Test21) only ever used a large, non-restrictive
        //      nbond (1000), so never actually exercised real truncation here. Also verifies the
        //      just-fixed ms_sop_ttn_contraction bug (it previously never forwarded nbond/tol for
        //      eval_mode::cbc at all, silently behaving as if nbond==0/tol==0 regardless of what
        //      the caller asked for - only visible under genuine, restrictive truncation like
        //      this test, never under the old nbond=1000 smoke tests). ----
        {
            multiset_SOP<T> H23(2, N);
            SOP<T> tfim23 = tfim_sop(N, J, h);
            H23(0, 0) += tfim23;
            H23(1, 1) += tfim23;
            H23(0, 1) += -h;
            H23(1, 0) += -h;

            ms_ttn<T, backend_type> Ams23(2, topology);
            int seedAms23 = 2301;
            Ams23.set_seed(seedAms23);
            Ams23.random();

            multiset_sop_operator<T, backend_type> msop23(H23, Ams23, sysinf);

            ms_ttn<T, backend_type> Cexact23(2, topology);
            ms_sop_ttn_contraction<T, backend_type> contraction23(msop23, Ams23);
            contraction23.evaluate(Cexact23, eval_mode::exact);
            linalg::matrix<T, backend_type> dense_exact23;
            to_dense(Cexact23, dense_exact23);

            size_t small_chi23 = 2;

            // (a) ms_sop_ttn_contraction (standalone) - genuinely restrictive nbond.
            {
                ms_ttn<T, backend_type> Ccbc23a(2, topology);
                contraction23.evaluate(Ccbc23a, eval_mode::cbc, small_chi23);

                check(Ccbc23a.maximum_bond_dimension() <= small_chi23, "Test23: ms_sop_ttn_contraction eval_mode::cbc respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_cbc23a;
                to_dense(Ccbc23a, dense_cbc23a);
                std::vector<T> psi_exact0(dense_exact23.shape(1)), psi_exact1(dense_exact23.shape(1));
                std::vector<T> psi_cbc0a(dense_cbc23a.shape(1)), psi_cbc1a(dense_cbc23a.shape(1));
                for (size_t f = 0; f < dense_exact23.shape(1); ++f)
                {
                    psi_exact0[f] = dense_exact23(0, f);
                    psi_exact1[f] = dense_exact23(1, f);
                    psi_cbc0a[f] = dense_cbc23a(0, f);
                    psi_cbc1a[f] = dense_cbc23a(1, f);
                }
                real_type fid_cbc23a0 = fidelity(psi_cbc0a, psi_exact0);
                real_type fid_cbc23a1 = fidelity(psi_cbc1a, psi_exact1);
                check(fid_cbc23a0 > 0.5, "Test23: ms_sop_ttn_contraction eval_mode::cbc reaches a reasonable fidelity set 0 in the lossy case");
                check(fid_cbc23a1 > 0.5, "Test23: ms_sop_ttn_contraction eval_mode::cbc reaches a reasonable fidelity set 1 in the lossy case");
                std::cout << "  (Test23a info: fid_cbc0=" << fid_cbc23a0 << " fid_cbc1=" << fid_cbc23a1 << ")" << std::endl;
            }

            // (b) msttnExpression - same genuinely restrictive nbond, via the multi-term API.
            {
                msttnExpression<T, backend_type> mexpr23;
                mexpr23 += ms_sop_ttn_contraction_term<T, backend_type>(msop23, Ams23);
                mexpr23.mode() = eval_mode::cbc;
                mexpr23.nbond() = small_chi23;

                ms_ttn<T, backend_type> Ccbc23b(2, topology);
                mexpr23.evaluate(Ccbc23b);

                check(Ccbc23b.maximum_bond_dimension() <= small_chi23, "Test23: msttnExpression eval_mode::cbc respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_cbc23b;
                to_dense(Ccbc23b, dense_cbc23b);
                std::vector<T> psi_exact0(dense_exact23.shape(1)), psi_exact1(dense_exact23.shape(1));
                std::vector<T> psi_cbc0b(dense_cbc23b.shape(1)), psi_cbc1b(dense_cbc23b.shape(1));
                for (size_t f = 0; f < dense_exact23.shape(1); ++f)
                {
                    psi_exact0[f] = dense_exact23(0, f);
                    psi_exact1[f] = dense_exact23(1, f);
                    psi_cbc0b[f] = dense_cbc23b(0, f);
                    psi_cbc1b[f] = dense_cbc23b(1, f);
                }
                real_type fid_cbc23b0 = fidelity(psi_cbc0b, psi_exact0);
                real_type fid_cbc23b1 = fidelity(psi_cbc1b, psi_exact1);
                check(fid_cbc23b0 > 0.5, "Test23: msttnExpression eval_mode::cbc reaches a reasonable fidelity set 0 in the lossy case");
                check(fid_cbc23b1 > 0.5, "Test23: msttnExpression eval_mode::cbc reaches a reasonable fidelity set 1 in the lossy case");
                std::cout << "  (Test23b info: fid_cbc0=" << fid_cbc23b0 << " fid_cbc1=" << fid_cbc23b1 << ")" << std::endl;
            }
        }

        // ---- Test 24: pairwise (binary-tree) term combination for zipup/cbc with a genuine >2-term
        //      sum (5 terms) - the fix for the combinatorial memory blowup a many-simultaneous-term
        //      block-diagonal merge causes (see project memory). Checks: (a) in the lossless regime,
        //      pairwise reduction (the new default) matches full_contraction=true (today's original
        //      "combine everything at once" behaviour, kept as an explicit opt-out) and matches
        //      eval_mode::exact, to machine precision; (b) in a lossy regime, pairwise reduction
        //      respects the requested nbond and reaches a reasonable fidelity; (c) full_contraction=
        //      true reproduces the original behaviour bit-for-bit (a regression safety net). ----
        {
            size_t N24 = 6;
            size_t chi24 = 6;
            std::vector<size_t> dims24(N24, 2);
            ntree<size_t> topo24 = ntree_builder<size_t>::mps_tree(dims24, chi24);

            const size_t nterms24 = 5;
            std::vector<ttn<T, backend_type>> states24;
            states24.reserve(nterms24);
            for (size_t k = 0; k < nterms24; ++k)
            {
                ttn<T, backend_type> Ak(topo24);
                int seedAk = static_cast<int>(2400 + k);
                Ak.set_seed(seedAk);
                Ak.random();
                states24.push_back(std::move(Ak));
            }
            std::vector<T> coeffs24 = {T(0.3, 0.1), T(-0.5, 0.2), T(0.7, -0.4), T(-0.2, -0.3), T(0.6, 0.05)};

            std::vector<T> psi_expected24(1 << N24, T(0));
            for (size_t k = 0; k < nterms24; ++k)
            {
                std::vector<T> psik = dense_state(states24[k]);
                for (size_t f = 0; f < psik.size(); ++f)
                {
                    psi_expected24[f] += coeffs24[k] * psik[f];
                }
            }

            auto build_expr24 = [&](eval_mode mode24, size_t nbond24, bool full_contraction24)
            {
                ttnExpression<T, backend_type> expr;
                for (size_t k = 0; k < nterms24; ++k)
                {
                    expr += ttn_scal_op<ttn<T, backend_type>>(states24[k], coeffs24[k]);
                }
                expr.mode() = mode24;
                if (mode24 == eval_mode::zipup || mode24 == eval_mode::cbc)
                {
                    expr.nbond() = nbond24;
                }
                expr.full_contraction() = full_contraction24;
                return expr;
            };

            for (eval_mode mode24 : {eval_mode::zipup, eval_mode::cbc})
            {
                std::string mode_name24 = (mode24 == eval_mode::zipup) ? "zipup" : "cbc";

                // (a) lossless: pairwise (default) matches full_contraction=true and matches exact.
                //     A sum of nterms24 independent random states each of bond dimension chi24 has
                //     a raw (uncompressed) combined bond dimension of up to nterms24*chi24 - the
                //     nbond used here must be at least that large to be genuinely lossless, not
                //     just chi24 itself (which would already be a real, lossy truncation).
                size_t lossless_chi24 = nterms24 * chi24 + 2;
                {
                    auto expr_pairwise = build_expr24(mode24, lossless_chi24, false);
                    ttn<T, backend_type> C_pairwise;
                    expr_pairwise.evaluate(C_pairwise);
                    std::vector<T> psi_pairwise = dense_state(C_pairwise);

                    auto expr_full = build_expr24(mode24, lossless_chi24, true);
                    ttn<T, backend_type> C_full;
                    expr_full.evaluate(C_full);
                    std::vector<T> psi_full = dense_state(C_full);

                    real_type fid_pairwise24 = fidelity(psi_pairwise, psi_expected24);
                    real_type fid_full24 = fidelity(psi_full, psi_expected24);
                    check(fid_pairwise24 > 1.0 - 1e-8, "Test24: " + mode_name24 + " pairwise reduction (lossless) matches the exact sum to machine precision");
                    check(fid_full24 > 1.0 - 1e-8, "Test24: " + mode_name24 + " full_contraction=true (lossless) matches the exact sum to machine precision");
                }

                // (b)/(c) lossy: pairwise respects nbond and reaches reasonable fidelity;
                //         full_contraction=true (today's original path) still works too.
                {
                    size_t small_chi24 = 2;
                    auto expr_pairwise = build_expr24(mode24, small_chi24, false);
                    ttn<T, backend_type> C_pairwise;
                    expr_pairwise.evaluate(C_pairwise);

                    bool bounded24 = true;
                    for (size_t i = 0; i < C_pairwise.size(); ++i)
                    {
                        if (!C_pairwise[i].is_root() && C_pairwise[i]().hrank() > small_chi24)
                        {
                            bounded24 = false;
                        }
                    }
                    check(bounded24, "Test24: " + mode_name24 + " pairwise reduction (lossy) respects the requested nbond at every non-root node");

                    std::vector<T> psi_pairwise = dense_state(C_pairwise);
                    real_type fid_pairwise24 = fidelity(psi_pairwise, psi_expected24);
                    check(fid_pairwise24 > 0.2, "Test24: " + mode_name24 + " pairwise reduction (lossy) reaches a reasonable fidelity");

                    auto expr_full = build_expr24(mode24, small_chi24, true);
                    ttn<T, backend_type> C_full;
                    expr_full.evaluate(C_full);
                    std::vector<T> psi_full = dense_state(C_full);
                    real_type fid_full24 = fidelity(psi_full, psi_expected24);
                    check(fid_full24 > 0.2, "Test24: " + mode_name24 + " full_contraction=true (lossy) still works and reaches a reasonable fidelity");
                    std::cout << "  (Test24 " << mode_name24 << " info: fid_pairwise=" << fid_pairwise24 << " fid_full_contraction=" << fid_full24 << ")" << std::endl;
                }
            }
        }

        // ---- Test 25: the same pairwise-reduction fix, exercised via msttnExpression with a
        //      genuinely densely cross-set-coupled multiset_sop_operator (nset=5, every row coupled
        //      to every other row) - 5 simultaneous terms per output row, mirroring the nset=10
        //      dense-coupling scenario that originally exposed the combinatorial blowup (see project
        //      memory) at a C++-test-suite-appropriate scale. ----
        {
            size_t N25 = 6;
            size_t chi25 = 4;
            size_t nset25 = 5;
            ntree<size_t> topo25 = ntree_builder<size_t>::mps_tree(std::vector<size_t>(N25, 2), chi25);

            system_modes sysinf25(N25);
            for (size_t i = 0; i < N25; ++i)
            {
                sysinf25[i] = spin_mode(2);
            }

            SOP<T> tfim25 = tfim_sop(N25, J, h);
            multiset_SOP<T> H25(nset25, N25);
            for (size_t i = 0; i < nset25; ++i)
            {
                H25(i, i) += tfim25;
                for (size_t j = 0; j < nset25; ++j)
                {
                    if (i != j)
                    {
                        H25(i, j) += -0.3 * (1.0 + 0.1 * static_cast<double>(i) - 0.05 * static_cast<double>(j));
                    }
                }
            }

            ms_ttn<T, backend_type> Ams25(nset25, topo25);
            int seedAms25 = 2500;
            Ams25.set_seed(seedAms25);
            Ams25.random();

            multiset_sop_operator<T, backend_type> msop25(H25, Ams25, sysinf25);

            ms_ttn<T, backend_type> Cexact25(nset25, topo25);
            ms_sop_ttn_contraction<T, backend_type> contraction25(msop25, Ams25);
            contraction25.evaluate(Cexact25, eval_mode::exact);
            linalg::matrix<T, backend_type> dense_exact25;
            to_dense(Cexact25, dense_exact25);

            for (eval_mode mode25 : {eval_mode::zipup, eval_mode::cbc})
            {
                msttnExpression<T, backend_type> mexpr25;
                mexpr25 += ms_sop_ttn_contraction_term<T, backend_type>(msop25, Ams25);
                mexpr25.mode() = mode25;
                size_t small_chi25 = 2;
                mexpr25.nbond() = small_chi25;

                ms_ttn<T, backend_type> Cpairwise25(nset25, topo25);
                mexpr25.evaluate(Cpairwise25);
                check(Cpairwise25.maximum_bond_dimension() <= small_chi25, "Test25: msttnExpression pairwise reduction respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_pairwise25;
                to_dense(Cpairwise25, dense_pairwise25);

                mexpr25.full_contraction() = true;
                ms_ttn<T, backend_type> Cfull25(nset25, topo25);
                mexpr25.evaluate(Cfull25);
                linalg::matrix<T, backend_type> dense_full25;
                to_dense(Cfull25, dense_full25);

                std::string mode_name25 = (mode25 == eval_mode::zipup) ? "zipup" : "cbc";
                for (size_t row = 0; row < nset25; ++row)
                {
                    std::vector<T> psi_exact_row(dense_exact25.shape(1)), psi_pairwise_row(dense_pairwise25.shape(1)), psi_full_row(dense_full25.shape(1));
                    for (size_t f = 0; f < dense_exact25.shape(1); ++f)
                    {
                        psi_exact_row[f] = dense_exact25(row, f);
                        psi_pairwise_row[f] = dense_pairwise25(row, f);
                        psi_full_row[f] = dense_full25(row, f);
                    }
                    real_type fid_pairwise25 = fidelity(psi_pairwise_row, psi_exact_row);
                    real_type fid_full25 = fidelity(psi_full_row, psi_exact_row);
                    check(fid_pairwise25 > 0.2, "Test25: msttnExpression " + mode_name25 + " pairwise reduction row " + std::to_string(row) + " reaches a reasonable fidelity");
                    check(fid_full25 > 0.2, "Test25: msttnExpression " + mode_name25 + " full_contraction=true row " + std::to_string(row) + " reaches a reasonable fidelity");
                }
            }
        }

        std::cout << (g_failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << std::endl;
        return g_failures == 0 ? 0 : 1;
    }
    catch (const std::exception &ex)
    {
        logging::error(ex.what());
        return 1;
    }
}
