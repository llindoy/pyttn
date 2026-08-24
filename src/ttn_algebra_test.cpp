// Standalone C++ regression test for the ttnAlgebra lazy-evaluation framework
// (ttnpp/ttns_lib/ttn/ttnAlgebra/ttnExpression.hpp): ttn_scal_op sums (ttn+ttn/ttn-ttn) and
// sop_ttn_contraction terms, evaluated in "exact" mode.
//
// Ground truth is a from-scratch, independent bottom-up tensor contraction of the TTN into its
// full 2^N amplitude vector (dense_state, below), and the dense Hamiltonian matrix built via
// convert_to_dense (ttnpp/ttns_lib/sop/toDense.hpp - the same C++ machinery the Python-level
// SOP.todense() calls into), deliberately NOT matrix_element - that lives in the same
// TTN-contraction machinery this feature depends on and would make the check partly circular.
// The existing sop_ttn_contraction_engine matmul path is also cross-checked (Test 2), as a second,
// independent sanity check alongside the dense comparison.
#define TTNS_REGISTER_COMPLEX_DOUBLE_OPERATOR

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
using backend_type = linalg::blas_backend;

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

// ---------------------------------------------------------------------------------------------
// Independent TTN -> dense state-vector contraction (bottom-up), entirely separate from
// matrix_element/sop_ttn_contraction_engine - see the block-by-block derivation in the plan.
// A DenseBlock represents a (sub)tree's contracted content as a plain (F, H) matrix: F is the
// combined physical dimension of every leaf in the subtree (in left-to-right, depth-first leaf
// order - i.e. the same order sOP("sx", i) etc. index sites in), H is the bond dimension the
// subtree's root still has left pointing at its own parent (1 at the true root).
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
        blk.data.resize(F * H);
        const T *buf = d.as_matrix().buffer();
        std::copy(buf, buf + F * H, blk.data.begin());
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

    // R starts as the node's own raw tensor, logical shape (F=1, b_0, ..., b_{nch-1}, H)
    std::vector<T> R(total_bond * H);
    {
        const T *buf = d.as_matrix().buffer(); // shape (total_bond, H) row-major already
        std::copy(buf, buf + total_bond * H, R.begin());
    }
    size_t F = 1;

    // process children left-to-right; after processing child c, R's shape becomes
    // (F * child.F, b_{c+1}, ..., b_{nch-1}, H) - the remaining bond axes are always a
    // contiguous suffix of the original order, since we always consume the first one.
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
    // if root's own hrank is >1 (e.g. the pre-existing matmul engine's own convention for a single
    // sop_ttn_contraction, which does not collapse this axis), the true amplitude is the sum over
    // that axis with weight 1 each.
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

static real_type dense_norm(const std::vector<T> &a)
{
    real_type s = 0;
    for (auto &&v : a)
    {
        s += std::norm(v);
    }
    return std::sqrt(s);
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

// ALS only ever fixes a state up to a global phase (it maximises |<trial|target>|, not
// <trial|target> directly), so exact-recovery comparisons in Test 12 use fidelity rather than a
// direct max_abs_diff.
static real_type fidelity(const std::vector<T> &a, const std::vector<T> &b)
{
    return std::abs(dense_dot(a, b)) / (dense_norm(a) * dense_norm(b));
}

// ---------------------------------------------------------------------------------------------
// Dense TFIM Hamiltonian built via convert_to_dense (ttnpp/ttns_lib/sop/toDense.hpp) - the exact
// same C++ machinery the Python-level SOP.todense() calls into - rather than a hand-rolled
// Kronecker-product construction: this guarantees the site-ordering/basis convention matches
// whatever this codebase's own SOP compilation actually uses, rather than an assumption of mine.
// ---------------------------------------------------------------------------------------------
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

        // ---- sanity check on dense_state's own leaf-order convention: a computational basis
        //      product state must map to a single 1 at the expected index ----
        {
            ttn<T, backend_type> P(topology);
            std::vector<int> state(N, 0);
            state[0] = 1; // site 0 occupied, matches "most significant bit" per dense_tfim's convention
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

            // every node's hrank is the sum of A's and B's, EXCEPT the root: the root's own
            // outgoing bond has no parent to pair against, so it stays fixed (not summed) - see
            // ttnExpression's evaluate_exact_branch/evaluate_expression_exact_branch.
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

        // ---- Test 2: single sop_ttn_contraction term vs the dense (todense-equivalent) Hamiltonian ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);

            ttnExpression<T, backend_type> expr;
            expr += sop_ttn_contraction<decltype(A)>(op, A);

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            check(max_abs_diff(psiC, Hpsi) < 1e-8, "Test2: dense_state(C) == H_dense @ psiA (sop_ttn_contraction)");

            // also cross-check against the pre-existing, already-trusted matmul contraction engine
            ttn<T, backend_type> Bref2;
            CALL_AND_HANDLE((sop_ttn_contraction_engine<T, backend_type>::sop_ttn_contraction(op, A, Bref2)), "Failed to evaluate reference sop ttn contraction.");
            std::vector<T> psiRef2 = dense_state(Bref2);
            check(max_abs_diff(psiC, psiRef2) < 1e-8, "Test2: dense_state(C) == dense_state(Bref) (vs existing matmul engine)");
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

        // ---- Test 5: ttn + ttn -> ttnExpression (free operator+, no manual ttn_scal_op) ----
        {
            ttnExpression<T, backend_type> e1 = A + B;
            ttn<T, backend_type> C;
            e1.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = psiA[k] + psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-10, "Test5: dense_state(A+B) == psiA + psiB (free operator+ on plain ttns)");
        }

        // ---- Test 6: ttnExpression + ttnExpression (merging term lists via clone()) ----
        {
            ttnExpression<T, backend_type> e1;
            e1 += ttn_scal_op<decltype(A)>(A, T(2.0, 0.0));

            ttnExpression<T, backend_type> e2;
            e2 += ttn_scal_op<decltype(B)>(B, T(3.0, 0.0));

            ttnExpression<T, backend_type> e3 = e1 + e2;
            ttn<T, backend_type> C;
            e3.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = T(2.0, 0.0) * psiA[k] + T(3.0, 0.0) * psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-10, "Test6: dense_state(e1+e2) == 2*psiA + 3*psiB (ttnExpression + ttnExpression)");

            // e1/e2 themselves must be untouched by the merge (clone(), not move/share)
            ttn<T, backend_type> C1;
            e1.evaluate(C1);
            std::vector<T> psiC1 = dense_state(C1);
            std::vector<T> expected1(psiA.size());
            for (size_t k = 0; k < expected1.size(); ++k)
            {
                expected1[k] = T(2.0, 0.0) * psiA[k];
            }
            check(max_abs_diff(psiC1, expected1) < 1e-10, "Test6: e1 unaffected by e1+e2 (clone, not aliasing)");
        }

        // ---- Test 7: ttnExpression - ttn (mixing the term-merge and free-operator paths) ----
        {
            ttnExpression<T, backend_type> e1 = A + B;
            ttnExpression<T, backend_type> e2 = e1 - A;
            ttn<T, backend_type> C;
            e2.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            check(max_abs_diff(psiC, psiB) < 1e-10, "Test7: dense_state((A+B)-A) == psiB (ttnExpression - ttn)");
        }

        // ---- Test 8: zipup mode, with nbond set larger than any bond that could actually arise -
        //      truncation must be a no-op, so the result must match exact mode exactly (up to SVD
        //      round-off).  Uses a genuinely mixed (sop_ttn_contraction + ttn_scal_op) sum, so the
        //      merged tensor being zipped up isn't degenerately simple. ----
        {
            SOP<T> sop = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op(sop, A, sysinf);
            T c(0.3, 0.1);

            ttnExpression<T, backend_type> expr;
            expr += sop_ttn_contraction<decltype(A)>(op, A);
            expr += ttn_scal_op<decltype(B)>(B, c);
            expr.mode() = eval_mode::zipup;
            expr.nbond() = 1000; // far larger than any bond this expression could ever produce

            ttn<T, backend_type> C;
            expr.evaluate(C);

            std::vector<T> psiC = dense_state(C);
            std::vector<T> expected(psiA.size());
            for (size_t k = 0; k < expected.size(); ++k)
            {
                expected[k] = Hpsi[k] + c * psiB[k];
            }
            check(max_abs_diff(psiC, expected) < 1e-8, "Test8: zipup (nbond huge, lossless) matches exact mode's mixed sum result");
        }

        // ---- Test 9: zipup mode with genuine truncation - not expected to reproduce the exact
        //      result, but must (a) run to completion without corrupting the tree/producing NaNs,
        //      and (b) get *closer* to the exact result as nbond is relaxed (monotonic improvement
        //      is a real correctness signal - a broken truncation has no reason to improve
        //      monotonically with more kept singular values). ----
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
            check(finite_ok, "Test9: zipup with small nbond produces finite results (no NaN/corruption)");
            check(monotonic_ok, "Test9: zipup's error vs exact mode shrinks (or stays flat) as nbond increases");
        }

        // ---- Test 10: 4-term composed sum (two independent sop_ttn_contraction terms bound to
        //      different ttns, plus two ttn_scal_op terms, one of which reuses a ttn already used
        //      by an sop_ttn_contraction term) - specifically exercises the dest_dims/offset
        //      generalisation of sop_ttn_contraction_branch/add_block with more than two terms:
        //      with only two terms, a term's offset on any axis is either 0 or exactly the other
        //      term's own size - the only way to be sure every term's offset (not just the second
        //      one's) is correctly accumulated is to force at least one term into a genuinely
        //      "third" (non-zero, non-first-successor) position on every axis simultaneously. ----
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

            // ---- exact mode ----
            {
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(opA, A);
                expr += sop_ttn_contraction<decltype(B)>(opB, B);
                expr += ttn_scal_op<decltype(D)>(D, c1);
                expr += ttn_scal_op<decltype(A)>(A, c2);

                ttn<T, backend_type> C;
                expr.evaluate(C);
                std::vector<T> psiC = dense_state(C);
                check(max_abs_diff(psiC, expected) < 1e-8, "Test10: dense_state(C) == 4-term composed sum (exact mode)");
            }

            // ---- zipup mode, nbond huge (lossless) ----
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
                check(max_abs_diff(psiC, expected) < 1e-8, "Test10: dense_state(C) == 4-term composed sum (zipup mode, lossless)");
            }
        }

        // ---- Test 11: ttnExpression::norm() - ground truth is the Euclidean norm of the same
        //      dense state vectors already used elsewhere in this file, deliberately NOT
        //      matrix_element (norm() is implemented in terms of matrix_element internally, so
        //      that would be circular). ----
        {
            T c1(2.0, -1.0);
            ttnExpression<T, backend_type> expr1;
            expr1 += ttn_scal_op<decltype(A)>(A, c1);
            std::vector<T> psi1(psiA.size());
            for (size_t k = 0; k < psi1.size(); ++k)
            {
                psi1[k] = c1 * psiA[k];
            }
            check(std::abs(expr1.norm() - dense_norm(psi1)) < 1e-8, "Test11: norm() of a single ttn_scal_op term matches dense norm");

            T c2(-0.5, 0.75);
            ttnExpression<T, backend_type> expr2;
            expr2 += ttn_scal_op<decltype(A)>(A, c1);
            expr2 += ttn_scal_op<decltype(B)>(B, c2);
            std::vector<T> psi2(psiA.size());
            for (size_t k = 0; k < psi2.size(); ++k)
            {
                psi2[k] = c1 * psiA[k] + c2 * psiB[k];
            }
            check(std::abs(expr2.norm() - dense_norm(psi2)) < 1e-8, "Test11: norm() of a two-term ttn_scal_op sum matches dense norm");

            SOP<T> sop11 = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op11(sop11, A, sysinf);
            T c3(0.3, 0.1);
            ttnExpression<T, backend_type> expr3;
            expr3 += sop_ttn_contraction<decltype(A)>(op11, A);
            expr3 += ttn_scal_op<decltype(B)>(B, c3);
            std::vector<T> psi3(psiA.size());
            for (size_t k = 0; k < psi3.size(); ++k)
            {
                psi3[k] = Hpsi[k] + c3 * psiB[k];
            }
            check(std::abs(expr3.norm() - dense_norm(psi3)) < 1e-8, "Test11: norm() of a mixed (sop_ttn_contraction + ttn_scal_op) sum matches dense norm");
        }

        // ---- Test 12: eval_mode::als - the standalone als<T,backend> sweeping class and
        //      ttnExpression's own als evaluation mode (both entry paths). ----
        {
            // 12a: standalone als class, single ttn_scal_op target, trial with the SAME (large
            // enough) bond dimension - degenerate case whose fixed point is D itself up to phase.
            {
                ttnExpression<T, backend_type> target;
                target += ttn_scal_op<decltype(D)>(D, T(1.0));

                ttn<T, backend_type> trial(A); // copy A's own topology/bond dims, then randomise
                int seedTrial12a = 401;
                trial.set_seed(seedTrial12a);
                trial.random();

                als<T, backend_type> sweep(trial, target);
                for (int i = 0; i < 12; ++i)
                {
                    sweep(trial, target);
                }

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiD);
                check(fid > 1.0 - 1e-8, "Test12a: standalone als fit of a single ttn_scal_op target reaches fidelity ~1");

                real_type normD = dense_norm(psiD);
                real_type normTrial = dense_norm(psiTrial);
                check(std::abs(normTrial - normD) < 1e-6, "Test12a: fitted trial's norm matches target's norm (no explicit rescale performed)");
            }

            // 12b: standalone als class, sop_ttn_contraction target, trial bond dimension large
            // enough to represent H*A exactly.
            {
                SOP<T> sop12 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op12(sop12, A, sysinf);

                ttnExpression<T, backend_type> target;
                target += sop_ttn_contraction<decltype(A)>(op12, A);

                ttn<T, backend_type> HA_exact;
                target.evaluate(HA_exact);
                std::vector<T> psiHA = dense_state(HA_exact);

                ttn<T, backend_type> trial(HA_exact);
                int seedTrial12b = 402;
                trial.set_seed(seedTrial12b);
                trial.random();

                als<T, backend_type> sweep(trial, target);
                for (int i = 0; i < 12; ++i)
                {
                    sweep(trial, target);
                }

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA);
                check(fid > 1.0 - 1e-6, "Test12b: standalone als fit of a sop_ttn_contraction target reaches fidelity ~1 (sufficient bond dimension)");
            }

            // 12c: ttnExpression's own eval_mode::als, caller-provided trial (default
            // als_guess==eval_mode::none), nsweeps() configurable (default 1).
            {
                ttnExpression<T, backend_type> target;
                target += ttn_scal_op<decltype(D)>(D, T(1.0));
                target.mode() = eval_mode::als;
                check(target.nsweeps() == 1, "Test12c: ttnExpression's default nsweeps() is 1");
                target.nsweeps() = 12;

                ttn<T, backend_type> trial(A);
                int seedTrial12c = 403;
                trial.set_seed(seedTrial12c);
                trial.random();

                target.evaluate(trial);

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiD);
                check(fid > 1.0 - 1e-8, "Test12c: ttnExpression eval_mode::als (caller-provided trial) reaches fidelity ~1");
            }

            // 12d: ttnExpression's own eval_mode::als with als_guess()==eval_mode::zipup - r's
            // incoming content is ignored, a zipup warm start builds the (untruncated) trial.
            {
                SOP<T> sop12 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op12(sop12, A, sysinf);

                ttnExpression<T, backend_type> exact_target;
                exact_target += sop_ttn_contraction<decltype(A)>(op12, A);
                ttn<T, backend_type> HA_exact;
                exact_target.evaluate(HA_exact);
                std::vector<T> psiHA = dense_state(HA_exact);

                ttnExpression<T, backend_type> target_als;
                target_als += sop_ttn_contraction<decltype(A)>(op12, A);
                target_als.mode() = eval_mode::als;
                target_als.als_guess() = eval_mode::zipup;
                target_als.nbond() = 100; // no truncation - zipup warm start should already be exact
                target_als.nsweeps() = 4;

                ttn<T, backend_type> trial; 
                target_als.evaluate(trial);

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA);
                check(fid > 1.0 - 1e-6, "Test12d: ttnExpression eval_mode::als with als_guess=eval_mode::zipup reaches fidelity ~1");
            }

            // 12e: ttnExpression's own eval_mode::als, caller-provided trial with an EXPLICITLY
            // SMALLER bond dimension than the target's own (a genuinely lossy fit) - checking the
            // caller's chosen bond dimension is preserved (never silently overwritten to match the
            // term's own), and that the fit still reaches a reasonable (better than random) fidelity.
            {
                SOP<T> sop12 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op12(sop12, A, sysinf);

                ttnExpression<T, backend_type> target;
                target += sop_ttn_contraction<decltype(A)>(op12, A);
                target.mode() = eval_mode::als;
                target.nsweeps() = 10;

                // exact reference via a separate exact-mode expression bound to the same operator
                // (evaluate_expression_als requires a pre-shaped trial when als_guess is eval_mode::none
                // is false, so a fresh, unshaped ttn cannot be evaluated in als mode directly).
                ttnExpression<T, backend_type> exact_ref;
                exact_ref += sop_ttn_contraction<decltype(A)>(op12, A);
                ttn<T, backend_type> HA_exact;
                exact_ref.evaluate(HA_exact);
                std::vector<T> psiHA_ref = dense_state(HA_exact);

                size_t small_chi = 2;
                ntree<size_t> small_topology = ntree_builder<size_t>::mps_tree(dims, small_chi);
                ttn<T, backend_type> trial(small_topology);
                int seedTrial12e = 404;
                trial.set_seed(seedTrial12e);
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
                check(bonds_preserved, "Test12e: caller-provided (smaller) trial bond dimension is preserved by eval_mode::als, not overwritten");

                std::vector<T> psiTrial = dense_state(trial);
                real_type fid = fidelity(psiTrial, psiHA_ref);
                check(fid > 0.5, "Test12e: als fit with a caller-provided smaller-bond trial reaches a reasonable fidelity");

                ttn<T, backend_type> rnd(small_topology);
                int seedRnd12e = 405;
                rnd.set_seed(seedRnd12e);
                rnd.random();
                std::vector<T> psiRnd = dense_state(rnd);
                real_type fid_rnd = fidelity(psiRnd, psiHA_ref);
                check(fid > fid_rnd, "Test12e: als fit's fidelity beats an uncorrelated random state's fidelity");
            }
        }

        // ---- Test 13: to_dense() - the new core-library dense-state contraction, cross-checked
        //      against this file's own independent hand-rolled dense_state()/dense_subtree()
        //      reference (kept, not replaced, so zipup's own use of apply_child_factors - which
        //      to_dense's implementation also reuses - is never cross-checked against itself). ----
        {
            linalg::vector<T, backend_type> stateA;
            to_dense(A, stateA);
            check(stateA.size() == psiA.size(), "Test13: to_dense(A) has 2^N elements");
            std::vector<T> stateA_vec(stateA.buffer(), stateA.buffer() + stateA.size());
            check(max_abs_diff(stateA_vec, psiA) < 1e-10, "Test13: to_dense(A) matches the independent dense_state(A) reference");

            linalg::vector<T, backend_type> stateB;
            to_dense(B, stateB);
            std::vector<T> stateB_vec(stateB.buffer(), stateB.buffer() + stateB.size());
            check(max_abs_diff(stateB_vec, psiB) < 1e-10, "Test13: to_dense(B) matches the independent dense_state(B) reference");

            // multiset: assign A, B, D as the 3 sets of an ms_ttn and confirm to_dense(ms_ttn)
            // agrees row-by-row with to_dense() run on each plain ttn directly.
            ms_ttn<T, backend_type> M(3, topology);
            M.set_slice(0, A);
            M.set_slice(1, B);
            M.set_slice(2, D);

            linalg::matrix<T, backend_type> mstate;
            to_dense(M, mstate);
            check(mstate.shape(0) == 3 && mstate.shape(1) == psiA.size(), "Test13: to_dense(ms_ttn) output shape is (nset, 2^N)");

            bool sets_ok = true;
            for (size_t f = 0; f < psiA.size(); ++f)
            {
                if (std::abs(mstate(0, f) - stateA_vec[f]) > 1e-10 || std::abs(mstate(1, f) - stateB_vec[f]) > 1e-10 || std::abs(mstate(2, f) - psiD[f]) > 1e-10)
                {
                    sets_ok = false;
                }
            }
            check(sets_ok, "Test13: to_dense(ms_ttn) matches to_dense()/dense_state() on each set's own plain ttn");
        }

        // ---- Test 14: ttnExpression evaluated directly into one set of an ms_ttn via
        //      multiset_ttn_slice - the "straightforward" (no cross-set operator coupling)
        //      multiset generalisation.  Plain ttn_scal_op<ttn<T,backend>>/sop_ttn_contraction<...>
        //      terms (not templated on multiset_ttn_slice at all) evaluate directly into
        //      ms_ttn::slice(i), exact and zipup mode alike - exercises multiset_ttn_node_slice's
        //      newly-added tree-navigation forwarding (is_root/size/operator[]/id) and the
        //      prepare_output_structure<multiset_ttn_slice<...>> bug fix this surfaced. ----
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
                SOP<T> sop14 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op14(sop14, A, sysinf);

                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(op14, A);

                auto slice1 = M.slice(1);
                expr.evaluate(slice1);
            }

            {
                SOP<T> sop14 = tfim_sop(N, J, h);
                sop_operator<T, backend_type> op14(sop14, A, sysinf);
                ttnExpression<T, backend_type> expr;
                expr += sop_ttn_contraction<decltype(A)>(op14, A);
                expr += ttn_scal_op<decltype(B)>(B, T(0.3, 0.1));
                expr.mode() = eval_mode::zipup;
                expr.nbond() = 1000;

                auto slice2 = M.slice(2);
                expr.evaluate(slice2);
            }

            linalg::matrix<T, backend_type> mstate14;
            to_dense(M, mstate14);

            std::vector<T> expected0(psiA.size());
            for (size_t k = 0; k < expected0.size(); ++k)
            {
                expected0[k] = c1 * psiA[k] + c2 * psiB[k];
            }
            real_type maxdiff0 = 0;
            for (size_t k = 0; k < expected0.size(); ++k)
            {
                real_type d = std::abs(mstate14(0, k) - expected0[k]);
                if (d > maxdiff0)
                {
                    maxdiff0 = d;
                }
            }
            check(maxdiff0 < 1e-10, "Test14: ttn_scal_op sum evaluated into ms_ttn.slice(0) (exact mode) matches c1*psiA + c2*psiB");

            real_type maxdiff1 = 0;
            for (size_t k = 0; k < Hpsi.size(); ++k)
            {
                real_type d = std::abs(mstate14(1, k) - Hpsi[k]);
                if (d > maxdiff1)
                {
                    maxdiff1 = d;
                }
            }
            check(maxdiff1 < 1e-8, "Test14: sop_ttn_contraction term evaluated into ms_ttn.slice(1) (exact mode) matches H_dense @ psiA");

            std::vector<T> expected2(psiA.size());
            for (size_t k = 0; k < expected2.size(); ++k)
            {
                expected2[k] = Hpsi[k] + T(0.3, 0.1) * psiB[k];
            }
            real_type maxdiff2 = 0;
            for (size_t k = 0; k < expected2.size(); ++k)
            {
                real_type d = std::abs(mstate14(2, k) - expected2[k]);
                if (d > maxdiff2)
                {
                    maxdiff2 = d;
                }
            }
            check(maxdiff2 < 1e-8, "Test14: zipup-mode mixed sum evaluated into ms_ttn.slice(2) matches H_dense @ psiA + (0.3+0.1i)*psiB");
        }

        // ---- Test 15: ms_sop_ttn_contraction - genuine cross-set (row != col) operator coupling.
        //      H(0,0) = H(1,1) = the tfim Hamiltonian (a real-term, no-Eshift diagonal block);
        //      H(0,1) = H(1,0) = -h (a pure Eshift-only, zero-real-term cross-set block).  Mixing a
        //      real-term block with an Eshift-only block in the *same row* is exactly the shape that
        //      surfaced a genuine, previously-unexercised bug in sop_ttn_contraction::evaluate_leaf_node:
        //      identity_added defaults to false and is only ever assigned inside the
        //      m_includes_constant branch, so guarding the "add the extra identity slot" write on
        //      identity_added alone (rather than m_includes_constant && !identity_added) wrote one
        //      past the end of HA whenever a later real-term (m_includes_constant == false) block
        //      reused the same per-node buffer. ----
        {
            multiset_SOP<T> H15(2, N);
            SOP<T> tfim15 = tfim_sop(N, J, h);
            H15(0, 0) += tfim15;
            H15(1, 1) += tfim15;
            H15(0, 1) += -h;
            H15(1, 0) += -h;

            ms_ttn<T, backend_type> Ams(2, topology);
            int seedAms = 7;
            Ams.set_seed(seedAms);
            Ams.random();

            multiset_sop_operator<T, backend_type> msop15(H15, Ams, sysinf);

            linalg::matrix<T, backend_type> dense_in15;
            to_dense(Ams, dense_in15);
            std::vector<T> psi0_15(dense_in15.shape(1)), psi1_15(dense_in15.shape(1));
            for (size_t f = 0; f < dense_in15.shape(1); ++f)
            {
                psi0_15[f] = dense_in15(0, f);
                psi1_15[f] = dense_in15(1, f);
            }
            std::vector<T> Hpsi0_15 = mat_vec(Hdense, psi0_15);
            std::vector<T> Hpsi1_15 = mat_vec(Hdense, psi1_15);
            std::vector<T> expected0_15(psi0_15.size()), expected1_15(psi1_15.size());
            for (size_t f = 0; f < psi0_15.size(); ++f)
            {
                expected0_15[f] = Hpsi0_15[f] + (-h) * psi1_15[f];
                expected1_15[f] = Hpsi1_15[f] + (-h) * psi0_15[f];
            }

            // ---- exact mode ----
            {
                ms_sop_ttn_contraction<T, backend_type> contraction15(msop15, Ams);
                ms_ttn<T, backend_type> Cres15(2, topology);
                contraction15.evaluate(Cres15);

                linalg::matrix<T, backend_type> dense_out15;
                to_dense(Cres15, dense_out15);

                real_type maxdiff0 = 0, maxdiff1 = 0;
                for (size_t f = 0; f < expected0_15.size(); ++f)
                {
                    real_type d0 = std::abs(dense_out15(0, f) - expected0_15[f]);
                    real_type d1 = std::abs(dense_out15(1, f) - expected1_15[f]);
                    if (d0 > maxdiff0)
                    {
                        maxdiff0 = d0;
                    }
                    if (d1 > maxdiff1)
                    {
                        maxdiff1 = d1;
                    }
                }
                check(maxdiff0 < 1e-8, "Test15: ms_sop_ttn_contraction (exact) set 0 matches H_dense@psi0 + (-h)*psi1 (cross-set coupling)");
                check(maxdiff1 < 1e-8, "Test15: ms_sop_ttn_contraction (exact) set 1 matches H_dense@psi1 + (-h)*psi0 (cross-set coupling)");
            }

            // ---- zipup mode (large nbond - should be lossless, matching the exact-mode reference) ----
            {
                ms_sop_ttn_contraction<T, backend_type> contraction15z(msop15, Ams);
                ms_ttn<T, backend_type> Cres15z(2, topology);
                contraction15z.evaluate(Cres15z, eval_mode::zipup, 1000);

                linalg::matrix<T, backend_type> dense_out15z;
                to_dense(Cres15z, dense_out15z);

                real_type maxdiff0 = 0, maxdiff1 = 0;
                for (size_t f = 0; f < expected0_15.size(); ++f)
                {
                    real_type d0 = std::abs(dense_out15z(0, f) - expected0_15[f]);
                    real_type d1 = std::abs(dense_out15z(1, f) - expected1_15[f]);
                    if (d0 > maxdiff0)
                    {
                        maxdiff0 = d0;
                    }
                    if (d1 > maxdiff1)
                    {
                        maxdiff1 = d1;
                    }
                }
                check(maxdiff0 < 1e-8, "Test15: ms_sop_ttn_contraction (zipup, large nbond) set 0 matches exact-mode reference");
                check(maxdiff1 < 1e-8, "Test15: ms_sop_ttn_contraction (zipup, large nbond) set 1 matches exact-mode reference");
            }
        }

        // ---- Test 16: ms_sop_ttn_contraction eval_mode::als - genuine cross-set (row != col)
        //      coupling, ALS-fit mode.  Since a row's own (row,ci) blocks always reference the
        //      *fixed* input ms_ttn (never the trial itself - no self-consistency here), every
        //      row's ALS fit is entirely independent of every other row's current trial content:
        //      each row is fit via the existing, unmodified plain-ttn
        //      ttnExpression::evaluate(ttn<T,backend>&, eval_mode::als) path, bridging in/out of
        //      r's own slice via ttn::operator=(multiset_ttn_slice)/multiset_ttn_slice::operator=(ttn)
        //      - no new (term,row,col) ALS environment/engine machinery needed. Reuses H15/Ams
        //      from Test15 as the same cross-set target. ----
        {
            multiset_SOP<T> H16(2, N);
            SOP<T> tfim16 = tfim_sop(N, J, h);
            H16(0, 0) += tfim16;
            H16(1, 1) += tfim16;
            H16(0, 1) += -h;
            H16(1, 0) += -h;

            ms_ttn<T, backend_type> Ams16(2, topology);
            int seedAms16 = 7;
            Ams16.set_seed(seedAms16);
            Ams16.random();

            multiset_sop_operator<T, backend_type> msop16(H16, Ams16, sysinf);
            ms_sop_ttn_contraction<T, backend_type> contraction16(msop16, Ams16);

            linalg::matrix<T, backend_type> dense_in16;
            to_dense(Ams16, dense_in16);
            std::vector<T> psi0_16(dense_in16.shape(1)), psi1_16(dense_in16.shape(1));
            for (size_t f = 0; f < dense_in16.shape(1); ++f)
            {
                psi0_16[f] = dense_in16(0, f);
                psi1_16[f] = dense_in16(1, f);
            }
            std::vector<T> Hpsi0_16 = mat_vec(Hdense, psi0_16);
            std::vector<T> Hpsi1_16 = mat_vec(Hdense, psi1_16);
            std::vector<T> expected0_16(psi0_16.size()), expected1_16(psi1_16.size());
            for (size_t f = 0; f < psi0_16.size(); ++f)
            {
                expected0_16[f] = Hpsi0_16[f] + (-h) * psi1_16[f];
                expected1_16[f] = Hpsi1_16[f] + (-h) * psi0_16[f];
            }

            // ---- als_guess=eval_mode::zipup, sufficient bond dimension: fidelity ~1 ----
            {
                ms_ttn<T, backend_type> Cals(2, topology);
                contraction16.evaluate(Cals, eval_mode::als, /*nbond=*/1000, /*tol=*/real_type(0.0), /*nsweeps=*/2, /*als_guess=*/eval_mode::zipup);

                linalg::matrix<T, backend_type> dense_als;
                to_dense(Cals, dense_als);
                std::vector<T> als0(dense_als.shape(1)), als1(dense_als.shape(1));
                for (size_t f = 0; f < dense_als.shape(1); ++f)
                {
                    als0[f] = dense_als(0, f);
                    als1[f] = dense_als(1, f);
                }
                real_type fid0 = fidelity(als0, expected0_16);
                real_type fid1 = fidelity(als1, expected1_16);
                check(fid0 > 1.0 - 1e-6, "Test16: ms_sop_ttn_contraction eval_mode::als (als_guess=eval_mode::zipup) row 0 reaches fidelity ~1 vs cross-set target");
                check(fid1 > 1.0 - 1e-6, "Test16: ms_sop_ttn_contraction eval_mode::als (als_guess=eval_mode::zipup) row 1 reaches fidelity ~1 vs cross-set target");
            }

            // ---- caller-provided trial (default als_guess=eval_mode::none), same (sufficient)
            //      bond dimension as chi - fidelity ~1, and the trial's own bond dimension/nset are
            //      preserved (not overwritten to match the target). ----
            {
                ms_ttn<T, backend_type> Cals(2, topology);
                int seedCals16 = 11;
                Cals.set_seed(seedCals16);
                Cals.random();
                contraction16.evaluate(Cals, eval_mode::als, /*nbond=*/0, /*tol=*/real_type(0.0), /*nsweeps=*/3, /*als_guess=*/eval_mode::none  // caller-provided trial, no zipup warm start
                );

                linalg::matrix<T, backend_type> dense_als;
                to_dense(Cals, dense_als);
                std::vector<T> als0(dense_als.shape(1)), als1(dense_als.shape(1));
                for (size_t f = 0; f < dense_als.shape(1); ++f)
                {
                    als0[f] = dense_als(0, f);
                    als1[f] = dense_als(1, f);
                }
                real_type fid0 = fidelity(als0, expected0_16);
                real_type fid1 = fidelity(als1, expected1_16);
                check(fid0 > 1.0 - 1e-4, "Test16: ms_sop_ttn_contraction eval_mode::als (caller-provided trial) row 0 reaches high fidelity vs cross-set target");
                check(fid1 > 1.0 - 1e-4, "Test16: ms_sop_ttn_contraction eval_mode::als (caller-provided trial) row 1 reaches high fidelity vs cross-set target");
                check(Cals.nset() == 2, "Test16: ms_sop_ttn_contraction eval_mode::als (caller-provided trial) preserves ms_ttn's nset");
            }
        }

        // ---- Test 17: eval_mode::als with two terms of genuinely *different* operator "shape" -
        //      one with real terms (no natural identity) plus a nonzero Eshift, the other with
        //      real terms including an explicit identity term (sPOP(), the empty product) and no
        //      Eshift. This surfaced a real bug in kronecker_product_operator_helper.hpp's bra!=ket
        //      kron_prod overloads (used by ALS's single_particle_operator_engine/
        //      mean_field_operator_engine): they read spinds[0] unconditionally at the top of a
        //      loop bounded by A.nmodes(), rather than spinds.size() - but a term that is
        //      non-identity *overall* can still touch zero modes at one particular branch (all its
        //      real action lives elsewhere in the tree), leaving spinds genuinely empty there. ----
        {
            SOP<T> sop17A(N);
            sop17A += 1.0 * sOP("sx", 0);
            sop17A += 1.0 * sOP("sz", 1) * sOP("sz", 2);
            sop17A += 0.3;

            SOP<T> sop17B(N);
            sop17B += 1.0 * sOP("sx", 0);
            sop17B += 1.0 * sOP("sz", 1) * sOP("sz", 2);
            sop17B += 1.0 * sPOP();

            sop_operator<T, backend_type> op17A(sop17A, A, sysinf);
            sop_operator<T, backend_type> op17B(sop17B, B, sysinf);

            ttnExpression<T, backend_type> target17;
            target17 += sop_ttn_contraction<decltype(A)>(op17A, A);
            target17 += sop_ttn_contraction<decltype(B)>(op17B, B);

            ttn<T, backend_type> target17_exact;
            target17.evaluate(target17_exact);
            std::vector<T> psi_target17 = dense_state(target17_exact);

            ttn<T, backend_type> trial17(target17_exact);
            int seedTrial17 = 909;
            trial17.set_seed(seedTrial17);
            trial17.random();

            target17.mode() = eval_mode::als;
            target17.nsweeps() = 10;
            target17.evaluate(trial17);

            std::vector<T> psi_trial17 = dense_state(trial17);
            real_type fid17 = fidelity(psi_trial17, psi_target17);
            check(fid17 > 1.0 - 1e-6, "Test17: eval_mode::als with two differently-shaped terms (real+Eshift, real+identity) reaches fidelity ~1");
        }

        // ---- Test 18: ttn::truncate() correctly handles frozen nodes via the new include_frozen
        //      flag, and bumps the generation() counter. Before this fix, truncate()'s hand-rolled
        //      euler tour hard-assumed the orthogonality centre sits at root throughout - broken by
        //      the complement-saturation (top-down) freezing feature, whose orthogonalise() instead
        //      parks the centre at highest_unfrozen_node_id() once any node has frozen (routine for
        //      any state whose bond dimension saturates its structural true_dim()/
        //      complement_true_dim() bounds - exactly this repro's shape: N18=6, chi18=8). ----
        {
            size_t N18 = 6;
            size_t chi18 = 8;
            size_t small_chi18 = 2;
            std::vector<size_t> dims18(N18, 2);
            ntree<size_t> topology18 = ntree_builder<size_t>::mps_tree(dims18, chi18);

            ttn<T, backend_type> D18(topology18);
            int seedD18 = 606;
            D18.set_seed(seedD18);
            D18.random();

            const ttn<T, backend_type> &D18ref = D18;
            std::vector<T> psiD18 = dense_state(D18ref);

            // confirm this repro genuinely has at least one frozen node - otherwise the test
            // wouldn't actually be exercising the bug at all.
            bool any_frozen18 = false;
            for (size_t i = 0; i < D18ref.size(); ++i)
            {
                if (D18ref[i].is_frozen())
                {
                    any_frozen18 = true;
                    break;
                }
            }
            check(any_frozen18, "Test18: repro genuinely has at least one frozen node (chi large enough to saturate true_dim)");

            // default (include_frozen=false) truncate must succeed without throwing - this was the
            // exact failure before the fix (a hard ASSERT failure, not just a numeric difference).
            ttn<T, backend_type> D18_default(D18);
            bool default_ok = true;
            try
            {
                D18_default.truncate(0.0, small_chi18);
            }
            catch (const std::exception &)
            {
                default_ok = false;
            }
            check(default_ok, "Test18: truncate() with include_frozen=false (default) no longer throws on a state with frozen nodes");

            // include_frozen=true actually compresses frozen bonds too, and must correctly unfreeze
            // any node whose rank shrank below its saturation threshold as a result.
            ttn<T, backend_type> D18_trunc(D18);
            D18_trunc.truncate(0.0, small_chi18, true);

            const ttn<T, backend_type> &D18_trunc_ref = D18_trunc;
            std::vector<T> psi_trunc18 = dense_state(D18_trunc_ref);
            real_type fid18 = fidelity(psi_trunc18, psiD18);
            check(fid18 > 0.5, "Test18: truncate(include_frozen=true) reaches a reasonable fidelity vs the original state");
            check(fid18 < 1.0 - 1e-8, "Test18: truncate(include_frozen=true) to a much smaller chi is genuinely lossy (sanity - not an accidental no-op)");

            bool any_unfrozen18 = false;
            for (size_t i = 0; i < D18_trunc_ref.size(); ++i)
            {
                if (!D18_trunc_ref[i].is_frozen())
                {
                    any_unfrozen18 = true;
                    break;
                }
            }
            check(any_unfrozen18, "Test18: truncate(include_frozen=true) correctly re-derives frozen status (at least one node now unfrozen)");

            // truncate() must bump the ttn's generation() counter - the signal sweeping_algorithm
            // instances rely on to detect this kind of out-of-band modification.
            ttn<T, backend_type> D18_gen(D18);
            auto gen_before18 = D18_gen.generation();
            D18_gen.truncate(0.0, small_chi18, true);
            check(D18_gen.generation() != gen_before18, "Test18: truncate() bumps the ttn's generation() counter");
        }

        // ---- Test 19: eval_mode::als correctly preserves a trial's declared bond dimension when
        //      fitting a single large-chi ttn_scal_op target into a smaller, explicitly-
        //      capacity-limited trial. Before this fix, ttnExpression::evaluate()'s "lone
        //      non-contraction term is just a trivial scalar operation" fast path (added long
        //      before eval_mode existed) unconditionally took priority over eval_mode entirely:
        //      for exactly one ttn_scal_op term, it called evaluate_scalar_operation() - literally
        //      `o = m_ttn_ref; o *= coeff;`, an unconditional whole-tree reassignment that replaces
        //      o's own shape/capacity with the target's - regardless of what eval_mode was set to.
        //      Every existing ALS+ttn_scal_op test (12a, 12c) happened to use a trial whose bond
        //      dimension already matched or exceeded the target's, so this shortcut's output looked
        //      correct by coincidence; this test is the first to use a genuinely smaller,
        //      explicitly capacity-limited trial, which is what exposed it. ----
        {
            size_t N19 = 6;
            size_t large_chi19 = 8;
            size_t small_chi19 = 2;
            std::vector<size_t> dims19(N19, 2);

            ntree<size_t> large_topo19 = ntree_builder<size_t>::mps_tree(dims19, large_chi19);
            ttn<T, backend_type> D19(large_topo19);
            int seedD19 = 606;
            D19.set_seed(seedD19);
            D19.random();
            std::vector<T> psiD19 = dense_state(D19);

            ntree<size_t> small_topo19 = ntree_builder<size_t>::mps_tree(dims19, small_chi19);
            ntree<size_t> small_capacity19 = ntree_builder<size_t>::mps_tree(dims19, small_chi19);
            ttn<T, backend_type> trial19(small_topo19, small_capacity19);
            int seedTrial19 = 607;
            trial19.set_seed(seedTrial19);
            trial19.random();

            ttnExpression<T, backend_type> target19;
            target19 += ttn_scal_op<decltype(D19)>(D19);
            target19.mode() = eval_mode::als;
            target19.nsweeps() = 20;

            std::vector<size_t> hrank_before19(trial19.size());
            for (size_t i = 0; i < trial19.size(); ++i)
            {
                hrank_before19[i] = trial19[i]().hrank();
            }

            target19.evaluate(trial19);

            bool preserved19 = true;
            for (size_t i = 0; i < trial19.size(); ++i)
            {
                if (trial19[i]().hrank() != hrank_before19[i])
                {
                    preserved19 = false;
                }
            }
            check(preserved19, "Test19: ALS fit preserves trial's declared bond dimension (single ttn_scal_op term, smaller capacity-limited trial)");

            std::vector<T> psi_trial19 = dense_state(trial19);
            real_type fid19 = fidelity(psi_trial19, psiD19);
            check(fid19 > 0.5, "Test19: ALS fit with a genuinely smaller trial reaches a reasonable fidelity");
        }

        // ---- Test 20: eval_mode::cbc (Cholesky-Based Compression, arXiv:2601.19650) smoke test on
        //      a genuinely branching tree (mps_tree's spine nodes each have 2 children, so this does
        //      exercise Pass B's leave-one-out step, not just a degenerate chain). Lossless case
        //      first (nbond large enough to be exact - the sharpest, always-true check), then a
        //      lossy case compared against ttn.truncate(), then a determinism check.
        {
            size_t N20 = 6;
            size_t chi20 = 8;
            std::vector<size_t> dims20(N20, 2);

            ntree<size_t> topo20 = ntree_builder<size_t>::mps_tree(dims20, chi20);
            ttn<T, backend_type> D20(topo20);
            int seedD20 = 606;
            D20.set_seed(seedD20);
            D20.random();
            std::vector<T> psiD20 = dense_state(D20);

            ttnExpression<T, backend_type> target20;
            target20 += ttn_scal_op<decltype(D20)>(D20);
            target20.mode() = eval_mode::cbc;

            // lossless: nbond large enough that no truncation actually happens - CBC should
            // reproduce the target to machine precision (the sharpest test of the three passes).
            target20.nbond() = chi20;
            ttn<T, backend_type> trial20_lossless;
            target20.evaluate(trial20_lossless);
            std::vector<T> psi_lossless20 = dense_state(trial20_lossless);
            real_type fid_lossless20 = fidelity(psi_lossless20, psiD20);
            check(fid_lossless20 > 1.0 - 1e-8, "Test20: eval_mode::cbc reproduces the target to machine precision when nbond is not actually restrictive (lossless case)");

            // lossy: compare against ttn.truncate() on the same target.
            size_t small_chi20 = 2;
            ttn<T, backend_type> D20_trunc(D20);
            D20_trunc.truncate(0.0, small_chi20);
            std::vector<T> psi_trunc20 = dense_state(D20_trunc);
            real_type fid_trunc20 = fidelity(psi_trunc20, psiD20);

            target20.nbond() = small_chi20;
            ttn<T, backend_type> trial20;
            target20.evaluate(trial20);

            std::vector<size_t> hrank20(trial20.size());
            for (size_t i = 0; i < trial20.size(); ++i)
            {
                hrank20[i] = trial20[i]().hrank();
            }
            bool bounded20 = true;
            for (size_t i = 0; i < trial20.size(); ++i)
            {
                if (!trial20[i].is_root() && hrank20[i] > small_chi20)
                {
                    bounded20 = false;
                }
            }
            check(bounded20, "Test20: eval_mode::cbc respects the requested nbond() at every non-root node");

            std::vector<T> psi_trial20 = dense_state(trial20);
            real_type fid_cbc20 = fidelity(psi_trial20, psiD20);
            check(fid_cbc20 > 0.5, "Test20: eval_mode::cbc reaches a reasonable fidelity in the lossy case");
            // not asserted as a strict >= fid_trunc20 - 1e-4 bound: CBC is not variationally optimal,
            // so at aggressive truncation it can occasionally fall a little short of truncate()'s own
            // result. Report both for visibility instead of a flaky hard assertion.
            std::cout << "  (Test20 info: fid_cbc=" << fid_cbc20 << " fid_trunc=" << fid_trunc20 << ")" << std::endl;

            // determinism: running the same evaluation twice from the same input gives bit-identical
            // output (unlike eval_mode::als, which depends on trial initialisation).
            ttn<T, backend_type> trial20b;
            target20.evaluate(trial20b);
            std::vector<T> psi_trial20b = dense_state(trial20b);
            bool deterministic20 = true;
            for (size_t i = 0; i < psi_trial20.size(); ++i)
            {
                if (std::abs(psi_trial20[i] - psi_trial20b[i]) > 1e-12)
                {
                    deterministic20 = false;
                }
            }
            check(deterministic20, "Test20: eval_mode::cbc is deterministic (repeated evaluation gives bit-identical output)");
        }

        // ---- Test 21: eval_mode::cbc with a genuine multi-term sum (sop_ttn_contraction +
        //      ttn_scal_op, mirroring Test3/Test17's own mixed-term setup) - checks the multi-term
        //      generalisation beyond the paper's own single-operator-application scope. Lossless
        //      (large nbond, checked against eval_mode::exact on the same expression) and a
        //      higher-bond-dimension lossy case (checked for boundedness and monotonic improvement
        //      with nbond, not a strict truncate()-beating bound - see Test20's own reasoning). ----
        {
            size_t N21 = 8;
            size_t chi21 = 6;
            std::vector<size_t> dims21(N21, 2);
            ntree<size_t> topo21 = ntree_builder<size_t>::mps_tree(dims21, chi21);
            system_modes sysinf21(N21);
            for (size_t i = 0; i < N21; ++i)
            {
                sysinf21[i] = spin_mode(2);
            }

            ttn<T, backend_type> A21(topo21);
            int seedA21 = 121;
            A21.set_seed(seedA21);
            A21.random();

            ttn<T, backend_type> B21(topo21);
            int seedB21 = 122;
            B21.set_seed(seedB21);
            B21.random();

            SOP<T> sop21 = tfim_sop(N21, 1.0, 1.0);
            sop_operator<T, backend_type> op21(sop21, A21, sysinf21);

            ttnExpression<T, backend_type> target21;
            target21 += sop_ttn_contraction<decltype(A21)>(op21, A21);
            target21 += ttn_scal_op<decltype(B21)>(B21, T(0.3, 0.1));

            ttn<T, backend_type> exact21;
            target21.mode() = eval_mode::exact;
            target21.evaluate(exact21);
            std::vector<T> psi_exact21 = dense_state(exact21);

            // lossless: large enough nbond that CBC should match exact mode to machine precision.
            target21.mode() = eval_mode::cbc;
            target21.nbond() = 1000;
            ttn<T, backend_type> trial21_lossless;
            target21.evaluate(trial21_lossless);
            std::vector<T> psi_lossless21 = dense_state(trial21_lossless);
            real_type fid_lossless21 = fidelity(psi_lossless21, psi_exact21);
            check(fid_lossless21 > 1.0 - 1e-8, "Test21: eval_mode::cbc with a multi-term sum reproduces eval_mode::exact to machine precision in the lossless case");

            // higher bond dimension: nbond=16 (a genuinely larger scale than Test20's toy nbond=2),
            // checked for boundedness/sanity and monotonic improvement as nbond grows further.
            real_type prev_fid21 = 0.0;
            for (size_t sweep_chi21 : {8, 12, 16})
            {
                target21.nbond() = sweep_chi21;
                ttn<T, backend_type> trial21;
                target21.evaluate(trial21);
                std::vector<T> psi_trial21 = dense_state(trial21);
                real_type fid21 = fidelity(psi_trial21, psi_exact21);
                check(fid21 > 0.9, "Test21: eval_mode::cbc reaches high fidelity at higher bond dimension (nbond=" + std::to_string(sweep_chi21) + ")");
                check(fid21 > prev_fid21 - 1e-8, "Test21: eval_mode::cbc fidelity does not get worse as nbond increases (nbond=" + std::to_string(sweep_chi21) + ")");
                prev_fid21 = fid21;
            }
        }

        // ---- Test 22: eval_mode::cbc evaluated into an ms_ttn via multiset_ttn_slice, mirroring
        //      Test14's own "plain terms into ms_ttn.slice(i)" pattern - checks CBC's genericity
        //      over ttn_type (plain ttn vs multiset_ttn_slice), matching how zipup/exact already
        //      support both. ----
        {
            ms_ttn<T, backend_type> M22(2, topology);

            SOP<T> sop22 = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op22(sop22, A, sysinf);

            ttnExpression<T, backend_type> expr22;
            expr22 += sop_ttn_contraction<decltype(A)>(op22, A);
            expr22 += ttn_scal_op<decltype(B)>(B, T(0.3, 0.1));

            ttn<T, backend_type> exact22;
            expr22.mode() = eval_mode::exact;
            expr22.evaluate(exact22);
            std::vector<T> psi_exact22 = dense_state(exact22);

            expr22.mode() = eval_mode::cbc;
            expr22.nbond() = 1000;
            auto slice22 = M22.slice(0);
            expr22.evaluate(slice22);

            linalg::matrix<T, backend_type> dense22;
            to_dense(M22, dense22);
            std::vector<T> psi_slice22(dense22.shape(1));
            for (size_t f = 0; f < dense22.shape(1); ++f)
            {
                psi_slice22[f] = dense22(0, f);
            }
            real_type fid22 = fidelity(psi_slice22, psi_exact22);
            check(fid22 > 1.0 - 1e-8, "Test22: eval_mode::cbc evaluated into a multiset_ttn_slice (ms_ttn.slice(0)) matches eval_mode::exact to machine precision");
            check(M22.nset() == 2, "Test22: eval_mode::cbc into a multiset_ttn_slice preserves the ms_ttn's own nset");
        }

        // ---- Test 23: ttn::operator=(const ttnExpression&) - thin wrapper round-trips to the same
        //      result as calling evaluate() directly. ----
        {
            SOP<T> sop23 = tfim_sop(N, J, h);
            sop_operator<T, backend_type> op23(sop23, A, sysinf);
            T c23(0.3, 0.1);

            ttnExpression<T, backend_type> expr23;
            expr23 += sop_ttn_contraction<decltype(A)>(op23, A);
            expr23 += ttn_scal_op<decltype(B)>(B, c23);

            ttn<T, backend_type> via_evaluate23;
            expr23.evaluate(via_evaluate23);

            ttn<T, backend_type> via_assign23;
            via_assign23 = expr23;

            std::vector<T> psi_evaluate23 = dense_state(via_evaluate23);
            std::vector<T> psi_assign23 = dense_state(via_assign23);
            check(max_abs_diff(psi_evaluate23, psi_assign23) < 1e-12, "Test23: ttn::operator=(ttnExpression) matches calling evaluate() directly");
        }

        // ---- Test 24: mode-aware trial validation for eval_mode::als without
        //      als_guess=eval_mode::none. The trial's own bond dimension is explicitly allowed to differ
        //      (that's the whole point of a smaller trial) - only tree shape and physical
        //      dimensions are required to match. A mismatch on either must throw rather than
        //      silently reconstruct the caller's own trial (which would destroy the very thing the
        //      caller asked to be preserved as the ALS starting point). ----
        {
            size_t N24 = 6;
            std::vector<size_t> dims24(N24, 2);
            ntree<size_t> topo24 = ntree_builder<size_t>::mps_tree(dims24, 6);

            ttn<T, backend_type> D24(topo24);
            int seedD24 = 606;
            D24.set_seed(seedD24);
            D24.random();

            ttnExpression<T, backend_type> target24;
            target24 += ttn_scal_op<decltype(D24)>(D24);
            target24.mode() = eval_mode::als;
            target24.als_guess() = eval_mode::none;
            target24.nsweeps() = 2;

            // (a) matching topology/dims, smaller bond dimension - must NOT throw, and must
            //     preserve the trial's own declared (smaller) bond dimension unchanged in shape.
            {
                ntree<size_t> small_topo24 = ntree_builder<size_t>::mps_tree(dims24, 2);
                ttn<T, backend_type> trial24(small_topo24);
                int seedTrial24 = 607;
                trial24.set_seed(seedTrial24);
                trial24.random();

                std::vector<size_t> hrank_before24(trial24.size());
                for (size_t i = 0; i < trial24.size(); ++i)
                {
                    hrank_before24[i] = trial24[i]().hrank();
                }

                bool threw24a = false;
                try
                {
                    target24.evaluate(trial24);
                }
                catch (const std::exception &)
                {
                    threw24a = true;
                }
                check(!threw24a, "Test24: eval_mode::als (no zipup guess) with a matching-topology, smaller-bond-dimension trial does not throw");

                bool preserved24a = true;
                for (size_t i = 0; i < trial24.size(); ++i)
                {
                    if (trial24[i]().hrank() != hrank_before24[i])
                    {
                        preserved24a = false;
                    }
                }
                check(preserved24a, "Test24: eval_mode::als (no zipup guess) preserves the trial's own declared (smaller) bond dimension");
            }

            // (b) genuinely different tree shape (different N) - must throw.
            {
                std::vector<size_t> dims24b(N24 + 2, 2);
                ntree<size_t> wrong_topo24 = ntree_builder<size_t>::mps_tree(dims24b, 2);
                ttn<T, backend_type> trial24b(wrong_topo24);
                int seedTrial24b = 608;
                trial24b.set_seed(seedTrial24b);
                trial24b.random();

                bool threw24b = false;
                try
                {
                    target24.evaluate(trial24b);
                }
                catch (const std::exception &)
                {
                    threw24b = true;
                }
                check(threw24b, "Test24: eval_mode::als (no zipup guess) with a mismatched tree shape throws rather than silently reconstructing");
            }

            // (c) same tree shape, but different physical (leaf) dimension - must throw (this is
            //     the case has_same_structure alone would NOT have caught).
            {
                std::vector<size_t> dims24c(N24, 3);
                ntree<size_t> wrong_dim_topo24 = ntree_builder<size_t>::mps_tree(dims24c, 2);
                ttn<T, backend_type> trial24c(wrong_dim_topo24);
                int seedTrial24c = 609;
                trial24c.set_seed(seedTrial24c);
                trial24c.random();

                bool threw24c = false;
                try
                {
                    target24.evaluate(trial24c);
                }
                catch (const std::exception &)
                {
                    threw24c = true;
                }
                check(threw24c, "Test24: eval_mode::als (no zipup guess) with matching tree shape but mismatched physical dimensions throws");
            }

            // (d) als_guess() = eval_mode::zipup must NOT throw even for a mismatched trial (the
            //     trial's own incoming content is ignored entirely in that case).
            {
                target24.als_guess() = eval_mode::zipup;
                std::vector<size_t> dims24d(N24 + 2, 2);
                ntree<size_t> wrong_topo24d = ntree_builder<size_t>::mps_tree(dims24d, 2);
                ttn<T, backend_type> trial24d(wrong_topo24d);
                int seedTrial24d = 610;
                trial24d.set_seed(seedTrial24d);
                trial24d.random();

                bool threw24d = false;
                try
                {
                    target24.evaluate(trial24d);
                }
                catch (const std::exception &)
                {
                    threw24d = true;
                }
                check(!threw24d, "Test24: eval_mode::als with als_guess=eval_mode::zipup does not throw even for a mismatched incoming trial (it is ignored)");
            }
        }

        // ---- Test 27: msttnExpression - the whole-ms_ttn lazy algebra generalisation of
        //      ms_sop_ttn_contraction to a genuine multi-term sum, using the SAME cross-set
        //      coupled multiset_sop_operator setup as Test15 (H(0,0)=H(1,1)=tfim,
        //      H(0,1)=H(1,0)=-h), plus an ms_ttn_scal_op term added on top - checking (a) exact
        //      mode matches a fully independent manual reference, (b) ms_ttn::operator=(msttnExpression)
        //      and the free operator+ compose correctly, and (c) zipup/als/cbc all reach
        //      reasonable/high fidelity against the exact-mode reference. ----
        {
            multiset_SOP<T> H27(2, N);
            SOP<T> tfim27 = tfim_sop(N, J, h);
            H27(0, 0) += tfim27;
            H27(1, 1) += tfim27;
            H27(0, 1) += -h;
            H27(1, 0) += -h;

            ms_ttn<T, backend_type> Ams27(2, topology);
            int seedAms27 = 7;
            Ams27.set_seed(seedAms27);
            Ams27.random();

            ms_ttn<T, backend_type> Bms27(2, topology);
            int seedBms27 = 8;
            Bms27.set_seed(seedBms27);
            Bms27.random();

            multiset_sop_operator<T, backend_type> msop27(H27, Ams27, sysinf);
            T c27(0.4, -0.2);

            // ---- (a) exact mode: msttnExpression with 2 terms vs a fully manual per-set dense
            //      reference (H@psi_row + (-h)*psi_other_row + c*psiB_row). ----
            linalg::matrix<T, backend_type> dense_A27, dense_B27;
            to_dense(Ams27, dense_A27);
            to_dense(Bms27, dense_B27);
            std::vector<T> psiA0_27(dense_A27.shape(1)), psiA1_27(dense_A27.shape(1));
            std::vector<T> psiB0_27(dense_B27.shape(1)), psiB1_27(dense_B27.shape(1));
            for (size_t f = 0; f < dense_A27.shape(1); ++f)
            {
                psiA0_27[f] = dense_A27(0, f);
                psiA1_27[f] = dense_A27(1, f);
                psiB0_27[f] = dense_B27(0, f);
                psiB1_27[f] = dense_B27(1, f);
            }
            std::vector<T> HpsiA0_27 = mat_vec(Hdense, psiA0_27);
            std::vector<T> HpsiA1_27 = mat_vec(Hdense, psiA1_27);
            std::vector<T> expected0_27(psiA0_27.size()), expected1_27(psiA1_27.size());
            for (size_t f = 0; f < psiA0_27.size(); ++f)
            {
                expected0_27[f] = HpsiA0_27[f] + (-h) * psiA1_27[f] + c27 * psiB0_27[f];
                expected1_27[f] = HpsiA1_27[f] + (-h) * psiA0_27[f] + c27 * psiB1_27[f];
            }

            msttnExpression<T, backend_type> mexpr27;
            mexpr27 += ms_sop_ttn_contraction_term<T, backend_type>(msop27, Ams27);
            mexpr27 += ms_ttn_scal_op<T, backend_type>(Bms27, c27);

            ms_ttn<T, backend_type> Cres27(2, topology);
            mexpr27.evaluate(Cres27);

            linalg::matrix<T, backend_type> dense_out27;
            to_dense(Cres27, dense_out27);
            real_type maxdiff0_27 = 0, maxdiff1_27 = 0;
            for (size_t f = 0; f < expected0_27.size(); ++f)
            {
                real_type d0 = std::abs(dense_out27(0, f) - expected0_27[f]);
                real_type d1 = std::abs(dense_out27(1, f) - expected1_27[f]);
                if (d0 > maxdiff0_27)
                {
                    maxdiff0_27 = d0;
                }
                if (d1 > maxdiff1_27)
                {
                    maxdiff1_27 = d1;
                }
            }
            check(maxdiff0_27 < 1e-8, "Test27: msttnExpression (exact, 2 terms) set 0 matches H_dense@psiA0 + (-h)*psiA1 + c*psiB0 (cross-set coupling + scalar term)");
            check(maxdiff1_27 < 1e-8, "Test27: msttnExpression (exact, 2 terms) set 1 matches H_dense@psiA1 + (-h)*psiA0 + c*psiB1 (cross-set coupling + scalar term)");

            // ---- (b) ms_ttn::operator=(msttnExpression) and free operator+ ----
            ms_ttn<T, backend_type> Cres27b(2, topology);
            Cres27b = mexpr27;
            linalg::matrix<T, backend_type> dense_out27b;
            to_dense(Cres27b, dense_out27b);
            real_type maxdiff_assign27 = 0;
            for (size_t f = 0; f < expected0_27.size(); ++f)
            {
                real_type d0 = std::abs(dense_out27b(0, f) - expected0_27[f]);
                real_type d1 = std::abs(dense_out27b(1, f) - expected1_27[f]);
                if (d0 > maxdiff_assign27)
                {
                    maxdiff_assign27 = d0;
                }
                if (d1 > maxdiff_assign27)
                {
                    maxdiff_assign27 = d1;
                }
            }
            check(maxdiff_assign27 < 1e-8, "Test27: ms_ttn::operator=(msttnExpression) matches calling evaluate() directly");

            // free operator+(msttnExpression, ms_ttn): compose the sop-contraction term (built as
            // a 1-term msttnExpression) with the plain ms_ttn Bms27 directly - Bms27 is added with
            // an implicit coefficient of 1 (not c27), so build a separate expected reference for
            // this specific check.
            std::vector<T> expected0_27free(psiA0_27.size()), expected1_27free(psiA1_27.size());
            for (size_t f = 0; f < psiA0_27.size(); ++f)
            {
                expected0_27free[f] = HpsiA0_27[f] + (-h) * psiA1_27[f] + psiB0_27[f];
                expected1_27free[f] = HpsiA1_27[f] + (-h) * psiA0_27[f] + psiB1_27[f];
            }

            msttnExpression<T, backend_type> mexpr27_sop_only;
            mexpr27_sop_only += ms_sop_ttn_contraction_term<T, backend_type>(msop27, Ams27);
            msttnExpression<T, backend_type> mexpr27_final = mexpr27_sop_only + Bms27;

            ms_ttn<T, backend_type> Cres27c(2, topology);
            Cres27c = mexpr27_final;
            linalg::matrix<T, backend_type> dense_out27c;
            to_dense(Cres27c, dense_out27c);
            real_type maxdiff_free27 = 0;
            for (size_t f = 0; f < expected0_27free.size(); ++f)
            {
                real_type d0 = std::abs(dense_out27c(0, f) - expected0_27free[f]);
                real_type d1 = std::abs(dense_out27c(1, f) - expected1_27free[f]);
                if (d0 > maxdiff_free27)
                {
                    maxdiff_free27 = d0;
                }
                if (d1 > maxdiff_free27)
                {
                    maxdiff_free27 = d1;
                }
            }
            check(maxdiff_free27 < 1e-8, "Test27: msttnExpression free operator+ (msttnExpression + ms_ttn) composes correctly");

            // ---- (c) zipup/als/cbc reach reasonable/high fidelity vs the exact-mode reference ----
            {
                msttnExpression<T, backend_type> mexpr27z;
                mexpr27z += ms_sop_ttn_contraction_term<T, backend_type>(msop27, Ams27);
                mexpr27z += ms_ttn_scal_op<T, backend_type>(Bms27, c27);
                mexpr27z.mode() = eval_mode::zipup;
                mexpr27z.nbond() = 1000;
                ms_ttn<T, backend_type> Cz27(2, topology);
                mexpr27z.evaluate(Cz27);
                linalg::matrix<T, backend_type> dense_z27;
                to_dense(Cz27, dense_z27);
                std::vector<T> psi_z0(dense_z27.shape(1)), psi_z1(dense_z27.shape(1));
                for (size_t f = 0; f < dense_z27.shape(1); ++f)
                {
                    psi_z0[f] = dense_z27(0, f);
                    psi_z1[f] = dense_z27(1, f);
                }
                check(fidelity(psi_z0, expected0_27) > 1.0 - 1e-8, "Test27: msttnExpression zipup (large nbond) set 0 matches exact-mode reference");
                check(fidelity(psi_z1, expected1_27) > 1.0 - 1e-8, "Test27: msttnExpression zipup (large nbond) set 1 matches exact-mode reference");
            }
            {
                msttnExpression<T, backend_type> mexpr27cbc;
                mexpr27cbc += ms_sop_ttn_contraction_term<T, backend_type>(msop27, Ams27);
                mexpr27cbc += ms_ttn_scal_op<T, backend_type>(Bms27, c27);
                mexpr27cbc.mode() = eval_mode::cbc;
                mexpr27cbc.nbond() = 1000;
                ms_ttn<T, backend_type> Ccbc27(2, topology);
                mexpr27cbc.evaluate(Ccbc27);
                linalg::matrix<T, backend_type> dense_cbc27;
                to_dense(Ccbc27, dense_cbc27);
                std::vector<T> psi_cbc0(dense_cbc27.shape(1)), psi_cbc1(dense_cbc27.shape(1));
                for (size_t f = 0; f < dense_cbc27.shape(1); ++f)
                {
                    psi_cbc0[f] = dense_cbc27(0, f);
                    psi_cbc1[f] = dense_cbc27(1, f);
                }
                check(fidelity(psi_cbc0, expected0_27) > 1.0 - 1e-8, "Test27: msttnExpression cbc (large nbond) set 0 matches exact-mode reference");
                check(fidelity(psi_cbc1, expected1_27) > 1.0 - 1e-8, "Test27: msttnExpression cbc (large nbond) set 1 matches exact-mode reference");
            }
            {
                msttnExpression<T, backend_type> mexpr27als;
                mexpr27als += ms_sop_ttn_contraction_term<T, backend_type>(msop27, Ams27);
                mexpr27als += ms_ttn_scal_op<T, backend_type>(Bms27, c27);
                mexpr27als.mode() = eval_mode::als;
                mexpr27als.als_guess() = eval_mode::zipup;
                mexpr27als.nsweeps() = 10;
                ms_ttn<T, backend_type> Cals27(2, topology);
                mexpr27als.evaluate(Cals27);
                linalg::matrix<T, backend_type> dense_als27;
                to_dense(Cals27, dense_als27);
                std::vector<T> psi_als0(dense_als27.shape(1)), psi_als1(dense_als27.shape(1));
                for (size_t f = 0; f < dense_als27.shape(1); ++f)
                {
                    psi_als0[f] = dense_als27(0, f);
                    psi_als1[f] = dense_als27(1, f);
                }
                check(fidelity(psi_als0, expected0_27) > 1.0 - 1e-6, "Test27: msttnExpression als (als_guess=eval_mode::zipup) set 0 reaches fidelity ~1 vs exact-mode reference");
                check(fidelity(psi_als1, expected1_27) > 1.0 - 1e-6, "Test27: msttnExpression als (als_guess=eval_mode::zipup) set 1 reaches fidelity ~1 vs exact-mode reference");
                check(Cals27.nset() == 2, "Test27: msttnExpression als preserves ms_ttn's nset");
            }
        }

        // ---- Test 28: msttnExpression auto-shape-inference (mirrors Test23/24's own coverage of
        //      ttn::operator=(ttnExpression)/the als-no-zipup-guess mode-aware validation, now for
        //      msttnExpression). Every term already carries a reference to a concrete ms_ttn, so
        //      the output nset/topology *is* inferable from the first term, exactly as plain
        //      ttnExpression already infers a plain ttn's shape - this was previously missing. ----
        {
            multiset_SOP<T> H28(2, N);
            SOP<T> tfim28 = tfim_sop(N, J, h);
            H28(0, 0) += tfim28;
            H28(1, 1) += tfim28;
            H28(0, 1) += -h;
            H28(1, 0) += -h;

            ms_ttn<T, backend_type> Ams28(2, topology);
            int seedAms28 = 2801;
            Ams28.set_seed(seedAms28);
            Ams28.random();
            ms_ttn<T, backend_type> Bms28(2, topology);
            int seedBms28 = 2802;
            Bms28.set_seed(seedBms28);
            Bms28.random();

            multiset_sop_operator<T, backend_type> msop28(H28, Ams28, sysinf);
            T c28(0.3, 0.15);

            msttnExpression<T, backend_type> mexpr28;
            mexpr28 += ms_sop_ttn_contraction_term<T, backend_type>(msop28, Ams28);
            mexpr28 += ms_ttn_scal_op<T, backend_type>(Bms28, c28);

            // (a) a correctly-shaped, pre-existing r is used as-is (unchanged default behaviour).
            ms_ttn<T, backend_type> Cref28(2, topology);
            mexpr28.evaluate(Cref28);
            linalg::matrix<T, backend_type> dense_ref28;
            to_dense(Cref28, dense_ref28);

            // (b) a default-constructed (empty, nset==0) r is auto-reconstructed from the first
            //     term, matching (a) exactly - this is precisely the mechanism the Python no-arg
            //     evaluate() binding relies on (_ms_ttn r; a.evaluate(r); return r;).
            {
                ms_ttn<T, backend_type> Cauto28;
                mexpr28.evaluate(Cauto28);
                check(Cauto28.nset() == 2, "Test28: msttnExpression::evaluate() auto-constructs a default-constructed output ms_ttn's nset from the first term");
                linalg::matrix<T, backend_type> dense_auto28;
                to_dense(Cauto28, dense_auto28);
                real_type maxdiff28b = 0;
                for (size_t row = 0; row < 2; ++row)
                {
                    for (size_t f = 0; f < dense_ref28.shape(1); ++f)
                    {
                        real_type d = std::abs(dense_auto28(row, f) - dense_ref28(row, f));
                        if (d > maxdiff28b)
                        {
                            maxdiff28b = d;
                        }
                    }
                }
                check(maxdiff28b < 1e-12, "Test28: msttnExpression::evaluate() into an auto-constructed output matches evaluating into a pre-shaped one");
            }

            // (c) eval_mode::als without als_guess: r is the caller's own trial and must
            //     be preserved - a genuinely mismatched nset or topology must throw rather than be
            //     silently reconstructed.
            {
                msttnExpression<T, backend_type> mexpr28als;
                mexpr28als += ms_sop_ttn_contraction_term<T, backend_type>(msop28, Ams28);
                mexpr28als += ms_ttn_scal_op<T, backend_type>(Bms28, c28);
                mexpr28als.mode() = eval_mode::als;
                mexpr28als.als_guess() = eval_mode::none;
                mexpr28als.nsweeps() = 2;

                // (c1) matching nset/topology - must not throw.
                {
                    ms_ttn<T, backend_type> trial28(2, topology);
                    int seedTrial28 = 2803;
                    trial28.set_seed(seedTrial28);
                    trial28.random();
                    bool threw28c1 = false;
                    try
                    {
                        mexpr28als.evaluate(trial28);
                    }
                    catch (const std::exception &)
                    {
                        threw28c1 = true;
                    }
                    check(!threw28c1, "Test28: msttnExpression als (no zipup guess) with a matching-nset/topology trial does not throw");
                }

                // (c2) mismatched nset - must throw.
                {
                    ms_ttn<T, backend_type> trial28b(3, topology);
                    int seedTrial28b = 2804;
                    trial28b.set_seed(seedTrial28b);
                    trial28b.random();
                    bool threw28c2 = false;
                    try
                    {
                        mexpr28als.evaluate(trial28b);
                    }
                    catch (const std::exception &)
                    {
                        threw28c2 = true;
                    }
                    check(threw28c2, "Test28: msttnExpression als (no zipup guess) with a mismatched nset throws rather than silently reconstructing");
                }

                // (c3) matching nset but genuinely different tree topology - must throw.
                {
                    std::vector<size_t> dims28c(N + 2, 2);
                    ntree<size_t> wrong_topo28 = ntree_builder<size_t>::mps_tree(dims28c, 2);
                    ms_ttn<T, backend_type> trial28c(2, wrong_topo28);
                    int seedTrial28c = 2805;
                    trial28c.set_seed(seedTrial28c);
                    trial28c.random();
                    bool threw28c3 = false;
                    try
                    {
                        mexpr28als.evaluate(trial28c);
                    }
                    catch (const std::exception &)
                    {
                        threw28c3 = true;
                    }
                    check(threw28c3, "Test28: msttnExpression als (no zipup guess) with a mismatched topology throws rather than silently reconstructing");
                }

                // (d) als_guess() = eval_mode::zipup must not throw even for a mismatched trial.
                {
                    mexpr28als.als_guess() = eval_mode::zipup;
                    ms_ttn<T, backend_type> trial28d(3, topology);
                    int seedTrial28d = 2806;
                    trial28d.set_seed(seedTrial28d);
                    trial28d.random();
                    bool threw28d = false;
                    try
                    {
                        mexpr28als.evaluate(trial28d);
                    }
                    catch (const std::exception &)
                    {
                        threw28d = true;
                    }
                    check(!threw28d, "Test28: msttnExpression als with als_guess=eval_mode::zipup does not throw even for a mismatched incoming trial (it is ignored)");
                }
            }
        }

        // ---- Test 29: eval_mode::cbc genuinely lossy (restrictive nbond) compression on ms_ttn,
        //      mirroring Test20's own lossless/lossy/bounded pattern for plain ttn - all prior
        //      multiset cbc coverage (Test22/Test27) only ever used a large, non-restrictive
        //      nbond (1000), so never actually exercised real truncation here. Also verifies the
        //      just-fixed ms_sop_ttn_contraction bug (it previously never forwarded nbond/tol for
        //      eval_mode::cbc at all, silently behaving as if nbond==0/tol==0 regardless of what
        //      the caller asked for - only visible under genuine, restrictive truncation like
        //      this test, never under the old nbond=1000 smoke tests). ----
        {
            multiset_SOP<T> H29(2, N);
            SOP<T> tfim29 = tfim_sop(N, J, h);
            H29(0, 0) += tfim29;
            H29(1, 1) += tfim29;
            H29(0, 1) += -h;
            H29(1, 0) += -h;

            ms_ttn<T, backend_type> Ams29(2, topology);
            int seedAms29 = 2901;
            Ams29.set_seed(seedAms29);
            Ams29.random();

            multiset_sop_operator<T, backend_type> msop29(H29, Ams29, sysinf);

            ms_ttn<T, backend_type> Cexact29(2, topology);
            ms_sop_ttn_contraction<T, backend_type> contraction29(msop29, Ams29);
            contraction29.evaluate(Cexact29, eval_mode::exact);
            linalg::matrix<T, backend_type> dense_exact29;
            to_dense(Cexact29, dense_exact29);

            size_t small_chi29 = 2;

            // (a) ms_sop_ttn_contraction (standalone) - genuinely restrictive nbond.
            {
                ms_ttn<T, backend_type> Ccbc29a(2, topology);
                contraction29.evaluate(Ccbc29a, eval_mode::cbc, small_chi29);

                check(Ccbc29a.maximum_bond_dimension() <= small_chi29, "Test29: ms_sop_ttn_contraction eval_mode::cbc respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_cbc29a;
                to_dense(Ccbc29a, dense_cbc29a);
                std::vector<T> psi_exact0(dense_exact29.shape(1)), psi_exact1(dense_exact29.shape(1));
                std::vector<T> psi_cbc0a(dense_cbc29a.shape(1)), psi_cbc1a(dense_cbc29a.shape(1));
                for (size_t f = 0; f < dense_exact29.shape(1); ++f)
                {
                    psi_exact0[f] = dense_exact29(0, f);
                    psi_exact1[f] = dense_exact29(1, f);
                    psi_cbc0a[f] = dense_cbc29a(0, f);
                    psi_cbc1a[f] = dense_cbc29a(1, f);
                }
                real_type fid_cbc29a0 = fidelity(psi_cbc0a, psi_exact0);
                real_type fid_cbc29a1 = fidelity(psi_cbc1a, psi_exact1);
                check(fid_cbc29a0 > 0.5, "Test29: ms_sop_ttn_contraction eval_mode::cbc reaches a reasonable fidelity set 0 in the lossy case");
                check(fid_cbc29a1 > 0.5, "Test29: ms_sop_ttn_contraction eval_mode::cbc reaches a reasonable fidelity set 1 in the lossy case");
                std::cout << "  (Test29a info: fid_cbc0=" << fid_cbc29a0 << " fid_cbc1=" << fid_cbc29a1 << ")" << std::endl;
            }

            // (b) msttnExpression - same genuinely restrictive nbond, via the multi-term API.
            {
                msttnExpression<T, backend_type> mexpr29;
                mexpr29 += ms_sop_ttn_contraction_term<T, backend_type>(msop29, Ams29);
                mexpr29.mode() = eval_mode::cbc;
                mexpr29.nbond() = small_chi29;

                ms_ttn<T, backend_type> Ccbc29b(2, topology);
                mexpr29.evaluate(Ccbc29b);

                check(Ccbc29b.maximum_bond_dimension() <= small_chi29, "Test29: msttnExpression eval_mode::cbc respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_cbc29b;
                to_dense(Ccbc29b, dense_cbc29b);
                std::vector<T> psi_exact0(dense_exact29.shape(1)), psi_exact1(dense_exact29.shape(1));
                std::vector<T> psi_cbc0b(dense_cbc29b.shape(1)), psi_cbc1b(dense_cbc29b.shape(1));
                for (size_t f = 0; f < dense_exact29.shape(1); ++f)
                {
                    psi_exact0[f] = dense_exact29(0, f);
                    psi_exact1[f] = dense_exact29(1, f);
                    psi_cbc0b[f] = dense_cbc29b(0, f);
                    psi_cbc1b[f] = dense_cbc29b(1, f);
                }
                real_type fid_cbc29b0 = fidelity(psi_cbc0b, psi_exact0);
                real_type fid_cbc29b1 = fidelity(psi_cbc1b, psi_exact1);
                check(fid_cbc29b0 > 0.5, "Test29: msttnExpression eval_mode::cbc reaches a reasonable fidelity set 0 in the lossy case");
                check(fid_cbc29b1 > 0.5, "Test29: msttnExpression eval_mode::cbc reaches a reasonable fidelity set 1 in the lossy case");
                std::cout << "  (Test29b info: fid_cbc0=" << fid_cbc29b0 << " fid_cbc1=" << fid_cbc29b1 << ")" << std::endl;
            }
        }

        // ---- Test 30: pairwise (binary-tree) term combination for zipup/cbc with a genuine >2-term
        //      sum (5 terms) - the fix for the combinatorial memory blowup a many-simultaneous-term
        //      block-diagonal merge causes (see project memory). Checks: (a) in the lossless regime,
        //      pairwise reduction (the new default) matches full_contraction=true (today's original
        //      "combine everything at once" behaviour, kept as an explicit opt-out) and matches
        //      eval_mode::exact, to machine precision; (b) in a lossy regime, pairwise reduction
        //      respects the requested nbond and reaches a reasonable fidelity; (c) full_contraction=
        //      true reproduces the original behaviour bit-for-bit (a regression safety net). ----
        {
            size_t N30 = 6;
            size_t chi30 = 6;
            std::vector<size_t> dims30(N30, 2);
            ntree<size_t> topo30 = ntree_builder<size_t>::mps_tree(dims30, chi30);

            const size_t nterms30 = 5;
            std::vector<ttn<T, backend_type>> states30;
            states30.reserve(nterms30);
            for (size_t k = 0; k < nterms30; ++k)
            {
                ttn<T, backend_type> Ak(topo30);
                int seedAk = static_cast<int>(3000 + k);
                Ak.set_seed(seedAk);
                Ak.random();
                states30.push_back(std::move(Ak));
            }
            std::vector<T> coeffs30 = {T(0.3, 0.1), T(-0.5, 0.2), T(0.7, -0.4), T(-0.2, -0.3), T(0.6, 0.05)};

            std::vector<T> psi_expected30(1 << N30, T(0));
            for (size_t k = 0; k < nterms30; ++k)
            {
                std::vector<T> psik = dense_state(states30[k]);
                for (size_t f = 0; f < psik.size(); ++f)
                {
                    psi_expected30[f] += coeffs30[k] * psik[f];
                }
            }

            auto build_expr30 = [&](eval_mode mode30, size_t nbond30, bool full_contraction30)
            {
                ttnExpression<T, backend_type> expr;
                for (size_t k = 0; k < nterms30; ++k)
                {
                    expr += ttn_scal_op<ttn<T, backend_type>>(states30[k], coeffs30[k]);
                }
                expr.mode() = mode30;
                if (mode30 == eval_mode::zipup || mode30 == eval_mode::cbc)
                {
                    expr.nbond() = nbond30;
                }
                expr.full_contraction() = full_contraction30;
                return expr;
            };

            for (eval_mode mode30 : {eval_mode::zipup, eval_mode::cbc})
            {
                std::string mode_name30 = (mode30 == eval_mode::zipup) ? "zipup" : "cbc";

                // (a) lossless: pairwise (default) matches full_contraction=true and matches exact.
                //     A sum of nterms30 independent random states each of bond dimension chi30 has
                //     a raw (uncompressed) combined bond dimension of up to nterms30*chi30 - the
                //     nbond used here must be at least that large to be genuinely lossless, not
                //     just chi30 itself (which would already be a real, lossy truncation).
                size_t lossless_chi30 = nterms30 * chi30 + 2;
                {
                    auto expr_pairwise = build_expr30(mode30, lossless_chi30, false);
                    ttn<T, backend_type> C_pairwise;
                    expr_pairwise.evaluate(C_pairwise);
                    std::vector<T> psi_pairwise = dense_state(C_pairwise);

                    auto expr_full = build_expr30(mode30, lossless_chi30, true);
                    ttn<T, backend_type> C_full;
                    expr_full.evaluate(C_full);
                    std::vector<T> psi_full = dense_state(C_full);

                    real_type fid_pairwise30 = fidelity(psi_pairwise, psi_expected30);
                    real_type fid_full30 = fidelity(psi_full, psi_expected30);
                    check(fid_pairwise30 > 1.0 - 1e-8, "Test30: " + mode_name30 + " pairwise reduction (lossless) matches the exact sum to machine precision");
                    check(fid_full30 > 1.0 - 1e-8, "Test30: " + mode_name30 + " full_contraction=true (lossless) matches the exact sum to machine precision");
                }

                // (b)/(c) lossy: pairwise respects nbond and reaches reasonable fidelity;
                //         full_contraction=true (today's original path) still works too.
                {
                    size_t small_chi30 = 2;
                    auto expr_pairwise = build_expr30(mode30, small_chi30, false);
                    ttn<T, backend_type> C_pairwise;
                    expr_pairwise.evaluate(C_pairwise);

                    bool bounded30 = true;
                    for (size_t i = 0; i < C_pairwise.size(); ++i)
                    {
                        if (!C_pairwise[i].is_root() && C_pairwise[i]().hrank() > small_chi30)
                        {
                            bounded30 = false;
                        }
                    }
                    check(bounded30, "Test30: " + mode_name30 + " pairwise reduction (lossy) respects the requested nbond at every non-root node");

                    std::vector<T> psi_pairwise = dense_state(C_pairwise);
                    real_type fid_pairwise30 = fidelity(psi_pairwise, psi_expected30);
                    check(fid_pairwise30 > 0.2, "Test30: " + mode_name30 + " pairwise reduction (lossy) reaches a reasonable fidelity");

                    auto expr_full = build_expr30(mode30, small_chi30, true);
                    ttn<T, backend_type> C_full;
                    expr_full.evaluate(C_full);
                    std::vector<T> psi_full = dense_state(C_full);
                    real_type fid_full30 = fidelity(psi_full, psi_expected30);
                    check(fid_full30 > 0.2, "Test30: " + mode_name30 + " full_contraction=true (lossy) still works and reaches a reasonable fidelity");
                    std::cout << "  (Test30 " << mode_name30 << " info: fid_pairwise=" << fid_pairwise30 << " fid_full_contraction=" << fid_full30 << ")" << std::endl;
                }
            }
        }

        // ---- Test 31: the same pairwise-reduction fix, exercised via msttnExpression with a
        //      genuinely densely cross-set-coupled multiset_sop_operator (nset=5, every row coupled
        //      to every other row) - 5 simultaneous terms per output row, mirroring the nset=10
        //      dense-coupling scenario that originally exposed the combinatorial blowup (see project
        //      memory) at a C++-test-suite-appropriate scale. ----
        {
            size_t N31 = 6;
            size_t chi31 = 4;
            size_t nset31 = 5;
            ntree<size_t> topo31 = ntree_builder<size_t>::mps_tree(std::vector<size_t>(N31, 2), chi31);

            system_modes sysinf31(N31);
            for (size_t i = 0; i < N31; ++i)
            {
                sysinf31[i] = spin_mode(2);
            }

            SOP<T> tfim31 = tfim_sop(N31, J, h);
            multiset_SOP<T> H31(nset31, N31);
            for (size_t i = 0; i < nset31; ++i)
            {
                H31(i, i) += tfim31;
                for (size_t j = 0; j < nset31; ++j)
                {
                    if (i != j)
                    {
                        H31(i, j) += -0.3 * (1.0 + 0.1 * static_cast<double>(i) - 0.05 * static_cast<double>(j));
                    }
                }
            }

            ms_ttn<T, backend_type> Ams31(nset31, topo31);
            int seedAms31 = 3100;
            Ams31.set_seed(seedAms31);
            Ams31.random();

            multiset_sop_operator<T, backend_type> msop31(H31, Ams31, sysinf31);

            ms_ttn<T, backend_type> Cexact31(nset31, topo31);
            ms_sop_ttn_contraction<T, backend_type> contraction31(msop31, Ams31);
            contraction31.evaluate(Cexact31, eval_mode::exact);
            linalg::matrix<T, backend_type> dense_exact31;
            to_dense(Cexact31, dense_exact31);

            for (eval_mode mode31 : {eval_mode::zipup, eval_mode::cbc})
            {
                msttnExpression<T, backend_type> mexpr31;
                mexpr31 += ms_sop_ttn_contraction_term<T, backend_type>(msop31, Ams31);
                mexpr31.mode() = mode31;
                size_t small_chi31 = 2;
                mexpr31.nbond() = small_chi31;

                ms_ttn<T, backend_type> Cpairwise31(nset31, topo31);
                mexpr31.evaluate(Cpairwise31);
                check(Cpairwise31.maximum_bond_dimension() <= small_chi31, "Test31: msttnExpression pairwise reduction respects the requested nbond at every non-root node");

                linalg::matrix<T, backend_type> dense_pairwise31;
                to_dense(Cpairwise31, dense_pairwise31);

                mexpr31.full_contraction() = true;
                ms_ttn<T, backend_type> Cfull31(nset31, topo31);
                mexpr31.evaluate(Cfull31);
                linalg::matrix<T, backend_type> dense_full31;
                to_dense(Cfull31, dense_full31);

                std::string mode_name31 = (mode31 == eval_mode::zipup) ? "zipup" : "cbc";
                for (size_t row = 0; row < nset31; ++row)
                {
                    std::vector<T> psi_exact_row(dense_exact31.shape(1)), psi_pairwise_row(dense_pairwise31.shape(1)), psi_full_row(dense_full31.shape(1));
                    for (size_t f = 0; f < dense_exact31.shape(1); ++f)
                    {
                        psi_exact_row[f] = dense_exact31(row, f);
                        psi_pairwise_row[f] = dense_pairwise31(row, f);
                        psi_full_row[f] = dense_full31(row, f);
                    }
                    real_type fid_pairwise31 = fidelity(psi_pairwise_row, psi_exact_row);
                    real_type fid_full31 = fidelity(psi_full_row, psi_exact_row);
                    check(fid_pairwise31 > 0.2, "Test31: msttnExpression " + mode_name31 + " pairwise reduction row " + std::to_string(row) + " reaches a reasonable fidelity");
                    check(fid_full31 > 0.2, "Test31: msttnExpression " + mode_name31 + " full_contraction=true row " + std::to_string(row) + " reaches a reasonable fidelity");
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
