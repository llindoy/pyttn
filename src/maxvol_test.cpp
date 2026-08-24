// Standalone C++ regression test for the maxvol / prrLU linear-algebra primitives
// (ttnpp/linalg/decompositions/maxvol/{maxvol.hpp,prrlu.hpp}) that underpin the tree
// cross interpolation feature.  These are pure host-side pivot-selection routines
// (no LAPACK calls, hand-rolled O(r^3) Gauss-Jordan since they only ever operate on
// small pivot-set-sized matrices), so they are checked here against brute-force
// ground truth on small dense matrices, independent of the rest of the TTN machinery.
#include <linalg/linalg.hpp>
#include <linalg/decompositions/maxvol/maxvol.hpp>
#include <linalg/decompositions/maxvol/prrlu.hpp>

#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <random>
#include <vector>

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

template <typename T>
T dense_det(std::vector<std::vector<T>> M)
{
    std::size_t r = M.size();
    T d(1.0);
    for (std::size_t k = 0; k < r; ++k)
    {
        std::size_t piv = k;
        double best = std::abs(M[k][k]);
        for (std::size_t i = k + 1; i < r; ++i)
        {
            if (std::abs(M[i][k]) > best)
            {
                best = std::abs(M[i][k]);
                piv = i;
            }
        }
        if (piv != k)
        {
            std::swap(M[piv], M[k]);
            d = -d;
        }
        if (std::abs(M[k][k]) < 1e-300)
        {
            return T(0.0);
        }
        d *= M[k][k];
        for (std::size_t i = k + 1; i < r; ++i)
        {
            T factor = M[i][k] / M[k][k];
            for (std::size_t j = k; j < r; ++j)
            {
                M[i][j] -= factor * M[k][j];
            }
        }
    }
    return d;
}

// maxvol should find (close to) the maximum-volume r x r submatrix of a random tall
// matrix, and A * A[rows,:]^{-1} should have every entry bounded by tol.
static void test_maxvol_optimality()
{
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    int n = 8, r = 3;

    bool volume_ok = true, bound_ok = true;
    for (int trial = 0; trial < 20; ++trial)
    {
        linalg::matrix<double, backend_type> A(n, r);
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < r; ++j)
            {
                A(i, j) = dist(rng);
            }
        }

        double best_vol = -1.0;
        std::vector<int> comb(r);
        std::function<void(int, int)> rec = [&](int start, int depth)
        {
            if (depth == r)
            {
                std::vector<std::vector<double>> sub(r, std::vector<double>(r));
                for (int i = 0; i < r; ++i)
                {
                    for (int j = 0; j < r; ++j)
                    {
                        sub[i][j] = A(comb[i], j);
                    }
                }
                double v = std::abs(dense_det(sub));
                if (v > best_vol)
                {
                    best_vol = v;
                }
                return;
            }
            for (int i = start; i < n; ++i)
            {
                comb[depth] = i;
                rec(i + 1, depth + 1);
            }
        };
        rec(0, 0);

        linalg::maxvol<double> mv;
        std::vector<std::size_t> rows;
        linalg::matrix<double, backend_type> Ainv;
        mv(A, rows, &Ainv, 1.01, 100);

        std::vector<std::vector<double>> sub(r, std::vector<double>(r));
        for (int i = 0; i < r; ++i)
        {
            for (int j = 0; j < r; ++j)
            {
                sub[i][j] = A(rows[i], j);
            }
        }
        double found_vol = std::abs(dense_det(sub));
        if (!(found_vol > 0.0 && found_vol >= best_vol / (r * r) - 1e-12))
        {
            volume_ok = false;
        }

        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < r; ++j)
            {
                double acc = 0.0;
                for (int k = 0; k < r; ++k)
                {
                    acc += A(i, k) * Ainv(k, j);
                }
                if (std::abs(acc) > 1.01 + 1e-8)
                {
                    bound_ok = false;
                }
            }
        }
    }
    check(volume_ok, "maxvol: selected submatrix volume within factor r^2 of the brute-force optimum (20 random trials)");
    check(bound_ok, "maxvol: A * A[rows,:]^{-1} bounded by tol=1.01 everywhere (20 random trials)");
}

static void test_maxvol_complex()
{
    std::mt19937 rng(7);
    std::normal_distribution<double> dist(0.0, 1.0);
    int n = 6, r = 3;
    linalg::matrix<std::complex<double>, backend_type> A(n, r);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < r; ++j)
        {
            A(i, j) = std::complex<double>(dist(rng), dist(rng));
        }
    }

    linalg::maxvol<std::complex<double>> mv;
    std::vector<std::size_t> rows;
    mv(A, rows);
    check(rows.size() == 3, "maxvol: complex-valued matrix returns the requested rank");
}

static void test_maxvol_edge_cases()
{
    std::mt19937 rng(321);
    std::normal_distribution<double> dist(0.0, 1.0);

    {
        linalg::matrix<double, backend_type> A(4, 4);
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                A(i, j) = dist(rng);
            }
        }
        linalg::maxvol<double> mv;
        std::vector<std::size_t> rows;
        mv(A, rows);
        std::vector<bool> seen(4, false);
        bool distinct = (rows.size() == 4);
        for (auto r : rows)
        {
            if (seen[r])
            {
                distinct = false;
            }
            seen[r] = true;
        }
        check(distinct, "maxvol: square input (r == n) selects all n rows exactly once");
    }

    {
        linalg::matrix<double, backend_type> A(6, 1);
        for (int i = 0; i < 6; ++i)
        {
            A(i, 0) = dist(rng);
        }
        linalg::maxvol<double> mv;
        std::vector<std::size_t> rows;
        mv(A, rows);
        double best = 0.0;
        for (int i = 0; i < 6; ++i)
        {
            best = std::max(best, std::abs(A(i, 0)));
        }
        check(rows.size() == 1 && std::abs(std::abs(A(rows[0], 0)) - best) < 1e-12, "maxvol: r == 1 selects the largest-magnitude entry");
    }
}

static void test_prrlu_exact_rank()
{
    std::mt19937 rng(123);
    std::normal_distribution<double> dist(0.0, 1.0);
    int n = 10, m = 8, k = 4;

    std::vector<std::vector<double>> U(n, std::vector<double>(k)), V(k, std::vector<double>(m));
    for (auto &row : U)
        for (auto &v : row)
            v = dist(rng);
    for (auto &row : V)
        for (auto &v : row)
            v = dist(rng);

    linalg::matrix<double, backend_type> A(n, m);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            double acc = 0.0;
            for (int p = 0; p < k; ++p)
            {
                acc += U[i][p] * V[p][j];
            }
            A(i, j) = acc;
        }
    }

    linalg::prrlu<double> plu;
    linalg::prrlu<double>::result res;
    plu(A, res, 1e-10, 0, linalg::pivot_strategy::full);
    check(static_cast<int>(res.rank) == k, "prrlu: recovers the exact rank of a synthetic rank-4 matrix");

    // Gauss-Jordan invert of the selected pivot submatrix, then check the cross
    // approximation A[:,J] Ahat^{-1} A[I,:] reproduces A exactly.
    std::vector<std::vector<double>> Ahat(k, std::vector<double>(k)), Ainv(k, std::vector<double>(k, 0.0));
    for (int i = 0; i < k; ++i)
    {
        for (int j = 0; j < k; ++j)
        {
            Ahat[i][j] = A(res.rows[i], res.cols[j]);
        }
        Ainv[i][i] = 1.0;
    }
    {
        auto W = Ahat;
        for (int p = 0; p < k; ++p)
        {
            int piv = p;
            double best = std::abs(W[p][p]);
            for (int i = p + 1; i < k; ++i)
            {
                if (std::abs(W[i][p]) > best)
                {
                    best = std::abs(W[i][p]);
                    piv = i;
                }
            }
            std::swap(W[piv], W[p]);
            std::swap(Ainv[piv], Ainv[p]);
            double pv = W[p][p];
            for (int j = 0; j < k; ++j)
            {
                W[p][j] /= pv;
                Ainv[p][j] /= pv;
            }
            for (int i = 0; i < k; ++i)
            {
                if (i == p)
                    continue;
                double f = W[i][p];
                for (int j = 0; j < k; ++j)
                {
                    W[i][j] -= f * W[p][j];
                    Ainv[i][j] -= f * Ainv[p][j];
                }
            }
        }
    }

    double maxerr = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            double acc = 0.0;
            for (int a = 0; a < k; ++a)
            {
                for (int b = 0; b < k; ++b)
                {
                    acc += A(i, res.cols[a]) * Ainv[a][b] * A(res.rows[b], j);
                }
            }
            maxerr = std::max(maxerr, std::abs(acc - A(i, j)));
        }
    }
    check(maxerr < 1e-9, "prrlu: cross approximation from selected pivots reproduces A to machine precision (err=" + std::to_string(maxerr) + ")");
}

static void test_prrlu_tolerance_truncation()
{
    std::mt19937 rng(99);
    std::normal_distribution<double> dist(0.0, 1.0);
    int n = 10, m = 10;
    std::vector<double> svals = {1.0, 0.1, 0.01, 1e-8, 1e-9};
    int k = static_cast<int>(svals.size());
    std::vector<std::vector<double>> U(n, std::vector<double>(k)), V(k, std::vector<double>(m));
    for (auto &row : U)
        for (auto &v : row)
            v = dist(rng);
    for (auto &row : V)
        for (auto &v : row)
            v = dist(rng);
    linalg::matrix<double, backend_type> A(n, m);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            double acc = 0.0;
            for (int p = 0; p < k; ++p)
            {
                acc += svals[p] * U[i][p] * V[p][j];
            }
            A(i, j) = acc;
        }
    }

    linalg::prrlu<double> plu;
    linalg::prrlu<double>::result res;
    plu(A, res, 1e-6, 0, linalg::pivot_strategy::full);
    check(res.rank == 3, "prrlu: tolerance-driven truncation keeps the O(1)-O(1e-2) singular tier and drops the O(1e-8)-O(1e-9) tier (rank=" + std::to_string(res.rank) + ")");
}

static void test_prrlu_rook_vs_full()
{
    std::mt19937 rng(55);
    std::normal_distribution<double> dist(0.0, 1.0);
    int n = 12, m = 9, k = 5;
    std::vector<std::vector<double>> U(n, std::vector<double>(k)), V(k, std::vector<double>(m));
    for (auto &row : U)
        for (auto &v : row)
            v = dist(rng);
    for (auto &row : V)
        for (auto &v : row)
            v = dist(rng);
    linalg::matrix<double, backend_type> A(n, m);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            double acc = 0.0;
            for (int p = 0; p < k; ++p)
            {
                acc += U[i][p] * V[p][j];
            }
            A(i, j) = acc;
        }
    }

    linalg::prrlu<double> plu_full, plu_rook;
    linalg::prrlu<double>::result rf, rr;
    plu_full(A, rf, 1e-10, 0, linalg::pivot_strategy::full);
    plu_rook(A, rr, 1e-10, 0, linalg::pivot_strategy::rook);
    check(static_cast<int>(rf.rank) == k, "prrlu: full pivoting recovers exact rank");
    check(static_cast<int>(rr.rank) == k, "prrlu: rook pivoting recovers exact rank");
}

int main()
{
    try
    {
        test_maxvol_optimality();
        test_maxvol_complex();
        test_maxvol_edge_cases();
        test_prrlu_exact_rank();
        test_prrlu_tolerance_truncation();
        test_prrlu_rook_vs_full();

        std::cout << (g_failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << std::endl;
        return g_failures == 0 ? 0 : 1;
    }
    catch (const std::exception &ex)
    {
        logging::error(ex.what());
        return 1;
    }
}
