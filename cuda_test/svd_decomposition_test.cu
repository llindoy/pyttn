// Narrow CUDA diagnostic for the SVD/reconstruction path used when moving a TTN
// orthogonality centre from a parent to a child.
#include <linalg/linalg.cuh>
#include <ttns_lib/ttn/orthogonality/decomposition_engine.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <string>
#include <random>

namespace
{
using value_type = std::complex<double>;
using host_backend = linalg::blas_backend;
using host_matrix = linalg::matrix<value_type, host_backend>;
using host_diagonal = linalg::diagonal_matrix<double, host_backend>;

template <typename backend>
host_matrix to_host(const linalg::matrix<value_type, backend> &src)
{
    return host_matrix(src);
}

template <typename backend>
host_diagonal to_host(const linalg::diagonal_matrix<double, backend> &src)
{
    return host_diagonal(src);
}

double max_abs_difference(const host_matrix &a, const host_matrix &b)
{
    if (a.shape() != b.shape())
    {
        return std::numeric_limits<double>::infinity();
    }
    double error = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        error = std::max(error, std::abs(a.at(i) - b.at(i)));
    }
    return error;
}

template <typename backend>
bool run_case(const std::string &backend_label, const std::string &case_label, const host_matrix &input)
{
    using matrix_type = linalg::matrix<value_type, backend>;
    using diagonal_type = linalg::diagonal_matrix<double, backend>;

    matrix_type A(input), U, Vh;
    diagonal_type S;
    linalg::singular_value_decomposition<matrix_type, false> svd(A);
    svd(A, S, U, Vh, true);

    matrix_type SVh, US, reconstructed;
    SVh = S * Vh;
    US = U * S;
    reconstructed = US * Vh;

    // Exercise the exact wrapper used by root_to_leaf_decomposition_engine.
    ttns::orthogonality::decomposition_engine<value_type, backend, false> decomposition;
    matrix_type engine_U(input.shape(0), input.shape(1));
    matrix_type engine_R(input.shape(0), input.shape(1));
    diagonal_type engine_S;
    decomposition.resize(A);
    decomposition(A, engine_U, engine_R, engine_S);
    matrix_type engine_R_transposed(engine_R.shape(1), engine_R.shape(0));
    engine_R_transposed = linalg::trans(engine_R);

    const host_matrix Uh = to_host(U);
    const host_diagonal Sh = to_host(S);
    const host_matrix Vhh = to_host(Vh);
    const host_matrix SVhh = to_host(SVh);
    const host_matrix reconstructedh = to_host(reconstructed);
    const host_matrix engine_Uh = to_host(engine_U);
    const host_matrix engine_Rh = to_host(engine_R);
    const host_matrix engine_Rth = to_host(engine_R_transposed);

    matrix_type engine_reconstructed;
    engine_reconstructed = engine_U * engine_R;
    const double reconstruction_error = max_abs_difference(input, reconstructedh);
    const double engine_reconstruction_error = max_abs_difference(input, to_host(engine_reconstructed));
    const bool passed = reconstruction_error < 1e-12 && engine_reconstruction_error < 1e-12;

    std::cout << "CASE backend=" << backend_label << " name=" << case_label
              << " reconstruction_error=" << reconstruction_error
              << " engine_reconstruction_error=" << engine_reconstruction_error
              << " status=" << (passed ? "PASS" : "FAIL") << '\n'
              << "input\n" << input << '\n'
              << "U\n" << Uh << '\n'
              << "S\n" << Sh << '\n'
              << "Vh\n" << Vhh << '\n'
              << "S_times_Vh\n" << SVhh << '\n'
              << "engine_U\n" << engine_Uh << '\n'
              << "engine_R_before_transpose\n" << engine_Rh << '\n'
              << "engine_R_after_transpose\n" << engine_Rth << std::endl;
    return passed;
}

host_matrix rank_one_diagonal()
{
    host_matrix A(2, 2);
    A.fill_zeros();
    A(0, 0) = value_type(1);
    return A;
}

host_matrix rank_one_offdiagonal()
{
    host_matrix A(2, 2);
    A.fill_zeros();
    A(0, 1) = value_type(1);
    return A;
}

host_matrix full_rank_complex()
{
    host_matrix A(2, 2);
    A(0, 0) = value_type(1, 1);
    A(0, 1) = value_type(2, 0);
    A(1, 0) = value_type(0, 3);
    A(1, 1) = value_type(4, -1);
    return A;
}

host_matrix random_large(std::size_t n, unsigned seed)
{
    host_matrix A(n, n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            A(i, j) = value_type(dist(gen), dist(gen));
        }
    }
    return A;
}
} // namespace


namespace
{
// curand normal generation requires even counts; the real-typed fills must
// handle odd lengths via the tail path.  Regression for the odd-length
// real-ttn failure: fill odd and even real/complex device arrays and check
// finiteness and crude moments.
bool run_rng_oddeven()
{
    bool passed = true;
    linalg::random_engine<linalg::cuda_backend> rng;
    rng.set_seed(1234);
    for (std::size_t n : {8ul, 7ul, 1ul, 33ul, 32ul})
    {
        try
        {
            linalg::vector<double, linalg::cuda_backend> vr(n);
            rng.fill_normal(vr);
            linalg::vector<double> hr(vr);
            double m1 = 0, m2 = 0;
            bool finite = true;
            for (std::size_t i = 0; i < n; ++i)
            {
                finite = finite && std::isfinite(hr(i));
                m1 += hr(i);
                m2 += hr(i) * hr(i);
            }
            const bool ok = finite && (n < 16 || (std::abs(m1 / n) < 1.5 && m2 / n > 0.2 && m2 / n < 5.0));
            std::cout << "CASE backend=cuda name=rng_real_n" << n
                      << " status=" << (ok ? "PASS" : "FAIL") << std::endl;
            passed &= ok;

            linalg::vector<std::complex<double>, linalg::cuda_backend> vc(n);
            rng.fill_normal(vc);
            linalg::vector<std::complex<double>> hc(vc);
            bool cfinite = true;
            for (std::size_t i = 0; i < n; ++i)
            {
                cfinite = cfinite && std::isfinite(std::real(hc(i))) && std::isfinite(std::imag(hc(i)));
            }
            std::cout << "CASE backend=cuda name=rng_complex_n" << n
                      << " status=" << (cfinite ? "PASS" : "FAIL") << std::endl;
            passed &= cfinite;
        }
        catch (const std::exception &ex)
        {
            std::cout << "CASE backend=cuda name=rng_n" << n << " status=FAIL (threw: "
                      << ex.what() << ")" << std::endl;
            passed = false;
        }
    }
    return passed;
}
} // namespace

int main()
{
    try
    {
        bool passed = true;
        passed &= run_case<host_backend>("blas", "rank_one_diagonal", rank_one_diagonal());
        passed &= run_case<host_backend>("blas", "rank_one_offdiagonal", rank_one_offdiagonal());
        passed &= run_case<host_backend>("blas", "full_rank_complex", full_rank_complex());

        linalg::cuda_backend::initialise(0, 1);
        passed &= run_case<linalg::cuda_backend>("cuda", "rank_one_diagonal", rank_one_diagonal());
        passed &= run_case<linalg::cuda_backend>("cuda", "rank_one_offdiagonal", rank_one_offdiagonal());
        passed &= run_case<linalg::cuda_backend>("cuda", "full_rank_complex", full_rank_complex());
        // Multi-tile regression check: TILE_DIM for double-complex dgmm kernels
        // is 16, so a 2x2 case (the ones above) never exercises more than one
        // thread block.  Real adaptive-TDVP tensors at chi ~16-24 routinely
        // cross tile boundaries; this checks a size that spans full tiles
        // (32 = 2*16), a size with a partial trailing tile (40 = 2*16+8), and
        // a size matching the actual failing regime (48, the Holstein test's
        // bond-dimension cap).
        for (std::size_t n : {32u, 40u, 48u})
        {
            passed &= run_case<host_backend>("blas", "random_" + std::to_string(n), random_large(n, 12345u + n));
            passed &= run_case<linalg::cuda_backend>("cuda", "random_" + std::to_string(n), random_large(n, 12345u + n));
        }
        passed &= run_rng_oddeven();
        linalg::cuda_backend::destroy();
        return passed ? 0 : 1;
    }
    catch (const std::exception &ex)
    {
        std::cerr << "FAILED with exception: " << ex.what() << std::endl;
        if (linalg::cuda_backend::environment().is_initialised())
        {
            linalg::cuda_backend::destroy();
        }
        return 1;
    }
}
