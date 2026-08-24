// Benchmark: does cuda_backend::parallel_for's multi-stream dispatch actually
// help wall-clock time for the multiset Holstein TDVP sweep at small bond
// dimension (where individual kernels are unlikely to saturate the device),
// and does single precision buy back some of the overhead relative to
// double precision?  Companion to the BLAS thread-scaling numbers gathered
// with src/multiset_holstein_diagnostic.cpp - this is the CUDA-backend,
// stream-count analogue.
#define TTNS_REGISTER_COMPLEX_DOUBLE_OPERATOR

#include <linalg/linalg.cuh>

#include <ttns_lib/ttns.hpp>

#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>

#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ttns;

template <typename T>
void run(size_t N, size_t nbose, size_t chi, size_t nsteps, size_t nstreams)
{
    using backend_type = linalg::cuda_backend;
    using real_type = typename linalg::get_real_type<T>::type;

    backend_type::initialise(0, nstreams);

    real_type g = 0.5, w0 = 1.0, J = -1.0;

    system_modes sysinf(N);
    for (size_t i = 0; i < N; ++i) { sysinf[i] = boson_mode(nbose); }

    multiset_SOP<T> H(N, N);
    for (size_t i = 0; i < N; ++i)
    {
        size_t j = (i + 1) % N;
        H(i, j) += J;
        H(j, i) += J;
    }
    for (size_t i = 0; i < N; ++i)
    {
        for (size_t j = 0; j < N; ++j) { H(i, i) += w0 * sOP("n", j); }
    }
    for (size_t i = 0; i < N; ++i)
    {
        H(i, i) += g * (sOP("adag", i) + sOP("a", i));
    }

    std::vector<size_t> dims(N, nbose);
    ntree<size_t> topo = ntree_builder<size_t>::mps_tree(dims, size_t(1));
    ntree<size_t> capacity = ntree_builder<size_t>::mps_tree(dims, chi);

    ms_ttn<T, backend_type> A(N, topo, capacity);
    std::vector<std::vector<int>> state(N, std::vector<int>(N, 0));
    std::vector<real_type> coeff(N, real_type(0.0));
    coeff[N / 2] = real_type(1.0);
    A.set_state(coeff, state);

    multiset_sop_operator<T, backend_type> h(H, A, sysinf, true, true, true, 4);

    // nstreams doubles as the set-variable worker count, so successive
    // sweep steps actually issue work round-robin across that many
    // cuda streams via dispatch_work_items<cuda_backend>.
    multiset_adaptive_one_site_tdvp<T, backend_type> sweep(A, h, 12, 1, 6, 2, 1, nstreams);
    sweep.spawning_threshold() = real_type(1e-3);
    sweep.unoccupied_threshold() = real_type(1e-5);
    sweep.minimum_unoccupied() = 1;
    sweep.energy_variance_expansion_enabled() = true;
    sweep.expmv_tol() = real_type(1e-8);
    sweep.dt() = real_type(0.1);
    sweep.coefficient() = T(0.0, -1.0);

    // warm-up step (first call pays for lazy allocations/JIT, exclude from timing)
    sweep(A, h);
    backend_type::synchronise();

    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < nsteps; ++i)
    {
        sweep(A, h);
    }
    backend_type::synchronise();
    auto t1 = std::chrono::steady_clock::now();
    std::chrono::duration<double> elapsed = t1 - t0;

    std::cout << "dtype=" << (std::is_same<real_type, float>::value ? "fp32" : "fp64")
               << " complex=" << (std::is_same<T, real_type>::value ? 0 : 1)
               << " N=" << N << " chi=" << chi << " nstreams=" << nstreams
               << " nsteps=" << nsteps << " elapsed_seconds=" << elapsed.count()
               << " seconds_per_step=" << (elapsed.count() / static_cast<double>(nsteps)) << "\n";

    backend_type::destroy();
}

int main(int argc, char *argv[])
{
    try
    {
        size_t N = 21;
        size_t nbose = 6;
        size_t chi = 8;
        size_t nsteps = 10;
        size_t nstreams = 1;
        std::string dtype = "c128"; // c64 = complex<float>, c128 = complex<double>

        // ./holstein_stream_benchmark.x [N] [chi] [nsteps] [nstreams] [nbose] [dtype: c64|c128]
        if (argc > 1) { N = static_cast<size_t>(std::atoi(argv[1])); }
        if (argc > 2) { chi = static_cast<size_t>(std::atoi(argv[2])); }
        if (argc > 3) { nsteps = static_cast<size_t>(std::atoi(argv[3])); }
        if (argc > 4) { nstreams = static_cast<size_t>(std::atoi(argv[4])); }
        if (argc > 5) { nbose = static_cast<size_t>(std::atoi(argv[5])); }
        if (argc > 6) { dtype = argv[6]; }

        if (dtype == "c64") { run<std::complex<float>>(N, nbose, chi, nsteps, nstreams); }
        else if (dtype == "c128") { run<std::complex<double>>(N, nbose, chi, nsteps, nstreams); }
        else { std::cerr << "unknown dtype " << dtype << "\n"; return 1; }

        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
