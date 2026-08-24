// Standalone benchmark isolating the three dominant per-node kernels of a
// single-site TDVP sweep - environment evaluation (update_env_up/down),
// tensor update (update_site_tensor, i.e. the Krylov expmv step), and
// orthogonality shift (decompose_{down,up}_and_apply_to_node, i.e. the
// QR-based gauge move) - on a balanced binary-tree TTN, across bond
// dimension chi, Hamiltonian-sum thread count, and (optionally) a number of
// independent workers launched concurrently from inside an
// `#pragma omp parallel for` region, to see how a given BLAS vendor's own
// internal threading behaves when this workload is itself called from
// within outer OpenMP parallelism (e.g. an ensemble/multi-trajectory
// driver). Requires the library to be compiled with -DPYTTN_PROFILE_SWEEP
// for the phase timing accumulators in sweeping_algorithm.hpp to be active;
// otherwise all three report zero.
//
// Usage: ./binary_tree_blas_benchmark.x <Nleaves> <nbose> <chi> <nsteps> <opsum_nthreads> <nconcurrent>

#include <ttns_lib/ttns.hpp>
#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>
#include <ttns_lib/operators/sop_operator.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>
#include <common/omp.hpp>

#include <chrono>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace ttns;

struct worker_result
{
    double total = 0.0;
    double env_time = 0.0;
    double update_time = 0.0;
    double orthog_time = 0.0;
};

worker_result run_worker(size_t Nleaves, size_t nbose, size_t chi, size_t nsteps, size_t opsum_nthreads)
{
    using real_type = double;
    using T = std::complex<real_type>;
    using backend_type = linalg::blas_backend;

    system_modes sysinf(Nleaves);
    for (size_t i = 0; i < Nleaves; ++i) { sysinf[i] = boson_mode(nbose); }

    real_type w0 = 1.0;
    real_type Jc = -0.5;
    SOP<T> H(Nleaves);
    for (size_t i = 0; i < Nleaves; ++i)
    {
        H += w0 * sOP("n", i);
        size_t j = i + 1;
        if (j < Nleaves)
        {
            H += Jc * (sOP("adag", i) * sOP("a", j));
            H += Jc * (sOP("adag", j) * sOP("a", i));
        }
    }

    // one_site_tdvp is non-adaptive (no bond-dimension expansion), so the
    // *actual* bond dimension used throughout the sweep is whatever
    // "topology" specifies - there is no separate, larger "capacity"
    // ceiling to grow into. Both trees must therefore carry chi.
    std::vector<size_t> dims(Nleaves, nbose);
    std::vector<std::vector<size_t>> linds;
    auto fl_chi = [chi](size_t) -> size_t { return chi; };
    ntree<size_t> topology = ntree_builder<size_t>::balanced_tree(Nleaves, 2, fl_chi, linds);
    for (size_t i = 0; i < linds.size(); ++i) { topology.at(linds[i]).insert(dims[i]); }
    ntree_builder<size_t>::sanitise_tree(topology, false);

    ttn<T, backend_type> A(topology, topology);
    std::vector<size_t> state(Nleaves, 0);
    A.set_state(state);

    sop_operator<T, backend_type> op(H, A, sysinf);

    one_site_tdvp<T, backend_type> sweep(A, op, 12, 1, opsum_nthreads, 1);
    sweep.dt() = 0.01;
    sweep.coefficient() = T(0.0, -1.0);
    sweep.use_time_dependent_hamiltonian() = false;
    CALL_AND_HANDLE(sweep.prepare_environment(A, op), "Failed to prepare environment.");

#ifdef PYTTN_PROFILE_SWEEP
    sweep.profile_reset();
#endif
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < nsteps; ++i) { sweep(A, op); }
    auto t1 = std::chrono::high_resolution_clock::now();

    worker_result r;
    r.total = std::chrono::duration<double>(t1 - t0).count();
#ifdef PYTTN_PROFILE_SWEEP
    r.env_time = sweep.profile_env_time();
    r.update_time = sweep.profile_update_time();
    r.orthog_time = sweep.profile_orthog_time();
#endif
    return r;
}

int main(int argc, char *argv[])
{
    try
    {
        linalg::blas_backend::initialise();

        size_t Nleaves = 32;
        size_t nbose = 4;
        size_t chi = 16;
        size_t nsteps = 5;
        size_t opsum_nthreads = 1;
        size_t nconcurrent = 1;

        if (argc > 1) { Nleaves = static_cast<size_t>(std::atoi(argv[1])); }
        if (argc > 2) { nbose = static_cast<size_t>(std::atoi(argv[2])); }
        if (argc > 3) { chi = static_cast<size_t>(std::atoi(argv[3])); }
        if (argc > 4) { nsteps = static_cast<size_t>(std::atoi(argv[4])); }
        if (argc > 5) { opsum_nthreads = static_cast<size_t>(std::atoi(argv[5])); }
        if (argc > 6) { nconcurrent = static_cast<size_t>(std::atoi(argv[6])); }

        std::cout << std::setprecision(6);
        std::cout << "Nleaves=" << Nleaves << " nbose=" << nbose << " chi=" << chi
                  << " ham_threads=" << opsum_nthreads << " nsteps=" << nsteps
                  << " nconcurrent=" << nconcurrent << "\n";

        std::vector<worker_result> results(nconcurrent);
        auto wall0 = std::chrono::high_resolution_clock::now();
        if (nconcurrent == 1)
        {
            results[0] = run_worker(Nleaves, nbose, chi, nsteps, opsum_nthreads);
        }
        else
        {
            // simulate an outer ensemble/multi-trajectory OMP region calling
            // into this same TDVP workload concurrently, to see how a given
            // BLAS vendor's own internal threading behaves under nested/
            // oversubscribed parallelism.
#pragma omp parallel for schedule(dynamic) num_threads(static_cast<int>(nconcurrent))
            for (size_t w = 0; w < nconcurrent; ++w)
            {
                results[w] = run_worker(Nleaves, nbose, chi, nsteps, opsum_nthreads);
            }
        }
        auto wall1 = std::chrono::high_resolution_clock::now();
        double wall = std::chrono::duration<double>(wall1 - wall0).count();

        worker_result sum;
        for (const auto &r : results)
        {
            sum.total += r.total;
            sum.env_time += r.env_time;
            sum.update_time += r.update_time;
            sum.orthog_time += r.orthog_time;
        }
        double n = static_cast<double>(nconcurrent);
        std::cout << "  wall_time_for_region=" << wall << "s (all " << nconcurrent << " workers)\n";
        std::cout << "  per_worker_avg_total=" << sum.total / n << "s\n";
#ifdef PYTTN_PROFILE_SWEEP
        std::cout << "  per_worker_avg env_eval:    " << sum.env_time / n << "s\n";
        std::cout << "  per_worker_avg node_update: " << sum.update_time / n << "s\n";
        std::cout << "  per_worker_avg orthog:      " << sum.orthog_time / n << "s\n";
#else
        std::cout << "  (rebuild with -DPYTTN_PROFILE_SWEEP for the phase breakdown)\n";
#endif
        return 0;
    }
    catch (const std::exception &ex)
    {
        logging::error(ex.what());
        return 1;
    }
}
