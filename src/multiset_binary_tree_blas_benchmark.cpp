// Multiset analogue of binary_tree_blas_benchmark.cpp: isolates the same
// three per-node kernels (environment evaluation, node update/expmv,
// orthogonality shift) of a non-adaptive single-site multiset TDVP sweep on
// a balanced binary-tree ms_ttn, across bond dimension chi, number of sets,
// and - the focus here - the set_var_nthreads parallelism knob (threads
// used to parallelise the mean-field/environment evaluation over set
// variables, mutually exclusive with opsum_nthreads>1). Requires
// -DPYTTN_PROFILE_SWEEP for the phase breakdown.
//
// Usage: ./multiset_binary_tree_blas_benchmark.x <Nsets> <Nleaves> <nbose> <chi> <nsteps> <set_var_nthreads> <nconcurrent> [blas_nthreads]
//
// Memory scales roughly as Nsets * (total tree nodes) * chi^3 * 16 bytes,
// i.e. linearly worse than the single-set case for the same chi - keep
// Nsets/Nleaves/chi conservative and check `free` between runs.

#include <ttns_lib/ttns.hpp>
#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>
#include <ttns_lib/observables/matrix_element.hpp>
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
    double bond_time = 0.0;
    double krylov_action_time = 0.0;
    double krylov_orth_time = 0.0;
    double reset_time = 0.0, combine_time = 0.0, small_time = 0.0, setup_time = 0.0, unpack_time = 0.0;
    size_t nexpmv = 0;
    size_t krylov_actions = 0;
};

worker_result run_worker(size_t Nsets, size_t Nleaves, size_t nbose, size_t chi, size_t nsteps, size_t set_var_nthreads)
{
    using real_type = double;
    using T = std::complex<real_type>;
    using backend_type = linalg::blas_backend;

    // shared bosonic-bath leaf modes, identical structure per set
    system_modes sysinf(Nleaves);
    for (size_t i = 0; i < Nleaves; ++i) { sysinf[i] = boson_mode(nbose); }

    real_type w0 = 1.0;
    real_type g = 0.3;
    real_type J = -0.5;
    multiset_SOP<T> H(Nsets, Nleaves);
    for (size_t i = 0; i < Nsets; ++i)
    {
        size_t j = (i + 1) % Nsets;
        if (Nsets > 1)
        {
            H(i, j) += J;
            H(j, i) += J;
        }
        for (size_t k = 0; k < Nleaves; ++k) { H(i, i) += w0 * sOP("n", k); }
        H(i, i) += g * (sOP("adag", 0) + sOP("a", 0));
    }

    // one_site_tdvp is non-adaptive: "topology" fixes the actual bond
    // dimension used throughout, so pass the same tree as its own capacity.
    std::vector<size_t> dims(Nleaves, nbose);
    std::vector<std::vector<size_t>> linds;
    auto fl_chi = [chi](size_t) -> size_t { return chi; };
    ntree<size_t> topology = ntree_builder<size_t>::balanced_tree(Nleaves, 2, fl_chi, linds);
    for (size_t i = 0; i < linds.size(); ++i) { topology.at(linds[i]).insert(dims[i]); }
    ntree_builder<size_t>::sanitise_tree(topology, false);

    ms_ttn<T, backend_type> A(Nsets, topology, topology);
    std::vector<std::vector<int>> state(Nsets, std::vector<int>(Nleaves, 0));
    std::vector<real_type> coeff(Nsets, 0.0);
    coeff[0] = 1.0;
    A.set_state(coeff, state);

    multiset_sop_operator<T, backend_type> op(H, A, sysinf, true, true, true, 1);

    // opsum_nthreads and set_var_nthreads are mutually exclusive
    // (asserted in _one_site_tdvp) - fix opsum_nthreads=1 here
    // since we are explicitly scanning set_var_nthreads.
    multiset_one_site_tdvp<T, backend_type> sweep(A, op, 12, 1, 1, set_var_nthreads);
    sweep.dt() = 0.01;
    sweep.coefficient() = T(0.0, -1.0);
    sweep.use_time_dependent_hamiltonian() = false;
    CALL_AND_HANDLE(sweep.prepare_environment(A, op), "Failed to prepare environment.");

#ifdef PYTTN_PROFILE_SWEEP
    sweep.profile_reset();
    linalg::arnoldi_profile::get().reset();
#endif
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < nsteps; ++i) { sweep(A, op); }
    auto t1 = std::chrono::high_resolution_clock::now();

    worker_result r;
    r.total = std::chrono::duration<double>(t1 - t0).count();
    // order-sensitive checksum of the full state, for bit-identity checks between code variants
    {
        T checksum(0.0, 0.0);
        for (const auto &a : A)
        {
            for (const auto &m : a())
            {
                const T *buf = m.buffer();
                for (size_t k = 0; k < m.size(); ++k) { checksum += buf[k] * real_type((k % 7) + 1); }
            }
        }
        // gauge-invariant observables for comparing code variants that are not bit-identical
        // (the checksum is sensitive to the arbitrary gauge of the bond bases)
        matrix_element<T, backend_type> mel(A);
        T energy = mel(op, A);
        std::vector<real_type> weights = mel.set_norms(A);
#pragma omp critical(pyttn_ms_benchmark_checksum)
        {
            std::cout << std::setprecision(17) << "  checksum=" << checksum.real() << " " << checksum.imag() << "\n";
            std::cout << "  energy=" << energy.real() << " " << energy.imag() << "\n  set_weights=";
            for (const auto &w : weights) { std::cout << " " << w; }
            std::cout << std::setprecision(6) << "\n";
        }
    }
#ifdef PYTTN_PROFILE_SWEEP
    r.env_time = sweep.profile_env_time();
    r.update_time = sweep.profile_update_time();
    r.orthog_time = sweep.profile_orthog_time();
    r.bond_time = sweep.profile_bond_time();
    r.krylov_action_time = linalg::arnoldi_profile::get().action_s;
    r.krylov_orth_time = linalg::arnoldi_profile::get().orth_s;
    r.krylov_actions = linalg::arnoldi_profile::get().nactions;
    r.reset_time = linalg::arnoldi_profile::get().reset_s;
    r.combine_time = linalg::arnoldi_profile::get().combine_s;
    r.small_time = linalg::arnoldi_profile::get().small_s;
    r.setup_time = linalg::arnoldi_profile::get().setup_s;
    r.unpack_time = linalg::arnoldi_profile::get().unpack_s;
    r.nexpmv = linalg::arnoldi_profile::get().nexpmv;
#endif
    return r;
}

int main(int argc, char *argv[])
{
    try
    {
        linalg::blas_backend::initialise();

        size_t Nsets = 2;
        size_t Nleaves = 8;
        size_t nbose = 2;
        size_t chi = 16;
        size_t nsteps = 3;
        size_t set_var_nthreads = 1;
        size_t nconcurrent = 1;
        size_t blas_nthreads = 1;

        if (argc > 1) { Nsets = static_cast<size_t>(std::atoi(argv[1])); }
        if (argc > 2) { Nleaves = static_cast<size_t>(std::atoi(argv[2])); }
        if (argc > 3) { nbose = static_cast<size_t>(std::atoi(argv[3])); }
        if (argc > 4) { chi = static_cast<size_t>(std::atoi(argv[4])); }
        if (argc > 5) { nsteps = static_cast<size_t>(std::atoi(argv[5])); }
        if (argc > 6) { set_var_nthreads = static_cast<size_t>(std::atoi(argv[6])); }
        if (argc > 7) { nconcurrent = static_cast<size_t>(std::atoi(argv[7])); }
        if (argc > 8) { blas_nthreads = static_cast<size_t>(std::atoi(argv[8])); }
        // BLAS threads used outside the set-parallel worker regions (workers always run BLAS single-threaded)
        linalg::blas_backend::set_num_threads(blas_nthreads);

        std::cout << std::setprecision(6);
        std::cout << "Nsets=" << Nsets << " Nleaves=" << Nleaves << " nbose=" << nbose << " chi=" << chi
                  << " set_var_nthreads=" << set_var_nthreads << " nsteps=" << nsteps
                  << " nconcurrent=" << nconcurrent << " blas_nthreads=" << blas_nthreads << "\n";

        std::vector<worker_result> results(nconcurrent);
        auto wall0 = std::chrono::high_resolution_clock::now();
        if (nconcurrent == 1)
        {
            results[0] = run_worker(Nsets, Nleaves, nbose, chi, nsteps, set_var_nthreads);
        }
        else
        {
#pragma omp parallel for schedule(dynamic) num_threads(static_cast<int>(nconcurrent))
            for (size_t w = 0; w < nconcurrent; ++w)
            {
                results[w] = run_worker(Nsets, Nleaves, nbose, chi, nsteps, set_var_nthreads);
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
            sum.bond_time += r.bond_time;
            sum.krylov_action_time += r.krylov_action_time;
            sum.krylov_orth_time += r.krylov_orth_time;
            sum.krylov_actions += r.krylov_actions;
            sum.reset_time += r.reset_time; sum.combine_time += r.combine_time; sum.small_time += r.small_time;
            sum.setup_time += r.setup_time; sum.unpack_time += r.unpack_time; sum.nexpmv += r.nexpmv;
        }
        double n = static_cast<double>(nconcurrent);
        std::cout << "  wall_time_for_region=" << wall << "s (all " << nconcurrent << " workers)\n";
        std::cout << "  per_worker_avg_total=" << sum.total / n << "s\n";
#ifdef PYTTN_PROFILE_SWEEP
        std::cout << "  per_worker_avg env_eval:    " << sum.env_time / n << "s\n";
        std::cout << "  per_worker_avg node_update: " << sum.update_time / n << "s\n";
        std::cout << "  per_worker_avg orthog:      " << sum.orthog_time / n << "s\n";
        std::cout << "  per_worker_avg bond_update: " << sum.bond_time / n << "s\n";
        std::cout << "  per_worker_avg krylov action: " << sum.krylov_action_time / n << "s (" << sum.krylov_actions / n << " applications)\n";
        std::cout << "  per_worker_avg krylov orth:   " << sum.krylov_orth_time / n << "s\n";
        std::cout << "  per_worker_avg expmv calls:   " << sum.nexpmv / n << "\n";
        std::cout << "  per_worker_avg arnoldi reset: " << sum.reset_time / n << "s\n";
        std::cout << "  per_worker_avg expmv small:   " << sum.small_time / n << "s\n";
        std::cout << "  per_worker_avg expmv combine: " << sum.combine_time / n << "s\n";
        std::cout << "  per_worker_avg mbuf setup:    " << sum.setup_time / n << "s\n";
        std::cout << "  per_worker_avg mbuf unpack:   " << sum.unpack_time / n << "s\n";
        std::cout << "  per_worker_avg update other:  " << (sum.update_time + sum.bond_time - sum.krylov_action_time - sum.krylov_orth_time) / n << "s\n";
        std::cout << "  per_worker_avg untimed:       " << (sum.total - sum.env_time - sum.update_time - sum.bond_time - sum.orthog_time) / n << "s\n";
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
