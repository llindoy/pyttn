// Native C++ equivalent of examples/holstein/one_dimensional_holstein_adaptive.py,
// for fast iteration on the multiset adaptive bond-dimension subspace expansion
// code without needing a full Python bindings rebuild.  Prints, at every step,
// each set's population weight next to its maximum bond dimension so the two
// can be compared directly - correct behaviour is bond dimension growing
// largest for the most heavily-populated sets, not for near-zero-weight ones.

#include <ttns_lib/ttns.hpp>

#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/system_information.hpp>

#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>
#include <ttns_lib/sweeping_algorithm/subspace_expansion/variance_subspace_expansion_engine_multiset.hpp>

#include <chrono>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ttns;

int main(int argc, char *argv[])
{
    try
    {
        using real_type = double;
        using T = std::complex<real_type>;
        using backend_type = linalg::blas_backend;

        // Push the default BLAS thread count (1) down to the linked BLAS.
        // Without this the vendor's own thread-count setter is never called at
        // all in this binary, and OpenBLAS in particular will happily thread a
        // large gemm across every core on top of our own openmp dispatch.  The
        // Python module does the equivalent at import time; every process
        // entry point needs its own call, they share no state.
        backend_type::initialise();

        // ---- problem parameters (matches the python example's defaults, but
        //      small enough to iterate quickly) ----
        size_t N = 4;
        size_t nbose = 6;
        real_type g = 0.5;
        real_type w0 = 1.0;
        real_type J = -1.0;
        size_t initial_chi = 1;
        size_t chi = 12;
        real_type dt = 0.1;
        size_t nsteps = 20;
        real_type spawning_threshold = 1e-3;
        real_type unoccupied_threshold = 1e-5;
        size_t nunoccupied = 1;
        bool energy_variance_enabled = true;
        bool freeze_sets = false;
        real_type freeze_weight_relative_tolerance = 0.0;
        real_type freeze_weight_absolute_tolerance = 1e-4;
        // Weight-only freezing is not supported: freezing always requires at
        // least one Krylov lookahead action, hence the nonzero default here.
        size_t freeze_estimator_actions = 1;
        real_type freeze_predicted_absolute_tolerance = 0.0;
        real_type freeze_safety_factor = 1.0;
        size_t set_var_nthreads = 1;
        bool time_only = false;

        // deliberately positional, unvalidated CLI for fast local iteration:
        // ./multiset_holstein_diagnostic.x [energy_variance_enabled(0/1)] [N] [nsteps] [chi] [nbose] [freeze_sets(0/1)] [freeze_weight_absolute_tolerance] [freeze_estimator_actions] [freeze_predicted_absolute_tolerance] [freeze_safety_factor] [set_var_nthreads] [time_only(0/1)]
        if (argc > 1) { energy_variance_enabled = std::atoi(argv[1]) != 0; }
        if (argc > 2) { N = static_cast<size_t>(std::atoi(argv[2])); }
        if (argc > 3) { nsteps = static_cast<size_t>(std::atoi(argv[3])); }
        if (argc > 4) { chi = static_cast<size_t>(std::atoi(argv[4])); }
        if (argc > 5) { nbose = static_cast<size_t>(std::atoi(argv[5])); }
        if (argc > 6) { freeze_sets = std::atoi(argv[6]) != 0; }
        if (argc > 7) { freeze_weight_absolute_tolerance = std::atof(argv[7]); }
        if (argc > 8) { freeze_estimator_actions = static_cast<size_t>(std::atoi(argv[8])); }
        if (argc > 9) { freeze_predicted_absolute_tolerance = std::atof(argv[9]); }
        if (argc > 10) { freeze_safety_factor = std::atof(argv[10]); }
        if (argc > 11) { set_var_nthreads = static_cast<size_t>(std::atoi(argv[11])); }
        if (argc > 12) { time_only = std::atoi(argv[12]) != 0; }
        // The expansion controls matter as much as the freezing controls when
        // diagnosing why bond dimensions run away, so they are tunable too:
        // [13] spawning_threshold [14] unoccupied_threshold [15] minimum_unoccupied [16] dt
        if (argc > 13) { spawning_threshold = std::atof(argv[13]); }
        if (argc > 14) { unoccupied_threshold = std::atof(argv[14]); }
        if (argc > 15) { nunoccupied = static_cast<size_t>(std::atoi(argv[15])); }
        if (argc > 16) { dt = std::atof(argv[16]); }
        if (argc > 17) { initial_chi = static_cast<size_t>(std::atoi(argv[17])); }
        // [18] revival warm-start eigenpair budget (0 disables)
        size_t revival_neigs = 0;
        if (argc > 18) { revival_neigs = static_cast<size_t>(std::atoi(argv[18])); }
        // [19] Holstein coupling g   [20] freeze buffer veto depth
        if (argc > 19) { g = std::atof(argv[19]); }
        size_t freeze_buffer_distance = 1;
        if (argc > 20) { freeze_buffer_distance = static_cast<size_t>(std::atoi(argv[20])); }

        std::cout << "N=" << N << " nbose=" << nbose << " g=" << g << " w0=" << w0
                  << " J=" << J << " chi=" << chi << " energy_variance_enabled="
                  << energy_variance_enabled << " freeze_sets=" << freeze_sets
                  << " freeze_weight_absolute_tolerance=" << freeze_weight_absolute_tolerance << "\n";

        // ---- system modes: N electronic sets, each with one bosonic mode ----
        system_modes sysinf(N);
        for (size_t i = 0; i < N; ++i)
        {
            sysinf[i] = boson_mode(nbose);
        }

        // ---- Holstein Hamiltonian, matching the python example term-for-term ----
        multiset_SOP<T> H(N, N);
        for (size_t i = 0; i < N; ++i)
        {
            size_t j = (i + 1) % N;
            H(i, j) += J;
            H(j, i) += J;
        }
        for (size_t i = 0; i < N; ++i)
        {
            for (size_t j = 0; j < N; ++j)
            {
                H(i, i) += w0 * sOP("n", j);
            }
        }
        for (size_t i = 0; i < N; ++i)
        {
            H(i, i) += g * (sOP("adag", i) + sOP("a", i));
        }

        // ---- topology: simple MPS chain over the N bosonic modes ----
        std::vector<size_t> dims(N, nbose);
        ntree<size_t> topo = ntree_builder<size_t>::mps_tree(dims, initial_chi);
        ntree<size_t> capacity = ntree_builder<size_t>::mps_tree(dims, chi);

        ms_ttn<T, backend_type> A(N, topo, capacity);
        std::vector<std::vector<int>> state(N, std::vector<int>(N, 0));
        std::vector<real_type> coeff(N, 0.0);
        coeff[N / 2] = 1.0;
        A.set_state(coeff, state);

        multiset_sop_operator<T, backend_type> h(H, A, sysinf, true, true, true, 4);

        multiset_adaptive_one_site_tdvp<T, backend_type> sweep(A, h, 12, 1, 6, 2, 1, set_var_nthreads);
        sweep.spawning_threshold() = spawning_threshold;
        sweep.unoccupied_threshold() = unoccupied_threshold;
        sweep.minimum_unoccupied() = nunoccupied;
        sweep.energy_variance_expansion_enabled() = energy_variance_enabled;
        sweep.freeze_sets() = freeze_sets;
        sweep.freeze_weight_relative_tolerance() = freeze_weight_relative_tolerance;
        sweep.freeze_weight_absolute_tolerance() = freeze_weight_absolute_tolerance;
        sweep.freeze_estimator_actions() = freeze_estimator_actions;
        sweep.freeze_predicted_absolute_tolerance() = freeze_predicted_absolute_tolerance;
        sweep.freeze_safety_factor() = freeze_safety_factor;
        sweep.freeze_buffer_distance() = freeze_buffer_distance;
        if (revival_neigs > 0) { sweep.set_revival_neigenvalues(revival_neigs); }
        sweep.expmv_tol() = 1e-10;
        sweep.dt() = dt;
        sweep.coefficient() = T(0.0, -1.0);

        // Growth PER STEP is the diagnostic that matters: a genuinely adaptive
        // expansion should add vectors only where the energy-variance criterion
        // demands them, so the per-step delta should vary across sets and fall
        // towards zero as the state converges.  A constant delta every step for
        // every set means the expansion is ramping to the cap regardless of the
        // threshold, which is a very different failure from "freezing is wrong".
        std::vector<size_t> prev_bonds;
        std::vector<std::uint8_t> prev_mask;
        auto print_state = [&](int step)
        {
            auto weights = A.set_weights();
            auto bonds = A.maximum_bond_dimension_per_set();
            // the orthogonality centre is the observable for the set-freezing /
            // saturated-node-freezing interaction: the crash trigger is the
            // frozen-node boundary (and hence the sweep's final centre) moving
            // off the node the set-freezing selection was bound at
            std::cout << "step " << std::setw(3) << step << ": centre=" << A.orthogonality_centre() << " weights=[";
            std::cout << std::fixed << std::setprecision(4);
            for (size_t i = 0; i < weights.size(); ++i)
            {
                std::cout << weights[i] << (i + 1 < weights.size() ? " " : "");
            }
            std::cout << "] bonds=[";
            for (size_t i = 0; i < bonds.size(); ++i)
            {
                std::cout << bonds[i] << (i + 1 < bonds.size() ? " " : "");
            }
            std::cout << "]";
            if (freeze_sets)
            {
                const auto &mask = sweep.frozen_set_mask();
                std::cout << " frozen=[";
                for (size_t i = 0; i < mask.size(); ++i)
                {
                    std::cout << static_cast<int>(mask[i]) << (i + 1 < mask.size() ? " " : "");
                }
                std::cout << "] n_frozen=" << sweep.number_frozen_sets();
                const auto &accum = sweep.accumulated_neglected_weights();
                if (!accum.empty())
                {
                    std::cout << " budget=[" << std::scientific << std::setprecision(1);
                    for (size_t i = 0; i < accum.size(); ++i)
                    {
                        std::cout << accum[i] << (i + 1 < accum.size() ? " " : "");
                    }
                    std::cout << "]" << std::fixed << std::setprecision(4);
                }
            }
            if (!prev_bonds.empty() && prev_bonds.size() == bonds.size())
            {
                std::cout << " dchi=[";
                for (size_t i = 0; i < bonds.size(); ++i)
                {
                    const long d = static_cast<long>(bonds[i]) - static_cast<long>(prev_bonds[i]);
                    std::cout << (d >= 0 ? "+" : "") << d << (i + 1 < bonds.size() ? " " : "");
                }
                std::cout << "]";
            }
            // call out the step on which a set revives, so a bond-dimension
            // jump can be attributed to (or exonerated from) an unfreeze event
            if (freeze_sets)
            {
                const auto &mask = sweep.frozen_set_mask();
                if (!prev_mask.empty() && prev_mask.size() == mask.size())
                {
                    std::string revived;
                    for (size_t i = 0; i < mask.size(); ++i)
                    {
                        if (prev_mask[i] != 0 && mask[i] == 0) { revived += (revived.empty() ? "" : ",") + std::to_string(i); }
                    }
                    if (!revived.empty()) { std::cout << "  <-- REVIVED sets {" << revived << "}"; }
                }
                prev_mask.assign(mask.begin(), mask.end());
            }
            std::cout << "\n";
            prev_bonds.assign(bonds.begin(), bonds.end());
        };

        print_state(0);

        // short logarithmic ramp-up, matching the python example's own approach
        std::vector<real_type> ts(10);
        {
            real_type lo = std::log10(dt * 1e-5);
            real_type hi = std::log10(dt);
            for (size_t i = 0; i < ts.size(); ++i)
            {
                real_type frac = static_cast<real_type>(i) / static_cast<real_type>(ts.size() - 1);
                ts[i] = std::pow(10.0, lo + frac * (hi - lo));
            }
        }
        real_type tp = 0.0;
        for (auto t : ts)
        {
            sweep.dt() = t - tp;
            sweep(A, h);
            tp = t;
        }
        sweep.dt() = dt;

        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 1; i < nsteps; ++i)
        {
            auto step_t0 = std::chrono::steady_clock::now();
            sweep(A, h);
            auto step_t1 = std::chrono::steady_clock::now();
            std::chrono::duration<double> step_elapsed = step_t1 - step_t0;
            size_t nactive = freeze_sets ? (A.nset() - sweep.number_frozen_sets()) : A.nset();
            std::cout << "step_timing step=" << i << " step_seconds=" << step_elapsed.count()
                       << " nactive=" << nactive << " n_frozen=" << (freeze_sets ? sweep.number_frozen_sets() : 0) << "\n";
            if (!time_only) { print_state(static_cast<int>(i)); }
        }
        auto t1 = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = t1 - t0;
        std::cout << "set_var_nthreads=" << set_var_nthreads << " nsteps=" << (nsteps - 1)
                   << " elapsed_seconds=" << elapsed.count()
                   << " seconds_per_step=" << (elapsed.count() / static_cast<double>(nsteps - 1)) << "\n";

        std::cout << "multiset holstein diagnostic run completed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
