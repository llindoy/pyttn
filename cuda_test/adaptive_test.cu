// Standalone CUDA test-main for the adaptive (variance-based subspace-expansion) bond-dimension
// TDVP engine, exercising both single-set and multiset ttn with linalg::cuda_backend. This is a
// narrow, fast-to-compile companion to operator_test.cu specifically targeting the adaptive path
// (which operator_test.cu's own adaptive_one_site_dmrg block, left commented out, never got
// working) - see the plan document for context.
#define TTNS_REGISTER_COMPLEX_DOUBLE_OPERATOR

#include <linalg/linalg.cuh>
#include <common/timing_macro.hpp>

#include <ttns_lib/ttns.hpp>

#include <ttns_lib/sop/sSOP.hpp>
#include <ttns_lib/sop/SOP.hpp>
#include <ttns_lib/sop/multiset_SOP.hpp>
#include <ttns_lib/sop/compressedSOP.hpp>
#include <ttns_lib/sop/system_information.hpp>

#include <utils/io/input_wrapper.hpp>

#include <ttns_lib/operators/sop_operator.hpp>
#include <ttns_lib/operators/multiset_sop_operator.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>

using namespace ttns;

template <typename backend_type>
void test_single_set_adaptive(const std::string &label)
{
    std::cout << "=== single-set adaptive TDVP, backend=" << label << " ===" << std::endl;
    using real_type = double;
    using complex_type = std::complex<real_type>;

    size_t N = 6;
    SOP<complex_type> sop(N);
    for (size_t i = 0; i < N; ++i)
    {
        sop += -1.0 * sOP("sx", i);
    }
    for (size_t i = 0; i < N - 1; ++i)
    {
        sop += -1.0 * sOP("sz", i) * sOP("sz", i + 1);
    }

    system_modes inf(N);
    for (size_t i = 0; i < N; ++i)
    {
        inf[i] = spin_mode(2);
    }

    size_t chi0 = 2, chi_max = 8;
    std::vector<size_t> dims(N, 2);
    ntree<size_t> topology = ntree_builder<size_t>::mps_tree(dims, chi0);
    ntree<size_t> capacity = ntree_builder<size_t>::mps_tree(dims, chi_max);
    ntree_builder<size_t>::sanitise_tree(topology, false);
    ntree_builder<size_t>::sanitise_tree(capacity, false);

    ttn<complex_type, backend_type> A(topology, capacity);
    std::vector<size_t> state(N, 0);
    A.set_state(state);

    sop_operator<complex_type, backend_type> sop_op(sop, A, inf);

    adaptive_one_site_tdvp<complex_type, backend_type> sweep(A, sop_op, 12, 1, 4, 2);
    sweep.dt() = 0.05;
    sweep.coefficient() = complex_type(0, 1);
    sweep.spawning_threshold() = 1e-6;
    sweep.unoccupied_threshold() = 1e-4;
    sweep.minimum_unoccupied() = 0;
    CALL_AND_HANDLE(sweep.prepare_environment(A, sop_op), "Failed to prepare the hamiltonian buffer for evolution.");

    for (size_t i = 0; i < 5; ++i)
    {
        auto t1 = std::chrono::high_resolution_clock::now();
        sweep(A, sop_op);
        auto t2 = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
        std::cout << "  step " << i << "  max_chi=" << A.maximum_bond_dimension()
                  << "  time=" << duration.count() << "us" << std::endl;
    }
    std::cout << "  single-set adaptive TDVP (" << label << ") completed without error." << std::endl;
}

template <typename backend_type>
void test_multiset_adaptive(const std::string &label)
{
    std::cout << "=== multiset adaptive TDVP, backend=" << label << " ===" << std::endl;
    using real_type = double;
    using complex_type = std::complex<real_type>;

    size_t Nset = 4;
    size_t Nmodes = Nset;
    double g = 1.2, w0 = 1.0, J = 1.0;

    multiset_SOP<complex_type> H(Nset, Nmodes);
    for (size_t i = 0; i < Nset; ++i)
    {
        size_t j = (i + 1) % Nset;
        H(i, j) += J;
        H(j, i) += J;
    }
    for (size_t i = 0; i < Nset; ++i)
    {
        for (size_t j = 0; j < Nmodes; ++j)
        {
            H(i, i) += w0 * sOP("n", j);
        }
    }
    for (size_t i = 0; i < Nset; ++i)
    {
        H(i, i) += g * (sOP("adag", i) + sOP("a", i));
    }

    system_modes inf(Nmodes);
    for (size_t i = 0; i < Nmodes; ++i)
    {
        inf[i] = boson_mode(4);
    }

    size_t chi0 = 2, chi_max = 8;
    std::vector<size_t> dims(Nmodes, 4);
    ntree<size_t> topology = ntree_builder<size_t>::mps_tree(dims, chi0);
    ntree<size_t> capacity = ntree_builder<size_t>::mps_tree(dims, chi_max);
    ntree_builder<size_t>::sanitise_tree(topology, false);
    ntree_builder<size_t>::sanitise_tree(capacity, false);

    ms_ttn<complex_type, backend_type> A(Nset, topology, capacity);
    std::vector<real_type> coeff(Nset, 0.0);
    coeff[Nset / 2] = 1.0;
    std::vector<std::vector<size_t>> state(Nset, std::vector<size_t>(Nmodes, 0));
    A.set_state(coeff, state);

    multiset_sop_operator<complex_type, backend_type> sop_op(H, A, inf);

    multiset_adaptive_one_site_tdvp<complex_type, backend_type> sweep(A, sop_op, 12, 1, 4, 2);
    sweep.dt() = 0.05;
    sweep.coefficient() = complex_type(0, 1);
    sweep.spawning_threshold() = 1e-6;
    sweep.unoccupied_threshold() = 1e-4;
    sweep.minimum_unoccupied() = 0;
    CALL_AND_HANDLE(sweep.prepare_environment(A, sop_op), "Failed to prepare the hamiltonian buffer for evolution.");

    for (size_t i = 0; i < 5; ++i)
    {
        auto t1 = std::chrono::high_resolution_clock::now();
        sweep(A, sop_op);
        auto t2 = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
        std::cout << "  step " << i << "  max_chi=" << A.maximum_bond_dimension()
                  << "  time=" << duration.count() << "us" << std::endl;
    }
    std::cout << "  multiset adaptive TDVP (" << label << ") completed without error." << std::endl;
}

int main(int /*argc*/, char * /*argv*/[])
{
    try
    {
        test_single_set_adaptive<linalg::blas_backend>("blas");
        test_single_set_adaptive<linalg::cuda_backend>("cuda");
        test_multiset_adaptive<linalg::blas_backend>("blas");
        test_multiset_adaptive<linalg::cuda_backend>("cuda");
        return 0;
    }
    catch (const std::exception &ex)
    {
        logging::error(ex.what());
        std::cerr << "FAILED: " << ex.what() << std::endl;
        return 1;
    }
}
