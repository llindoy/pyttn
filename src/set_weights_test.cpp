#include <ttns_lib/ttns.hpp>
#include <ttns_lib/ttn/ttn_to_dense.hpp>
#include <ttns_lib/sweeping_algorithm/tdvp.hpp>

#include <cmath>
#include <complex>
#include <iostream>
#include <vector>

using namespace ttns;

namespace
{
    using real_type = double;
    using complex_type = std::complex<real_type>;
    using backend_type = linalg::blas_backend;

    void require(bool condition, const char *message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    template <typename T>
    void check_dense_populations(const ms_ttn<T, backend_type> &state,
                                 const std::vector<real_type> &weights)
    {
        linalg::matrix<T, backend_type> dense;
        to_dense(state, dense);
        require(dense.shape(0) == state.nset(), "dense set dimension mismatch");
        real_type total = 0;
        for (size_t alpha = 0; alpha < state.nset(); ++alpha)
        {
            real_type expected = 0;
            for (size_t i = 0; i < dense.shape(1); ++i) expected += std::norm(dense(alpha, i));
            require(std::abs(weights[alpha] - expected) < 1e-10, "per-set population mismatch");
            require(weights[alpha] >= 0, "negative per-set population");
            total += weights[alpha];
        }
        require(std::abs(total - state.norm() * state.norm()) < 1e-10, "population sum mismatch");
    }

    template <typename T>
    void check_centre_metric_identity(const ms_ttn<T, backend_type> &state)
    {
        require(state.has_orthogonality_centre(), "centre is missing");
        const auto &centre = state[state.orthogonality_centre()]();
        const auto weights = state.set_weights();
        for (size_t alpha = 0; alpha < state.nset(); ++alpha)
        {
            const auto values = centre[alpha].as_rank_1();
            const real_type euclidean = std::real(linalg::dot_product(linalg::conj(values), values));
            require(std::abs(euclidean - weights[alpha]) < 1e-10,
                    "canonical centre metric is not identity for a set");
        }
    }

    template <typename T>
    void run_checks()
    {
        const std::vector<size_t> dims{2, 2};
        const auto topology = ntree_builder<size_t>::mps_tree(dims, 2);
        ms_ttn<T, backend_type> state(3, topology);
        state.set_state(std::vector<T>{T(1), T(0), T(0)},
                        std::vector<std::vector<size_t>>{{1, 0}, {0, 0}, {0, 0}},
                        false);
        auto weights = state.set_weights();
        require(std::abs(weights[0] - 1) < 1e-12 && weights[1] < 1e-12 && weights[2] < 1e-12,
                "occupied/zero population check failed");
        check_dense_populations(state, weights);
        check_centre_metric_identity(state);

        // A forced centre changes metadata only.  It must not be accepted as
        // a canonical centre for Euclidean population estimates.
        state.force_set_orthogonality_centre(1);
        const auto raw_centre = state[state.orthogonality_centre()]();
        bool metadata_only_mismatch = false;
        for (size_t alpha = 0; alpha < state.nset(); ++alpha)
        {
            const auto values = raw_centre[alpha].as_rank_1();
            const real_type local = std::real(linalg::dot_product(linalg::conj(values), values));
            if (std::abs(local - state.set_weights()[alpha]) > 1e-10) metadata_only_mismatch = true;
        }
        require(metadata_only_mismatch, "metadata-only centre unexpectedly passed canonical metric check");
        state.reset_orthogonality_centre();
        state.set_orthogonality_centre(1);
        check_centre_metric_identity(state);

        state.random();
        state.normalise();
        check_dense_populations(state, state.set_weights());
        check_centre_metric_identity(state);
        state.set_orthogonality_centre(1);
        check_dense_populations(state, state.set_weights());
        check_centre_metric_identity(state);
    }
}

int main()
{
    try
    {
        backend_type::initialise();
        using estimator_engine = tdvp_engine<complex_type, backend_type, ms_ttn, sop_environment>;
        [[maybe_unused]] auto estimator_entry = &estimator_engine::estimate_population_growth;
        run_checks<real_type>();
        run_checks<complex_type>();
        std::cout << "set_weights native verification passed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
