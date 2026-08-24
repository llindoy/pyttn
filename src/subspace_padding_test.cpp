#include <linalg/linalg.hpp>
#include <ttns_lib/ttn/ttn_nodes/ttn_node.hpp>

#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace
{
    template <typename T>
    using backend = linalg::blas_backend;

    template <typename T>
    void require(bool condition, const char *message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    template <typename T>
    void utility_checks()
    {
        using real = typename linalg::get_real_type<T>::type;
        using matrix = linalg::matrix<T, backend<T>>;
        matrix occupied, candidates;
        occupied.resize(2, 4);
        occupied.fill_zeros();
        occupied(0, 0) = T(1);
        occupied(1, 1) = T(1);

        candidates.resize(5, 4);
        candidates.fill_zeros();
        candidates(0, 0) = T(1);
        candidates(1, 0) = T(1);
        candidates(1, 2) = T(1e-14);
        candidates(2, 2) = T(1);
        candidates(3, 2) = T(1);
        candidates(4, 3) = T(1);
        candidates(0, 3) = T(std::numeric_limits<real>::quiet_NaN());

        const size_t accepted = linalg::orthogonal_vector<T, backend<T>>::orthogonalize_and_compact(occupied, candidates, 5);
        require<T>(accepted == 2, "incorrect numerical rank acceptance");
        for (size_t i = 0; i < accepted; ++i)
        {
            const real norm = std::sqrt(std::real(linalg::dot_product(linalg::conj(candidates[i]), candidates[i])));
            require<T>(std::isfinite(norm) && std::abs(norm - real(1)) < real(1e-5), "accepted vector is not normalized");
            for (size_t j = 0; j < occupied.shape(0); ++j)
            {
                const auto overlap = linalg::dot_product(linalg::conj(occupied[j]), candidates[i]);
                require<T>(std::abs(overlap) < real(1e-6), "candidate overlaps occupied basis");
            }
            for (size_t j = 0; j < i; ++j)
            {
                const auto overlap = linalg::dot_product(linalg::conj(candidates[j]), candidates[i]);
                require<T>(std::abs(overlap) < real(1e-6), "accepted candidates are not orthogonal");
            }
        }

        matrix none;
        none.resize(2, 4);
        none.fill_zeros();
        none(0, 0) = T(1);
        none(1, 1) = T(1);
        require<T>(linalg::orthogonal_vector<T, backend<T>>::orthogonalize_and_compact(occupied, none, 2) == 0,
                   "occupied candidates were not rejected");
    }

    void node_checks()
    {
        using node = ttns::ttn_node_data<double, linalg::blas_backend>;
        linalg::matrix<double, linalg::blas_backend> pad, temp;

        node full;
        full.reallocate(2, {2});
        full.resize(2, {2});
        full.as_matrix().fill_zeros();
        full.as_matrix()(0, 0) = 1;
        full.as_matrix()(1, 1) = 1;
        pad.resize(1, 2);
        pad.fill_zeros();
        pad(0, 0) = 1;
        const auto old_shape = full.shape();
        require<double>(full.prepare_bond_padding(1, pad, 1) == 0, "full occupied space accepted padding");
        require<double>(full.shape() == old_shape, "zero acceptance changed node dimensions");

        node partial;
        partial.reallocate(1, {2});
        partial.resize(1, {2});
        partial.as_matrix().fill_zeros();
        partial.as_matrix()(0, 0) = 1;
        pad.resize(1, 2);
        pad.fill_zeros();
        pad(0, 1) = 1;
        require<double>(partial.prepare_bond_padding(1, pad, 1) == 1, "valid node padding was rejected");
        partial.append_bond_padding(1, 1, temp, pad);
        require<double>(partial.hrank() == 2, "accepted node padding did not change bond dimension");
    }
}


int main()
{
    try
    {
        linalg::blas_backend::initialise();
        utility_checks<double>();
        utility_checks<float>();
        utility_checks<std::complex<double>>();
        node_checks();
        std::cout << "subspace padding native verification passed\n";
        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
